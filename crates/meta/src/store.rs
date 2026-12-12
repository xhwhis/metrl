use std::time::Duration;

use deadpool_postgres::{Manager, ManagerConfig, Pool, RecyclingMethod, Runtime, Timeouts};
use error_stack::{Report, ResultExt};
use metrl_types::{Base, WorkerId};
use tokio_postgres::NoTls;
use tokio_postgres::types::Json;

use crate::MetaError;
use crate::view::Columns;

/// Bounds every pool checkout. A link that freezes without a reset leaves
/// connections that are open but never answer, so each checkout first runs
/// an empty query and drops a connection that does not answer in time.
const POOL_TIMEOUTS: Timeouts = Timeouts {
    wait: Some(Duration::from_secs(5)),
    create: Some(Duration::from_secs(5)),
    recycle: Some(Duration::from_secs(2)),
};

/// Bounds each statement an owner runs while it holds a model. A link that
/// freezes mid-query would otherwise hold the statement until TCP gives up,
/// while renewals on other connections keep the lease and no other server
/// can take the model over. Every write it bounds is safe to repeat if it
/// committed before the timeout.
const OWNER_TIMEOUT: Duration = Duration::from_secs(5);

pub(crate) async fn bounded<T>(
    statement: impl Future<Output = Result<T, Report<MetaError>>>,
) -> Result<T, Report<MetaError>> {
    tokio::time::timeout(OWNER_TIMEOUT, statement)
        .await
        .change_context(MetaError::UNAVAILABLE)
        .attach(format!("no answer within {}s", OWNER_TIMEOUT.as_secs()))?
}

/// The Postgres control plane. Every statement comes from `sql/`.
#[derive(Clone)]
pub struct Store {
    pool: Pool,
    /// Serves only the change follower, so that request load cannot starve
    /// or poison the connections that keep every view fresh.
    cdc_pool: Pool,
    config: tokio_postgres::Config,
}

pub fn connect(database_url: &str) -> Result<Store, Report<MetaError>> {
    use std::str::FromStr;
    let config = tokio_postgres::Config::from_str(database_url)
        .change_context(MetaError::CONFIG)
        .attach("database_url is not a valid connection string")?;
    // The change stream opens its own connection from these parts, so none of
    // them may fall back to a default the pool resolves differently.
    let complete = matches!(config.get_hosts(), [tokio_postgres::config::Host::Tcp(_)])
        && config.get_user().is_some()
        && config.get_dbname().is_some();
    if !complete {
        return Err(Report::new(MetaError::CONFIG)
            .attach("database_url must name a user, exactly one TCP host, and a database"));
    }
    Ok(Store {
        pool: pool(&config, 16)?,
        // One connection for heartbeats and one for a resync scan.
        cdc_pool: pool(&config, 2)?,
        config,
    })
}

fn pool(config: &tokio_postgres::Config, max_size: usize) -> Result<Pool, Report<MetaError>> {
    let manager = Manager::from_config(
        config.clone(),
        NoTls,
        ManagerConfig {
            recycling_method: RecyclingMethod::Verified,
        },
    );
    Pool::builder(manager)
        .max_size(max_size)
        .timeouts(POOL_TIMEOUTS)
        // Timeouts fail every checkout without a runtime to run them on.
        .runtime(Runtime::Tokio1)
        .build()
        .change_context(MetaError::CONFIG)
}

impl Store {
    pub(crate) fn config(&self) -> &tokio_postgres::Config {
        &self.config
    }

    pub(crate) async fn client(&self) -> Result<deadpool_postgres::Client, Report<MetaError>> {
        self.pool.get().await.change_context(MetaError::UNAVAILABLE)
    }

    /// A connection for the change follower's heartbeats and scans.
    pub(crate) async fn cdc_client(&self) -> Result<deadpool_postgres::Client, Report<MetaError>> {
        self.cdc_pool
            .get()
            .await
            .change_context(MetaError::UNAVAILABLE)
    }

    /// Creates the schema unless the database has it, so every replica of a
    /// deployment can run this as it starts, at once. A database whose schema
    /// is not this binary's, or carries no digest, fails; reset it instead,
    /// as the schema is edited in place.
    pub async fn migrate(&self) -> Result<(), Report<MetaError>> {
        const SCHEMA: &str = include_str!("../sql/schema.sql");
        let mut client = self.client().await?;
        // One transaction, so a failure leaves the database empty, a schema
        // always carries its digest, and the lock serializes every migrate.
        let transaction = client
            .transaction()
            .await
            .change_context(MetaError::QUERY)?;
        transaction
            .execute(include_str!("../sql/lock_migrate.sql"), &[])
            .await
            .change_context(MetaError::QUERY)?;
        let row = transaction
            .query_one(include_str!("../sql/select_schema_applied.sql"), &[&SCHEMA])
            .await
            .change_context(MetaError::QUERY)?;
        match (
            Columns::get::<bool>(&row, "applied")?,
            Columns::get::<bool>(&row, "current")?,
        ) {
            (true, true) => return Ok(()),
            (true, false) => {
                return Err(Report::new(MetaError::CONFIG).attach(
                    "the database holds another schema; run `just db-reset` to recreate it",
                ));
            }
            (false, _) => {}
        }
        // Hex, so it formats into the statement as is.
        let digest: String = Columns::get(&row, "digest")?;
        transaction
            .batch_execute(SCHEMA)
            .await
            .change_context(MetaError::QUERY)
            .attach("apply sql/schema.sql")?;
        transaction
            .batch_execute(&format!(
                include_str!("../sql/set_schema_digest.sql"),
                digest = digest
            ))
            .await
            .change_context(MetaError::QUERY)
            .attach("stamp the schema digest")?;
        transaction.commit().await.change_context(MetaError::QUERY)
    }

    /// Records `id` at `addr` serving `bases` as alive for `ttl`; a previous
    /// registration on the same address is replaced because that process is
    /// gone. Returns the names of its bases that another live worker
    /// registered at another revision, `max_context_length`, `max_lora_rank`,
    /// or `lora_modules`, and then records no bases of its own; the previous
    /// registration goes all the same, so its models can move.
    pub async fn register_worker(
        &self, id: WorkerId, addr: &str, bases: &[Base], ttl: Duration,
    ) -> Result<Vec<String>, Report<MetaError>> {
        let mut client = self.client().await?;
        let transaction = client
            .transaction()
            .await
            .change_context(MetaError::QUERY)?;
        transaction
            .execute(include_str!("../sql/lock_worker_registrations.sql"), &[])
            .await
            .change_context(MetaError::QUERY)?;
        transaction
            .execute(
                include_str!("../sql/delete_superseded_workers.sql"),
                &[&addr, &id.0],
            )
            .await
            .change_context(MetaError::QUERY)?;
        let conflicts = transaction
            .query(
                include_str!("../sql/select_base_conflicts.sql"),
                &[&id.0, &Json(bases)],
            )
            .await
            .change_context(MetaError::QUERY)?
            .iter()
            .map(|row| Columns::get(row, "name"))
            .collect::<Result<Vec<String>, _>>()?;
        if conflicts.is_empty() {
            let ttl = ttl.as_secs_f64();
            let extended = transaction
                .execute(
                    include_str!("../sql/extend_worker.sql"),
                    &[&id.0, &addr, &Json(bases), &ttl],
                )
                .await
                .change_context(MetaError::QUERY)?;
            if extended == 0 {
                transaction
                    .execute(
                        include_str!("../sql/upsert_worker.sql"),
                        &[&id.0, &addr, &Json(bases), &ttl],
                    )
                    .await
                    .change_context(MetaError::QUERY)?;
            }
        }
        transaction
            .commit()
            .await
            .change_context(MetaError::QUERY)?;
        Ok(conflicts)
    }

    /// Writes a logical message that every change stream receives. It is
    /// flushed at once because walsenders only decode flushed WAL.
    pub(crate) async fn emit_heartbeat(
        &self, prefix: &str, content: &str,
    ) -> Result<(), Report<MetaError>> {
        self.cdc_client()
            .await?
            .execute(
                include_str!("../sql/emit_heartbeat.sql"),
                &[&prefix, &content],
            )
            .await
            .change_context(MetaError::QUERY)
            .map(|_| ())
    }

    /// Removes a worker only if it is still registered at `addr`.
    pub async fn remove_worker(&self, id: WorkerId, addr: &str) -> Result<(), Report<MetaError>> {
        self.client()
            .await?
            .execute(include_str!("../sql/delete_worker.sql"), &[&id.0, &addr])
            .await
            .change_context(MetaError::QUERY)
            .map(|_| ())
    }
}
