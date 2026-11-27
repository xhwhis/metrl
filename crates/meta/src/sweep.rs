//! The Postgres side of a sweep: the lock that lets one server sweep at a
//! time, the rows that expire, and what the rows left still name. A sweep
//! reads and deletes every org's rows, like the CDC scan.

use std::time::Duration;

use error_stack::{Report, ResultExt};
use metrl_types::{ModelId, OrgId, Outcome, RequestId, Seq};
use tokio_postgres::types::Json;

use crate::view::{self, Columns};
use crate::{MetaError, Store};

/// Bounds each sweep statement, so a frozen link cannot hold the lock for
/// long. Generous, because the first sweep after a long pause deletes a
/// backlog.
const STATEMENT_TIMEOUT: Duration = Duration::from_secs(300);

/// Held while this server sweeps. Dropping it closes its connection, which
/// releases the lock.
pub struct Sweep(deadpool_postgres::ClientWrapper);

/// What the rows left after a sweep's deletes still name.
pub struct Retained {
    pub tasks: Vec<RetainedTask>,
    /// Checkpoint files, as prefixes ending in `/`.
    pub prefixes: Vec<String>,
}

/// A task, which keeps its input, and what else it still names.
pub struct RetainedTask {
    pub org: OrgId,
    pub model: ModelId,
    pub seq: Seq,
    pub request: RequestId,
    /// Its forward-backward output, while the result has not expired.
    pub output: Option<String>,
    /// The files a load read, while a trainer may replay the load.
    pub loaded: Option<String>,
}

impl Store {
    /// The sweep lock, or `None` while another server holds it.
    pub async fn try_sweep(&self) -> Result<Option<Sweep>, Report<MetaError>> {
        // Out of the pool, so the session that holds the lock ends with the
        // sweep, even one that fails partway.
        let client = deadpool_postgres::Object::take(self.client().await?);
        let locked = bounded(async {
            let row = client
                .query_one(include_str!("../sql/try_sweep_lock.sql"), &[])
                .await
                .change_context(MetaError::Query)?;
            Columns::get::<bool>(&row, "locked")
        })
        .await?;
        Ok(locked.then_some(Sweep(client)))
    }
}

impl Sweep {
    /// Deletes the tasks whose result expired `ttl` after it was recorded and
    /// that no trainer replays. Returns how many it deleted.
    pub async fn delete_expired_tasks(&self, ttl: Duration) -> Result<u64, Report<MetaError>> {
        bounded(async {
            self.0
                .execute(
                    include_str!("../sql/delete_expired_tasks.sql"),
                    &[&ttl.as_secs_f64()],
                )
                .await
                .change_context(MetaError::Query)
        })
        .await
    }

    /// Deletes the rows of servers that stopped `after` past their last
    /// renewal without deleting their own. Returns how many it deleted.
    pub async fn delete_dead_servers(&self, after: Duration) -> Result<u64, Report<MetaError>> {
        bounded(async {
            self.0
                .execute(
                    include_str!("../sql/delete_dead_servers.sql"),
                    &[&after.as_secs_f64()],
                )
                .await
                .change_context(MetaError::Query)
        })
        .await
    }

    /// Deletes the sessions that ended at least `after` ago, and their
    /// sampling sessions with them. Returns how many sessions it deleted.
    pub async fn delete_expired_sessions(&self, after: Duration) -> Result<u64, Report<MetaError>> {
        bounded(async {
            self.0
                .execute(
                    include_str!("../sql/delete_expired_sessions.sql"),
                    &[&after.as_secs_f64()],
                )
                .await
                .change_context(MetaError::Query)
        })
        .await
    }

    /// Deletes the checkpoints past their expiry. Returns how many it
    /// deleted.
    pub async fn delete_expired_checkpoints(&self) -> Result<u64, Report<MetaError>> {
        bounded(async {
            self.0
                .execute(include_str!("../sql/delete_expired_checkpoints.sql"), &[])
                .await
                .change_context(MetaError::Query)
        })
        .await
    }

    /// What every row still names, read in one snapshot, given results that
    /// expire `ttl` after they are recorded.
    pub async fn retained(&mut self, ttl: Duration) -> Result<Retained, Report<MetaError>> {
        bounded(async {
            let transaction = self
                .0
                .build_transaction()
                .isolation_level(tokio_postgres::IsolationLevel::RepeatableRead)
                .read_only(true)
                .start()
                .await
                .change_context(MetaError::Query)?;
            let tasks = transaction
                .query(
                    include_str!("../sql/select_retained_tasks.sql"),
                    &[&ttl.as_secs_f64()],
                )
                .await
                .change_context(MetaError::Query)?;
            let prefixes = transaction
                .query(include_str!("../sql/select_retained_prefixes.sql"), &[])
                .await
                .change_context(MetaError::Query)?;
            transaction
                .commit()
                .await
                .change_context(MetaError::Query)?;
            Ok(Retained {
                tasks: tasks.iter().map(retained_task).collect::<Result<_, _>>()?,
                prefixes: prefixes
                    .iter()
                    .map(|row| Columns::get(row, "prefix"))
                    .collect::<Result<_, _>>()?,
            })
        })
        .await
    }
}

// Seqs are stored as bigint; the cast round-trips.
fn retained_task(row: &impl Columns) -> Result<RetainedTask, Report<MetaError>> {
    let outcome: Option<Json<Outcome>> = row.get("outcome")?;
    let expired: bool = row.get("expired")?;
    let covered: bool = row.get("covered")?;
    let (output, loaded) = match outcome.map(|Json(outcome)| outcome) {
        Some(Outcome::ForwardBackward { output_key }) if !expired => (Some(output_key), None),
        Some(Outcome::LoadWeights { prefix }) if !covered => (None, Some(prefix)),
        _ => (None, None),
    };
    Ok(RetainedTask {
        org: OrgId(row.get("org_id")?),
        model: view::model_id(row, "model_id")?,
        seq: Seq(row.get::<i64>("seq")? as u64),
        request: RequestId(row.get("request_id")?),
        output,
        loaded,
    })
}

async fn bounded<T>(
    statement: impl Future<Output = Result<T, Report<MetaError>>>,
) -> Result<T, Report<MetaError>> {
    tokio::time::timeout(STATEMENT_TIMEOUT, statement)
        .await
        .change_context(MetaError::Unavailable)
        .attach(format!("no answer within {}s", STATEMENT_TIMEOUT.as_secs()))?
}
