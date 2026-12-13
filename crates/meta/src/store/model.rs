//! Models as created through the API. Lease and fencing state is in
//! [`super::lease`].

use std::time::Duration;

use error_stack::{Report, ResultExt};
use metrl_types::{Generation, Model, ModelId, OrgId, RequestId, Restore, Source, WorkerId};

use crate::view::{self, Columns};
use crate::{MetaError, Store};

/// A model whose trainer state a worker holds, with the generation and binding
/// epoch that bound it.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HeldModel {
    pub model: ModelId,
    pub generation: Generation,
    pub worker_epoch: u64,
}

fn load_weights_delay() -> Option<Duration> {
    // Chaos tests delay creating a model loaded from a checkpoint so a delete
    // and sweep can run between resolving the checkpoint and committing the
    // model row.
    fail::fail_point!("load_weights_delay_ms", |arg| {
        arg.and_then(|value| value.parse().ok())
            .map(Duration::from_millis)
    });
    None
}

/// What creating a model came to.
pub enum Created {
    /// The model that holds the id: this call's, or an earlier call's.
    Model(Box<Model>),
    /// No model of the org holds the id, and the org's models with a live
    /// session reach its `max_models`.
    AtLimit,
    /// No model of the org holds the id, and its session ended.
    SessionEnded,
}

impl Store {
    /// Creates the model unless a call with the same id already did.
    pub async fn create_model(&self, model: &Model) -> Result<Created, Report<MetaError>> {
        if model.source.is_some()
            && let Some(delay) = load_weights_delay()
        {
            tokio::time::sleep(delay).await;
        }
        let mut client = self.client().await?;
        let transaction = client
            .transaction()
            .await
            .change_context(MetaError::QUERY)?;
        transaction
            .execute(
                include_str!("../../sql/lock_org_quota.sql"),
                &[&"metrl_org_models", &model.org.0],
            )
            .await
            .change_context(MetaError::QUERY)?;
        let id = model.id.to_string();
        let source = model.source.as_ref();
        let row = transaction
            .query_one(
                include_str!("../../sql/create_model.sql"),
                &[
                    &id,
                    &model.org.0,
                    &model.id.session.0,
                    &model.request.0,
                    &model.base,
                    &model.base_revision,
                    &model.arch,
                    &model.tokenizer_id,
                    &(model.lora_rank as i32),
                    &(model.seed as i64),
                    &source.map(|source| &source.path),
                    &source.map(|source| &source.prefix),
                    &source.map(|source| source.restore == Restore::Adapter),
                    &source.map(|source| source.restore == Restore::State { optimizer: true }),
                ],
            )
            .await
            .change_context(MetaError::QUERY)?;
        let live: bool = Columns::get(&row, "live")?;
        // A separate statement, so its snapshot includes a concurrent insert
        // that the conflict waited for.
        let created = transaction
            .query_opt(
                include_str!("../../sql/select_model.sql"),
                &[&id, &model.org.0],
            )
            .await
            .change_context(MetaError::QUERY)?
            .as_ref()
            .map(self::model)
            .transpose()?;
        transaction
            .commit()
            .await
            .change_context(MetaError::QUERY)?;
        Ok(match created {
            Some(model) => Created::Model(Box::new(model)),
            None if live => Created::AtLimit,
            None => Created::SessionEnded,
        })
    }

    pub async fn model(
        &self, org: &OrgId, id: ModelId,
    ) -> Result<Option<Model>, Report<MetaError>> {
        self.client()
            .await?
            .query_opt(
                include_str!("../../sql/select_model.sql"),
                &[&id.to_string(), &org.0],
            )
            .await
            .change_context(MetaError::QUERY)?
            .as_ref()
            .map(model)
            .transpose()
    }

    /// The model that the `create_model` or `load_weights` call `request`
    /// created.
    pub async fn model_by_request(
        &self, org: &OrgId, request: RequestId,
    ) -> Result<Option<Model>, Report<MetaError>> {
        self.client()
            .await?
            .query_opt(
                include_str!("../../sql/select_model_by_request.sql"),
                &[&request.0, &org.0],
            )
            .await
            .change_context(MetaError::QUERY)?
            .as_ref()
            .map(model)
            .transpose()
    }

    /// Subset of `held` on `worker` whose trainer state is orphaned: the model
    /// was deleted, already ended, or moved to a newer generation or binding
    /// epoch whose recorded trainer is not `worker`.
    pub async fn stale_held_models(
        &self, worker: WorkerId, held: &[HeldModel],
    ) -> Result<Vec<HeldModel>, Report<MetaError>> {
        if held.is_empty() {
            return Ok(Vec::new());
        }
        let ids: Vec<String> = held.iter().map(|entry| entry.model.to_string()).collect();
        let generations: Vec<i64> = held.iter().map(|entry| entry.generation.0 as i64).collect();
        let epochs: Vec<i64> = held.iter().map(|entry| entry.worker_epoch as i64).collect();
        self.client()
            .await?
            .query(
                include_str!("../../sql/select_stale_held_models.sql"),
                &[&worker.0, &ids, &generations, &epochs],
            )
            .await
            .change_context(MetaError::QUERY)?
            .iter()
            .map(|row| {
                Ok(HeldModel {
                    model: view::model_id(row, "model_id")?,
                    generation: Generation(Columns::get::<i64>(row, "generation")? as u64),
                    worker_epoch: Columns::get::<i64>(row, "worker_epoch")? as u64,
                })
            })
            .collect()
    }
}

// Ranks and seeds are stored as signed integers; the casts round-trip.
fn model(row: &impl Columns) -> Result<Model, Report<MetaError>> {
    let source = match (
        row.get("source_path")?,
        row.get("source_prefix")?,
        row.get("source_adapter")?,
        row.get("source_optimizer")?,
    ) {
        (Some(path), Some(prefix), Some(adapter), Some(optimizer)) => {
            Some(Source {
                path,
                prefix,
                restore: view::restore(adapter, optimizer),
            })
        }
        _ => None,
    };
    Ok(Model {
        id: view::model_id(row, "id")?,
        org: OrgId(row.get("org_id")?),
        request: RequestId(row.get("request_id")?),
        base: row.get("base")?,
        base_revision: row.get("base_revision")?,
        arch: row.get("arch")?,
        tokenizer_id: row.get("tokenizer_id")?,
        lora_rank: row.get::<i32>("lora_rank")? as u32,
        seed: row.get::<i64>("seed")? as u64,
        source,
    })
}
