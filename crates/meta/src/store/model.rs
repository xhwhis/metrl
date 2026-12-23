//! Models as created through the API. Lease and fencing state is in
//! [`super::lease`].

use std::collections::{BTreeMap, HashMap};
use std::time::{Duration, SystemTime};

use error_stack::{Report, ResultExt};
use metrl_types::{
    CheckpointKind, Generation, Model, ModelId, OrgId, RequestId, Restore, Source, WorkerId,
};
use tokio_postgres::types::Json;

use crate::store::CheckpointRecord;
use crate::view::{self, Columns};
use crate::{MetaError, Store, store};

/// A training run returned by `GET /training_runs` and
/// `GET /training_runs/{model_id}`.
#[derive(Clone, Debug)]
pub struct TrainingRunRecord {
    pub id: ModelId,
    pub org: OrgId,
    pub base: String,
    pub lora_rank: u32,
    pub last_request_at: SystemTime,
    pub last_checkpoint: Option<CheckpointRecord>,
    pub last_sampler_checkpoint: Option<CheckpointRecord>,
    pub user_metadata: BTreeMap<String, String>,
}

/// One offset-paginated page of an org's training runs.
#[derive(Clone, Debug)]
pub struct TrainingRunPage {
    pub runs: Vec<TrainingRunRecord>,
    pub total_count: u64,
}

/// A model whose trainer state a worker holds, with the generation and binding
/// epoch that bound it.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HeldModel {
    pub model: ModelId,
    pub generation: Generation,
    pub worker_epoch: u64,
}

/// An active model's recorded trainer and lease generation, used to place new
/// models onto the least-loaded trainer without double-counting in-process
/// picks.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BoundTrainer {
    pub worker: WorkerId,
    pub generation: Generation,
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
                    &Json(&model.user_metadata),
                    &model.lora_layers.mlp,
                    &model.lora_layers.attn,
                    &model.lora_layers.unembed,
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

    /// Returns one training run of `org` with its latest request time and
    /// latest live named training and sampler checkpoints.
    pub async fn training_run(
        &self, org: &OrgId, id: ModelId,
    ) -> Result<Option<TrainingRunRecord>, Report<MetaError>> {
        self.client()
            .await?
            .query_opt(
                include_str!("../../sql/select_training_run.sql"),
                &[&id.to_string(), &org.0],
            )
            .await
            .change_context(MetaError::QUERY)?
            .as_ref()
            .map(training_run_record)
            .transpose()
    }

    /// Lists one page of `org`'s training runs, newest first, along with the
    /// snapshot total count.
    pub async fn list_training_runs(
        &self, org: &OrgId, limit: u32, offset: u64,
    ) -> Result<TrainingRunPage, Report<MetaError>> {
        let mut client = self.client().await?;
        let transaction = store::read_snapshot(&mut client).await?;
        let count_row = transaction
            .query_one(include_str!("../../sql/count_training_runs.sql"), &[&org.0])
            .await
            .change_context(MetaError::QUERY)?;
        let total_count = Columns::get::<i64>(&count_row, "total")? as u64;
        let runs = transaction
            .query(
                include_str!("../../sql/select_training_runs.sql"),
                &[&org.0, &i64::from(limit), &(offset as i64)],
            )
            .await
            .change_context(MetaError::QUERY)?
            .iter()
            .map(training_run_record)
            .collect::<Result<Vec<_>, _>>()?;
        transaction
            .commit()
            .await
            .change_context(MetaError::QUERY)?;
        Ok(TrainingRunPage { runs, total_count })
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

    /// Models currently recorded on a trainer across the cluster (including
    /// ended models whose trainer has not released state yet), keyed by model
    /// so callers can merge local pending picks without double-counting.
    pub async fn active_model_workers(
        &self,
    ) -> Result<HashMap<ModelId, BoundTrainer>, Report<MetaError>> {
        store::bounded(async {
            self.client()
                .await?
                .query(
                    include_str!("../../sql/select_active_model_workers.sql"),
                    &[],
                )
                .await
                .change_context(MetaError::QUERY)?
                .iter()
                .map(|row| {
                    Ok((
                        view::model_id(row, "id")?,
                        BoundTrainer {
                            worker: WorkerId(Columns::get(row, "worker_id")?),
                            generation: Generation(Columns::get::<i64>(row, "generation")? as u64),
                        },
                    ))
                })
                .collect()
        })
        .await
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
    let Json(user_metadata): Json<BTreeMap<String, String>> = row.get("user_metadata")?;
    Ok(Model {
        id: view::model_id(row, "id")?,
        org: OrgId(row.get("org_id")?),
        request: RequestId(row.get("request_id")?),
        base: row.get("base")?,
        base_revision: row.get("base_revision")?,
        arch: row.get("arch")?,
        tokenizer_id: row.get("tokenizer_id")?,
        lora_rank: row.get::<i32>("lora_rank")? as u32,
        lora_layers: view::lora_layers(row)?,
        seed: row.get::<i64>("seed")? as u64,
        source,
        user_metadata,
    })
}

struct LateralColumns {
    id: &'static str,
    name: &'static str,
    base: &'static str,
    size_bytes: &'static str,
    user_metadata: &'static str,
    created_at: &'static str,
    expires_at: &'static str,
}

const TRAINING_CKPT: LateralColumns = LateralColumns {
    id: "tc_id",
    name: "tc_name",
    base: "tc_base",
    size_bytes: "tc_size_bytes",
    user_metadata: "tc_user_metadata",
    created_at: "tc_created_at",
    expires_at: "tc_expires_at",
};

const SAMPLER_CKPT: LateralColumns = LateralColumns {
    id: "sc_id",
    name: "sc_name",
    base: "sc_base",
    size_bytes: "sc_size_bytes",
    user_metadata: "sc_user_metadata",
    created_at: "sc_created_at",
    expires_at: "sc_expires_at",
};

fn lateral_checkpoint(
    row: &impl Columns, model: ModelId, kind: CheckpointKind, cols: &LateralColumns,
) -> Result<Option<CheckpointRecord>, Report<MetaError>> {
    let Some(id) = row.get(cols.id)? else {
        return Ok(None);
    };
    let Some(name): Option<String> = row.get(cols.name)? else {
        return Err(Report::new(MetaError::QUERY).attach("lateral checkpoint missing name"));
    };
    let Some(base): Option<String> = row.get(cols.base)? else {
        return Err(Report::new(MetaError::QUERY).attach("lateral checkpoint missing base"));
    };
    let Some(size_bytes): Option<i64> = row.get(cols.size_bytes)? else {
        return Err(Report::new(MetaError::QUERY).attach("lateral checkpoint missing size_bytes"));
    };
    let Some(Json(user_metadata)): Option<Json<BTreeMap<String, String>>> =
        row.get(cols.user_metadata)?
    else {
        return Err(
            Report::new(MetaError::QUERY).attach("lateral checkpoint missing user_metadata")
        );
    };
    let Some(created_at): Option<SystemTime> = row.get(cols.created_at)? else {
        return Err(Report::new(MetaError::QUERY).attach("lateral checkpoint missing created_at"));
    };
    Ok(Some(CheckpointRecord {
        id: RequestId(id),
        model,
        kind,
        name,
        base,
        size_bytes: size_bytes as u64,
        user_metadata,
        created_at,
        expires_at: row.get(cols.expires_at)?,
    }))
}

fn training_run_record(row: &impl Columns) -> Result<TrainingRunRecord, Report<MetaError>> {
    let id = view::model_id(row, "id")?;
    let Json(user_metadata): Json<BTreeMap<String, String>> = row.get("user_metadata")?;
    Ok(TrainingRunRecord {
        id,
        org: OrgId(row.get("org_id")?),
        base: row.get("base")?,
        lora_rank: row.get::<i32>("lora_rank")? as u32,
        last_request_at: row.get("last_request_at")?,
        last_checkpoint: lateral_checkpoint(row, id, CheckpointKind::Training, &TRAINING_CKPT)?,
        last_sampler_checkpoint: lateral_checkpoint(
            row,
            id,
            CheckpointKind::Sampler,
            &SAMPLER_CKPT,
        )?,
        user_metadata,
    })
}
