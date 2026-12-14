//! Model leases and the writes they fence. A server owns a model while its
//! lease runs; every write an owner makes names its generation and is
//! rejected once a newer generation took the model over.

use std::collections::BTreeMap;
use std::time::Duration;

use error_stack::{Report, ResultExt};
use metrl_types::{
    CheckpointKind, Generation, LoraLayers, ModelId, OrgId, Outcome, RequestId, Restore, Seq,
    ServerId, TaskInput, WorkerId,
};
use tokio_postgres::types::Json;

use crate::view::{self, Columns};
use crate::{MetaError, Store, store};

/// A model this server owns, as of its last lease renewal.
#[derive(Clone, Debug)]
pub struct Lease {
    pub model: ModelId,
    org: OrgId,
    pub generation: Generation,
    /// The newest binding epoch recorded within `generation`, reset to `0`
    /// whenever `generation` advances.
    pub worker_epoch: u64,
    pub applied: Seq,
    pub base: String,
    pub base_revision: String,
    pub lora_rank: u32,
    pub lora_layers: LoraLayers,
    pub seed: u64,
    /// The trainer that holds the model's state, recorded when an owner binds
    /// one; `None` until the first bind.
    pub worker: Option<WorkerId>,
    /// The checkpoint a model created by `load_weights` starts from. Until
    /// the model has an auto checkpoint, a trainer that builds its state
    /// loads this one and replays every applied task.
    pub source: Option<Load>,
    /// The model's session ended, so its owner ends it and runs no task.
    pub ended: bool,
}

/// What recording a task's outcome came to.
pub struct TaskRecord {
    /// False once a newer generation owns the model or its owner ended it.
    pub owned: bool,
    /// True when this call recorded the outcome; false when an earlier owner
    /// had already recorded it.
    pub recorded: bool,
}

/// What recording a save came to.
pub struct SaveRecord {
    /// False once a newer generation owns the model or its owner ended it.
    pub owned: bool,
    /// True when this call recorded the outcome; false when an earlier owner
    /// had already recorded it.
    pub recorded: bool,
    /// The name-taken outcome was recorded instead of the save.
    pub name_taken: bool,
}

/// What recording a timed-out missing seq as failed came to.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MissingTask {
    /// The missing seq is recorded as failed and `applied` includes it.
    Skipped,
    /// A task for this seq already exists in the log, so `applied` did not
    /// advance.
    Present,
    /// A newer generation owns the model or its owner ended it.
    Fenced,
}

impl Lease {
    pub fn org(&self) -> &OrgId {
        &self.org
    }
}

/// A checkpoint a trainer loads into a model.
#[derive(Clone, Debug)]
pub struct Load {
    pub prefix: String,
    pub restore: Restore,
}

/// A training state an owner saved on its own, outside the task log.
#[derive(Clone, Debug)]
pub struct AutoCheckpoint {
    /// The last seq the state reflects.
    pub seq: Seq,
    pub prefix: String,
}

/// A model its owner ended, as the owner locked it.
#[derive(Clone, Copy, Debug)]
pub struct Ended {
    /// The trainer that holds the model's state; `None` once none does.
    pub worker: Option<WorkerId>,
    /// True when this call marked the model ended; false when it had ended
    /// already.
    pub marked: bool,
}

/// The checkpoint a save task wrote. Its base, revision, and rank are the
/// model's.
pub struct NewCheckpoint<'a> {
    /// The save's request.
    pub id: RequestId,
    pub kind: CheckpointKind,
    pub name: Option<&'a str>,
    /// An unnamed sampler save that inflight sampling sessions move to.
    pub inflight: bool,
    /// Replaces the model's checkpoint of the same kind and name.
    pub overwrite: bool,
    pub prefix: &'a str,
    pub size_bytes: u64,
    pub ttl_seconds: Option<u64>,
    pub user_metadata: &'a BTreeMap<String, String>,
}

impl Store {
    /// Extends this server's leases by `ttl`, takes over the models handed to
    /// it and the free or expired ones it ranks first for, and hands each
    /// model it holds to the live server the model ranks first for. When
    /// `fenced` is set, also advances `generation` on models this server still
    /// holds, fencing writes in flight from actors it stopped. Returns every
    /// model it now owns.
    pub async fn renew_leases(
        &self, server: ServerId, ttl: Duration, fenced: bool,
    ) -> Result<Vec<Lease>, Report<MetaError>> {
        // Chaos tests stand for a server that must never own a model, such as
        // one whose view drops every commit and so would never see its tasks.
        fail::fail_point!("lease_skip_renewals", |_| Ok(Vec::new()));
        let rows = self
            .client()
            .await?
            .query(
                include_str!("../../sql/renew_leases.sql"),
                &[&server.0, &ttl.as_secs_f64(), &fenced],
            )
            .await
            .change_context(MetaError::QUERY)?;
        rows.iter().map(lease).collect()
    }

    /// Ends this server's leases now, so each model moves at the next renewal
    /// of the server it ranks first for instead of once its lease lapses.
    pub async fn release_leases(&self, server: ServerId) -> Result<(), Report<MetaError>> {
        store::bounded(async {
            self.client()
                .await?
                .execute(include_str!("../../sql/release_leases.sql"), &[&server.0])
                .await
                .change_context(MetaError::QUERY)
                .map(|_| ())
        })
        .await
    }

    /// The last seq the model applied, or `None` when the model is not in the
    /// org. Read on its own, because sweeps delete applied tasks.
    pub async fn applied(
        &self, org: &OrgId, model: ModelId,
    ) -> Result<Option<Seq>, Report<MetaError>> {
        self.client()
            .await?
            .query_opt(
                include_str!("../../sql/select_applied.sql"),
                &[&model.to_string(), &org.0],
            )
            .await
            .change_context(MetaError::QUERY)?
            .as_ref()
            // Seqs are stored as bigint; the cast round-trips.
            .map(|row| Columns::get::<i64>(row, "applied").map(|applied| Seq(applied as u64)))
            .transpose()
    }

    /// Records the trainer that holds the model's state at `worker_epoch`
    /// within the lease's generation. False once a newer generation owns the
    /// model or a newer binding epoch was already recorded.
    pub async fn record_worker(
        &self, lease: &Lease, worker: WorkerId, worker_epoch: u64,
    ) -> Result<bool, Report<MetaError>> {
        store::bounded(async {
            self.client()
                .await?
                .execute(
                    include_str!("../../sql/record_worker.sql"),
                    &[
                        &lease.model.to_string(),
                        &(lease.generation.0 as i64),
                        &worker.0,
                        &lease.org.0,
                        &(worker_epoch as i64),
                    ],
                )
                .await
                .change_context(MetaError::QUERY)
                .map(|updated| updated > 0)
        })
        .await
    }

    /// Records the outcome of a task that ran and advances `applied` to it.
    pub async fn complete_task(
        &self, lease: &Lease, seq: Seq, outcome: &Outcome,
    ) -> Result<TaskRecord, Report<MetaError>> {
        store::bounded(async {
            let row = self
                .client()
                .await?
                .query_one(
                    include_str!("../../sql/complete_task.sql"),
                    &[
                        &lease.model.to_string(),
                        &(lease.generation.0 as i64),
                        &(seq.0 as i64),
                        &Json(outcome),
                        &lease.org.0,
                    ],
                )
                .await
                .change_context(MetaError::QUERY)?;
            Ok(TaskRecord {
                owned: Columns::get(&row, "owned")?,
                recorded: Columns::get(&row, "recorded")?,
            })
        })
        .await
    }

    /// Records a finished save with the checkpoint it wrote and advances
    /// `applied` to it. When another of the model's checkpoints of the same
    /// kind holds the name and the save does not overwrite it, records
    /// `name_taken` instead and no checkpoint.
    pub async fn complete_save(
        &self, lease: &Lease, seq: Seq, saved: &Outcome, name_taken: &Outcome,
        checkpoint: &NewCheckpoint<'_>,
    ) -> Result<SaveRecord, Report<MetaError>> {
        // Sizes and ttls are stored as bigint; the casts round-trip.
        store::bounded(async {
            let row = self
                .client()
                .await?
                .query_one(
                    include_str!("../../sql/complete_save.sql"),
                    &[
                        &lease.model.to_string(),
                        &(lease.generation.0 as i64),
                        &(seq.0 as i64),
                        &Json(saved),
                        &Json(name_taken),
                        &lease.org.0,
                        &checkpoint.id.0,
                        &checkpoint.name,
                        &checkpoint.prefix,
                        &(checkpoint.size_bytes as i64),
                        &checkpoint.ttl_seconds.map(|ttl| ttl as i64),
                        &Json(checkpoint.user_metadata),
                        &view::kind_text(checkpoint.kind),
                        &checkpoint.overwrite,
                        &checkpoint.inflight,
                    ],
                )
                .await
                .change_context(MetaError::QUERY)?;
            Ok(SaveRecord {
                owned: Columns::get(&row, "owned")?,
                recorded: Columns::get(&row, "recorded")?,
                name_taken: Columns::get(&row, "name_taken")?,
            })
        })
        .await
    }

    /// Records an auto checkpoint the trainer wrote and drops all but it and
    /// the newest one before it. False once a newer generation owns the model.
    pub async fn record_auto_checkpoint(
        &self, lease: &Lease, checkpoint: &AutoCheckpoint,
    ) -> Result<bool, Report<MetaError>> {
        store::bounded(async {
            let row = self
                .client()
                .await?
                .query_one(
                    include_str!("../../sql/record_auto_checkpoint.sql"),
                    &[
                        &lease.model.to_string(),
                        &(lease.generation.0 as i64),
                        &(checkpoint.seq.0 as i64),
                        &lease.org.0,
                        &checkpoint.prefix,
                    ],
                )
                .await
                .change_context(MetaError::QUERY)?;
            Columns::get(&row, "owned")
        })
        .await
    }

    /// The model's newest auto checkpoint.
    pub async fn latest_auto_checkpoint(
        &self, lease: &Lease,
    ) -> Result<Option<AutoCheckpoint>, Report<MetaError>> {
        store::bounded(async {
            self.client()
                .await?
                .query_opt(
                    include_str!("../../sql/select_latest_auto_checkpoint.sql"),
                    &[&lease.model.to_string(), &lease.org.0],
                )
                .await
                .change_context(MetaError::QUERY)?
                .map(|row| {
                    Ok(AutoCheckpoint {
                        seq: Seq(Columns::get::<i64>(&row, "seq")? as u64),
                        prefix: Columns::get(&row, "prefix")?,
                    })
                })
                .transpose()
        })
        .await
    }

    /// Ends the model, so it takes no more tasks, and records `outcome` for
    /// each of its tasks still pending; a model that ended already is left as
    /// it is. `None` once a newer generation owns the model.
    pub async fn end_model(
        &self, lease: &Lease, outcome: &Outcome,
    ) -> Result<Option<Ended>, Report<MetaError>> {
        let model = lease.model.to_string();
        store::bounded(async {
            let mut client = self.client().await?;
            let transaction = client
                .transaction()
                .await
                .change_context(MetaError::QUERY)?;
            let Some(row) = transaction
                .query_opt(
                    include_str!("../../sql/lock_model_to_end.sql"),
                    &[&model, &(lease.generation.0 as i64), &lease.org.0],
                )
                .await
                .change_context(MetaError::QUERY)?
            else {
                return Ok(None);
            };
            let marked = !Columns::get::<bool>(&row, "ended")?;
            let ended = Ended {
                worker: Columns::get::<Option<_>>(&row, "worker_id")?.map(WorkerId),
                marked,
            };
            if marked {
                transaction
                    .execute(
                        include_str!("../../sql/end_model.sql"),
                        &[&model, &lease.org.0, &Json(outcome)],
                    )
                    .await
                    .change_context(MetaError::QUERY)?;
            }
            transaction
                .commit()
                .await
                .change_context(MetaError::QUERY)?;
            Ok(Some(ended))
        })
        .await
    }

    /// Records that `worker`, the ended model's trainer, dropped its state, so
    /// no server takes the model again. False once a newer generation owns the
    /// model or another trainer was recorded since.
    pub async fn record_released(
        &self, lease: &Lease, worker: WorkerId,
    ) -> Result<bool, Report<MetaError>> {
        store::bounded(async {
            self.client()
                .await?
                .execute(
                    include_str!("../../sql/record_released.sql"),
                    &[
                        &lease.model.to_string(),
                        &(lease.generation.0 as i64),
                        &lease.org.0,
                        &worker.0,
                    ],
                )
                .await
                .change_context(MetaError::QUERY)
                .map(|updated| updated > 0)
        })
        .await
    }

    /// Records a timed-out missing seq as failed and advances `applied` to it,
    /// unless a task for that seq is already in the log or a newer generation
    /// owns the model.
    pub async fn fail_missing_task(
        &self, lease: &Lease, seq: Seq, request: RequestId, outcome: &Outcome,
    ) -> Result<MissingTask, Report<MetaError>> {
        store::bounded(async {
            let row = self
                .client()
                .await?
                .query_one(
                    include_str!("../../sql/fail_missing_task.sql"),
                    &[
                        &lease.model.to_string(),
                        &(lease.generation.0 as i64),
                        &(seq.0 as i64),
                        &Json(outcome),
                        &lease.org.0,
                        &request.0,
                        &Json(&TaskInput::Missing),
                    ],
                )
                .await
                .change_context(MetaError::QUERY)?;
            let owned: bool = Columns::get(&row, "owned")?;
            let skipped: bool = Columns::get(&row, "skipped")?;
            Ok(if !owned {
                MissingTask::Fenced
            } else if skipped {
                MissingTask::Skipped
            } else {
                MissingTask::Present
            })
        })
        .await
    }
}

// Generations, seqs, and seeds are stored as bigint; the casts round-trip.
fn lease(row: &impl Columns) -> Result<Lease, Report<MetaError>> {
    Ok(Lease {
        model: view::model_id(row, "id")?,
        org: OrgId(row.get("org_id")?),
        generation: Generation(row.get::<i64>("generation")? as u64),
        worker_epoch: row.get::<i64>("worker_epoch")? as u64,
        applied: Seq(row.get::<i64>("applied")? as u64),
        base: row.get("base")?,
        base_revision: row.get("base_revision")?,
        lora_rank: row.get::<i32>("lora_rank")? as u32,
        lora_layers: view::lora_layers(row)?,
        seed: row.get::<i64>("seed")? as u64,
        worker: row.get::<Option<_>>("worker_id")?.map(WorkerId),
        source: match (
            row.get("source_prefix")?,
            row.get("source_adapter")?,
            row.get("source_optimizer")?,
        ) {
            (Some(prefix), Some(adapter), Some(optimizer)) => {
                Some(Load {
                    prefix,
                    restore: view::restore(adapter, optimizer),
                })
            }
            _ => None,
        },
        ended: row.get("ended")?,
    })
}
