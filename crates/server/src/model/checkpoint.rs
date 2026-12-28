//! Background auto-checkpoint staging, upload flushing, and Postgres
//! recording for a model actor.

use std::time::{Duration, Instant};

use metrl_meta::{AutoCheckpoint, Lease, Store};
use metrl_proto::worker::{self, CheckpointRequest};
use metrl_telemetry::metric;
use metrl_types::{OrgId, Seq, WorkerId};
use tokio_util::sync::CancellationToken;
use tonic::Code;

use crate::Workers;

/// An auto checkpoint snapshotted on `worker` and waiting for background
/// encoding, upload, and database recording.
pub(super) struct StagedCheckpoint {
    pub(super) seq: Seq,
    worker: WorkerId,
    epoch: u64,
    prefix: String,
    steps: usize,
}

/// Outcome of the background upload and recording of a [`StagedCheckpoint`].
#[derive(Clone, Copy)]
pub(super) enum CheckpointDone {
    /// Recorded in Postgres; credit `steps` off `Binding::steps`.
    Saved { steps: usize },
    /// Could not finish (worker lost, rejected, or freshness elapsed); a later
    /// optimizer step will stage a new checkpoint.
    Failed,
    /// The model's session ended before the checkpoint finished.
    Ended,
    /// A newer generation owns the model.
    Fenced,
}

/// Outcome of staging a synchronous snapshot on the bound trainer.
pub(super) enum StageOutcome {
    Staged(StagedCheckpoint),
    /// The worker rejected the snapshot with `FailedPrecondition`; the caller
    /// must clear its `bound` flag.
    Unbound,
    Skipped,
    Fenced,
}

/// Parameters describing the bound trainer and optimizer progress to stage.
pub(super) struct StageInput<'a> {
    pub(super) lease: &'a Lease,
    pub(super) workers: &'a Workers,
    pub(super) org: &'a OrgId,
    pub(super) seq: Seq,
    pub(super) worker: WorkerId,
    pub(super) epoch: u64,
    pub(super) steps: usize,
    pub(super) tenant: worker::Tenant,
}

/// Snapshots the trainer's state at `input.seq` on the bound worker and stages
/// it for background upload. Retries transient call failures while the trainer
/// stays registered and this generation still owns the model.
pub(super) async fn stage(input: StageInput<'_>) -> StageOutcome {
    let prefix = metrl_object::auto_checkpoint(
        input.org,
        input.lease.model,
        input.seq,
        input.lease.generation,
    );
    let request = CheckpointRequest {
        worker_id: input.worker.0.to_string(),
        model_id: input.lease.model.to_string(),
        generation: input.lease.generation.0,
        worker_epoch: input.epoch,
        seq: input.seq.0,
        prefix: prefix.clone(),
        tenant: Some(input.tenant.clone()),
    };
    loop {
        let Some(mut live) = input.workers.get(input.worker) else {
            return StageOutcome::Skipped;
        };
        match live.client.stage_checkpoint(request.clone()).await {
            Ok(_) => {
                return StageOutcome::Staged(StagedCheckpoint {
                    seq: input.seq,
                    worker: input.worker,
                    epoch: input.epoch,
                    prefix,
                    steps: input.steps,
                });
            }
            Err(status) if status.code() == Code::Aborted => return StageOutcome::Fenced,
            Err(status)
                if matches!(
                    status.code(),
                    Code::Unavailable | Code::DeadlineExceeded | Code::Cancelled | Code::Unknown
                ) =>
            {
                tracing::warn!(%status, "retrying auto checkpoint snapshot");
                tokio::time::sleep(Duration::from_secs(1)).await;
            }
            Err(status) => {
                tracing::warn!(%status, "cannot stage an auto checkpoint");
                metrics::counter!(metric::AUTO_CHECKPOINTS_TOTAL, "status" => "failed")
                    .increment(1);
                return if status.code() == Code::FailedPrecondition {
                    StageOutcome::Unbound
                } else {
                    StageOutcome::Skipped
                };
            }
        }
    }
}

/// Flushes a previously staged auto checkpoint to the object store and records
/// it in Postgres, running concurrently with subsequent tasks on the model.
pub(super) async fn finish(
    lease: Lease, store: Store, workers: Workers, ended: CancellationToken, tenant: worker::Tenant,
    staged: StagedCheckpoint,
) -> CheckpointDone {
    let request = CheckpointRequest {
        worker_id: staged.worker.0.to_string(),
        model_id: lease.model.to_string(),
        generation: lease.generation.0,
        worker_epoch: staged.epoch,
        seq: staged.seq.0,
        prefix: staged.prefix.clone(),
        tenant: Some(tenant),
    };
    loop {
        if ended.is_cancelled() {
            return CheckpointDone::Ended;
        }
        let Some(mut live) = workers.get(staged.worker) else {
            return CheckpointDone::Failed;
        };
        let result = tokio::select! {
            biased;
            () = ended.cancelled() => return CheckpointDone::Ended,
            result = live.client.flush_checkpoint(request.clone()) => result,
        };
        match result {
            Ok(_) => break,
            Err(status) if status.code() == Code::Aborted => return CheckpointDone::Fenced,
            Err(status)
                if matches!(
                    status.code(),
                    Code::Unavailable | Code::DeadlineExceeded | Code::Cancelled | Code::Unknown
                ) =>
            {
                tracing::warn!(%status, "retrying auto checkpoint upload");
                tokio::select! {
                    biased;
                    () = ended.cancelled() => return CheckpointDone::Ended,
                    () = tokio::time::sleep(Duration::from_secs(1)) => {}
                }
            }
            Err(status) => {
                tracing::warn!(%status, "cannot save an auto checkpoint");
                metrics::counter!(metric::AUTO_CHECKPOINTS_TOTAL, "status" => "failed")
                    .increment(1);
                return CheckpointDone::Failed;
            }
        }
    }
    let uploaded = Instant::now();
    let checkpoint = AutoCheckpoint {
        seq: staged.seq,
        prefix: staged.prefix,
    };
    loop {
        // Give up once the uploaded files approach `sweep.grace` rather than
        // recording a prefix a sweep may have deleted; the next step tries
        // again.
        if uploaded.elapsed() >= metrl_config::UPLOAD_FRESH {
            tracing::warn!(
                seq = staged.seq.0,
                "giving up on recording auto checkpoint past upload freshness window"
            );
            metrics::counter!(metric::AUTO_CHECKPOINTS_TOTAL, "status" => "failed").increment(1);
            return CheckpointDone::Failed;
        }
        let result = tokio::select! {
            biased;
            () = ended.cancelled() => return CheckpointDone::Ended,
            result = store.record_auto_checkpoint(&lease, &checkpoint) => result,
        };
        match result {
            Ok(true) => {
                metrics::counter!(metric::AUTO_CHECKPOINTS_TOTAL, "status" => "saved").increment(1);
                return CheckpointDone::Saved {
                    steps: staged.steps,
                };
            }
            Ok(false) => return CheckpointDone::Fenced,
            Err(report) => {
                tracing::warn!(error = ?report, "cannot record an auto checkpoint");
                tokio::select! {
                    biased;
                    () = ended.cancelled() => return CheckpointDone::Ended,
                    () = tokio::time::sleep(Duration::from_secs(1)) => {}
                }
            }
        }
    }
}
