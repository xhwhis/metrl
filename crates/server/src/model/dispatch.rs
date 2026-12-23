//! Runs one task on a trainer and records its outcome, fenced by the
//! generation that dispatched it. A trainer that does not hold the model's
//! state starts from the newest auto checkpoint and runs the applied tasks
//! after it again. A trainer that already ran the task for an earlier
//! generation answers with the response it kept.

use std::collections::BTreeMap;
use std::time::{Duration, Instant};

use error_stack::Report;
use metrl_meta::{
    Answer, AutoCheckpoint, Lease, MetaError, MissingTask, NewCheckpoint, ReplacedCheckpoint,
    SaveRecord, Store, Task, TaskRecord, View,
};
use metrl_proto::worker::{
    self, BindRequest, CheckpointRequest, ExecuteRequest, bind_request, execute_request,
    execute_response,
};
use metrl_telemetry::metric;
use metrl_types::{
    AdamParams, CheckpointKind, ErrorCategory, Outcome, RequestId, Restore, Seq, TaskInput,
    WorkerId,
};
use tokio_util::sync::CancellationToken;
use tonic::{Code, Status};
use uuid::Uuid;

use crate::Workers;
use crate::registry::{Live, TrainerClaim};

/// Optimizer steps between auto checkpoints, so recovery replays about this
/// many steps and the tasks between them.
const CHECKPOINT_EVERY: usize = 20;

/// What a dispatched task needs from the actor that owns the model.
#[derive(Clone)]
pub(super) struct Owner {
    pub(super) lease: Lease,
    pub(super) store: Store,
    pub(super) view: View,
    pub(super) workers: Workers,
    pub(super) ended: CancellationToken,
}

/// The trainer this generation runs the model's tasks on.
pub(super) struct Binding {
    /// Holds the model's trainer placement credit in [`Workers`] until it
    /// switches trainers or the actor stops.
    worker: Option<TrainerClaim>,
    /// The trainer `models.worker_id` names, as this generation last read or
    /// recorded it. Tasks run only on a recorded trainer, so only its state
    /// follows the log; any other drops what it holds for the model.
    recorded: Option<WorkerId>,
    /// A trainer this generation sent a `Bind` to that is not recorded in
    /// `models.worker_id` yet, with that Bind's epoch, so an ending model
    /// still records and releases it.
    unrecorded: Option<(WorkerId, u64)>,
    /// The worker accepted this generation's Bind at `epoch`, and its state
    /// reflects every applied task.
    bound: bool,
    /// Per-generation binding epoch, incremented on every `Bind` so switching
    /// trainers within one generation fences older bindings and lets
    /// registration drop the previous trainer.
    epoch: u64,
    /// Optimizer steps applied after the newest auto checkpoint.
    steps: usize,
}

impl Binding {
    /// The recorded trainer, and the steps applied after the newest auto
    /// checkpoint. The view must hold every commit made before the lease was
    /// taken, so it shows every applied task and no others.
    pub(super) async fn new(owner: &Owner) -> Self {
        let lease = &owner.lease;
        let checkpoint = loop {
            match owner.store.latest_auto_checkpoint(lease).await {
                Ok(checkpoint) => break checkpoint,
                Err(report) => {
                    tracing::warn!(error = ?report, "cannot look up the newest auto checkpoint");
                    tokio::time::sleep(Duration::from_secs(1)).await;
                }
            }
        };
        let after = checkpoint
            .as_ref()
            .map_or(Seq(0), |checkpoint| checkpoint.seq);
        let steps = owner
            .view
            .tasks_after(lease.model, after)
            .iter()
            .filter(|task| matches!(task.outcome, Some(Outcome::OptimStep { .. })))
            .count();
        Self {
            worker: lease.worker.map(|worker| {
                owner
                    .workers
                    .claim_trainer(lease.model, lease.generation, worker)
            }),
            recorded: lease.worker,
            unrecorded: None,
            bound: false,
            epoch: lease.worker_epoch,
            steps,
        }
    }
}

pub(super) enum Finished {
    /// The task's outcome is recorded and `applied` advanced to it.
    Executed { seq: Seq, binding: Binding },
    /// The missing seq is recorded as failed and `applied` advanced to it.
    MissingFailed { seq: Seq },
    /// The missing seq had already entered the log and is now in the view.
    MissingArrived { seq: Seq, request: RequestId },
    /// The model's session ended, and any Bind in flight recorded its trainer.
    Ended,
    /// A newer generation owns the model.
    Fenced,
}

/// What recording a task's outcome came to.
enum Recorded {
    Done,
    /// Recorded as failed, as is a save whose name was taken.
    Failed,
    /// This generation owns the model, and an earlier owner had already
    /// recorded the task's outcome.
    Already,
    /// A newer generation owns the model, or its owner ended it; nothing was
    /// recorded.
    Fenced,
}

/// What one attempt to run the task came to.
enum Attempt {
    Done(Outcome),
    Retry { after: Duration },
    Ended,
    Fenced,
}

/// What the trainer is sent for the task.
enum Sent {
    /// Not resolved yet. Resolving reads the org's storage usage, which may
    /// have changed since a trainer ran the task for an earlier generation,
    /// so it waits until the bound trainer is known not to have run it.
    Unresolved,
    /// The bound trainer ran the task for an earlier generation and answers
    /// with the response it kept.
    Kept,
    Task(execute_request::Task),
}

/// Runs the task on the model's trainer until its outcome is recorded.
pub(super) async fn execute(owner: Owner, task: Task, mut binding: Binding) -> Finished {
    let queued = task.created_at.elapsed();
    let dispatched = Instant::now();
    let mut sent = Sent::Unresolved;
    let (outcome, recorded) = 'dispatch: loop {
        let outcome = loop {
            match attempt(&owner, &task, &mut sent, &mut binding).await {
                Attempt::Done(outcome) => break outcome,
                Attempt::Retry { after } => {
                    tokio::select! {
                        biased;
                        () = owner.ended.cancelled() => return end_dispatch(&owner, binding).await,
                        () = tokio::time::sleep(after) => {}
                    }
                }
                Attempt::Ended => return end_dispatch(&owner, binding).await,
                Attempt::Fenced => return Finished::Fenced,
            }
        };
        if let Outcome::Failed { category, message } = &outcome {
            tracing::info!(?category, message, "task failed");
            if *category == ErrorCategory::Server {
                tracing::Span::current().record("otel.status_code", "error");
            }
        }
        let executed = Instant::now();
        let has_objects = has_objects(&outcome);
        let recorded = loop {
            // Never commit a row pointing at objects that may have aged past
            // `sweep.grace` while database writes failed; ask the trainer to
            // refresh them first. The extra 5s ensures the worker's own
            // `UPLOAD_FRESH` check has also elapsed despite monotonic drift.
            if has_objects
                && executed.elapsed() >= metrl_config::UPLOAD_FRESH + Duration::from_secs(5)
            {
                tracing::warn!(
                    seq = task.seq.0,
                    "task outputs aged past upload freshness window before recording; refreshing"
                );
                continue 'dispatch;
            }
            let result = tokio::select! {
                biased;
                () = owner.ended.cancelled() => return end_dispatch(&owner, binding).await,
                result = record(&owner, &task, &outcome) => result,
            };
            match result {
                Ok(Recorded::Fenced) => return Finished::Fenced,
                Ok(recorded) => break recorded,
                Err(report) => {
                    tracing::warn!(error = ?report, "cannot record the task's outcome");
                    tokio::select! {
                        biased;
                        () = owner.ended.cancelled() => return end_dispatch(&owner, binding).await,
                        () = tokio::time::sleep(Duration::from_secs(1)) => {}
                    }
                }
            }
        };
        break (outcome, recorded);
    };
    // Timed only by the owner that recorded the outcome, so each task counts
    // once.
    if let Some(status) = match recorded {
        Recorded::Done => Some("done"),
        Recorded::Failed => Some("failed"),
        Recorded::Already | Recorded::Fenced => None,
    } {
        let kind = metric::task_kind(&task.input);
        metrics::histogram!(metric::TASK_QUEUE_SECONDS, "kind" => kind).record(queued);
        metrics::histogram!(metric::TASK_DURATION_SECONDS, "kind" => kind, "status" => status)
            .record(dispatched.elapsed());
    }
    if matches!(outcome, Outcome::OptimStep { .. }) {
        binding.steps += 1;
        // The next task waits, so the state is still the one after this step.
        if binding.steps >= CHECKPOINT_EVERY {
            let keep = tokio::select! {
                biased;
                () = owner.ended.cancelled() => return end_dispatch(&owner, binding).await,
                keep = save_checkpoint(&owner, &task, &mut binding) => keep,
            };
            if !keep {
                return Finished::Fenced;
            }
        }
    }
    Finished::Executed {
        seq: task.seq,
        binding,
    }
}

/// Whether recording `outcome` references objects written to the object store.
fn has_objects(outcome: &Outcome) -> bool {
    matches!(
        outcome,
        Outcome::ForwardBackward { .. }
            | Outcome::SaveWeightsForSampler { .. }
            | Outcome::SaveWeights { .. }
            | Outcome::SaveWeightsExternal { .. }
    )
}

/// Records any trainer a Bind was sent to before stopping for an ending model,
/// so the end step releases it too. False once a newer generation owns the
/// model.
pub(super) async fn record_unrecorded(owner: &Owner, binding: Binding) -> bool {
    let Some((worker, epoch)) = binding.unrecorded else {
        return true;
    };
    loop {
        match owner.store.record_worker(&owner.lease, worker, epoch).await {
            Ok(current) => return current,
            Err(report) => {
                tracing::warn!(error = ?report, "cannot record the ending model's trainer");
                tokio::time::sleep(Duration::from_secs(1)).await;
            }
        }
    }
}

async fn end_dispatch(owner: &Owner, binding: Binding) -> Finished {
    if record_unrecorded(owner, binding).await {
        Finished::Ended
    } else {
        Finished::Fenced
    }
}

/// Saves the trainer's state after the task as the model's newest auto
/// checkpoint. Retries transient call failures, including a save that outlasts
/// the worker call timeout, and database errors while the trainer stays
/// registered and this generation still owns the model. False once a newer
/// generation owns the model.
async fn save_checkpoint(owner: &Owner, task: &Task, binding: &mut Binding) -> bool {
    let lease = &owner.lease;
    let Some(worker) = binding
        .worker
        .as_ref()
        .filter(|_| binding.bound)
        .map(TrainerClaim::worker)
    else {
        return true;
    };
    let prefix = metrl_object::auto_checkpoint(&task.org, lease.model, task.seq, lease.generation);
    let request = CheckpointRequest {
        worker_id: worker.0.to_string(),
        model_id: lease.model.to_string(),
        generation: lease.generation.0,
        worker_epoch: binding.epoch,
        seq: task.seq.0,
        prefix: prefix.clone(),
        tenant: Some(tenant(owner)),
    };
    loop {
        let Some(mut live) = owner.workers.get(worker) else {
            return true;
        };
        match live.client.checkpoint(request.clone()).await {
            Ok(_) => break,
            Err(status) if status.code() == Code::Aborted => return false,
            Err(status)
                if matches!(
                    status.code(),
                    Code::Unavailable | Code::DeadlineExceeded | Code::Cancelled | Code::Unknown
                ) =>
            {
                tracing::warn!(%status, "retrying auto checkpoint");
                tokio::time::sleep(Duration::from_secs(1)).await;
            }
            Err(status) => {
                if status.code() == Code::FailedPrecondition {
                    binding.bound = false;
                }
                tracing::warn!(%status, "cannot save an auto checkpoint");
                metrics::counter!(metric::AUTO_CHECKPOINTS_TOTAL, "status" => "failed")
                    .increment(1);
                return true;
            }
        }
    }
    let uploaded = Instant::now();
    let checkpoint = AutoCheckpoint {
        seq: task.seq,
        prefix,
    };
    loop {
        // Give up once the uploaded files approach `sweep.grace` rather than
        // recording a prefix a sweep may have deleted; the next step tries
        // again.
        if uploaded.elapsed() >= metrl_config::UPLOAD_FRESH {
            tracing::warn!(
                seq = task.seq.0,
                "giving up on recording auto checkpoint past upload freshness window"
            );
            metrics::counter!(metric::AUTO_CHECKPOINTS_TOTAL, "status" => "failed").increment(1);
            return true;
        }
        match owner.store.record_auto_checkpoint(lease, &checkpoint).await {
            Ok(true) => {
                binding.steps = 0;
                metrics::counter!(metric::AUTO_CHECKPOINTS_TOTAL, "status" => "saved").increment(1);
                return true;
            }
            Ok(false) => return false,
            Err(report) => {
                tracing::warn!(error = ?report, "cannot record an auto checkpoint");
                tokio::time::sleep(Duration::from_secs(1)).await;
            }
        }
    }
}

/// What the trainer runs for the task, or the outcome of a task that cannot
/// run.
async fn request(owner: &Owner, task: &Task) -> Result<execute_request::Task, Outcome> {
    if storage_full(owner, task).await {
        return Err(Outcome::Failed {
            category: ErrorCategory::User,
            message: "the org's checkpoints hold its storage limit; delete some to save more"
                .to_owned(),
        });
    }
    let sent = match &task.input {
        TaskInput::ForwardBackward => forward_backward(owner, task),
        TaskInput::OptimStep(params) => optim_step(params),
        TaskInput::SaveWeightsForSampler { .. } => {
            execute_request::Task::SaveWeightsForSampler(worker::SaveAdapter {
                prefix: metrl_object::sampler_weights(
                    &task.org,
                    task.model,
                    task.request,
                    owner.lease.generation,
                ),
            })
        }
        TaskInput::SaveWeightsExternal { .. } => {
            execute_request::Task::SaveWeightsExternal(worker::SaveAdapter {
                prefix: metrl_object::external_weights(
                    &task.org,
                    task.model,
                    task.request,
                    owner.lease.generation,
                ),
            })
        }
        TaskInput::SaveWeights { .. } => {
            execute_request::Task::SaveState(worker::SaveState {
                prefix: metrl_object::weights(
                    &task.org,
                    task.model,
                    task.request,
                    owner.lease.generation,
                ),
            })
        }
        TaskInput::Missing => {
            return Err(Outcome::Failed {
                category: ErrorCategory::User,
                message: format!("seq {} was never received", task.seq.0),
            });
        }
    };
    Ok(sent)
}

/// Whether the task is a save and the org's live checkpoints already hold its
/// storage limit, excluding a checkpoint the save is overwriting. Checked
/// before the save runs, so its size is not known yet and saves running at
/// once may pass the limit together.
async fn storage_full(owner: &Owner, task: &Task) -> bool {
    let replacing = match &task.input {
        TaskInput::SaveWeights {
            name,
            overwrite: true,
            ..
        } => {
            Some(ReplacedCheckpoint {
                model: task.model,
                kind: CheckpointKind::Training,
                name,
            })
        }
        TaskInput::SaveWeights { .. }
        | TaskInput::SaveWeightsExternal { .. }
        | TaskInput::SaveWeightsForSampler { .. } => None,
        TaskInput::ForwardBackward | TaskInput::OptimStep(_) | TaskInput::Missing => {
            return false;
        }
    };
    loop {
        match owner.store.storage_full(&task.org, replacing).await {
            Ok(full) => return full,
            Err(report) => {
                tracing::warn!(error = ?report, "cannot look up the org's storage usage");
                tokio::time::sleep(Duration::from_secs(1)).await;
            }
        }
    }
}

/// What a trainer runs to apply an applied task again, or `None` for a task
/// that left the state as it was.
fn replayed(owner: &Owner, task: &Task) -> Option<execute_request::Task> {
    match (&task.input, task.outcome.as_ref()?) {
        (_, Outcome::Failed { .. })
        | (
            TaskInput::SaveWeightsForSampler { .. }
            | TaskInput::SaveWeights { .. }
            | TaskInput::SaveWeightsExternal { .. }
            | TaskInput::Missing,
            _,
        ) => None,
        (TaskInput::ForwardBackward, _) => Some(forward_backward(owner, task)),
        (TaskInput::OptimStep(params), _) => Some(optim_step(params)),
    }
}

fn forward_backward(owner: &Owner, task: &Task) -> execute_request::Task {
    execute_request::Task::ForwardBackward(worker::ForwardBackward {
        input_key: metrl_object::task_input(&task.org, task.model, task.seq, task.request),
        output_key: metrl_object::task_output(
            &task.org,
            task.model,
            task.seq,
            task.request,
            owner.lease.generation,
        ),
    })
}

fn optim_step(params: &AdamParams) -> execute_request::Task {
    execute_request::Task::OptimStep(worker::AdamParams {
        learning_rate: params.learning_rate,
        beta1: params.beta1,
        beta2: params.beta2,
        eps: params.eps,
        weight_decay: params.weight_decay,
        grad_clip_norm: params.grad_clip_norm,
    })
}

/// Tinker's external weights saves take no metadata.
static NO_METADATA: BTreeMap<String, String> = BTreeMap::new();

/// What a save that wrote its files records.
struct Save<'a> {
    checkpoint: NewCheckpoint<'a>,
    /// The failure recorded instead when the name is taken.
    taken: &'static str,
}

/// The save to record for a task's outcome; `None` for every other task.
fn saved<'a>(task: &'a Task, outcome: &'a Outcome) -> Option<Save<'a>> {
    let saved = match (&task.input, outcome) {
        (
            TaskInput::SaveWeightsForSampler {
                name,
                inflight,
                ttl_seconds,
                user_metadata,
                ..
            },
            Outcome::SaveWeightsForSampler { prefix, size_bytes },
        ) => {
            let checkpoint = NewCheckpoint {
                id: task.request,
                kind: CheckpointKind::Sampler,
                name: name.as_deref(),
                inflight: *inflight,
                overwrite: false,
                prefix,
                size_bytes: *size_bytes,
                ttl_seconds: *ttl_seconds,
                user_metadata,
            };
            Save {
                checkpoint,
                taken: "a sampler checkpoint of this model already has this name",
            }
        }
        (
            TaskInput::SaveWeights {
                name,
                overwrite,
                ttl_seconds,
                user_metadata,
            },
            Outcome::SaveWeights { prefix, size_bytes },
        ) => {
            let checkpoint = NewCheckpoint {
                id: task.request,
                kind: CheckpointKind::Training,
                name: Some(name),
                inflight: false,
                overwrite: *overwrite,
                prefix,
                size_bytes: *size_bytes,
                ttl_seconds: *ttl_seconds,
                user_metadata,
            };
            Save {
                checkpoint,
                taken: "a training checkpoint of this model already has this name; save with \
                        overwrite to replace it",
            }
        }
        (
            TaskInput::SaveWeightsExternal { name, ttl_seconds },
            Outcome::SaveWeightsExternal { prefix, size_bytes },
        ) => {
            let checkpoint = NewCheckpoint {
                id: task.request,
                kind: CheckpointKind::External,
                name: Some(name),
                inflight: false,
                overwrite: false,
                prefix,
                size_bytes: *size_bytes,
                ttl_seconds: *ttl_seconds,
                user_metadata: &NO_METADATA,
            };
            Save {
                checkpoint,
                taken: "an external weights checkpoint of this model already has this name",
            }
        }
        _ => return None,
    };
    Some(saved)
}

/// Records the outcome of a task that ran. A save that wrote its files also
/// records its checkpoint, in the same statement.
async fn record(
    owner: &Owner, task: &Task, outcome: &Outcome,
) -> Result<Recorded, Report<MetaError>> {
    let Some(Save { checkpoint, taken }) = saved(task, outcome) else {
        let recorded = owner
            .store
            .complete_task(&owner.lease, task.seq, outcome)
            .await?;
        return Ok(match recorded {
            TaskRecord { owned: false, .. } => Recorded::Fenced,
            TaskRecord {
                recorded: false, ..
            } => Recorded::Already,
            TaskRecord { .. } if matches!(outcome, Outcome::Failed { .. }) => Recorded::Failed,
            TaskRecord { .. } => Recorded::Done,
        });
    };
    let name_taken = Outcome::Failed {
        category: ErrorCategory::User,
        message: taken.to_owned(),
    };
    let recorded = owner
        .store
        .complete_save(&owner.lease, task.seq, outcome, &name_taken, &checkpoint)
        .await?;
    Ok(match recorded {
        SaveRecord { owned: false, .. } => Recorded::Fenced,
        SaveRecord {
            recorded: false, ..
        } => Recorded::Already,
        SaveRecord {
            name_taken: true, ..
        } => Recorded::Failed,
        SaveRecord { .. } => Recorded::Done,
    })
}

/// Records a timed-out missing seq as failed and advances `applied` to it,
/// retrying on database errors until it commits, a newer generation fences it,
/// or the model ends. If a task for that seq entered Postgres first, waits for
/// CDC to deliver it to the view so the scheduler can run it instead.
pub(super) async fn fail_missing(owner: Owner, seq: Seq) -> Finished {
    let outcome = Outcome::Failed {
        category: ErrorCategory::User,
        message: format!("seq {} was never received", seq.0),
    };
    let request = RequestId(Uuid::now_v7());
    let skipped = loop {
        let result = tokio::select! {
            biased;
            () = owner.ended.cancelled() => return Finished::Ended,
            result = owner.store.fail_missing_task(&owner.lease, seq, request, &outcome) => result,
        };
        match result {
            Ok(MissingTask::Skipped) => break true,
            Ok(MissingTask::Present) => break false,
            Ok(MissingTask::Fenced) => return Finished::Fenced,
            Err(report) => {
                tracing::warn!(error = ?report, seq = seq.0, "cannot record the missing task");
                tokio::select! {
                    biased;
                    () = owner.ended.cancelled() => return Finished::Ended,
                    () = tokio::time::sleep(Duration::from_secs(1)) => {}
                }
            }
        }
    };
    if skipped {
        tracing::info!(seq = seq.0, "failed missing seq after gap timeout");
        return Finished::MissingFailed { seq };
    }
    let mut view = owner.view.clone();
    loop {
        if let Some(task) = view.task(owner.lease.model, seq) {
            if task.outcome.is_some() {
                // Only another generation or an ended model records an outcome
                // here while this actor waited on `fail_missing`.
                return if owner.ended.is_cancelled() {
                    Finished::Ended
                } else {
                    Finished::Fenced
                };
            }
            return Finished::MissingArrived {
                seq,
                request: task.request,
            };
        }
        tokio::select! {
            biased;
            () = owner.ended.cancelled() => return Finished::Ended,
            () = view.changed() => {}
        }
    }
}

/// Returns the bound live trainer, or picks the least-loaded live trainer for
/// the model when it has no live trainer yet.
async fn resolve_trainer(owner: &Owner, binding: &mut Binding) -> Result<Live, Attempt> {
    if let Some(live) = binding
        .worker
        .as_ref()
        .and_then(|claim| owner.workers.get(claim.worker()))
    {
        return Ok(live);
    }
    // A trainer that is gone took the model's state with it; another one
    // rebuilds it.
    let active = tokio::select! {
        biased;
        () = owner.ended.cancelled() => return Err(Attempt::Ended),
        active = owner.store.active_model_workers() => {
            match active {
                Ok(active) => active,
                Err(report) => {
                    tracing::warn!(error = ?report, "cannot read active trainer loads");
                    return Err(Attempt::Retry {
                        after: Duration::from_secs(1),
                    });
                }
            }
        }
    };
    if owner.ended.is_cancelled() {
        return Err(Attempt::Ended);
    }
    let lease = &owner.lease;
    match owner.workers.pick_trainer(
        lease.model,
        lease.generation,
        &lease.base,
        &lease.base_revision,
        active,
    ) {
        Ok((live, claim)) => {
            binding.worker = Some(claim);
            binding.bound = false;
            Ok(live)
        }
        Err(report) => {
            tracing::warn!(error = ?report, "waiting for a trainer");
            Err(Attempt::Retry {
                after: Duration::from_secs(1),
            })
        }
    }
}

/// Binds the trainer if this generation has not, then runs the task on it.
async fn attempt(owner: &Owner, task: &Task, sent: &mut Sent, binding: &mut Binding) -> Attempt {
    if owner.ended.is_cancelled() {
        return Attempt::Ended;
    }
    let lease = &owner.lease;
    let mut live = match resolve_trainer(owner, binding).await {
        Ok(live) => live,
        Err(attempt) => return attempt,
    };
    if !binding.bound {
        let at = match bind(owner, &mut live, binding).await {
            Ok(at) => at,
            Err(attempt) => return attempt,
        };
        tokio::select! {
            biased;
            () = owner.ended.cancelled() => return Attempt::Ended,
            attempt = async {
                if at >= task.seq {
                    *sent = Sent::Kept;
                    None
                } else {
                    // A trainer that kept the response is gone.
                    if matches!(sent, Sent::Kept) {
                        *sent = Sent::Unresolved;
                    }
                    replay(owner, &mut live, at, task.seq, binding).await
                }
            } => {
                if let Some(attempt) = attempt {
                    return attempt;
                }
            }
        }
        binding.bound = true;
    }
    tokio::select! {
        biased;
        () = owner.ended.cancelled() => Attempt::Ended,
        attempt = async {
            let resolved = match sent {
                Sent::Kept => None,
                Sent::Task(resolved) => Some(resolved.clone()),
                Sent::Unresolved => {
                    match request(owner, task).await {
                        Ok(resolved) => {
                            *sent = Sent::Task(resolved.clone());
                            Some(resolved)
                        }
                        Err(outcome) => return Attempt::Done(outcome),
                    }
                }
            };
            let request = ExecuteRequest {
                worker_id: live.id.0.to_string(),
                model_id: lease.model.to_string(),
                generation: lease.generation.0,
                worker_epoch: binding.epoch,
                seq: task.seq.0,
                task: resolved,
                replay: false,
                tenant: Some(tenant(owner)),
            };
            run_attempt(owner, &mut live, request, binding).await
        } => attempt,
    }
}

/// The model's org at its current weight, which the trainer shares its
/// engine by.
fn tenant(owner: &Owner) -> worker::Tenant {
    let org = owner.lease.org();
    worker::Tenant {
        org_id: org.0.clone(),
        weight: owner.view.quotas(org).weight,
    }
}

/// Binds the model on the trainer and records it as the model's trainer.
/// Returns the last seq the trainer's state reflects.
async fn bind(owner: &Owner, live: &mut Live, binding: &mut Binding) -> Result<Seq, Attempt> {
    let lease = &owner.lease;
    // Read again rather than remembered: a recording whose answer was lost
    // may have committed, and sweeps delete the tasks the newest one covers,
    // which an older one would need to replay.
    let checkpoint = tokio::select! {
        biased;
        () = owner.ended.cancelled() => return Err(Attempt::Ended),
        checkpoint = owner.store.latest_auto_checkpoint(lease) => {
            match checkpoint {
                Ok(checkpoint) => checkpoint,
                Err(report) => {
                    tracing::warn!(error = ?report, "cannot look up the newest auto checkpoint");
                    return Err(Attempt::Retry {
                        after: Duration::from_secs(1),
                    });
                }
            }
        }
    };
    if owner.ended.is_cancelled() {
        return Err(Attempt::Ended);
    }
    // Loaded only by a trainer that does not hold the model yet, or rebuilds
    // it.
    let source = bind_source(lease, checkpoint.as_ref());
    binding.epoch += 1;
    let epoch = binding.epoch;
    let request = BindRequest {
        worker_id: live.id.0.to_string(),
        model_id: lease.model.to_string(),
        generation: lease.generation.0,
        worker_epoch: epoch,
        base: lease.base.clone(),
        lora_rank: lease.lora_rank,
        lora_layers: Some(worker::LoraLayers {
            mlp: lease.lora_layers.mlp,
            attn: lease.lora_layers.attn,
            unembed: lease.lora_layers.unembed,
        }),
        seed: lease.seed,
        revision: lease.base_revision.clone(),
        source,
        source_seq: checkpoint.as_ref().map_or(0, |checkpoint| checkpoint.seq.0),
        rebuild: binding.recorded != Some(live.id),
        tenant: Some(tenant(owner)),
    };
    let previous_unrecorded = binding.unrecorded;
    if binding.recorded != Some(live.id) || binding.unrecorded.is_some() {
        binding.unrecorded = Some((live.id, epoch));
    }
    // Not cancelled on `owner.ended`: once sent, the worker runs the Bind to
    // completion, so waiting lets `record_worker` record the trainer before
    // the end step releases it.
    let at = match live.client.bind(request).await {
        Ok(response) => Seq(response.into_inner().at),
        Err(status) => {
            // On these codes the worker left no new state for this Bind;
            // keep any earlier unrecorded trainer from a previous timed-out
            // Bind intact.
            if matches!(
                status.code(),
                Code::FailedPrecondition | Code::Aborted | Code::InvalidArgument
            ) {
                binding.unrecorded = previous_unrecorded;
            }
            if owner.ended.is_cancelled() {
                return Err(Attempt::Ended);
            }
            // Bind arguments were already checked at model creation, so the
            // engine rejecting them is a server failure, not the dispatched
            // task's fault.
            if status.code() == Code::InvalidArgument {
                tracing::error!(%status, "trainer rejected Bind as invalid");
                return Err(Attempt::Done(Outcome::Failed {
                    category: ErrorCategory::Server,
                    message: "the trainer rejected the model configuration".to_owned(),
                }));
            }
            return Err(rejected(&status, binding));
        }
    };
    match owner.store.record_worker(lease, live.id, epoch).await {
        Ok(true) => {
            binding.recorded = Some(live.id);
            binding.unrecorded = None;
            if owner.ended.is_cancelled() {
                return Err(Attempt::Ended);
            }
            Ok(at)
        }
        Ok(false) => Err(Attempt::Fenced),
        Err(report) => {
            tracing::warn!(error = ?report, "cannot record the model's trainer");
            if owner.ended.is_cancelled() {
                return Err(Attempt::Ended);
            }
            Err(Attempt::Retry {
                after: Duration::from_secs(1),
            })
        }
    }
}

/// The checkpoint a trainer starts from when building the model's state: the
/// newest auto checkpoint when one exists, else the model's own `load_weights`
/// source.
fn bind_source(lease: &Lease, checkpoint: Option<&AutoCheckpoint>) -> Option<bind_request::Source> {
    match checkpoint {
        Some(checkpoint) => {
            Some(bind_request::Source::State(worker::LoadState {
                prefix: checkpoint.prefix.clone(),
                optimizer: true,
            }))
        }
        None => {
            lease.source.as_ref().map(|source| {
                let prefix = source.prefix.clone();
                match source.restore {
                    Restore::State { optimizer } => {
                        bind_request::Source::State(worker::LoadState { prefix, optimizer })
                    }
                    Restore::Adapter => {
                        bind_request::Source::Adapter(worker::LoadAdapter { prefix })
                    }
                }
            })
        }
    }
}

/// Runs the applied tasks between `at`, the last seq the trainer's state
/// reflects, and `seq` again, so the state reflects every task before `seq`.
/// `None` once it does.
async fn replay(
    owner: &Owner, live: &mut Live, at: Seq, seq: Seq, binding: &mut Binding,
) -> Option<Attempt> {
    // Every task before `seq` is applied, but the view may not show this
    // generation's latest outcomes yet.
    let mut view = owner.view.clone();
    let expected = seq.0.saturating_sub(at.0 + 1);
    let since = Instant::now();
    let mut logged = false;
    let tasks = loop {
        let tasks: Vec<Task> = view
            .tasks_after(owner.lease.model, at)
            .into_iter()
            .take_while(|task| task.seq < seq)
            .collect();
        if tasks.len() as u64 == expected && tasks.iter().all(|task| task.outcome.is_some()) {
            break tasks;
        }
        // If a sweep already deleted tasks after `at`, a newer auto checkpoint
        // covers them; rebind from it instead of waiting forever.
        if (tasks.len() as u64) < expected && view.applied_through(since) {
            match owner.store.latest_auto_checkpoint(&owner.lease).await {
                Ok(Some(checkpoint)) if checkpoint.seq > at => {
                    binding.bound = false;
                    binding.recorded = None;
                    binding.steps = 0;
                    return Some(Attempt::Retry {
                        after: Duration::from_secs(1),
                    });
                }
                Ok(_) => {}
                Err(report) => {
                    tracing::warn!(error = ?report, "cannot look up the newest auto checkpoint");
                }
            }
        }
        if logged {
            tracing::debug!("waiting for the view to show the tasks to replay");
        } else {
            tracing::info!("waiting for the view to show the tasks to replay");
            logged = true;
        }
        view.changed().await;
    };
    if let Some(first) = tasks.first() {
        tracing::info!(
            from = first.seq.0,
            to = seq.0 - 1,
            "replaying tasks on a new trainer"
        );
    }
    for task in &tasks {
        let Some(sent) = replayed(owner, task) else {
            continue;
        };
        metrics::counter!(metric::TASK_REPLAYS_TOTAL).increment(1);
        let request = ExecuteRequest {
            worker_id: live.id.0.to_string(),
            model_id: owner.lease.model.to_string(),
            generation: owner.lease.generation.0,
            worker_epoch: binding.epoch,
            seq: task.seq.0,
            task: Some(sent),
            replay: true,
            tenant: Some(tenant(owner)),
        };
        match run(live, request, binding).await {
            Attempt::Done(Outcome::Failed { message, .. }) => {
                tracing::error!(seq = task.seq.0, message, "cannot replay a task");
                return Some(Attempt::Done(Outcome::Failed {
                    category: ErrorCategory::Server,
                    message: "the trainer that held this model's state is gone, and the state \
                              cannot be rebuilt"
                        .to_owned(),
                }));
            }
            Attempt::Done(_) => {}
            attempt @ (Attempt::Retry { .. } | Attempt::Ended | Attempt::Fenced) => {
                return Some(attempt);
            }
        }
    }
    None
}

/// Runs one task on the bound trainer.
async fn run(live: &mut Live, request: ExecuteRequest, binding: &mut Binding) -> Attempt {
    match live.client.execute(request).await {
        Ok(response) => Attempt::Done(outcome(response.into_inner())),
        Err(status) => rejected(&status, binding),
    }
}

/// Runs the task on the bound trainer as [`run`] does, and records the
/// attempt and what the trainer answered. A record that fails is logged and
/// skipped: the history may miss an attempt, but the task still runs. Sent
/// one after the other, the two records added about 3ms to a task.
async fn run_attempt(
    owner: &Owner, live: &mut Live, request: ExecuteRequest, binding: &mut Binding,
) -> Attempt {
    let seq = Seq(request.seq);
    let worker = live.id;
    // Recorded while the trainer runs the task, so the record adds no round
    // trip before it.
    let (started, executed) = tokio::join!(
        owner.store.start_attempt(&owner.lease, seq, worker),
        live.client.execute(request),
    );
    let started = started
        .inspect_err(|report| tracing::warn!(error = ?report, "cannot record the attempt"))
        .ok();
    let (attempt, answer) = match executed {
        Ok(response) => {
            let outcome = outcome(response.into_inner());
            let answer = match outcome {
                Outcome::Failed { .. } => Answer::Failed,
                _ => Answer::Done,
            };
            (Attempt::Done(outcome), answer)
        }
        Err(status) => {
            let answer = Answer::Error(format!("{:?}: {}", status.code(), status.message()));
            (rejected(&status, binding), answer)
        }
    };
    if let Some(id) = started
        && let Err(report) = owner
            .store
            .end_attempt(&owner.lease, seq, id, &answer)
            .await
    {
        tracing::warn!(error = ?report, "cannot record what the trainer answered");
    }
    attempt
}

/// What a trainer call that returned an error comes to.
fn rejected(status: &Status, binding: &mut Binding) -> Attempt {
    tracing::warn!(%status, "trainer call failed");
    match status.code() {
        Code::Unavailable | Code::DeadlineExceeded | Code::Cancelled | Code::Unknown => {
            Attempt::Retry {
                after: Duration::from_secs(1),
            }
        }
        // A newer generation or a later seq has run on the worker, so this
        // generation no longer owns the model.
        Code::Aborted => Attempt::Fenced,
        // The worker has not seen this generation's Bind, or another worker
        // now answers at its address.
        Code::FailedPrecondition => {
            binding.bound = false;
            Attempt::Retry {
                after: Duration::from_secs(1),
            }
        }
        Code::InvalidArgument => {
            Attempt::Done(Outcome::Failed {
                category: ErrorCategory::User,
                message: status.message().to_owned(),
            })
        }
        _ => {
            Attempt::Done(Outcome::Failed {
                category: ErrorCategory::Server,
                message: "the trainer failed".to_owned(),
            })
        }
    }
}

fn outcome(response: worker::ExecuteResponse) -> Outcome {
    match response.outcome {
        Some(execute_response::Outcome::ForwardBackward(done)) => {
            Outcome::ForwardBackward {
                output_key: done.output_key,
                size_bytes: done.size_bytes,
            }
        }
        Some(execute_response::Outcome::OptimStep(done)) => {
            Outcome::OptimStep {
                metrics: done.metrics.into_iter().collect(),
            }
        }
        Some(execute_response::Outcome::SaveWeightsForSampler(done)) => {
            Outcome::SaveWeightsForSampler {
                prefix: done.prefix,
                size_bytes: done.size_bytes,
            }
        }
        Some(execute_response::Outcome::SaveState(done)) => {
            Outcome::SaveWeights {
                prefix: done.prefix,
                size_bytes: done.size_bytes,
            }
        }
        Some(execute_response::Outcome::SaveWeightsExternal(done)) => {
            Outcome::SaveWeightsExternal {
                prefix: done.prefix,
                size_bytes: done.size_bytes,
            }
        }
        Some(execute_response::Outcome::Failed(failed)) => {
            Outcome::Failed {
                category: match failed.category() {
                    worker::ErrorCategory::User => ErrorCategory::User,
                    worker::ErrorCategory::Server | worker::ErrorCategory::Unspecified => {
                        ErrorCategory::Server
                    }
                },
                message: failed.message,
            }
        }
        None => {
            Outcome::Failed {
                category: ErrorCategory::Server,
                message: "the trainer returned no outcome".to_owned(),
            }
        }
    }
}
