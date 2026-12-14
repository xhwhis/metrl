//! Trainer state this worker holds for each bound model, and the tasks that
//! change it. Each model runs one call at a time.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;
use std::time::{Duration, Instant};

use bytes::Bytes;
use error_stack::Report;
use metrl_error::ErrorKind;
use metrl_object::ObjectError;
use metrl_proto::worker::{
    self, BindRequest, CheckpointRequest, ExecuteRequest, ExecuteResponse, ForwardBackwardDone,
    OptimStepDone, ReleaseRequest, SaveAdapterDone, SaveStateDone, TaskFailed, bind_request,
    execute_request, execute_response,
};
use metrl_telemetry::metric;
use metrl_types::{AdamParams, Generation, LoraLayers, ModelId, Seq};

use crate::gate::{self, Gate};
use crate::sync::{self, AsyncMutex, Mutex, OwnedMutexGuard};
use crate::{Trainer, WorkerError, adapter, state, tinker};

/// The server's worker client gives up after 30 seconds. A call that waits
/// longer for the model's slot answers `Unavailable` before then, so the
/// server retries instead of holding the call. Engine calls are never cut
/// short: an abandoned call keeps running in the engine, so the slot stays
/// held until it returns and a retry finds its response.
const SLOT_WAIT: Duration = Duration::from_secs(25);

type Slot = Arc<AsyncMutex<Option<Bound>>>;

/// Per-model slot table. The outer lock only finds a model's slot; the slot's
/// own lock is held across engine calls. A slot stays while it holds state or
/// a call waits for it.
#[derive(Default)]
struct Slots(Mutex<HashMap<ModelId, Slot>>);

impl Slots {
    /// The model's slot, added empty if the model has none.
    fn slot(&self, model: ModelId) -> Slot {
        let mut models = self.0.lock();
        let slot = Arc::clone(models.entry(model).or_default());
        metrics::gauge!(metric::TRAINER_MODELS).set(models.len() as f64);
        slot
    }

    /// The slot of a model this worker may hold state for. A model without
    /// one was never bound here, or was released.
    fn bound_slot(&self, model: ModelId) -> Result<Slot, Report<WorkerError>> {
        self.0
            .lock()
            .get(&model)
            .cloned()
            .ok_or_else(|| Report::new(WorkerError::unbound()))
    }

    async fn hold(&self, model: ModelId, slot: Slot) -> Result<Held<'_>, Report<WorkerError>> {
        let mut waiting = Waiting {
            models: self,
            model,
            slot: Some(Arc::clone(&slot)),
        };
        let guard = sync::timeout(SLOT_WAIT, slot.lock_owned())
            .await
            .map_err(|error| Report::new(WorkerError::unavailable()).attach(error))?;
        Ok(Held {
            models: self,
            model,
            guard: Some(guard),
            slot: waiting.slot.take(),
        })
    }

    /// Drops `slot` under the map lock and removes the model's entry when no
    /// other call holds `slot` and it holds no state. Dropping the caller's
    /// handle under the lock guarantees the last caller to leave sees
    /// `strong_count == 1`.
    fn prune(&self, model: ModelId, slot: Slot) {
        let mut models = self.0.lock();
        let ptr = Arc::as_ptr(&slot);
        drop(slot);
        let empty = models.get(&model).is_some_and(|entry| {
            Arc::as_ptr(entry) == ptr
                && Arc::strong_count(entry) == 1
                && entry.try_lock().is_ok_and(|guard| guard.is_none())
        });
        if empty {
            models.remove(&model);
            metrics::gauge!(metric::TRAINER_MODELS).set(models.len() as f64);
        }
    }

    fn held_models(&self) -> Vec<HeldModel> {
        self.0
            .lock()
            .iter()
            .filter_map(|(&model, slot)| {
                let guard = slot.try_lock().ok()?;
                guard.as_ref().map(|bound| {
                    HeldModel {
                        model,
                        generation: bound.generation,
                        worker_epoch: bound.worker_epoch,
                    }
                })
            })
            .collect()
    }
}

pub(crate) struct Training<T> {
    trainer: T,
    object: metrl_object::Store,
    /// Taken around each engine call while the slot is held, so a call never
    /// holds a place while it waits for a slot or for the object store.
    gate: Arc<Gate>,
    models: Slots,
}

/// A model's slot, held by one call. Dropping it drops the slot too once it
/// holds no state and no other call waits for it.
struct Held<'a> {
    models: &'a Slots,
    model: ModelId,
    /// `Some` until [`Drop`] releases it before checking whether the slot is
    /// empty and unshared.
    guard: Option<OwnedMutexGuard<Option<Bound>>>,
    slot: Option<Slot>,
}

impl Held<'_> {
    fn state(&mut self) -> &mut Option<Bound> {
        self.guard.as_mut().expect("held until Drop")
    }
}

impl Drop for Held<'_> {
    fn drop(&mut self) {
        let (Some(guard), Some(slot)) = (self.guard.take(), self.slot.take()) else {
            return;
        };
        // Even a call that leaves state behind prunes: a guard frees the lock
        // before its handle, so a Release that took the lock in between may
        // still have counted that handle and left the slot behind.
        drop(guard);
        self.models.prune(self.model, slot);
    }
}

/// Removes an empty, unshared slot if `hold` times out or is cancelled.
struct Waiting<'a> {
    models: &'a Slots,
    model: ModelId,
    slot: Option<Slot>,
}

impl Drop for Waiting<'_> {
    fn drop(&mut self) {
        if let Some(slot) = self.slot.take() {
            self.models.prune(self.model, slot);
        }
    }
}

/// A model whose trainer state this worker holds, with the generation and
/// binding epoch that bound it.
pub(crate) struct HeldModel {
    pub(crate) model: ModelId,
    pub(crate) generation: Generation,
    pub(crate) worker_epoch: u64,
}

/// A model whose trainer state lives on this worker.
struct Bound {
    generation: Generation,
    /// Per-generation binding epoch from the `Bind` that established or
    /// refreshed this state.
    worker_epoch: u64,
    /// The org and weight that bound it, reused if registration reconciles an
    /// orphaned state.
    tenant: worker::Tenant,
    /// Named in a saved adapter's config.
    base: String,
    /// Tokens a datum may hold, as this worker serves the base.
    max_context_length: u32,
    /// The last seq the state reflected when this worker created it.
    start: Seq,
    /// The last task that ran, so a repeated call returns its response
    /// instead of applying it twice.
    last: Option<Ran>,
    /// The last auto checkpoint saved at `at()`, so a repeated `Checkpoint`
    /// call after a server timeout writes any remaining files and returns
    /// without calling the engine again.
    checkpointed: Option<Checkpointed>,
}

impl Bound {
    /// The last seq the model's state reflects.
    fn at(&self) -> Seq {
        self.last.as_ref().map_or(self.start, |last| last.seq)
    }
}

/// A task the engine ran, kept as soon as the engine returns so that nothing
/// after it can make a retry run the task again.
struct Ran {
    seq: Seq,
    response: ExecuteResponse,
    uploads: UploadState,
}

/// An auto checkpoint the engine saved, kept until the next task advances
/// `Bound::at()`.
struct Checkpointed {
    seq: Seq,
    prefix: String,
    uploads: UploadState,
}

/// How a task's or auto checkpoint's object-store outputs are tracked across
/// retries. Keeping the full list until every file lands lets a retry past
/// [`upload_fresh`] rewrite from the first file before a sweep deletes earlier
/// ones.
enum UploadState {
    /// No outputs to write (or dropped on replay or permanent rejection).
    None,
    /// Outputs not all written yet, in write order.
    Pending {
        outputs: Vec<Output>,
        next: usize,
        /// When `outputs[0]` started writing in the current pass.
        first_put: Option<Instant>,
    },
    /// Every output landed starting at `first_put`. `kept` holds the single
    /// forward-backward output so a stale repeat can rewrite it without
    /// running the engine again; saves leave it `None` and re-read the engine.
    Written {
        first_put: Instant,
        kept: Option<Output>,
    },
}

impl UploadState {
    fn pending(outputs: Vec<Output>) -> Self {
        if outputs.is_empty() {
            Self::None
        } else {
            Self::Pending {
                outputs,
                next: 0,
                first_put: None,
            }
        }
    }
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum AfterUpload {
    /// Free output bytes once every file lands; stale repeats re-read the
    /// engine.
    Drop,
    /// Keep the single output after upload so a stale repeat can rewrite it
    /// without running the engine again.
    Keep,
}

enum FlushError {
    /// Object store permanently rejected the write.
    Rejected(Report<ObjectError>),
    /// Transient write failure or upload outlasted [`upload_fresh`]; retryable.
    Retry(Report<WorkerError>),
}

/// How to regenerate a completed save's files on a stale kept-response repeat.
enum Refresh {
    State(String),
    Adapter(String),
}

fn upload_fresh() -> Duration {
    // Chaos tests shorten the freshness window so a multi-file upload retry
    // crosses it in seconds instead of waiting minutes.
    fail::fail_point!("worker_upload_fresh_ms", |arg| {
        arg.and_then(|value| value.parse().ok())
            .map_or(metrl_config::UPLOAD_FRESH, Duration::from_millis)
    });
    metrl_config::UPLOAD_FRESH
}

fn checkpoint_delay() -> Option<Duration> {
    // Chaos tests delay an auto checkpoint past the server's 30s worker call
    // timeout to prove retries finish and record it instead of timing out
    // again.
    fail::fail_point!("checkpoint_delay_ms", |arg| {
        arg.and_then(|value| value.parse().ok())
            .map(Duration::from_millis)
    });
    None
}

/// Result of running a task in the worker, before its outputs are written.
struct Executed {
    ran: Ran,
    /// True when the engine already mutated the model's state before a worker
    /// check rejected the result, so the state no longer matches the task log.
    state_dirty: bool,
}

struct TaskFailure {
    report: Report<WorkerError>,
    state_dirty: bool,
}

fn inject_non_finite_metric() -> bool {
    // Chaos tests inject a non-finite metric after the engine stepped, so the
    // worker must drop the diverged state instead of keeping it.
    fail::fail_point!("worker_non_finite_metric", |_| true);
    false
}

struct Output {
    key: String,
    body: Bytes,
}

impl<T: Trainer> Training<T> {
    pub(crate) fn new(trainer: T, object: metrl_object::Store, gate: Arc<Gate>) -> Self {
        metrics::gauge!(metric::TRAINER_MODELS).set(0.0);
        Self {
            trainer,
            object,
            gate,
            models: Slots::default(),
        }
    }

    fn slot(&self, model: ModelId) -> Slot {
        self.models.slot(model)
    }

    fn bound_slot(&self, model: ModelId) -> Result<Slot, Report<WorkerError>> {
        self.models.bound_slot(model)
    }

    async fn hold(&self, model: ModelId, slot: Slot) -> Result<Held<'_>, Report<WorkerError>> {
        self.models.hold(model, slot).await
    }

    /// Returns the last seq the model's state reflects. `max_context_length`
    /// is the base's, as this worker serves it.
    pub(crate) async fn bind(
        &self, request: BindRequest, max_context_length: u32,
    ) -> Result<Seq, Report<WorkerError>> {
        let model = model_id(&request.model_id)?;
        let tenant = gate::tenant(request.tenant.as_ref())?;
        let lora_layers = request
            .lora_layers
            .map(|layers| {
                LoraLayers {
                    mlp: layers.mlp,
                    attn: layers.attn,
                    unembed: layers.unembed,
                }
            })
            .filter(|layers| layers.any())
            .ok_or_else(|| {
                Report::new(WorkerError::invalid(
                    "lora_layers must enable at least one of mlp, attn, or unembed".to_owned(),
                ))
            })?;
        let generation = Generation(request.generation);
        let worker_epoch = request.worker_epoch;
        let mut held = self.hold(model, self.slot(model)).await?;
        let at = match held.state().as_mut() {
            Some(bound) if (bound.generation, bound.worker_epoch) > (generation, worker_epoch) => {
                return Err(Report::new(WorkerError::superseded()));
            }
            Some(bound) if !request.rebuild => {
                bound.generation = generation;
                bound.worker_epoch = worker_epoch;
                bound.tenant = tenant.clone();
                bound.at()
            }
            // Already rebuilt from this source with no task run since, as by a
            // Bind the server gave up on but that still ran to the end; a
            // second rebuild would only repeat it, and repeat its timeout.
            Some(bound) if bound.last.is_none() && bound.start == Seq(request.source_seq) => {
                bound.generation = generation;
                bound.worker_epoch = worker_epoch;
                bound.tenant = tenant.clone();
                bound.start
            }
            _ => {
                // Dropped first, so a failure below leaves no state that a
                // later Bind would trust.
                *held.state() = None;
                if let Err(report) = self.create(model, tenant, &request, lora_layers).await {
                    // The engine may hold part of the state, which no Release
                    // reaches once the server binds another trainer.
                    let place = self.gate.enter(gate::Kind::Train, tenant).await;
                    if let Err(error) = place.finish(self.trainer.delete_model(model).await) {
                        tracing::warn!(?error, "cannot drop a model that failed to bind");
                    }
                    return Err(report);
                }
                let start = Seq(request.source_seq);
                *held.state() = Some(Bound {
                    generation,
                    worker_epoch,
                    tenant: tenant.clone(),
                    base: request.base,
                    max_context_length,
                    start,
                    last: None,
                    checkpointed: None,
                });
                start
            }
        };
        drop(held);
        Ok(at)
    }

    /// Creates the model's state on the engine, from `request.source` when
    /// it names one.
    async fn create(
        &self, model: ModelId, tenant: &worker::Tenant, request: &BindRequest,
        lora_layers: LoraLayers,
    ) -> Result<(), Report<WorkerError>> {
        let place = self.gate.enter(gate::Kind::Train, tenant).await;
        place.finish(
            self.trainer
                .create_model(
                    model,
                    &request.base,
                    request.lora_rank,
                    request.seed,
                    lora_layers,
                )
                .await,
        )?;
        match &request.source {
            Some(bind_request::Source::State(state)) => self.load_state(model, tenant, state).await,
            Some(bind_request::Source::Adapter(adapter)) => {
                self.load_adapter(model, tenant, adapter).await
            }
            None => Ok(()),
        }
    }

    pub(crate) async fn execute(
        &self, request: ExecuteRequest,
    ) -> Result<ExecuteResponse, Report<WorkerError>> {
        let model = model_id(&request.model_id)?;
        let tenant = gate::tenant(request.tenant.as_ref())?;
        let generation = Generation(request.generation);
        let worker_epoch = request.worker_epoch;
        let seq = Seq(request.seq);
        let mut held = self.hold(model, self.bound_slot(model)?).await?;
        let bound = owned(held.state(), generation, worker_epoch)?;
        match &bound.last {
            Some(last) if last.seq == seq => {}
            _ if seq <= bound.at() => return Err(Report::new(WorkerError::superseded())),
            _ => {
                let task = request.task.ok_or_else(|| {
                    Report::new(WorkerError::failed()).attach("execute request has no task")
                })?;
                let Executed {
                    mut ran,
                    state_dirty,
                } = self.run(model, seq, bound, tenant, task).await?;
                if request.replay {
                    ran.uploads = UploadState::None;
                }
                if state_dirty
                    || (request.replay
                        && matches!(
                            ran.response.outcome,
                            Some(execute_response::Outcome::Failed(_))
                        ))
                {
                    // The engine may hold changes from a task the log marks
                    // failed, which replay skips; drop the state so the next
                    // Bind rebuilds from the log instead of diverging.
                    *held.state() = None;
                    let place = self.gate.enter(gate::Kind::Train, tenant).await;
                    if let Err(error) = place.finish(self.trainer.delete_model(model).await) {
                        tracing::warn!(?error, "cannot drop a diverged model state");
                    }
                    drop(held);
                    return Ok(ran.response);
                }
                bound.last = Some(ran);
                bound.checkpointed = None;
            }
        }
        let fresh = upload_fresh();
        self.refresh_stale(model, tenant, bound, fresh).await?;
        let last = bound
            .last
            .as_mut()
            .expect("the task that ran or repeated is the last one");
        let after = if matches!(
            last.response.outcome,
            Some(execute_response::Outcome::ForwardBackward(_))
        ) {
            AfterUpload::Keep
        } else {
            AfterUpload::Drop
        };
        if let Err(error) = self.flush(&mut last.uploads, after, fresh).await {
            match error {
                // Retrying cannot store the output, so the task gives up on it
                // rather than hold the model forever.
                FlushError::Rejected(report) => {
                    last.uploads = UploadState::None;
                    // The gradients are pending all the same, and replay runs
                    // only tasks that did not fail, so the outcome stays; its
                    // result reads as failed, because the output is missing.
                    if after == AfterUpload::Keep {
                        tracing::error!(error = ?report, "cannot store a forward-backward output");
                    } else {
                        let report = report.change_context(WorkerError::failed());
                        last.response = ExecuteResponse {
                            outcome: Some(failed(seq, &report)),
                        };
                    }
                }
                FlushError::Retry(report) => return Err(report),
            }
        }
        let response = last.response.clone();
        drop(held);
        Ok(response)
    }

    /// Re-stages a kept task's outputs for upload if they aged past `fresh`, so
    /// a late repeat never returns a key or prefix a sweep may have deleted.
    async fn refresh_stale(
        &self, model: ModelId, tenant: &worker::Tenant, bound: &mut Bound, fresh: Duration,
    ) -> Result<(), Report<WorkerError>> {
        let last = bound
            .last
            .as_mut()
            .expect("the task that ran or repeated is the last one");
        let refresh = match &mut last.uploads {
            UploadState::Written { first_put, kept } if first_put.elapsed() >= fresh => {
                if let Some(output) = kept.take() {
                    last.uploads = UploadState::pending(vec![output]);
                    None
                } else {
                    match &last.response.outcome {
                        Some(execute_response::Outcome::SaveState(done)) => {
                            Some(Refresh::State(done.prefix.clone()))
                        }
                        Some(
                            execute_response::Outcome::SaveWeightsForSampler(done)
                            | execute_response::Outcome::SaveWeightsExternal(done),
                        ) => Some(Refresh::Adapter(done.prefix.clone())),
                        _ => None,
                    }
                }
            }
            _ => None,
        };
        if let Some(refresh) = refresh {
            let (prefix, files) = match refresh {
                Refresh::State(prefix) => {
                    (prefix, self.save_state(model, tenant, &bound.base).await?)
                }
                Refresh::Adapter(prefix) => {
                    (prefix, self.save_adapter(model, tenant, &bound.base).await?)
                }
            };
            let last = bound
                .last
                .as_mut()
                .expect("the task that ran or repeated is the last one");
            last.uploads = UploadState::pending(outputs(&prefix, files));
        }
        Ok(())
    }

    /// Saves the model's training state, which must reflect `request.seq`,
    /// under `request.prefix` without running a task. Keeps the saved state
    /// until the next task runs, so a repeated call after a server timeout
    /// writes any remaining files and returns without calling the engine again.
    pub(crate) async fn checkpoint(
        &self, request: CheckpointRequest,
    ) -> Result<(), Report<WorkerError>> {
        let model = model_id(&request.model_id)?;
        let tenant = gate::tenant(request.tenant.as_ref())?;
        let seq = Seq(request.seq);
        let mut held = self.hold(model, self.bound_slot(model)?).await?;
        let bound = owned(
            held.state(),
            Generation(request.generation),
            request.worker_epoch,
        )?;
        if bound.at() != seq {
            return Err(Report::new(WorkerError::failed()).attach(format!(
                "the state reflects seq {}, not {}",
                bound.at().0,
                seq.0
            )));
        }
        let fresh = upload_fresh();
        let repeat = bound.checkpointed.as_ref().is_some_and(|saved| {
            saved.seq == seq
                && saved.prefix == request.prefix
                && !matches!(
                    saved.uploads,
                    UploadState::Written { first_put, .. } if first_put.elapsed() >= fresh
                )
        });
        if !repeat {
            if let Some(delay) = checkpoint_delay() {
                tokio::time::sleep(delay).await;
            }
            let files = self.save_state(model, tenant, &bound.base).await?;
            let uploads = UploadState::pending(outputs(&request.prefix, files));
            bound.checkpointed = Some(Checkpointed {
                seq,
                prefix: request.prefix,
                uploads,
            });
        }
        let saved = bound
            .checkpointed
            .as_mut()
            .expect("the checkpoint that ran or repeated is kept");
        if let Err(error) = self
            .flush(&mut saved.uploads, AfterUpload::Drop, fresh)
            .await
        {
            return match error {
                FlushError::Rejected(report) => {
                    bound.checkpointed = None;
                    Err(report.change_context(WorkerError::failed()))
                }
                FlushError::Retry(report) => Err(report),
            };
        }
        drop(held);
        Ok(())
    }

    /// Writes pending outputs in order so a checkpoint's manifest lands last.
    /// Restarts from the first file if earlier files age past `fresh`, so a
    /// sweep cannot delete part of a prefix before its database row commits.
    async fn flush(
        &self, state: &mut UploadState, after: AfterUpload, fresh: Duration,
    ) -> Result<(), FlushError> {
        loop {
            let UploadState::Pending {
                outputs,
                next,
                first_put,
            } = state
            else {
                return Ok(());
            };
            let Some(output) = outputs.get(*next) else {
                let started = first_put.unwrap_or_else(Instant::now);
                if started.elapsed() >= fresh {
                    *next = 0;
                    *first_put = None;
                    return Err(FlushError::Retry(
                        Report::new(WorkerError::unavailable())
                            .attach("upload outlasted freshness window"),
                    ));
                }
                let kept = match after {
                    AfterUpload::Keep => outputs.pop(),
                    AfterUpload::Drop => None,
                };
                *state = UploadState::Written {
                    first_put: started,
                    kept,
                };
                return Ok(());
            };
            if *next > 0 && first_put.is_some_and(|at| at.elapsed() >= fresh) {
                *next = 0;
                *first_put = None;
                continue;
            }
            if *next == 0 {
                *first_put = Some(Instant::now());
            }
            match self.put(&output.key, output.body.clone()).await {
                Ok(()) => *next += 1,
                Err(report) if report.current_context().kind == ErrorKind::Internal => {
                    return Err(FlushError::Rejected(report));
                }
                Err(report) => {
                    return Err(FlushError::Retry(
                        report.change_context(WorkerError::unavailable()),
                    ));
                }
            }
        }
    }

    /// Models currently idle with bound state, reported at registration so the
    /// server can identify orphans. Busy slots are skipped until the next tick
    /// rather than blocking registration on an engine call.
    pub(crate) fn held_models(&self) -> Vec<HeldModel> {
        self.models.held_models()
    }

    /// Drops `model`'s state if it is still bound at or below
    /// `(generation, worker_epoch)`, cleaning up orphaned state from an
    /// in-flight `Bind` whose owner never recorded it or moved on to another
    /// trainer.
    pub(crate) async fn release_stale(
        &self, model: ModelId, generation: Generation, worker_epoch: u64,
    ) {
        let Ok(slot) = self.bound_slot(model) else {
            return;
        };
        let Ok(mut held) = self.hold(model, slot).await else {
            return;
        };
        let Some(tenant) = held
            .state()
            .as_ref()
            .filter(|bound| (bound.generation, bound.worker_epoch) <= (generation, worker_epoch))
            .map(|bound| bound.tenant.clone())
        else {
            return;
        };
        let place = self.gate.enter(gate::Kind::Train, &tenant).await;
        if let Err(error) = place.finish(self.trainer.delete_model(model).await) {
            tracing::warn!(?error, model_id = %model, "cannot drop orphaned model state");
            return;
        }
        *held.state() = None;
        drop(held);
        tracing::info!(
            model_id = %model,
            generation = generation.0,
            worker_epoch,
            "dropped orphaned model state"
        );
    }

    /// Drops the model's state for good, as its session ended. The engine
    /// drops it even without a bound state here, since a Bind or replay that
    /// failed may have left part of one.
    pub(crate) async fn release(&self, request: ReleaseRequest) -> Result<(), Report<WorkerError>> {
        let model = model_id(&request.model_id)?;
        let tenant = gate::tenant(request.tenant.as_ref())?;
        let mut held = self.hold(model, self.slot(model)).await?;
        let place = self.gate.enter(gate::Kind::Train, tenant).await;
        place.finish(self.trainer.delete_model(model).await)?;
        // A call still waiting for the slot finds no state.
        *held.state() = None;
        drop(held);
        Ok(())
    }

    /// Runs the task on the engine. Fails, keeping nothing, only on an object
    /// store failure that a retry may get past; every other outcome is kept.
    async fn run(
        &self, model: ModelId, seq: Seq, bound: &Bound, tenant: &worker::Tenant,
        task: execute_request::Task,
    ) -> Result<Executed, Report<WorkerError>> {
        let base = &bound.base;
        let external = matches!(task, execute_request::Task::SaveWeightsExternal(_));
        let mut state_dirty = false;
        let (outcome, unwritten) = match task {
            execute_request::Task::ForwardBackward(task) => {
                match self.object.get(&task.input_key).await {
                    Ok(input) => {
                        let limit = bound.max_context_length;
                        match self.forward_backward(model, tenant, &input, limit).await {
                            Ok(body) => {
                                let size_bytes = body.len() as u64;
                                let done = execute_response::Outcome::ForwardBackward(
                                    ForwardBackwardDone {
                                        output_key: task.output_key.clone(),
                                        size_bytes,
                                    },
                                );
                                let output = Output {
                                    key: task.output_key,
                                    body,
                                };
                                (done, vec![output])
                            }
                            Err(failure) => {
                                state_dirty = failure.state_dirty;
                                (failed(seq, &failure.report), Vec::new())
                            }
                        }
                    }
                    // A missing or forbidden input fails the task instead of
                    // blocking every later one behind retries.
                    Err(report) if report.current_context().kind == ErrorKind::Internal => {
                        (
                            failed(seq, &report.change_context(WorkerError::failed())),
                            Vec::new(),
                        )
                    }
                    Err(report) => return Err(report.change_context(WorkerError::unavailable())),
                }
            }
            execute_request::Task::OptimStep(params) => {
                let outcome = match self.optim_step(model, tenant, params).await {
                    Ok(metrics) => {
                        execute_response::Outcome::OptimStep(OptimStepDone {
                            metrics: metrics.into_iter().collect(),
                        })
                    }
                    Err(failure) => {
                        state_dirty = failure.state_dirty;
                        failed(seq, &failure.report)
                    }
                };
                (outcome, Vec::new())
            }
            // Sampler and external weights saves write the same files.
            execute_request::Task::SaveWeightsForSampler(worker::SaveAdapter { prefix })
            | execute_request::Task::SaveWeightsExternal(worker::SaveAdapter { prefix }) => {
                match self.save_adapter(model, tenant, base).await {
                    Ok(files) => {
                        let outputs = outputs(&prefix, files);
                        let size_bytes = size_bytes(&outputs);
                        let done = SaveAdapterDone { prefix, size_bytes };
                        let outcome = if external {
                            execute_response::Outcome::SaveWeightsExternal(done)
                        } else {
                            execute_response::Outcome::SaveWeightsForSampler(done)
                        };
                        (outcome, outputs)
                    }
                    Err(report) => (failed(seq, &report), Vec::new()),
                }
            }
            execute_request::Task::SaveState(task) => {
                match self.save_state(model, tenant, base).await {
                    Ok(files) => {
                        let outputs = outputs(&task.prefix, files);
                        let done = execute_response::Outcome::SaveState(SaveStateDone {
                            prefix: task.prefix,
                            size_bytes: size_bytes(&outputs),
                        });
                        (done, outputs)
                    }
                    Err(report) => (failed(seq, &report), Vec::new()),
                }
            }
        };
        Ok(Executed {
            ran: Ran {
                seq,
                response: ExecuteResponse {
                    outcome: Some(outcome),
                },
                uploads: UploadState::pending(unwritten),
            },
            state_dirty,
        })
    }

    /// The encoded output of a forward-backward pass over data of at most
    /// `max_context_length` tokens each.
    async fn forward_backward(
        &self, model: ModelId, tenant: &worker::Tenant, input: &[u8], max_context_length: u32,
    ) -> Result<Bytes, TaskFailure> {
        let request = tinker::decode(input, max_context_length).map_err(|report| {
            TaskFailure {
                report,
                state_dirty: false,
            }
        })?;
        let data = request.data.len();
        let place = self.gate.enter(gate::Kind::Train, tenant).await;
        let output = place
            .finish(self.trainer.forward_backward(model, request).await)
            .map_err(|report| {
                let state_dirty = report.current_context().kind != ErrorKind::InvalidArgument;
                TaskFailure {
                    report,
                    state_dirty,
                }
            })?;
        if output.loss_fn_outputs.len() != data {
            return Err(TaskFailure {
                report: Report::new(WorkerError::failed()).attach(format!(
                    "engine returned {} outputs for {data} datums",
                    output.loss_fn_outputs.len()
                )),
                state_dirty: true,
            });
        }
        tinker::encode(output).map_err(|report| {
            TaskFailure {
                report,
                state_dirty: true,
            }
        })
    }

    async fn optim_step(
        &self, model: ModelId, tenant: &worker::Tenant, params: worker::AdamParams,
    ) -> Result<BTreeMap<String, f64>, TaskFailure> {
        let params = AdamParams {
            learning_rate: params.learning_rate,
            beta1: params.beta1,
            beta2: params.beta2,
            eps: params.eps,
            weight_decay: params.weight_decay,
            grad_clip_norm: params.grad_clip_norm,
        };
        let place = self.gate.enter(gate::Kind::Train, tenant).await;
        let metrics = place
            .finish(self.trainer.optim_step(model, params).await)
            .map_err(|report| {
                let state_dirty = report.current_context().kind != ErrorKind::InvalidArgument;
                TaskFailure {
                    report,
                    state_dirty,
                }
            })?;
        let bad = metrics
            .iter()
            .find(|(_, value)| !value.is_finite())
            .map(|(key, value)| format!("engine returned metric {key} = {value}"))
            .or_else(|| {
                inject_non_finite_metric()
                    .then(|| "engine returned metric injected = NaN".to_owned())
            });
        if let Some(detail) = bad {
            return Err(TaskFailure {
                report: Report::new(WorkerError::failed()).attach(detail),
                state_dirty: true,
            });
        }
        Ok(metrics)
    }

    /// The files of the model's current adapter, in write order.
    async fn save_adapter(
        &self, model: ModelId, tenant: &worker::Tenant, base: &str,
    ) -> Result<Vec<adapter::File>, Report<WorkerError>> {
        let place = self.gate.enter(gate::Kind::Train, tenant).await;
        let weights = place.finish(self.trainer.save_weights_for_sampler(model).await)?;
        adapter::files(&weights, base)
    }

    /// The files of the model's current training state, in write order.
    async fn save_state(
        &self, model: ModelId, tenant: &worker::Tenant, base: &str,
    ) -> Result<Vec<adapter::File>, Report<WorkerError>> {
        let place = self.gate.enter(gate::Kind::Train, tenant).await;
        let state = place.finish(self.trainer.save_state(model).await)?;
        state::files(&state, base)
    }

    /// Writes one of a task's outputs.
    async fn put(&self, key: &str, body: Bytes) -> Result<(), Report<ObjectError>> {
        // Chaos tests stand for an object store that refuses the write, as
        // after a credential expires.
        fail::fail_point!("worker_reject_output", |_| {
            Err(Report::new(ObjectError::new(
                ErrorKind::Internal,
                "object store rejected the request",
            ))
            .attach(format!("put {key}")))
        });
        // Chaos tests stand for a transient object store outage mid-upload.
        fail::fail_point!("worker_unavailable_output", |_| {
            Err(Report::new(ObjectError::new(
                ErrorKind::Unavailable,
                "object store unavailable",
            ))
            .attach(format!("put {key}")))
        });
        self.object.put(key, body).await
    }

    /// Loads the adapter saved under `source.prefix` into the model as its
    /// weights, with a fresh optimizer.
    async fn load_adapter(
        &self, model: ModelId, tenant: &worker::Tenant, source: &worker::LoadAdapter,
    ) -> Result<(), Report<WorkerError>> {
        let prefix = &source.prefix;
        let get = |name: &str| state::fetch(&self.object, format!("{prefix}{name}"));
        let (file, config) = tokio::try_join!(
            get(metrl_object::ADAPTER_MODEL),
            get(metrl_object::ADAPTER_CONFIG)
        )?;
        let weights = adapter::decode(prefix, &file, &config)?;
        let place = self.gate.enter(gate::Kind::Train, tenant).await;
        place.finish(self.trainer.load_adapter(model, weights).await)
    }

    /// Loads the state saved under `source.prefix` into the model.
    async fn load_state(
        &self, model: ModelId, tenant: &worker::Tenant, source: &worker::LoadState,
    ) -> Result<(), Report<WorkerError>> {
        let loaded = state::load(&self.object, &source.prefix, source.optimizer).await?;
        let place = self.gate.enter(gate::Kind::Train, tenant).await;
        place.finish(self.trainer.load_state(model, loaded).await)
    }
}

/// The model's state as `(generation, worker_epoch)` bound it.
fn owned(
    slot: &mut Option<Bound>, generation: Generation, worker_epoch: u64,
) -> Result<&mut Bound, Report<WorkerError>> {
    match slot {
        Some(bound) if (bound.generation, bound.worker_epoch) > (generation, worker_epoch) => {
            Err(Report::new(WorkerError::superseded()))
        }
        Some(bound) if (bound.generation, bound.worker_epoch) == (generation, worker_epoch) => {
            Ok(bound)
        }
        _ => Err(Report::new(WorkerError::unbound())),
    }
}

/// A checkpoint's files as the outputs that write them under `prefix`.
fn outputs(prefix: &str, files: Vec<adapter::File>) -> Vec<Output> {
    files
        .into_iter()
        .map(|file| {
            Output {
                key: format!("{prefix}{}", file.name),
                body: file.body,
            }
        })
        .collect()
}

fn size_bytes(outputs: &[Output]) -> u64 {
    outputs.iter().map(|output| output.body.len() as u64).sum()
}

/// The outcome of a task the engine rejected or failed.
fn failed(seq: Seq, report: &Report<WorkerError>) -> execute_response::Outcome {
    tracing::warn!(error = ?report, seq = seq.0, "task failed");
    let error = report.current_context();
    let category = match error.kind {
        ErrorKind::InvalidArgument => worker::ErrorCategory::User,
        _ => worker::ErrorCategory::Server,
    };
    execute_response::Outcome::Failed(TaskFailed {
        category: category as i32,
        message: error.to_string(),
    })
}

fn model_id(id: &str) -> Result<ModelId, Report<WorkerError>> {
    use error_stack::ResultExt;
    id.parse()
        .change_context_lazy(|| WorkerError::invalid(format!("model_id {id:?} is not a model id")))
}

#[cfg(all(test, shuttle))]
mod shuttle_tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use metrl_proto::worker;
    use metrl_types::{Generation, ModelId, Seq};

    use super::{Bound, Slots};

    fn sample_bound(generation: u64) -> Bound {
        Bound {
            generation: Generation(generation),
            worker_epoch: 1,
            tenant: worker::Tenant {
                org_id: "alpha".to_owned(),
                weight: 1,
            },
            base: "mock".to_owned(),
            max_context_length: 64,
            start: Seq(0),
            last: None,
            checkpointed: None,
        }
    }

    struct ActiveGuard<'a>(&'a AtomicUsize);

    impl<'a> ActiveGuard<'a> {
        fn enter(active: &'a AtomicUsize) -> Self {
            assert_eq!(
                active.fetch_add(1, Ordering::SeqCst),
                0,
                "two calls held the same model slot at once"
            );
            Self(active)
        }
    }

    impl Drop for ActiveGuard<'_> {
        fn drop(&mut self) {
            assert_eq!(
                self.0.fetch_sub(1, Ordering::SeqCst),
                1,
                "active slot holder count changed while holding the slot"
            );
        }
    }

    /// Runs `body` inside `slots.hold(model, slot)` while checking no other
    /// task holds `model`'s slot at the same time.
    async fn run_in_slot(
        slots: &Slots, model: ModelId, slot: super::Slot, active: &AtomicUsize,
        body: impl FnOnce(&mut Option<Bound>),
    ) {
        if let Ok(mut held) = slots.hold(model, slot).await {
            // Declared after `held` so it decrements before `held` unlocks the
            // slot, even if this task is aborted at the yield point below.
            let _guard = ActiveGuard::enter(active);
            body(held.state());
            shuttle::future::yield_now().await;
        }
    }

    // Catches two callers entering the same model's slot at once after a
    // premature prune, and empty slots leaking in the map when Held::drop,
    // Release, timed-out Waiting::drop, and aborted waiters interleave.
    #[test]
    fn concurrent_slot_operations_never_overlap_or_leak_empty_slots() {
        let model: ModelId = "01955555-5555-7555-8555-555555555555:train:0"
            .parse()
            .expect("constant model id parses");
        shuttle::check_random(
            move || {
                shuttle::future::block_on(async move {
                    let slots = Arc::new(Slots::default());
                    let active = Arc::new(AtomicUsize::new(0));

                    let binder = {
                        let (slots, active) = (Arc::clone(&slots), Arc::clone(&active));
                        shuttle::future::spawn(async move {
                            let slot = slots.slot(model);
                            run_in_slot(&slots, model, slot, &active, |state| {
                                *state = Some(sample_bound(1));
                            })
                            .await;
                        })
                    };
                    let releaser = {
                        let (slots, active) = (Arc::clone(&slots), Arc::clone(&active));
                        shuttle::future::spawn(async move {
                            let slot = slots.slot(model);
                            run_in_slot(&slots, model, slot, &active, |state| {
                                *state = None;
                            })
                            .await;
                        })
                    };
                    let executor = {
                        let (slots, active) = (Arc::clone(&slots), Arc::clone(&active));
                        shuttle::future::spawn(async move {
                            drop(slots.held_models());
                            if let Ok(slot) = slots.bound_slot(model) {
                                run_in_slot(&slots, model, slot, &active, |state| {
                                    if let Some(bound) = state.as_mut() {
                                        bound.generation = Generation(2);
                                    }
                                })
                                .await;
                            }
                        })
                    };
                    let cancelled = {
                        let (slots, active) = (Arc::clone(&slots), Arc::clone(&active));
                        shuttle::future::spawn(async move {
                            let slot = slots.slot(model);
                            run_in_slot(&slots, model, slot, &active, |_| {}).await;
                        })
                    };
                    let abort = cancelled.abort_handle();
                    let aborter = shuttle::future::spawn(async move { abort.abort() });
                    let timer = shuttle::future::spawn(async move {
                        shuttle_tokio::time::trigger_timeouts(|_| true);
                    });

                    binder.await.expect("binder must complete");
                    releaser.await.expect("releaser must complete");
                    executor.await.expect("executor must complete");
                    drop(cancelled.await);
                    aborter.await.expect("aborter must complete");
                    timer.await.expect("timer must complete");

                    shuttle_tokio::time::clear_triggers();
                    // Before releasing any still-bound model, no empty slot may
                    // linger in the map once all concurrent callers finished.
                    {
                        let map = slots.0.lock();
                        for slot in map.values() {
                            assert!(
                                slot.try_lock().is_ok_and(|guard| guard.is_some()),
                                "empty slot leaked in map while no call waited on it"
                            );
                        }
                    }
                    if let Ok(slot) = slots.bound_slot(model) {
                        let mut held = slots
                            .hold(model, slot)
                            .await
                            .expect("final cleanup holds the slot without timeouts");
                        *held.state() = None;
                    }
                    assert!(
                        slots.0.lock().is_empty(),
                        "empty slot remained in map after all calls finished"
                    );
                    assert!(
                        slots.held_models().is_empty(),
                        "released model still appeared in held_models"
                    );
                });
            },
            500,
        );
    }
}
