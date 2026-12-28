//! Trainer execution, checkpoint staging/flushing, and lifecycle RPC handlers.

use std::collections::{BTreeMap, HashMap};
use std::mem;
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
use metrl_types::{AdamParams, Generation, LoraLayers, ModelId, OrgId, Seq};

use super::checkpoint::{
    self, CancelReason, CheckpointSlot, CheckpointSlots, FlushError, FlushTarget, StagedCheckpoint,
};
use super::routing;
use super::slots::{self, AfterUpload, Bound, HeldModel, Output, Ran, Slots, UploadState};
use crate::gate::{self, Gate};
use crate::sync::{self, watch};
use crate::{Trainer, WorkerError, adapter, state, tinker};

pub(crate) struct Training<T> {
    trainer: T,
    object: metrl_object::Store,
    /// Taken around each engine call while the slot is held, so a call never
    /// holds a place while it waits for a slot or for the object store.
    gate: Arc<Gate>,
    models: Slots,
    checkpoints: CheckpointSlots,
}

/// How to regenerate a completed save's files on a stale kept-response repeat.
enum Refresh {
    State(String),
    Adapter(String),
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

impl<T: Trainer> Training<T> {
    pub(crate) fn new(trainer: T, object: metrl_object::Store, gate: Arc<Gate>) -> Self {
        metrics::gauge!(metric::TRAINER_MODELS).set(0.0);
        Self {
            trainer,
            object,
            gate,
            models: Slots::default(),
            checkpoints: CheckpointSlots::default(),
        }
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
        let mut held = self.models.hold(model, self.models.slot(model)).await?;
        let newer_bound = held.state().as_ref().is_some_and(|bound| {
            (bound.generation, bound.worker_epoch) > (generation, worker_epoch)
        });
        let newer_recorded = self
            .models
            .generation(model)
            .is_some_and(|current| current > generation);
        let newer_staged = self.checkpoints.has_newer(model, generation, worker_epoch);
        if newer_bound || newer_recorded || newer_staged {
            return Err(Report::new(WorkerError::superseded()));
        }
        // Record the accepted generation under the short outer lock before any
        // slow rebuild so racing `FlushCheckpoint` calls see supersession
        // without contending on the slot mutex.
        self.models.record_generation(model, generation);
        let at = match held.state().as_mut() {
            Some(bound) if !request.rebuild => {
                bound.generation = generation;
                bound.worker_epoch = worker_epoch;
                bound.tenant = tenant.clone();
                self.checkpoints.cancel_older_generation(model, generation);
                bound.at()
            }
            // Already rebuilt from this source with no task run since, as by a
            // Bind the server gave up on but that still ran to the end; a
            // second rebuild would only repeat it, and repeat its timeout.
            Some(bound) if bound.last.is_none() && bound.start == Seq(request.source_seq) => {
                bound.generation = generation;
                bound.worker_epoch = worker_epoch;
                bound.tenant = tenant.clone();
                self.checkpoints.cancel_older_generation(model, generation);
                bound.start
            }
            _ => {
                // Dropped first, so a failure below leaves no state that a
                // later Bind would trust.
                *held.state() = None;
                self.checkpoints
                    .cancel_for_rebuild(model, generation, worker_epoch);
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
        let mut held = self
            .models
            .hold(model, self.models.bound_slot(model)?)
            .await?;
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
                } = self
                    .run(model, seq, bound, tenant, task, request.replay)
                    .await?;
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
            }
        }
        let fresh = slots::upload_fresh();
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
        if let Err(error) = self.flush(&mut last.uploads, after, fresh, None).await {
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
                        last.response = ExecuteResponse {
                            outcome: Some(failed(seq, &report)),
                        };
                    }
                }
                FlushError::Retry(report) => return Err(report),
                FlushError::Cancelled(_) => {
                    unreachable!("execute flush takes no cancellation receiver")
                }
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
            last.uploads = UploadState::pending(slots::outputs(&prefix, files));
        }
        Ok(())
    }

    /// Snapshots the model's training state at `request.seq` under the model's
    /// execution lock and stages it for background encoding and upload, then
    /// releases the lock so subsequent tasks run without waiting on S3 I/O.
    pub(crate) async fn stage_checkpoint(
        &self, request: CheckpointRequest,
    ) -> Result<(), Report<WorkerError>> {
        let model = model_id(&request.model_id)?;
        let tenant = gate::tenant(request.tenant.as_ref())?;
        let generation = Generation(request.generation);
        let worker_epoch = request.worker_epoch;
        let seq = Seq(request.seq);
        let mut held = self
            .models
            .hold(model, self.models.bound_slot(model)?)
            .await?;
        let bound = owned(held.state(), generation, worker_epoch)?;
        if self
            .checkpoints
            .matches(model, generation, worker_epoch, seq, &request.prefix)
        {
            drop(held);
            return Ok(());
        }
        if bound.at() != seq {
            return Err(Report::new(WorkerError::failed()).attach(format!(
                "the state reflects seq {}, not {}",
                bound.at().0,
                seq.0
            )));
        }
        let place = self.gate.enter(gate::Kind::Train, tenant).await;
        let state = place.finish(self.trainer.save_state(model).await)?;
        let staged = CheckpointSlot::new(
            generation,
            worker_epoch,
            seq,
            request.prefix,
            bound.base.clone(),
            state,
        );
        self.checkpoints.install(model, staged);
        drop(held);
        Ok(())
    }

    /// Encodes and uploads a staged auto checkpoint outside the model's
    /// execution lock, so later tasks run concurrently while files land.
    pub(crate) async fn flush_checkpoint(
        &self, request: CheckpointRequest,
    ) -> Result<(), Report<WorkerError>> {
        let model = model_id(&request.model_id)?;
        let generation = Generation(request.generation);
        let worker_epoch = request.worker_epoch;
        let seq = Seq(request.seq);
        let FlushTarget {
            slot,
            mut cancelled,
        } = self.checkpoints.lookup_for_flush(
            &self.models,
            model,
            generation,
            worker_epoch,
            seq,
            &request.prefix,
        )?;
        let mut guard = slot.lock_state(&mut cancelled).await?;
        let outcome = self
            .drive_staged_checkpoint(&mut guard, slot.prefix(), &mut cancelled)
            .await;
        match outcome {
            Ok(()) => {
                drop(guard);
                Ok(())
            }
            Err(FlushError::Retry(report)) => {
                drop(guard);
                Err(report)
            }
            Err(FlushError::Cancelled(reason)) => {
                *guard = StagedCheckpoint::Failed;
                drop(guard);
                self.checkpoints.remove_if_same(model, &slot);
                Err(checkpoint::cancel_error(reason))
            }
            Err(FlushError::Rejected(report)) => {
                *guard = StagedCheckpoint::Failed;
                drop(guard);
                self.checkpoints.remove_if_same(model, &slot);
                Err(report)
            }
        }
    }

    /// Encodes a staged snapshot if needed and flushes its files to the object
    /// store while watching `cancelled`.
    async fn drive_staged_checkpoint(
        &self, staged: &mut StagedCheckpoint, prefix: &str,
        cancelled: &mut watch::Receiver<Option<CancelReason>>,
    ) -> Result<(), FlushError> {
        let reason = *cancelled.borrow();
        if let Some(reason) = reason {
            return Err(FlushError::Cancelled(reason));
        }
        let fresh = slots::upload_fresh();
        if matches!(staged, StagedCheckpoint::Snapshot { .. }) {
            if let Some(delay) = checkpoint::checkpoint_delay() {
                tokio::select! {
                    biased;
                    reason = checkpoint::wait_cancelled(cancelled) => {
                        return Err(FlushError::Cancelled(reason));
                    }
                    () = tokio::time::sleep(delay) => {}
                }
            }
            let StagedCheckpoint::Snapshot { base, state } =
                mem::replace(staged, StagedCheckpoint::Failed)
            else {
                unreachable!("matched Snapshot above");
            };
            let encoded = sync::spawn_blocking(move || state::files(state, &base)).await;
            let reason = *cancelled.borrow();
            if let Some(reason) = reason {
                return Err(FlushError::Cancelled(reason));
            }
            let files = encoded.map_err(FlushError::Rejected)?;
            *staged =
                StagedCheckpoint::Uploading(UploadState::pending(slots::outputs(prefix, files)));
        }
        match staged {
            StagedCheckpoint::Uploading(UploadState::Written { first_put, .. })
                if first_put.elapsed() >= fresh =>
            {
                Err(FlushError::Rejected(
                    Report::new(WorkerError::failed())
                        .attach("auto checkpoint upload aged past freshness window"),
                ))
            }
            StagedCheckpoint::Uploading(uploads) => {
                self.flush(uploads, AfterUpload::Drop, fresh, Some(cancelled))
                    .await
            }
            StagedCheckpoint::Failed | StagedCheckpoint::Snapshot { .. } => {
                Err(FlushError::Rejected(
                    Report::new(WorkerError::failed())
                        .attach("staged auto checkpoint is no longer available"),
                ))
            }
        }
    }

    /// Writes pending outputs in order so a checkpoint's manifest lands last.
    /// Restarts from the first file if earlier files age past `fresh`, so a
    /// sweep cannot delete part of a prefix before its database row commits.
    async fn flush(
        &self, state: &mut UploadState, after: AfterUpload, fresh: Duration,
        mut cancelled: Option<&mut watch::Receiver<Option<CancelReason>>>,
    ) -> Result<(), FlushError> {
        loop {
            let reason = cancelled.as_ref().and_then(|rx| *rx.borrow());
            if let Some(reason) = reason {
                return Err(FlushError::Cancelled(reason));
            }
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
            let put = match cancelled.as_deref_mut() {
                Some(rx) => {
                    tokio::select! {
                        biased;
                        reason = checkpoint::wait_cancelled(rx) => {
                            return Err(FlushError::Cancelled(reason));
                        }
                        result = self.put(&output.key, output.body.clone()) => result,
                    }
                }
                None => self.put(&output.key, output.body.clone()).await,
            };
            match put {
                Ok(()) => *next += 1,
                Err(report) if report.current_context().kind == ErrorKind::Internal => {
                    return Err(FlushError::Rejected(
                        report.change_context(WorkerError::failed()),
                    ));
                }
                Err(report) => {
                    return Err(FlushError::Retry(
                        report.change_context(WorkerError::unavailable()),
                    ));
                }
            }
        }
    }

    /// Models currently idle with bound state or retaining an orphaned staged
    /// auto checkpoint, reported at registration so the server can identify
    /// orphans.
    pub(crate) fn held_models(&self) -> Vec<HeldModel> {
        let mut by_model: HashMap<ModelId, HeldModel> = self
            .models
            .held_models()
            .into_iter()
            .map(|held| (held.model, held))
            .collect();
        for staged in self.checkpoints.held_models() {
            by_model
                .entry(staged.model)
                .and_modify(|existing| {
                    if (staged.generation, staged.worker_epoch)
                        > (existing.generation, existing.worker_epoch)
                    {
                        existing.generation = staged.generation;
                        existing.worker_epoch = staged.worker_epoch;
                    }
                })
                .or_insert(staged);
        }
        by_model.into_values().collect()
    }

    /// Drops `model`'s bound state and any staged auto checkpoint at or below
    /// `(generation, worker_epoch)`, cleaning up orphans from an in-flight
    /// `Bind`, `state_dirty` drop, or failover.
    pub(crate) async fn release_stale(
        &self, model: ModelId, generation: Generation, worker_epoch: u64,
    ) {
        let Ok(slot) = self.models.bound_slot(model) else {
            self.checkpoints
                .cancel_at_or_older(model, generation, worker_epoch);
            return;
        };
        let Ok(mut held) = self.models.hold(model, slot).await else {
            return;
        };
        let Some(tenant) = held
            .state()
            .as_ref()
            .filter(|bound| (bound.generation, bound.worker_epoch) <= (generation, worker_epoch))
            .map(|bound| bound.tenant.clone())
        else {
            if held.state().is_none() {
                self.checkpoints
                    .cancel_at_or_older(model, generation, worker_epoch);
            }
            return;
        };
        let place = self.gate.enter(gate::Kind::Train, &tenant).await;
        if let Err(error) = place.finish(self.trainer.delete_model(model).await) {
            tracing::warn!(?error, model_id = %model, "cannot drop orphaned model state");
            return;
        }
        *held.state() = None;
        self.checkpoints
            .cancel_at_or_older(model, generation, worker_epoch);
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
        let mut held = self.models.hold(model, self.models.slot(model)).await?;
        self.checkpoints.cancel_all(model, CancelReason::Unbound);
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
        task: execute_request::Task, replay: bool,
    ) -> Result<Executed, Report<WorkerError>> {
        let base = &bound.base;
        let external = matches!(task, execute_request::Task::SaveWeightsExternal(_));
        let mut state_dirty = false;
        let (outcome, unwritten) = match task {
            execute_request::Task::ForwardBackward(task) => {
                match self.object.get(&task.input_key).await {
                    Ok(input) => {
                        let limit = bound.max_context_length;
                        match self
                            .forward_backward(model, tenant, &task.input_key, &input, limit, replay)
                            .await?
                        {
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
                        let outputs = slots::outputs(&prefix, files);
                        let size_bytes = slots::size_bytes(&outputs);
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
                        let outputs = slots::outputs(&task.prefix, files);
                        let done = execute_response::Outcome::SaveState(SaveStateDone {
                            prefix: task.prefix,
                            size_bytes: slots::size_bytes(&outputs),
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
    /// `max_context_length` tokens each. Outer `Err` reports a retryable
    /// object store outage while fetching provenance routing data.
    async fn forward_backward(
        &self, model: ModelId, tenant: &worker::Tenant, input_key: &str, input: &[u8],
        max_context_length: u32, replay: bool,
    ) -> Result<Result<Bytes, TaskFailure>, Report<WorkerError>> {
        let mut decoded = match tinker::decode(input, max_context_length) {
            Ok(decoded) => decoded,
            Err(report) => {
                return Ok(Err(TaskFailure {
                    report,
                    state_dirty: false,
                }));
            }
        };
        let org = OrgId(tenant.org_id.clone());
        if let Err(report) = routing::resolve_for_task(
            &self.object,
            &org,
            input_key,
            replay,
            &mut decoded.request.data,
            &decoded.model_input_spans,
        )
        .await
        {
            if report.current_context().kind == ErrorKind::Unavailable {
                return Err(report);
            }
            return Ok(Err(TaskFailure {
                report,
                state_dirty: false,
            }));
        }
        let request = decoded.request;
        let data = request.data.len();
        let place = self.gate.enter(gate::Kind::Train, tenant).await;
        let output = match place.finish(self.trainer.forward_backward(model, request).await) {
            Ok(output) => output,
            Err(report) => {
                let state_dirty = report.current_context().kind != ErrorKind::InvalidArgument;
                return Ok(Err(TaskFailure {
                    report,
                    state_dirty,
                }));
            }
        };
        if output.loss_fn_outputs.len() != data {
            return Ok(Err(TaskFailure {
                report: Report::new(WorkerError::failed()).attach(format!(
                    "engine returned {} outputs for {data} datums",
                    output.loss_fn_outputs.len()
                )),
                state_dirty: true,
            }));
        }
        Ok(tinker::encode(output).map_err(|report| {
            TaskFailure {
                report,
                state_dirty: true,
            }
        }))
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
        let base = base.to_owned();
        sync::spawn_blocking(move || adapter::files(&weights, &base)).await
    }

    /// The files of the model's current training state, in write order.
    async fn save_state(
        &self, model: ModelId, tenant: &worker::Tenant, base: &str,
    ) -> Result<Vec<adapter::File>, Report<WorkerError>> {
        let place = self.gate.enter(gate::Kind::Train, tenant).await;
        let state = place.finish(self.trainer.save_state(model).await)?;
        let base = base.to_owned();
        sync::spawn_blocking(move || state::files(state, &base)).await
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
