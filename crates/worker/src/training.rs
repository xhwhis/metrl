//! Trainer state this worker holds for each bound model, and the tasks that
//! change it. Each model runs one call at a time.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use error_stack::Report;
use metrl_object::ObjectError;
use metrl_proto::worker::{
    self, BindRequest, CheckpointRequest, ExecuteRequest, ExecuteResponse, ForwardBackwardDone,
    LoadStateDone, OptimStepDone, SaveStateDone, SaveWeightsForSamplerDone, TaskFailed,
    execute_request, execute_response,
};
use metrl_types::{AdamParams, Generation, ModelId, Seq};
use parking_lot::Mutex;

use crate::gate::{self, Gate};
use crate::{Trainer, WorkerError, adapter, state, tinker};

/// The server's worker client gives up after 30 seconds. A call that waits
/// longer for the model's slot answers `Unavailable` before then, so the
/// server retries instead of holding the call. Engine calls are never cut
/// short: an abandoned call keeps running in the engine, so the slot stays
/// held until it returns and a retry finds its response.
const SLOT_WAIT: Duration = Duration::from_secs(25);

pub(crate) struct Training<T> {
    trainer: T,
    object: metrl_object::Store,
    /// Taken around each engine call while the slot is held, so a call never
    /// holds a place while it waits for a slot or for the object store.
    gate: Arc<Gate>,
    /// The outer lock only finds a model's slot; the slot's own lock is held
    /// across engine calls.
    models: Mutex<HashMap<ModelId, Arc<tokio::sync::Mutex<Option<Bound>>>>>,
}

/// A model whose trainer state lives on this worker.
struct Bound {
    generation: Generation,
    /// Named in a saved adapter's config.
    base: String,
    /// The last seq the state reflected when this worker created it.
    start: Seq,
    /// The last task that ran, so a repeated call returns its response
    /// instead of applying it twice.
    last: Option<Ran>,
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
    /// Outputs not yet in the object store, in write order; a repeated call
    /// writes the rest.
    unwritten: Vec<Output>,
}

struct Output {
    key: String,
    body: Bytes,
}

impl<T: Trainer> Training<T> {
    pub(crate) fn new(trainer: T, object: metrl_object::Store, gate: Arc<Gate>) -> Self {
        Self {
            trainer,
            object,
            gate,
            models: Mutex::new(HashMap::new()),
        }
    }

    fn slot(&self, model: ModelId) -> Arc<tokio::sync::Mutex<Option<Bound>>> {
        let mut models = self.models.lock();
        Arc::clone(models.entry(model).or_default())
    }

    /// Returns the last seq the model's state reflects.
    pub(crate) async fn bind(&self, request: BindRequest) -> Result<Seq, Report<WorkerError>> {
        let model = model_id(&request.model_id)?;
        let tenant = gate::tenant(request.tenant.as_ref())?;
        let generation = Generation(request.generation);
        let slot = self.slot(model);
        let mut guard = tokio::time::timeout(SLOT_WAIT, slot.lock())
            .await
            .map_err(|error| Report::new(WorkerError::Unavailable).attach(error))?;
        let at = match guard.as_mut() {
            Some(bound) if bound.generation > generation => {
                return Err(Report::new(WorkerError::Superseded));
            }
            Some(bound) if !request.rebuild => {
                bound.generation = generation;
                bound.at()
            }
            // Already rebuilt from this source with no task run since, as by a
            // Bind the server gave up on but that still ran to the end; a
            // second rebuild would only repeat it, and repeat its timeout.
            Some(bound) if bound.last.is_none() && bound.start == Seq(request.source_seq) => {
                bound.generation = generation;
                bound.start
            }
            _ => {
                // Dropped first, so a failure below leaves no state that a
                // later Bind would trust.
                *guard = None;
                {
                    let _place = self.gate.enter(tenant).await;
                    self.trainer
                        .create_model(model, &request.base, request.lora_rank, request.seed)
                        .await?;
                }
                if let Some(source) = &request.source {
                    self.load_state(model, tenant, source).await?;
                }
                let start = Seq(request.source_seq);
                *guard = Some(Bound {
                    generation,
                    base: request.base,
                    start,
                    last: None,
                });
                start
            }
        };
        drop(guard);
        Ok(at)
    }

    pub(crate) async fn execute(
        &self, request: ExecuteRequest,
    ) -> Result<ExecuteResponse, Report<WorkerError>> {
        let model = model_id(&request.model_id)?;
        let tenant = gate::tenant(request.tenant.as_ref())?;
        let generation = Generation(request.generation);
        let seq = Seq(request.seq);
        let slot = self.slot(model);
        let mut guard = tokio::time::timeout(SLOT_WAIT, slot.lock())
            .await
            .map_err(|error| Report::new(WorkerError::Unavailable).attach(error))?;
        let bound = owned(&mut guard, generation)?;
        match &bound.last {
            Some(last) if last.seq == seq => {}
            _ if seq <= bound.at() => return Err(Report::new(WorkerError::Superseded)),
            _ => {
                let task = request.task.ok_or_else(|| {
                    Report::new(WorkerError::Failed).attach("execute request has no task")
                })?;
                let mut ran = self.run(model, seq, &bound.base, tenant, task).await?;
                if request.replay {
                    ran.unwritten.clear();
                    if matches!(
                        ran.response.outcome,
                        Some(execute_response::Outcome::Failed(_))
                    ) {
                        // It failed after the engine ran it, as on a worker
                        // check, so the state may hold it; the next Bind
                        // rebuilds instead of trusting it.
                        *guard = None;
                        drop(guard);
                        return Ok(ran.response);
                    }
                }
                bound.last = Some(ran);
            }
        }
        let last = bound
            .last
            .as_mut()
            .expect("the task that ran or repeated is the last one");
        // In order, so a checkpoint's manifest lands after its files.
        while let Some(output) = last.unwritten.first() {
            match self.put(&output.key, output.body.clone()).await {
                Ok(()) => {
                    last.unwritten.remove(0);
                }
                // Retrying cannot store the output, so the task gives up on it
                // rather than hold the model forever.
                Err(report) if matches!(report.current_context(), ObjectError::Rejected) => {
                    last.unwritten.clear();
                    // The gradients are pending all the same, and replay runs
                    // only tasks that did not fail, so the outcome stays; its
                    // result reads as failed, because the output is missing.
                    if matches!(
                        last.response.outcome,
                        Some(execute_response::Outcome::ForwardBackward(_))
                    ) {
                        tracing::error!(error = ?report, "cannot store a forward-backward output");
                    } else {
                        let report = report.change_context(WorkerError::Failed);
                        last.response = ExecuteResponse {
                            outcome: Some(failed(seq, &report)),
                        };
                    }
                }
                Err(report) => return Err(report.change_context(WorkerError::Unavailable)),
            }
        }
        let response = last.response.clone();
        drop(guard);
        Ok(response)
    }

    /// Saves the model's training state, which must reflect `request.seq`,
    /// under `request.prefix` without running a task.
    pub(crate) async fn checkpoint(
        &self, request: CheckpointRequest,
    ) -> Result<(), Report<WorkerError>> {
        let model = model_id(&request.model_id)?;
        let tenant = gate::tenant(request.tenant.as_ref())?;
        let slot = self.slot(model);
        let mut guard = tokio::time::timeout(SLOT_WAIT, slot.lock())
            .await
            .map_err(|error| Report::new(WorkerError::Unavailable).attach(error))?;
        let bound = owned(&mut guard, Generation(request.generation))?;
        if bound.at() != Seq(request.seq) {
            return Err(Report::new(WorkerError::Failed).attach(format!(
                "the state reflects seq {}, not {}",
                bound.at().0,
                request.seq
            )));
        }
        let files = self.save_state(model, tenant, &bound.base).await?;
        let outputs = outputs(&request.prefix, files);
        // In order, so the manifest lands after the files.
        for output in &outputs {
            self.object
                .put(&output.key, output.body.clone())
                .await
                .map_err(|report| {
                    let retryable = !matches!(report.current_context(), ObjectError::Rejected);
                    report.change_context(if retryable {
                        WorkerError::Unavailable
                    } else {
                        WorkerError::Failed
                    })
                })?;
        }
        drop(guard);
        Ok(())
    }

    /// Runs the task on the engine. Fails, keeping nothing, only on an object
    /// store failure that a retry may get past; every other outcome is kept.
    async fn run(
        &self, model: ModelId, seq: Seq, base: &str, tenant: &worker::Tenant,
        task: execute_request::Task,
    ) -> Result<Ran, Report<WorkerError>> {
        let (outcome, unwritten) = match task {
            execute_request::Task::ForwardBackward(task) => {
                match self.object.get(&task.input_key).await {
                    Ok(input) => {
                        match self.forward_backward(model, tenant, &input).await {
                            Ok(body) => {
                                let done = execute_response::Outcome::ForwardBackward(
                                    ForwardBackwardDone {
                                        output_key: task.output_key.clone(),
                                    },
                                );
                                let output = Output {
                                    key: task.output_key,
                                    body,
                                };
                                (done, vec![output])
                            }
                            Err(report) => (failed(seq, &report), Vec::new()),
                        }
                    }
                    // A missing or forbidden input fails the task instead of
                    // blocking every later one behind retries.
                    Err(report) if matches!(report.current_context(), ObjectError::Rejected) => {
                        (
                            failed(seq, &report.change_context(WorkerError::Failed)),
                            Vec::new(),
                        )
                    }
                    Err(report) => return Err(report.change_context(WorkerError::Unavailable)),
                }
            }
            execute_request::Task::OptimStep(params) => {
                let params = AdamParams {
                    learning_rate: params.learning_rate,
                    beta1: params.beta1,
                    beta2: params.beta2,
                    eps: params.eps,
                    weight_decay: params.weight_decay,
                    grad_clip_norm: params.grad_clip_norm,
                };
                let outcome = self.optim_step(model, tenant, params).await.map_or_else(
                    |report| failed(seq, &report),
                    |metrics| {
                        execute_response::Outcome::OptimStep(OptimStepDone {
                            metrics: metrics.into_iter().collect(),
                        })
                    },
                );
                (outcome, Vec::new())
            }
            execute_request::Task::SaveWeightsForSampler(task) => {
                match self.save_weights_for_sampler(model, tenant, base).await {
                    Ok(files) => {
                        let outputs = outputs(&task.prefix, files);
                        let done = execute_response::Outcome::SaveWeightsForSampler(
                            SaveWeightsForSamplerDone {
                                prefix: task.prefix,
                                size_bytes: size_bytes(&outputs),
                            },
                        );
                        (done, outputs)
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
            execute_request::Task::LoadState(task) => {
                let outcome = match self.load_state(model, tenant, &task).await {
                    Ok(()) => {
                        execute_response::Outcome::LoadState(LoadStateDone {
                            prefix: task.prefix,
                        })
                    }
                    Err(report) if matches!(report.current_context(), WorkerError::Unavailable) => {
                        return Err(report);
                    }
                    Err(report) => failed(seq, &report),
                };
                (outcome, Vec::new())
            }
        };
        Ok(Ran {
            seq,
            response: ExecuteResponse {
                outcome: Some(outcome),
            },
            unwritten,
        })
    }

    /// The encoded output of a forward-backward pass.
    async fn forward_backward(
        &self, model: ModelId, tenant: &worker::Tenant, input: &[u8],
    ) -> Result<Bytes, Report<WorkerError>> {
        let request = tinker::decode(input)?;
        let data = request.data.len();
        let output = {
            let _place = self.gate.enter(tenant).await;
            self.trainer.forward_backward(model, request).await?
        };
        if output.loss_fn_outputs.len() != data {
            return Err(Report::new(WorkerError::Failed).attach(format!(
                "engine returned {} outputs for {data} datums",
                output.loss_fn_outputs.len()
            )));
        }
        tinker::encode(output)
    }

    async fn optim_step(
        &self, model: ModelId, tenant: &worker::Tenant, params: AdamParams,
    ) -> Result<BTreeMap<String, f64>, Report<WorkerError>> {
        let metrics = {
            let _place = self.gate.enter(tenant).await;
            self.trainer.optim_step(model, params).await?
        };
        if let Some((key, value)) = metrics.iter().find(|(_, value)| !value.is_finite()) {
            return Err(Report::new(WorkerError::Failed)
                .attach(format!("engine returned metric {key} = {value}")));
        }
        Ok(metrics)
    }

    /// The files of the model's current adapter, in write order.
    async fn save_weights_for_sampler(
        &self, model: ModelId, tenant: &worker::Tenant, base: &str,
    ) -> Result<Vec<adapter::File>, Report<WorkerError>> {
        let weights = {
            let _place = self.gate.enter(tenant).await;
            self.trainer.save_weights_for_sampler(model).await?
        };
        adapter::files(&weights, base)
    }

    /// The files of the model's current training state, in write order.
    async fn save_state(
        &self, model: ModelId, tenant: &worker::Tenant, base: &str,
    ) -> Result<Vec<adapter::File>, Report<WorkerError>> {
        let state = {
            let _place = self.gate.enter(tenant).await;
            self.trainer.save_state(model).await?
        };
        state::files(&state, base)
    }

    /// Writes one of a task's outputs.
    async fn put(&self, key: &str, body: Bytes) -> Result<(), Report<ObjectError>> {
        // Chaos tests stand for an object store that refuses the write, as
        // after a credential expires.
        fail::fail_point!("worker_reject_output", |_| {
            Err(Report::new(ObjectError::Rejected).attach(format!("put {key}")))
        });
        self.object.put(key, body).await
    }

    /// Loads the state saved under `source.prefix` into the model.
    async fn load_state(
        &self, model: ModelId, tenant: &worker::Tenant, source: &worker::LoadState,
    ) -> Result<(), Report<WorkerError>> {
        let loaded = state::load(&self.object, &source.prefix, source.optimizer).await?;
        let _place = self.gate.enter(tenant).await;
        self.trainer.load_state(model, loaded).await
    }
}

/// The model's state as `generation` bound it.
fn owned(
    slot: &mut Option<Bound>, generation: Generation,
) -> Result<&mut Bound, Report<WorkerError>> {
    match slot {
        Some(bound) if bound.generation > generation => Err(Report::new(WorkerError::Superseded)),
        Some(bound) if bound.generation == generation => Ok(bound),
        _ => Err(Report::new(WorkerError::Unbound)),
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
    let (category, message) = match report.current_context() {
        WorkerError::Invalid(message) => (worker::ErrorCategory::User, message.clone()),
        other => (worker::ErrorCategory::Server, other.to_string()),
    };
    execute_response::Outcome::Failed(TaskFailed {
        category: category as i32,
        message,
    })
}

fn model_id(id: &str) -> Result<ModelId, Report<WorkerError>> {
    use error_stack::ResultExt;
    id.parse()
        .change_context_lazy(|| WorkerError::Invalid(format!("model_id {id:?} is not a model id")))
}
