//! Training models and their task logs as the API sees them: creating
//! models, appending tasks, and reading their results. Model actors run the
//! tasks.

use std::collections::BTreeMap;
use std::time::{Duration, SystemTime};

use bytes::Bytes;
use error_stack::{Report, ResultExt};
use metrl_error::ErrorKind;
use metrl_meta::{
    Append, Checkpoint, CheckpointPage, CheckpointRecord, CheckpointSearchPage,
    CheckpointSearchQuery, CopyTarget, Created, NewTask, StorageUsage, Store, Task,
    TrainingRunPage, TrainingRunRecord, View,
};
use metrl_object::ObjectError;
use metrl_telemetry::metric;
use metrl_types::{
    Base, CheckpointKind, ErrorCategory, LoraLayers, Model, ModelId, OrgId, Outcome, RequestId,
    Restore, Role, Seq, Source, TaskInput,
};
use uuid::Uuid;

use crate::error::DATABASE;
use crate::{ServerError, Sessions, Workers, checkpoint};

/// An object store failure as the API reports it: one a retry may get past
/// is 503; a missing or forbidden object is 500 and logged as an error,
/// because it needs an operator. The SDK retries both alike, so neither
/// ends a submission; `retrieve` reports an unreadable output as a failed
/// task instead.
pub(crate) fn object_store(report: Report<ObjectError>) -> Report<ServerError> {
    let context = match report.current_context().kind {
        ErrorKind::Internal => ServerError::internal("object store rejected the request"),
        _ => ServerError::unavailable("object store unavailable"),
    };
    report.change_context(context)
}

/// How a model starts, as a `create_model` or `load_weights` call asks.
pub enum NewModel {
    /// `create_model`: initialized from the seed.
    Created {
        base: String,
        lora_rank: u32,
        lora_layers: LoraLayers,
        /// Picked by the server when `None`.
        seed: Option<u64>,
        user_metadata: BTreeMap<String, String>,
    },
    /// `load_weights`: the checkpoint `path` names, on its base, rank, and
    /// layers. Only a training checkpoint restores the optimizer.
    Loaded {
        path: String,
        optimizer: bool,
        /// Must name the checkpoint's base when set.
        base: Option<String>,
        user_metadata: BTreeMap<String, String>,
    },
}

impl NewModel {
    /// Whether `model` is what this call asks for, so a retry may return it.
    fn created(&self, model: &Model) -> bool {
        match self {
            Self::Created {
                base,
                lora_rank,
                lora_layers,
                seed,
                user_metadata,
            } => {
                model.source.is_none()
                    && model.base == *base
                    && model.lora_rank == *lora_rank
                    && model.lora_layers == *lora_layers
                    && seed.is_none_or(|seed| seed == model.seed)
                    && model.user_metadata == *user_metadata
            }
            Self::Loaded {
                path,
                optimizer,
                base,
                user_metadata,
            } => {
                model.source.as_ref().is_some_and(|source| {
                    source.path == *path
                        && match source.restore {
                            Restore::State {
                                optimizer: restored,
                            } => restored == *optimizer,
                            Restore::Adapter => !*optimizer,
                        }
                }) && base.as_ref().is_none_or(|base| *base == model.base)
                    && model.user_metadata == *user_metadata
            }
        }
    }

    fn user_metadata(&self) -> &BTreeMap<String, String> {
        match self {
            Self::Created { user_metadata, .. } | Self::Loaded { user_metadata, .. } => {
                user_metadata
            }
        }
    }
}

/// What `weights_info` answers about a checkpoint.
pub struct WeightsInfo {
    pub base: String,
    pub lora_rank: u32,
    pub lora_layers: LoraLayers,
}

pub enum TrainingResult {
    Pending,
    /// Returned instead of a large protobuf payload when the caller set
    /// `allow_metadata_only = true`.
    CompleteMetadata {
        payload_size: u64,
    },
    Created(ModelId),
    /// A Tinker `ForwardBackwardOutput`.
    ForwardBackward(Bytes),
    OptimStep(BTreeMap<String, f64>),
    /// A named sampler save's `tinker://` path.
    SamplerPath(String),
    /// An unnamed sampler save's sampling session: its checkpoint's id.
    SamplingSession(RequestId),
    /// A training save's `tinker://` path.
    WeightsPath(String),
    /// An external weights save's `tinker://` path, and the size of its
    /// files.
    ExternalPath {
        path: String,
        size_bytes: u64,
    },
    /// The `tinker://` path a load read, and the model it loaded into.
    Loaded {
        path: String,
        model: ModelId,
    },
    Failed {
        category: ErrorCategory,
        message: String,
    },
}

/// The validated base, rank, target layers, and optional checkpoint source for
/// a new model.
struct ModelSpec {
    base: Base,
    lora_rank: u32,
    lora_layers: LoraLayers,
    source: Option<Source>,
}

#[derive(Clone)]
pub struct Training {
    pub(crate) store: Store,
    pub(crate) view: View,
    pub(crate) workers: Workers,
    pub(crate) object: metrl_object::Store,
    /// How long a task's result stays readable after it is recorded.
    result_ttl: Duration,
}

impl Training {
    pub fn new(
        store: Store, view: View, workers: Workers, object: metrl_object::Store,
        result_ttl: Duration,
    ) -> Self {
        Self {
            store,
            view,
            workers,
            object,
            result_ttl,
        }
    }

    /// Whether a result available since `at` has expired.
    fn expired(&self, at: SystemTime) -> bool {
        SystemTime::now()
            .duration_since(at)
            .is_ok_and(|age| age > self.result_ttl)
    }

    /// Waits until the view has changed since this handle last waited.
    pub async fn changed(&mut self) {
        self.view.changed().await;
    }

    /// Creates the model `id` on a base that a registered trainer serves. A
    /// retry returns the model the first call created, even if it reaches
    /// another server or the trainer left.
    pub async fn create_model(
        &self, org: &OrgId, sessions: &Sessions, id: ModelId, request: NewModel,
    ) -> Result<Model, Report<ServerError>> {
        let changed = || {
            Report::new(ServerError::invalid(
                "model creation retry changed the model",
            ))
        };
        // Only a finished upload's or copied weights' model names its own
        // checkpoint as its source, and no call created it, so none may return
        // it.
        if let NewModel::Loaded { path, .. } = &request
            && checkpoint::parse(path).is_some_and(|parsed| parsed.model == id)
        {
            return Err(Report::new(ServerError::invalid(
                "a model cannot load its own checkpoint",
            )));
        }
        let existing = self
            .store
            .model(org, id)
            .await
            .change_context(DATABASE)
            .attach(format!("model {id}"))?;
        if let Some(model) = existing {
            return request.created(&model).then_some(model).ok_or_else(changed);
        }
        sessions.heartbeat(org, id.session).await?;
        let ModelSpec {
            base,
            lora_rank,
            lora_layers,
            source,
        } = self.resolve_model(org, &request).await?;
        let request_id = RequestId(Uuid::now_v7());
        let seed = match &request {
            NewModel::Created {
                seed: Some(seed), ..
            } => *seed,
            // A loaded model's state replaces what the seed initializes.
            NewModel::Created { seed: None, .. } | NewModel::Loaded { .. } => {
                request_id.0.as_u64_pair().1
            }
        };
        let model = Model {
            id,
            org: org.clone(),
            request: request_id,
            base: base.name,
            base_revision: base.revision,
            arch: base.arch,
            tokenizer_id: base.tokenizer_id,
            lora_rank,
            lora_layers,
            seed,
            source,
            user_metadata: request.user_metadata().clone(),
        };
        // Another server may have created it for a concurrent retry. Only the
        // session's org gets past the heartbeat, so no other org holds the id.
        // The session may have ended since, on another server.
        let created = self
            .store
            .create_model(&model)
            .await
            .change_context(DATABASE)
            .attach(format!("model {id}"))?;
        match created {
            Created::Model(model) => {
                request
                    .created(&model)
                    .then_some(*model)
                    .ok_or_else(changed)
            }
            Created::AtLimit => {
                metrics::counter!(metric::ADMISSION_REJECTED_TOTAL, "kind" => "max_models")
                    .increment(1);
                Err(Report::new(ServerError::capacity(
                    "the org holds its max_models models with a live session",
                ))
                .attach(format!("org {}", org.0)))
            }
            Created::SessionEnded => Err(Report::new(ServerError::session_ended())),
        }
    }

    /// Resolves and validates the base, rank, target layers, revision, and
    /// checkpoint source for a new model.
    async fn resolve_model(
        &self, org: &OrgId, request: &NewModel,
    ) -> Result<ModelSpec, Report<ServerError>> {
        let (base, expected_revision, lora_rank, lora_layers, source) = match request {
            NewModel::Created {
                base,
                lora_rank,
                lora_layers,
                ..
            } => (base.clone(), None, *lora_rank, *lora_layers, None),
            NewModel::Loaded {
                path,
                optimizer,
                base,
                ..
            } => {
                let checkpoint = self.loaded(org, path, *optimizer, base.as_deref()).await?;
                let restore = match checkpoint.kind {
                    CheckpointKind::Training => {
                        Restore::State {
                            optimizer: *optimizer,
                        }
                    }
                    CheckpointKind::Sampler | CheckpointKind::External => Restore::Adapter,
                };
                let source = Source {
                    path: path.clone(),
                    prefix: checkpoint.prefix,
                    restore,
                };
                (
                    checkpoint.base,
                    Some(checkpoint.base_revision),
                    checkpoint.lora_rank,
                    checkpoint.lora_layers,
                    Some(source),
                )
            }
        };
        let base = self.trained_base(&base, lora_rank, lora_layers)?;
        if let Some(revision) = expected_revision
            && revision != base.revision
        {
            return Err(Report::new(ServerError::invalid(
                "no registered trainer serves the checkpoint's base revision",
            ))
            .attach(format!(
                "base {} expected revision {} registered revision {}",
                base.name, revision, base.revision
            )));
        }
        Ok(ModelSpec {
            base,
            lora_rank,
            lora_layers,
            source,
        })
    }

    /// The base a registered trainer serves as `name`, which must take
    /// adapters of `lora_rank` on `lora_layers`.
    pub(crate) fn trained_base(
        &self, name: &str, lora_rank: u32, lora_layers: LoraLayers,
    ) -> Result<Base, Report<ServerError>> {
        if !lora_layers.any() {
            return Err(Report::new(ServerError::invalid(
                "at least one of train_mlp, train_attn, or train_unembed must be true",
            )));
        }
        let base = self.workers.base(name, Role::Trainer).ok_or_else(|| {
            Report::new(ServerError::invalid(
                "base model is not served by a registered trainer",
            ))
        })?;
        if !(1..=base.max_lora_rank).contains(&lora_rank) {
            return Err(Report::new(ServerError::invalid(
                "lora rank must be between 1 and the base's max_lora_rank",
            ))
            .attach(format!("max_lora_rank {}", base.max_lora_rank)));
        }
        if base.lora_modules_for(lora_layers).is_empty() {
            return Err(Report::new(ServerError::invalid(
                "selected LoRA layers match no modules on this base",
            )));
        }
        Ok(base)
    }

    /// The checkpoint `path` names for a `load_weights` call, which must be
    /// on `base` when it names one. Only a training checkpoint holds the
    /// optimizer state that `optimizer` restores.
    async fn loaded(
        &self, org: &OrgId, path: &str, optimizer: bool, base: Option<&str>,
    ) -> Result<Checkpoint, Report<ServerError>> {
        let parsed = checkpoint::parse(path).ok_or_else(|| {
            Report::new(ServerError::invalid(
                "path must be tinker://<model_id>/{weights,sampler_weights,external_weights}/<name>",
            ))
        })?;
        if optimizer && parsed.kind != CheckpointKind::Training {
            return Err(Report::new(ServerError::invalid(
                "only a training checkpoint holds optimizer state; load a sampler or external \
                 weights checkpoint without the optimizer",
            )));
        }
        let checkpoint = checkpoint::by_path(&self.view, &self.store, org, &parsed)
            .await?
            .ok_or_else(|| Report::new(ServerError::not_found()))?;
        if base.is_some_and(|base| base != checkpoint.base) {
            return Err(Report::new(ServerError::invalid(
                "base_model must be the checkpoint's base model",
            ))
            .attach(format!("checkpoint base {}", checkpoint.base)));
        }
        Ok(checkpoint)
    }

    pub async fn model(&self, org: &OrgId, id: ModelId) -> Result<Model, Report<ServerError>> {
        self.store
            .model(org, id)
            .await
            .change_context(DATABASE)
            .attach(format!("model {id}"))?
            .ok_or_else(|| Report::new(ServerError::not_found()))
    }

    pub async fn training_run(
        &self, org: &OrgId, id: ModelId,
    ) -> Result<TrainingRunRecord, Report<ServerError>> {
        self.store
            .training_run(org, id)
            .await
            .change_context(DATABASE)
            .attach(format!("model {id}"))?
            .ok_or_else(|| Report::new(ServerError::not_found()))
    }

    pub async fn list_training_runs(
        &self, org: &OrgId, limit: u32, offset: u64,
    ) -> Result<TrainingRunPage, Report<ServerError>> {
        self.store
            .list_training_runs(org, limit, offset)
            .await
            .change_context(DATABASE)
            .attach(format!("org {}", org.0))
    }

    pub async fn list_model_checkpoints(
        &self, org: &OrgId, id: ModelId,
    ) -> Result<Vec<CheckpointRecord>, Report<ServerError>> {
        // Verify the model exists in this org so an unknown or cross-org id
        // returns 404 rather than an empty list.
        self.model(org, id).await?;
        self.store
            .list_model_checkpoints(org, id)
            .await
            .change_context(DATABASE)
            .attach(format!("model {id}"))
    }

    pub async fn list_user_checkpoints(
        &self, org: &OrgId, limit: u32, offset: u64,
    ) -> Result<CheckpointPage, Report<ServerError>> {
        self.store
            .list_user_checkpoints(org, limit, offset)
            .await
            .change_context(DATABASE)
            .attach(format!("org {}", org.0))
    }

    pub async fn search_checkpoints(
        &self, org: &OrgId, query: &CheckpointSearchQuery,
    ) -> Result<CheckpointSearchPage, Report<ServerError>> {
        self.store
            .search_checkpoints(org, query)
            .await
            .change_context(DATABASE)
            .attach(format!("org {}", org.0))
    }

    /// What the SDK needs to create a model for the checkpoint `path` names.
    /// Another org's checkpoint is not found.
    pub async fn weights_info(
        &self, org: &OrgId, path: &str,
    ) -> Result<WeightsInfo, Report<ServerError>> {
        let path = checkpoint::parse(path).ok_or_else(|| {
            Report::new(ServerError::invalid(
                "tinker_path must be tinker://<model_id>/{weights,sampler_weights,external_weights}/<name>",
            ))
        })?;
        let checkpoint = checkpoint::by_path(&self.view, &self.store, org, &path)
            .await?
            .ok_or_else(|| Report::new(ServerError::not_found()))?;
        Ok(WeightsInfo {
            base: checkpoint.base,
            lora_rank: checkpoint.lora_rank,
            lora_layers: checkpoint.lora_layers,
        })
    }

    /// What the org's named checkpoints hold.
    pub async fn storage_usage(&self, org: &OrgId) -> Result<StorageUsage, Report<ServerError>> {
        self.store
            .storage_usage(org)
            .await
            .change_context(DATABASE)
            .attach(format!("org {}", org.0))
    }

    /// Sets the checkpoint `path` names to expire `ttl_seconds` from now, or
    /// never. Another org's checkpoint is not found.
    pub async fn set_checkpoint_ttl(
        &self, org: &OrgId, path: &str, ttl_seconds: Option<u64>,
    ) -> Result<(), Report<ServerError>> {
        let path = checkpoint::parse(path).ok_or_else(|| {
            Report::new(ServerError::invalid(
                "checkpoint must be {weights,sampler_weights,external_weights}/<name> of a model",
            ))
        })?;
        let updated = self
            .store
            .set_checkpoint_ttl(org, path.model, path.kind, path.name, ttl_seconds)
            .await
            .change_context(DATABASE)
            .attach(format!("model {}, checkpoint {}", path.model, path.name))?;
        updated
            .then_some(())
            .ok_or_else(|| Report::new(ServerError::not_found()))
    }

    /// Deletes the checkpoint `path` names; sweeps delete its files once no
    /// row names them. Another org's checkpoint is not found.
    pub async fn delete_checkpoint(
        &self, org: &OrgId, path: &str,
    ) -> Result<(), Report<ServerError>> {
        let path = checkpoint::parse(path).ok_or_else(|| {
            Report::new(ServerError::invalid(
                "checkpoint must be {weights,sampler_weights,external_weights}/<name> of a model",
            ))
        })?;
        let deleted = self
            .store
            .delete_named_checkpoint(org, path.model, path.kind, path.name)
            .await
            .change_context(DATABASE)
            .attach(format!("model {}, checkpoint {}", path.model, path.name))?;
        deleted
            .then_some(())
            .ok_or_else(|| Report::new(ServerError::not_found()))
    }

    pub async fn copy_weights(
        &self, org: &OrgId, source_path: &str, target: &CopyTarget, ttl_seconds: Option<u64>,
        idempotency_key: Option<&str>,
    ) -> Result<String, Report<ServerError>> {
        checkpoint::copy_weights(
            &self.store,
            org,
            source_path,
            target,
            ttl_seconds,
            idempotency_key,
        )
        .await
    }

    /// Appends a task to the model's log. `body` is the forward-backward
    /// request, stored as the task's `input.pb`. A retry of the same seq
    /// returns the request that took it, and fails if its input changed.
    pub async fn submit(
        &self, org: &OrgId, model: ModelId, seq: Seq, input: TaskInput, body: Option<Bytes>,
    ) -> Result<RequestId, Report<ServerError>> {
        // Seqs are stored as bigint.
        if seq == Seq(0) || i64::try_from(seq.0).is_err() {
            return Err(Report::new(ServerError::invalid(
                "seq_id must be between 1 and 2^63 - 1",
            )));
        }
        if let Some(task) = self.view.task(model, seq) {
            return self.retried(org, task, &input, body.as_ref()).await;
        }
        self.model(org, model).await?;
        // A model takes no new task while its org's `max_pending_per_model`
        // wait, except the one it runs next: seq 1, or a seq whose predecessor
        // has an outcome. `parallel_fwdbwd_chunks` is false, so the SDK sends
        // chunks in seq order. Each exempt task is pending itself, so the next
        // seq is not exempt.
        let max = self.view.quotas(org).max_pending_per_model as usize;
        if self.view.pending_tasks(model) >= max && !self.runs_next(org, model, seq).await? {
            metrics::counter!(metric::ADMISSION_REJECTED_TOTAL, "kind" => "max_pending_per_model")
                .increment(1);
            return Err(Report::new(ServerError::capacity(
                "the model holds its max_pending_per_model pending tasks",
            ))
            .attach(format!("model {model}, {max} pending")));
        }
        let request = RequestId(Uuid::now_v7());
        if let Some(body) = &body {
            let key = metrl_object::task_input(org, model, seq, request);
            self.object
                .put(&key, body.clone())
                .await
                .map_err(object_store)
                .attach(format!("model {}, seq {}", model, seq.0))?;
        }
        let trace_ctx = metrl_telemetry::trace::traceparent();
        let task = NewTask {
            model,
            seq,
            request,
            org,
            input: &input,
            trace_ctx: trace_ctx.as_deref(),
        };
        let appended = self
            .store
            .insert_task(&task)
            .await
            .change_context(DATABASE)
            .attach(format!("model {}, seq {}", model, seq.0))?;
        if appended == Append::Appended {
            metrics::counter!(metric::TASKS_SUBMITTED_TOTAL, "kind" => metric::task_kind(&input))
                .increment(1);
            return Ok(request);
        }
        // The seq was taken after the view was read, or before it caught up;
        // or the model applied it, and a sweep deleted the task. A retry of a
        // task taken before the model ended still finds it.
        let taken = self
            .store
            .task(org, model, seq)
            .await
            .change_context(DATABASE)
            .attach(format!("model {}, seq {}", model, seq.0))?;
        match (taken, appended) {
            (Some(taken), _) => self.retried(org, taken, &input, body.as_ref()).await,
            (None, Append::Ended) => {
                Err(Report::new(ServerError::session_ended()).attach(format!("model {model}")))
            }
            (None, _) => {
                Err(Report::new(ServerError::expired())
                    .attach(format!("model {}, seq {}", model, seq.0)))
            }
        }
    }

    /// Whether the model runs `seq` next: it is seq 1, or its predecessor has
    /// an outcome. A sweep may have deleted the predecessor once it applied,
    /// so without it in the view, `applied` decides.
    async fn runs_next(
        &self, org: &OrgId, model: ModelId, seq: Seq,
    ) -> Result<bool, Report<ServerError>> {
        if seq == Seq(1) {
            return Ok(true);
        }
        let previous = Seq(seq.0 - 1);
        if let Some(task) = self.view.task(model, previous) {
            return Ok(task.outcome.is_some());
        }
        let applied = self
            .store
            .applied(org, model)
            .await
            .change_context(DATABASE)
            .attach(format!("model {model}"))?;
        Ok(applied.is_some_and(|applied| applied >= previous))
    }

    /// The request of `existing` if it holds the same input. Bodies are
    /// compared byte for byte, so callers must encode them canonically.
    async fn retried(
        &self, org: &OrgId, existing: Task, input: &TaskInput, body: Option<&Bytes>,
    ) -> Result<RequestId, Report<ServerError>> {
        if existing.org != *org {
            return Err(Report::new(ServerError::not_found()));
        }
        // Ties this request's trace to the one that submitted the task.
        if let Some(traceparent) = &existing.trace_ctx {
            metrl_telemetry::trace::link(&tracing::Span::current(), traceparent);
        }
        if existing
            .completed_at
            .is_some_and(|at| at.elapsed() > self.result_ttl)
        {
            return Err(Report::new(ServerError::expired())
                .attach(format!("model {}, seq {}", existing.model, existing.seq.0)));
        }
        if existing.input == TaskInput::Missing {
            return Err(Report::new(ServerError::invalid(
                "seq did not arrive in time and was skipped",
            ))
            .attach(format!("model {}, seq {}", existing.model, existing.seq.0)));
        }
        let changed = || Report::new(ServerError::invalid("task retry changed input"));
        if existing.input != *input {
            return Err(changed());
        }
        if let Some(body) = body {
            let key = metrl_object::task_input(
                &existing.org,
                existing.model,
                existing.seq,
                existing.request,
            );
            let stored = self
                .object
                .get(&key)
                .await
                .map_err(object_store)
                .attach_with(|| format!("model {}, seq {}", existing.model, existing.seq.0))?;
            if stored != body {
                return Err(changed());
            }
        }
        Ok(existing.request)
    }

    /// The result of a `create_model` call or a task. When
    /// `allow_metadata_only` is true, large completed protobuf outputs return
    /// [`TrainingResult::CompleteMetadata`] without reading the object store.
    pub async fn retrieve(
        &self, org: &OrgId, request: RequestId, allow_metadata_only: bool,
    ) -> Result<TrainingResult, Report<ServerError>> {
        let task = if let Some(task) = self.view.task_by_request(request) {
            Some(task)
        } else {
            // `models` is not published, and the view may not hold a task
            // this server has just accepted.
            let model = self
                .store
                .model_by_request(org, request)
                .await
                .change_context(DATABASE)
                .attach(format!("request {}", request.0))?;
            if let Some(model) = model {
                return Ok(match model.source {
                    Some(source) => {
                        TrainingResult::Loaded {
                            path: source.path,
                            model: model.id,
                        }
                    }
                    None => TrainingResult::Created(model.id),
                });
            }
            self.store
                .task_by_request(org, request)
                .await
                .change_context(DATABASE)
                .attach(format!("request {}", request.0))?
        };
        let Some(task) = task.filter(|task| task.org == *org) else {
            // Sweeps delete a task only once its result expired, so a request
            // issued longer ago may have been one.
            let issued = request.issued();
            return Err(Report::new(
                if issued.is_some_and(|issued| self.expired(issued)) {
                    ServerError::expired()
                } else {
                    ServerError::not_found()
                },
            ));
        };
        if task
            .completed_at
            .is_some_and(|at| at.elapsed() > self.result_ttl)
        {
            return Err(Report::new(ServerError::expired())
                .attach(format!("model {}, seq {}", task.model, task.seq.0)));
        }
        self.result(task, allow_metadata_only).await
    }

    /// Why a pending training request waits, when it waits for capacity: no
    /// registered worker trains its model's base revision. `None` while one
    /// does, or when the view does not hold the task yet.
    pub async fn paused(
        &self, org: &OrgId, request: RequestId,
    ) -> Result<Option<&'static str>, Report<ServerError>> {
        let Some(task) = self
            .view
            .task_by_request(request)
            .filter(|task| task.org == *org && task.outcome.is_none())
        else {
            return Ok(None);
        };
        let model = self.model(org, task.model).await?;
        Ok((!self
            .workers
            .serves(&model.base, &model.base_revision, Role::Trainer))
        .then_some("no registered worker trains this revision of the model's base"))
    }

    /// What a task of the caller's org answers with while its result is
    /// readable.
    async fn result(
        &self, task: Task, allow_metadata_only: bool,
    ) -> Result<TrainingResult, Report<ServerError>> {
        Ok(match task.outcome {
            None => TrainingResult::Pending,
            Some(Outcome::ForwardBackward {
                output_key,
                size_bytes,
            }) => {
                if allow_metadata_only && size_bytes > metrl_config::INLINE_PAYLOAD_LIMIT {
                    return Ok(TrainingResult::CompleteMetadata {
                        payload_size: size_bytes,
                    });
                }
                match self.object.get(&output_key).await {
                    Ok(output) => TrainingResult::ForwardBackward(output),
                    // The SDK retries a failed retrieve without limit, so an
                    // output that cannot be read answers as a failed task.
                    Err(report) if report.current_context().kind == ErrorKind::Internal => {
                        tracing::error!(
                            error = ?report,
                            model_id = %task.model,
                            seq = task.seq.0,
                            "task output cannot be read"
                        );
                        TrainingResult::Failed {
                            category: ErrorCategory::Server,
                            message: "the task ran, and a forward-backward's gradients still \
                                      count toward the next optimizer step, but its output \
                                      cannot be read"
                                .to_owned(),
                        }
                    }
                    Err(report) => {
                        return Err(object_store(report))
                            .attach(format!("model {}, seq {}", task.model, task.seq.0));
                    }
                }
            }
            Some(Outcome::OptimStep { metrics }) => TrainingResult::OptimStep(metrics),
            Some(Outcome::SaveWeightsForSampler { .. }) => {
                if let TaskInput::SaveWeightsForSampler {
                    name: Some(name), ..
                } = &task.input
                {
                    TrainingResult::SamplerPath(checkpoint::format(
                        task.model,
                        CheckpointKind::Sampler,
                        name,
                    ))
                } else {
                    TrainingResult::SamplingSession(task.request)
                }
            }
            Some(Outcome::SaveWeights { .. }) => {
                let TaskInput::SaveWeights { name, .. } = &task.input else {
                    return Err(Report::new(ServerError::internal(
                        "the task's outcome does not match its input",
                    ))
                    .attach(format!("model {}, seq {}", task.model, task.seq.0)));
                };
                TrainingResult::WeightsPath(checkpoint::format(
                    task.model,
                    CheckpointKind::Training,
                    name,
                ))
            }
            Some(Outcome::SaveWeightsExternal { size_bytes, .. }) => {
                let TaskInput::SaveWeightsExternal { name, .. } = &task.input else {
                    return Err(Report::new(ServerError::internal(
                        "the task's outcome does not match its input",
                    ))
                    .attach(format!("model {}, seq {}", task.model, task.seq.0)));
                };
                TrainingResult::ExternalPath {
                    path: checkpoint::format(task.model, CheckpointKind::External, name),
                    size_bytes,
                }
            }
            Some(Outcome::Failed { category, message }) => {
                TrainingResult::Failed { category, message }
            }
        })
    }
}
