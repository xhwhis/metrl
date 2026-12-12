//! Metric names, shared so every crate emits the same ones. Labels are limited
//! to `kind`, `role`, and `status`; the comment on each name says which it
//! carries and what the values mean.

// HTTP, on the server.
/// Counter. `kind` is the matched route, or `other` for a path no route
/// matches; `status` is the HTTP status code, or `cancelled` when the client
/// went away before the answer.
pub const HTTP_REQUESTS_TOTAL: &str = "metrl_http_requests_total";
/// Histogram, seconds, until the answer or the cancellation. `kind` is the
/// matched route, or `other`.
pub const HTTP_REQUEST_DURATION_SECONDS: &str = "metrl_http_request_duration_seconds";
/// Gauge, bytes, read from the bodies of requests still being handled, which
/// hold them in memory.
pub const REQUEST_BODY_BYTES: &str = "metrl_request_body_bytes";

// Tasks. Counted on the server that took the request; timed on the model
// owner that recorded the task's outcome.
/// Counter. `kind` is the task input (`forward_backward`, `optim_step`,
/// `save_weights_for_sampler`, `save_weights`, `save_weights_external`).
pub const TASKS_SUBMITTED_TOTAL: &str = "metrl_tasks_submitted_total";
/// Histogram, seconds, from a task entering the log to its dispatch by the
/// owner that recorded its outcome; a task taken over also waited through the
/// previous owner's attempt. `kind` is the task input.
pub const TASK_QUEUE_SECONDS: &str = "metrl_task_queue_seconds";
/// Histogram, seconds, from a task's dispatch to its recorded outcome. `kind`
/// is the task input, `status` is `done` or `failed` as recorded, so a save
/// whose name was taken is `failed`.
pub const TASK_DURATION_SECONDS: &str = "metrl_task_duration_seconds";
/// Counter of applied tasks run again to rebuild a trainer's state, after a
/// takeover or a lost trainer. A replay tried again after the trainer was
/// unavailable counts again.
pub const TASK_REPLAYS_TOTAL: &str = "metrl_task_replays_total";
/// Counter of auto checkpoints. `status` is `saved` or `failed`.
pub const AUTO_CHECKPOINTS_TOTAL: &str = "metrl_auto_checkpoints_total";

// Leases and model ownership, on the server.
/// Gauge of models this server owns, ended ones it is still releasing among
/// them.
pub const MODELS_OWNED: &str = "metrl_models_owned";
/// Counter of model generations this server acquired. `kind` is `new` for a
/// model's first owner, `takeover` for any later generation: taking a model
/// from another owner, handed over or lapsed, or re-acquiring it after this
/// server fenced itself. An actor restarted at a generation this server already
/// ran is not counted.
pub const LEASES_ACQUIRED_TOTAL: &str = "metrl_leases_acquired_total";
/// Histogram, seconds, of one lease-renewal round. `status` is `ok`,
/// `failed`, or `timeout`.
pub const LEASE_RENEW_DURATION_SECONDS: &str = "metrl_lease_renew_duration_seconds";
/// Counter of times this server stopped its actors because it could not renew
/// in time (fenced itself).
pub const LEASE_FENCED_TOTAL: &str = "metrl_lease_fenced_total";

// CDC, on the server.
/// Gauge, seconds, of how far the view may be behind the database.
pub const CDC_LAG_SECONDS: &str = "metrl_cdc_lag_seconds";
/// Gauge, 1 while the view is stale, 0 while fresh.
pub const VIEW_STALE: &str = "metrl_view_stale";
/// Counter of view rebuilds after a change stream ended.
pub const CDC_RESYNCS_TOTAL: &str = "metrl_cdc_resyncs_total";
/// Gauge, bytes, of the change rows decoded for a transaction not yet applied.
pub const CDC_BACKLOG_BYTES: &str = "metrl_cdc_backlog_bytes";

// Sampling, on the server.
/// Gauge of samples this server holds whose result is still pending.
pub const SAMPLES_INFLIGHT: &str = "metrl_samples_inflight";
/// Gauge, bytes, of the sample results this server holds in memory.
pub const SAMPLES_HELD_BYTES: &str = "metrl_samples_held_bytes";
/// Histogram, seconds, from taking a sample to its result. `status` is
/// `complete` or `failed`.
pub const SAMPLE_DURATION_SECONDS: &str = "metrl_sample_duration_seconds";
/// Counter of reads of a sample held by another server. `status` is `ok`,
/// `not_found`, `gone` (the sample or its holder is gone, including a holder
/// whose row lapsed, which is not asked), or `error`.
pub const PEER_READS_TOTAL: &str = "metrl_peer_reads_total";

// Admission, on the server.
/// Counter of requests answered 429. `kind` is the limit that was hit:
/// `max_sessions`, `max_models`, `max_pending_per_model`, `max_samplers`,
/// `max_uploads`, `sample_results` (this server's held samples), or
/// `max_sampling_inflight`.
pub const ADMISSION_REJECTED_TOTAL: &str = "metrl_admission_rejected_total";

// Worker gate and engine calls.
/// Gauge of engine calls running in the engine. `kind` is `sample` or `train`.
pub const ENGINE_CALLS_INFLIGHT: &str = "metrl_engine_calls_inflight";
/// Gauge of engine calls waiting for a place in the gate. `kind` is `sample`
/// or `train`.
pub const GATE_WAITING: &str = "metrl_gate_waiting";
/// Histogram, seconds, a call that found no free place waited for one; a call
/// that got one at once is not recorded. `kind` is `sample` or `train`.
pub const GATE_WAIT_SECONDS: &str = "metrl_gate_wait_seconds";
/// Histogram, seconds, of one engine call. `kind` is `sample` or `train`,
/// `status` is `ok` or `error` (user errors the engine rejected included).
pub const ENGINE_CALL_DURATION_SECONDS: &str = "metrl_engine_call_duration_seconds";
/// Gauge of model slots a worker holds: one per bound model, and one per model
/// a call is binding or releasing. A failed replay or cleanup may leave engine
/// state without a slot until `Release` runs.
pub const TRAINER_MODELS: &str = "metrl_trainer_models";
/// Counter of adapters a sampler downloaded and decoded, on a miss in its
/// cache of `cached_adapters`; one load serves the samples waiting for it.
/// `status` is `ok` or `error`.
pub const ADAPTER_LOADS_TOTAL: &str = "metrl_adapter_loads_total";
/// Counter of registration attempts a worker made. `status` is `ok`,
/// `rejected` (the server refused the worker, such as a conflicting base), or
/// `error` (unreachable, timed out, or another failure).
pub const WORKER_REGISTRATIONS_TOTAL: &str = "metrl_worker_registrations_total";

// Tokio runtime, on both the server and the worker.
/// Gauge of tokio runtime worker threads.
pub(crate) const RUNTIME_WORKERS: &str = "metrl_runtime_workers";
/// Gauge of live tokio tasks on the runtime.
pub(crate) const RUNTIME_ALIVE_TASKS: &str = "metrl_runtime_alive_tasks";
/// Gauge of tasks waiting in the tokio runtime's global queue.
pub(crate) const RUNTIME_GLOBAL_QUEUE_DEPTH: &str = "metrl_runtime_global_queue_depth";

/// Exports at 0 every server counter whose label values are known, and the
/// task-duration histograms whose `_count` series the dashboard reads as
/// rates. A series that first appears at 1 reads as no increase to Prometheus,
/// which would miss the first takeover, fence, replay, or failed task of each
/// server.
pub fn zero_server_counters() {
    for name in [TASK_REPLAYS_TOTAL, LEASE_FENCED_TOTAL, CDC_RESYNCS_TOTAL] {
        metrics::counter!(name).increment(0);
    }
    for kind in [
        "forward_backward",
        "optim_step",
        "save_weights_for_sampler",
        "save_weights",
        "save_weights_external",
    ] {
        metrics::counter!(TASKS_SUBMITTED_TOTAL, "kind" => kind).increment(0);
        for status in ["done", "failed"] {
            drop(metrics::histogram!(
                TASK_DURATION_SECONDS,
                "kind" => kind,
                "status" => status,
            ));
        }
    }
    for status in ["saved", "failed"] {
        metrics::counter!(AUTO_CHECKPOINTS_TOTAL, "status" => status).increment(0);
    }
    for kind in ["new", "takeover"] {
        metrics::counter!(LEASES_ACQUIRED_TOTAL, "kind" => kind).increment(0);
    }
    for kind in [
        "max_sessions",
        "max_models",
        "max_pending_per_model",
        "max_samplers",
        "max_uploads",
        "sample_results",
        "max_sampling_inflight",
    ] {
        metrics::counter!(ADMISSION_REJECTED_TOTAL, "kind" => kind).increment(0);
    }
    for status in ["ok", "not_found", "gone", "error"] {
        metrics::counter!(PEER_READS_TOTAL, "status" => status).increment(0);
    }
}

/// Exports the worker's counters at 0, as [`zero_server_counters`] does the
/// server's.
pub fn zero_worker_counters() {
    for status in ["ok", "error"] {
        metrics::counter!(ADAPTER_LOADS_TOTAL, "status" => status).increment(0);
    }
    for status in ["ok", "rejected", "error"] {
        metrics::counter!(WORKER_REGISTRATIONS_TOTAL, "status" => status).increment(0);
    }
}

/// The `kind` label value for a task input.
pub fn task_kind(input: &metrl_types::TaskInput) -> &'static str {
    use metrl_types::TaskInput;
    match input {
        TaskInput::ForwardBackward => "forward_backward",
        TaskInput::OptimStep(_) => "optim_step",
        TaskInput::SaveWeightsForSampler { .. } => "save_weights_for_sampler",
        TaskInput::SaveWeights { .. } => "save_weights",
        TaskInput::SaveWeightsExternal { .. } => "save_weights_external",
        TaskInput::Missing => "missing",
    }
}
