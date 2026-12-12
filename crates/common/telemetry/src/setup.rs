use std::time::Duration;

use axum::{Router, routing};
use error_stack::{Report, ResultExt};
use metrics_exporter_prometheus::{Matcher, PrometheusBuilder, PrometheusHandle};
use metrl_config::TelemetryConfig;
use opentelemetry::KeyValue;
use opentelemetry::trace::{SpanKind, TraceState};
use opentelemetry_sdk::trace::{
    Sampler, SamplingDecision, SamplingResult, SdkTracerProvider, ShouldSample,
};
use opentelemetry_semantic_conventions as semconv;
use parking_lot::Mutex;
use tracing_subscriber::EnvFilter;
use tracing_subscriber::filter::LevelFilter;

use crate::{TelemetryError, metric};

/// How often the recorder drains histogram samples and the runtime sampler
/// reports its gauges.
const UPKEEP: Duration = Duration::from_secs(5);

/// Seconds buckets for request latencies, from a millisecond to half a minute.
const LATENCY_BUCKETS: &[f64] = &[
    0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0,
];

/// Seconds buckets for engine calls and what waits on them, which run from
/// tens of milliseconds to minutes.
const ENGINE_BUCKETS: &[f64] = &[
    0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0, 120.0, 300.0,
];

/// The histograms that use [`ENGINE_BUCKETS`]; every other one uses
/// [`LATENCY_BUCKETS`].
const ENGINE_HISTOGRAMS: [&str; 5] = [
    metric::ENGINE_CALL_DURATION_SECONDS,
    metric::GATE_WAIT_SECONDS,
    metric::TASK_QUEUE_SECONDS,
    metric::TASK_DURATION_SECONDS,
    metric::SAMPLE_DURATION_SECONDS,
];

/// What [`init`] installed.
pub struct Telemetry {
    /// Serves `/metrics` and `/live` on the system port; each process adds
    /// its own [`ready`].
    pub router: Router,
    /// `None` while traces are not exported.
    provider: Option<SdkTracerProvider>,
}

impl Telemetry {
    /// Exports the spans that finished but wait for their batch, so a process
    /// that stops loses none. A span still open is not exported.
    pub async fn flush(&self) {
        let Some(provider) = self.provider.clone() else {
            return;
        };
        // Waits for the exporter, so it runs off the async workers.
        match tokio::task::spawn_blocking(move || provider.force_flush()).await {
            Ok(Ok(())) => {}
            Ok(Err(error)) => tracing::warn!(%error, "cannot export the last spans"),
            Err(error) => tracing::warn!(%error, "cannot export the last spans"),
        }
    }
}

/// What the first [`init`] installed, and what it was asked for.
struct Installed {
    prometheus: PrometheusHandle,
    provider: Option<SdkTracerProvider>,
    service: &'static str,
    instance: String,
    endpoint: Option<String>,
}

/// Installs the global log subscriber and metrics recorder, spawns the upkeep
/// and runtime samplers, and returns the router for the system port. Logs are
/// filtered by `METRL_LOG`, in `EnvFilter` syntax (default `info`), and
/// written to stdout as text or, with `METRL_LOG_FORMAT=jsonl`, one JSON
/// object per line. With `config.otlp_endpoint` set, spans at `info` and
/// above are also exported there over OTLP gRPC, whatever `METRL_LOG` says,
/// from `service` (`metrl-server` or `metrl-worker`) and its
/// `instance` id; an empty endpoint, as an unset variable interpolates to,
/// exports none. Must run inside a tokio runtime, whose metrics it samples and
/// on which the exporter's channel runs. Later calls install nothing and
/// return what the first installed, so a process may serve more than once.
pub fn init(
    service: &'static str, instance: &str, config: &TelemetryConfig,
) -> Result<Telemetry, Report<TelemetryError>> {
    static INSTALLED: Mutex<Option<Installed>> = Mutex::new(None);
    let endpoint = config
        .otlp_endpoint
        .as_deref()
        .filter(|endpoint| !endpoint.is_empty());
    let mut installed = INSTALLED.lock();
    if let Some(first) = installed.as_ref() {
        if (
            first.service,
            first.instance.as_str(),
            first.endpoint.as_deref(),
        ) != (service, instance, endpoint)
        {
            tracing::warn!(
                service = first.service,
                instance = first.instance,
                endpoint = first.endpoint,
                "telemetry is installed already; keeping its service, instance, and endpoint"
            );
        }
        return Ok(Telemetry {
            router: router(first.prometheus.clone()),
            provider: first.provider.clone(),
        });
    }
    // Everything that can fail runs before the subscriber is installed, so a
    // failed call leaves nothing behind; a provider dropped on failure shuts
    // its exporter down.
    let builder = PrometheusBuilder::new()
        .set_buckets_for_metric(Matcher::Suffix("_seconds".to_owned()), LATENCY_BUCKETS)
        .change_context(TelemetryError)?;
    // `Full` matchers win over `Suffix` ones.
    let builder = ENGINE_HISTOGRAMS
        .into_iter()
        .try_fold(builder, |builder, name| {
            builder.set_buckets_for_metric(Matcher::Full(name.to_owned()), ENGINE_BUCKETS)
        })
        .change_context(TelemetryError)?;
    let logs = log_filter()?;
    let format = log_format()?;
    let provider = endpoint
        .map(|endpoint| tracer_provider(service, instance, endpoint))
        .transpose()?;
    let prometheus = builder.install_recorder().change_context(TelemetryError)?;
    install_subscriber(logs, format, provider.as_ref());
    spawn_upkeep(prometheus.clone());
    spawn_runtime_sampler();
    *installed = Some(Installed {
        prometheus: prometheus.clone(),
        provider: provider.clone(),
        service,
        instance: instance.to_owned(),
        endpoint: endpoint.map(str::to_owned),
    });
    drop(installed);
    Ok(Telemetry {
        router: router(prometheus),
        provider,
    })
}

/// How log lines are written.
#[derive(Clone, Copy, Debug)]
enum LogFormat {
    Text,
    /// One JSON object per line, for log collectors.
    Jsonl,
}

/// `METRL_LOG`, or `info` when it is unset or empty.
fn log_filter() -> Result<EnvFilter, Report<TelemetryError>> {
    match std::env::var("METRL_LOG") {
        Ok(directives) if !directives.is_empty() => {
            EnvFilter::try_new(&directives)
                .change_context(TelemetryError)
                .attach_with(|| format!("METRL_LOG={directives}"))
        }
        _ => Ok(EnvFilter::new("info")),
    }
}

/// `METRL_LOG_FORMAT`, `text` when it is unset or empty.
fn log_format() -> Result<LogFormat, Report<TelemetryError>> {
    match std::env::var("METRL_LOG_FORMAT").as_deref() {
        Ok("" | "text") | Err(_) => Ok(LogFormat::Text),
        Ok("jsonl") => Ok(LogFormat::Jsonl),
        Ok(other) => {
            Err(Report::new(TelemetryError).attach(format!(
                "METRL_LOG_FORMAT={other} is neither text nor jsonl"
            )))
        }
    }
}

/// Installs the log subscriber, and with `provider` the layer that exports
/// spans through it. Each layer has its own filter, so quieting logs exports
/// no fewer spans. Fails only if the process already installed a subscriber,
/// which then keeps receiving the logs.
fn install_subscriber(logs: EnvFilter, format: LogFormat, provider: Option<&SdkTracerProvider>) {
    use opentelemetry::trace::TracerProvider;
    use tracing_subscriber::Layer;
    use tracing_subscriber::layer::SubscriberExt;
    use tracing_subscriber::util::SubscriberInitExt;
    let lines = match format {
        LogFormat::Text => tracing_subscriber::fmt::layer().boxed(),
        LogFormat::Jsonl => tracing_subscriber::fmt::layer().json().boxed(),
    };
    let spans = provider.map(|provider| {
        tracing_opentelemetry::layer()
            .with_tracer(provider.tracer("metrl"))
            .with_filter(LevelFilter::INFO)
    });
    tracing_subscriber::registry()
        .with(lines.with_filter(logs))
        .with(spans)
        .try_init()
        .ok();
}

/// Exports spans to `endpoint`, a plain `http://` address, in batches,
/// sampled by [`Entry`] at the root. `OTEL_BSP_SCHEDULE_DELAY`,
/// `OTEL_BSP_MAX_QUEUE_SIZE`, and `OTEL_BSP_MAX_EXPORT_BATCH_SIZE` tune the
/// batches.
fn tracer_provider(
    service: &'static str, instance: &str, endpoint: &str,
) -> Result<SdkTracerProvider, Report<TelemetryError>> {
    use opentelemetry_otlp::WithExportConfig;
    let plain = endpoint.parse::<axum::http::Uri>().is_ok_and(|uri| {
        uri.scheme() == Some(&axum::http::uri::Scheme::HTTP)
            && uri.host().is_some_and(|host| !host.is_empty())
    });
    if !plain {
        return Err(Report::new(TelemetryError).attach(format!(
            "OTLP endpoint {endpoint} must be a plain http:// URL with a host"
        )));
    }
    let exporter = opentelemetry_otlp::SpanExporter::builder()
        .with_tonic()
        .with_endpoint(endpoint)
        .build()
        .change_context(TelemetryError)
        .attach_with(|| format!("OTLP endpoint {endpoint}"))?;
    let resource = opentelemetry_sdk::Resource::builder()
        .with_service_name(service)
        .with_attribute(KeyValue::new(
            semconv::resource::SERVICE_INSTANCE_ID,
            instance.to_owned(),
        ))
        .build();
    Ok(SdkTracerProvider::builder()
        .with_batch_exporter(exporter)
        .with_sampler(Sampler::ParentBased(Box::new(Entry)))
        .with_resource(resource)
        .build())
}

/// Samples a span without a parent only when it is a server span, which a
/// request entering the cluster opens. A child follows its parent's decision,
/// so a trace is decided where its request enters, and the background loops,
/// whose spans live as long as the process, start none.
#[derive(Clone, Debug)]
struct Entry;

impl ShouldSample for Entry {
    fn should_sample(
        &self, _parent: Option<&opentelemetry::Context>, _trace: opentelemetry::trace::TraceId,
        _name: &str, kind: &SpanKind, _attributes: &[KeyValue],
        _links: &[opentelemetry::trace::Link],
    ) -> SamplingResult {
        let decision = if *kind == SpanKind::Server {
            SamplingDecision::RecordAndSample
        } else {
            SamplingDecision::Drop
        };
        SamplingResult {
            decision,
            attributes: Vec::new(),
            trace_state: TraceState::default(),
        }
    }
}

/// Drains histogram samples into their buckets every [`UPKEEP`]. A scrape
/// drains them too; this bounds what piles up while nothing scrapes.
fn spawn_upkeep(prometheus: PrometheusHandle) {
    use tracing::Instrument;
    tokio::spawn(
        async move {
            let mut ticks = tokio::time::interval(UPKEEP);
            loop {
                ticks.tick().await;
                prometheus.run_upkeep();
            }
        }
        .instrument(tracing::info_span!("metrics_upkeep")),
    );
}

/// Reports the current tokio runtime's worker count, alive tasks, and global
/// queue depth every [`UPKEEP`], so a scrape need not read the runtime itself.
/// These need no `tokio_unstable`.
fn spawn_runtime_sampler() {
    use tracing::Instrument;
    let handle = tokio::runtime::Handle::current();
    tokio::spawn(
        async move {
            let runtime = handle.metrics();
            let mut ticks = tokio::time::interval(UPKEEP);
            loop {
                ticks.tick().await;
                metrics::gauge!(metric::RUNTIME_WORKERS).set(runtime.num_workers() as f64);
                metrics::gauge!(metric::RUNTIME_ALIVE_TASKS).set(runtime.num_alive_tasks() as f64);
                metrics::gauge!(metric::RUNTIME_GLOBAL_QUEUE_DEPTH)
                    .set(runtime.global_queue_depth() as f64);
            }
        }
        .instrument(tracing::info_span!("runtime_metrics")),
    );
}

fn router(prometheus: PrometheusHandle) -> Router {
    Router::new()
        .route(
            "/metrics",
            routing::get(move || async move { prometheus.render() }),
        )
        .route("/live", routing::get(|| async { "live" }))
}

/// `/ready` for the system port: 200 while `ready` says so, 503 otherwise.
/// `/live` answers while the process runs; `/ready` only while it can do its
/// work, so a probe can take it out of rotation without restarting it.
pub fn ready(ready: impl Fn() -> bool + Clone + Send + Sync + 'static) -> Router {
    use axum::http::StatusCode;
    Router::new().route(
        "/ready",
        routing::get(move || {
            async move {
                if ready() {
                    (StatusCode::OK, "ready")
                } else {
                    (StatusCode::SERVICE_UNAVAILABLE, "not ready")
                }
            }
        }),
    )
}
