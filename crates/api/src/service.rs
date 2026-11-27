use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use axum::body::Body;
use axum::extract::{DefaultBodyLimit, FromRef, MatchedPath, Request, State};
use axum::http::StatusCode;
use axum::middleware::Next;
use axum::response::Response;
use axum::{Json, Router, routing};
use metrl_server::{Sampling, Sessions, Training};
use metrl_telemetry::metric;
use serde::Serialize;
use tokio_util::sync::CancellationToken;

use crate::error::ApiError;
use crate::{futures, sampling, training};

/// Larger request bodies get 413.
const MAX_BODY: usize = 256 << 20;

/// Counts each request by route and status and times it, and gauges the
/// bytes read from its body while it is handled. The route is the matched
/// path, so one label covers every id, and an unmatched path falls to
/// `other`.
async fn measure(matched: Option<MatchedPath>, request: Request, next: Next) -> Response {
    use futures_util::StreamExt;
    let read = Arc::new(AtomicU64::new(0));
    let mut handled = Handled {
        kind: matched
            .as_ref()
            .map_or("other", MatchedPath::as_str)
            .to_owned(),
        started: Instant::now(),
        read: Arc::clone(&read),
        status: None,
    };
    // Counted as the handler reads it, so a body never read, as one a 401
    // answers, counts nothing.
    let request = request.map(|body| {
        Body::from_stream(body.into_data_stream().inspect(move |chunk| {
            if let Ok(chunk) = chunk {
                read.fetch_add(chunk.len() as u64, Ordering::Relaxed);
                metrics::gauge!(metric::REQUEST_BODY_BYTES).increment(chunk.len() as f64);
            }
        }))
    });
    let response = next.run(request).await;
    handled.status = Some(response.status());
    response
}

/// Runs each request in a server span named after its method and route,
/// which starts a trace of its own. A caller's `traceparent` is linked, not
/// continued, so no client decides whether a request is traced. Health
/// probes and paths no route matches, which load balancers and SDKs send
/// all the time, start none.
async fn trace(matched: Option<MatchedPath>, request: Request, next: Next) -> Response {
    use tracing::Instrument;
    let Some(route) = matched
        .as_ref()
        .map(MatchedPath::as_str)
        .filter(|route| *route != "/api/v1/healthz")
    else {
        return next.run(request).await;
    };
    let method = request.method().clone();
    let span = tracing::info_span!(
        parent: None,
        "request",
        otel.name = %format_args!("{method} {route}"),
        otel.kind = "server",
        otel.status_code = tracing::field::Empty,
        http.request.method = %method,
        http.route = route,
        http.response.status_code = tracing::field::Empty,
    );
    metrl_telemetry::trace::link_from_headers(&span, request.headers());
    let response = next.run(request).instrument(span.clone()).await;
    span.record("http.response.status_code", response.status().as_u16());
    if response.status().is_server_error() {
        span.record("otel.status_code", "error");
    }
    response
}

/// A request being handled. Dropped once it is answered, or when the client
/// goes away first and the handler is dropped, so every request is counted
/// and its body bytes leave the gauge.
struct Handled {
    kind: String,
    started: Instant,
    /// Bytes read from the body so far.
    read: Arc<AtomicU64>,
    /// The answer's status; `None` while there is none.
    status: Option<StatusCode>,
}

impl Drop for Handled {
    fn drop(&mut self) {
        metrics::gauge!(metric::REQUEST_BODY_BYTES)
            .decrement(self.read.load(Ordering::Relaxed) as f64);
        let status = self.status.map_or_else(
            || "cancelled".to_owned(),
            |status| status.as_u16().to_string(),
        );
        metrics::histogram!(metric::HTTP_REQUEST_DURATION_SECONDS, "kind" => self.kind.clone())
            .record(self.started.elapsed());
        metrics::counter!(
            metric::HTTP_REQUESTS_TOTAL,
            "kind" => std::mem::take(&mut self.kind),
            "status" => status,
        )
        .increment(1);
    }
}

#[derive(Clone)]
struct Services {
    sampling: Sampling,
    sessions: Sessions,
    training: Training,
    /// Cancelled when the server starts shutting down.
    shutdown: CancellationToken,
}

impl FromRef<Services> for Sampling {
    fn from_ref(services: &Services) -> Self {
        services.sampling.clone()
    }
}

impl FromRef<Services> for Sessions {
    fn from_ref(services: &Services) -> Self {
        services.sessions.clone()
    }
}

impl FromRef<Services> for Training {
    fn from_ref(services: &Services) -> Self {
        services.training.clone()
    }
}

impl FromRef<Services> for CancellationToken {
    fn from_ref(services: &Services) -> Self {
        services.shutdown.clone()
    }
}

#[derive(Serialize)]
struct HealthResponse {
    status: &'static str,
}

async fn healthz(State(service): State<Sampling>) -> Result<Json<HealthResponse>, ApiError> {
    service.ensure_fresh()?;
    Ok(Json(HealthResponse { status: "ok" }))
}

pub fn router(
    sampling: Sampling, sessions: Sessions, training: Training, shutdown: CancellationToken,
) -> Router {
    let api = Router::new()
        .route("/healthz", routing::get(healthz))
        .route("/client/config", routing::post(sampling::config))
        .route("/create_session", routing::post(sampling::create_session))
        .route("/session_heartbeat", routing::post(sampling::heartbeat))
        .route(
            "/sessions/{session_id}/finish",
            routing::post(sampling::finish_session),
        )
        .route(
            "/create_sampling_session",
            routing::post(sampling::create_sampler),
        )
        .route(
            "/get_server_capabilities",
            routing::get(sampling::capabilities),
        )
        .route("/samplers/{sampler_id}", routing::get(sampling::sampler))
        .route("/asample", routing::post(sampling::sample))
        .route("/create_model", routing::post(training::create_model))
        .route("/get_info", routing::post(training::get_info))
        .route(
            "/forward_backward",
            routing::post(training::forward_backward).layer(DefaultBodyLimit::max(MAX_BODY)),
        )
        .route("/optim_step", routing::post(training::optim_step))
        .route(
            "/save_weights_for_sampler",
            routing::post(training::save_weights_for_sampler),
        )
        .route("/save_weights", routing::post(training::save_weights))
        .route("/load_weights", routing::post(training::load_weights))
        .route("/weights_info", routing::post(training::weights_info))
        .route(
            "/training_runs/{model_id}/checkpoints/{kind}/{name}",
            routing::delete(training::delete_checkpoint),
        )
        .route(
            "/billing/usage/checkpoints/current",
            routing::get(training::checkpoint_storage_usage),
        )
        .route("/retrieve_future", routing::post(futures::retrieve))
        .with_state(Services {
            sampling,
            sessions,
            training,
            shutdown,
        });
    // Layered after nesting, so they also see paths no route matches.
    Router::new()
        .nest("/api/v1", api)
        .layer(axum::middleware::from_fn(measure))
        .layer(axum::middleware::from_fn(trace))
}
