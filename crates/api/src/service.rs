use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use axum::body::Body;
use axum::extract::{DefaultBodyLimit, FromRef, MatchedPath, Request, State};
use axum::http::StatusCode;
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use axum::{Json, Router, routing};
use metrl_server::{Sampling, Sessions, Training};
use metrl_telemetry::metric;
use serde::Serialize;
use serde_json::json;
use tokio_util::sync::CancellationToken;

use crate::error::ApiError;
use crate::{external, futures, rest, sampling, training};

/// Routes the Tinker SDK calls that Metrl does not implement. They answer
/// 400 saying so, instead of 404, so a client tells them from an unknown id.
/// Left out: `/telemetry`, which the SDK posts to on its own, keeps answering
/// 404.
const NOT_IMPLEMENTED: [&str; 8] = [
    "/audit",
    "/auth/apikey/me",
    "/auth/token",
    "/billing/usage/events",
    "/create_custom_loss",
    "/sessions/{session_id}/project",
    "/sessions/{session_id}/trace_export",
    "/training_runs/{model_id}/checkpoints/{kind}/{name}/publish",
];

/// Not 501: the SDK's clients retry every 5xx for 5 minutes, whatever
/// `x-should-retry` says, and nothing here changes on a retry.
async fn not_implemented() -> Response {
    (
        StatusCode::BAD_REQUEST,
        Json(json!({"error": "Metrl does not implement this route"})),
    )
        .into_response()
}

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
    let span = metrl_telemetry::trace::http_span(request.method(), route, request.headers());
    let response = next.run(request).instrument(span.clone()).await;
    metrl_telemetry::trace::record_http_status(&span, response.status());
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

fn rest_routes() -> Router<Services> {
    Router::new()
        .route("/sessions", routing::get(rest::list_sessions))
        .route("/sessions/search", routing::post(rest::search_sessions))
        .route("/sessions/{session_id}", routing::get(rest::get_session))
        .route("/training_runs", routing::get(rest::list_training_runs))
        .route(
            "/training_runs/{model_id}",
            routing::get(rest::get_training_run),
        )
        .route(
            "/training_runs/{model_id}/checkpoints",
            routing::get(rest::list_model_checkpoints),
        )
        .route("/checkpoints", routing::get(rest::list_user_checkpoints))
        .route(
            "/checkpoints/search",
            routing::post(rest::search_checkpoints),
        )
}

pub fn router(
    sampling: Sampling, sessions: Sessions, training: Training, shutdown: CancellationToken,
) -> Router {
    let api = Router::new()
        .route("/healthz", routing::get(healthz))
        .route("/client/config", routing::post(sampling::config))
        .route(
            "/client/dynamic_config",
            routing::post(sampling::dynamic_config),
        )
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
            "/join_sampling_session",
            routing::post(sampling::join_sampler),
        )
        .route(
            "/get_server_capabilities",
            routing::get(sampling::capabilities),
        )
        .route("/samplers/{sampler_id}", routing::get(sampling::sampler))
        .route(
            "/asample",
            routing::post(sampling::sample).layer(DefaultBodyLimit::max(sampling::MAX_BODY)),
        )
        .route("/create_model", routing::post(training::create_model))
        .route("/get_info", routing::post(training::get_info))
        .route(
            "/forward_backward",
            routing::post(training::forward_backward)
                .layer(DefaultBodyLimit::max(training::MAX_BODY)),
        )
        .route("/optim_step", routing::post(training::optim_step))
        .route(
            "/save_weights_for_sampler",
            routing::post(training::save_weights_for_sampler),
        )
        .route("/save_weights", routing::post(training::save_weights))
        .route(
            "/save_weights_external",
            routing::post(training::save_weights_external),
        )
        .route("/load_weights", routing::post(training::load_weights))
        .route("/copy_weights", routing::post(training::copy_weights))
        .route("/weights_info", routing::post(training::weights_info))
        .route(
            "/training_runs/{model_id}/checkpoints/{kind}/{name}",
            routing::delete(training::delete_checkpoint),
        )
        .route(
            "/training_runs/{model_id}/checkpoints/{kind}/{name}/ttl",
            routing::put(training::set_checkpoint_ttl),
        )
        .route(
            "/training_runs/{model_id}/checkpoints/{kind}/{name}/external_weights_urls",
            routing::get(external::urls),
        )
        .route(
            "/external_weights_upload_start",
            routing::post(external::upload_start),
        )
        .route(
            "/external_weights_upload_finish",
            routing::post(external::upload_finish),
        )
        .route(
            "/billing/usage/checkpoints/current",
            routing::get(training::checkpoint_storage_usage),
        )
        .route("/retrieve_future", routing::post(futures::retrieve))
        .route("/retrieve_futures", routing::post(futures::retrieve_multi))
        .route("/cancel_future", routing::post(futures::cancel))
        .merge(rest_routes());
    let api = NOT_IMPLEMENTED
        .into_iter()
        .fold(api, |api, path| {
            api.route(path, routing::any(not_implemented))
        })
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
