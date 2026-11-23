use std::time::Duration;

use axum::Json;
use axum::extract::{FromRequest, Request, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use error_stack::Report;
use metrl_server::{Sampling, ServerError, Training};
use metrl_types::RequestId;
use serde::Deserialize;
use serde_json::json;
use tokio::time;
use tokio_util::sync::CancellationToken;

use crate::error::ApiError;
use crate::extract::{self, ApiJson};
use crate::{sampling, training};

/// How long `retrieve_future` holds a request it cannot answer yet. The SDK
/// retries 408 and 5xx at once, so answering sooner makes it spin; it gives
/// each call 45 seconds.
const POLL: Duration = Duration::from_secs(25);

#[derive(Deserialize)]
pub(crate) struct Retrieve {
    request_id: RequestId,
}

/// Waits until the request is done, [`POLL`] passes, or the server starts
/// shutting down, whose drain would otherwise wait for every poll. A sample
/// waits on the server that holds it. A pending training request and an
/// unavailable view, database, object store, or peer are retried on every
/// view change.
///
/// A rejected key answers before the body is read. While the view is stale
/// the key cannot be judged, so it is checked again on each try; answering
/// the stale view with 503 at once would make the SDK retry in a loop.
pub(crate) async fn retrieve(
    State(service): State<Sampling>, State(mut training): State<Training>,
    State(shutdown): State<CancellationToken>, headers: HeaderMap, body: Request,
) -> Result<Response, ApiError> {
    if let Err(report) = extract::org(&service, &headers)
        && !matches!(report.current_context(), ServerError::Unavailable(_))
    {
        return Err(report.into());
    }
    let request = match ApiJson::<Retrieve>::from_request(body, &()).await {
        Ok(ApiJson(request)) => request,
        Err(rejection) => return Ok(rejection),
    };
    let deadline = time::Instant::now() + POLL;
    loop {
        let answer = tokio::select! {
            answer = poll(&service, &training, &headers, request.request_id, deadline) => answer,
            () = shutdown.cancelled() => Ok(None),
        };
        let waiting = match &answer {
            // A pending sample was already waited for until the deadline, on
            // the server that holds it.
            Ok(response) => response.is_none() && request.request_id.sample_tag().is_none(),
            Err(report) => matches!(report.current_context(), ServerError::Unavailable(_)),
        };
        if !waiting || time::Instant::now() >= deadline || shutdown.is_cancelled() {
            let response = match answer? {
                Some(response) => response,
                None if shutdown.is_cancelled() => try_again(request.request_id, None),
                None => {
                    // The request is still queued; failing to tell why only
                    // leaves out the reason.
                    let paused = paused(&service, &training, &headers, request.request_id)
                        .await
                        .unwrap_or_else(|report| {
                            tracing::warn!(error = ?report, "cannot tell why a request waits");
                            None
                        });
                    try_again(request.request_id, paused)
                }
            };
            return Ok(response);
        }
        tokio::select! {
            () = training.changed() => {}
            () = shutdown.cancelled() => {}
            () = time::sleep_until(deadline) => {}
        }
    }
}

/// The answer for a finished request, or `None` while it is pending. A
/// sample's id tells which server holds it, which waits for it until
/// `deadline`; training results are in the task log.
async fn poll(
    service: &Sampling, training: &Training, headers: &HeaderMap, request: RequestId,
    deadline: time::Instant,
) -> Result<Option<Response>, Report<ServerError>> {
    let org = extract::org(service, headers)?;
    if request.sample_tag().is_some() {
        let wait = deadline.saturating_duration_since(time::Instant::now());
        return Ok(sampling::response(
            service.retrieve(&org, request, wait).await?,
        ));
    }
    Ok(training::response(training.retrieve(&org, request).await?))
}

/// Why a pending request waits for capacity, if it does. Only training waits
/// for one: a sample with no worker for its base fails at once.
async fn paused(
    service: &Sampling, training: &Training, headers: &HeaderMap, request: RequestId,
) -> Result<Option<&'static str>, Report<ServerError>> {
    if request.sample_tag().is_some() {
        return Ok(None);
    }
    training
        .paused(&extract::org(service, headers)?, request)
        .await
}

/// Tinker's answer for a request that is still queued, with the reason when it
/// waits for capacity; the SDK polls again, and logs a pause that lasts.
fn try_again(request: RequestId, paused: Option<&str>) -> Response {
    let body = match paused {
        Some(reason) => {
            json!({
                "type": "try_again",
                "request_id": request,
                "queue_state": "paused_capacity",
                "queue_state_reason": reason,
            })
        }
        None => json!({"type": "try_again", "request_id": request, "queue_state": "active"}),
    };
    (StatusCode::REQUEST_TIMEOUT, Json(body)).into_response()
}
