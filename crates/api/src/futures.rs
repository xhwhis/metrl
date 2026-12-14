use std::time::Duration;

use axum::Json;
use axum::extract::{FromRequest, Request, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use error_stack::Report;
use metrl_error::ErrorKind;
use metrl_server::{
    CompletionState, FuturesPoll, MAX_PREV_CURSOR, Sampling, ServerError, Training,
};
use metrl_types::{RequestId, SamplerId};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::time;
use tokio_util::sync::CancellationToken;

use crate::error::ApiError;
use crate::extract::{self, ApiJson, Org};
use crate::{sampling, training};

/// How long `retrieve_future` holds a request it cannot answer yet. The SDK
/// retries 408 and 5xx at once, so answering sooner makes it spin; it gives
/// each call 45 seconds.
const POLL: Duration = Duration::from_secs(25);

/// Maximum acknowledged ids a single `retrieve_futures` poll forwards to
/// peer drop RPCs; longer lists are truncated to this prefix rather than
/// rejected because the SDK batches every id fetched since the last poll.
const MAX_RETRIEVED_IDS: usize = 4096;

#[derive(Deserialize)]
pub(crate) struct Retrieve {
    request_id: RequestId,
    #[serde(default)]
    allow_metadata_only: bool,
}

#[derive(Deserialize)]
pub(crate) struct Cancel {
    request_id: RequestId,
}

#[derive(Deserialize)]
pub(crate) struct RetrieveMulti {
    target: RetrieveTarget,
    #[serde(default)]
    prev_cursor: u64,
    timeout: Option<f64>,
    #[serde(default)]
    retrieved_request_ids: Vec<RequestId>,
}

#[derive(Deserialize)]
struct RetrieveTarget {
    #[serde(rename = "type")]
    kind: String,
    sampling_session_id: SamplerId,
    #[serde(default)]
    cloned_sampler_id: u64,
}

pub(crate) async fn cancel(
    Org(org): Org, State(service): State<Sampling>, ApiJson(request): ApiJson<Cancel>,
) -> Result<Json<Value>, ApiError> {
    service.cancel(&org, request.request_id).await?;
    Ok(Json(json!({})))
}

pub(crate) async fn retrieve_multi(
    Org(org): Org, State(service): State<Sampling>, State(shutdown): State<CancellationToken>,
    ApiJson(request): ApiJson<RetrieveMulti>,
) -> Result<Json<Value>, ApiError> {
    if request.target.kind != "sampling_session" {
        return Err(Report::new(ServerError::invalid(
            "retrieve_futures target type must be sampling_session",
        ))
        .into());
    }
    if request.prev_cursor > MAX_PREV_CURSOR {
        return Err(Report::new(ServerError::invalid(
            "retrieve_futures prev_cursor exceeds limit",
        ))
        .into());
    }
    let mut retrieved = request.retrieved_request_ids;
    retrieved.truncate(MAX_RETRIEVED_IDS);
    let wait = match request.timeout {
        None => POLL,
        Some(secs) if secs.is_finite() && secs >= 0.0 => {
            Duration::from_secs_f64(secs.min(POLL.as_secs_f64()))
        }
        Some(_) => {
            return Err(Report::new(ServerError::invalid(
                "retrieve_futures timeout must be a nonnegative finite number",
            ))
            .into());
        }
    };
    let batch = service
        .retrieve_futures(
            &org,
            FuturesPoll {
                sampler: request.target.sampling_session_id,
                clone_id: request.target.cloned_sampler_id,
                prev_cursor: request.prev_cursor,
                wait,
                retrieved,
            },
            &shutdown,
        )
        .await?;
    let completions: Vec<Value> = batch
        .completions
        .into_iter()
        .map(|item| {
            match item.state {
                CompletionState::Finished { payload_size } => {
                    json!({
                        "state": "finished",
                        "request_id": item.id,
                        "response_payload_uncompressed_size": payload_size,
                    })
                }
                CompletionState::Failed => {
                    json!({
                        "state": "failed",
                        "request_id": item.id,
                    })
                }
            }
        })
        .collect();
    Ok(Json(json!({
        "completions": completions,
        "cursor": batch.cursor,
    })))
}

/// Waits until the request is done, [`POLL`] passes, or the server starts
/// shutting down, whose drain would otherwise wait for every poll. A sample
/// waits on the server that holds it. A pending training request retries on
/// every view change; an unavailable view, database, object store, or peer
/// retries after 1s or on the next view change, whichever comes first.
///
/// A rejected key answers before the body is read. While the view is stale
/// the key cannot be judged, so it is checked again on each try; answering
/// the stale view with 503 at once would make the SDK retry in a loop.
pub(crate) async fn retrieve(
    State(service): State<Sampling>, State(mut training): State<Training>,
    State(shutdown): State<CancellationToken>, headers: HeaderMap, body: Request,
) -> Result<Response, ApiError> {
    // Recorded once: each try checks the key again, and a span keeps every
    // attribute recorded on it. A request that starts on a stale view goes
    // without it.
    match extract::org(&service, &headers) {
        Ok(org) => metrl_telemetry::trace::record_org(&org),
        Err(report) if report.current_context().kind == ErrorKind::Unavailable => {}
        Err(report) => return Err(report.into()),
    }
    let request = match ApiJson::<Retrieve>::from_request(body, &()).await {
        Ok(ApiJson(request)) => request,
        Err(rejection) => return Ok(rejection),
    };
    let deadline = time::Instant::now() + POLL;
    loop {
        let answer = tokio::select! {
            answer = poll(
                &service,
                &training,
                &headers,
                request.request_id,
                request.allow_metadata_only,
                deadline,
            ) => answer,
            () = shutdown.cancelled() => Ok(None),
        };
        let waiting = match &answer {
            // A pending sample was already waited for until the deadline, on
            // the server that holds it.
            Ok(response) => response.is_none() && request.request_id.sample_tag().is_none(),
            Err(report) => report.current_context().kind == ErrorKind::Unavailable,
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
        let retry_at = if answer.is_err() {
            deadline.min(time::Instant::now() + Duration::from_secs(1))
        } else {
            deadline
        };
        tokio::select! {
            () = training.changed() => {}
            () = shutdown.cancelled() => {}
            () = time::sleep_until(retry_at) => {}
        }
    }
}

/// The answer for a finished request, or `None` while it is pending. A
/// sample's id tells which server holds it, which waits for it until
/// `deadline`; training results are in the task log.
async fn poll(
    service: &Sampling, training: &Training, headers: &HeaderMap, request: RequestId,
    allow_metadata_only: bool, deadline: time::Instant,
) -> Result<Option<Response>, Report<ServerError>> {
    let org = extract::org(service, headers)?;
    if request.sample_tag().is_some() {
        let wait = deadline.saturating_duration_since(time::Instant::now());
        return Ok(sampling::response(
            service
                .retrieve(&org, request, wait, allow_metadata_only)
                .await?,
        ));
    }
    Ok(training::response(
        training
            .retrieve(&org, request, allow_metadata_only)
            .await?,
    ))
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
