use std::collections::BTreeMap;

use axum::Json;
use axum::body::Bytes;
use axum::extract::{FromRef, FromRequest, FromRequestParts, Path, Query, Request};
use axum::http::request::Parts;
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use error_stack::Report;
use metrl_server::{Sampling, ServerError};
use metrl_types::OrgId;
use serde::de::DeserializeOwned;
use serde_json::json;

use crate::error::ApiError;

/// Size cap on `user_metadata` JSON for entities outside the CDC publication
/// (sessions, models, and search filters).
pub(crate) const MAX_ENTITY_METADATA_BYTES: usize = 4096;

/// Rejects `user_metadata` whose canonical JSON encoding exceeds `max_bytes`.
pub(crate) fn check_metadata_limit(
    metadata: &BTreeMap<String, String>, max_bytes: usize,
) -> Result<(), Report<ServerError>> {
    let bytes = serde_json::to_vec(metadata)
        .expect("a map of strings always serializes")
        .len();
    if bytes > max_bytes {
        return Err(
            Report::new(ServerError::invalid("user_metadata exceeds size limit"))
                .attach(format!("{bytes} bytes (max {max_bytes})")),
        );
    }
    Ok(())
}

/// A JSON body whose rejections are 400 with an `error` message, as Tinker
/// returns them.
pub(crate) struct ApiJson<T>(pub(crate) T);

impl<T: DeserializeOwned, S: Send + Sync> FromRequest<S> for ApiJson<T> {
    type Rejection = Response;

    async fn from_request(request: Request, state: &S) -> Result<Self, Self::Rejection> {
        Json::<T>::from_request(request, state)
            .await
            .map(|Json(value)| Self(value))
            .map_err(|error| {
                let status = match error.status() {
                    StatusCode::UNPROCESSABLE_ENTITY => StatusCode::BAD_REQUEST,
                    status => status,
                };
                (status, Json(json!({"error": error.body_text()}))).into_response()
            })
    }
}

/// A JSON body that defaults to `T::default()` when the request carries an
/// empty body, and returns 400 on malformed JSON.
pub(crate) struct OptionalApiJson<T>(pub(crate) T);

impl<T: DeserializeOwned + Default, S: Send + Sync> FromRequest<S> for OptionalApiJson<T> {
    type Rejection = Response;

    async fn from_request(request: Request, state: &S) -> Result<Self, Self::Rejection> {
        let body = Bytes::from_request(request, state).await.map_err(|error| {
            (error.status(), Json(json!({"error": error.body_text()}))).into_response()
        })?;
        if body.is_empty() {
            return Ok(Self(T::default()));
        }
        serde_json::from_slice(&body).map(Self).map_err(|error| {
            (
                StatusCode::BAD_REQUEST,
                Json(json!({"error": format!("invalid JSON body: {error}")})),
            )
                .into_response()
        })
    }
}

/// Query parameters whose rejections carry a JSON `error` message.
pub(crate) struct ApiQuery<T>(pub(crate) T);

impl<T: DeserializeOwned + Send, S: Send + Sync> FromRequestParts<S> for ApiQuery<T> {
    type Rejection = Response;

    async fn from_request_parts(parts: &mut Parts, state: &S) -> Result<Self, Self::Rejection> {
        Query::<T>::from_request_parts(parts, state)
            .await
            .map(|Query(value)| Self(value))
            .map_err(|error| {
                (
                    StatusCode::BAD_REQUEST,
                    Json(json!({"error": error.body_text()})),
                )
                    .into_response()
            })
    }
}

/// Path parameters whose rejections, like [`ApiJson`]'s, carry an `error`
/// message.
pub(crate) struct ApiPath<T>(pub(crate) T);

impl<T: DeserializeOwned + Send, S: Send + Sync> FromRequestParts<S> for ApiPath<T> {
    type Rejection = Response;

    async fn from_request_parts(parts: &mut Parts, state: &S) -> Result<Self, Self::Rejection> {
        Path::<T>::from_request_parts(parts, state)
            .await
            .map(|Path(value)| Self(value))
            .map_err(|error| {
                (error.status(), Json(json!({"error": error.body_text()}))).into_response()
            })
    }
}

/// The org of the request's API key. As an extractor it runs before the
/// body is read, so a request without a valid key is never buffered.
pub(crate) struct Org(pub(crate) OrgId);

impl<S: Send + Sync> FromRequestParts<S> for Org
where
    Sampling: FromRef<S>,
{
    type Rejection = ApiError;

    fn from_request_parts(
        parts: &mut Parts, state: &S,
    ) -> impl Future<Output = Result<Self, Self::Rejection>> + Send {
        let org = org(&Sampling::from_ref(state), &parts.headers)
            .inspect(metrl_telemetry::trace::record_org);
        std::future::ready(org.map(Self).map_err(ApiError::from))
    }
}

/// The org that the API key in `headers` belongs to.
pub(crate) fn org(service: &Sampling, headers: &HeaderMap) -> Result<OrgId, Report<ServerError>> {
    let key = headers
        .get("x-api-key")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    service.authenticate(key)
}
