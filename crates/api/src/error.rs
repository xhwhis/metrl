use axum::Json;
use axum::http::{StatusCode, header};
use axum::response::{IntoResponse, Response};
use error_stack::Report;
use metrl_error::ErrorKind;
use metrl_server::ServerError;
use serde_json::json;

pub(crate) struct ApiError(Report<ServerError>);

impl From<Report<ServerError>> for ApiError {
    fn from(report: Report<ServerError>) -> Self {
        Self(report)
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let context = self.0.current_context();
        if !matches!(context.kind, ErrorKind::Unavailable | ErrorKind::Internal) {
            tracing::debug!(error = ?self.0, "request rejected");
        }
        let body = Json(json!({"error": context.to_string()}));
        let status = match context.kind {
            ErrorKind::InvalidArgument | ErrorKind::Expired => StatusCode::BAD_REQUEST,
            ErrorKind::PayloadTooLarge => StatusCode::PAYLOAD_TOO_LARGE,
            ErrorKind::UnsupportedMediaType => StatusCode::UNSUPPORTED_MEDIA_TYPE,
            ErrorKind::Unauthorized => StatusCode::UNAUTHORIZED,
            ErrorKind::NotFound => StatusCode::NOT_FOUND,
            ErrorKind::Gone => StatusCode::GONE,
            ErrorKind::Overloaded => {
                return (
                    StatusCode::TOO_MANY_REQUESTS,
                    [(header::RETRY_AFTER, "1")],
                    body,
                )
                    .into_response();
            }
            ErrorKind::Unavailable => {
                tracing::warn!(error = ?self.0, "request failed");
                StatusCode::SERVICE_UNAVAILABLE
            }
            ErrorKind::PreconditionFailed => StatusCode::PRECONDITION_FAILED,
            ErrorKind::Fenced => StatusCode::CONFLICT,
            ErrorKind::Internal => {
                tracing::error!(error = ?self.0, "request failed");
                StatusCode::INTERNAL_SERVER_ERROR
            }
        };
        (status, body).into_response()
    }
}
