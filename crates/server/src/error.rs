use std::borrow::Cow;

use metrl_error::ErrorKind;

#[derive(Debug, thiserror::Error)]
#[error("{message}")]
pub struct ServerError {
    pub kind: ErrorKind,
    message: Cow<'static, str>,
}

impl ServerError {
    pub fn invalid(detail: &'static str) -> Self {
        Self {
            kind: ErrorKind::InvalidArgument,
            message: Cow::Owned(format!("invalid request: {detail}")),
        }
    }

    pub fn payload_too_large(detail: &'static str) -> Self {
        Self {
            kind: ErrorKind::PayloadTooLarge,
            message: Cow::Borrowed(detail),
        }
    }

    pub fn unsupported_media_type(detail: &'static str) -> Self {
        Self {
            kind: ErrorKind::UnsupportedMediaType,
            message: Cow::Borrowed(detail),
        }
    }

    pub(crate) const fn not_found() -> Self {
        Self {
            kind: ErrorKind::NotFound,
            message: Cow::Borrowed("resource not found"),
        }
    }

    pub(crate) const fn gone() -> Self {
        Self {
            kind: ErrorKind::Gone,
            message: Cow::Borrowed("sampling result expired"),
        }
    }

    /// A session that expired or finished, until a sweep deletes it, or a
    /// model whose session ended. The SDK stops heartbeating a session
    /// answered so.
    pub(crate) const fn session_ended() -> Self {
        Self {
            kind: ErrorKind::Gone,
            message: Cow::Borrowed("session ended"),
        }
    }

    /// A task result past its retention, or a request for a task whose
    /// result expired and that a sweep deleted since.
    pub(crate) const fn expired() -> Self {
        Self {
            kind: ErrorKind::Expired,
            message: Cow::Borrowed("result expired"),
        }
    }

    pub(crate) const fn unauthorized() -> Self {
        Self {
            kind: ErrorKind::Unauthorized,
            message: Cow::Borrowed("invalid API key"),
        }
    }

    /// A quota or a limit that clears once requests finish; the SDK retries
    /// it.
    pub(crate) fn capacity(detail: &'static str) -> Self {
        Self {
            kind: ErrorKind::Overloaded,
            message: Cow::Owned(format!("capacity exhausted: {detail}")),
        }
    }

    pub(crate) fn unavailable(detail: &'static str) -> Self {
        Self {
            kind: ErrorKind::Unavailable,
            message: Cow::Owned(format!("unavailable: {detail}")),
        }
    }

    /// A failure a retry cannot get past, such as a deployment whose object
    /// store denies access.
    pub fn internal(detail: &'static str) -> Self {
        Self {
            kind: ErrorKind::Internal,
            message: Cow::Owned(format!("internal error: {detail}")),
        }
    }
}

/// A Postgres failure as the API reports it; the SDK retries it.
pub(crate) const DATABASE: ServerError = ServerError {
    kind: ErrorKind::Unavailable,
    message: Cow::Borrowed("unavailable: database unavailable"),
};
