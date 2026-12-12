use std::borrow::Cow;

use metrl_error::ErrorKind;

#[derive(Debug, thiserror::Error)]
#[error("{message}")]
pub struct WorkerError {
    pub kind: ErrorKind,
    message: Cow<'static, str>,
}

impl WorkerError {
    /// The request cannot run as given; the message is shown to the user.
    pub fn invalid(message: String) -> Self {
        Self {
            kind: ErrorKind::InvalidArgument,
            message: Cow::Owned(message),
        }
    }

    /// A newer generation or a later seq has run on this worker.
    pub(crate) const fn superseded() -> Self {
        Self {
            kind: ErrorKind::Fenced,
            message: Cow::Borrowed("superseded by a newer owner or a later task"),
        }
    }

    /// The generation has not bound the model on this worker.
    pub(crate) const fn unbound() -> Self {
        Self {
            kind: ErrorKind::PreconditionFailed,
            message: Cow::Borrowed("model is not bound by this generation"),
        }
    }

    /// The model is busy or the object store failed in a way a retry may get
    /// past; the same call can be retried.
    pub(crate) const fn unavailable() -> Self {
        Self {
            kind: ErrorKind::Unavailable,
            message: Cow::Borrowed("worker is busy or cannot reach the object store"),
        }
    }

    pub const fn failed() -> Self {
        Self {
            kind: ErrorKind::Internal,
            message: Cow::Borrowed("worker operation failed"),
        }
    }
}
