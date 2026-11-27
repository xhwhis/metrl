#[derive(Debug, thiserror::Error)]
pub enum ServerError {
    #[error("invalid request: {0}")]
    Invalid(&'static str),
    #[error("resource not found")]
    NotFound,
    #[error("sampling result expired")]
    Gone,
    /// A session that expired or finished, until a sweep deletes it, or a
    /// model whose session ended. The SDK stops heartbeating a session
    /// answered so.
    #[error("session ended")]
    SessionEnded,
    /// A task result past its retention, or a request for a task whose
    /// result expired and that a sweep deleted since.
    #[error("result expired")]
    Expired,
    #[error("invalid API key")]
    Unauthorized,
    /// A quota or a limit that clears once requests finish; the SDK retries
    /// it.
    #[error("capacity exhausted: {0}")]
    Capacity(&'static str),
    #[error("unavailable: {0}")]
    Unavailable(&'static str),
    /// A failure a retry cannot get past, such as a deployment whose object
    /// store denies access.
    #[error("internal error: {0}")]
    Internal(&'static str),
}

/// A Postgres failure as the API reports it; the SDK retries it.
pub(crate) const DATABASE: ServerError = ServerError::Unavailable("database unavailable");
