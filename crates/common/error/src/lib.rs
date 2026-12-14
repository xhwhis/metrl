//! Action-based error kinds shared across crates; see
//! docs/decisions/0017-error-design.md.

/// What a caller or protocol boundary should do with an error.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ErrorKind {
    /// The caller sent a malformed or unsupported request (HTTP 400).
    InvalidArgument,
    /// The request body or decompressed payload exceeds the route limit (HTTP
    /// 413).
    PayloadTooLarge,
    /// The request carries an unsupported media type or Content-Encoding (HTTP
    /// 415).
    UnsupportedMediaType,
    /// The caller is not authenticated (HTTP 401).
    Unauthorized,
    /// The resource does not exist or belongs to another org (HTTP 404).
    NotFound,
    /// A task result is past its retention window (HTTP 400).
    Expired,
    /// A sampling result expired or a session ended (HTTP 410).
    Gone,
    /// A quota or concurrency limit was reached; retry after a delay (HTTP
    /// 429).
    Overloaded,
    /// A dependency or capacity is temporarily unavailable; retry later (HTTP
    /// 503).
    Unavailable,
    /// A precondition is not met, such as an unbound model (gRPC
    /// `FAILED_PRECONDITION`).
    PreconditionFailed,
    /// A newer owner or later task superseded this operation (gRPC `ABORTED`).
    Fenced,
    /// A non-retryable failure inside the service or deployment (HTTP 500).
    Internal,
}
