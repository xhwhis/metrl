use metrl_error::ErrorKind;

#[derive(Debug, thiserror::Error)]
#[error("{message}")]
pub struct ObjectError {
    pub kind: ErrorKind,
    message: &'static str,
}

impl ObjectError {
    pub(crate) const CONFIG: Self = Self::new(
        ErrorKind::InvalidArgument,
        "invalid object store configuration",
    );
    /// The object store belongs to another cluster, or holds objects this
    /// database does not own.
    pub(crate) const OWNER: Self = Self::new(
        ErrorKind::PreconditionFailed,
        "object store belongs to another cluster",
    );
    /// The object is missing or access is denied; repeating the request
    /// cannot succeed until the deployment changes.
    pub(crate) const REJECTED: Self =
        Self::new(ErrorKind::Internal, "object store rejected the request");
    /// A transport or server failure; the same request may succeed later.
    pub(crate) const REQUEST: Self =
        Self::new(ErrorKind::Unavailable, "object store request failed");

    pub const fn new(kind: ErrorKind, message: &'static str) -> Self {
        Self { kind, message }
    }
}
