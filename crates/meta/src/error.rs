#[derive(Debug, thiserror::Error)]
#[error("{message}")]
pub struct MetaError {
    message: &'static str,
}

impl MetaError {
    pub(crate) const CDC: Self = Self {
        message: "change stream failed",
    };
    pub(crate) const CONFIG: Self = Self {
        message: "invalid database configuration",
    };
    pub(crate) const QUERY: Self = Self {
        message: "database query failed",
    };
    pub(crate) const UNAVAILABLE: Self = Self {
        message: "database unavailable",
    };
}
