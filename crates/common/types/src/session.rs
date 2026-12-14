/// Client-reported terminal reason recorded by `POST /sessions/{id}/finish`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FinishReason {
    Success,
    Errored,
    Interrupted,
}

impl FinishReason {
    /// Wire and database representation (`"success"`, `"errored"`, or
    /// `"interrupted"`).
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Success => "success",
            Self::Errored => "errored",
            Self::Interrupted => "interrupted",
        }
    }

    /// Parses a wire or database finish reason string.
    pub fn parse(text: &str) -> Option<Self> {
        match text {
            "success" => Some(Self::Success),
            "errored" => Some(Self::Errored),
            "interrupted" => Some(Self::Interrupted),
            _ => None,
        }
    }
}
