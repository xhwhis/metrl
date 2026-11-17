use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Deserializer, Serialize, Serializer};
use uuid::Uuid;

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct OrgId(pub String);

#[derive(Clone, Copy, Debug, Deserialize, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize)]
#[serde(transparent)]
pub struct SessionId(pub Uuid);

/// A training model, named as Tinker names it: `{session}:train:{index}`,
/// where `index` is the session's `model_seq_id`. The SDK derives it itself
/// when it creates a model by loading weights.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct ModelId {
    pub session: SessionId,
    pub index: u64,
}

const TRAIN: &str = ":train:";

impl fmt::Display for ModelId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}{TRAIN}{}", self.session.0, self.index)
    }
}

/// Why a string is not a model id, which is `<session uuid>:train:<index>`.
#[derive(Debug, thiserror::Error)]
#[error("not a model id: {0}")]
pub struct ParseModelIdError(String);

impl FromStr for ModelId {
    type Err = ParseModelIdError;

    /// Only the form `Display` writes, so one model has one id.
    fn from_str(id: &str) -> Result<Self, Self::Err> {
        let (session, index) = id
            .split_once(TRAIN)
            .ok_or_else(|| ParseModelIdError(format!("{id:?} has no {TRAIN:?}")))?;
        let model = Self {
            session: SessionId(
                Uuid::parse_str(session)
                    .map_err(|error| ParseModelIdError(format!("session {session:?}: {error}")))?,
            ),
            index: index
                .parse()
                .map_err(|error| ParseModelIdError(format!("index {index:?}: {error}")))?,
        };
        if model.to_string() != id {
            return Err(ParseModelIdError(format!(
                "{id:?} is not in canonical form"
            )));
        }
        Ok(model)
    }
}

impl Serialize for ModelId {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_str(self)
    }
}

impl<'de> Deserialize<'de> for ModelId {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        use serde::de::Error;
        String::deserialize(deserializer)?
            .parse()
            .map_err(D::Error::custom)
    }
}

/// A sampling session. An unnamed sampler save answers with its
/// checkpoint's id as one.
#[derive(Clone, Copy, Debug, Deserialize, Eq, Hash, PartialEq, Serialize)]
#[serde(transparent)]
pub struct SamplerId(pub Uuid);

#[derive(Clone, Copy, Debug, Deserialize, Eq, Hash, PartialEq, Serialize)]
#[serde(transparent)]
pub struct RequestId(pub Uuid);

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct ServerId(pub Uuid);

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct WorkerId(pub Uuid);
