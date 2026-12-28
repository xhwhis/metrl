use std::fmt;
use std::str::FromStr;
use std::time::{Duration, SystemTime};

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

/// A request's id. Training requests take version 7 UUIDs. A sample's id is
/// a version 8 UUID laid out like a version 7 one, whose milliseconds are
/// followed by the tag of the server that holds the sample, so any server
/// can tell where to ask.
#[derive(Clone, Copy, Debug, Deserialize, Eq, Hash, PartialEq, Serialize)]
#[serde(transparent)]
pub struct RequestId(pub Uuid);

impl FromStr for RequestId {
    type Err = uuid::Error;

    fn from_str(id: &str) -> Result<Self, Self::Err> {
        Uuid::parse_str(id).map(Self)
    }
}

impl RequestId {
    /// A sample's id on the server tagged `tag`, issued at `issued`; the low
    /// 42 bits of `sequence` tell apart the server's samples. The tag takes
    /// the 32 bits after the version nibble that the variant bits leave
    /// alone: 12 in bytes 6 and 7, 6 in byte 8, and 14 in bytes 9 and 10.
    pub fn sample(issued: SystemTime, tag: u32, sequence: u64) -> Self {
        // Milliseconds since the epoch fit 48 bits for millennia.
        let millis = issued
            .duration_since(SystemTime::UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis() as u64;
        let mut bytes = [0_u8; 16];
        bytes[..6].copy_from_slice(&millis.to_be_bytes()[2..]);
        let tag = u64::from(tag);
        bytes[6] = (tag >> 28) as u8 & 0x0f;
        bytes[7] = (tag >> 20) as u8;
        bytes[8] = (tag >> 14) as u8 & 0x3f;
        bytes[9] = (tag >> 6) as u8;
        bytes[10] = (tag << 2) as u8 | ((sequence >> 40) as u8 & 0x03);
        bytes[11..].copy_from_slice(&sequence.to_be_bytes()[3..]);
        Self(Uuid::new_v8(bytes))
    }

    /// The tag of the server that holds the sample, or `None` for a training
    /// request.
    pub fn sample_tag(self) -> Option<u32> {
        if self.0.get_version_num() != 8 {
            return None;
        }
        let bytes = self.0.as_bytes().map(u32::from);
        Some(
            (bytes[6] & 0x0f) << 28
                | bytes[7] << 20
                | (bytes[8] & 0x3f) << 14
                | bytes[9] << 6
                | bytes[10] >> 2,
        )
    }

    /// When the request was issued, by the clock of the server that took it,
    /// to the millisecond; `None` for an id no server issued.
    pub fn issued(self) -> Option<SystemTime> {
        if !matches!(self.0.get_version_num(), 7 | 8) {
            return None;
        }
        let mut millis = [0_u8; 8];
        millis[2..].copy_from_slice(&self.0.as_bytes()[..6]);
        SystemTime::UNIX_EPOCH.checked_add(Duration::from_millis(u64::from_be_bytes(millis)))
    }
}

/// An external weights upload. Finishing it creates the model
/// `{upload}:train:0`, which holds the uploaded checkpoint and takes no
/// tasks, and the checkpoint's id is the upload's.
#[derive(Clone, Copy, Debug, Deserialize, Eq, Hash, PartialEq, Serialize)]
#[serde(transparent)]
pub struct UploadId(pub Uuid);

/// Identifies a Metrl database to its object store root so another database
/// pointed at the same bucket or prefix refuses to start or sweep its files.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct ClusterId(pub Uuid);

impl fmt::Display for ClusterId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}

impl FromStr for ClusterId {
    type Err = uuid::Error;

    fn from_str(id: &str) -> Result<Self, Self::Err> {
        Uuid::parse_str(id).map(Self)
    }
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct ServerId(pub Uuid);

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct WorkerId(pub Uuid);

#[cfg(test)]
mod tests {
    use super::*;

    /// The version nibble and variant bits sit inside the tag's bytes, so a
    /// tag with bits set there must still come back whole.
    #[test]
    fn sample_ids_keep_their_tag_and_time() {
        let issued = SystemTime::UNIX_EPOCH + Duration::from_millis(1_792_482_647_123);
        for tag in [
            0,
            u32::MAX,
            0xf000_0000,
            0x000f_c000,
            0x0000_3fff,
            0xa5a5_a5a5,
        ] {
            for sequence in [0, u64::MAX] {
                let id = RequestId::sample(issued, tag, sequence);
                let parsed = RequestId(
                    id.0.to_string()
                        .parse()
                        .expect("a UUID's text form parses back"),
                );
                assert_eq!(
                    parsed.0.get_version_num(),
                    8,
                    "a sample id is a version 8 UUID"
                );
                assert_eq!(
                    parsed.sample_tag(),
                    Some(tag),
                    "tag {tag:#x}, sequence {sequence}"
                );
                assert_eq!(
                    parsed.issued(),
                    Some(issued),
                    "tag {tag:#x}, sequence {sequence}"
                );
            }
        }
        let training = RequestId(Uuid::now_v7());
        assert_eq!(
            training.sample_tag(),
            None,
            "a training request carries no tag"
        );
    }
}
