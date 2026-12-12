use std::fmt;
use std::str::FromStr;

/// SHA-256 of an API key. Only the hash is stored or compared. Its text form
/// is 64 lowercase hex digits, which `metrl-server key list` prints and
/// `key revoke` takes.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct KeyHash(pub [u8; 32]);

impl KeyHash {
    pub fn of(key: &str) -> Self {
        use sha2::Digest;
        Self(sha2::Sha256::digest(key.as_bytes()).into())
    }
}

impl fmt::Display for KeyHash {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.iter().try_for_each(|byte| write!(f, "{byte:02x}"))
    }
}

#[derive(Debug, thiserror::Error)]
#[error("not a key hash of 64 hex digits: {0}")]
pub struct ParseKeyHashError(String);

impl FromStr for KeyHash {
    type Err = ParseKeyHashError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let error = || ParseKeyHashError(s.to_owned());
        // Digit by digit: `from_str_radix` would also take a sign.
        let digits: Vec<u8> = s
            .chars()
            .map(|c| c.to_digit(16).map(|digit| digit as u8))
            .collect::<Option<_>>()
            .ok_or_else(error)?;
        if digits.len() != 64 {
            return Err(error());
        }
        let mut bytes = [0_u8; 32];
        for (byte, pair) in bytes.iter_mut().zip(digits.chunks(2)) {
            *byte = pair[0] << 4 | pair[1];
        }
        Ok(Self(bytes))
    }
}
