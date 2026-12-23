//! Configuration files with `METRL_` environment overrides. Nested keys use
//! `__` as the separator, e.g. `METRL_HTTP_ADDR` or `METRL_ENGINE__NAME`.

use std::collections::{BTreeMap, HashSet};
use std::fmt;
use std::net::SocketAddr;
use std::num::{NonZeroU32, NonZeroU64, NonZeroUsize};
use std::path::Path;
use std::time::Duration;

use config::{Config, Environment, File, FileFormat};
use error_stack::{Report, ResultExt};
use metrl_types::Role;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Deserializer};

#[derive(Debug, thiserror::Error)]
#[error("failed to load config from {path}")]
pub struct ConfigError {
    path: String,
}

#[derive(Deserialize)]
pub struct ServerConfig {
    pub http_addr: SocketAddr,
    pub grpc_addr: SocketAddr,
    /// Address other servers dial for this one's peer service, on the gRPC
    /// port; defaults to `grpc_addr`. Required when `grpc_addr` binds a
    /// wildcard address such as `0.0.0.0`.
    pub peer_addr: Option<String>,
    pub system_addr: SocketAddr,
    pub database_url: String,
    pub object: ObjectConfig,
    pub sweep: SweepConfig,
    #[serde(default)]
    pub telemetry: TelemetryConfig,
}

/// Where traces go. The table may be left out.
#[derive(Clone, Debug, Default, Deserialize)]
pub struct TelemetryConfig {
    /// OTLP gRPC endpoint such as `http://127.0.0.1:4317`, plain HTTP only;
    /// unset or empty exports no traces.
    pub otlp_endpoint: Option<String>,
}

/// When task results expire, and how servers sweep expired task results and
/// checkpoints and the objects no row names. Every field is in seconds.
#[derive(Clone, Copy, Debug, Deserialize)]
pub struct SweepConfig {
    /// Between a server's attempts to sweep; one server at a time does.
    pub interval: NonZeroU64,
    /// How long a task's result stays readable after it is recorded.
    pub result_ttl: NonZeroU64,
    /// How long an object must be unchanged before a sweep may delete it;
    /// at least [`MIN_GRACE`].
    #[serde(deserialize_with = "grace")]
    pub grace: u64,
}

/// Minimum `sweep.grace` in seconds. Objects are written before the rows that
/// name them, and sweeps take their cutoff before reading retained rows, so
/// [`UPLOAD_FRESH`] plus record retries stay well inside this grace.
const MIN_GRACE: u64 = 600;

/// Freshness window for unrecorded object uploads and retries before their
/// database row commits. Worker uploads (`UPLOAD_FRESH`), worker call timeout
/// (30s), server commit retries (`UPLOAD_FRESH + 5s`), and Postgres timeouts
/// (5s client / 30s server `statement_timeout`) together stay within 370s,
/// well below the minimum `sweep.grace` (600s).
pub const UPLOAD_FRESH: Duration = Duration::from_secs(MIN_GRACE / 4);

/// Maximum response payload size returned inline on `retrieve_future` when the
/// caller sets `allow_metadata_only = true`. Larger protobuf responses answer
/// with `complete_metadata` first so the SDK can budget response bytes before
/// fetching the body.
pub const INLINE_PAYLOAD_LIMIT: u64 = 64 * 1024;

fn grace<'de, D: Deserializer<'de>>(deserializer: D) -> Result<u64, D::Error> {
    use serde::de::Error;
    let grace = u64::deserialize(deserializer)?;
    if grace < MIN_GRACE {
        return Err(D::Error::custom(format!(
            "sweep.grace must be at least {MIN_GRACE} seconds, not {grace}"
        )));
    }
    Ok(grace)
}

/// Leaves out `database_url`, whose password may be inline, so a config can
/// be logged.
impl fmt::Debug for ServerConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ServerConfig")
            .field("http_addr", &self.http_addr)
            .field("grpc_addr", &self.grpc_addr)
            .field("peer_addr", &self.peer_addr)
            .field("system_addr", &self.system_addr)
            .field("object", &self.object)
            .field("sweep", &self.sweep)
            .field("telemetry", &self.telemetry)
            .finish_non_exhaustive()
    }
}

#[derive(Clone, Debug, Deserialize)]
pub struct WorkerConfig {
    pub grpc_addr: SocketAddr,
    /// Where `/metrics`, `/live`, and `/ready` are served, cluster-internal.
    pub system_addr: SocketAddr,
    /// Address servers dial; defaults to the bound gRPC address. Required when
    /// `grpc_addr` binds a wildcard address such as `0.0.0.0`.
    pub advertise_addr: Option<String>,
    /// Server gRPC endpoints, tried in order when registering.
    #[serde(deserialize_with = "comma_separated")]
    pub servers: Vec<String>,
    /// Engine calls that run at once. The engine computes one call at a time,
    /// so the rest wait here, where they are shared among their orgs by
    /// weight, instead of in the engine's arrival order.
    #[serde(deserialize_with = "positive_i32_usize")]
    pub max_engine_calls: NonZeroUsize,
    /// Adapters the sampler keeps loaded, least recently used evicted first;
    /// 8 when left out.
    #[serde(default = "cached_adapters")]
    pub cached_adapters: NonZeroUsize,
    pub engine: EngineConfig,
    #[serde(deserialize_with = "unique_names")]
    pub bases: Vec<BaseConfig>,
    pub object: ObjectConfig,
    #[serde(default)]
    pub telemetry: TelemetryConfig,
}

fn cached_adapters() -> NonZeroUsize {
    NonZeroUsize::new(8).expect("8 is not zero")
}

/// Positive integer that fits in Postgres `int4`, matching worker registration.
fn positive_i32_usize<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<NonZeroUsize, D::Error> {
    use serde::de::Error;
    let value = NonZeroUsize::deserialize(deserializer)?;
    if i32::try_from(value.get()).is_err() {
        return Err(D::Error::custom(format!(
            "max_engine_calls {} must be at most {}",
            value.get(),
            i32::MAX
        )));
    }
    Ok(value)
}

/// Where task inputs, outputs, and checkpoints live. Credentials come from
/// the environment, e.g. `METRL_OBJECT__SECRET_ACCESS_KEY`.
#[derive(Clone, Deserialize)]
pub struct ObjectConfig {
    /// `s3://bucket/prefix` or `file:///absolute/path`.
    pub url: String,
    /// S3-compatible endpoint such as `http://127.0.0.1:9000`; plain HTTP is
    /// allowed for it.
    pub endpoint: Option<String>,
    /// The endpoint that signed URLs name, for clients that reach the store
    /// at another address than servers do; `None` or empty takes `endpoint`.
    /// An http or https URL without a query, fragment, or credentials; with a
    /// virtual-hosted bucket URL it names the bucket's host, as `endpoint`
    /// does. Only servers sign URLs.
    pub public_endpoint: Option<String>,
    pub region: Option<String>,
    pub access_key_id: Option<String>,
    pub secret_access_key: Option<String>,
}

/// Leaves out the secret key, so a config can be logged.
impl fmt::Debug for ObjectConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ObjectConfig")
            .field("url", &self.url)
            .field("endpoint", &self.endpoint)
            .field("public_endpoint", &self.public_endpoint)
            .field("region", &self.region)
            .field("access_key_id", &self.access_key_id)
            .finish_non_exhaustive()
    }
}

#[derive(Clone, Debug, Deserialize)]
pub struct EngineConfig {
    /// Selects the `metrl.engines.<name>` package.
    pub name: String,
    /// `[engine.<name>]` tables. The selected engine gets its own as is, so
    /// Rust never needs to know an engine's settings.
    #[serde(flatten)]
    pub sections: BTreeMap<String, serde_json::Map<String, serde_json::Value>>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct BaseConfig {
    /// The name clients use.
    pub name: String,
    /// What the engine loads, such as a Hugging Face repository or a local
    /// directory; `None` loads `name`.
    pub path: Option<String>,
    pub roles: Vec<Role>,
    /// Tokens a sequence may hold, at most what the engine supports; `None`
    /// takes the engine's. Every worker serving the name must end up alike.
    pub max_context_length: Option<NonZeroU32>,
}

/// Bases, each name at most once: servers take one revision of a name.
fn unique_names<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Vec<BaseConfig>, D::Error> {
    use serde::de::Error;
    let bases = Vec::<BaseConfig>::deserialize(deserializer)?;
    let mut names = HashSet::new();
    if let Some(base) = bases.iter().find(|base| !names.insert(base.name.clone())) {
        return Err(D::Error::custom(format!(
            "base {:?} is listed more than once",
            base.name
        )));
    }
    Ok(bases)
}

/// A list from the file, or one comma-separated string from the environment,
/// such as `METRL_SERVERS=http://a:7581,http://b:7581`.
fn comma_separated<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Vec<String>, D::Error> {
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum List {
        Items(Vec<String>),
        Joined(String),
    }
    Ok(match List::deserialize(deserializer)? {
        List::Items(items) => items,
        List::Joined(joined) => {
            joined
                .split(',')
                .map(str::trim)
                .filter(|item| !item.is_empty())
                .map(str::to_owned)
                .collect()
        }
    })
}

pub fn load<T: DeserializeOwned>(path: &Path) -> Result<T, Report<ConfigError>> {
    let error = || {
        ConfigError {
            path: path.display().to_string(),
        }
    };
    Config::builder()
        .add_source(File::from(path).format(FileFormat::Toml))
        // Values stay strings, so a secret such as `00123456` is never read
        // as a number; typed keys parse when they are deserialized.
        .add_source(
            Environment::with_prefix("METRL")
                .prefix_separator("_")
                .separator("__"),
        )
        .build()
        .and_then(Config::try_deserialize)
        .change_context_lazy(error)
}
