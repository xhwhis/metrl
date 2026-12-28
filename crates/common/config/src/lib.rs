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
    /// Maximum seconds to wait for one worker gRPC call before giving up.
    /// Defaults to 30; must be at least 30 (above worker `SLOT_WAIT`) and stay
    /// inside `sweep.grace` after upload freshness and Postgres timeouts.
    #[serde(
        default = "default_worker_rpc_timeout",
        deserialize_with = "worker_rpc_timeout"
    )]
    pub worker_rpc_timeout: NonZeroU64,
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
/// database row commits. Worker uploads (`UPLOAD_FRESH`), the worker RPC
/// timeout (`worker_rpc_timeout`, default 30s), server commit retries
/// (`UPLOAD_FRESH + 5s`), and Postgres timeouts (5s client / 30s server
/// `statement_timeout`) must stay inside `sweep.grace`; `load_server` checks
/// `worker_rpc_timeout` against [`UPLOAD_FRESHNESS_OVERHEAD`].
pub const UPLOAD_FRESH: Duration = Duration::from_secs(MIN_GRACE / 4);

/// Worker RPC timeout in seconds when `worker_rpc_timeout` is left out.
const DEFAULT_WORKER_RPC_TIMEOUT: u64 = 30;

/// Minimum `worker_rpc_timeout` in seconds. It must exceed the worker's 25s
/// `SLOT_WAIT`, so slot contention answers `UNAVAILABLE` before the server cuts
/// the RPC.
const MIN_WORKER_RPC_TIMEOUT: u64 = 30;

/// Seconds that upload freshness adds on top of `worker_rpc_timeout`: worker
/// uploads (`UPLOAD_FRESH`), server commit retries (`UPLOAD_FRESH + 5s`),
/// the Postgres client timeout (5s), and the `statement_timeout` (30s).
const UPLOAD_FRESHNESS_OVERHEAD: u64 = UPLOAD_FRESH.as_secs() * 2 + 5 + 5 + 30;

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

fn default_worker_rpc_timeout() -> NonZeroU64 {
    NonZeroU64::new(DEFAULT_WORKER_RPC_TIMEOUT).expect("DEFAULT_WORKER_RPC_TIMEOUT is non-zero")
}

fn worker_rpc_timeout<'de, D: Deserializer<'de>>(deserializer: D) -> Result<NonZeroU64, D::Error> {
    use serde::de::Error;
    let timeout = u64::deserialize(deserializer)?;
    if timeout < MIN_WORKER_RPC_TIMEOUT {
        return Err(D::Error::custom(format!(
            "worker_rpc_timeout must be at least {MIN_WORKER_RPC_TIMEOUT} seconds, not {timeout}"
        )));
    }
    Ok(NonZeroU64::new(timeout).expect("MIN_WORKER_RPC_TIMEOUT is non-zero"))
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
            .field("worker_rpc_timeout", &self.worker_rpc_timeout)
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

/// Loads the server config and checks that `worker_rpc_timeout` leaves room
/// inside `sweep.grace` for upload freshness and Postgres timeouts.
pub fn load_server(path: &Path) -> Result<ServerConfig, Report<ConfigError>> {
    let config: ServerConfig = load(path)?;
    let timeout = config.worker_rpc_timeout;
    let grace = config.sweep.grace;
    if timeout.get().saturating_add(UPLOAD_FRESHNESS_OVERHEAD) >= grace {
        return Err(Report::new(ConfigError {
            path: path.display().to_string(),
        })
        .attach(format!(
            "worker_rpc_timeout ({timeout}s) + upload freshness overhead \
             ({UPLOAD_FRESHNESS_OVERHEAD}s) must be less than sweep.grace ({grace}s)"
        )));
    }
    Ok(config)
}

#[cfg(test)]
mod tests {
    use super::load_server;

    /// Loads a server config whose `worker_rpc_timeout` line is `timeout_line`
    /// and whose `sweep.grace` is `grace`; the error text when it is rejected.
    fn load_timeout(name: &str, timeout_line: &str, grace: u64) -> Result<u64, String> {
        let path =
            std::env::temp_dir().join(format!("metrl-config-{}-{name}.toml", std::process::id()));
        let text = format!(
            r#"http_addr = "127.0.0.1:7580"
grpc_addr = "127.0.0.1:7581"
system_addr = "127.0.0.1:7582"
database_url = "postgres://metrl@127.0.0.1:5432/metrl"
{timeout_line}

[object]
url = "s3://metrl"

[sweep]
interval = 600
result_ttl = 3600
grace = {grace}
"#
        );
        std::fs::write(&path, text).expect("write temp server config");
        let timeout = load_server(&path)
            .map(|config| config.worker_rpc_timeout.get())
            .map_err(|err| format!("{err:?}"));
        std::fs::remove_file(&path).expect("remove temp server config");
        timeout
    }

    #[test]
    fn omitted_worker_rpc_timeout_defaults_to_30_seconds() {
        assert_eq!(
            load_timeout("default", "", 600),
            Ok(30),
            "an omitted worker_rpc_timeout takes the 30s default"
        );
    }

    #[test]
    fn worker_rpc_timeout_within_grace_budget_loads() {
        assert_eq!(
            load_timeout("valid-180", "worker_rpc_timeout = 180", 600),
            Ok(180),
            "180s leaves 600s - 340s of headroom"
        );
        assert_eq!(
            load_timeout("valid-259", "worker_rpc_timeout = 259", 600),
            Ok(259),
            "259 + 340 = 599 is still below sweep.grace 600"
        );
        assert_eq!(
            load_timeout("valid-300", "worker_rpc_timeout = 300", 3600),
            Ok(300),
            "a larger sweep.grace admits a larger timeout"
        );
    }

    #[test]
    fn worker_rpc_timeout_below_slot_wait_is_rejected() {
        let low = load_timeout("low-29", "worker_rpc_timeout = 29", 600)
            .expect_err("29s would cut calls before the worker's 25s slot wait answers");
        assert!(
            low.contains("worker_rpc_timeout must be at least 30 seconds, not 29"),
            "29s is rejected by the minimum check: {low}"
        );
        let zero = load_timeout("low-0", "worker_rpc_timeout = 0", 600)
            .expect_err("a zero timeout is never valid");
        assert!(
            zero.contains("worker_rpc_timeout must be at least 30 seconds, not 0"),
            "0s is rejected by the minimum check, not as a zero value: {zero}"
        );
    }

    #[test]
    fn worker_rpc_timeout_filling_grace_budget_is_rejected() {
        assert!(
            load_timeout("boundary-260", "worker_rpc_timeout = 260", 600).is_err(),
            "260 + 340 = 600 is not below sweep.grace 600"
        );
    }
}
