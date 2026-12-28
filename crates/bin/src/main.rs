use std::net::{IpAddr, SocketAddr};
use std::path::PathBuf;
use std::time::Duration;

use clap::{Parser, Subcommand};
use error_stack::{Report, ResultExt};
use metrl_config::ServerConfig;
use metrl_types::{ClusterId, KeyHash, ModelId, OrgId, Seq, ServerId};
use tokio::net::TcpListener;
use tokio_util::sync::CancellationToken;
use tokio_util::task::TaskTracker;
use uuid::Uuid;

#[cfg(target_os = "linux")]
mod heap;

#[derive(Debug, thiserror::Error)]
#[error("metrl-server failed")]
struct ServerError;

#[derive(Parser)]
#[command(about = "Metrl control-plane server")]
struct Args {
    #[arg(long, default_value = "config/server.toml")]
    config: PathBuf,
    #[command(subcommand)]
    command: Option<Command>,
}

#[derive(Subcommand)]
enum Command {
    /// Serve the API (default).
    Serve,
    /// Exit nonzero unless this server answers `/live` on its system port;
    /// the image's health check.
    Health,
    /// Create the schema unless the database already has it; fail if it
    /// holds another.
    Migrate,
    /// Manage API keys.
    Key {
        #[command(subcommand)]
        command: KeyCommand,
    },
    /// Manage orgs.
    Org {
        #[command(subcommand)]
        command: OrgCommand,
    },
    /// Inspect tasks.
    Task {
        #[command(subcommand)]
        command: TaskCommand,
    },
}

#[derive(Subcommand)]
enum TaskCommand {
    /// Print each time an owner sent a model's tasks to a trainer, oldest
    /// first, as tab-separated lines: the seq, the owner's generation, the
    /// worker, when it started and ended, and what the trainer answered
    /// (`done`, `failed`, or `error` and the call's status, quoted). An
    /// attempt whose owner stopped waiting for the trainer has `-` for both.
    Attempts {
        #[arg(long)]
        model: ModelId,
        /// Only the attempts at this task.
        #[arg(long, value_parser = clap::value_parser!(u64).range(1..=i64::MAX as u64))]
        seq: Option<u64>,
    },
}

#[derive(Subcommand)]
enum KeyCommand {
    /// Create an API key for an org, creating the org if needed. Prints the key
    /// once; only its hash is stored.
    Create {
        #[arg(long)]
        org: String,
    },
    /// List the keys of an org, or of every org, as tab-separated lines: the
    /// org, the key's hash, and when it was created. Keys themselves are not
    /// stored.
    List {
        #[arg(long)]
        org: Option<String>,
    },
    /// Revoke the key with this hash, as `key list` prints it. Servers refuse
    /// it once its deletion reaches them through the change stream.
    Revoke {
        #[arg(long)]
        hash: KeyHash,
    },
}

#[derive(Subcommand)]
enum OrgCommand {
    /// Set how many bytes an org's live checkpoints may hold before saves
    /// fail, creating the org if needed. Without `--max-bytes` the org has no
    /// limit.
    SetStorageLimit {
        #[arg(long)]
        org: String,
        /// Stored as a Postgres bigint.
        #[arg(long, value_parser = clap::value_parser!(u64).range(0..=i64::MAX as u64))]
        max_bytes: Option<u64>,
    },
    /// Set every quota of an org, creating the org if needed. An omitted
    /// quota takes its default; without a limit's flag the org has no limit.
    /// Exceeding a quota answers 429.
    SetQuotas {
        #[arg(long)]
        org: String,
        /// The org's share of each worker's engine calls while orgs wait for
        /// them.
        #[arg(long, default_value_t = metrl_meta::Quotas::default().weight, value_parser = quota())]
        weight: u32,
        /// Models with a live session the org may hold.
        #[arg(long, value_parser = quota())]
        max_models: Option<u32>,
        /// Pending tasks each model may hold.
        #[arg(
            long,
            default_value_t = metrl_meta::Quotas::default().max_pending_per_model,
            value_parser = quota()
        )]
        max_pending_per_model: u32,
        /// Samples the org may run at once; each live server allows its share.
        #[arg(long, value_parser = quota())]
        max_sampling_inflight: Option<u32>,
    },
}

/// Quotas are positive and stored as a Postgres integer.
fn quota() -> clap::builder::RangedI64ValueParser<u32> {
    clap::value_parser!(u32).range(1..=i64::from(i32::MAX))
}

async fn bind(addr: SocketAddr) -> Result<TcpListener, Report<ServerError>> {
    TcpListener::bind(addr)
        .await
        .change_context(ServerError)
        .attach_with(|| format!("bind {addr}"))
}

/// Checks that other servers can dial this one's peer service: at
/// `peer_addr` when it is set, or else at `grpc_addr`, which then must not be
/// a wildcard address, since they dial it from their own hosts. A
/// `grpc_addr` off loopback takes servers on other hosts, which would dial
/// themselves at a `peer_addr` on loopback.
fn check_peer_addr(config: &ServerConfig) -> Result<(), Report<ServerError>> {
    match &config.peer_addr {
        Some(addr) => {
            dialable(addr)?;
            if !config.grpc_addr.ip().to_canonical().is_loopback() && loopback(addr) {
                return Err(Report::new(ServerError).attach(format!(
                    "peer_addr {addr} is on loopback, but grpc_addr {} is not",
                    config.grpc_addr
                )));
            }
            Ok(())
        }
        None if config.grpc_addr.ip().is_unspecified() => {
            Err(Report::new(ServerError).attach(format!(
                "grpc_addr {} is a wildcard address; set peer_addr",
                config.grpc_addr
            )))
        }
        None => Ok(()),
    }
}

/// Checks that other servers can dial `addr` as they do, as the authority of
/// `http://{addr}`: exactly `host:port`, and a host that is not a wildcard
/// address, which every host resolves to itself.
fn dialable(addr: &str) -> Result<(), Report<ServerError>> {
    let invalid = |why: &str| Report::new(ServerError).attach(format!("peer_addr {addr} {why}"));
    let endpoint = tonic::transport::Endpoint::from_shared(format!("http://{addr}"))
        .map_err(|error| invalid("is not host:port").attach(error.to_string()))?;
    let uri = endpoint.uri();
    let exact = uri
        .authority()
        .is_some_and(|authority| authority.as_str() == addr);
    let host = uri.host().unwrap_or_default();
    // The authority may carry user info, which no peer address does.
    if !exact
        || host.is_empty()
        || addr.contains('@')
        || uri.port_u16().is_none_or(|port| port == 0)
    {
        return Err(invalid("is not host:port"));
    }
    if host
        .trim_start_matches('[')
        .trim_end_matches(']')
        .parse::<IpAddr>()
        // `::ffff:0.0.0.0` is the same wildcard as `0.0.0.0`.
        .is_ok_and(|ip| ip.to_canonical().is_unspecified())
    {
        return Err(invalid("is a wildcard address"));
    }
    Ok(())
}

/// Whether the host of `addr`, which [`dialable`] accepted, is loopback by
/// its address or by name, a fully qualified one included.
fn loopback(addr: &str) -> bool {
    let host = addr.rsplit_once(':').map_or(addr, |(host, _)| host);
    let host = host.trim_start_matches('[').trim_end_matches(']');
    let host = host.strip_suffix('.').unwrap_or(host);
    host.parse::<IpAddr>().map_or_else(
        |_| {
            host.eq_ignore_ascii_case("localhost")
                || host.to_ascii_lowercase().ends_with(".localhost")
        },
        |ip| ip.to_canonical().is_loopback(),
    )
}

async fn serve_http(
    listener: TcpListener, router: axum::Router, shutdown: CancellationToken,
) -> Result<(), Report<ServerError>> {
    let addr = listener.local_addr().change_context(ServerError)?;
    tracing::info!(%addr, "listening");
    axum::serve(listener, router)
        .with_graceful_shutdown(shutdown.cancelled_owned())
        .await
        .change_context(ServerError)
}

fn service_name<S: tonic::server::NamedService>(_: &S) -> &'static str {
    S::NAME
}

/// Serves worker registration, the peer service, and gRPC health checks on
/// `listener`.
async fn serve_grpc(
    listener: TcpListener, store: metrl_meta::Store, sampling: metrl_server::Sampling,
    shutdown: CancellationToken,
) -> Result<(), Report<ServerError>> {
    let addr = listener.local_addr().change_context(ServerError)?;
    let registration = metrl_server::registration(store, addr);
    let peer = metrl_server::peer_service(sampling, shutdown.clone());
    let registration_name = service_name(&registration);
    let peer_name = service_name(&peer);
    let (health_reporter, health_service) = tonic_health::server::health_reporter();
    health_reporter
        .set_service_status(registration_name, tonic_health::ServingStatus::Serving)
        .await;
    health_reporter
        .set_service_status(peer_name, tonic_health::ServingStatus::Serving)
        .await;
    let stop = async move {
        shutdown.cancelled().await;
        health_reporter
            .set_service_status("", tonic_health::ServingStatus::NotServing)
            .await;
        health_reporter
            .set_service_status(registration_name, tonic_health::ServingStatus::NotServing)
            .await;
        health_reporter
            .set_service_status(peer_name, tonic_health::ServingStatus::NotServing)
            .await;
    };
    tracing::info!(%addr, "listening");
    tonic::transport::Server::builder()
        .trace_fn(metrl_telemetry::trace::grpc_span)
        .add_service(health_service)
        .add_service(registration)
        .add_service(peer)
        .serve_with_incoming_shutdown(tonic::transport::server::TcpIncoming::from(listener), stop)
        .await
        .change_context(ServerError)
        .attach_with(|| format!("serve gRPC on {addr}"))
}

struct Bound {
    grpc: TcpListener,
    http: TcpListener,
    system: TcpListener,
    peer_addr: String,
    tag: u32,
}

/// Binds every listener before recording this server's peer address, so other
/// servers never dial a closed port and a port in use fails before it joins.
async fn bind_and_join(
    config: &ServerConfig, store: &metrl_meta::Store, server: ServerId,
) -> Result<Bound, Report<ServerError>> {
    let grpc = bind(config.grpc_addr).await?;
    let http = bind(config.http_addr).await?;
    let system = bind(config.system_addr).await?;
    let peer_addr = match &config.peer_addr {
        Some(addr) => addr.clone(),
        // Bound, so a port 0 reads as the one the system picked.
        None => grpc.local_addr().change_context(ServerError)?.to_string(),
    };
    let tag = metrl_server::join(store, server, &peer_addr)
        .await
        .change_context(ServerError)?;
    Ok(Bound {
        grpc,
        http,
        system,
        peer_addr,
        tag,
    })
}

/// Opens the object store, resolves this database's cluster id, and claims the
/// store root before the server creates a replication slot or joins the
/// cluster.
async fn claim_object_store(
    config: &metrl_config::ObjectConfig, store: &metrl_meta::Store,
) -> Result<(ClusterId, metrl_object::Store), Report<ServerError>> {
    let object = metrl_object::open(config)
        .change_context(ServerError)
        .attach_with(|| format!("open object store {config:?}"))?;
    let cluster = store
        .cluster_id(ClusterId(Uuid::now_v7()))
        .await
        .change_context(ServerError)?;
    object
        .claim(cluster)
        .await
        .change_context(ServerError)
        .attach_with(|| format!("claim object store {config:?}"))?;
    Ok((cluster, object))
}

async fn serve(config: ServerConfig, store: metrl_meta::Store) -> Result<(), Report<ServerError>> {
    use tracing::Instrument;
    let server = ServerId(Uuid::now_v7());
    let telemetry = metrl_telemetry::init("metrl-server", &server.0.to_string(), &config.telemetry)
        .change_context(ServerError)?;
    metrl_telemetry::metric::zero_server_counters();
    // Only a `failpoints` build reads `FAILPOINTS`. The configuration lasts
    // as long as the process, so its guard is never dropped.
    if fail::has_failpoints() {
        std::mem::forget(fail::FailScenario::setup());
    }
    check_peer_addr(&config)?;
    let (cluster, object) = claim_object_store(&config.object, &store).await?;
    let mut cdc = metrl_meta::follow(store.clone(), server);
    cdc.ready().await;
    let view = cdc.view();
    let workers = metrl_server::Workers::new(
        view.clone(),
        Duration::from_secs(config.worker_rpc_timeout.get()),
    );
    // The API also ends its long polls on this token; the HTTP drain would
    // otherwise wait for them.
    let shutdown = CancellationToken::new();
    // Cancelled once the API and the models have drained, so health checks,
    // scrapes, gauges, sweeps, and session heartbeats go on while the server
    // stops.
    let drained = CancellationToken::new();
    // Joined before `serve` returns, so none outlives it.
    let background = TaskTracker::new();
    // Run once this server has joined, so it ranks among the live servers
    // from its first renewal. Boxed, so `serve`'s own future stays small.
    let models = Box::pin(
        metrl_server::own_models(
            server,
            store.clone(),
            view.clone(),
            workers.clone(),
            shutdown.clone(),
        )
        .instrument(tracing::info_span!("models", server_id = %server.0)),
    );
    let training = metrl_server::Training::new(
        store.clone(),
        view.clone(),
        workers.clone(),
        object.clone(),
        Duration::from_secs(config.sweep.result_ttl.get()),
    );
    // A sweep cut short leaves nothing to undo.
    background.spawn(
        drained
            .clone()
            .run_until_cancelled_owned(metrl_server::sweep(
                config.sweep,
                cluster,
                store.clone(),
                object,
            ))
            .instrument(tracing::info_span!("sweep", server_id = %server.0)),
    );
    let sessions = metrl_server::Sessions::new(store.clone());
    // Heartbeats not yet written when it stops only shorten their sessions.
    background.spawn(
        drained
            .clone()
            .run_until_cancelled_owned(sessions.clone().keep_alive())
            .instrument(tracing::info_span!("sessions", server_id = %server.0)),
    );
    let bound = bind_and_join(&config, &store, server).await?;
    let sampling = metrl_server::Sampling::new(
        server,
        view.clone(),
        workers,
        store.clone(),
        sessions.clone(),
        bound.tag,
    );
    // Samples the view's CDC lag and the held samples, which no request path
    // reports on a schedule.
    background.spawn(
        metrl_server::observe(view.clone(), sampling.clone(), drained.clone())
            .instrument(tracing::info_span!("observe", server_id = %server.0)),
    );
    let router = metrl_api::router(sampling.clone(), sessions, training, shutdown.clone());
    let system_router = system_router(&telemetry, view, shutdown.clone());
    let foreground = Foreground {
        server,
        store,
        sampling,
        router,
        http: bound.http,
        grpc: bound.grpc,
        peer_addr: bound.peer_addr,
        tag: bound.tag,
        shutdown,
    };
    let (rest, system) = tokio::join!(
        async {
            let rest = run_foreground(foreground, models).await;
            drained.cancel();
            rest
        },
        serve_http(bound.system, system_router, drained.clone()),
    );
    background.close();
    background.wait().await;
    telemetry.flush().await;
    rest?;
    system
}

struct Foreground {
    server: ServerId,
    store: metrl_meta::Store,
    sampling: metrl_server::Sampling,
    router: axum::Router,
    http: TcpListener,
    grpc: TcpListener,
    peer_addr: String,
    tag: u32,
    shutdown: CancellationToken,
}

async fn run_foreground(
    foreground: Foreground, models: std::pin::Pin<Box<impl Future<Output = ()>>>,
) -> Result<(), Report<ServerError>> {
    use tracing::Instrument;
    let shutdown = foreground.shutdown;
    let server = foreground.server;
    let stay_store = foreground.store.clone();
    tokio::try_join!(
        async {
            metrl_utils::shutdown_signal().await;
            shutdown.cancel();
            Ok::<(), Report<ServerError>>(())
        },
        async {
            // Releases this server's leases once shutdown starts, so its
            // models move within a renewal instead of once the leases lapse.
            models.await;
            Ok(())
        },
        async {
            // Deleted once shutdown starts, so other servers answer 410 for
            // this one's samples instead of waiting for its row to lapse.
            metrl_server::stay(
                stay_store,
                server,
                foreground.tag,
                foreground.peer_addr,
                shutdown.clone(),
            )
            .instrument(tracing::info_span!("membership", server_id = %server.0))
            .await;
            Ok(())
        },
        serve_http(foreground.http, foreground.router, shutdown.clone()),
        serve_grpc(
            foreground.grpc,
            foreground.store,
            foreground.sampling,
            shutdown.clone(),
        ),
    )
    .map(|_| ())
}

/// The system port's router: metrics, `/live`, heap profiles on Linux, and
/// `/ready`, which answers while the server serves from a view known to be
/// recent, which also proves that Postgres answers, until shutdown starts.
fn system_router(
    telemetry: &metrl_telemetry::Telemetry, view: metrl_meta::View, shutdown: CancellationToken,
) -> axum::Router {
    let ready =
        metrl_telemetry::ready(move || !shutdown.is_cancelled() && view.ensure_fresh().is_ok());
    #[cfg(target_os = "linux")]
    let ready = ready.merge(heap::router());
    telemetry.router.clone().merge(ready)
}

fn new_key() -> Result<String, Report<ServerError>> {
    use std::fmt::Write;
    let mut bytes = [0_u8; 24];
    getrandom::fill(&mut bytes)
        .map_err(|error| Report::new(ServerError).attach(error.to_string()))?;
    Ok(bytes.iter().fold(String::from("tml-"), |mut key, byte| {
        write!(key, "{byte:02x}").expect("writing to a String cannot fail");
        key
    }))
}

#[tokio::main]
async fn main() -> Result<(), Report<ServerError>> {
    let args = Args::parse();
    let config = metrl_config::load_server(&args.config).change_context(ServerError)?;
    // Not for the health probe, which a database_url it cannot use must not
    // fail.
    let store = || metrl_meta::connect(&config.database_url).change_context(ServerError);
    match args.command.unwrap_or(Command::Serve) {
        Command::Serve => {
            let store = store()?;
            serve(config, store).await
        }
        Command::Health => metrl_telemetry::probe(config.system_addr).change_context(ServerError),
        Command::Migrate => store()?.migrate().await.change_context(ServerError),
        Command::Key { command } => key(store()?, command).await,
        Command::Task { command } => task(store()?, command).await,
        Command::Org { command } => org(store()?, command).await,
    }
}

async fn key(store: metrl_meta::Store, command: KeyCommand) -> Result<(), Report<ServerError>> {
    match command {
        KeyCommand::Create { org } => {
            let key = new_key()?;
            let org = OrgId(org);
            store
                .create_api_key(&org, KeyHash::of(&key))
                .await
                .change_context(ServerError)
                .attach_with(|| format!("create API key for org {}", org.0))?;
            println!("{key}");
            Ok(())
        }
        KeyCommand::List { org } => {
            let keys = store
                .list_api_keys(org.map(OrgId).as_ref())
                .await
                .change_context(ServerError)?;
            for key in keys {
                let created =
                    jiff::Timestamp::try_from(key.created_at).change_context(ServerError)?;
                println!("{}\t{}\t{created:.0}", key.org.0, key.hash);
            }
            Ok(())
        }
        KeyCommand::Revoke { hash } => {
            let revoked = store
                .delete_api_key(hash)
                .await
                .change_context(ServerError)?;
            if revoked {
                Ok(())
            } else {
                Err(Report::new(ServerError).attach(format!("no key has hash {hash}")))
            }
        }
    }
}

async fn task(store: metrl_meta::Store, command: TaskCommand) -> Result<(), Report<ServerError>> {
    use metrl_meta::Answer;
    let TaskCommand::Attempts { model, seq } = command;
    let time = |at| {
        jiff::Timestamp::try_from(at)
            .map(|at| at.to_string())
            .change_context(ServerError)
    };
    let attempts = store
        .attempts(model, seq.map(Seq))
        .await
        .change_context(ServerError)?;
    for attempt in attempts {
        let ended = attempt.ended_at.map(time).transpose()?;
        let answer = match &attempt.answer {
            None => "-".to_owned(),
            Some(Answer::Done) => "done".to_owned(),
            Some(Answer::Failed) => "failed".to_owned(),
            // Quoted and escaped, so a tab or newline in it keeps the line.
            Some(Answer::Error(status)) => format!("error\t{status:?}"),
        };
        println!(
            "{}\t{}\t{}\t{}\t{}\t{answer}",
            attempt.seq.0,
            attempt.generation.0,
            attempt.worker.0,
            time(attempt.started_at)?,
            ended.as_deref().unwrap_or("-"),
        );
    }
    Ok(())
}

async fn org(store: metrl_meta::Store, command: OrgCommand) -> Result<(), Report<ServerError>> {
    match command {
        OrgCommand::SetStorageLimit { org, max_bytes } => {
            let org = OrgId(org);
            store
                .set_storage_limit(&org, max_bytes)
                .await
                .change_context(ServerError)
                .attach_with(|| format!("set the storage limit of org {}", org.0))
        }
        OrgCommand::SetQuotas {
            org,
            weight,
            max_models,
            max_pending_per_model,
            max_sampling_inflight,
        } => {
            let org = OrgId(org);
            let quotas = metrl_meta::Quotas {
                weight,
                max_models,
                max_pending_per_model,
                max_sampling_inflight,
            };
            store
                .set_quotas(&org, quotas)
                .await
                .change_context(ServerError)
                .attach_with(|| format!("set the quotas of org {}", org.0))
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn peer_addrs_are_accepted_only_when_peers_can_dial_them() {
        let dialable = [
            "server-1:7581",
            "10.0.0.1:7581",
            "[::1]:7581",
            "localhost:1",
        ];
        // Each is one the peer dialer rejects or misreads, or that every
        // host resolves to itself.
        let refused = [
            "http://10.0.0.1:7581",
            "0.0.0.0:7581",
            "[::]:7581",
            "[::ffff:0.0.0.0]:7581",
            "host",
            "host:0",
            "host:",
            ":7581",
            "a:b:7581",
            "::1:7581",
            "h x:1",
            "h?x:1",
            "user@h:1",
            "h:1/x",
        ];
        let wrong: Vec<&str> = dialable
            .iter()
            .filter(|addr| super::dialable(addr).is_err())
            .chain(refused.iter().filter(|addr| super::dialable(addr).is_ok()))
            .copied()
            .collect();
        assert!(wrong.is_empty(), "wrong verdicts for {wrong:?}");
        let loopback = [
            "127.0.0.1:7581",
            "127.3.2.1:7581",
            "[::1]:7581",
            "[::ffff:127.0.0.1]:7581",
            "localhost:7581",
            "LocalHost:7581",
            "a.localhost:7581",
            "localhost.:7581",
            "a.localhost.:7581",
        ];
        let elsewhere = [
            "10.0.0.1:7581",
            "[fe80::1]:7581",
            "server-1:7581",
            "localhost1:7581",
        ];
        let wrong: Vec<&str> = loopback
            .iter()
            .filter(|addr| !super::loopback(addr))
            .chain(elsewhere.iter().filter(|addr| super::loopback(addr)))
            .copied()
            .collect();
        assert!(wrong.is_empty(), "wrong loopback verdicts for {wrong:?}");
    }
}
