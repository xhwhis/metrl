use std::net::{IpAddr, SocketAddr};
use std::path::PathBuf;
use std::time::Duration;

use clap::{Parser, Subcommand};
use error_stack::{Report, ResultExt};
use metrl_config::ServerConfig;
use metrl_types::{KeyHash, OrgId, ServerId};
use tokio::net::TcpListener;
use tokio_util::sync::CancellationToken;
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
    /// Exit nonzero unless this server answers `/healthz` on its system port;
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
}

#[derive(Subcommand)]
enum KeyCommand {
    /// Create an API key for an org, creating the org if needed. Prints the key
    /// once; only its hash is stored.
    Create {
        #[arg(long)]
        org: String,
    },
}

#[derive(Subcommand)]
enum OrgCommand {
    /// Set how many bytes an org's named checkpoints may hold before saves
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
/// a wildcard address, since they dial it from their own hosts.
fn check_peer_addr(config: &ServerConfig) -> Result<(), Report<ServerError>> {
    match &config.peer_addr {
        Some(addr) => dialable(addr),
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

/// Serves worker registration and the peer service on `listener`.
async fn serve_grpc(
    listener: TcpListener, store: metrl_meta::Store, sampling: metrl_server::Sampling,
    shutdown: CancellationToken,
) -> Result<(), Report<ServerError>> {
    let addr = listener.local_addr().change_context(ServerError)?;
    tracing::info!(%addr, "listening");
    tonic::transport::Server::builder()
        .trace_fn(metrl_telemetry::trace::grpc_span)
        .add_service(metrl_server::registration(store, addr))
        .add_service(metrl_server::peer_service(sampling, shutdown.clone()))
        .serve_with_incoming_shutdown(
            tonic::transport::server::TcpIncoming::from(listener),
            shutdown.cancelled_owned(),
        )
        .await
        .change_context(ServerError)
        .attach_with(|| format!("serve gRPC on {addr}"))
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
    let mut cdc = metrl_meta::follow(store.clone(), server);
    cdc.ready().await;
    let view = cdc.view();
    let workers = metrl_server::Workers::new(view.clone());
    // The API also ends its long polls on this token; the HTTP drain would
    // otherwise wait for them.
    let shutdown = CancellationToken::new();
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
    let object = metrl_object::open(&config.object)
        .change_context(ServerError)
        .attach_with(|| format!("open object store {:?}", config.object))?;
    // Detached like the models: a sweep cut short leaves nothing to undo.
    tokio::spawn(
        metrl_server::sweep(config.sweep, store.clone(), object.clone())
            .instrument(tracing::info_span!("sweep", server_id = %server.0)),
    );
    let training = metrl_server::Training::new(
        store.clone(),
        view.clone(),
        workers.clone(),
        object,
        Duration::from_secs(config.sweep.result_ttl),
    );
    let sessions = metrl_server::Sessions::new(store.clone());
    // Detached: heartbeats not yet written only shorten their sessions.
    tokio::spawn(
        sessions
            .clone()
            .keep_alive()
            .instrument(tracing::info_span!("sessions", server_id = %server.0)),
    );
    // Bound before the server records its peer address, so other servers
    // never dial a closed port, and a port in use fails before it joins.
    let grpc = bind(config.grpc_addr).await?;
    let http = bind(config.http_addr).await?;
    let system_listener = bind(config.system_addr).await?;
    let peer_addr = match config.peer_addr {
        Some(addr) => addr,
        // Bound, so a port 0 reads as the one the system picked.
        None => grpc.local_addr().change_context(ServerError)?.to_string(),
    };
    let tag = metrl_server::join(&store, server, &peer_addr)
        .await
        .change_context(ServerError)?;
    let sampling =
        metrl_server::Sampling::new(view.clone(), workers, store.clone(), sessions.clone(), tag);
    // Samples the view's CDC lag and the held samples, which no request path
    // reports on a schedule.
    tokio::spawn(
        metrl_server::observe(view, sampling.clone(), shutdown.clone())
            .instrument(tracing::info_span!("observe", server_id = %server.0)),
    );
    let router = metrl_api::router(sampling.clone(), sessions, training, shutdown.clone());
    let system_router = telemetry.router.clone();
    #[cfg(target_os = "linux")]
    let system_router = system_router.merge(heap::router());
    // Stopped only once the rest has drained, so health checks and scrapes
    // answer while the server shuts down.
    let system_stop = CancellationToken::new();
    let (rest, system) = tokio::join!(
        async {
            let rest = tokio::try_join!(
                async {
                    metrl_utils::shutdown_signal().await;
                    shutdown.cancel();
                    Ok::<(), Report<ServerError>>(())
                },
                async {
                    // Releases this server's leases once shutdown starts, so
                    // its models move within a renewal instead of once the
                    // leases lapse.
                    models.await;
                    Ok(())
                },
                async {
                    // Deleted once shutdown starts, so other servers answer 410
                    // for this one's samples instead of waiting for its row to
                    // lapse.
                    metrl_server::stay(store.clone(), server, tag, peer_addr, shutdown.clone())
                        .instrument(tracing::info_span!("membership", server_id = %server.0))
                        .await;
                    Ok(())
                },
                serve_http(http, router, shutdown.clone()),
                serve_grpc(grpc, store.clone(), sampling, shutdown.clone()),
            );
            system_stop.cancel();
            rest
        },
        serve_http(system_listener, system_router, system_stop.clone()),
    );
    telemetry.flush().await;
    rest?;
    system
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
    let config: ServerConfig = metrl_config::load(&args.config).change_context(ServerError)?;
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
        Command::Key {
            command: KeyCommand::Create { org },
        } => {
            let key = new_key()?;
            let org = OrgId(org);
            store()?
                .create_api_key(&org, KeyHash::of(&key))
                .await
                .change_context(ServerError)
                .attach_with(|| format!("create API key for org {}", org.0))?;
            println!("{key}");
            Ok(())
        }
        Command::Org {
            command: OrgCommand::SetStorageLimit { org, max_bytes },
        } => {
            let org = OrgId(org);
            store()?
                .set_storage_limit(&org, max_bytes)
                .await
                .change_context(ServerError)
                .attach_with(|| format!("set the storage limit of org {}", org.0))
        }
        Command::Org {
            command:
                OrgCommand::SetQuotas {
                    org,
                    weight,
                    max_models,
                    max_pending_per_model,
                    max_sampling_inflight,
                },
        } => {
            let org = OrgId(org);
            let quotas = metrl_meta::Quotas {
                weight,
                max_models,
                max_pending_per_model,
                max_sampling_inflight,
            };
            store()?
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
    }
}
