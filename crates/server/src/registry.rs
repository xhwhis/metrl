use std::collections::{BTreeMap, HashMap};
use std::net::{IpAddr, SocketAddr};
use std::sync::Arc;
use std::time::Duration;

use error_stack::Report;
use metrl_error::ErrorKind;
use metrl_meta::{HeldModel, Store, View};
use metrl_proto::server::server_service_server::{ServerService, ServerServiceServer};
use metrl_proto::server::{
    self, RegisterRequest, RegisterResponse, UnregisterRequest, UnregisterResponse,
};
use metrl_proto::worker::worker_service_client::WorkerServiceClient;
use metrl_proto::worker::{self, DescribeRequest};
use metrl_telemetry::trace::Propagate;
use metrl_types::{Base, Generation, LoraModule, LoraModuleGroup, ModelId, Role, WorkerId};
use parking_lot::Mutex;
use tonic::service::interceptor::InterceptedService;
use tonic::transport::{Channel, Endpoint};
use tonic::{Request, Response, Status};
use uuid::Uuid;

use crate::ServerError;

/// Bounds a registration from dialing the worker to committing it. Workers
/// wait longer, so a registration a worker gave up on is no longer running
/// here.
const REGISTER_TIMEOUT: Duration = Duration::from_secs(5);

/// How long a worker's row says it is alive after each registration. Workers
/// re-register every 10s, so a worker that exits without unregistering stops
/// receiving traffic and blocking other bases once this lapses.
const WORKER_TTL: Duration = Duration::from_secs(30);

/// Per-RPC timeout on worker channels; overridden in chaos tests so timeout
/// handling can be verified without sleeping 30 seconds.
fn worker_rpc_timeout() -> Duration {
    fail::fail_point!("worker_rpc_timeout_ms", |arg| {
        arg.and_then(|value| value.parse().ok())
            .map_or(Duration::from_secs(30), Duration::from_millis)
    });
    Duration::from_secs(30)
}

/// Registered workers, as replicated through Postgres, with a lazily opened
/// channel to each address.
#[derive(Clone)]
pub struct Workers {
    view: View,
    channels: Arc<Mutex<HashMap<String, Channel>>>,
}

pub(crate) struct Live {
    pub(crate) id: WorkerId,
    /// Each call continues the caller's trace on the worker.
    pub(crate) client: WorkerServiceClient<InterceptedService<Channel, Propagate>>,
    bases: Vec<Base>,
}

impl Live {
    /// Context window of `name` on this worker, if it serves `name`.
    pub(crate) fn max_context_length(&self, name: &str) -> Option<usize> {
        self.bases
            .iter()
            .find(|known| known.name == name)
            .map(|known| known.max_context_length as usize)
    }
}

impl Workers {
    pub fn new(view: View) -> Self {
        Self {
            view,
            channels: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    /// Workers currently registered, each with a client.
    fn live(&self) -> Vec<Live> {
        let workers = self.view.workers();
        let mut channels = self.channels.lock();
        channels.retain(|addr, _| workers.iter().any(|worker| worker.addr == *addr));
        let live = workers
            .into_iter()
            .filter_map(|worker| {
                let channel = if let Some(channel) = channels.get(&worker.addr) {
                    channel.clone()
                } else {
                    let channel = Endpoint::from_shared(format!("http://{}", worker.addr))
                        .inspect_err(|error| {
                            tracing::warn!(%error, addr = %worker.addr, "invalid worker address");
                        })
                        .ok()?
                        .connect_timeout(Duration::from_secs(3))
                        .timeout(worker_rpc_timeout())
                        .connect_lazy();
                    channels.insert(worker.addr, channel.clone());
                    channel
                };
                Some(Live {
                    id: worker.id,
                    client: WorkerServiceClient::with_interceptor(channel, Propagate)
                        .max_decoding_message_size(metrl_proto::MAX_MESSAGE_BYTES)
                        .max_encoding_message_size(metrl_proto::MAX_MESSAGE_BYTES),
                    bases: worker.bases,
                })
            })
            .collect();
        drop(channels);
        live
    }

    /// `name` as a registered worker that serves it for `role` reports it.
    pub(crate) fn base(&self, name: &str, role: Role) -> Option<Base> {
        self.view
            .workers()
            .into_iter()
            .flat_map(|worker| worker.bases)
            .find(|base| base.name == name && base.roles.contains(&role))
    }

    /// Whether a registered worker serves this revision of `base` for `role`.
    pub(crate) fn serves(&self, base: &str, revision: &str, role: Role) -> bool {
        self.view.workers().iter().any(|worker| {
            worker.bases.iter().any(|known| {
                known.name == base && known.revision == revision && known.roles.contains(&role)
            })
        })
    }

    /// The registered worker with this id, if it is still registered.
    pub(crate) fn get(&self, id: WorkerId) -> Option<Live> {
        self.live().into_iter().find(|live| live.id == id)
    }

    /// Bases of all registered workers, one entry per name with the roles of
    /// every worker that serves it. Registration keeps a name's revision,
    /// limits, and adapted modules alike across workers, so the first entry
    /// stands for all.
    pub(crate) fn bases(&self) -> Vec<Base> {
        let mut bases: Vec<Base> = self
            .view
            .workers()
            .into_iter()
            .flat_map(|worker| worker.bases)
            .collect();
        bases.sort_by(|a, b| a.name.cmp(&b.name));
        // `dedup_by` passes the duplicate first and the kept entry second.
        bases.dedup_by(|duplicate, kept| {
            let same = duplicate.name == kept.name;
            if same {
                kept.roles.append(&mut duplicate.roles);
            }
            same
        });
        for base in &mut bases {
            base.roles.sort();
            base.roles.dedup();
        }
        bases
    }

    /// The worker serving `base` at `revision` for `role` that ranks first
    /// for `affinity`. Every server ranks alike without coordinating, and
    /// when a worker joins or leaves only the keys it ranks first for move.
    pub(crate) fn pick(
        &self, base: &str, revision: &str, role: Role, affinity: &[u8],
    ) -> Result<Live, Report<ServerError>> {
        use sha2::Digest;
        self.live()
            .into_iter()
            .filter(|live| {
                live.bases.iter().any(|known| {
                    known.name == base && known.revision == revision && known.roles.contains(&role)
                })
            })
            .max_by_key(|live| {
                <[u8; 32]>::from(
                    sha2::Sha256::new()
                        .chain_update(affinity)
                        .chain_update(live.id.0.as_bytes())
                        .finalize(),
                )
            })
            .ok_or_else(|| {
                Report::new(ServerError::unavailable("no worker serves the base"))
                    .attach(format!("base {base} revision {revision}, role {role:?}"))
            })
    }
}

/// Serves worker registration on the server gRPC port bound to `listen`.
pub fn registration(store: Store, listen: SocketAddr) -> ServerServiceServer<Registration> {
    ServerServiceServer::new(Registration { store, listen })
}

pub struct Registration {
    store: Store,
    listen: SocketAddr,
}

impl Registration {
    /// Records the worker once its address is shown to reach it, and returns
    /// any models it reported holding that no longer belong to it.
    async fn admit(
        &self, request: RegisterRequest,
    ) -> Result<RegisterResponse, Report<ServerError>> {
        use error_stack::ResultExt;
        let id = worker_id(&request.worker_id)?;
        let held = request
            .held_models
            .iter()
            .map(held_model)
            .collect::<Result<Vec<_>, _>>()?;
        // Servers dial the address from their own hosts. A wildcard address
        // reaches each server's own host, and so does a loopback address,
        // which only means one worker when every server shares this host.
        let resolved: Vec<_> = tokio::net::lookup_host(&request.addr)
            .await
            .change_context_lazy(|| ServerError::invalid("addr must resolve as host:port"))
            .attach_with(|| format!("addr {}", request.addr))?
            // `::ffff:127.0.0.1` reaches the same host as `127.0.0.1`.
            .map(|addr| addr.ip().to_canonical())
            .collect();
        if resolved.iter().any(IpAddr::is_unspecified) {
            return Err(
                Report::new(ServerError::invalid("addr must not be a wildcard address"))
                    .attach(format!("addr {}", request.addr)),
            );
        }
        if !self.listen.ip().to_canonical().is_loopback()
            && resolved.iter().any(IpAddr::is_loopback)
        {
            return Err(Report::new(ServerError::invalid(
                "addr must not be a loopback address unless servers listen on loopback",
            ))
            .attach(format!("addr {}", request.addr)));
        }
        // Ask the worker itself, which proves the address reaches it before any
        // server routes to it.
        let channel = Endpoint::from_shared(format!("http://{}", request.addr))
            .change_context_lazy(|| ServerError::invalid("addr must be host:port"))?
            .connect_timeout(Duration::from_secs(2))
            .connect()
            .await
            .change_context_lazy(|| ServerError::unavailable("cannot reach worker"))
            .attach_with(|| format!("addr {}", request.addr))?;
        let described = WorkerServiceClient::new(channel)
            .describe(DescribeRequest {})
            .await
            .change_context_lazy(|| ServerError::unavailable("worker did not describe itself"))?
            .into_inner();
        if described.worker_id != request.worker_id {
            return Err(Report::new(ServerError::invalid(
                "another worker answers at this address",
            ))
            .attach(format!("addr {}", request.addr)));
        }
        let bases = described
            .bases
            .into_iter()
            .map(base)
            .collect::<Result<Vec<_>, _>>()?;
        let conflicts = self
            .store
            .register_worker(id, &request.addr, &bases, WORKER_TTL)
            .await
            .change_context(crate::error::DATABASE)
            .attach_with(|| format!("worker {} at {}", id.0, request.addr))?;
        if !conflicts.is_empty() {
            // Models snapshot their base's revision and run only on workers
            // that serve it, so one name means one set of weights. One
            // context length too: a task one trainer took must replay on any
            // other, and a sample checked against it must run on any sampler.
            // And one rank limit and set of adapted modules, which one worker
            // checks a model's rank and an upload's tensors against before
            // any other trainer of the base loads them.
            return Err(Report::new(ServerError::invalid(
                "another registered worker serves a base of the same name at another revision, \
                 max_context_length, max_lora_rank, or lora_modules",
            ))
            .attach(format!("bases {}", conflicts.join(", "))));
        }
        let release_models = match self.store.stale_held_models(id, &held).await {
            Ok(stale) => {
                stale
                    .into_iter()
                    .map(|entry| {
                        server::HeldModel {
                            model_id: entry.model.to_string(),
                            generation: entry.generation.0,
                            worker_epoch: entry.worker_epoch,
                        }
                    })
                    .collect()
            }
            // Registration already extended the worker's lease; a transient
            // lookup failure retries on the next registration interval.
            Err(report) => {
                tracing::warn!(
                    error = ?report,
                    worker_id = %id.0,
                    "cannot check held models for orphans"
                );
                Vec::new()
            }
        };
        Ok(RegisterResponse { release_models })
    }
}

#[tonic::async_trait]
impl ServerService for Registration {
    async fn register(
        &self, request: Request<RegisterRequest>,
    ) -> Result<Response<RegisterResponse>, Status> {
        let admitted = tokio::time::timeout(REGISTER_TIMEOUT, self.admit(request.into_inner()))
            .await
            .unwrap_or_else(|_| {
                Err(Report::new(ServerError::unavailable(
                    "registration timed out",
                )))
            });
        admitted
            .map(Response::new)
            .map_err(|report| status(&report))
    }

    async fn unregister(
        &self, request: Request<UnregisterRequest>,
    ) -> Result<Response<UnregisterResponse>, Status> {
        use error_stack::ResultExt;
        let request = request.into_inner();
        let id = worker_id(&request.worker_id).map_err(|report| status(&report))?;
        self.store
            .remove_worker(id, &request.addr)
            .await
            .change_context(crate::error::DATABASE)
            .attach_with(|| format!("worker {} at {}", id.0, request.addr))
            .map(|()| Response::new(UnregisterResponse {}))
            .map_err(|report| status(&report))
    }
}

/// The status a worker sees for a failed registration call. The full report
/// is logged here, because the worker only logs the status.
fn status(report: &Report<ServerError>) -> Status {
    tracing::warn!(error = ?report, "worker registration call failed");
    let error = report.current_context();
    let message = error.to_string();
    match error.kind {
        ErrorKind::InvalidArgument
        | ErrorKind::Expired
        | ErrorKind::PayloadTooLarge
        | ErrorKind::UnsupportedMediaType => Status::invalid_argument(message),
        ErrorKind::NotFound | ErrorKind::Gone => Status::not_found(message),
        ErrorKind::Unauthorized => Status::unauthenticated(message),
        ErrorKind::Overloaded => Status::resource_exhausted(message),
        ErrorKind::Unavailable => Status::unavailable(message),
        ErrorKind::PreconditionFailed => Status::failed_precondition(message),
        ErrorKind::Fenced => Status::aborted(message),
        ErrorKind::Internal => Status::internal(message),
    }
}

fn worker_id(id: &str) -> Result<WorkerId, Report<ServerError>> {
    use error_stack::ResultExt;
    Uuid::parse_str(id)
        .map(WorkerId)
        .change_context_lazy(|| ServerError::invalid("worker_id must be a UUID"))
}

fn held_model(held: &server::HeldModel) -> Result<HeldModel, Report<ServerError>> {
    use error_stack::ResultExt;
    let model: ModelId = held
        .model_id
        .parse()
        .change_context_lazy(|| ServerError::invalid("held_models.model_id must be a model id"))?;
    i64::try_from(held.generation).change_context_lazy(|| {
        ServerError::invalid("held_models.generation must fit in a signed 64-bit integer")
    })?;
    i64::try_from(held.worker_epoch).change_context_lazy(|| {
        ServerError::invalid("held_models.worker_epoch must fit in a signed 64-bit integer")
    })?;
    Ok(HeldModel {
        model,
        generation: Generation(held.generation),
        worker_epoch: held.worker_epoch,
    })
}

fn base(base: worker::Base) -> Result<Base, Report<ServerError>> {
    if base.max_context_length == 0 {
        return Err(Report::new(ServerError::invalid(
            "a base's max_context_length must be positive",
        ))
        .attach(format!("base {}", base.name)));
    }
    let roles = base
        .roles()
        .map(|role| {
            match role {
                worker::Role::Trainer => Ok(Role::Trainer),
                worker::Role::Sampler => Ok(Role::Sampler),
                worker::Role::Unspecified => {
                    Err(Report::new(ServerError::invalid("base without a role")))
                }
            }
        })
        .collect::<Result<_, _>>()?;
    // Uploaded adapters are checked against these, so one with no module or
    // an empty one could only ever refuse or let through empty tensors.
    let lora_modules: BTreeMap<_, _> = base
        .lora_modules
        .into_iter()
        .map(|(path, module)| {
            let group = match module.group() {
                worker::LoraModuleGroup::Attn => Ok(LoraModuleGroup::Attn),
                worker::LoraModuleGroup::Mlp => Ok(LoraModuleGroup::Mlp),
                worker::LoraModuleGroup::Unembed => Ok(LoraModuleGroup::Unembed),
                worker::LoraModuleGroup::Unspecified => {
                    Err(Report::new(ServerError::invalid(
                        "a base's lora_modules must name each module's group",
                    ))
                    .attach(format!("base {}, module {path}", base.name)))
                }
            }?;
            let module = LoraModule {
                input_dims: module.input_dims,
                output_dims: module.output_dims,
                group,
            };
            Ok((path, module))
        })
        .collect::<Result<_, Report<ServerError>>>()?;
    if lora_modules.is_empty()
        || lora_modules.iter().any(|(path, module)| {
            path.is_empty() || module.input_dims == 0 || module.output_dims == 0
        })
    {
        return Err(Report::new(ServerError::invalid(
            "a base's lora_modules must name modules of positive sizes",
        ))
        .attach(format!("base {}", base.name)));
    }
    Ok(Base {
        name: base.name,
        revision: base.revision,
        arch: base.arch,
        tokenizer_id: base.tokenizer_id,
        max_context_length: base.max_context_length,
        max_lora_rank: base.max_lora_rank,
        roles,
        lora_modules: Arc::new(lora_modules),
    })
}
