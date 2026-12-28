use std::collections::{BTreeMap, HashMap};
use std::net::{IpAddr, SocketAddr};
use std::sync::Arc;
use std::time::Duration;

use error_stack::Report;
use metrl_error::ErrorKind;
use metrl_meta::{BoundTrainer, HeldModel, Store, View};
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

/// Registered workers, as replicated through Postgres, with a lazily opened
/// channel to each address.
#[derive(Clone)]
pub struct Workers {
    view: View,
    rpc_timeout: Duration,
    channels: Arc<Mutex<HashMap<String, Channel>>>,
    trainer_claims: Arc<Mutex<TrainerClaims>>,
}

#[derive(Default)]
struct TrainerClaims {
    next_token: u64,
    /// Active trainer placements held by model actors on this server, keyed by
    /// model. Each claim carries a monotonic token so a dropped old actor or
    /// superseded pick cannot erase a newer claim for the same model.
    active: HashMap<ModelId, ClaimedTrainer>,
}

struct ClaimedTrainer {
    worker: WorkerId,
    generation: Generation,
    token: u64,
}

impl TrainerClaims {
    /// Records a trainer binding (inherited on lease acquisition or chosen by
    /// [`Self::select`]) and returns its claim token. A strictly older
    /// generation never overwrites a newer generation's live claim for the same
    /// model, so an aborted actor racing past an `.await` cannot clobber or
    /// drop the replacement actor's placement credit.
    fn claim(&mut self, model: ModelId, generation: Generation, worker: WorkerId) -> u64 {
        self.next_token = self.next_token.wrapping_add(1);
        let token = self.next_token;
        if self
            .active
            .get(&model)
            .is_some_and(|existing| existing.generation > generation)
        {
            return token;
        }
        self.active.insert(
            model,
            ClaimedTrainer {
                worker,
                generation,
                token,
            },
        );
        token
    }

    /// Picks the candidate trainer with the fewest active bound models
    /// (breaking ties by candidate order, which is rendezvous rank descending),
    /// records an in-process claim for `model`, and returns `(chosen_idx,
    /// token)`.
    fn select(
        &mut self, model: ModelId, generation: Generation, candidates: &[WorkerId],
        mut active: HashMap<ModelId, BoundTrainer>,
    ) -> (usize, u64) {
        assert!(
            !candidates.is_empty(),
            "trainer placement requires at least one candidate"
        );
        for (&claimed_model, entry) in &self.active {
            // Prefer the local claim when Postgres has not recorded this model
            // yet, or still holds this or an older generation (for example
            // while a failover Bind is in flight). A strictly newer generation
            // in Postgres came from another server that fenced our actor, so
            // Postgres wins.
            let fenced = active
                .get(&claimed_model)
                .is_some_and(|recorded| recorded.generation > entry.generation);
            if !fenced {
                active.insert(
                    claimed_model,
                    BoundTrainer {
                        worker: entry.worker,
                        generation: entry.generation,
                    },
                );
            }
        }
        // Exclude the model being placed so failover never counts its own
        // previous binding against a candidate.
        active.remove(&model);

        let mut counts: HashMap<WorkerId, usize> = HashMap::new();
        for bound in active.into_values() {
            *counts.entry(bound.worker).or_insert(0) += 1;
        }
        let chosen_idx = candidates
            .iter()
            .enumerate()
            .min_by_key(|&(idx, id)| (counts.get(id).copied().unwrap_or(0), idx))
            .expect("candidates is non-empty")
            .0;
        let token = self.claim(model, generation, candidates[chosen_idx]);
        (chosen_idx, token)
    }

    fn release(&mut self, model: ModelId, token: u64) {
        if self
            .active
            .get(&model)
            .is_some_and(|entry| entry.token == token)
        {
            self.active.remove(&model);
        }
    }
}

/// Holds a model actor's in-process trainer placement credit in [`Workers`]
/// until the model switches trainers or its actor ends or drops.
pub(crate) struct TrainerClaim {
    model: ModelId,
    worker: WorkerId,
    token: u64,
    claims: Arc<Mutex<TrainerClaims>>,
}

impl TrainerClaim {
    pub(crate) fn worker(&self) -> WorkerId {
        self.worker
    }
}

impl Drop for TrainerClaim {
    fn drop(&mut self) {
        self.claims.lock().release(self.model, self.token);
    }
}

pub(crate) struct Live {
    pub(crate) id: WorkerId,
    /// Each call continues the caller's trace on the worker.
    pub(crate) client: WorkerServiceClient<InterceptedService<Channel, Propagate>>,
    pub(crate) max_engine_calls: std::num::NonZeroU32,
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
    pub fn new(view: View, rpc_timeout: Duration) -> Self {
        Self {
            view,
            rpc_timeout,
            channels: Arc::new(Mutex::new(HashMap::new())),
            trainer_claims: Arc::new(Mutex::new(TrainerClaims::default())),
        }
    }

    /// Per-RPC timeout on worker channels; overridden in chaos tests so timeout
    /// handling can be verified without waiting for the configured timeout.
    fn rpc_timeout(&self) -> Duration {
        fail::fail_point!("worker_rpc_timeout_ms", |arg| {
            arg.and_then(|value| value.parse().ok())
                .map_or(self.rpc_timeout, Duration::from_millis)
        });
        self.rpc_timeout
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
                        .timeout(self.rpc_timeout())
                        .connect_lazy();
                    channels.insert(worker.addr, channel.clone());
                    channel
                };
                Some(Live {
                    id: worker.id,
                    client: WorkerServiceClient::with_interceptor(channel, Propagate)
                        .max_decoding_message_size(metrl_proto::MAX_MESSAGE_BYTES)
                        .max_encoding_message_size(metrl_proto::MAX_MESSAGE_BYTES),
                    max_engine_calls: worker.max_engine_calls,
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

    /// Workers serving `base` at `revision` for `role`, ordered by rendezvous
    /// rank descending for `affinity`. Every server ranks alike without
    /// coordinating, and when a worker joins or leaves the relative order of
    /// the rest stays unchanged.
    pub(crate) fn rank(
        &self, base: &str, revision: &str, role: Role, affinity: &[u8],
    ) -> Vec<Live> {
        use sha2::Digest;
        let mut ranked: Vec<([u8; 32], Live)> = self
            .live()
            .into_iter()
            .filter(|live| {
                live.bases.iter().any(|known| {
                    known.name == base && known.revision == revision && known.roles.contains(&role)
                })
            })
            .map(|live| {
                let score = <[u8; 32]>::from(
                    sha2::Sha256::new()
                        .chain_update(affinity)
                        .chain_update(live.id.0.as_bytes())
                        .finalize(),
                );
                (score, live)
            })
            .collect();
        ranked.sort_by(|(a_score, a_live), (b_score, b_live)| {
            b_score
                .cmp(a_score)
                .then_with(|| b_live.id.0.cmp(&a_live.id.0))
        });
        ranked.into_iter().map(|(_, live)| live).collect()
    }

    /// Records an existing trainer binding (such as one inherited on lease
    /// acquisition) so [`Self::pick_trainer`] stays aligned with the actor's
    /// binding lifecycle.
    pub(crate) fn claim_trainer(
        &self, model: ModelId, generation: Generation, worker: WorkerId,
    ) -> TrainerClaim {
        let token = self.trainer_claims.lock().claim(model, generation, worker);
        TrainerClaim {
            model,
            worker,
            token,
            claims: Arc::clone(&self.trainer_claims),
        }
    }

    /// Picks the live trainer serving `base` at `revision` with the fewest
    /// active bound models, breaking ties by rendezvous rank for `model`.
    /// Merges cluster-wide `active` bindings from Postgres with in-process
    /// claims held by other actors on this server, and returns a
    /// [`TrainerClaim`] that keeps `model`'s placement visible to concurrent
    /// picks until the binding drops or moves.
    pub(crate) fn pick_trainer(
        &self, model: ModelId, generation: Generation, base: &str, revision: &str,
        active: HashMap<ModelId, BoundTrainer>,
    ) -> Result<(Live, TrainerClaim), Report<ServerError>> {
        let mut candidates = self.rank(base, revision, Role::Trainer, model.to_string().as_bytes());
        if candidates.is_empty() {
            return Err(
                Report::new(ServerError::unavailable("no worker serves the base")).attach(format!(
                    "base {base} revision {revision}, role {:?}",
                    Role::Trainer
                )),
            );
        }
        let ids: Vec<WorkerId> = candidates.iter().map(|live| live.id).collect();
        let (chosen_idx, token) = self
            .trainer_claims
            .lock()
            .select(model, generation, &ids, active);
        let chosen = candidates.swap_remove(chosen_idx);
        let claim = TrainerClaim {
            model,
            worker: chosen.id,
            token,
            claims: Arc::clone(&self.trainer_claims),
        };
        Ok((chosen, claim))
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
        let max_engine_calls = std::num::NonZeroU32::new(described.max_engine_calls)
            .filter(|calls| i32::try_from(calls.get()).is_ok())
            .ok_or_else(|| {
                Report::new(ServerError::invalid(
                    "worker max_engine_calls must be a positive 32-bit signed integer",
                ))
                .attach(format!("addr {}", request.addr))
            })?;
        let bases = described
            .bases
            .into_iter()
            .map(base)
            .collect::<Result<Vec<_>, _>>()?;
        let conflicts = self
            .store
            .register_worker(id, &request.addr, &bases, max_engine_calls, WORKER_TTL)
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
                num_experts: module.num_experts,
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

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::sync::Arc;

    use metrl_meta::BoundTrainer;
    use metrl_types::{Generation, ModelId, SessionId, WorkerId};
    use parking_lot::Mutex;
    use uuid::Uuid;

    use super::{TrainerClaim, TrainerClaims};

    fn model(index: u64) -> ModelId {
        ModelId {
            session: SessionId(Uuid::from_u128(1)),
            index,
        }
    }

    fn worker(id: u128) -> WorkerId {
        WorkerId(Uuid::from_u128(id))
    }

    fn pick(
        claims: &Arc<Mutex<TrainerClaims>>, model: ModelId, generation: u64,
        candidates: &[WorkerId], active: HashMap<ModelId, BoundTrainer>,
    ) -> TrainerClaim {
        let (idx, token) = claims
            .lock()
            .select(model, Generation(generation), candidates, active);
        TrainerClaim {
            model,
            worker: candidates[idx],
            token,
            claims: Arc::clone(claims),
        }
    }

    // Catches trainer selection breaking ties out of rendezvous order,
    // double-counting models present in both Postgres and local claims,
    // counting a failing-over model against itself, or misordering local
    // failover claims against newer Postgres generations.
    #[test]
    fn least_loaded_placement_merges_db_and_claims_with_rendezvous_tiebreak() {
        let claims = Arc::new(Mutex::new(TrainerClaims::default()));
        let w = [worker(10), worker(20), worker(30), worker(40)];

        // Four concurrent models all start before Postgres records any
        // worker_id; even with identical candidate order, each gets its own
        // idle trainer in rendezvous order.
        let c0 = pick(&claims, model(0), 1, &w, HashMap::new());
        let c1 = pick(&claims, model(1), 1, &w, HashMap::new());
        let c2 = pick(&claims, model(2), 1, &w, HashMap::new());
        let c3 = pick(&claims, model(3), 1, &w, HashMap::new());
        assert_eq!(
            [c0.worker(), c1.worker(), c2.worker(), c3.worker()],
            [w[0], w[1], w[2], w[3]],
            "four concurrent picks must spread across all four trainers in candidate order"
        );

        // Once model(0) and model(1) also appear in Postgres, deduplication by
        // ModelId keeps every worker at load 1 rather than double-counting
        // w[0]/w[1], so model(4) picks its own rank-1 candidate (w[2] here).
        let db = HashMap::from([
            (
                model(0),
                BoundTrainer {
                    worker: w[0],
                    generation: Generation(1),
                },
            ),
            (
                model(1),
                BoundTrainer {
                    worker: w[1],
                    generation: Generation(1),
                },
            ),
        ]);
        let m4_order = [w[2], w[3], w[0], w[1]];
        let c4 = pick(&claims, model(4), 1, &m4_order, db.clone());
        assert_eq!(
            c4.worker(),
            w[2],
            "deduplicated equal loads must break ties by candidate rendezvous order"
        );

        // Ending model(1) drops its claim and removes it from Postgres; the
        // next model fills w[1] (load 0) even though w[0] ranks first for it.
        drop(c1);
        let mut db_after_end = db;
        db_after_end.remove(&model(1));
        let c5 = pick(&claims, model(5), 1, &w, db_after_end);
        assert_eq!(
            c5.worker(),
            w[1],
            "next model must fill the vacated trainer before any busy trainer"
        );

        // Same-generation failover: model(0) moves from dead w[0] to w[1]
        // locally while Postgres still has (model(0), w[0], gen=1). A
        // concurrent pick for model(6) sees model(0) on w[1] (not dead w[0]),
        // and model(0) itself is excluded when picking its replacement.
        let failover_db = HashMap::from([
            (
                model(0),
                BoundTrainer {
                    worker: w[0],
                    generation: Generation(1),
                },
            ),
            (
                model(2),
                BoundTrainer {
                    worker: w[2],
                    generation: Generation(1),
                },
            ),
        ]);
        let survivors = [w[1], w[2], w[3]];
        drop(c3);
        drop(c4);
        drop(c5);
        // Active now: model(0) being replaced (excluded), model(2) on w[2].
        // Free survivors are w[1] and w[3]; w[1] ranks first.
        let c0_new = pick(&claims, model(0), 1, &survivors, failover_db.clone());
        assert_eq!(
            c0_new.worker(),
            w[1],
            "failover picks the least-loaded surviving trainer"
        );
        // Next pick while failover_db still names old w[0] at gen=1 must honor
        // local gen=1 claim on w[1] and pick idle w[3].
        let c6 = pick(&claims, model(6), 1, &survivors, failover_db);
        assert_eq!(
            c6.worker(),
            w[3],
            "local same-generation failover claim must override stale Postgres row"
        );

        // Strictly newer generation in Postgres (from a fencing peer server)
        // must override a stale local claim on model(0).
        let fenced_db = HashMap::from([
            (
                model(0),
                BoundTrainer {
                    worker: w[3],
                    generation: Generation(2),
                },
            ),
            (
                model(2),
                BoundTrainer {
                    worker: w[2],
                    generation: Generation(1),
                },
            ),
        ]);
        drop(c6);
        let c7 = pick(&claims, model(7), 1, &survivors, fenced_db);
        assert_eq!(
            c7.worker(),
            w[1],
            "strictly newer Postgres generation must override fenced local claim"
        );

        drop((c0, c0_new, c2, c7));
    }

    // Catches an older TrainerClaim dropping (or an aborted older generation
    // racing to claim/select after a newer generation already claimed the same
    // model) and overwriting or erasing the newer generation's claim.
    #[test]
    fn stale_claim_drop_preserves_newer_claim_for_same_model() {
        let claims = Arc::new(Mutex::new(TrainerClaims::default()));
        let w = [worker(10), worker(20)];

        let old_claim = pick(&claims, model(0), 1, &w, HashMap::new());
        assert_eq!(old_claim.worker(), w[0]);

        // Reassign model(0) to w[1] in gen=2 while old_claim (gen=1) is still
        // alive.
        let new_claim = pick(&claims, model(0), 2, &[w[1]], HashMap::new());
        assert_eq!(new_claim.worker(), w[1]);

        // Dropping old_claim must NOT clear model(0)'s claim on w[1].
        drop(old_claim);
        let other = pick(&claims, model(1), 1, &[w[1], w[0]], HashMap::new());
        assert_eq!(
            other.worker(),
            w[0],
            "dropping a superseded claim must not release the newer claim on w[1]"
        );

        // An aborted gen=1 actor racing into `claim` or `select` after gen=2
        // already holds `model(0)` on w[1] must neither overwrite gen=2 nor
        // delete it when the stale guard drops.
        let stale_inherited = TrainerClaim {
            model: model(0),
            worker: w[0],
            token: claims.lock().claim(model(0), Generation(1), w[0]),
            claims: Arc::clone(&claims),
        };
        let stale_picked = pick(&claims, model(0), 1, &[w[0]], HashMap::new());
        drop((stale_inherited, stale_picked));

        drop(other);
        let next = pick(&claims, model(2), 1, &[w[1], w[0]], HashMap::new());
        assert_eq!(
            next.worker(),
            w[0],
            "late gen=1 claim/drop must leave gen=2's claim on w[1] intact"
        );

        drop((new_claim, next));
        assert!(
            claims.lock().active.is_empty(),
            "all claims must be released once every guard drops"
        );
    }
}
