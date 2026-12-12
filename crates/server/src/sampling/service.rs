use std::time::{Duration, Instant};

use error_stack::{Report, ResultExt};
use metrl_error::ErrorKind;
use metrl_meta::{Checkpoint, SampledCheckpoint, Sampler, Store, View};
use metrl_proto::peer::peer_service_server::PeerServiceServer;
use metrl_proto::worker::{self, SampleRequest};
use metrl_telemetry::metric;
use metrl_types::{
    Base, CheckpointKind, ErrorCategory, KeyHash, OrgId, RequestId, Role, SamplerId, SessionId,
};
use tokio_util::sync::CancellationToken;
use uuid::Uuid;

use super::held::{Admitted, Held, SampleResult};
use super::peer::{self, Peers, Service};
use crate::error::DATABASE;
use crate::registry::Live;
use crate::{ServerError, Sessions, Workers, checkpoint};

/// Sampling sessions on live sessions one org may hold. One session can
/// create any number, so the session limit alone does not bound them.
const MAX_SAMPLERS_PER_ORG: u32 = 1024;

/// What a sampling session samples.
struct Target {
    base: String,
    revision: String,
    /// `None` for the bare base.
    adapter: Option<Adapter>,
}

/// A saved adapter a sampling session applies.
struct Adapter {
    /// The checkpoint that holds it, so samples of one adapter go to the
    /// worker that has it loaded.
    checkpoint: RequestId,
    /// Object prefix of its files.
    prefix: String,
    /// The `tinker://` path of a named save.
    path: Option<String>,
}

impl Target {
    fn of_checkpoint(checkpoint: Checkpoint) -> Self {
        let path = checkpoint
            .name
            .map(|name| checkpoint::format(checkpoint.model, checkpoint.kind, &name));
        Self {
            base: checkpoint.base,
            revision: checkpoint.base_revision,
            adapter: Some(Adapter {
                checkpoint: checkpoint.id,
                prefix: checkpoint.prefix,
                path,
            }),
        }
    }

    fn of_sampler(sampler: Sampler) -> Self {
        Self {
            base: sampler.base,
            revision: sampler.base_revision,
            adapter: sampler.checkpoint.map(|checkpoint| {
                Adapter {
                    checkpoint: checkpoint.id,
                    path: Some(checkpoint::format(
                        checkpoint.model,
                        CheckpointKind::Sampler,
                        &checkpoint.name,
                    )),
                    prefix: checkpoint.prefix,
                }
            }),
        }
    }
}

/// Tinker's record of a sampler, as `GET /samplers/{id}` answers.
pub struct SamplerRecord {
    pub base: String,
    /// The `tinker://` path of the named save it samples.
    pub model_path: Option<String>,
}

fn request_hash(request: &SampleRequest) -> [u8; 32] {
    use prost::Message;
    use sha2::Digest;
    sha2::Sha256::digest(request.encode_to_vec()).into()
}

/// Answers other servers for the samples `sampling` holds, and ends their
/// waits once `shutdown` starts, so the gRPC drain does not wait on them.
pub fn peer_service(sampling: Sampling, shutdown: CancellationToken) -> PeerServiceServer<Service> {
    peer::service(sampling.held, shutdown)
}

#[derive(Clone)]
pub struct Sampling {
    view: View,
    workers: Workers,
    store: Store,
    sessions: Sessions,
    peers: Peers,
    held: Held,
}

impl Sampling {
    pub fn new(view: View, workers: Workers, store: Store, sessions: Sessions, tag: u32) -> Self {
        Self {
            peers: Peers::new(view.clone()),
            held: Held::new(tag),
            view,
            workers,
            store,
            sessions,
        }
    }

    /// Drops expired samples and publishes the held-samples gauges. Run on a
    /// timer, so a scrape sees samples finish and expire while none is taken.
    pub(crate) fn observe(&self) {
        self.held.observe();
    }

    pub fn bases(&self) -> Vec<Base> {
        self.workers.bases()
    }

    /// Fails while the control state may be missing revocations.
    pub fn ensure_fresh(&self) -> Result<(), Report<ServerError>> {
        self.view
            .ensure_fresh()
            .change_context_lazy(|| ServerError::unavailable("control state is stale"))
    }

    pub fn authenticate(&self, key: &str) -> Result<OrgId, Report<ServerError>> {
        self.ensure_fresh()?;
        self.view
            .org(&KeyHash::of(key))
            .ok_or_else(|| Report::new(ServerError::unauthorized()))
    }

    pub async fn create_sampler(
        &self, org: &OrgId, session: SessionId, seq: u64, base: &str,
    ) -> Result<SamplerId, Report<ServerError>> {
        let new = self.workers.base(base, Role::Sampler).map(|known| {
            Sampler {
                id: SamplerId(Uuid::now_v7()),
                org: org.clone(),
                session,
                seq,
                base: known.name,
                base_revision: known.revision,
                checkpoint: None,
            }
        });
        // A retry returns the existing sampler even if its worker has left
        // since.
        let sampler = self.created(org, session, seq, new).await?.ok_or_else(|| {
            Report::new(ServerError::invalid(
                "base model is not served by a registered worker",
            ))
        })?;
        if sampler.base != base || sampler.checkpoint.is_some() {
            return Err(Report::new(ServerError::invalid(
                "sampling session retry changed the model",
            )));
        }
        Ok(sampler.id)
    }

    /// A sampling session on the checkpoint a named save answered with as
    /// `path`.
    pub async fn create_checkpoint_sampler(
        &self, org: &OrgId, session: SessionId, seq: u64, path: &str,
    ) -> Result<SamplerId, Report<ServerError>> {
        let path = checkpoint::parse(path)
            .filter(|path| path.kind == CheckpointKind::Sampler)
            .ok_or_else(|| {
                Report::new(ServerError::invalid(
                    "model_path must be tinker://<model_id>/sampler_weights/<name>",
                ))
            })?;
        let checkpoint = checkpoint::by_path(&self.view, &self.store, org, &path).await?;
        let new = checkpoint.map(|checkpoint| {
            Sampler {
                id: SamplerId(Uuid::now_v7()),
                org: org.clone(),
                session,
                seq,
                base: checkpoint.base,
                base_revision: checkpoint.base_revision,
                checkpoint: Some(SampledCheckpoint {
                    id: checkpoint.id,
                    model: path.model,
                    name: path.name.to_owned(),
                    prefix: checkpoint.prefix,
                }),
            }
        });
        let sampler = self
            .created(org, session, seq, new)
            .await?
            .ok_or_else(|| Report::new(ServerError::not_found()))?;
        // By path: the checkpoint the session holds may have been deleted or
        // replaced by name since, and the session still samples it.
        let unchanged = sampler
            .checkpoint
            .is_some_and(|held| (held.model, held.name.as_str()) == (path.model, path.name));
        if !unchanged {
            return Err(Report::new(ServerError::invalid(
                "sampling session retry changed the model",
            )));
        }
        Ok(sampler.id)
    }

    /// The sampling session the session created at `seq`: the one an earlier
    /// call created, else `new`. `None` when there is neither.
    async fn created(
        &self, org: &OrgId, session: SessionId, seq: u64, new: Option<Sampler>,
    ) -> Result<Option<Sampler>, Report<ServerError>> {
        // Seqs are stored as bigint.
        if i64::try_from(seq).is_err() {
            return Err(Report::new(ServerError::invalid(
                "sampling_session_seq_id must be below 2^63",
            )));
        }
        let attach = || format!("session {}, seq {seq}", session.0);
        // Checked before the heartbeat, so a retry of a created sampling
        // session still returns it once the session ended, as `create_model`
        // does.
        if let Some(existing) = self
            .store
            .sampler_at(org, session, seq)
            .await
            .change_context(DATABASE)
            .attach_with(attach)?
        {
            return Ok(Some(existing));
        }
        self.sessions.heartbeat(org, session).await?;
        // The session may have ended since, on another server.
        let live = match &new {
            Some(new) => {
                Some(
                    self.store
                        .create_sampler(new, MAX_SAMPLERS_PER_ORG)
                        .await
                        .change_context(DATABASE)
                        .attach_with(attach)?,
                )
            }
            None => None,
        };
        let sampler = self
            .store
            .sampler_at(org, session, seq)
            .await
            .change_context(DATABASE)
            .attach_with(attach)?;
        match (sampler, live) {
            (None, Some(false)) => Err(Report::new(ServerError::session_ended()).attach(attach())),
            // The org holds its limit.
            (None, Some(true)) => {
                metrics::counter!(metric::ADMISSION_REJECTED_TOTAL, "kind" => "max_samplers")
                    .increment(1);
                Err(Report::new(ServerError::capacity(
                    "the org holds its limit of sampling sessions",
                )))
            }
            (sampler, _) => Ok(sampler),
        }
    }

    /// What the sampling session `sampler` samples.
    async fn target(&self, org: &OrgId, sampler: SamplerId) -> Result<Target, Report<ServerError>> {
        // An unnamed save answers with its checkpoint's id as the sampling
        // session; RL loops sample one each step, so the view answers first.
        let unnamed = RequestId(sampler.0);
        let saved = |checkpoint: &Checkpoint| checkpoint.kind == CheckpointKind::Sampler;
        if let Some(checkpoint) = self.view.checkpoint(org, unnamed).filter(saved) {
            return Ok(Target::of_checkpoint(self.newest(org, checkpoint)));
        }
        let created = self
            .store
            .sampler(org, sampler)
            .await
            .change_context(DATABASE)
            .attach_with(|| format!("sampler {}", sampler.0))?;
        if let Some(created) = created {
            return Ok(Target::of_sampler(created));
        }
        checkpoint::by_id(&self.view, &self.store, org, unnamed)
            .await?
            .filter(saved)
            .map(|checkpoint| Target::of_checkpoint(self.newest(org, checkpoint)))
            .ok_or_else(|| Report::new(ServerError::not_found()))
    }

    /// The weights an unnamed save's sampling session samples now: an
    /// inflight save's own, or a later inflight save of its model that this
    /// server's view holds. A view behind another server's only delays the
    /// move, so a session never samples weights older than its own.
    fn newest(&self, org: &OrgId, checkpoint: Checkpoint) -> Checkpoint {
        if !checkpoint.inflight {
            return checkpoint;
        }
        self.view
            .newest_inflight(org, checkpoint.model)
            .filter(|newest| newest.seq > checkpoint.seq)
            .unwrap_or(checkpoint)
    }

    /// The SDK reads it to learn the base of a sampler it created from a path
    /// or an unnamed save.
    pub async fn sampler(
        &self, org: &OrgId, sampler: SamplerId,
    ) -> Result<SamplerRecord, Report<ServerError>> {
        let target = self.target(org, sampler).await?;
        Ok(SamplerRecord {
            base: target.base,
            model_path: target.adapter.and_then(|adapter| adapter.path),
        })
    }

    /// Fails a sample whose prompt and `max_tokens` exceed the base's
    /// `max_context_length`, which every worker serving it shares.
    fn check_context(
        &self, base: &str, request: &SampleRequest,
    ) -> Result<(), Report<ServerError>> {
        let limit = self
            .workers
            .bases()
            .into_iter()
            .find(|known| known.name == base)
            .map(|known| known.max_context_length as usize);
        let length = request.prompt.len() + request.max_tokens as usize;
        match limit {
            Some(limit) if length > limit => {
                Err(Report::new(ServerError::invalid(
                    "the prompt and max_tokens exceed the base's max_context_length",
                ))
                .attach(format!("{length} tokens, max_context_length {limit}")))
            }
            _ => Ok(()),
        }
    }

    pub async fn sample(
        &self, org: &OrgId, sampler: SamplerId, seq: u64, mut request: SampleRequest,
    ) -> Result<RequestId, Report<ServerError>> {
        use tracing::Instrument;
        let Target {
            base,
            revision,
            adapter,
        } = self.target(org, sampler).await?;
        let fits = self.check_context(&base, &request);
        request.model_id = sampler.0.to_string();
        request.base_model = base.clone();
        let digest = request_hash(&request);
        let quotas = self.view.quotas(org);
        // Each live server runs its share of the org's samples at once.
        let share = quotas
            .max_sampling_inflight
            .map(|max| (max as usize).div_ceil(self.view.live_servers().max(1)));
        let (id, finish) = match self.held.admit(org, sampler, seq, digest, fits, share)? {
            Admitted::Existing(id) => return Ok(id),
            Admitted::Accepted { id, finish } => (id, finish),
        };
        // Left out of the retry check above: an inflight session's adapter
        // moves with each inflight save, and the weight may change.
        request.adapter = adapter
            .as_ref()
            .map_or_default(|adapter| adapter.prefix.clone());
        request.tenant = Some(worker::Tenant {
            org_id: org.0.clone(),
            weight: quotas.weight,
        });
        // Samples of one adapter go to the worker that has it loaded; those
        // of a bare base stay with their session's worker.
        let affinity = adapter.map_or(sampler.0, |adapter| adapter.checkpoint.0);
        let worker = self
            .workers
            .pick(&base, &revision, Role::Sampler, affinity.as_bytes());
        let started = Instant::now();
        // Runs on after the request is answered, so it follows the request's
        // trace without holding the request's span open.
        let span = tracing::info_span!(parent: None, "sample", request_id = %id.0);
        metrl_telemetry::trace::follow(&span, &metrl_telemetry::trace::current());
        tokio::spawn(
            async move {
                let result = run(worker, request).await;
                let status = match &result {
                    SampleResult::Complete(_) => "complete",
                    SampleResult::Failed { .. } | SampleResult::Pending => "failed",
                };
                metrics::histogram!(metric::SAMPLE_DURATION_SECONDS, "status" => status)
                    .record(started.elapsed());
                finish.send_replace(result);
            }
            .instrument(span),
        );
        Ok(id)
    }

    /// The sample's result once it finishes or `wait` passes, whichever is
    /// first: from this server's memory, or from the server whose tag the id
    /// carries. A sample whose server is gone is gone too (410), and the SDK
    /// resubmits it.
    pub async fn retrieve(
        &self, org: &OrgId, id: RequestId, wait: Duration,
    ) -> Result<SampleResult, Report<ServerError>> {
        match id.sample_tag() {
            None => Err(Report::new(ServerError::not_found())),
            Some(tag) if tag == self.held.tag() => self.held.local(org, id, wait).await,
            Some(tag) => {
                // A holder that joined after this view last caught up has
                // its row in Postgres already.
                let holder = match self.view.server_by_tag(tag) {
                    Some(holder) => Some(holder),
                    None => {
                        self.store
                            .server_by_tag(tag)
                            .await
                            .change_context(DATABASE)
                            .attach_with(|| format!("server tag {tag}"))?
                    }
                };
                // A holder that is gone answers no org, so 410 tells no org
                // whether another one's sample existed.
                let Some(holder) = holder else {
                    metrics::counter!(metric::PEER_READS_TOTAL, "status" => "gone").increment(1);
                    return Err(Report::new(ServerError::gone()));
                };
                let result = self.peers.sample_result(&holder, org, id, wait).await;
                let status = match &result {
                    Ok(_) => "ok",
                    Err(report) => {
                        match report.current_context().kind {
                            ErrorKind::NotFound => "not_found",
                            ErrorKind::Gone => "gone",
                            _ => "error",
                        }
                    }
                };
                metrics::counter!(metric::PEER_READS_TOTAL, "status" => status).increment(1);
                result
            }
        }
    }
}

/// Runs the sample on `worker`. Only the engine's own rejections reach the
/// user; other failures are logged here.
async fn run(
    worker: Result<Live, Report<ServerError>>, mut request: SampleRequest,
) -> SampleResult {
    let sampled = match worker {
        Ok(mut worker) => {
            // A different process may listen at the address by now; it
            // rejects a request addressed to another worker.
            request.worker_id = worker.id.0.to_string();
            worker.client.sample(request).await
        }
        Err(report) => Err(tonic::Status::unavailable(format!("{report:?}"))),
    };
    match sampled {
        Ok(response) => SampleResult::Complete(response.into_inner()),
        Err(status) if status.code() == tonic::Code::InvalidArgument => {
            SampleResult::Failed {
                category: ErrorCategory::User,
                message: status.message().to_owned(),
            }
        }
        Err(status) => {
            tracing::error!(%status, "sample failed");
            SampleResult::Failed {
                category: ErrorCategory::Server,
                message: "worker sampling failed".to_owned(),
            }
        }
    }
}
