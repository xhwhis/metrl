use std::collections::{HashMap, HashSet};
use std::time::{Duration, Instant};

use error_stack::{Report, ResultExt};
use metrl_error::ErrorKind;
use metrl_meta::{Checkpoint, SampledCheckpoint, Sampler, Server, Store, View};
use metrl_proto::worker::{self, SampleRequest};
use metrl_telemetry::metric;
use metrl_types::{
    Base, CheckpointKind, ErrorCategory, KeyHash, OrgId, RequestId, Role, SamplerId, ServerId,
    SessionId,
};
use tokio_util::sync::CancellationToken;
use uuid::Uuid;

use super::futures::{
    DropScope, FuturesBatch, HydrateInput, ListScope, PollStep, Queues, SampleEvent,
};
use super::held::{
    Admitted, CancelOutcome, ExpiredBackup, FuturesTarget, Held, HeldOutcome, PendingGuard,
    Placement, SampleResult, SamplerCandidate, TargetSample, TargetSampleState,
};
use super::peer::{ListedTarget, MAX_WAIT, Peers};
use crate::error::DATABASE;
use crate::registry::Live;
use crate::{ServerError, Sessions, Workers, checkpoint};

/// Sampling sessions on live sessions one org may hold. One session can
/// create any number, so the session limit alone does not bound them.
const MAX_SAMPLERS_PER_ORG: u32 = 1024;

/// Tinker's block size separating cloned sampling clients' sequence ids:
/// `cloned_sampler_id = seq_id / CLONE_SEQ_STRIDE`.
const CLONE_SEQ_STRIDE: u64 = 1_000_000_000;

/// Interval between holder liveness probes while `retrieve_futures` waits on
/// samples held by remote servers.
const PROBE_INTERVAL: Duration = Duration::from_secs(1);

/// Number of remote peers to replicate `Started` notifications to (plus the
/// holder itself = RF 3), so two concurrent server kills never lose track of an
/// in-flight sample.
const STARTED_REPLICAS: usize = 2;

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

/// Parameters for one `POST /api/v1/retrieve_futures` poll.
pub struct FuturesPoll {
    pub sampler: SamplerId,
    pub clone_id: u64,
    pub prev_cursor: u64,
    pub wait: Duration,
    pub retrieved: Vec<RequestId>,
}

struct RunningSample {
    id: RequestId,
    target: FuturesTarget,
    worker: Result<Live, Report<ServerError>>,
    request: SampleRequest,
    cancel: CancellationToken,
    finish: PendingGuard,
    started: Instant,
    started_tx: tokio::sync::oneshot::Sender<()>,
}

/// Maximum sample-side top-k logprob cells (`num_samples * max_tokens *
/// topk_sample_logprobs`) allowed in one request.
const MAX_SAMPLE_CELLS: usize = 1_000_000;

/// Resolves omitted `max_tokens` to the remaining context room of the base and
/// checks that `prompt + max_tokens` and `num_samples * max_tokens *
/// topk_sample_logprobs` fit their limits.
fn resolve_bounds(
    request: &mut SampleRequest, requested: Option<u32>, limit: Option<usize>,
) -> Result<(), Report<ServerError>> {
    let resolved = match (requested, limit) {
        (Some(max_tokens), Some(limit)) => {
            let length = request.prompt.len().saturating_add(max_tokens as usize);
            if length > limit {
                return Err(Report::new(ServerError::invalid(
                    "the prompt and max_tokens exceed the base's max_context_length",
                ))
                .attach(format!("{length} tokens, max_context_length {limit}")));
            }
            Some(max_tokens)
        }
        (Some(max_tokens), None) => Some(max_tokens),
        (None, Some(limit)) => {
            let Some(remaining) = limit.checked_sub(request.prompt.len()).filter(|&n| n > 0) else {
                return Err(Report::new(ServerError::invalid(
                    "the prompt leaves no room within the base's max_context_length",
                ))
                .attach(format!(
                    "{} prompt tokens, max_context_length {limit}",
                    request.prompt.len()
                )));
            };
            Some(u32::try_from(remaining).unwrap_or(u32::MAX))
        }
        // No worker serves the base, so `run` fails the sample as unavailable
        // without sending `request` to any engine.
        (None, None) => None,
    };
    if let Some(max_tokens) = resolved {
        if (request.num_samples as usize)
            .saturating_mul(max_tokens as usize)
            .saturating_mul(request.topk_sample_logprobs as usize)
            > MAX_SAMPLE_CELLS
        {
            return Err(Report::new(ServerError::invalid(
                "top-k or prompt_alt_tokens_k exceeds sampling limits",
            )));
        }
        request.max_tokens = max_tokens;
    }
    Ok(())
}

fn request_hash(request: &SampleRequest) -> [u8; 32] {
    use prost::Message;
    use sha2::Digest;
    sha2::Sha256::digest(request.encode_to_vec()).into()
}

#[derive(Clone)]
pub struct Sampling {
    server: ServerId,
    view: View,
    workers: Workers,
    store: Store,
    sessions: Sessions,
    peers: Peers,
    held: Held,
    queues: Queues,
}

impl Sampling {
    pub fn new(
        server: ServerId, view: View, workers: Workers, store: Store, sessions: Sessions, tag: u32,
    ) -> Self {
        Self {
            server,
            peers: Peers::new(view.clone()),
            held: Held::new(tag),
            queues: Queues::new(tag),
            view,
            workers,
            store,
            sessions,
        }
    }

    /// Drops expired samples and idle completion queues, publishes the
    /// held-samples gauges, and batch-clears replicated backup `in_flight`
    /// entries for samples that expired without being dropped by
    /// `retrieve_futures` (such as `retrieve_future`-only or cancelled
    /// samples). Run on a timer, so a scrape sees samples finish and expire
    /// while none is taken.
    pub(crate) async fn observe(&self) {
        let expired = self.held.observe();
        self.queues.expire();
        if !expired.is_empty() {
            self.drop_expired_backups(expired).await;
        }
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

    /// Allocates a unique `client_counter >= 1` for a cloned sampling client
    /// joining a live `sampler` (404 when unknown or another org's, 410 when
    /// its session ended).
    pub async fn join_sampler(
        &self, org: &OrgId, sampler: SamplerId,
    ) -> Result<u64, Report<ServerError>> {
        self.store
            .join_sampler(org, sampler)
            .await
            .change_context(DATABASE)
            .attach_with(|| format!("sampler {}", sampler.0))?
            .ok_or_else(|| Report::new(ServerError::not_found()))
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

    /// Context window of `base`, preferring a ranked sampler candidate before
    /// falling back to any registered worker for `base`.
    fn context_limit(&self, candidates: &[Live], base: &str) -> Option<usize> {
        candidates
            .first()
            .and_then(|live| live.max_context_length(base))
            .or_else(|| {
                self.workers
                    .bases()
                    .into_iter()
                    .find(|known| known.name == base)
                    .map(|known| known.max_context_length as usize)
            })
    }

    pub async fn sample(
        &self, org: &OrgId, sampler: SamplerId, seq: u64, mut request: SampleRequest,
        max_tokens: Option<u32>,
    ) -> Result<RequestId, Report<ServerError>> {
        use tracing::Instrument;
        let Target {
            base,
            revision,
            adapter,
        } = self.target(org, sampler).await?;
        request.model_id = sampler.0.to_string();
        request.base_model = base.clone();
        // Explicit `max_tokens` is always >= 1, so 0 uniquely hashes an
        // omitted `max_tokens` regardless of worker availability.
        request.max_tokens = max_tokens.unwrap_or(0);
        let digest = request_hash(&request);
        let quotas = self.view.quotas(org);
        let live_servers = self.view.live_servers().max(1);
        // Each live server runs its share of the org's samples at once.
        let share = quotas
            .max_sampling_inflight
            .map(|max| (max as usize).div_ceil(live_servers));
        // Samples of one adapter prefer the worker that ranks first for its
        // checkpoint (or session on a bare base), spilling to lower-ranked
        // replicas in rendezvous order when hot.
        let affinity = adapter
            .as_ref()
            .map_or(sampler.0, |adapter| adapter.checkpoint.0);
        let mut candidates =
            self.workers
                .rank(&base, &revision, Role::Sampler, affinity.as_bytes());
        let fits = resolve_bounds(
            &mut request,
            max_tokens,
            self.context_limit(&candidates, &base),
        );
        let candidate_caps: Vec<_> = candidates
            .iter()
            .map(|live| {
                SamplerCandidate {
                    id: live.id,
                    max_engine_calls: live.max_engine_calls,
                }
            })
            .collect();
        let placement = Placement {
            affinity,
            candidates: &candidate_caps,
            live_servers,
        };
        let futures_target = FuturesTarget {
            org: org.clone(),
            sampler,
            clone_id: seq / CLONE_SEQ_STRIDE,
        };
        let (id, worker_idx, finish, cancel) =
            match self
                .held
                .admit(&futures_target, seq, digest, placement, fits, share)?
            {
                Admitted::Existing(id) => return Ok(id),
                Admitted::Accepted {
                    id,
                    worker_idx,
                    finish,
                    cancel,
                } => (id, worker_idx, finish, cancel),
            };
        let worker = worker_idx
            .map(|idx| candidates.swap_remove(idx))
            .ok_or_else(|| {
                Report::new(ServerError::unavailable("no worker serves the base")).attach(format!(
                    "base {base} revision {revision}, role {:?}",
                    Role::Sampler
                ))
            });
        // Left out of the retry check above: an inflight session's adapter
        // moves with each inflight save, the weight may change, and each
        // admission gets its own request_id.
        request.request_id = id.0.to_string();
        request.adapter = adapter
            .as_ref()
            .map_or_default(|adapter| adapter.prefix.clone());
        request.tenant = Some(worker::Tenant {
            org_id: org.0.clone(),
            weight: quotas.weight,
        });
        let (started_tx, started_rx) = tokio::sync::oneshot::channel();
        let span = tracing::info_span!(parent: None, "sample", request_id = %id.0);
        metrl_telemetry::trace::follow(&span, &metrl_telemetry::trace::current());
        let running = RunningSample {
            id,
            target: futures_target,
            worker,
            request,
            cancel,
            finish,
            started: Instant::now(),
            started_tx,
        };
        // Spawn immediately after `admit()` so an HTTP client disconnect never
        // drops `finish` without running `PendingGuard` or strands the sample.
        tokio::spawn(self.clone().execute_sample(running).instrument(span));
        tokio::time::timeout(Duration::from_secs(2), started_rx)
            .await
            .ok();
        Ok(id)
    }

    /// Runs one admitted sample on its worker while replicating `Started`
    /// concurrently and publishes its terminal outcome to `retrieve_future`
    /// and `retrieve_futures`. Joining `Started` replication with sample
    /// execution ensures `Started` never lands after terminal delivery or
    /// cleanup, while replicated backup `in_flight` entries stay live at RF 3
    /// until dropped by `retrieve_futures` or batched expiry in `observe()`.
    async fn execute_sample(self, running: RunningSample) {
        let id = running.id;
        let target = running.target;
        let started_tx = running.started_tx;
        let cancel = running.cancel;
        let worker = running.worker;
        let request = running.request;
        let (acked_backups, result) = tokio::join!(
            async {
                let acked = self.notify_started(&target, id).await;
                started_tx.send(()).ok();
                acked
            },
            async {
                let outcome = tokio::select! {
                    biased;
                    () = cancel.cancelled() => HeldOutcome::Failed {
                        category: ErrorCategory::User,
                        message: "sample cancelled".to_owned(),
                    },
                    result = run(worker, request) => result,
                };
                // A worker `CancelSample` returning `Code::Cancelled` can race
                // the local token; keep user cancellation terminal instead of
                // returning retryable 410 Gone.
                if cancel.is_cancelled() {
                    HeldOutcome::Failed {
                        category: ErrorCategory::User,
                        message: "sample cancelled".to_owned(),
                    }
                } else {
                    outcome
                }
            },
        );
        let (status, event) = match &result {
            HeldOutcome::Complete(_) => {
                (
                    "complete",
                    SampleEvent::Finished {
                        payload_size: result.bytes() as u64,
                    },
                )
            }
            HeldOutcome::Failed { .. } | HeldOutcome::Gone | HeldOutcome::Pending => {
                ("failed", SampleEvent::Failed)
            }
        };
        metrics::histogram!(metric::SAMPLE_DURATION_SECONDS, "status" => status)
            .record(running.started.elapsed());
        self.held.record_backups(id, acked_backups);
        // Publish to `retrieve_future` before waking `retrieve_futures`, so a
        // payload fetch triggered by the batch notification never sees Pending.
        running.finish.complete(result);
        let notified_server = self.notify_terminal(&target, id, event).await;
        if notified_server != self.server {
            self.queues.clear_in_flight(&target, &[id]);
        }
    }

    /// Cancels an in-flight sample by `request_id`. Idempotent if already
    /// finished or gone; `NotFound` for an unknown or cross-org live sample;
    /// `InvalidArgument` for non-sample ids.
    pub async fn cancel(&self, org: &OrgId, id: RequestId) -> Result<(), Report<ServerError>> {
        match id.sample_tag() {
            None => {
                Err(Report::new(ServerError::invalid(
                    "only sample requests can be cancelled",
                )))
            }
            Some(tag) if tag == self.held.tag() => self.local_cancel(org, id).await,
            Some(tag) => {
                let Some(holder) = self.server_by_tag(tag).await? else {
                    return Ok(());
                };
                self.peers.cancel_sample(&holder, org, id).await
            }
        }
    }

    /// The sample's result once it finishes or `wait` passes, whichever is
    /// first: from this server's memory, or from the server whose tag the id
    /// carries. A sample whose server is gone is gone too (410), and the SDK
    /// resubmits it.
    pub async fn retrieve(
        &self, org: &OrgId, id: RequestId, wait: Duration, allow_metadata_only: bool,
    ) -> Result<SampleResult, Report<ServerError>> {
        match id.sample_tag() {
            None => Err(Report::new(ServerError::not_found())),
            Some(tag) if tag == self.held.tag() => {
                self.local_sample(org, id, wait, allow_metadata_only).await
            }
            Some(tag) => {
                // A holder that is gone answers no org, so 410 tells no org
                // whether another one's sample existed.
                let Some(holder) = self.server_by_tag(tag).await? else {
                    metrics::counter!(metric::PEER_READS_TOTAL, "status" => "gone").increment(1);
                    return Err(Report::new(ServerError::gone()));
                };
                let result = self
                    .peers
                    .sample_result(&holder, org, id, wait, allow_metadata_only)
                    .await;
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

    /// Polls a sampling client's completion queue on its rendezvous home
    /// server, failing over past dead peers whose rows have not lapsed yet.
    pub async fn retrieve_futures(
        &self, org: &OrgId, poll: FuturesPoll, shutdown: &CancellationToken,
    ) -> Result<FuturesBatch, Report<ServerError>> {
        // Verifies org ownership and sampler/checkpoint existence.
        self.target(org, poll.sampler).await?;
        let target = FuturesTarget {
            org: org.clone(),
            sampler: poll.sampler,
            clone_id: poll.clone_id,
        };
        let ranked = self.peers.rank(&target);
        for server in &ranked {
            if server.id == self.server {
                return Ok(self
                    .local_retrieve_futures(
                        &target,
                        poll.prev_cursor,
                        poll.wait,
                        &poll.retrieved,
                        shutdown,
                    )
                    .await);
            }
            let result = tokio::select! {
                biased;
                () = shutdown.cancelled() => {
                    return Ok(FuturesBatch {
                        completions: Vec::new(),
                        cursor: poll.prev_cursor,
                    });
                }
                result = self.peers.retrieve_futures(
                    server,
                    &target,
                    poll.prev_cursor,
                    poll.wait,
                    &poll.retrieved,
                ) => result,
            };
            match result {
                Ok(batch) => return Ok(batch),
                // Connection refused: skip dead home immediately without
                // waiting for `servers.alive_until` to lapse.
                Err(report) if report.current_context().kind == ErrorKind::Gone => {}
                Err(report) => return Err(report),
            }
        }
        Ok(self
            .local_retrieve_futures(
                &target,
                poll.prev_cursor,
                poll.wait,
                &poll.retrieved,
                shutdown,
            )
            .await)
    }

    pub(super) async fn local_sample(
        &self, org: &OrgId, id: RequestId, wait: Duration, allow_metadata_only: bool,
    ) -> Result<SampleResult, Report<ServerError>> {
        self.held.local(org, id, wait, allow_metadata_only).await
    }

    /// Cancels a sample held by this server and delivers cooperative
    /// `CancelSample` to its worker if it was still pending.
    pub(super) async fn local_cancel(
        &self, org: &OrgId, id: RequestId,
    ) -> Result<(), Report<ServerError>> {
        match self.held.cancel(org, id)? {
            CancelOutcome::Gone | CancelOutcome::AlreadyDone => Ok(()),
            CancelOutcome::Cancelled { worker } => {
                if let Some(worker_id) = worker
                    && let Some(mut live) = self.workers.get(worker_id)
                {
                    let mut call = tonic::Request::new(worker::CancelSampleRequest {
                        worker_id: worker_id.0.to_string(),
                        request_id: id.0.to_string(),
                    });
                    call.set_timeout(Duration::from_secs(2));
                    if let Err(status) = live.client.cancel_sample(call).await {
                        tracing::warn!(%status, request_id = %id.0, "worker CancelSample failed");
                    }
                }
                Ok(())
            }
        }
    }

    /// Records a peer-delivered lifecycle event on this server's queue unless
    /// `expected_tag` names a different process tag.
    pub(super) fn local_notify(
        &self, target: &FuturesTarget, id: RequestId, holder_tag: u32, expected_tag: Option<u32>,
        event: SampleEvent,
    ) -> bool {
        if expected_tag.is_some_and(|tag| tag != self.held.tag()) {
            return false;
        }
        self.queues.notify(target, id, holder_tag, event);
        true
    }

    /// Lists locally held samples (and, for `HeldAndBackups`, non-holder backup
    /// `in_flight` entries plus remote-holder unread completion events) for
    /// `target`, or returns `None` when `expected_tag` does not match this
    /// process's tag.
    pub(super) fn local_list_target(
        &self, target: &FuturesTarget, expected_tag: Option<u32>, scope: ListScope,
    ) -> Option<Vec<TargetSample>> {
        if expected_tag.is_some_and(|tag| tag != self.held.tag()) {
            return None;
        }
        let mut samples = self.held.list_target(target);
        if matches!(scope, ListScope::HeldAndBackups) {
            let held_ids: HashSet<RequestId> = samples.iter().map(|sample| sample.id).collect();
            for backup in self.queues.list_backups(target) {
                if !held_ids.contains(&backup.id) {
                    samples.push(backup);
                }
            }
        }
        Some(samples)
    }

    pub(super) fn local_drop_samples(
        &self, target: &FuturesTarget, ids: &[RequestId], scope: DropScope,
    ) {
        match scope {
            DropScope::InFlightOnly => self.queues.clear_in_flight(target, ids),
            DropScope::Acked => {
                self.queues.drop_samples(target, ids);
                self.held.drop_samples(target, ids);
            }
        }
    }

    /// Runs a `retrieve_futures` poll on this server as the target's home.
    pub(super) async fn local_retrieve_futures(
        &self, target: &FuturesTarget, prev_cursor: u64, wait: Duration, retrieved: &[RequestId],
        shutdown: &CancellationToken,
    ) -> FuturesBatch {
        let wait = wait.min(MAX_WAIT);
        let deadline = Instant::now() + wait;
        if !retrieved.is_empty() {
            self.drop_retrieved(target, retrieved).await;
        }
        let live_members = self.live_members();
        if self
            .queues
            .needs_hydration(target, prev_cursor, &live_members)
        {
            let dropped: HashSet<RequestId> = retrieved.iter().copied().collect();
            self.hydrate_target(target, prev_cursor, &dropped, live_members)
                .await;
        }
        loop {
            let local_tag = self.held.tag();
            let local_snapshot = self.queues.in_flight_ids_for(target, local_tag);
            let local_held = self.held.list_target(target);
            self.queues
                .reconcile_holder(target, local_tag, &local_snapshot, Some(local_held));
            let (mut changed, cursor, remote_holders) = match self.queues.poll(target, prev_cursor)
            {
                PollStep::Ready(batch) => return batch,
                PollStep::Wait {
                    changed,
                    cursor,
                    remote_holders,
                } => (changed, cursor, remote_holders),
            };
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() || shutdown.is_cancelled() {
                let cursor = if wait.is_zero() && self.queues.remove_if_empty(target) {
                    prev_cursor
                } else {
                    cursor
                };
                if !wait.is_zero() && !shutdown.is_cancelled() {
                    // Pull safety net: if a push notification to home failed
                    // transiently, force the next poll to re-hydrate from live
                    // peers rather than waiting indefinitely.
                    self.queues.mark_unhydrated(target);
                }
                return FuturesBatch {
                    completions: Vec::new(),
                    cursor,
                };
            }
            if remote_holders.is_empty() {
                tokio::select! {
                    biased;
                    () = shutdown.cancelled() => {
                        return FuturesBatch {
                            completions: Vec::new(),
                            cursor,
                        };
                    }
                    result = changed.changed() => {
                        if result.is_err() {
                            return FuturesBatch {
                                completions: Vec::new(),
                                cursor,
                            };
                        }
                    }
                    () = tokio::time::sleep(remaining) => {}
                }
            } else {
                let probe_wait = remaining.min(PROBE_INTERVAL);
                tokio::select! {
                    biased;
                    () = shutdown.cancelled() => {
                        return FuturesBatch {
                            completions: Vec::new(),
                            cursor,
                        };
                    }
                    result = changed.changed() => {
                        if result.is_err() {
                            return FuturesBatch {
                                completions: Vec::new(),
                                cursor,
                            };
                        }
                    }
                    () = tokio::time::sleep(probe_wait) => {
                        self.probe_holders(target, &remote_holders, shutdown).await;
                    }
                }
            }
        }
    }

    fn live_members(&self) -> Vec<ServerId> {
        let mut members: Vec<ServerId> = self
            .peers
            .active()
            .live
            .into_iter()
            .map(|server| server.id)
            .collect();
        if !members.contains(&self.server) {
            members.push(self.server);
        }
        members.sort_unstable_by_key(|server| server.0);
        members.dedup();
        members
    }

    async fn server_by_tag(&self, tag: u32) -> Result<Option<Server>, Report<ServerError>> {
        if let Some(holder) = self.view.server_by_tag(tag) {
            return Ok(Some(holder));
        }
        self.store
            .server_by_tag(tag)
            .await
            .change_context(DATABASE)
            .attach_with(|| format!("server tag {tag}"))
    }

    /// Replicates `Started` to up to `STARTED_REPLICAS` remote peers (plus the
    /// local queue when local is home or no peer acknowledged), returning the
    /// remote peers that acknowledged `Started`.
    async fn notify_started(&self, target: &FuturesTarget, id: RequestId) -> Vec<ServerId> {
        let ranked = self.peers.rank(target);
        let tag = self.held.tag();
        let local_is_home = ranked
            .first()
            .is_some_and(|server| server.id == self.server);
        if local_is_home {
            self.queues.notify(target, id, tag, SampleEvent::Started);
        }
        let remotes: Vec<Server> = ranked
            .into_iter()
            .filter(|server| server.id != self.server)
            .collect();
        let (primary, spillover) = remotes.split_at(remotes.len().min(STARTED_REPLICAS));
        let outcomes = futures_util::future::join_all(primary.iter().map(|peer| {
            self.peers
                .notify_sample(peer, target, id, tag, SampleEvent::Started)
        }))
        .await;
        let mut acked = Vec::new();
        for (peer, outcome) in primary.iter().zip(outcomes) {
            match outcome {
                Ok(()) => acked.push(peer.id),
                Err(report) if report.current_context().kind == ErrorKind::Gone => {}
                Err(report) => {
                    tracing::warn!(error = ?report, "Started NotifySample failed");
                }
            }
        }
        for peer in spillover {
            if acked.len() >= STARTED_REPLICAS {
                break;
            }
            match self
                .peers
                .notify_sample(peer, target, id, tag, SampleEvent::Started)
                .await
            {
                Ok(()) => acked.push(peer.id),
                Err(report) if report.current_context().kind == ErrorKind::Gone => {}
                Err(report) => {
                    tracing::warn!(error = ?report, "spillover Started NotifySample failed");
                }
            }
        }
        if !local_is_home && acked.is_empty() {
            self.queues.notify(target, id, tag, SampleEvent::Started);
        }
        acked
    }

    /// Delivers a terminal (`Finished` or `Failed`) notification to the
    /// target's first reachable ranked server, returning the server that
    /// accepted it.
    async fn notify_terminal(
        &self, target: &FuturesTarget, id: RequestId, event: SampleEvent,
    ) -> ServerId {
        let ranked = self.peers.rank(target);
        let tag = self.held.tag();
        for server in &ranked {
            if server.id == self.server {
                self.queues.notify(target, id, tag, event);
                return self.server;
            }
            match self
                .peers
                .notify_sample(server, target, id, tag, event)
                .await
            {
                Ok(()) => return server.id,
                Err(report) if report.current_context().kind == ErrorKind::Gone => {}
                Err(report) => {
                    tracing::warn!(error = ?report, "home NotifySample failed");
                }
            }
        }
        self.queues.notify(target, id, tag, event);
        self.server
    }

    /// Batch-drops replicated backup `in_flight` entries on the exact peers
    /// that acknowledged `Started` for samples that expired in `observe()`,
    /// leaving unread completion events intact.
    async fn drop_expired_backups(&self, expired: Vec<ExpiredBackup>) {
        #[derive(Hash, PartialEq, Eq)]
        struct BackupBatchKey {
            peer: ServerId,
            target: FuturesTarget,
        }
        let live: HashMap<ServerId, Server> = self
            .view
            .servers()
            .into_iter()
            .filter(Server::alive)
            .map(|server| (server.id, server))
            .collect();
        let mut batches: HashMap<BackupBatchKey, Vec<RequestId>> = HashMap::new();
        for entry in expired {
            for peer in entry.backups {
                if live.contains_key(&peer) {
                    batches
                        .entry(BackupBatchKey {
                            peer,
                            target: entry.target.clone(),
                        })
                        .or_default()
                        .push(entry.id);
                }
            }
        }
        futures_util::future::join_all(batches.into_iter().filter_map(|(key, ids)| {
            let peer = live.get(&key.peer)?;
            Some(async move {
                drop(
                    self.peers
                        .drop_samples(peer, &key.target, &ids, DropScope::InFlightOnly)
                        .await,
                );
            })
        }))
        .await;
    }

    /// Drops acknowledged sample payloads on their holder servers and clears
    /// tracked `in_flight` entries and unread completion events across all live
    /// peers, recording the ids as completed.
    async fn drop_retrieved(&self, target: &FuturesTarget, retrieved: &[RequestId]) {
        self.queues.drop_samples(target, retrieved);
        let local_tag = self.held.tag();
        let local_ids: Vec<RequestId> = retrieved
            .iter()
            .copied()
            .filter(|id| id.sample_tag() == Some(local_tag))
            .collect();
        if !local_ids.is_empty() {
            self.held.drop_samples(target, &local_ids);
        }
        let active = self.peers.active();
        let peers: Vec<Server> = active
            .live
            .into_iter()
            .filter(|server| server.id != self.server)
            .collect();
        futures_util::future::join_all(peers.iter().map(|peer| {
            async move {
                drop(
                    self.peers
                        .drop_samples(peer, target, retrieved, DropScope::Acked)
                        .await,
                );
            }
        }))
        .await;
    }

    /// Rebuilds queue state for `target` from local samples, backup entries,
    /// and all other live servers on first poll, membership change, or home
    /// failover.
    async fn hydrate_target(
        &self, target: &FuturesTarget, prev_cursor: u64, dropped: &HashSet<RequestId>,
        live_members: Vec<ServerId>,
    ) {
        struct PeerListed {
            tag: u32,
            outcome: Result<ListedTarget, Report<ServerError>>,
        }
        let local_tag = self.held.tag();
        let mut samples = Vec::new();
        let mut backups = Vec::new();
        for sample in self
            .local_list_target(target, None, ListScope::HeldAndBackups)
            .unwrap_or_default()
        {
            if sample.holder_tag == local_tag {
                samples.push(sample);
            } else {
                backups.push(sample);
            }
        }
        let active = self.peers.active();
        let mut dead_tags = active.dead_tags.clone();
        // This process is live even if its own CDC view still sees its renewed
        // `servers` row expired right after resume.
        dead_tags.remove(&local_tag);
        let mut live_tags = HashSet::from([local_tag]);
        let mut complete = true;
        let others: Vec<Server> = active
            .live
            .iter()
            .filter(|server| server.id != self.server)
            .cloned()
            .collect();
        let queries = others.iter().map(|peer| {
            async move {
                let outcome = self
                    .peers
                    .list_target_samples(peer, target, Some(peer.tag), ListScope::HeldAndBackups)
                    .await;
                PeerListed {
                    tag: peer.tag,
                    outcome,
                }
            }
        });
        for PeerListed { tag, outcome } in futures_util::future::join_all(queries).await {
            match outcome {
                Ok(ListedTarget::Live(peer_samples)) => {
                    dead_tags.remove(&tag);
                    live_tags.insert(tag);
                    for sample in peer_samples {
                        if sample.holder_tag == tag {
                            samples.push(sample);
                        } else {
                            backups.push(sample);
                        }
                    }
                }
                Ok(ListedTarget::WrongTag) => {
                    dead_tags.insert(tag);
                }
                Err(report) if report.current_context().kind == ErrorKind::Gone => {
                    dead_tags.insert(tag);
                }
                Err(report) => {
                    complete = false;
                    tracing::warn!(error = ?report, tag, "hydrate ListTargetSamples failed");
                }
            }
        }
        // Any backup or unread remote completion naming a holder tag absent
        // from live servers (such as a server that stopped cleanly and deleted
        // its row) is checked against Postgres so dead tags resolve before
        // hydrate.
        let unknown_tags: Vec<u32> = backups
            .iter()
            .map(|sample| sample.holder_tag)
            .filter(|tag| !live_tags.contains(tag) && !dead_tags.contains(tag))
            .collect::<HashSet<_>>()
            .into_iter()
            .collect();
        for tag in unknown_tags {
            match self.server_by_tag(tag).await {
                Ok(Some(holder)) if !active.is_dead(&holder) => {
                    // Holder is live in Postgres but was missing from our CDC
                    // view and never queried; force re-hydration on the next
                    // poll.
                    complete = false;
                }
                Ok(_) => {
                    dead_tags.insert(tag);
                }
                Err(report) => {
                    complete = false;
                    tracing::warn!(error = ?report, tag, "cannot look up holder tag");
                }
            }
        }
        merge_hydrated_backups(&mut samples, backups, &live_tags, &dead_tags);
        self.queues.hydrate(
            target,
            HydrateInput {
                prev_cursor,
                samples,
                dead_tags,
                dropped: dropped.clone(),
                live_members,
                complete,
            },
        );
    }

    /// Probes remote holders of in-flight samples concurrently; fails samples
    /// from the pre-probe snapshot whose holder is gone and reconciles any
    /// completions whose notification was missed.
    async fn probe_holders(
        &self, target: &FuturesTarget, holder_tags: &[u32], shutdown: &CancellationToken,
    ) {
        let active = self.peers.active();
        let probes = holder_tags.iter().copied().map(|tag| {
            let active = &active;
            async move {
                let snapshot = self.queues.in_flight_ids_for(target, tag);
                if snapshot.is_empty() {
                    return;
                }
                if active.dead_tags.contains(&tag) {
                    self.queues.reconcile_holder(target, tag, &snapshot, None);
                    return;
                }
                let holder = match self.server_by_tag(tag).await {
                    Ok(Some(holder)) if !active.is_dead(&holder) => holder,
                    Ok(_) => {
                        self.queues.reconcile_holder(target, tag, &snapshot, None);
                        return;
                    }
                    Err(report) => {
                        tracing::warn!(error = ?report, tag, "cannot look up holder tag during probe");
                        return;
                    }
                };
                match self
                    .peers
                    .list_target_samples(&holder, target, Some(tag), ListScope::HeldOnly)
                    .await
                {
                    Ok(ListedTarget::Live(samples)) => {
                        self.queues
                            .reconcile_holder(target, tag, &snapshot, Some(samples));
                    }
                    Ok(ListedTarget::WrongTag) => {
                        self.queues.reconcile_holder(target, tag, &snapshot, None);
                    }
                    Err(report) if report.current_context().kind == ErrorKind::Gone => {
                        self.queues.reconcile_holder(target, tag, &snapshot, None);
                    }
                    Err(report) => {
                        tracing::warn!(error = ?report, tag, "holder liveness probe failed");
                    }
                }
            }
        });
        tokio::select! {
            biased;
            () = shutdown.cancelled() => {}
            _ = futures_util::future::join_all(probes) => {}
        }
    }
}

/// Runs the sample on `worker`. Engine input rejections reach the user,
/// transient worker or transport failures end as 410 Gone so the Tinker SDK
/// retries onto a live worker, and internal engine failures return a redacted
/// server error.
async fn run(worker: Result<Live, Report<ServerError>>, mut request: SampleRequest) -> HeldOutcome {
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
        Ok(response) => HeldOutcome::Complete(Box::new(response.into_inner())),
        Err(status) if status.code() == tonic::Code::InvalidArgument => {
            HeldOutcome::Failed {
                category: ErrorCategory::User,
                message: status.message().to_owned(),
            }
        }
        Err(status) if retryable_worker_error(&status) => {
            tracing::warn!(%status, "sampling worker unavailable; marking sample gone for retry");
            HeldOutcome::Gone
        }
        Err(status) => {
            tracing::error!(%status, "sample failed");
            HeldOutcome::Failed {
                category: ErrorCategory::Server,
                message: "worker sampling failed".to_owned(),
            }
        }
    }
}

fn retryable_worker_error(status: &tonic::Status) -> bool {
    matches!(
        status.code(),
        tonic::Code::Unavailable
            | tonic::Code::Unknown
            | tonic::Code::FailedPrecondition
            | tonic::Code::Aborted
            | tonic::Code::ResourceExhausted
    )
}

/// Appends non-holder backup entries whose holder did not answer
/// `ListTargetSamples`, keeping live holders authoritative so a resumed backup
/// that missed `DropSamples` cannot resurrect a dropped sample. Pending backups
/// precede unread completion events, which apply only once the holder is dead
/// and normalize to `Failed` so clients skip dead-holder payload reservations
/// and peer iteration order stays deterministic.
fn merge_hydrated_backups(
    samples: &mut Vec<TargetSample>, backups: Vec<TargetSample>, live_tags: &HashSet<u32>,
    dead_tags: &HashSet<u32>,
) {
    let mut unread_dead = Vec::new();
    for backup in backups {
        if live_tags.contains(&backup.holder_tag) {
            continue;
        }
        match backup.state {
            TargetSampleState::Pending => samples.push(backup),
            TargetSampleState::Finished { .. } | TargetSampleState::Failed => {
                if dead_tags.contains(&backup.holder_tag) {
                    unread_dead.push(TargetSample {
                        id: backup.id,
                        holder_tag: backup.holder_tag,
                        state: TargetSampleState::Failed,
                    });
                }
            }
        }
    }
    samples.extend(unread_dead);
}
