use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime};

use error_stack::{Report, ResultExt};
use metrl_meta::{Checkpoint, SampledCheckpoint, Sampler, Store, View};
use metrl_proto::worker::{self, SampleRequest, SampleResponse};
use metrl_telemetry::metric;
use metrl_types::{
    Base, CheckpointKind, ErrorCategory, KeyHash, OrgId, RequestId, Role, SamplerId, SessionId,
};
use parking_lot::Mutex;
use tokio::sync::watch;
use uuid::Uuid;

use crate::error::DATABASE;
use crate::peer::Peers;
use crate::registry::Live;
use crate::{ServerError, Sessions, Workers, checkpoint};

/// Samples one org may hold, so one org cannot take every slot.
const MAX_SAMPLES_PER_ORG: usize = 1024;

/// Samples and expired-sample records this server holds across orgs.
const MAX_SAMPLES: usize = 16 * 1024;

/// Sampling sessions on live sessions one org may hold. One session can
/// create any number, so the session limit alone does not bound them.
const MAX_SAMPLERS_PER_ORG: u32 = 1024;

/// How long a sample stays unread before it expires.
const SAMPLE_TTL: Duration = Duration::from_secs(3600);

/// How long a finished sample stays after it is read, for a client whose
/// response was lost; after that it is gone (410), and the SDK resubmits.
const READ_SAMPLE_TTL: Duration = Duration::from_secs(60);

#[derive(Clone)]
pub enum SampleResult {
    Pending,
    Complete(SampleResponse),
    Failed {
        category: ErrorCategory,
        message: String,
    },
}

impl SampleResult {
    fn pending(&self) -> bool {
        matches!(self, Self::Pending)
    }

    /// Bytes this result holds in memory: its tokens and logprobs, four each.
    fn bytes(&self) -> usize {
        match self {
            Self::Pending => 0,
            Self::Complete(response) => {
                let sequences: usize = response
                    .sequences
                    .iter()
                    .map(|sequence| 4 * (sequence.tokens.len() + sequence.logprobs.len()))
                    .sum();
                sequences + 4 * response.prompt_logprobs.len()
            }
            Self::Failed { message, .. } => message.len(),
        }
    }
}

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

struct Sample {
    org: OrgId,
    sampler: SamplerId,
    seq: u64,
    request: SampleRequest,
    /// Changes once, when the sample finishes, which wakes its waiters.
    result: watch::Receiver<SampleResult>,
    expires: Instant,
}

impl Sample {
    /// Bytes this sample holds in memory: its prompt and stop sequences, four
    /// per token, and its result.
    fn bytes(&self) -> usize {
        let stop = self.request.stop.as_ref().map_or(0, |stop| {
            4 * stop.tokens.len() + stop.strings.iter().map(String::len).sum::<usize>()
        });
        4 * self.request.prompt.len() + stop + self.result.borrow().bytes()
    }
}

struct ExpiredSample {
    org: OrgId,
    expires: Instant,
}

#[derive(Default)]
struct State {
    samples: HashMap<RequestId, Sample>,
    expired_samples: HashMap<RequestId, ExpiredSample>,
}

impl State {
    fn expire(&mut self) {
        let now = Instant::now();
        let expired = self
            .samples
            .extract_if(|_, sample| sample.expires <= now)
            .map(|(id, sample)| (id, sample.org));
        for (id, org) in expired {
            if self.expired_samples.len() >= MAX_SAMPLES {
                let oldest = self
                    .expired_samples
                    .iter()
                    .min_by_key(|(_, sample)| sample.expires)
                    .map(|(id, _)| *id)
                    .expect("expired sample map is non-empty at capacity");
                self.expired_samples.remove(&oldest);
            }
            self.expired_samples.insert(
                id,
                ExpiredSample {
                    org,
                    expires: now + SAMPLE_TTL,
                },
            );
        }
        self.expired_samples
            .retain(|_, sample| sample.expires > now);
    }

    /// Publishes the held-samples gauges.
    fn report(&self) {
        let inflight = self
            .samples
            .values()
            .filter(|sample| sample.result.borrow().pending())
            .count();
        let bytes: usize = self.samples.values().map(Sample::bytes).sum();
        metrics::gauge!(metric::SAMPLES_INFLIGHT).set(inflight as f64);
        metrics::gauge!(metric::SAMPLES_HELD_BYTES).set(bytes as f64);
    }
}

#[derive(Clone)]
pub struct Sampling {
    view: View,
    workers: Workers,
    store: Store,
    sessions: Sessions,
    peers: Peers,
    /// What this server's sample ids carry, so other servers ask it for them.
    tag: u32,
    /// Tells apart the sample ids this process issues.
    issued: Arc<AtomicU64>,
    state: Arc<Mutex<State>>,
}

impl Sampling {
    pub fn new(view: View, workers: Workers, store: Store, sessions: Sessions, tag: u32) -> Self {
        Self {
            peers: Peers::new(view.clone()),
            view,
            workers,
            store,
            sessions,
            tag,
            issued: Arc::default(),
            state: Arc::new(Mutex::new(State::default())),
        }
    }

    /// Drops expired samples and publishes the held-samples gauges. Run on a
    /// timer, so a scrape sees samples finish and expire while none is taken.
    pub(crate) fn observe(&self) {
        let mut state = self.state.lock();
        state.expire();
        state.report();
    }

    pub fn bases(&self) -> Vec<Base> {
        self.workers.bases()
    }

    /// Fails while the control state may be missing revocations.
    pub fn ensure_fresh(&self) -> Result<(), Report<ServerError>> {
        self.view
            .ensure_fresh()
            .change_context(ServerError::Unavailable("control state is stale"))
    }

    pub fn authenticate(&self, key: &str) -> Result<OrgId, Report<ServerError>> {
        self.ensure_fresh()?;
        self.view
            .org(&KeyHash::of(key))
            .ok_or_else(|| Report::new(ServerError::Unauthorized))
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
            Report::new(ServerError::Invalid(
                "base model is not served by a registered worker",
            ))
        })?;
        if sampler.base != base || sampler.checkpoint.is_some() {
            return Err(Report::new(ServerError::Invalid(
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
                Report::new(ServerError::Invalid(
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
            .ok_or_else(|| Report::new(ServerError::NotFound))?;
        // By path: the checkpoint the session holds may have been deleted or
        // replaced by name since, and the session still samples it.
        let unchanged = sampler
            .checkpoint
            .is_some_and(|held| (held.model, held.name.as_str()) == (path.model, path.name));
        if !unchanged {
            return Err(Report::new(ServerError::Invalid(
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
            return Err(Report::new(ServerError::Invalid(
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
            (None, Some(false)) => Err(Report::new(ServerError::SessionEnded).attach(attach())),
            // The org holds its limit.
            (None, Some(true)) => {
                metrics::counter!(metric::ADMISSION_REJECTED_TOTAL, "kind" => "max_samplers")
                    .increment(1);
                Err(Report::new(ServerError::Capacity(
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
            .ok_or_else(|| Report::new(ServerError::NotFound))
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

    pub async fn sample(
        &self, org: &OrgId, sampler: SamplerId, seq: u64, mut request: SampleRequest,
    ) -> Result<RequestId, Report<ServerError>> {
        use tracing::Instrument;
        let id = RequestId::sample(
            SystemTime::now(),
            self.tag,
            self.issued.fetch_add(1, Ordering::Relaxed),
        );
        let Target {
            base,
            revision,
            adapter,
        } = self.target(org, sampler).await?;
        request.model_id = sampler.0.to_string();
        request.base_model = base.clone();
        let quotas = self.view.quotas(org);
        // Each live server runs its share of the org's samples at once.
        let share = quotas
            .max_sampling_inflight
            .map(|max| (max as usize).div_ceil(self.view.live_servers().max(1)));
        let mut state = self.state.lock();
        state.expire();
        if let Some((id, sample)) = state
            .samples
            .iter()
            .find(|(_, s)| &s.org == org && s.sampler == sampler && s.seq == seq)
        {
            if sample.request != request {
                return Err(Report::new(ServerError::Invalid(
                    "sample retry changed input",
                )));
            }
            return Ok(*id);
        }
        let held = state.samples.values().filter(|s| &s.org == org).count();
        if held >= MAX_SAMPLES_PER_ORG || state.samples.len() >= MAX_SAMPLES {
            metrics::counter!(metric::ADMISSION_REJECTED_TOTAL, "kind" => "sample_results")
                .increment(1);
            return Err(Report::new(ServerError::Capacity(
                "this server holds its limit of sample results",
            )));
        }
        let running = state
            .samples
            .values()
            .filter(|s| &s.org == org && s.result.borrow().pending())
            .count();
        if share.is_some_and(|share| running >= share) {
            metrics::counter!(metric::ADMISSION_REJECTED_TOTAL, "kind" => "max_sampling_inflight")
                .increment(1);
            return Err(Report::new(ServerError::Capacity(
                "the org runs its max_sampling_inflight samples",
            ))
            .attach(format!("{running} on this server, its share")));
        }
        let (finish, result) = watch::channel(SampleResult::Pending);
        state.samples.insert(
            id,
            Sample {
                org: org.clone(),
                sampler,
                seq,
                request: request.clone(),
                result,
                expires: Instant::now() + SAMPLE_TTL,
            },
        );
        drop(state);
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
            None => Err(Report::new(ServerError::NotFound)),
            Some(tag) if tag == self.tag => self.local(org, id, wait).await,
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
                    return Err(Report::new(ServerError::Gone));
                };
                let result = self.peers.sample_result(&holder, org, id, wait).await;
                let status = match &result {
                    Ok(_) => "ok",
                    Err(report) => {
                        match report.current_context() {
                            ServerError::NotFound => "not_found",
                            ServerError::Gone => "gone",
                            _ => "error",
                        }
                    }
                };
                metrics::counter!(metric::PEER_READS_TOTAL, "status" => status).increment(1);
                result
            }
        }
    }

    /// A sample this server holds, once it finishes or `wait` passes.
    pub(crate) async fn local(
        &self, org: &OrgId, id: RequestId, wait: Duration,
    ) -> Result<SampleResult, Report<ServerError>> {
        // Asked by another server for an id this process did not issue: the
        // process that did listened at this address before, so it is gone,
        // and its samples with it.
        if id.sample_tag() != Some(self.tag) {
            return Err(Report::new(ServerError::Gone));
        }
        let mut result = self.held(org, id)?;
        match tokio::time::timeout(wait, result.wait_for(|result| !result.pending())).await {
            // A sample that finishes while this waits is read, so it gets the
            // grace period too.
            Ok(Ok(_)) => self.held(org, id).map(|result| result.borrow().clone()),
            // Its task ended without a result, as on a panic. Answered as
            // pending, every poll would return at once.
            Ok(Err(_)) => {
                Ok(SampleResult::Failed {
                    category: ErrorCategory::Server,
                    message: "the sample ended without a result".to_owned(),
                })
            }
            Err(_) => Ok(SampleResult::Pending),
        }
    }

    /// Looks up one sample and leaves the rest to [`Self::sample`]'s sweep:
    /// every held `retrieve_future` reads its sample whenever it finishes.
    fn held(
        &self, org: &OrgId, id: RequestId,
    ) -> Result<watch::Receiver<SampleResult>, Report<ServerError>> {
        let now = Instant::now();
        let mut guard = self.state.lock();
        let state = &mut *guard;
        let result = match state.samples.get_mut(&id) {
            Some(sample) if sample.org != *org => Err(Report::new(ServerError::NotFound)),
            Some(sample) if sample.expires <= now => Err(Report::new(ServerError::Gone)),
            Some(sample) => {
                if !sample.result.borrow().pending() {
                    sample.expires = sample.expires.min(now + READ_SAMPLE_TTL);
                }
                Ok(sample.result.clone())
            }
            None if state
                .expired_samples
                .get(&id)
                .is_some_and(|sample| sample.org == *org && sample.expires > now) =>
            {
                Err(Report::new(ServerError::Gone))
            }
            None => Err(Report::new(ServerError::NotFound)),
        };
        drop(guard);
        result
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

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn expired_sample_is_gone_to_owner_and_not_found_to_other_org() {
        let view = View::empty();
        // Never connects: the pool opens connections on first use.
        let store = metrl_meta::connect("postgres://metrl@127.0.0.1/unused")
            .expect("the database url is valid");
        let service = Sampling::new(
            view.clone(),
            Workers::new(view),
            store.clone(),
            Sessions::new(store),
            7,
        );
        let id = RequestId::sample(SystemTime::now(), 7, 0);
        service.state.lock().samples.insert(
            id,
            Sample {
                org: OrgId("alpha".to_owned()),
                sampler: SamplerId(Uuid::now_v7()),
                seq: 0,
                request: SampleRequest::default(),
                result: watch::channel(SampleResult::Pending).1,
                expires: Instant::now()
                    .checked_sub(Duration::from_secs(1))
                    .expect("the test clock is after one second of uptime"),
            },
        );

        let owner = service
            .retrieve(&OrgId("alpha".to_owned()), id, Duration::ZERO)
            .await;
        assert!(
            matches!(
                owner,
                Err(report) if matches!(report.current_context(), ServerError::Gone)
            ),
            "the owner must be told that the sampling result expired"
        );
        let other = service
            .retrieve(&OrgId("beta".to_owned()), id, Duration::ZERO)
            .await;
        assert!(
            matches!(
                other,
                Err(report) if matches!(report.current_context(), ServerError::NotFound)
            ),
            "cross-org access to an expired result must remain hidden"
        );
    }
}
