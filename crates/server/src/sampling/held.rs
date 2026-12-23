//! In-memory sample results held by the server that accepted each sample.

use std::collections::HashMap;
use std::mem;
use std::num::NonZeroU32;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime};

use error_stack::Report;
use metrl_proto::worker::SampleResponse;
use metrl_telemetry::metric;
use metrl_types::{ErrorCategory, OrgId, RequestId, SamplerId, ServerId, WorkerId};
use parking_lot::Mutex;
use tokio::sync::watch;
use tokio_util::sync::CancellationToken;
use uuid::Uuid;

use crate::ServerError;

/// Samples one org may hold, so one org cannot take every slot.
pub(super) const MAX_SAMPLES_PER_ORG: usize = 1024;

/// Samples this server holds across orgs.
const MAX_SAMPLES: usize = 16 * 1024;

/// Cluster-wide concurrent samples a sampler worker accepts on its rank-1
/// affinity before spilling excess load to lower-ranked workers, capped by
/// each worker's own `max_engine_calls`. Keeps adapter cache locality and
/// download coalescing intact for small bursts while letting hot RL rollouts
/// saturate all replicas even when workers configure a large gate limit.
const SAMPLER_AFFINITY_FLOOR: usize = 16;

/// Bounded-load slack factor (`1.25×`) applied while an adapter's per-worker
/// load stays below [`SAMPLER_AFFINITY_FLOOR`], so multi-tenant background
/// traffic does not scatter cold-adapter bursts across every replica.
const SLACK_NUM: u128 = 5;
const SLACK_DEN: u128 = 4;

/// How long a sample stays unread before it expires.
pub(super) const SAMPLE_TTL: Duration = Duration::from_secs(3600);

/// How long a finished sample stays after it is read, for a client whose
/// response was lost; after that it is gone (410), and the SDK resubmits.
const READ_SAMPLE_TTL: Duration = Duration::from_secs(60);

/// A sampling client's completion-queue key: one org, one sampling session, and
/// one clone block (`seq_id / 1_000_000_000`; 0 for the original client).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(super) struct FuturesTarget {
    pub(super) org: OrgId,
    pub(super) sampler: SamplerId,
    pub(super) clone_id: u64,
}

/// Snapshot of a held (or backed-up) sample for a [`FuturesTarget`], returned
/// by `ListTargetSamples` during queue hydration and holder liveness probes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct TargetSample {
    pub(super) id: RequestId,
    pub(super) holder_tag: u32,
    pub(super) state: TargetSampleState,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum TargetSampleState {
    Pending,
    Finished { payload_size: u64 },
    Failed,
}

#[derive(Clone)]
pub enum SampleResult {
    Pending,
    /// Returned instead of a large [`Self::Complete`] when the caller set
    /// `allow_metadata_only = true`, without shortening the sample's TTL.
    CompleteMetadata {
        payload_size: u64,
    },
    Complete(Box<SampleResponse>),
    Failed {
        category: ErrorCategory,
        message: String,
    },
}

/// Result held in memory for one admitted sample. Unlike [`SampleResult`], this
/// never holds [`SampleResult::CompleteMetadata`] and distinguishes retryable
/// worker loss ([`Self::Gone`], answered as HTTP 410 so the SDK resubmits) from
/// terminal engine failures ([`Self::Failed`]).
#[derive(Clone)]
pub(super) enum HeldOutcome {
    Pending,
    Complete(Box<SampleResponse>),
    Failed {
        category: ErrorCategory,
        message: String,
    },
    Gone,
}

impl HeldOutcome {
    fn pending(&self) -> bool {
        matches!(self, Self::Pending)
    }

    /// Bytes this result holds in memory across tokens, logprobs, top-k
    /// matrices, target prompt logprobs, and prompt alternative draws.
    pub(super) fn bytes(&self) -> usize {
        match self {
            Self::Pending | Self::Gone => 0,
            Self::Complete(response) => {
                let sequences: usize = response
                    .sequences
                    .iter()
                    .map(|sequence| {
                        let base = 4 * (sequence.tokens.len() + sequence.logprobs.len());
                        let topk = sequence
                            .topk_logprobs
                            .as_ref()
                            .map_or(0, |topk| 4 * (topk.token_ids.len() + topk.logprobs.len()));
                        base + topk
                    })
                    .sum();
                let topk_prompt = response
                    .topk_prompt_logprobs
                    .as_ref()
                    .map_or(0, |topk| 4 * (topk.token_ids.len() + topk.logprobs.len()));
                let target = response
                    .target_prompt_logprobs
                    .as_ref()
                    .map_or(0, |target| {
                        4 * target.values.len()
                            + 8 * (target.crow_indices.len() + target.col_indices.len())
                    });
                let alt = response
                    .prompt_alt_tokens
                    .as_ref()
                    .map_or(0, |alt| 8 * alt.tokens.len() + 4 * alt.logprobs.len());
                sequences + 4 * response.prompt_logprobs.len() + topk_prompt + target + alt
            }
            Self::Failed { message, .. } => message.len(),
        }
    }

    fn target_state(&self) -> TargetSampleState {
        match self {
            Self::Pending => TargetSampleState::Pending,
            Self::Complete(_) => {
                TargetSampleState::Finished {
                    payload_size: self.bytes() as u64,
                }
            }
            Self::Failed { .. } | Self::Gone => TargetSampleState::Failed,
        }
    }
}

/// Expired held sample whose replicated backup `in_flight` entries should be
/// dropped in a batch during `observe()`.
pub(super) struct ExpiredBackup {
    pub(super) target: FuturesTarget,
    pub(super) id: RequestId,
    pub(super) backups: Vec<ServerId>,
}

enum Lookup {
    Ready(SampleResult),
    Pending(watch::Receiver<HeldOutcome>),
}

struct Sample {
    org: OrgId,
    sampler: SamplerId,
    clone_id: u64,
    seq: u64,
    /// SHA-256 of the wire-encoded request, so retries check equality without
    /// retaining prompts in memory for `SAMPLE_TTL`.
    request_hash: [u8; 32],
    /// Changes once, when the sample finishes, which wakes its waiters.
    result: watch::Receiver<HeldOutcome>,
    /// Cancelled by `cancel_future` to stop the spawned task and worker work.
    cancel: CancellationToken,
    /// Worker picked for this sample, used to deliver `CancelSample`.
    worker: Option<WorkerId>,
    /// Active `(affinity, worker)` load credit tracked in `State::worker_loads`
    /// and `State::affinity_loads`, cleared once on completion, cancellation,
    /// expiry, or removal so counters can never double-release or leak.
    active_placement: Option<(Uuid, WorkerId)>,
    expires: Instant,
    /// Remote peers that acknowledged `Started` for this sample; drained in
    /// batches when the sample expires (read/cancelled samples after 60s,
    /// unread after 1h) unless already dropped by `retrieve_futures`.
    acked_backups: Vec<ServerId>,
}

impl Sample {
    /// Bytes this sample's result holds in memory.
    fn bytes(&self) -> usize {
        self.result.borrow().bytes()
    }
}

#[derive(Default)]
struct State {
    samples: HashMap<RequestId, Sample>,
    /// Active (pending, non-cancelled) samples assigned to each worker.
    worker_loads: HashMap<WorkerId, usize>,
    /// Active (pending, non-cancelled) samples per `(affinity, worker)`.
    affinity_loads: HashMap<(Uuid, WorkerId), usize>,
    expired_backups: Vec<ExpiredBackup>,
}

impl State {
    fn record_load(&mut self, affinity: Uuid, worker: WorkerId) {
        *self.worker_loads.entry(worker).or_insert(0) += 1;
        *self.affinity_loads.entry((affinity, worker)).or_insert(0) += 1;
    }

    fn release_placement(
        worker_loads: &mut HashMap<WorkerId, usize>,
        affinity_loads: &mut HashMap<(Uuid, WorkerId), usize>,
        active_placement: &mut Option<(Uuid, WorkerId)>,
    ) {
        let Some((affinity, worker)) = active_placement.take() else {
            return;
        };
        if let Some(count) = worker_loads.get_mut(&worker) {
            *count = count.saturating_sub(1);
            if *count == 0 {
                worker_loads.remove(&worker);
            }
        }
        if let Some(count) = affinity_loads.get_mut(&(affinity, worker)) {
            *count = count.saturating_sub(1);
            if *count == 0 {
                affinity_loads.remove(&(affinity, worker));
            }
        }
    }

    fn release_sample_load(&mut self, id: RequestId) {
        let Self {
            samples,
            worker_loads,
            affinity_loads,
            ..
        } = self;
        if let Some(sample) = samples.get_mut(&id) {
            Self::release_placement(worker_loads, affinity_loads, &mut sample.active_placement);
        }
    }

    fn expire(&mut self) {
        let now = Instant::now();
        let expired_backups = &mut self.expired_backups;
        let worker_loads = &mut self.worker_loads;
        let affinity_loads = &mut self.affinity_loads;
        self.samples.retain(|&id, sample| {
            if sample.expires > now {
                return true;
            }
            Self::release_placement(worker_loads, affinity_loads, &mut sample.active_placement);
            if !sample.acked_backups.is_empty() && expired_backups.len() < MAX_SAMPLES {
                expired_backups.push(ExpiredBackup {
                    target: FuturesTarget {
                        org: sample.org.clone(),
                        sampler: sample.sampler,
                        clone_id: sample.clone_id,
                    },
                    id,
                    backups: mem::take(&mut sample.acked_backups),
                });
            }
            false
        });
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

    /// Picks a candidate sampler index from active pending load on this server.
    fn choose_worker(&self, placement: Placement<'_>) -> Option<usize> {
        let candidates = match placement.candidates {
            [] => return None,
            [_] => return Some(0),
            candidates => candidates,
        };
        let loads: Vec<usize> = candidates
            .iter()
            .map(|candidate| self.worker_loads.get(&candidate.id).copied().unwrap_or(0))
            .collect();
        let affinity_loads: Vec<usize> = candidates
            .iter()
            .map(|candidate| {
                self.affinity_loads
                    .get(&(placement.affinity, candidate.id))
                    .copied()
                    .unwrap_or(0)
            })
            .collect();
        Some(select_sampler_worker(
            candidates,
            &loads,
            &affinity_loads,
            placement.live_servers,
        ))
    }
}

/// Sends a server failure if dropped before [`Self::complete`] runs, so a
/// panicked or aborted sample task never leaves a sample permanently pending.
pub(super) struct PendingGuard {
    id: RequestId,
    state: Arc<Mutex<State>>,
    finish: Option<watch::Sender<HeldOutcome>>,
}

impl PendingGuard {
    pub(super) fn complete(mut self, result: HeldOutcome) {
        if let Some(finish) = self.finish.take() {
            // Release load before waking waiters so immediate follow-up
            // admissions observe the freed worker capacity.
            self.state.lock().release_sample_load(self.id);
            finish.send_replace(result);
        }
    }
}

impl Drop for PendingGuard {
    fn drop(&mut self) {
        if let Some(finish) = self.finish.take() {
            self.state.lock().release_sample_load(self.id);
            finish.send_replace(HeldOutcome::Failed {
                category: ErrorCategory::Server,
                message: "the sample ended without a result".to_owned(),
            });
        }
    }
}

/// Candidate sampler worker ordered by rendezvous rank for a request's
/// affinity key.
#[derive(Clone, Copy, Debug)]
pub(super) struct SamplerCandidate {
    pub(super) id: WorkerId,
    pub(super) max_engine_calls: NonZeroU32,
}

/// Ranked sampler candidates, affinity key, and live server count used to pick
/// a worker atomically with sample admission.
#[derive(Clone, Copy)]
pub(super) struct Placement<'a> {
    pub(super) affinity: Uuid,
    pub(super) candidates: &'a [SamplerCandidate],
    pub(super) live_servers: usize,
}

/// Outcome of admitting a sample request into this server's held table.
pub(super) enum Admitted {
    /// A retry of a sample this server already accepted.
    Existing(RequestId),
    /// A newly admitted sample; complete `finish` when done.
    Accepted {
        id: RequestId,
        /// Index into [`Placement::candidates`] chosen for this sample, or
        /// `None` when no live worker serves the base.
        worker_idx: Option<usize>,
        finish: PendingGuard,
        cancel: CancellationToken,
    },
}

/// Outcome of cancelling a sample held on this server.
pub(super) enum CancelOutcome {
    /// Sample was pending and has now been signalled to cancel.
    Cancelled { worker: Option<WorkerId> },
    /// Sample had already finished.
    AlreadyDone,
    /// Sample expired or was issued by an earlier process at this address.
    Gone,
}

/// Samples accepted and held in memory by this server.
#[derive(Clone)]
pub(super) struct Held {
    /// What this server's sample ids carry, so other servers ask it for them.
    tag: u32,
    /// Tells apart the sample ids this process issues.
    issued: Arc<AtomicU64>,
    state: Arc<Mutex<State>>,
}

impl Held {
    pub(super) fn new(tag: u32) -> Self {
        Self {
            tag,
            issued: Arc::default(),
            state: Arc::new(Mutex::new(State::default())),
        }
    }

    pub(super) fn tag(&self) -> u32 {
        self.tag
    }

    /// Drops expired samples, publishes the held-samples gauges, and returns
    /// expired samples whose backup `in_flight` entries should be dropped in a
    /// batch. Run on a timer, so a scrape sees samples finish and expire while
    /// none is taken.
    pub(super) fn observe(&self) -> Vec<ExpiredBackup> {
        let mut state = self.state.lock();
        state.expire();
        state.report();
        mem::take(&mut state.expired_backups)
    }

    /// Records the remote peers that acknowledged `Started` for `id`, so
    /// periodic expiry clears their exact backup `in_flight` entries if
    /// `retrieve_futures` never drops them first.
    pub(super) fn record_backups(&self, id: RequestId, backups: Vec<ServerId>) {
        if backups.is_empty() {
            return;
        }
        if let Some(sample) = self.state.lock().samples.get_mut(&id) {
            sample.acked_backups = backups;
        }
    }

    /// Deduplicates a retry or admits a new sample within this server's limits,
    /// picking a sampler worker atomically with admission so concurrent bursts
    /// for one hot adapter spread across replicas instead of racing onto one.
    pub(super) fn admit(
        &self, target: &FuturesTarget, seq: u64, digest: [u8; 32], placement: Placement<'_>,
        fits: Result<(), Report<ServerError>>, share: Option<usize>,
    ) -> Result<Admitted, Report<ServerError>> {
        let id = RequestId::sample(
            SystemTime::now(),
            self.tag,
            self.issued.fetch_add(1, Ordering::Relaxed),
        );
        let mut state = self.state.lock();
        state.expire();
        if let Some((id, sample)) = state
            .samples
            .iter()
            .find(|(_, s)| s.org == target.org && s.sampler == target.sampler && s.seq == seq)
        {
            if sample.request_hash != digest {
                return Err(Report::new(ServerError::invalid(
                    "sample retry changed input",
                )));
            }
            return Ok(Admitted::Existing(*id));
        }
        // After the retry check, so a retry of an accepted sample gets its
        // request even if the base's workers changed since.
        fits?;
        let held = state
            .samples
            .values()
            .filter(|s| s.org == target.org)
            .count();
        if held >= MAX_SAMPLES_PER_ORG || state.samples.len() >= MAX_SAMPLES {
            metrics::counter!(metric::ADMISSION_REJECTED_TOTAL, "kind" => "sample_results")
                .increment(1);
            return Err(Report::new(ServerError::capacity(
                "this server holds its limit of sample results",
            )));
        }
        let running = state
            .samples
            .values()
            .filter(|s| s.org == target.org && s.result.borrow().pending())
            .count();
        if share.is_some_and(|share| running >= share) {
            metrics::counter!(metric::ADMISSION_REJECTED_TOTAL, "kind" => "max_sampling_inflight")
                .increment(1);
            return Err(Report::new(ServerError::capacity(
                "the org runs its max_sampling_inflight samples",
            ))
            .attach(format!("{running} on this server, its share")));
        }
        let worker_idx = state.choose_worker(placement);
        let worker = worker_idx.map(|idx| placement.candidates[idx].id);
        let active_placement = worker.map(|worker| (placement.affinity, worker));
        if let Some((affinity, worker)) = active_placement {
            state.record_load(affinity, worker);
        }
        let (finish, result) = watch::channel(HeldOutcome::Pending);
        let cancel = CancellationToken::new();
        state.samples.insert(
            id,
            Sample {
                org: target.org.clone(),
                sampler: target.sampler,
                clone_id: target.clone_id,
                seq,
                request_hash: digest,
                result,
                cancel: cancel.clone(),
                worker,
                active_placement,
                expires: Instant::now() + SAMPLE_TTL,
                acked_backups: Vec::new(),
            },
        );
        drop(state);
        Ok(Admitted::Accepted {
            id,
            worker_idx,
            finish: PendingGuard {
                id,
                state: Arc::clone(&self.state),
                finish: Some(finish),
            },
            cancel,
        })
    }

    /// Cancels a pending sample held by this server. Idempotent once the
    /// sample finished or expired; `NotFound` for an unknown or cross-org live
    /// sample.
    pub(super) fn cancel(
        &self, org: &OrgId, id: RequestId,
    ) -> Result<CancelOutcome, Report<ServerError>> {
        if id.sample_tag() != Some(self.tag) {
            return Ok(CancelOutcome::Gone);
        }
        let now = Instant::now();
        let mut state = self.state.lock();
        let State {
            samples,
            worker_loads,
            affinity_loads,
            ..
        } = &mut *state;
        let outcome = match samples.get_mut(&id).filter(|sample| sample.org == *org) {
            Some(sample) if sample.expires <= now => Ok(CancelOutcome::Gone),
            Some(sample) if !sample.result.borrow().pending() => Ok(CancelOutcome::AlreadyDone),
            Some(sample) => {
                sample.cancel.cancel();
                State::release_placement(
                    worker_loads,
                    affinity_loads,
                    &mut sample.active_placement,
                );
                // Cancelled samples will rarely be fetched; shorten their
                // retention to `READ_SAMPLE_TTL` so they do not pin org slots.
                sample.expires = sample.expires.min(now + READ_SAMPLE_TTL);
                Ok(CancelOutcome::Cancelled {
                    worker: sample.worker,
                })
            }
            None => {
                if old_id(id) {
                    Ok(CancelOutcome::Gone)
                } else {
                    Err(Report::new(ServerError::not_found()))
                }
            }
        };
        drop(state);
        outcome
    }

    /// Frees completed sample payloads for `target` that the client
    /// acknowledged receiving.
    pub(super) fn drop_samples(&self, target: &FuturesTarget, ids: &[RequestId]) {
        if ids.is_empty() {
            return;
        }
        let mut guard = self.state.lock();
        let state = &mut *guard;
        let mut dropped = false;
        for id in ids {
            let removable = state.samples.get(id).is_some_and(|sample| {
                sample.org == target.org
                    && sample.sampler == target.sampler
                    && sample.clone_id == target.clone_id
                    && !sample.result.borrow().pending()
            });
            if removable && let Some(mut sample) = state.samples.remove(id) {
                State::release_placement(
                    &mut state.worker_loads,
                    &mut state.affinity_loads,
                    &mut sample.active_placement,
                );
                dropped = true;
            }
        }
        if dropped {
            state.report();
        }
        drop(guard);
    }

    /// Lists every live sample this server holds for `target`.
    pub(super) fn list_target(&self, target: &FuturesTarget) -> Vec<TargetSample> {
        let mut state = self.state.lock();
        state.expire();
        state
            .samples
            .iter()
            .filter(|(_, sample)| {
                sample.org == target.org
                    && sample.sampler == target.sampler
                    && sample.clone_id == target.clone_id
            })
            .map(|(id, sample)| {
                TargetSample {
                    id: *id,
                    holder_tag: self.tag,
                    state: sample.result.borrow().target_state(),
                }
            })
            .collect()
    }

    /// A sample this server holds, once it finishes or `wait` passes. When
    /// `allow_metadata_only` is true and the finished payload exceeds
    /// [`metrl_config::INLINE_PAYLOAD_LIMIT`], returns
    /// [`SampleResult::CompleteMetadata`] without shortening `expires` to
    /// [`READ_SAMPLE_TTL`] so the caller can wait on its response-byte budget
    /// before fetching the payload.
    pub(super) async fn local(
        &self, org: &OrgId, id: RequestId, wait: Duration, allow_metadata_only: bool,
    ) -> Result<SampleResult, Report<ServerError>> {
        // Asked by another server for an id this process did not issue: the
        // process that did listened at this address before, so it is gone,
        // and its samples with it.
        if id.sample_tag() != Some(self.tag) {
            return Err(Report::new(ServerError::gone()));
        }
        let mut result = match self.lookup(org, id, allow_metadata_only)? {
            Lookup::Ready(ready) => return Ok(ready),
            Lookup::Pending(result) => result,
        };
        match tokio::time::timeout(wait, result.wait_for(|result| !result.pending())).await {
            // A sample that finishes while this waits is read, so full reads
            // get the grace period too while metadata-only peeks leave the
            // original TTL intact.
            Ok(Ok(_)) => {
                match self.lookup(org, id, allow_metadata_only)? {
                    Lookup::Ready(ready) => Ok(ready),
                    Lookup::Pending(_) => Ok(SampleResult::Pending),
                }
            }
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

    /// Looks up one sample and leaves the rest to [`Self::admit`]'s sweep:
    /// every held `retrieve_future` reads its sample whenever it finishes.
    fn lookup(
        &self, org: &OrgId, id: RequestId, allow_metadata_only: bool,
    ) -> Result<Lookup, Report<ServerError>> {
        let now = Instant::now();
        let mut state = self.state.lock();
        let result = match state
            .samples
            .get_mut(&id)
            .filter(|sample| sample.org == *org)
        {
            Some(sample) if sample.expires <= now => Err(Report::new(ServerError::gone())),
            Some(sample) => {
                let current = sample.result.borrow();
                match &*current {
                    HeldOutcome::Pending => Ok(Lookup::Pending(sample.result.clone())),
                    HeldOutcome::Gone => {
                        drop(current);
                        sample.expires = sample.expires.min(now + READ_SAMPLE_TTL);
                        Err(Report::new(ServerError::gone()))
                    }
                    HeldOutcome::Complete(response) => {
                        let payload_size = current.bytes() as u64;
                        if allow_metadata_only && payload_size > metrl_config::INLINE_PAYLOAD_LIMIT
                        {
                            Ok(Lookup::Ready(SampleResult::CompleteMetadata {
                                payload_size,
                            }))
                        } else {
                            let ready = SampleResult::Complete(response.clone());
                            drop(current);
                            sample.expires = sample.expires.min(now + READ_SAMPLE_TTL);
                            Ok(Lookup::Ready(ready))
                        }
                    }
                    HeldOutcome::Failed { category, message } => {
                        let ready = SampleResult::Failed {
                            category: *category,
                            message: message.clone(),
                        };
                        drop(current);
                        sample.expires = sample.expires.min(now + READ_SAMPLE_TTL);
                        Ok(Lookup::Ready(ready))
                    }
                }
            }
            // Unretrieved samples do not expire sooner than `READ_SAMPLE_TTL`
            // after they are issued, so an id this old may name one that
            // expired (completed samples dropped early by `retrieve_futures`
            // have already been fetched). Another org's sample reads as not
            // held, so each org gets the same answer for an id whether or not
            // another's sample had it.
            None => {
                Err(Report::new(if old_id(id) {
                    ServerError::gone()
                } else {
                    ServerError::not_found()
                }))
            }
        };
        drop(state);
        result
    }
}

/// Picks the highest-ranked sampler candidate whose pending load on this
/// server stays under its bounded share, preserving primary adapter affinity
/// up to [`SAMPLER_AFFINITY_FLOOR`] (capped by the worker's `max_engine_calls`)
/// and spilling hot adapters across lower-ranked replicas in deterministic
/// rendezvous order. While a candidate holds fewer than its affinity floor for
/// this request's adapter, its bound allows a `1.25×` bounded-load slack over
/// fair share so multi-tenant background traffic does not scatter cold-adapter
/// bursts across every replica; once an adapter reaches the floor on a
/// candidate, the bound tightens to exact fair share so hot RL rollouts split
/// evenly. When every candidate is at or above its capacity share, picks the
/// least proportionally loaded candidate, breaking ties by rank.
fn select_sampler_worker(
    candidates: &[SamplerCandidate], loads: &[usize], affinity_loads: &[usize], live_servers: usize,
) -> usize {
    assert!(
        !candidates.is_empty()
            && candidates.len() == loads.len()
            && candidates.len() == affinity_loads.len(),
        "sampler placement requires at least one candidate with matching load counts"
    );
    if candidates.len() == 1 {
        return 0;
    }
    let servers = live_servers.max(1);
    let total_load: u128 = loads.iter().map(|&load| load as u128).sum();
    let total_cap: u128 = candidates
        .iter()
        .map(|candidate| u128::from(candidate.max_engine_calls.get()))
        .sum();
    let floor_share = SAMPLER_AFFINITY_FLOOR.div_ceil(servers);

    for (idx, candidate) in candidates.iter().enumerate() {
        let cap = candidate.max_engine_calls.get() as usize;
        let cap_u128 = u128::from(candidate.max_engine_calls.get());
        let cap_share = cap.div_ceil(servers);
        let target_share = if affinity_loads[idx] < floor_share {
            ((total_load + 1) * cap_u128 * SLACK_NUM)
                .div_ceil(total_cap * SLACK_DEN)
                .min(usize::MAX as u128) as usize
        } else {
            ((total_load + 1) * cap_u128)
                .div_ceil(total_cap)
                .min(usize::MAX as u128) as usize
        };
        let bound = cap_share.min(target_share.max(floor_share));
        if loads[idx] < bound {
            return idx;
        }
    }

    let mut best_idx = 0;
    let mut best_load = loads[0] as u128;
    let mut best_cap = u128::from(candidates[0].max_engine_calls.get());
    for (idx, candidate) in candidates.iter().enumerate().skip(1) {
        let load = loads[idx] as u128;
        let cap = u128::from(candidate.max_engine_calls.get());
        if load * best_cap < best_load * cap {
            best_idx = idx;
            best_load = load;
            best_cap = cap;
        }
    }
    best_idx
}

fn old_id(id: RequestId) -> bool {
    id.issued().is_some_and(|issued| {
        SystemTime::now()
            .duration_since(issued)
            .is_ok_and(|age| age >= READ_SAMPLE_TTL)
    })
}

#[cfg(test)]
mod tests {
    use metrl_error::ErrorKind;

    use super::*;

    #[tokio::test]
    async fn expired_samples_are_gone_by_age_and_hidden_from_other_orgs() {
        let held = Held::new(7);
        let (alpha, beta) = (OrgId("alpha".to_owned()), OrgId("beta".to_owned()));
        let now = Instant::now();
        let two_minutes_ago = SystemTime::now() - Duration::from_secs(120);
        let keep = |id: RequestId, expires: Instant| {
            let sample = Sample {
                org: alpha.clone(),
                sampler: SamplerId(Uuid::now_v7()),
                clone_id: 0,
                seq: 0,
                request_hash: [0; 32],
                result: watch::channel(HeldOutcome::Pending).1,
                cancel: CancellationToken::new(),
                worker: None,
                active_placement: None,
                expires,
                acked_backups: Vec::new(),
            };
            held.state.lock().samples.insert(id, sample);
        };
        let kind = async |org: &OrgId, id: RequestId| {
            held.local(org, id, Duration::ZERO, false)
                .await
                .err()
                .map(|report| report.current_context().kind)
        };

        // Expired but not dropped yet.
        let expired = RequestId::sample(SystemTime::now(), 7, 0);
        keep(expired, now);
        assert_eq!(kind(&alpha, expired).await, Some(ErrorKind::Gone));
        assert_eq!(
            kind(&beta, expired).await,
            Some(ErrorKind::NotFound),
            "another org's new sample must read as one no org has"
        );

        // Dropped, as every expired sample is eventually: its age tells.
        let dropped = RequestId::sample(two_minutes_ago, 7, 1);
        assert_eq!(kind(&alpha, dropped).await, Some(ErrorKind::Gone));
        assert_eq!(kind(&beta, dropped).await, Some(ErrorKind::Gone));
        let unknown = RequestId::sample(SystemTime::now(), 7, 2);
        assert_eq!(
            kind(&alpha, unknown).await,
            Some(ErrorKind::NotFound),
            "an id too new to have expired was never issued"
        );

        // Still held for its org: another org gets what it gets for an id no
        // org has, so the answer does not tell it the sample exists.
        let live = RequestId::sample(two_minutes_ago, 7, 3);
        keep(live, now + SAMPLE_TTL);
        assert_eq!(kind(&alpha, live).await, None);
        assert_eq!(kind(&beta, live).await, Some(ErrorKind::Gone));
    }

    // Catches `allow_metadata_only = true` shortening `expires` to
    // `READ_SAMPLE_TTL` (60s), which would drop a large sample while the SDK
    // waits on its response-byte semaphore before fetching the payload.
    #[tokio::test]
    async fn metadata_only_peek_preserves_sample_ttl_until_full_read() {
        use metrl_proto::worker::SampledSequence;

        let held = Held::new(7);
        let org = OrgId("alpha".to_owned());
        let target = FuturesTarget {
            org: org.clone(),
            sampler: SamplerId(Uuid::now_v7()),
            clone_id: 0,
        };
        let Admitted::Accepted { id, finish, .. } = held
            .admit(
                &target,
                1,
                [1; 32],
                Placement {
                    affinity: target.sampler.0,
                    candidates: &[],
                    live_servers: 1,
                },
                Ok(()),
                None,
            )
            .expect("admit large sample")
        else {
            panic!("fresh sample must be accepted");
        };
        let tokens = vec![1_i32; 10_000];
        let logprobs = vec![-0.5_f32; 10_000];
        let response = SampleResponse {
            sequences: vec![SampledSequence {
                tokens,
                logprobs,
                stop_reason: 0,
                topk_logprobs: None,
            }],
            ..Default::default()
        };
        let expected_bytes = 80_000_u64;
        finish.complete(HeldOutcome::Complete(Box::new(response)));
        let initial_expires = held.state.lock().samples[&id].expires;

        let peek = held
            .local(&org, id, Duration::ZERO, true)
            .await
            .expect("metadata peek succeeds");
        assert!(
            matches!(
                peek,
                SampleResult::CompleteMetadata { payload_size } if payload_size == expected_bytes
            ),
            "large sample with allow_metadata_only must return CompleteMetadata"
        );
        assert_eq!(
            held.state.lock().samples[&id].expires,
            initial_expires,
            "metadata-only peek must not shorten sample expiry to READ_SAMPLE_TTL"
        );

        let full = held
            .local(&org, id, Duration::ZERO, false)
            .await
            .expect("full read succeeds");
        assert!(
            matches!(full, SampleResult::Complete(_)),
            "allow_metadata_only = false must return the full sample payload"
        );
        assert!(
            held.state.lock().samples[&id].expires < initial_expires,
            "full read must apply READ_SAMPLE_TTL"
        );
    }

    // Catches bounded-load sampler placement either failing to preserve rank-1
    // affinity below the spillover threshold (including under multi-tenant
    // background load), failing to spread a hot adapter across replicas when
    // `max_engine_calls` is high or low, or scaling wrongly for heterogeneous
    // capacities and multiple servers.
    #[test]
    fn sampler_placement_preserves_affinity_and_spills_hot_adapters() {
        let w = |n: u128, cap: u32| {
            SamplerCandidate {
                id: WorkerId(Uuid::from_u128(n)),
                max_engine_calls: NonZeroU32::new(cap).expect("test capacity is positive"),
            }
        };
        let run = |candidates: &[SamplerCandidate], count: usize, servers: usize| {
            let mut loads = vec![0_usize; candidates.len()];
            for _ in 0..count {
                let idx = select_sampler_worker(candidates, &loads, &loads, servers);
                loads[idx] += 1;
            }
            loads
        };

        // Two equal replicas with a large gate (e.g. SGLang `max_engine_calls =
        // 300`).
        let equal = [w(1, 300), w(2, 300)];
        assert_eq!(
            run(&equal, SAMPLER_AFFINITY_FLOOR, 1),
            [SAMPLER_AFFINITY_FLOOR, 0],
            "small burst up to affinity floor must stay on rank-1"
        );
        assert_eq!(
            run(&equal, 2 * SAMPLER_AFFINITY_FLOOR, 1),
            [SAMPLER_AFFINITY_FLOOR, SAMPLER_AFFINITY_FLOOR],
            "second affinity window must fill rank-2 evenly"
        );
        assert_eq!(run(&equal, 128, 1), [64, 64], "128 must split 64/64");
        assert_eq!(run(&equal, 256, 1), [128, 128], "256 must split 128/128");

        // Four equal replicas activate progressively in deterministic rank
        // order.
        let four = [w(1, 64), w(2, 64), w(3, 64), w(4, 64)];
        assert_eq!(
            run(&four, 32, 1),
            [16, 16, 0, 0],
            "32 samples on 4 replicas must activate only rank-1 and rank-2"
        );
        assert_eq!(
            run(&four, 128, 1),
            [32, 32, 32, 32],
            "128 must split 32 each"
        );

        // Multi-tenant background traffic (16/worker across 4 replicas) must
        // keep a cold LoRA's small burst pinned to rank-1 via the 1.25× slack,
        // while tightening to exact fair share once that adapter goes hot.
        let busy = [w(1, 300), w(2, 300), w(3, 300), w(4, 300)];
        let mut loads = vec![16_usize; 4];
        let mut affinity = vec![0_usize; 4];
        for _ in 0..4 {
            let idx = select_sampler_worker(&busy, &loads, &affinity, 1);
            loads[idx] += 1;
            affinity[idx] += 1;
        }
        assert_eq!(
            affinity,
            [4, 0, 0, 0],
            "cold adapter burst under background load must stay pinned on rank-1"
        );
        for _ in 0..124 {
            let idx = select_sampler_worker(&busy, &loads, &affinity, 1);
            loads[idx] += 1;
            affinity[idx] += 1;
        }
        assert_eq!(
            loads,
            [48, 48, 48, 48],
            "hot adapter over background load must converge to exact fair share"
        );

        // Small capacity (`max_engine_calls = 4` < `SAMPLER_AFFINITY_FLOOR`).
        let small = [w(1, 4), w(2, 4)];
        assert_eq!(run(&small, 4, 1), [4, 0], "affinity holds through capacity");
        assert_eq!(run(&small, 8, 1), [4, 4], "excess spills to rank-2");
        assert_eq!(run(&small, 16, 1), [8, 8], "overflow stays balanced");

        // Heterogeneous capacities (32 vs 64) stay proportional at and past
        // saturation.
        let hetero = [w(1, 32), w(2, 64)];
        assert_eq!(run(&hetero, 96, 1), [32, 64], "fill must stay 1:2");
        assert_eq!(run(&hetero, 192, 1), [64, 128], "overflow must stay 1:2");

        // Multi-server scaling (`live_servers = 4`): each server holds floor/4.
        assert_eq!(run(&equal, 4, 4), [4, 0], "4 servers hold floor/4 each");
        assert_eq!(run(&equal, 32, 4), [16, 16], "hot share splits evenly");
    }

    // Catches `Held::admit` failing to track incremental worker/affinity loads
    // atomically across admissions, or failing to release load on completion,
    // cancellation, or guard drop.
    #[test]
    fn admit_tracks_worker_load_across_completion_and_cancellation() {
        let held = Held::new(9);
        let org = OrgId("alpha".to_owned());
        let target = FuturesTarget {
            org: org.clone(),
            sampler: SamplerId(Uuid::now_v7()),
            clone_id: 0,
        };
        let cap = NonZeroU32::new(2).expect("2 is positive");
        let two = [
            SamplerCandidate {
                id: WorkerId(Uuid::from_u128(10)),
                max_engine_calls: cap,
            },
            SamplerCandidate {
                id: WorkerId(Uuid::from_u128(20)),
                max_engine_calls: cap,
            },
        ];
        let placement = Placement {
            affinity: target.sampler.0,
            candidates: &two,
            live_servers: 1,
        };
        let admit = |seq: u64| {
            let Admitted::Accepted {
                id,
                worker_idx,
                finish,
                ..
            } = held
                .admit(&target, seq, [seq as u8; 32], placement, Ok(()), None)
                .expect("admit sample")
            else {
                panic!("fresh sample must be accepted");
            };
            (id, worker_idx.expect("worker selected"), finish)
        };
        let mut accepted: Vec<_> = (0..4_u64).map(admit).collect();
        let chosen: Vec<usize> = accepted.iter().map(|(_, idx, _)| *idx).collect();
        assert_eq!(
            chosen,
            vec![0, 0, 1, 1],
            "admit must fill rank-1 to capacity (2) before spilling to rank-2"
        );

        // Release both primary slots (one via completion, one via cancellation)
        // and one secondary slot so rank-1 has 2 free slots and rank-2 has 1:
        // seq 4 and 5 must both refill rank-1, and seq 6 must then spill to
        // rank-2 (failing if either release failed or a guard dropped early).
        let (id0, _, finish0) = accepted.remove(0);
        let (id1, _, finish1) = accepted.remove(0);
        let (id2, _, finish2) = accepted.remove(0);
        finish0.complete(HeldOutcome::Complete(Box::default()));
        finish2.complete(HeldOutcome::Complete(Box::default()));
        let cancel = held.cancel(&org, id1).expect("cancel pending sample");
        assert!(
            matches!(cancel, CancelOutcome::Cancelled { worker: Some(worker) } if worker == two[0].id),
            "cancel must report the assigned primary worker"
        );
        let mut finish1 = Some(finish1);
        for seq in 4..6_u64 {
            let entry = admit(seq);
            assert_eq!(
                entry.1, 0,
                "completed and cancelled samples must immediately free primary capacity"
            );
            accepted.push(entry);
            // Drop the cancelled sample's guard while worker 0 holds an active
            // slot (`seq 4`) so a double-decrement bug would undercount load
            // and keep `seq 6` on worker 0 instead of spilling to worker 1.
            if seq == 4 {
                drop(finish1.take());
            }
        }
        let overflow = admit(6);
        assert_eq!(
            overflow.1, 1,
            "once rank-1 refills to capacity, the next sample must spill to rank-2"
        );
        accepted.push(overflow);

        drop((id0, id2, accepted));
        let empty = {
            let state = held.state.lock();
            state.worker_loads.is_empty() && state.affinity_loads.is_empty()
        };
        assert!(
            empty,
            "releasing every guard must zero out incremental load maps"
        );
    }
}
