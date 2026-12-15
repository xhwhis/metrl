//! In-memory sample results held by the server that accepted each sample.

use std::collections::HashMap;
use std::mem;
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

use crate::ServerError;

/// Samples one org may hold, so one org cannot take every slot.
pub(super) const MAX_SAMPLES_PER_ORG: usize = 1024;

/// Samples this server holds across orgs.
const MAX_SAMPLES: usize = 16 * 1024;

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
    expired_backups: Vec<ExpiredBackup>,
}

impl State {
    fn expire(&mut self) {
        let now = Instant::now();
        let expired_backups = &mut self.expired_backups;
        self.samples.retain(|&id, sample| {
            if sample.expires > now {
                return true;
            }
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
}

/// Sends a server failure if dropped before [`Self::complete`] runs, so a
/// panicked or aborted sample task never leaves a sample permanently pending.
pub(super) struct PendingGuard {
    finish: Option<watch::Sender<HeldOutcome>>,
}

impl PendingGuard {
    pub(super) fn complete(mut self, result: HeldOutcome) {
        if let Some(finish) = self.finish.take() {
            finish.send_replace(result);
        }
    }
}

impl Drop for PendingGuard {
    fn drop(&mut self) {
        if let Some(finish) = self.finish.take() {
            finish.send_replace(HeldOutcome::Failed {
                category: ErrorCategory::Server,
                message: "the sample ended without a result".to_owned(),
            });
        }
    }
}

/// Outcome of admitting a sample request into this server's held table.
pub(super) enum Admitted {
    /// A retry of a sample this server already accepted.
    Existing(RequestId),
    /// A newly admitted sample; complete `finish` when done.
    Accepted {
        id: RequestId,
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

    /// Deduplicates a retry or admits a new sample within this server's limits.
    pub(super) fn admit(
        &self, target: &FuturesTarget, seq: u64, digest: [u8; 32], worker: Option<WorkerId>,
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
                expires: Instant::now() + SAMPLE_TTL,
                acked_backups: Vec::new(),
            },
        );
        drop(state);
        Ok(Admitted::Accepted {
            id,
            finish: PendingGuard {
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
        let outcome = match state
            .samples
            .get_mut(&id)
            .filter(|sample| sample.org == *org)
        {
            Some(sample) if sample.expires <= now => Ok(CancelOutcome::Gone),
            Some(sample) if !sample.result.borrow().pending() => Ok(CancelOutcome::AlreadyDone),
            Some(sample) => {
                sample.cancel.cancel();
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
        let mut state = self.state.lock();
        let mut dropped = false;
        for id in ids {
            let removable = state.samples.get(id).is_some_and(|sample| {
                sample.org == target.org
                    && sample.sampler == target.sampler
                    && sample.clone_id == target.clone_id
                    && !sample.result.borrow().pending()
            });
            if removable {
                state.samples.remove(id);
                dropped = true;
            }
        }
        if dropped {
            state.report();
        }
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
    use uuid::Uuid;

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
            .admit(&target, 1, [1; 32], None, Ok(()), None)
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
}
