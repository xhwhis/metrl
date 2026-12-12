//! In-memory sample results held by the server that accepted each sample.

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime};

use error_stack::Report;
use metrl_proto::worker::SampleResponse;
use metrl_telemetry::metric;
use metrl_types::{ErrorCategory, OrgId, RequestId, SamplerId};
use parking_lot::Mutex;
use tokio::sync::watch;

use crate::ServerError;

/// Samples one org may hold, so one org cannot take every slot.
const MAX_SAMPLES_PER_ORG: usize = 1024;

/// Samples this server holds across orgs.
const MAX_SAMPLES: usize = 16 * 1024;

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

struct Sample {
    org: OrgId,
    sampler: SamplerId,
    seq: u64,
    /// SHA-256 of the wire-encoded request, so retries check equality without
    /// retaining prompts in memory for `SAMPLE_TTL`.
    request_hash: [u8; 32],
    /// Changes once, when the sample finishes, which wakes its waiters.
    result: watch::Receiver<SampleResult>,
    expires: Instant,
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
}

impl State {
    fn expire(&mut self) {
        let now = Instant::now();
        self.samples.retain(|_, sample| sample.expires > now);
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

/// Outcome of admitting a sample request into this server's held table.
pub(super) enum Admitted {
    /// A retry of a sample this server already accepted.
    Existing(RequestId),
    /// A newly admitted sample; send its outcome on `finish` when done.
    Accepted {
        id: RequestId,
        finish: watch::Sender<SampleResult>,
    },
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

    /// Drops expired samples and publishes the held-samples gauges. Run on a
    /// timer, so a scrape sees samples finish and expire while none is taken.
    pub(super) fn observe(&self) {
        let mut state = self.state.lock();
        state.expire();
        state.report();
    }

    /// Deduplicates a retry or admits a new sample within this server's limits.
    pub(super) fn admit(
        &self, org: &OrgId, sampler: SamplerId, seq: u64, digest: [u8; 32],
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
            .find(|(_, s)| &s.org == org && s.sampler == sampler && s.seq == seq)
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
        let held = state.samples.values().filter(|s| &s.org == org).count();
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
            .filter(|s| &s.org == org && s.result.borrow().pending())
            .count();
        if share.is_some_and(|share| running >= share) {
            metrics::counter!(metric::ADMISSION_REJECTED_TOTAL, "kind" => "max_sampling_inflight")
                .increment(1);
            return Err(Report::new(ServerError::capacity(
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
                request_hash: digest,
                result,
                expires: Instant::now() + SAMPLE_TTL,
            },
        );
        drop(state);
        Ok(Admitted::Accepted { id, finish })
    }

    /// A sample this server holds, once it finishes or `wait` passes.
    pub(super) async fn local(
        &self, org: &OrgId, id: RequestId, wait: Duration,
    ) -> Result<SampleResult, Report<ServerError>> {
        // Asked by another server for an id this process did not issue: the
        // process that did listened at this address before, so it is gone,
        // and its samples with it.
        if id.sample_tag() != Some(self.tag) {
            return Err(Report::new(ServerError::gone()));
        }
        let mut result = self.lookup(org, id)?;
        match tokio::time::timeout(wait, result.wait_for(|result| !result.pending())).await {
            // A sample that finishes while this waits is read, so it gets the
            // grace period too.
            Ok(Ok(_)) => self.lookup(org, id).map(|result| result.borrow().clone()),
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
        &self, org: &OrgId, id: RequestId,
    ) -> Result<watch::Receiver<SampleResult>, Report<ServerError>> {
        let now = Instant::now();
        let mut state = self.state.lock();
        let result = match state
            .samples
            .get_mut(&id)
            .filter(|sample| sample.org == *org)
        {
            Some(sample) if sample.expires <= now => Err(Report::new(ServerError::gone())),
            Some(sample) => {
                if !sample.result.borrow().pending() {
                    sample.expires = sample.expires.min(now + READ_SAMPLE_TTL);
                }
                Ok(sample.result.clone())
            }
            // No sample expires sooner than `READ_SAMPLE_TTL` after it was
            // issued, so an id this old may name one that expired. Another
            // org's sample reads as not held, so each org gets the same
            // answer for an id whether or not another's sample had it.
            None => {
                let old = id.issued().is_some_and(|issued| {
                    SystemTime::now()
                        .duration_since(issued)
                        .is_ok_and(|age| age >= READ_SAMPLE_TTL)
                });
                Err(Report::new(if old {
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
                seq: 0,
                request_hash: [0; 32],
                result: watch::channel(SampleResult::Pending).1,
                expires,
            };
            held.state.lock().samples.insert(id, sample);
        };
        let kind = async |org: &OrgId, id: RequestId| {
            held.local(org, id, Duration::ZERO)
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
}
