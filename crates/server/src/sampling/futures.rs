//! Per-target completion queues for `retrieve_futures`, held in memory on the
//! target's rendezvous home server, with `Started` entries replicated from
//! every holder to up to `STARTED_REPLICAS` ranked remote peers (RF 3 on
//! clusters with 3 or more servers).

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Arc;
use std::time::Instant;

use metrl_types::{OrgId, RequestId, ServerId};
use parking_lot::Mutex;
use tokio::sync::watch;

use super::held::{
    FuturesTarget, MAX_SAMPLES_PER_ORG, SAMPLE_TTL, TargetSample, TargetSampleState,
};

/// Bounds the per-queue deduplication set for long-lived sampling clients.
const MAX_COMPLETED_MEMORY: usize = 16 * 1024;

/// Bounds unread completion events retained per queue for clients that never
/// call `retrieve_futures`.
const MAX_EVENTS_PER_QUEUE: usize = MAX_SAMPLES_PER_ORG * 4;

/// Maximum per-org queues kept in memory on one server.
const MAX_QUEUES_PER_ORG: usize = 1024;

/// Maximum queues across all orgs kept in memory on one server.
const MAX_QUEUES: usize = 16 * 1024;

/// Maximum 15-bit cursor epoch so every encoded cursor stays within signed
/// 64-bit bounds (`<= i64::MAX`).
const MAX_EPOCH: u16 = 0x7FFF;

/// Upper bound on any valid `retrieve_futures` cursor (signed 64-bit max,
/// matching [`MAX_EPOCH`] in the upper 15 bits).
pub const MAX_PREV_CURSOR: u64 =
    ((MAX_EPOCH as u64) << 48) | ((u32::MAX as u64) << 16) | (u16::MAX as u64);

/// Terminal state of a completed sample reported by `retrieve_futures`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CompletionState {
    Finished { payload_size: u64 },
    Failed,
}

/// A single completed (finished or failed) sample reported by
/// `retrieve_futures`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FutureCompletion {
    pub id: RequestId,
    pub state: CompletionState,
}

struct CursorEvent {
    cursor: u64,
    completion: FutureCompletion,
    expires: Instant,
}

struct CompletedEntry {
    id: RequestId,
    seq: u64,
}

/// One `retrieve_futures` answer: completions after `prev_cursor` and the new
/// cursor (always `>= prev_cursor`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FuturesBatch {
    pub completions: Vec<FutureCompletion>,
    pub cursor: u64,
}

/// Lifecycle notification sent to the target's home (or backup) server.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SampleEvent {
    Started,
    Finished { payload_size: u64 },
    Failed,
}

/// Which target samples `ListTargetSamples` should return.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ListScope {
    /// Locally held samples only (used by remote holder liveness probes).
    HeldOnly,
    /// Locally held samples plus non-holder backup entries and remote unread
    /// completion events (used by hydration).
    HeldAndBackups,
}

/// Scope of a `DropSamples` call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum DropScope {
    /// Holder `observe()` expiry cleanup: clear backup `in_flight` entries
    /// only, keeping unread completion events intact for clients that have not
    /// polled.
    InFlightOnly,
    /// Client-acknowledged `retrieved_request_ids`: clear `in_flight`, remove
    /// matching unread completion events, record ids as completed, and drop
    /// held payloads.
    Acked,
}

/// Inputs collected from peers to hydrate or re-hydrate a target queue.
pub(super) struct HydrateInput {
    pub(super) prev_cursor: u64,
    pub(super) samples: Vec<TargetSample>,
    pub(super) dead_tags: HashSet<u32>,
    pub(super) dropped: HashSet<RequestId>,
    pub(super) live_members: Vec<ServerId>,
    /// True only when every live peer answered without transient errors.
    pub(super) complete: bool,
}

/// Result of checking a target's queue once before sleeping.
pub(super) enum PollStep {
    Ready(FuturesBatch),
    Wait {
        /// Subscribed while holding the queue lock so notifications published
        /// after [`Queues::poll`] returns never miss a wakeup.
        changed: watch::Receiver<u64>,
        cursor: u64,
        /// Unique remote holder tags with in-flight samples to probe.
        remote_holders: Vec<u32>,
    },
}

struct InFlight {
    holder_tag: u32,
    expires: Instant,
}

/// Encodes a 63-bit monotonic cursor `(epoch << 48) | (owner_tag << 16) | seq`.
/// Embedding the server's Postgres-unique `tag` makes cursors globally
/// collision-free across servers, while keeping the monotonic epoch in the
/// high bits ensures every home switch advances strictly above `prev_cursor`
/// regardless of tag ordering.
fn encode_cursor(epoch: u16, owner_tag: u32, seq: u16) -> u64 {
    (u64::from(epoch & MAX_EPOCH) << 48) | (u64::from(owner_tag) << 16) | u64::from(seq)
}

fn cursor_epoch(cursor: u64) -> u16 {
    ((cursor >> 48) & u64::from(MAX_EPOCH)) as u16
}

fn cursor_owner(cursor: u64) -> u32 {
    ((cursor >> 16) & u64::from(u32::MAX)) as u32
}

struct Queue {
    /// Monotonic 15-bit epoch in the upper cursor bits; 0 until the first
    /// hydration establishes an active epoch `>= 1`.
    epoch: u16,
    /// This server's unique tag, embedded in bits 16..47 of every cursor.
    owner_tag: u32,
    /// Per-epoch sequence in the low 16 bits; rolls over by incrementing
    /// `epoch` until `epoch == MAX_EPOCH`, after which `cursor` increments
    /// monotonically across the low 48 bits without wrapping or going backward.
    seq: u16,
    /// Latest cursor issued by (or hydrated onto) this queue.
    cursor: u64,
    events: VecDeque<CursorEvent>,
    /// Samples currently running (or backed up here) for this target, mapped to
    /// their holder server's tag and TTL.
    in_flight: HashMap<RequestId, InFlight>,
    /// Number of `in_flight` entries per holder tag, keeping insertion and
    /// remote-holder listing O(1) per holder.
    holder_counts: HashMap<u32, usize>,
    /// Recently completed ids with insertion sequence, preventing duplicate
    /// entries when `NotifySample`, hydration, and holder probes race while
    /// allowing safe re-insertion if an unread event is evicted on overflow.
    completed: HashMap<RequestId, u64>,
    completed_order: VecDeque<CompletedEntry>,
    next_completed_seq: u64,
    /// Whether all live peers answered the latest hydration cleanly.
    hydrated: bool,
    /// Sorted set of live servers seen during the latest hydration, so cluster
    /// membership changes trigger a re-hydration.
    live_members: Vec<ServerId>,
    changed: watch::Sender<u64>,
    touched: Instant,
}

impl Queue {
    fn new(owner_tag: u32) -> Self {
        let (changed, _) = watch::channel(0_u64);
        Self {
            epoch: 0,
            owner_tag,
            seq: 0,
            cursor: 0,
            events: VecDeque::new(),
            in_flight: HashMap::new(),
            holder_counts: HashMap::new(),
            completed: HashMap::new(),
            completed_order: VecDeque::new(),
            next_completed_seq: 0,
            hydrated: false,
            live_members: Vec::new(),
            changed,
            touched: Instant::now(),
        }
    }

    fn cursor(&self) -> u64 {
        self.cursor
    }

    fn is_saturated(&self) -> bool {
        self.epoch == MAX_EPOCH && self.seq == u16::MAX
    }

    fn wake(&self) {
        self.changed
            .send_modify(|version| *version = version.wrapping_add(1));
    }

    fn dec_holder(&mut self, holder_tag: u32) {
        if let Some(count) = self.holder_counts.get_mut(&holder_tag) {
            *count -= 1;
            if *count == 0 {
                self.holder_counts.remove(&holder_tag);
            }
        }
    }

    fn remove_in_flight(&mut self, id: &RequestId) {
        if let Some(prev) = self.in_flight.remove(id) {
            self.dec_holder(prev.holder_tag);
        }
    }

    fn sweep(&mut self, now: Instant) {
        let counts = &mut self.holder_counts;
        self.in_flight.retain(|_, entry| {
            let keep = entry.expires > now;
            if !keep && let Some(count) = counts.get_mut(&entry.holder_tag) {
                *count -= 1;
                if *count == 0 {
                    counts.remove(&entry.holder_tag);
                }
            }
            keep
        });
        self.events.retain(|event| event.expires > now);
    }

    fn record_completed(&mut self, id: RequestId) -> bool {
        if self.completed.contains_key(&id) {
            return false;
        }
        self.next_completed_seq = self.next_completed_seq.wrapping_add(1);
        let seq = self.next_completed_seq;
        self.completed.insert(id, seq);
        self.completed_order.push_back(CompletedEntry { id, seq });
        while self.completed_order.len() > MAX_COMPLETED_MEMORY {
            if let Some(oldest) = self.completed_order.pop_front()
                && self.completed.get(&oldest.id) == Some(&oldest.seq)
            {
                self.completed.remove(&oldest.id);
            }
        }
        true
    }

    fn append_event(&mut self, completion: FutureCompletion, expires: Instant) {
        if self.is_saturated() {
            // At `MAX_EPOCH` with `seq` exhausted, increment the low 48 bits
            // directly instead of resetting `seq` or switching owner bits so
            // cursors never move backwards.
            self.cursor = self.cursor.saturating_add(1).min(MAX_PREV_CURSOR);
        } else {
            if self.seq == u16::MAX {
                self.epoch += 1;
                self.seq = 0;
            }
            self.seq += 1;
            self.cursor = encode_cursor(self.epoch, self.owner_tag, self.seq);
        }
        let cursor = self.cursor;
        self.events.push_back(CursorEvent {
            cursor,
            completion,
            expires,
        });
        while self.events.len() > MAX_EVENTS_PER_QUEUE {
            if let Some(evicted) = self.events.pop_front() {
                // Dropping an unread completion must not leave it marked as
                // completed; forcing re-hydration lets the next poll recover it
                // from its holder if still present.
                self.completed.remove(&evicted.completion.id);
                self.hydrated = false;
            }
        }
    }

    fn push(&mut self, completion: FutureCompletion, now: Instant) -> bool {
        if !self.record_completed(completion.id) {
            return false;
        }
        self.append_event(completion, now + SAMPLE_TTL);
        true
    }

    fn reepoch(&mut self, prev_cursor: u64) -> bool {
        let existing: Vec<CursorEvent> = self.events.drain(..).collect();
        let max_epoch = self.epoch.max(cursor_epoch(prev_cursor));
        if max_epoch >= MAX_EPOCH {
            // Epoch space is exhausted: keep the caller's cursor floor and
            // increment monotonically on the low 48 bits so a smaller
            // `owner_tag` never produces a cursor `<= prev_cursor`.
            self.epoch = MAX_EPOCH;
            self.seq = u16::MAX;
            self.cursor = self.cursor.max(prev_cursor).min(MAX_PREV_CURSOR);
        } else {
            // Advance past both our own epoch and the caller's epoch so every
            // completion after a home switch or A -> C -> A flap carries a
            // strictly monotonic cursor above `prev_cursor`, and a cursor from
            // another server can never collide with ours.
            self.epoch = max_epoch + 1;
            self.seq = 0;
            self.cursor = encode_cursor(self.epoch, self.owner_tag, 0);
        }
        let had = !existing.is_empty();
        for event in existing {
            self.append_event(event.completion, event.expires);
        }
        had
    }

    fn trim(&mut self, prev_cursor: u64) {
        while self
            .events
            .front()
            .is_some_and(|event| event.cursor <= prev_cursor)
        {
            self.events.pop_front();
        }
    }

    fn insert_in_flight(&mut self, id: RequestId, holder_tag: u32, now: Instant) -> bool {
        if self.completed.contains_key(&id) {
            return false;
        }
        let entry = InFlight {
            holder_tag,
            expires: now + SAMPLE_TTL,
        };
        if let Some(prev) = self.in_flight.insert(id, entry) {
            self.dec_holder(prev.holder_tag);
        }
        let count = self.holder_counts.entry(holder_tag).or_insert(0);
        let new_holder = *count == 0;
        *count += 1;
        new_holder
    }

    fn apply(&mut self, id: RequestId, holder_tag: u32, event: SampleEvent) {
        let now = Instant::now();
        self.touched = now;
        let woke = match event {
            SampleEvent::Started => self.insert_in_flight(id, holder_tag, now),
            SampleEvent::Finished { payload_size } => {
                self.remove_in_flight(&id);
                self.push(
                    FutureCompletion {
                        id,
                        state: CompletionState::Finished { payload_size },
                    },
                    now,
                )
            }
            SampleEvent::Failed => {
                self.remove_in_flight(&id);
                self.push(
                    FutureCompletion {
                        id,
                        state: CompletionState::Failed,
                    },
                    now,
                )
            }
        };
        if woke {
            self.wake();
        }
    }

    fn needs_reepoch(&self, prev_cursor: u64) -> bool {
        self.epoch == 0
            || prev_cursor > self.cursor
            || (!self.is_saturated()
                && prev_cursor > 0
                && cursor_owner(prev_cursor) != self.owner_tag)
    }

    fn needs_hydration(&self, prev_cursor: u64, live_members: &[ServerId]) -> bool {
        !self.hydrated || self.needs_reepoch(prev_cursor) || self.live_members != live_members
    }

    fn mark_unhydrated(&mut self) {
        self.hydrated = false;
    }

    fn hydrate(&mut self, input: HydrateInput) {
        let now = Instant::now();
        self.touched = now;
        self.sweep(now);
        // Record every acknowledged sample id before re-epoching or absorbing
        // samples so a new home never re-delivers it if a backup missed
        // `DropSamples`. Non-sample ids (`sample_tag().is_none()`) are ignored
        // so malformed `retrieved_request_ids` cannot churn `completed`.
        if !input.dropped.is_empty() {
            for &id in &input.dropped {
                if id.sample_tag().is_some() {
                    self.remove_in_flight(&id);
                    self.record_completed(id);
                }
            }
            self.events
                .retain(|event| !input.dropped.contains(&event.completion.id));
        }
        // Mark hydration state before `reepoch`/`push` so any event-cap
        // eviction inside `append_event` leaves `hydrated = false`.
        self.hydrated = input.complete;
        let mut woke = if self.needs_reepoch(input.prev_cursor) {
            self.reepoch(input.prev_cursor)
        } else {
            self.trim(input.prev_cursor);
            false
        };
        for sample in input.samples {
            if input.dropped.contains(&sample.id) {
                continue;
            }
            match sample.state {
                TargetSampleState::Finished { payload_size } => {
                    self.remove_in_flight(&sample.id);
                    woke |= self.push(
                        FutureCompletion {
                            id: sample.id,
                            state: CompletionState::Finished { payload_size },
                        },
                        now,
                    );
                }
                TargetSampleState::Failed => {
                    self.remove_in_flight(&sample.id);
                    woke |= self.push(
                        FutureCompletion {
                            id: sample.id,
                            state: CompletionState::Failed,
                        },
                        now,
                    );
                }
                TargetSampleState::Pending => {
                    if input.dead_tags.contains(&sample.holder_tag) {
                        self.remove_in_flight(&sample.id);
                        woke |= self.push(
                            FutureCompletion {
                                id: sample.id,
                                state: CompletionState::Failed,
                            },
                            now,
                        );
                    } else {
                        woke |= self.insert_in_flight(sample.id, sample.holder_tag, now);
                    }
                }
            }
        }
        // Any pre-existing backup entry whose holder is already dead fails now.
        let dead_ids: Vec<RequestId> = self
            .in_flight
            .iter()
            .filter(|(_, entry)| input.dead_tags.contains(&entry.holder_tag))
            .map(|(id, _)| *id)
            .collect();
        for id in dead_ids {
            self.remove_in_flight(&id);
            woke |= self.push(
                FutureCompletion {
                    id,
                    state: CompletionState::Failed,
                },
                now,
            );
        }
        self.live_members = input.live_members;
        if woke {
            self.wake();
        }
    }

    fn poll(&mut self, prev_cursor: u64) -> PollStep {
        let now = Instant::now();
        self.touched = now;
        self.sweep(now);
        self.trim(prev_cursor);
        let completions: Vec<FutureCompletion> = self
            .events
            .iter()
            .filter(|event| event.cursor > prev_cursor)
            .map(|event| event.completion.clone())
            .collect();
        let cursor = self.cursor().max(prev_cursor);
        if completions.is_empty() {
            let mut remote_holders: Vec<u32> = self
                .holder_counts
                .keys()
                .copied()
                .filter(|&tag| tag != self.owner_tag)
                .collect();
            remote_holders.sort_unstable();
            PollStep::Wait {
                changed: self.changed.subscribe(),
                cursor,
                remote_holders,
            }
        } else {
            PollStep::Ready(FuturesBatch {
                completions,
                cursor,
            })
        }
    }

    fn in_flight_ids_for(&mut self, holder_tag: u32) -> Vec<RequestId> {
        self.sweep(Instant::now());
        self.in_flight
            .iter()
            .filter(|(_, entry)| entry.holder_tag == holder_tag)
            .map(|(id, _)| *id)
            .collect()
    }

    fn reconcile_holder(
        &mut self, holder_tag: u32, snapshot: &[RequestId], live_samples: Option<Vec<TargetSample>>,
    ) {
        let now = Instant::now();
        let mut woke = false;
        match live_samples {
            None => {
                for &id in snapshot {
                    let tracked = self
                        .in_flight
                        .get(&id)
                        .is_some_and(|entry| entry.holder_tag == holder_tag);
                    if tracked {
                        self.remove_in_flight(&id);
                        woke |= self.push(
                            FutureCompletion {
                                id,
                                state: CompletionState::Failed,
                            },
                            now,
                        );
                    }
                }
            }
            Some(samples) => {
                let by_id: HashMap<RequestId, TargetSampleState> = samples
                    .iter()
                    .filter(|sample| sample.holder_tag == holder_tag)
                    .map(|sample| (sample.id, sample.state))
                    .collect();
                for &id in snapshot {
                    let tracked = self
                        .in_flight
                        .get(&id)
                        .is_some_and(|entry| entry.holder_tag == holder_tag);
                    if !tracked {
                        continue;
                    }
                    match by_id.get(&id) {
                        Some(TargetSampleState::Pending) => {}
                        Some(TargetSampleState::Finished { payload_size }) => {
                            self.remove_in_flight(&id);
                            woke |= self.push(
                                FutureCompletion {
                                    id,
                                    state: CompletionState::Finished {
                                        payload_size: *payload_size,
                                    },
                                },
                                now,
                            );
                        }
                        Some(TargetSampleState::Failed) | None => {
                            self.remove_in_flight(&id);
                            woke |= self.push(
                                FutureCompletion {
                                    id,
                                    state: CompletionState::Failed,
                                },
                                now,
                            );
                        }
                    }
                }
                // Absorb any finished/failed samples on this holder whose
                // `Started`/`Finished` notifications went to an older home
                // during CDC lag.
                for sample in samples {
                    if sample.holder_tag != holder_tag {
                        continue;
                    }
                    match sample.state {
                        TargetSampleState::Pending => {}
                        TargetSampleState::Finished { payload_size } => {
                            self.remove_in_flight(&sample.id);
                            woke |= self.push(
                                FutureCompletion {
                                    id: sample.id,
                                    state: CompletionState::Finished { payload_size },
                                },
                                now,
                            );
                        }
                        TargetSampleState::Failed => {
                            self.remove_in_flight(&sample.id);
                            woke |= self.push(
                                FutureCompletion {
                                    id: sample.id,
                                    state: CompletionState::Failed,
                                },
                                now,
                            );
                        }
                    }
                }
            }
        }
        if woke {
            self.wake();
        }
    }

    fn clear_in_flight(&mut self, ids: &[RequestId]) {
        for id in ids {
            self.remove_in_flight(id);
        }
    }

    fn drop_samples(&mut self, ids: &[RequestId]) {
        for &id in ids {
            if id.sample_tag().is_some() {
                self.remove_in_flight(&id);
                self.record_completed(id);
            }
        }
        if !self.events.is_empty() {
            let dropped: HashSet<RequestId> = ids.iter().copied().collect();
            self.events
                .retain(|event| !dropped.contains(&event.completion.id));
        }
    }

    /// Lists non-holder in-flight backup entries plus unread completion events
    /// whose holder is another server (`holder_tag != owner_tag`), so a
    /// higher-ranked server that joins or resumes after this queue converted a
    /// dead holder's sample into an unread event can still hydrate that
    /// completion while local-holder state stays authoritative in `Held`.
    fn list_backups(&mut self) -> Vec<TargetSample> {
        self.sweep(Instant::now());
        let mut samples: Vec<TargetSample> = self
            .in_flight
            .iter()
            .filter(|(_, entry)| entry.holder_tag != self.owner_tag)
            .map(|(id, entry)| {
                TargetSample {
                    id: *id,
                    holder_tag: entry.holder_tag,
                    state: TargetSampleState::Pending,
                }
            })
            .collect();
        for event in &self.events {
            let id = event.completion.id;
            if self.in_flight.contains_key(&id) {
                continue;
            }
            let Some(holder_tag) = id.sample_tag() else {
                continue;
            };
            if holder_tag == self.owner_tag {
                continue;
            }
            let state = match event.completion.state {
                CompletionState::Finished { payload_size } => {
                    TargetSampleState::Finished { payload_size }
                }
                CompletionState::Failed => TargetSampleState::Failed,
            };
            samples.push(TargetSample {
                id,
                holder_tag,
                state,
            });
        }
        samples
    }

    fn is_empty(&self) -> bool {
        self.events.is_empty() && self.in_flight.is_empty() && self.completed.is_empty()
    }

    fn is_live(&self, now: Instant) -> bool {
        now.saturating_duration_since(self.touched) < SAMPLE_TTL
    }
}

/// In-memory completion queues and backup in-flight entries held on this
/// server.
#[derive(Clone)]
pub(super) struct Queues {
    owner_tag: u32,
    queues: Arc<Mutex<HashMap<FuturesTarget, Queue>>>,
}

impl Queues {
    pub(super) fn new(owner_tag: u32) -> Self {
        Self {
            owner_tag,
            queues: Arc::default(),
        }
    }

    /// Applies a `Started`, `Finished`, or `Failed` lifecycle notification.
    pub(super) fn notify(
        &self, target: &FuturesTarget, id: RequestId, holder_tag: u32, event: SampleEvent,
    ) {
        let mut queues = self.queues.lock();
        get_or_insert(
            &mut queues,
            target,
            self.owner_tag,
            MAX_QUEUES_PER_ORG,
            MAX_QUEUES,
        )
        .apply(id, holder_tag, event);
    }

    /// Whether this server needs to hydrate `target` from peers before serving
    /// `prev_cursor` (first poll here, home failover/flap, incomplete earlier
    /// hydration, or cluster membership change).
    pub(super) fn needs_hydration(
        &self, target: &FuturesTarget, prev_cursor: u64, live_members: &[ServerId],
    ) -> bool {
        self.queues
            .lock()
            .get(target)
            .is_none_or(|queue| queue.needs_hydration(prev_cursor, live_members))
    }

    /// Merges samples discovered across live peers and backup entries, rebasing
    /// cursors into a fresh generation on home failover so completions are
    /// never hidden behind an earlier home's cursor.
    pub(super) fn hydrate(&self, target: &FuturesTarget, input: HydrateInput) {
        let mut queues = self.queues.lock();
        get_or_insert(
            &mut queues,
            target,
            self.owner_tag,
            MAX_QUEUES_PER_ORG,
            MAX_QUEUES,
        )
        .hydrate(input);
    }

    /// Trims acknowledged events up to `prev_cursor` and either returns ready
    /// completions or hands back a watch receiver plus remote holder tags to
    /// probe.
    pub(super) fn poll(&self, target: &FuturesTarget, prev_cursor: u64) -> PollStep {
        let mut queues = self.queues.lock();
        get_or_insert(
            &mut queues,
            target,
            self.owner_tag,
            MAX_QUEUES_PER_ORG,
            MAX_QUEUES,
        )
        .poll(prev_cursor)
    }

    /// Snapshots in-flight ids tracked for `holder_tag` before a probe RPC so
    /// samples admitted concurrently with the probe are never false-failed.
    pub(super) fn in_flight_ids_for(
        &self, target: &FuturesTarget, holder_tag: u32,
    ) -> Vec<RequestId> {
        self.queues
            .lock()
            .get_mut(target)
            .map_or_else(Vec::new, |queue| queue.in_flight_ids_for(holder_tag))
    }

    /// Applies a liveness probe result for `holder_tag` against `snapshot`.
    /// `None` means the holder is dead, failing tracked samples in `snapshot`;
    /// `Some(samples)` reconciles finished/failed/missing entries and absorbs
    /// any CDC-lagged completions.
    pub(super) fn reconcile_holder(
        &self, target: &FuturesTarget, holder_tag: u32, snapshot: &[RequestId],
        live_samples: Option<Vec<TargetSample>>,
    ) {
        if let Some(queue) = self.queues.lock().get_mut(target) {
            queue.reconcile_holder(holder_tag, snapshot, live_samples);
        }
    }

    /// Clears tracked/backup in-flight entries without touching queued events.
    pub(super) fn clear_in_flight(&self, target: &FuturesTarget, ids: &[RequestId]) {
        if ids.is_empty() {
            return;
        }
        if let Some(queue) = self.queues.lock().get_mut(target) {
            queue.clear_in_flight(ids);
        }
    }

    /// Drops tracked/backup in-flight entries and unread queued events for
    /// client-acknowledged ids, recording them as completed so a later
    /// hydration cannot re-deliver an entry from a peer that missed cleanup.
    pub(super) fn drop_samples(&self, target: &FuturesTarget, ids: &[RequestId]) {
        if ids.is_empty() {
            return;
        }
        if let Some(queue) = self.queues.lock().get_mut(target) {
            queue.drop_samples(ids);
        }
    }

    /// Lists in-flight backup entries and remote-holder unread completion
    /// events held here for `target`.
    pub(super) fn list_backups(&self, target: &FuturesTarget) -> Vec<TargetSample> {
        self.queues
            .lock()
            .get_mut(target)
            .map_or_else(Vec::new, Queue::list_backups)
    }

    /// Removes `target` if it holds no events, in-flight entries, or completed
    /// memory (used after empty non-blocking polls to avoid retaining probed
    /// `cloned_sampler_id` entries). Returns `true` when an empty queue was
    /// removed.
    pub(super) fn remove_if_empty(&self, target: &FuturesTarget) -> bool {
        let mut queues = self.queues.lock();
        if queues.get(target).is_some_and(Queue::is_empty) {
            queues.remove(target);
            true
        } else {
            false
        }
    }

    /// Marks `target` unhydrated so the next poll re-pulls from live peers,
    /// acting as a pull safety net if a push notification to home failed
    /// transiently.
    pub(super) fn mark_unhydrated(&self, target: &FuturesTarget) {
        if let Some(queue) = self.queues.lock().get_mut(target) {
            queue.mark_unhydrated();
        }
    }

    /// Drops expired queues and expired in-flight entries.
    pub(super) fn expire(&self) {
        let now = Instant::now();
        let mut queues = self.queues.lock();
        queues.retain(|_, queue| {
            queue.sweep(now);
            queue.is_live(now)
        });
    }
}

/// Returns `target`'s queue, inserting one if absent while enforcing both the
/// per-org cap and the global cap. When the global cap is hit, evicts the
/// oldest queue belonging to the org holding the most queues so a noisy tenant
/// cannot evict a quiet tenant's active queue.
fn get_or_insert<'a>(
    queues: &'a mut HashMap<FuturesTarget, Queue>, target: &FuturesTarget, owner_tag: u32,
    max_per_org: usize, max_global: usize,
) -> &'a mut Queue {
    if !queues.contains_key(target) {
        let now = Instant::now();
        let org_count = queues
            .keys()
            .filter(|existing| existing.org == target.org)
            .count();
        if org_count >= max_per_org || queues.len() >= max_global {
            queues.retain(|_, queue| queue.is_live(now));
        }
        let org_count = queues
            .keys()
            .filter(|existing| existing.org == target.org)
            .count();
        if org_count >= max_per_org
            && let Some(oldest) = queues
                .iter()
                .filter(|(existing, _)| existing.org == target.org)
                .min_by_key(|(_, queue)| queue.touched)
                .map(|(existing, _)| existing.clone())
        {
            queues.remove(&oldest);
        }
        if queues.len() >= max_global
            && let Some(victim) = heaviest_org_oldest(queues)
        {
            queues.remove(&victim);
        }
        queues.insert(target.clone(), Queue::new(owner_tag));
    }
    queues
        .get_mut(target)
        .expect("target was just confirmed or inserted")
}

/// Picks the oldest queue owned by whichever org holds the most queues (ties
/// broken toward the older queue).
fn heaviest_org_oldest(queues: &HashMap<FuturesTarget, Queue>) -> Option<FuturesTarget> {
    let mut counts: HashMap<&OrgId, usize> = HashMap::new();
    for existing in queues.keys() {
        *counts.entry(&existing.org).or_default() += 1;
    }
    queues
        .iter()
        .max_by(|(a_key, a_queue), (b_key, b_queue)| {
            counts[&a_key.org]
                .cmp(&counts[&b_key.org])
                .then_with(|| b_queue.touched.cmp(&a_queue.touched))
        })
        .map(|(key, _)| key.clone())
}

#[cfg(test)]
mod tests {
    use std::time::{Duration, SystemTime};

    use metrl_types::SamplerId;
    use uuid::Uuid;

    use super::*;

    fn target(org: &str, clone_id: u64) -> FuturesTarget {
        FuturesTarget {
            org: OrgId(org.to_owned()),
            sampler: SamplerId(Uuid::now_v7()),
            clone_id,
        }
    }

    // Catches cross-server epoch collisions when both C and A start at gen 1
    // (client missed C's response, polled A at gen 1, then returned to C) as
    // well as A -> C -> A home flapping and monotonicity across tag ordering.
    #[test]
    fn owner_tagged_cursors_prevent_cross_server_epoch_collision_and_keep_monotonicity() {
        let tag_a = 100_u32;
        let tag_c = 5_u32; // Intentionally lower than tag_a to verify gen beats tag.
        let queues_c = Queues::new(tag_c);
        let target = target("alpha", 0);
        let member_a = ServerId(Uuid::now_v7());
        let member_c = ServerId(Uuid::now_v7());
        let on_c = RequestId::sample(SystemTime::now(), tag_c, 0);
        let on_dead = RequestId::sample(SystemTime::now(), 2, 0);

        // C hydrates at gen 1 and appends an event, then its HTTP reply to the
        // client times out (so the client still holds prev_cursor = 0).
        queues_c.hydrate(
            &target,
            HydrateInput {
                prev_cursor: 0,
                samples: vec![TargetSample {
                    id: on_c,
                    holder_tag: tag_c,
                    state: TargetSampleState::Finished { payload_size: 42 },
                }],
                dead_tags: HashSet::new(),
                dropped: HashSet::new(),
                live_members: vec![member_a, member_c],
                complete: true,
            },
        );

        // Client fails over to A, which also starts at gen 1 and returns
        // cursor (gen=1, owner=tag_a, seq=1). Then client returns to C with
        // A's cursor. Even though gen == 1 on both servers, owner_tag differs,
        // so C must re-epoch to gen 2 and deliver `on_c` instead of trimming
        // it.
        let cursor_from_a = encode_cursor(1, tag_a, 1);
        assert!(
            queues_c.needs_hydration(&target, cursor_from_a, &[member_a, member_c]),
            "a cursor minted by another server at the same gen must force re-hydration"
        );
        queues_c.hydrate(
            &target,
            HydrateInput {
                prev_cursor: cursor_from_a,
                samples: vec![TargetSample {
                    id: on_dead,
                    holder_tag: 2,
                    state: TargetSampleState::Pending,
                }],
                dead_tags: HashSet::from([2]),
                dropped: HashSet::new(),
                live_members: vec![member_a, member_c],
                complete: true,
            },
        );
        let PollStep::Ready(batch) = queues_c.poll(&target, cursor_from_a) else {
            panic!("expected undelivered completion on C plus dead holder failure");
        };
        assert_eq!(batch.cursor, encode_cursor(2, tag_c, 2));
        assert!(
            batch.cursor > cursor_from_a,
            "gen 2 with lower tag_c must still sit strictly above gen 1 with higher tag_a"
        );
        assert_eq!(
            batch.completions,
            vec![
                FutureCompletion {
                    id: on_c,
                    state: CompletionState::Finished { payload_size: 42 },
                },
                FutureCompletion {
                    id: on_dead,
                    state: CompletionState::Failed,
                },
            ]
        );
    }

    // Catches same-server u16::MAX sequence rollover spuriously triggering
    // re-hydration or breaking trim ordering.
    #[test]
    fn same_server_seq_rollover_stays_monotonic_without_rehydration() {
        let tag = 77_u32;
        let queues = Queues::new(tag);
        let target = target("alpha", 0);
        let member = ServerId(Uuid::now_v7());
        let first = RequestId::sample(SystemTime::now(), tag, 0);
        let second = RequestId::sample(SystemTime::now(), tag, 1);

        queues.hydrate(
            &target,
            HydrateInput {
                prev_cursor: 0,
                samples: Vec::new(),
                dead_tags: HashSet::new(),
                dropped: HashSet::new(),
                live_members: vec![member],
                complete: true,
            },
        );
        {
            let mut map = queues.queues.lock();
            map.get_mut(&target).expect("hydrated queue").seq = u16::MAX - 1;
        }
        queues.notify(
            &target,
            first,
            tag,
            SampleEvent::Finished { payload_size: 10 },
        );
        let prev = encode_cursor(1, tag, u16::MAX);
        queues.notify(
            &target,
            second,
            tag,
            SampleEvent::Finished { payload_size: 20 },
        );
        assert!(
            !queues.needs_hydration(&target, prev, &[member]),
            "rolling over u16::MAX on the same server must not trigger re-hydration"
        );
        let PollStep::Ready(batch) = queues.poll(&target, prev) else {
            panic!("expected rolled-over completion");
        };
        assert_eq!(batch.cursor, encode_cursor(2, tag, 1));
        assert!(batch.cursor > prev);
        assert_eq!(batch.completions.len(), 1);
        assert_eq!(batch.completions[0].id, second);
    }

    // Catches holder probes false-failing a sample admitted concurrently with
    // the ListTargetSamples RPC.
    #[test]
    fn reconcile_holder_only_fails_ids_from_pre_probe_snapshot() {
        let queues = Queues::new(9);
        let target = target("alpha", 0);
        let member = ServerId(Uuid::now_v7());
        let old_id = RequestId::sample(SystemTime::now(), 5, 0);
        let new_id = RequestId::sample(SystemTime::now(), 5, 1);

        queues.hydrate(
            &target,
            HydrateInput {
                prev_cursor: 0,
                samples: Vec::new(),
                dead_tags: HashSet::new(),
                dropped: HashSet::new(),
                live_members: vec![member],
                complete: true,
            },
        );
        queues.notify(&target, old_id, 5, SampleEvent::Started);
        let snapshot = queues.in_flight_ids_for(&target, 5);
        assert_eq!(snapshot, vec![old_id]);

        // Admitted while the probe RPC was in flight; absent from the reply.
        queues.notify(&target, new_id, 5, SampleEvent::Started);
        queues.reconcile_holder(&target, 5, &snapshot, Some(Vec::new()));

        let PollStep::Ready(batch) = queues.poll(&target, 0) else {
            panic!("expected old_id to be failed");
        };
        assert_eq!(
            batch.completions,
            vec![FutureCompletion {
                id: old_id,
                state: CompletionState::Failed,
            }],
            "concurrently admitted new_id must not be failed by an earlier probe snapshot"
        );
        assert_eq!(
            queues.in_flight_ids_for(&target, 5),
            vec![new_id],
            "new_id must remain in flight"
        );
    }

    // Catches global queue cap eviction unfairly dropping a quiet org's active
    // queue instead of trimming the heaviest org.
    #[test]
    fn global_cap_evicts_from_heaviest_org_not_quiet_org() {
        let mut queues = HashMap::new();
        let now = Instant::now();
        let quiet = target("quiet", 0);
        let noisy_old = target("noisy", 0);
        let noisy_new = target("noisy", 1);
        let newcomer = target("other", 0);

        let mut quiet_q = Queue::new(1);
        quiet_q.touched = now;
        let mut noisy_old_q = Queue::new(1);
        noisy_old_q.touched = now + Duration::from_secs(10);
        let mut noisy_new_q = Queue::new(1);
        noisy_new_q.touched = now + Duration::from_secs(60);

        queues.insert(quiet.clone(), quiet_q);
        queues.insert(noisy_old.clone(), noisy_old_q);
        queues.insert(noisy_new.clone(), noisy_new_q);

        get_or_insert(&mut queues, &newcomer, 1, 10, 3);
        assert!(
            queues.contains_key(&quiet),
            "quiet org's older queue must survive when noisy org holds more queues"
        );
        assert!(
            !queues.contains_key(&noisy_old),
            "heaviest org's oldest queue must be evicted first"
        );
        assert!(queues.contains_key(&noisy_new));
        assert!(queues.contains_key(&newcomer));
    }

    // Catches queue event overflow leaving evicted unread completions marked
    // in `completed`, which would block future hydration from re-delivering
    // them.
    #[test]
    fn event_overflow_unmarks_evicted_ids_and_clears_hydrated() {
        let queues = Queues::new(11);
        let target = target("alpha", 0);
        let member = ServerId(Uuid::now_v7());
        queues.hydrate(
            &target,
            HydrateInput {
                prev_cursor: 0,
                samples: Vec::new(),
                dead_tags: HashSet::new(),
                dropped: HashSet::new(),
                live_members: vec![member],
                complete: true,
            },
        );
        let total = MAX_EVENTS_PER_QUEUE + 3;
        let ids: Vec<RequestId> = (0..total)
            .map(|seq| RequestId::sample(SystemTime::now(), 11, seq as u64))
            .collect();
        for &id in &ids {
            queues.notify(&target, id, 11, SampleEvent::Finished { payload_size: 1 });
        }
        assert!(
            queues.needs_hydration(&target, 0, &[member]),
            "overflowing unread events must clear hydrated so the next poll re-pulls"
        );
        // Re-hydrating with the evicted first id must re-deliver it instead of
        // deduplicating it away.
        queues.hydrate(
            &target,
            HydrateInput {
                prev_cursor: 0,
                samples: vec![TargetSample {
                    id: ids[0],
                    holder_tag: 11,
                    state: TargetSampleState::Finished { payload_size: 1 },
                }],
                dead_tags: HashSet::new(),
                dropped: HashSet::new(),
                live_members: vec![member],
                complete: true,
            },
        );
        assert!(
            queues.needs_hydration(&target, 0, &[member]),
            "evicting an unread event during hydrate must keep the queue unhydrated"
        );
        let PollStep::Ready(batch) = queues.poll(&target, 0) else {
            panic!("expected completions after re-hydration");
        };
        assert!(
            batch.completions.iter().any(|item| item.id == ids[0]),
            "evicted unread completion must be re-delivered when re-hydrated"
        );
    }

    // Catches backwards cursors when `epoch` saturates at `MAX_EPOCH`
    // (`0x7FFF`): both same-server `seq` rollover and failover to a server with
    // a smaller `owner_tag` must continue emitting strictly increasing cursors
    // `<= i64::MAX`.
    #[test]
    fn max_epoch_saturation_stays_monotonic_across_rollover_and_smaller_tag_failover() {
        let target = FuturesTarget {
            org: OrgId("alpha".to_owned()),
            sampler: SamplerId(Uuid::now_v7()),
            clone_id: 0,
        };
        let home_a = ServerId(Uuid::now_v7());
        let home_b = ServerId(Uuid::now_v7());
        let members = vec![home_a, home_b];

        // Start a queue on server A (tag = 200) at MAX_EPOCH, seq = u16::MAX -
        // 1.
        let queues_a = Queues::new(200);
        let start_cursor = encode_cursor(MAX_EPOCH, 200, u16::MAX - 1);
        queues_a.hydrate(
            &target,
            HydrateInput {
                prev_cursor: start_cursor,
                samples: Vec::new(),
                dead_tags: HashSet::new(),
                dropped: HashSet::new(),
                live_members: members.clone(),
                complete: true,
            },
        );
        let first_id = RequestId::sample(SystemTime::now(), 200, 1);
        let second_id = RequestId::sample(SystemTime::now(), 200, 2);
        queues_a.notify(
            &target,
            first_id,
            200,
            SampleEvent::Finished { payload_size: 1 },
        );
        queues_a.notify(
            &target,
            second_id,
            200,
            SampleEvent::Finished { payload_size: 1 },
        );
        let PollStep::Ready(batch_a) = queues_a.poll(&target, start_cursor) else {
            panic!("expected completions after MAX_EPOCH rollover");
        };
        assert_eq!(batch_a.completions.len(), 2);
        assert!(
            batch_a.cursor > start_cursor && batch_a.cursor <= MAX_PREV_CURSOR,
            "same-server rollover at MAX_EPOCH must advance cursor monotonically"
        );

        // Fail over to server B with a SMALLER tag (tag = 50 < 200).
        let queues_b = Queues::new(50);
        let third_id = RequestId::sample(SystemTime::now(), 50, 3);
        queues_b.hydrate(
            &target,
            HydrateInput {
                prev_cursor: batch_a.cursor,
                samples: vec![TargetSample {
                    id: third_id,
                    holder_tag: 50,
                    state: TargetSampleState::Finished { payload_size: 2 },
                }],
                dead_tags: HashSet::new(),
                dropped: HashSet::new(),
                live_members: members.clone(),
                complete: true,
            },
        );
        let PollStep::Ready(batch_b) = queues_b.poll(&target, batch_a.cursor) else {
            panic!("expected completion after smaller-tag failover at MAX_EPOCH");
        };
        assert_eq!(batch_b.completions.len(), 1);
        assert_eq!(batch_b.completions[0].id, third_id);
        assert!(
            batch_b.cursor > batch_a.cursor && batch_b.cursor <= MAX_PREV_CURSOR,
            "smaller-tag failover at MAX_EPOCH must produce cursor strictly > prev_cursor"
        );
        assert!(
            !queues_b.needs_hydration(&target, batch_b.cursor, &members),
            "follow-up poll on the same saturated home must not re-hydrate unnecessarily"
        );
    }

    // Catches losing unread remote-holder completions when a higher-ranked
    // server joins or resumes and hydrates from this backup queue, leaking
    // local-holder `in_flight` or `events` entries out of `list_backups`,
    // re-delivering an acknowledged id after a missed backup `DropSamples`,
    // and retaining expired unread events indefinitely.
    #[test]
    fn list_backups_exposes_remote_unread_events_until_dropped() {
        let local_tag = 30_u32;
        let remote_tag = 10_u32;
        let queues = Queues::new(local_tag);
        let target = target("alpha", 0);
        let member = ServerId(Uuid::now_v7());
        let remote_failed = RequestId::sample(SystemTime::now(), remote_tag, 0);
        let remote_finished = RequestId::sample(SystemTime::now(), remote_tag, 1);
        let local_started = RequestId::sample(SystemTime::now(), local_tag, 2);
        let local_finished = RequestId::sample(SystemTime::now(), local_tag, 3);

        queues.notify(&target, remote_failed, remote_tag, SampleEvent::Failed);
        queues.notify(
            &target,
            remote_finished,
            remote_tag,
            SampleEvent::Finished { payload_size: 42 },
        );
        queues.notify(&target, local_started, local_tag, SampleEvent::Started);
        queues.notify(
            &target,
            local_finished,
            local_tag,
            SampleEvent::Finished { payload_size: 7 },
        );

        let listed = queues.list_backups(&target);
        assert_eq!(
            listed,
            vec![
                TargetSample {
                    id: remote_failed,
                    holder_tag: remote_tag,
                    state: TargetSampleState::Failed,
                },
                TargetSample {
                    id: remote_finished,
                    holder_tag: remote_tag,
                    state: TargetSampleState::Finished { payload_size: 42 },
                },
            ],
            "list_backups must expose unread remote events and omit local-tag in_flight and events"
        );

        queues.drop_samples(&target, &[remote_failed, remote_finished]);
        assert!(
            queues.list_backups(&target).is_empty(),
            "drop_samples must remove acknowledged unread events from list_backups"
        );

        // Even on a fresh home that first learns of an acknowledged id via
        // `HydrateInput::dropped`, a later re-hydration offering a stale backup
        // event from a peer that missed `DropSamples` must not re-deliver it.
        let fresh_home = Queues::new(40);
        fresh_home.hydrate(
            &target,
            HydrateInput {
                prev_cursor: 0,
                samples: Vec::new(),
                dead_tags: HashSet::from([remote_tag]),
                dropped: HashSet::from([remote_failed]),
                live_members: vec![member],
                complete: true,
            },
        );
        fresh_home.mark_unhydrated(&target);
        fresh_home.hydrate(
            &target,
            HydrateInput {
                prev_cursor: 0,
                samples: vec![TargetSample {
                    id: remote_failed,
                    holder_tag: remote_tag,
                    state: TargetSampleState::Failed,
                }],
                dead_tags: HashSet::from([remote_tag]),
                dropped: HashSet::new(),
                live_members: vec![member],
                complete: true,
            },
        );
        assert!(
            matches!(fresh_home.poll(&target, 0), PollStep::Wait { .. }),
            "acknowledged ids recorded on hydrate must suppress late re-delivery"
        );

        // Unread completion events expire past SAMPLE_TTL during sweep so
        // unacknowledged 410 failures do not linger indefinitely on non-home
        // queues while other traffic refreshes `touched`.
        let mut queue = Queue::new(local_tag);
        queue.apply(remote_failed, remote_tag, SampleEvent::Failed);
        assert_eq!(
            queue.list_backups().len(),
            1,
            "fresh unread remote event must be listed before SAMPLE_TTL"
        );
        queue.sweep(Instant::now() + SAMPLE_TTL + Duration::from_secs(1));
        assert!(
            queue.list_backups().is_empty(),
            "unread completion events must expire once SAMPLE_TTL elapses"
        );

        let mut empty = Queue::new(local_tag);
        empty.drop_samples(&[RequestId(Uuid::now_v7())]);
        assert!(
            empty.is_empty(),
            "non-sample ids in retrieved_request_ids must not populate completed memory"
        );
    }
}
