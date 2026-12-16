---- MODULE SamplingFutures ----
EXTENDS Naturals, Sequences, FiniteSets, TLC

\* Multi-server `retrieve_futures` RF=3 rendezvous queue protocol:
\*   - Rendezvous home routing (`Servers = {1, 2, 3}`, rank 1 > 2 > 3) with
\*     transient routing flaps (`MaxFlaps`), server pauses/resumes preserving
\*     stale in-memory queues and held samples (`PauseServer`/`ResumeServer`),
\*     and up to `MaxCrash` server kills.
\*   - Concurrent `Started` replication (`tokio::join!` with sample execution)
\*     to up to `StartedReplicas` (2) remote peers = RF 3 alongside holder,
\*     recording exact `acked_backups` on the held sample.
\*   - Terminal `Finished`/`Failed` notification to the first reachable ranked
\*     server, keeping backup `in_flight` entries live until client
\*     `retrieved_request_ids` (`DropSamples`) or `observe()` expiry sweep.
\*   - Owner-tagged monotonic cursors `(epoch, owner_tag, seq)` with monotonic
\*     low-bit increment after `MAX_EPOCH` saturation (even across failover to
\*     a server with a smaller `owner_tag`).
\*   - Failover `ListTargetSamples` hydration (including remote-holder unread
\*     queue events when the holder is dead, while live holders stay
\*     authoritative over stale peer backups), async remote holder probing with
\*     pre-probe snapshot reconciliation (`reconcile_holder`), unread event
\*     eviction unmarking `completed` + forcing re-hydration, and empty non-zero
\*     timeout `mark_unhydrated` pull safety net.
\*
\* Source mapping:
\*   crates/server/src/sampling/futures.rs -> AppendOne, PushCompletion, Reepoch,
\*                                            HydrateQueue, ReconcileHolder, PollQueue,
\*                                            DropAckedSample
\*   crates/server/src/sampling/service.rs -> SubmitSample, NotifyStarted, FinishSample,
\*                                            NotifyTerminal, Poll, DropRetrieved,
\*                                            ProbeStart, ProbeComplete, ObserveExpire
\*   crates/server/src/sampling/held.rs    -> sHolder, sState, sAckedBackups, ObserveExpire
\*   crates/server/src/sampling/peer.rs    -> AllowNotifyDrop (`notify_sample_drop`)
\*   crates/server/src/peer.rs             -> PauseServer, ResumeServer (`peer::stay`)

CONSTANTS
    Servers,                           \* {1, 2, 3}, rank 1 > 2 > 3
    Samples,                           \* {r1} or {r1, r2}
    MaxEpoch,                          \* 2 (small bound so saturation is reachable)
    MaxSeq,                            \* 2 (small bound so seq rollover is reachable)
    MaxEvents,                         \* 2 (or 1 in SamplingFuturesEvict.cfg)
    StartedReplicas,                   \* 2 (up to 2 remote peers + holder = RF 3)
    MaxCrash,                          \* 0..2
    MaxPause,                          \* 0..1 (SIGSTOP + expired row + SIGCONT with stale state)
    MaxFlaps,                          \* 0..2 (bounded non-home polls for A -> B -> A flaps)
    AllowNotifyDrop,                   \* TRUE: remote NotifySample RPCs may drop transiently
    EnableProbe,                       \* TRUE: model async remote holder probe gap
    EnableObserveExpire,               \* TRUE: model held sample expiry + observe() backup drop
    \* Negative-check guard flags (all TRUE in Metrl):
    CheckMarkUnhydratedOnEmptyTimeout, \* local_retrieve_futures: empty non-zero timeout marks unhydrated
    JoinStartedBeforeTerminal,         \* run_sample: join notify_started with worker execution
    KeepBackupsUntilAckOrExpire,       \* notify_terminal: keep backup in_flight until ack or observe() expiry
    CheckPreProbeSnapshot,             \* Queue::reconcile_holder: only fail pre-probe snapshot
    CheckCursorSaturation,             \* Queue: monotonic low-bit saturation at MAX_EPOCH
    CheckEvictUnmarksCompleted,        \* Queue::append_event: eviction removes id from completed & clears hydrated
    CheckHydrateListsUnreadEvents,     \* Queue::list_backups: expose remote-holder unread queue events for hydrate
    CheckDropClearsUnreadEvents        \* DropSamples(Acked): remove acked unread events and record completed

\* Packed cursor encoding matching `encode_cursor(epoch, owner_tag, seq)`.
\* Initial server tags are 1 |-> 3, 2 |-> 2, 3 |-> 1 so failover 1 -> 2 moves
\* to a SMALLER owner_tag; TagMod = 8 leaves headroom 5..7 below MaxPrevCursor.
SeqMod == MaxSeq + 1
TagMod == 8
EpochStride == TagMod * SeqMod
EncodeCursor(e, t, q) == e * EpochStride + t * SeqMod + q
CursorEpoch(c) == c \div EpochStride
CursorOwner(c) == (c \div SeqMod) % TagMod
MaxPrevCursor == EncodeCursor(MaxEpoch, TagMod - 1, MaxSeq)

Min(a, b) == IF a <= b THEN a ELSE b
Max(a, b) == IF a >= b THEN a ELSE b

MinSet(S) == CHOOSE x \in S : \A y \in S : x <= y
Home(S) == MinSet(S)

\* Initial tags: server 1 -> 3, server 2 -> 2, server 3 -> 1.
InitTag == [s \in Servers |-> 4 - s]

\* Deterministic sequence of all Samples for folding into queues.
RECURSIVE SetToSeq(_)
SetToSeq(S) ==
    IF S = {} THEN <<>>
    ELSE LET x == CHOOSE y \in S : TRUE
         IN <<x>> \o SetToSeq(S \ {x})

SampleSeq == SetToSeq(Samples)

\* Top `k` elements of `S` in rank order (smallest server id first).
RECURSIVE TopK(_, _)
TopK(S, k) ==
    IF S = {} \/ k = 0 THEN {}
    ELSE LET best == MinSet(S)
         IN {best} \cup TopK(S \ {best}, k - 1)

IsSaturated(e, q) == (e = MaxEpoch /\ q = MaxSeq)

EmptyInFlight == [r \in Samples |-> 0]

EmptyQueue == [
    epoch |-> 0,
    seq |-> 0,
    cursor |-> 0,
    hydrated |-> FALSE,
    liveMembers |-> {},
    inFlight |-> EmptyInFlight,
    completed |-> {},
    events |-> <<>>
]

VARIABLES
    \* Cluster liveness & tags
    alive,              \* SUBSET Servers
    paused,             \* SUBSET Servers (disjoint from alive; stale q and held kept)
    deadTags,           \* SUBSET (1..4)
    crashes,            \* 0..MaxCrash
    pauses,             \* 0..MaxPause
    flaps,              \* 0..MaxFlaps (non-home polls modeling transient routing disagreement)
    \* Per-sample holder state
    sHolder,            \* [Samples -> Servers \cup {0}]
    sHolderTag,         \* [Samples -> 0..4]
    sState,             \* [Samples -> {"init", "pending", "finished", "failed", "dropped", "expired"}]
    sStartedDone,       \* [Samples -> BOOLEAN]
    sAckedBackups,      \* [Samples -> SUBSET Servers]
    sTermSent,          \* [Samples -> BOOLEAN]
    sPendingStarted,    \* [Samples -> SUBSET Servers] (delayed Started RPCs when ~JoinStartedBeforeTerminal)
    sMissedDrop,        \* [Samples -> SUBSET Servers] (servers paused when DropRetrieved ran)
    \* Per-server completion queues
    q,                  \* [Servers -> QueueRecord]
    \* Async remote holder probe state
    probeActive,        \* BOOLEAN
    probeHome,          \* Servers \cup {0}
    probeTag,           \* 0..4
    probeSnapshot,      \* SUBSET Samples
    probeDead,          \* BOOLEAN
    probeObserved,      \* [Samples -> {"none", "pending", "finished", "failed"}]
    \* Client polling state & safety monitors
    clientCursor,       \* 0..MaxPrevCursor
    clientDelivered,    \* [Samples -> {"none", "finished", "failed"}]
    clientAcked,        \* [Samples -> {"none", "finished", "failed"}] (delivered state when acked)
    cursorViolated,     \* BOOLEAN
    falseFailViolated,  \* BOOLEAN
    spuriousFailViolated \* BOOLEAN

vars == <<
    alive, paused, deadTags, crashes, pauses, flaps,
    sHolder, sHolderTag, sState, sStartedDone, sAckedBackups, sTermSent, sPendingStarted, sMissedDrop,
    q,
    probeActive, probeHome, probeTag, probeSnapshot, probeDead, probeObserved,
    clientCursor, clientDelivered, clientAcked,
    cursorViolated, falseFailViolated, spuriousFailViolated
>>

\* ==================== PURE QUEUE HELPERS (futures.rs) ====================

RECURSIVE TrimEvents(_, _)
TrimEvents(ev, prevC) ==
    IF Len(ev) = 0 THEN <<>>
    ELSE IF Head(ev).cursor <= prevC THEN TrimEvents(Tail(ev), prevC)
    ELSE ev

AppendOne(Q, ownerTag, item) ==
    LET sat == IsSaturated(Q.epoch, Q.seq)
        nextEpoch ==
            IF sat THEN MaxEpoch
            ELSE IF Q.seq = MaxSeq THEN Min(Q.epoch + 1, MaxEpoch)
            ELSE Q.epoch
        nextSeq ==
            IF sat THEN IF CheckCursorSaturation THEN MaxSeq ELSE 1
            ELSE IF Q.seq = MaxSeq THEN 1
            ELSE Q.seq + 1
        nextCursor ==
            IF sat /\ CheckCursorSaturation
            THEN Min(Q.cursor + 1, MaxPrevCursor)
            ELSE EncodeCursor(nextEpoch, ownerTag, nextSeq)
        rawEvents == Append(Q.events, [cursor |-> nextCursor, id |-> item.id, state |-> item.state])
        evicted == Len(rawEvents) > MaxEvents
        evictedId == Head(rawEvents).id
        finalEvents == IF evicted THEN Tail(rawEvents) ELSE rawEvents
        finalCompleted ==
            IF evicted /\ CheckEvictUnmarksCompleted
            THEN Q.completed \ {evictedId}
            ELSE Q.completed
        finalHydrated ==
            IF evicted /\ CheckEvictUnmarksCompleted
            THEN FALSE
            ELSE Q.hydrated
    IN [Q EXCEPT
           !.epoch = nextEpoch,
           !.seq = nextSeq,
           !.cursor = nextCursor,
           !.events = finalEvents,
           !.completed = finalCompleted,
           !.hydrated = finalHydrated]

RECURSIVE AppendAll(_, _, _)
AppendAll(Q, ownerTag, items) ==
    IF Len(items) = 0 THEN Q
    ELSE AppendAll(AppendOne(Q, ownerTag, Head(items)), ownerTag, Tail(items))

PushCompletion(Q, ownerTag, r, st) ==
    IF r \in Q.completed THEN Q
    ELSE AppendOne([Q EXCEPT !.completed = Q.completed \cup {r}], ownerTag, [id |-> r, state |-> st])

InsertInFlight(Q, r, hTag) ==
    IF r \in Q.completed THEN Q
    ELSE [Q EXCEPT !.inFlight = [Q.inFlight EXCEPT ![r] = hTag]]

RemoveInFlight(Q, r) ==
    [Q EXCEPT !.inFlight = [Q.inFlight EXCEPT ![r] = 0]]

RECURSIVE RemoveEvent(_, _)
RemoveEvent(ev, r) ==
    IF Len(ev) = 0 THEN <<>>
    ELSE IF Head(ev).id = r THEN RemoveEvent(Tail(ev), r)
    ELSE <<Head(ev)>> \o RemoveEvent(Tail(ev), r)

HasQueueState(Q) ==
    Q.epoch > 0 \/ Q.completed /= {} \/ Len(Q.events) > 0 \/ \E x \in Samples : Q.inFlight[x] /= 0

DropAckedSample(Q, r, forceRecord) ==
    [Q EXCEPT
        !.inFlight = [Q.inFlight EXCEPT ![r] = 0],
        !.events = IF CheckDropClearsUnreadEvents THEN RemoveEvent(Q.events, r) ELSE Q.events,
        !.completed =
            IF CheckDropClearsUnreadEvents /\ (forceRecord \/ HasQueueState(Q))
            THEN Q.completed \cup {r}
            ELSE Q.completed]

ApplyEvent(Q, ownerTag, r, hTag, ev) ==
    IF ev = "started" THEN InsertInFlight(Q, r, hTag)
    ELSE PushCompletion(RemoveInFlight(Q, r), ownerTag, r, ev)

NeedsReepoch(Q, ownerTag, prevC) ==
    \/ Q.epoch = 0
    \/ prevC > Q.cursor
    \/ ((~CheckCursorSaturation \/ ~IsSaturated(Q.epoch, Q.seq))
        /\ prevC > 0
        /\ CursorOwner(prevC) /= ownerTag)

NeedsHydration(Q, ownerTag, prevC, liveSet) ==
    ~Q.hydrated \/ NeedsReepoch(Q, ownerTag, prevC) \/ Q.liveMembers /= liveSet

Reepoch(Q, ownerTag, prevC) ==
    LET existing == [i \in 1..Len(Q.events) |-> [id |-> Q.events[i].id, state |-> Q.events[i].state]]
        maxE == Max(Q.epoch, CursorEpoch(prevC))
        baseQ ==
            IF maxE >= MaxEpoch /\ CheckCursorSaturation THEN
                [Q EXCEPT
                    !.epoch = MaxEpoch,
                    !.seq = MaxSeq,
                    !.cursor = Min(Max(Q.cursor, prevC), MaxPrevCursor),
                    !.events = <<>>]
            ELSE
                LET nextE == Min(maxE + 1, MaxEpoch)
                IN [Q EXCEPT
                       !.epoch = nextE,
                       !.seq = 0,
                       !.cursor = EncodeCursor(nextE, ownerTag, 0),
                       !.events = <<>>]
    IN AppendAll(baseQ, ownerTag, existing)

HasUnreadRemoteEvent(p, r) ==
    \E i \in 1..Len(q[p].events) : q[p].events[i].id = r

\* What all live servers report for sample `r` during `ListTargetSamples` hydration.
\* Live holder's authoritative state takes precedence over any backup; non-holder
\* unread queue events normalize to `"failed"` and apply only when the holder tag
\* is dead (`merge_hydrated_backups` in `service.rs`).
HydrateOneSample(Q, ownerTag, r, liveSet, deadT) ==
    LET holderAlive == (sHolder[r] \in liveSet)
        backupPeers == {p \in liveSet : q[p].inFlight[r] /= 0 /\ q[p].inFlight[r] /= InitTag[p]}
        hasBackup == backupPeers /= {}
        backupTag == IF hasBackup THEN q[MinSet(backupPeers)].inFlight[r] ELSE 0
        deadUnreadPeers == {
            p \in liveSet :
                /\ CheckHydrateListsUnreadEvents
                /\ sHolder[r] /= p
                /\ sHolderTag[r] \in deadT
                /\ HasUnreadRemoteEvent(p, r)
        }
        hasDeadUnread == deadUnreadPeers /= {}
        ownTag == Q.inFlight[r]
    IN IF holderAlive THEN
           IF sState[r] \in {"finished", "failed"} THEN
               PushCompletion(RemoveInFlight(Q, r), ownerTag, r, sState[r])
           ELSE IF sState[r] = "pending" THEN
               InsertInFlight(Q, r, sHolderTag[r])
           ELSE Q
       ELSE IF hasBackup THEN
           IF backupTag \in deadT
           THEN PushCompletion(RemoveInFlight(Q, r), ownerTag, r, "failed")
           ELSE InsertInFlight(Q, r, backupTag)
       ELSE IF hasDeadUnread THEN
           PushCompletion(RemoveInFlight(Q, r), ownerTag, r, "failed")
       ELSE IF ownTag /= 0 /\ ownTag \in deadT THEN
           PushCompletion(RemoveInFlight(Q, r), ownerTag, r, "failed")
       ELSE Q

RECURSIVE HydrateSamples(_, _, _, _, _)
HydrateSamples(Q, ownerTag, seq, liveSet, deadT) ==
    IF Len(seq) = 0 THEN Q
    ELSE HydrateSamples(
             HydrateOneSample(Q, ownerTag, Head(seq), liveSet, deadT),
             ownerTag, Tail(seq), liveSet, deadT)

\* Marks `hydrated = TRUE` before `Reepoch`/`HydrateSamples` (matching `Queue::hydrate`
\* in `futures.rs`), so any unread event eviction inside `AppendOne` leaves
\* `hydrated = FALSE` for immediate re-hydration on the next poll.
HydrateQueue(Q, ownerTag, prevC, liveSet, deadT) ==
    LET seeded == [Q EXCEPT !.hydrated = TRUE, !.liveMembers = liveSet]
        base == IF NeedsReepoch(seeded, ownerTag, prevC)
                THEN Reepoch(seeded, ownerTag, prevC)
                ELSE [seeded EXCEPT !.events = TrimEvents(seeded.events, prevC)]
    IN HydrateSamples(base, ownerTag, SampleSeq, liveSet, deadT)

\* Exact match of `Queue::reconcile_holder` (`futures.rs`).
ReconcileOne(Q, ownerTag, hTag, snap, isDead, obs, r) ==
    LET tracked == (Q.inFlight[r] = hTag)
        inSnap == (r \in snap)
        q1 ==
            IF tracked /\ inSnap THEN
                IF isDead THEN PushCompletion(RemoveInFlight(Q, r), ownerTag, r, "failed")
                ELSE IF obs[r] = "pending" THEN Q
                ELSE IF obs[r] = "finished" THEN PushCompletion(RemoveInFlight(Q, r), ownerTag, r, "finished")
                ELSE PushCompletion(RemoveInFlight(Q, r), ownerTag, r, "failed")
            ELSE Q
    IN IF ~isDead /\ obs[r] \in {"finished", "failed"}
       THEN PushCompletion(RemoveInFlight(q1, r), ownerTag, r, obs[r])
       ELSE q1

RECURSIVE ReconcileAll(_, _, _, _, _, _, _)
ReconcileAll(Q, ownerTag, hTag, snap, isDead, obs, seq) ==
    IF Len(seq) = 0 THEN Q
    ELSE ReconcileAll(
             ReconcileOne(Q, ownerTag, hTag, snap, isDead, obs, Head(seq)),
             ownerTag, hTag, snap, isDead, obs, Tail(seq))

\* Whether `AppendOne` on `Q` wrapped its cursor backwards (`<= Q.cursor` while
\* below `MaxPrevCursor`), or `Reepoch` lowered the queue cursor below `prevC`.
AppendWrapsCursor(Q, ownerTag) ==
    LET sat == IsSaturated(Q.epoch, Q.seq)
        nextEpoch ==
            IF sat THEN MaxEpoch
            ELSE IF Q.seq = MaxSeq THEN Min(Q.epoch + 1, MaxEpoch)
            ELSE Q.epoch
        nextSeq ==
            IF sat THEN IF CheckCursorSaturation THEN MaxSeq ELSE 1
            ELSE IF Q.seq = MaxSeq THEN 1
            ELSE Q.seq + 1
        nextCursor ==
            IF sat /\ CheckCursorSaturation
            THEN Min(Q.cursor + 1, MaxPrevCursor)
            ELSE EncodeCursor(nextEpoch, ownerTag, nextSeq)
    IN Q.cursor < MaxPrevCursor /\ nextCursor <= Q.cursor

ReepochDropsCursor(Q, ownerTag, prevC) ==
    LET maxE == Max(Q.epoch, CursorEpoch(prevC))
        baseCursor ==
            IF maxE >= MaxEpoch /\ CheckCursorSaturation
            THEN Min(Max(Q.cursor, prevC), MaxPrevCursor)
            ELSE EncodeCursor(Min(maxE + 1, MaxEpoch), ownerTag, 0)
    IN baseCursor < prevC \/ baseCursor < Q.cursor
\* Whether any newly added event in `Qafter` vs `Qbefore` emitted `"failed"`
\* for a sample whose holder is alive and still holds it `pending` or `finished`.
HasFalseFail(Qbefore, Qafter) ==
    \E i \in 1..Len(Qafter.events) :
        LET e == Qafter.events[i]
        IN /\ e.state = "failed"
           /\ e.id \notin Qbefore.completed
           /\ sHolder[e.id] \in alive
           /\ sState[e.id] \in {"pending", "finished"}

\* For async `ProbeComplete`: if the probe observed the holder dead while paused
\* (`isDead = TRUE`) and the holder later resumed before `ProbeComplete`, failing
\* samples from the pre-probe `snap` is valid; failing any sample admitted after
\* resume (`e.id \notin snap`) or failing any sample when `~isDead` is a false fail.
HasProbeFalseFail(Qbefore, Qafter, isDead, snap) ==
    \E i \in 1..Len(Qafter.events) :
        LET e == Qafter.events[i]
        IN /\ e.state = "failed"
           /\ e.id \notin Qbefore.completed
           /\ sHolder[e.id] \in alive
           /\ sState[e.id] \in {"pending", "finished"}
           /\ ~(isDead /\ e.id \in snap)

\* Check cursor monotonicity on `AppendOne`: if `Q` is below `MaxPrevCursor`,
\* `nextCursor` must strictly exceed `Q.cursor` (else `TrimEvents` drops events!).
HasCursorWrapOnApply(Q, ownerTag, r, ev) ==
    ev /= "started" /\ r \notin Q.completed /\ AppendWrapsCursor(Q, ownerTag)

\* Check cursor monotonicity across `HydrateQueue` + `ReconcileAll`:
\* `Reepoch` must never lower cursor below `prevC`, and any newly pushed event
\* (not previously in `Q.completed`) must land strictly above `prevC` so
\* `TrimEvents(events, prevC)` can never silently drop it.
HasHydrateCursorViolation(Qbefore, Qafter, ownerTag, prevC, liveSet) ==
    \/ (NeedsHydration(Qbefore, ownerTag, prevC, liveSet)
        /\ NeedsReepoch(Qbefore, ownerTag, prevC)
        /\ ReepochDropsCursor(Qbefore, ownerTag, prevC))
    \/ (\E i \in 1..Len(Qafter.events) :
           LET e == Qafter.events[i]
           IN e.id \notin Qbefore.completed /\ e.cursor <= prevC)
\* Whether any newly added event emitted `"failed"` for a sample that was
\* already delivered to the client as `"finished"` and acknowledged on every
\* live server (excluding samples whose `DropSamples` missed a paused server).
HasSpuriousFailAfterFinished(Qbefore, Qafter) ==
    \E i \in 1..Len(Qafter.events) :
        LET e == Qafter.events[i]
        IN /\ e.state = "failed"
           /\ e.id \notin Qbefore.completed
           /\ clientAcked[e.id] = "finished"
           /\ sMissedDrop[e.id] = {}

\* ==================== INIT & TYPE INVARIANT ====================

QueueRecordOK(Q) ==
    /\ Q.epoch \in 0..MaxEpoch
    /\ Q.seq \in 0..MaxSeq
    /\ Q.cursor \in 0..MaxPrevCursor
    /\ Q.hydrated \in BOOLEAN
    /\ Q.liveMembers \subseteq Servers
    /\ Q.inFlight \in [Samples -> 0..4]
    /\ Q.completed \subseteq Samples
    /\ Len(Q.events) <= MaxEvents
    /\ \A i \in 1..Len(Q.events) :
           /\ Q.events[i].cursor \in 0..MaxPrevCursor
           /\ Q.events[i].id \in Samples
           /\ Q.events[i].state \in {"finished", "failed"}

TypeOK ==
    /\ alive \subseteq Servers
    /\ alive /= {}
    /\ paused \subseteq Servers
    /\ alive \cap paused = {}
    /\ deadTags \subseteq (1..4)
    /\ crashes \in 0..MaxCrash
    /\ pauses \in 0..MaxPause
    /\ flaps \in 0..MaxFlaps
    /\ sHolder \in [Samples -> Servers \cup {0}]
    /\ sHolderTag \in [Samples -> 0..4]
    /\ sState \in [Samples -> {"init", "pending", "finished", "failed", "dropped", "expired"}]
    /\ sStartedDone \in [Samples -> BOOLEAN]
    /\ sAckedBackups \in [Samples -> SUBSET Servers]
    /\ sTermSent \in [Samples -> BOOLEAN]
    /\ sPendingStarted \in [Samples -> SUBSET Servers]
    /\ sMissedDrop \in [Samples -> SUBSET Servers]
    /\ \A s \in Servers : QueueRecordOK(q[s])
    /\ probeActive \in BOOLEAN
    /\ probeHome \in Servers \cup {0}
    /\ probeTag \in 0..4
    /\ probeSnapshot \subseteq Samples
    /\ probeDead \in BOOLEAN
    /\ probeObserved \in [Samples -> {"none", "pending", "finished", "failed"}]
    /\ clientCursor \in 0..MaxPrevCursor
    /\ clientDelivered \in [Samples -> {"none", "finished", "failed"}]
    /\ clientAcked \in [Samples -> {"none", "finished", "failed"}]
    /\ cursorViolated \in BOOLEAN
    /\ falseFailViolated \in BOOLEAN
    /\ spuriousFailViolated \in BOOLEAN

Init ==
    /\ alive = Servers
    /\ paused = {}
    /\ deadTags = {}
    /\ crashes = 0
    /\ pauses = 0
    /\ flaps = 0
    /\ sHolder = [r \in Samples |-> 0]
    /\ sHolderTag = [r \in Samples |-> 0]
    /\ sState = [r \in Samples |-> "init"]
    /\ sStartedDone = [r \in Samples |-> FALSE]
    /\ sAckedBackups = [r \in Samples |-> {}]
    /\ sTermSent = [r \in Samples |-> FALSE]
    /\ sPendingStarted = [r \in Samples |-> {}]
    /\ sMissedDrop = [r \in Samples |-> {}]
    /\ q = [s \in Servers |-> EmptyQueue]
    /\ probeActive = FALSE
    /\ probeHome = 0
    /\ probeTag = 0
    /\ probeSnapshot = {}
    /\ probeDead = FALSE
    /\ probeObserved = [r \in Samples |-> "none"]
    /\ clientCursor = 0
    /\ clientDelivered = [r \in Samples |-> "none"]
    /\ clientAcked = [r \in Samples |-> "none"]
    /\ cursorViolated = FALSE
    /\ falseFailViolated = FALSE
    /\ spuriousFailViolated = FALSE

\* ==================== ACTIONS ====================

\* 1. Admits sample `r` on live holder server `h` (`Held::admit`).
SubmitSample(r, h) ==
    /\ r \in Samples
    /\ h \in alive
    /\ sState[r] = "init"
    /\ sHolder' = [sHolder EXCEPT ![r] = h]
    /\ sHolderTag' = [sHolderTag EXCEPT ![r] = InitTag[h]]
    /\ sState' = [sState EXCEPT ![r] = "pending"]
    /\ sStartedDone' = [sStartedDone EXCEPT ![r] = FALSE]
    /\ sAckedBackups' = [sAckedBackups EXCEPT ![r] = {}]
    /\ sTermSent' = [sTermSent EXCEPT ![r] = FALSE]
    /\ sPendingStarted' = [sPendingStarted EXCEPT ![r] = {}]
    /\ sMissedDrop' = [sMissedDrop EXCEPT ![r] = {}]
    /\ UNCHANGED <<
           alive, paused, deadTags, crashes, pauses, flaps, q,
           probeActive, probeHome, probeTag, probeSnapshot, probeDead, probeObserved,
           clientCursor, clientDelivered, clientAcked,
           cursorViolated, falseFailViolated, spuriousFailViolated
       >>

\* 2. `notify_started` (`service.rs`): replicates `Started` to up to
\* `StartedReplicas` remote ranked peers plus local when local is home or no
\* remote peer acknowledged.
NotifyStarted(r) ==
    /\ r \in Samples
    /\ sState[r] = "pending"
    /\ ~sStartedDone[r]
    /\ LET h == sHolder[r]
           hTag == sHolderTag[r]
           localIsHome == (h = Home(alive))
           remotes == TopK(alive \ {h}, StartedReplicas)
           ackedChoices == IF AllowNotifyDrop THEN SUBSET remotes ELSE {remotes}
       IN
       /\ h \in alive
       /\ \E acked \in ackedChoices :
              /\ sStartedDone' = [sStartedDone EXCEPT ![r] = TRUE]
              /\ sAckedBackups' = [sAckedBackups EXCEPT ![r] = acked]
              /\ IF JoinStartedBeforeTerminal THEN
                    /\ sPendingStarted' = sPendingStarted
                    /\ q' = [s \in Servers |->
                           IF s \in acked \/ (s = h /\ (localIsHome \/ acked = {}))
                           THEN ApplyEvent(q[s], InitTag[s], r, hTag, "started")
                           ELSE q[s]]
                 ELSE
                    \* Detached spawn bug: remote Started RPCs may land after terminal/drop.
                    /\ sPendingStarted' = [sPendingStarted EXCEPT ![r] = acked]
                    /\ q' = [s \in Servers |->
                           IF s = h /\ (localIsHome \/ acked = {})
                           THEN ApplyEvent(q[s], InitTag[s], r, hTag, "started")
                           ELSE q[s]]
    /\ UNCHANGED <<
           alive, paused, deadTags, crashes, pauses, flaps,
           sHolder, sHolderTag, sState, sTermSent, sMissedDrop,
           probeActive, probeHome, probeTag, probeSnapshot, probeDead, probeObserved,
           clientCursor, clientDelivered, clientAcked,
           cursorViolated, falseFailViolated, spuriousFailViolated
       >>

\* Only enabled when `~JoinStartedBeforeTerminal`: delivers a detached `Started`
\* RPC to peer `p` after it raced with sample completion or `DropSamples`.
DeliverDelayedStarted(r, p) ==
    /\ ~JoinStartedBeforeTerminal
    /\ r \in Samples
    /\ p \in sPendingStarted[r]
    /\ sPendingStarted' = [sPendingStarted EXCEPT ![r] = sPendingStarted[r] \ {p}]
    /\ q' = IF p \in alive
            THEN [q EXCEPT ![p] = ApplyEvent(q[p], InitTag[p], r, sHolderTag[r], "started")]
            ELSE q
    /\ UNCHANGED <<
           alive, paused, deadTags, crashes, pauses, flaps,
           sHolder, sHolderTag, sState, sStartedDone, sAckedBackups, sTermSent, sMissedDrop,
           probeActive, probeHome, probeTag, probeSnapshot, probeDead, probeObserved,
           clientCursor, clientDelivered, clientAcked,
           cursorViolated, falseFailViolated, spuriousFailViolated
       >>

\* 3. Worker finishes sample `r` and publishes terminal outcome in `Held`.
\* With `JoinStartedBeforeTerminal = TRUE`, `tokio::join!` waits for `notify_started`.
FinishSample(r, outcome) ==
    /\ r \in Samples
    /\ outcome \in {"finished", "failed"}
    /\ sHolder[r] \in alive
    /\ sState[r] = "pending"
    /\ (JoinStartedBeforeTerminal => sStartedDone[r])
    /\ sState' = [sState EXCEPT ![r] = outcome]
    /\ UNCHANGED <<
           alive, paused, deadTags, crashes, pauses, flaps,
           sHolder, sHolderTag, sStartedDone, sAckedBackups, sTermSent, sPendingStarted, sMissedDrop, q,
           probeActive, probeHome, probeTag, probeSnapshot, probeDead, probeObserved,
           clientCursor, clientDelivered, clientAcked,
           cursorViolated, falseFailViolated, spuriousFailViolated
       >>

\* 4. `notify_terminal` (`service.rs`): delivers `Finished`/`Failed`
\* to the first reachable ranked server (`Home(alive)`). When `dest /= holder`,
\* holder clears its own local `in_flight` entry.
NotifyTerminal(r, dropped) ==
    /\ r \in Samples
    /\ sHolder[r] \in alive
    /\ sState[r] \in {"finished", "failed"}
    /\ ~sTermSent[r]
    /\ LET h == sHolder[r]
           hTag == sHolderTag[r]
           dest == Home(alive)
       IN
       /\ (dropped => (AllowNotifyDrop /\ dest /= h))
       /\ sTermSent' = [sTermSent EXCEPT ![r] = TRUE]
       /\ cursorViolated' = (cursorViolated \/ (~dropped /\ HasCursorWrapOnApply(q[dest], InitTag[dest], r, sState[r])))
       /\ q' = [s \in Servers |->
              IF ~dropped /\ s = dest THEN
                  ApplyEvent(q[s], InitTag[s], r, hTag, sState[r])
              ELSE IF s = h /\ (dropped \/ dest /= h) THEN
                  RemoveInFlight(q[s], r)
              ELSE IF ~KeepBackupsUntilAckOrExpire /\ s /= dest THEN
                  \* Buggy early backup clear: drops backup RF=3 before client acks.
                  RemoveInFlight(q[s], r)
              ELSE q[s]]
    /\ UNCHANGED <<
           alive, paused, deadTags, crashes, pauses, flaps,
           sHolder, sHolderTag, sState, sStartedDone, sAckedBackups, sPendingStarted, sMissedDrop,
           probeActive, probeHome, probeTag, probeSnapshot, probeDead, probeObserved,
           clientCursor, clientDelivered, clientAcked,
           falseFailViolated, spuriousFailViolated
       >>

\* 5. `local_retrieve_futures` (`service.rs`): hydrates if needed,
\* reconciles local holder, then polls `q[s]` with `clientCursor`.
\* If completions exist, returns them and advances `clientCursor`; if empty
\* (modeling a non-zero poll timeout), marks unhydrated per `CheckMarkUnhydratedOnEmptyTimeout`.
Poll(s) ==
    /\ s \in alive
    /\ (s = Home(alive) \/ flaps < MaxFlaps)
    /\ flaps' = IF s = Home(alive) THEN flaps ELSE flaps + 1
    /\ LET ownerTag == InitTag[s]
           qHydrated ==
               IF NeedsHydration(q[s], ownerTag, clientCursor, alive)
               THEN HydrateQueue(q[s], ownerTag, clientCursor, alive, deadTags)
               ELSE q[s]
           localSnap == {r \in Samples : qHydrated.inFlight[r] = ownerTag}
           localObs == [r \in Samples |->
               IF sHolder[r] = s /\ sState[r] \in {"pending", "finished", "failed"}
               THEN sState[r]
               ELSE "none"]
           qRec == ReconcileAll(qHydrated, ownerTag, ownerTag, localSnap, FALSE, localObs, SampleSeq)
           trimmed == TrimEvents(qRec.events, clientCursor)
           qPolled == [qRec EXCEPT !.events = trimmed]
           outCursor == Max(qPolled.cursor, clientCursor)
           deliveredNow == {trimmed[i].id : i \in 1..Len(trimmed)}
       IN
       /\ falseFailViolated' = (falseFailViolated \/ HasFalseFail(q[s], qRec))
       /\ spuriousFailViolated' = (spuriousFailViolated \/ HasSpuriousFailAfterFinished(q[s], qRec))
       /\ LET hydrateCursorBad == HasHydrateCursorViolation(q[s], qRec, ownerTag, clientCursor, alive)
          IN IF Len(trimmed) > 0 THEN
             /\ cursorViolated' = (cursorViolated \/ hydrateCursorBad \/ outCursor <= clientCursor \/ outCursor > MaxPrevCursor)
             /\ clientCursor' = outCursor
             /\ clientDelivered' = [r \in Samples |->
                    IF r \in deliveredNow
                    THEN LET idx == CHOOSE i \in 1..Len(trimmed) : trimmed[i].id = r
                         IN trimmed[idx].state
                    ELSE clientDelivered[r]]
             /\ q' = [q EXCEPT ![s] = qPolled]
          ELSE
             \* Empty non-zero poll timeout: pull safety net marks unhydrated.
             /\ cursorViolated' = (cursorViolated \/ hydrateCursorBad \/ outCursor < clientCursor \/ outCursor > MaxPrevCursor)
             /\ clientCursor' = outCursor
             /\ UNCHANGED clientDelivered
             /\ q' = [q EXCEPT ![s] =
                    IF CheckMarkUnhydratedOnEmptyTimeout
                    THEN [qPolled EXCEPT !.hydrated = FALSE]
                    ELSE qPolled]
    /\ UNCHANGED <<
           alive, paused, deadTags, crashes, pauses,
           sHolder, sHolderTag, sState, sStartedDone, sAckedBackups, sTermSent, sPendingStarted, sMissedDrop,
           probeActive, probeHome, probeTag, probeSnapshot, probeDead, probeObserved,
           clientAcked
       >>

\* 6. Client acknowledges delivered sample `r` in `retrieved_request_ids`
\* (`drop_retrieved`, `service.rs`): drops payload on holder, clears `in_flight`
\* and unread events across all live peers, and records `r` as completed.
DropRetrieved(s, r) ==
    /\ s \in alive
    /\ (s = Home(alive) \/ flaps < MaxFlaps)
    /\ r \in Samples
    /\ clientDelivered[r] /= "none"
    /\ clientAcked[r] = "none"
    /\ flaps' = IF s = Home(alive) THEN flaps ELSE flaps + 1
    /\ clientAcked' = [clientAcked EXCEPT ![r] = clientDelivered[r]]
    /\ q' = [p \in Servers |->
           IF p \in alive THEN DropAckedSample(q[p], r, p = s) ELSE q[p]]
    /\ sState' = IF sHolder[r] \in alive /\ sState[r] \in {"finished", "failed"}
                 THEN [sState EXCEPT ![r] = "dropped"]
                 ELSE sState
    /\ sAckedBackups' = IF sHolder[r] \in alive /\ sState[r] \in {"finished", "failed"}
                        THEN [sAckedBackups EXCEPT ![r] = {}]
                        ELSE sAckedBackups
    /\ sMissedDrop' = [sMissedDrop EXCEPT ![r] = sMissedDrop[r] \cup paused]
    /\ UNCHANGED <<
           alive, paused, deadTags, crashes, pauses,
           sHolder, sHolderTag, sStartedDone, sTermSent, sPendingStarted,
           probeActive, probeHome, probeTag, probeSnapshot, probeDead, probeObserved,
           clientCursor, clientDelivered,
           cursorViolated, falseFailViolated, spuriousFailViolated
       >>

\* 7. Async remote holder probe (`probe_holders`, `service.rs`).
\* Phase 1 captures pre-probe `snapshot` and calls `ListTargetSamples` on holder.
ProbeStart(s, hTag) ==
    /\ EnableProbe
    /\ ~probeActive
    /\ s \in alive
    /\ (s = Home(alive) \/ MaxFlaps > 0)
    /\ q[s].epoch > 0
    /\ hTag \in {q[s].inFlight[r] : r \in Samples} \ {0, InitTag[s]}
    /\ probeActive' = TRUE
    /\ probeHome' = s
    /\ probeTag' = hTag
    /\ probeSnapshot' = {r \in Samples : q[s].inFlight[r] = hTag}
    /\ LET liveHolders == {p \in alive : InitTag[p] = hTag}
       IN IF hTag \in deadTags \/ liveHolders = {} THEN
             /\ probeDead' = TRUE
             /\ probeObserved' = [r \in Samples |-> "none"]
          ELSE
             LET h == CHOOSE p \in liveHolders : TRUE
             IN /\ probeDead' = FALSE
                /\ probeObserved' = [r \in Samples |->
                       IF sHolder[r] = h /\ sState[r] \in {"pending", "finished", "failed"}
                       THEN sState[r]
                       ELSE "none"]
    /\ UNCHANGED <<
           alive, paused, deadTags, crashes, pauses, flaps,
           sHolder, sHolderTag, sState, sStartedDone, sAckedBackups, sTermSent, sPendingStarted, sMissedDrop, q,
           clientCursor, clientDelivered, clientAcked,
           cursorViolated, falseFailViolated, spuriousFailViolated
       >>

\* Phase 2 applies `reconcile_holder` after concurrent admissions may have landed.
ProbeComplete ==
    /\ probeActive
    /\ probeActive' = FALSE
    /\ probeHome' = 0
    /\ probeTag' = 0
    /\ probeSnapshot' = {}
    /\ probeDead' = FALSE
    /\ probeObserved' = [r \in Samples |-> "none"]
    /\ IF probeHome \in alive THEN
          LET snap == IF CheckPreProbeSnapshot
                      THEN probeSnapshot
                      ELSE {r \in Samples : q[probeHome].inFlight[r] = probeTag}
              qRec == ReconcileAll(
                          q[probeHome], InitTag[probeHome], probeTag,
                          snap, probeDead, probeObserved, SampleSeq)
          IN
          /\ q' = [q EXCEPT ![probeHome] = qRec]
          /\ falseFailViolated' = (falseFailViolated \/ HasProbeFalseFail(q[probeHome], qRec, probeDead, probeSnapshot))
          /\ spuriousFailViolated' = (spuriousFailViolated \/ HasSpuriousFailAfterFinished(q[probeHome], qRec))
       ELSE
          UNCHANGED <<q, falseFailViolated, spuriousFailViolated>>
    /\ UNCHANGED <<
           alive, paused, deadTags, crashes, pauses, flaps,
           sHolder, sHolderTag, sState, sStartedDone, sAckedBackups, sTermSent, sPendingStarted, sMissedDrop,
           clientCursor, clientDelivered, clientAcked, cursorViolated
       >>

\* 8. Periodic `observe()` expires a finished/failed sample (read via
\* `retrieve_future`, cancelled, or TTL) and batch-drops backup `in_flight`
\* entries on `sAckedBackups` (`DropScope::InFlightOnly`), leaving unread
\* completion events intact.
ObserveExpire(r) ==
    /\ EnableObserveExpire
    /\ r \in Samples
    /\ sHolder[r] \in alive
    /\ sState[r] \in {"finished", "failed"}
    /\ sTermSent[r]
    /\ sState' = [sState EXCEPT ![r] = "expired"]
    /\ q' = [p \in Servers |->
           IF p \in alive /\ p \in sAckedBackups[r]
           THEN RemoveInFlight(q[p], r)
           ELSE q[p]]
    /\ sAckedBackups' = [sAckedBackups EXCEPT ![r] = {}]
    /\ UNCHANGED <<
           alive, paused, deadTags, crashes, pauses, flaps,
           sHolder, sHolderTag, sStartedDone, sTermSent, sPendingStarted, sMissedDrop,
           probeActive, probeHome, probeTag, probeSnapshot, probeDead, probeObserved,
           clientCursor, clientDelivered, clientAcked,
           cursorViolated, falseFailViolated, spuriousFailViolated
       >>

\* 9. Server crash: wipes server `s` (its held samples and queue are lost) and
\* records its tag in `deadTags`. Up to `MaxCrash` crashes leave >= 1 server.
CrashServer(s) ==
    /\ s \in alive
    /\ crashes < MaxCrash
    /\ Cardinality(alive) > 1
    /\ alive' = alive \ {s}
    /\ deadTags' = deadTags \cup {InitTag[s]}
    /\ crashes' = crashes + 1
    /\ q' = [q EXCEPT ![s] = EmptyQueue]
    /\ UNCHANGED <<
           paused, pauses, flaps,
           sHolder, sHolderTag, sState, sStartedDone, sAckedBackups, sTermSent, sPendingStarted, sMissedDrop,
           probeActive, probeHome, probeTag, probeSnapshot, probeDead, probeObserved,
           clientCursor, clientDelivered, clientAcked,
           cursorViolated, falseFailViolated, spuriousFailViolated
       >>

\* 10. Server pause (SIGSTOP + expired `servers` row): removes `s` from `alive`
\* and adds its tag to `deadTags` while preserving `q[s]` and its held samples
\* so a later `ResumeServer(s)` re-introduces stale in-memory state.
PauseServer(s) ==
    /\ s \in alive
    /\ pauses < MaxPause
    /\ Cardinality(alive) > 1
    /\ alive' = alive \ {s}
    /\ paused' = paused \cup {s}
    /\ deadTags' = deadTags \cup {InitTag[s]}
    /\ pauses' = pauses + 1
    /\ UNCHANGED <<
           crashes, flaps,
           sHolder, sHolderTag, sState, sStartedDone, sAckedBackups, sTermSent, sPendingStarted, sMissedDrop, q,
           probeActive, probeHome, probeTag, probeSnapshot, probeDead, probeObserved,
           clientCursor, clientDelivered, clientAcked,
           cursorViolated, falseFailViolated, spuriousFailViolated
       >>

\* 11. Server resume (SIGCONT + `peer::stay` renewal with the same server_id and
\* tag): restores `s` to `alive` and clears its tag from `deadTags`, keeping its
\* stale pre-pause `q[s]` and held samples intact.
ResumeServer(s) ==
    /\ s \in paused
    /\ alive' = alive \cup {s}
    /\ paused' = paused \ {s}
    /\ deadTags' = deadTags \ {InitTag[s]}
    /\ UNCHANGED <<
           crashes, pauses, flaps,
           sHolder, sHolderTag, sState, sStartedDone, sAckedBackups, sTermSent, sPendingStarted, sMissedDrop, q,
           probeActive, probeHome, probeTag, probeSnapshot, probeDead, probeObserved,
           clientCursor, clientDelivered, clientAcked,
           cursorViolated, falseFailViolated, spuriousFailViolated
       >>

\* ==================== SPECIFICATIONS ====================

Next ==
    \/ \E r \in Samples, h \in Servers : SubmitSample(r, h)
    \/ \E r \in Samples : NotifyStarted(r)
    \/ \E r \in Samples, p \in Servers : DeliverDelayedStarted(r, p)
    \/ \E r \in Samples, o \in {"finished", "failed"} : FinishSample(r, o)
    \/ \E r \in Samples, d \in BOOLEAN : NotifyTerminal(r, d)
    \/ \E s \in Servers : Poll(s)
    \/ \E s \in Servers, r \in Samples : DropRetrieved(s, r)
    \/ \E s \in Servers, t \in 1..4 : ProbeStart(s, t)
    \/ ProbeComplete
    \/ \E r \in Samples : ObserveExpire(r)
    \/ \E s \in Servers : CrashServer(s)
    \/ \E s \in Servers : PauseServer(s)
    \/ \E s \in Servers : ResumeServer(s)

Spec == Init /\ [][Next]_vars

\* ==================== SAFETY INVARIANTS ====================

\* Every non-empty poll strictly advances `cursor` within `<= MaxPrevCursor`,
\* and empty polls never move `cursor` backwards.
CursorStrictlyMonotonic == ~cursorViolated

\* Neither hydration nor remote holder probing ever marks a sample `Failed`
\* while its holder is alive and still holds it `Pending` or `Finished`.
NoFalseFailureForLiveHolder == ~falseFailViolated

\* Once a sample was delivered as `Finished` and acknowledged, no live server
\* later emits a spurious `Failed` for it (catches delayed `Started` races).
NoSpuriousFailAfterFinished == ~spuriousFailViolated

\* Once a sample's payload was dropped via `DropSamples`, no live server retains
\* a zombie `in_flight` entry for it (catches detached `Started` RPCs landing
\* after `DropSamples` when `JoinStartedBeforeTerminal = FALSE`).
NoZombieInFlightAfterCleanup ==
    \A r \in Samples :
        (sState[r] = "dropped") => \A s \in alive \ sMissedDrop[r] : q[s].inFlight[r] = 0

\* ==================== LIVENESS ====================

\* Liveness spec: every sample is submitted (on any live server) and may suffer
\* crashes (up to MaxCrash) or transient NotifySample drops; fair execution and
\* home polling must eventually deliver a terminal outcome (`finished`/`failed`)
\* for every sample whose `asample` (`Started` replication) completed.
FairnessLive ==
    /\ \A r \in Samples : WF_vars(\E h \in Servers : SubmitSample(r, h))
    /\ \A r \in Samples : WF_vars(NotifyStarted(r))
    /\ \A r \in Samples, p \in Servers : WF_vars(DeliverDelayedStarted(r, p))
    /\ \A r \in Samples : WF_vars(\E o \in {"finished", "failed"} : FinishSample(r, o))
    /\ \A r \in Samples : WF_vars(\E d \in BOOLEAN : NotifyTerminal(r, d))
    /\ WF_vars(\E s \in Servers : Poll(s))
    /\ WF_vars(\E s \in Servers, t \in 1..4 : ProbeStart(s, t))
    /\ WF_vars(ProbeComplete)

SpecLive == Init /\ [][Next]_vars /\ FairnessLive

EventuallyTerminalDelivery ==
    [](\A r \in Samples : sStartedDone[r] => <>(clientDelivered[r] /= "none"))

====
