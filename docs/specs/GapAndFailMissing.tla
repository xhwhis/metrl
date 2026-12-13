---- MODULE GapAndFailMissing ----
EXTENDS Naturals, FiniteSets

\* ADR 0005: gap timeout, fail_missing_task.sql, out-of-order insert_task.sql,
\* lagging CDC view, metrl-scheduler transitions, and post-sweep retry rejection.
\*
\* Source mapping:
\*   crates/meta/sql/insert_task.sql          -> ClientInsertTask
\*   crates/meta/sql/fail_missing_task.sql    -> FailMissingDB, FailMissingDBTimeout
\*   crates/meta/sql/complete_task.sql        -> ExecuteAndCommit
\*   crates/meta/sql/delete_expired_tasks.sql -> SweepAppliedTask
\*   crates/scheduler/src/model/schedule.rs   -> FeedAndAdvance, GapTimeout
\*   crates/server/src/model/dispatch.rs      -> FailMissingWaitView

CONSTANTS
    Servers,             \* {1, 2} for safety; {1} for gap liveness
    MaxGen,              \* 2 for safety; 1 for gap liveness
    MaxSeq,              \* 3 for safety; 2 for gap liveness
    CheckAppliedOnRetry  \* TRUE: real `OR applied >= $3`; FALSE: mutation test

None == 0

VARIABLES
    \* Postgres state
    sessionAlive,
    dbOwner,
    dbLeaseValid,
    dbGen,
    dbApplied,
    dbEndedAt,
    dbTaskStatus,        \* [1..MaxSeq -> {"absent", "pending", "ok", "missing_failed", "swept"}]
    dbTaskKind,          \* [1..MaxSeq -> {"none", "real", "missing"}]
    dbAutoCkptSeq,       \* 0..MaxSeq: newest auto checkpoint seq
    \* Per-server lagging CDC view (crates/meta/src/view.rs)
    viewCaughtUp,        \* view.applied_through(acquired) completed
    viewStatus,          \* [Servers -> [1..MaxSeq -> status]]
    \* Per-server scheduler and actor state
    sOwned,
    sGen,
    sApplied,
    sSched,              \* [Servers -> [1..MaxSeq -> {"none", "waiting", "running", "failing"}]]
    sDispatch,           \* [Servers -> {"idle", "exec", "fail_db", "fail_wait_view"}]
    sDispSeq,
    \* Ghost safety monitors
    unseenDispatched,
    wrongOutcomeOnView

vars == <<
    sessionAlive, dbOwner, dbLeaseValid, dbGen, dbApplied, dbEndedAt,
    dbTaskStatus, dbTaskKind, dbAutoCkptSeq,
    viewCaughtUp, viewStatus,
    sOwned, sGen, sApplied, sSched, sDispatch, sDispSeq,
    unseenDispatched, wrongOutcomeOnView
>>

Init ==
    /\ sessionAlive = TRUE
    /\ dbOwner = None
    /\ dbLeaseValid = FALSE
    /\ dbGen = 0
    /\ dbApplied = 0
    /\ dbEndedAt = FALSE
    /\ dbTaskStatus = [q \in 1..MaxSeq |-> "absent"]
    /\ dbTaskKind = [q \in 1..MaxSeq |-> "none"]
    /\ dbAutoCkptSeq = 0
    /\ viewCaughtUp = [s \in Servers |-> FALSE]
    /\ viewStatus = [s \in Servers |-> [q \in 1..MaxSeq |-> "absent"]]
    /\ sOwned = [s \in Servers |-> FALSE]
    /\ sGen = [s \in Servers |-> 0]
    /\ sApplied = [s \in Servers |-> 0]
    /\ sSched = [s \in Servers |-> [q \in 1..MaxSeq |-> "none"]]
    /\ sDispatch = [s \in Servers |-> "idle"]
    /\ sDispSeq = [s \in Servers |-> 0]
    /\ unseenDispatched = FALSE
    /\ wrongOutcomeOnView = FALSE

ClearServer(s) ==
    /\ sOwned' = [sOwned EXCEPT ![s] = FALSE]
    /\ sGen' = [sGen EXCEPT ![s] = 0]
    /\ sApplied' = [sApplied EXCEPT ![s] = 0]
    /\ sSched' = [sSched EXCEPT ![s] = [q \in 1..MaxSeq |-> "none"]]
    /\ sDispatch' = [sDispatch EXCEPT ![s] = "idle"]
    /\ sDispSeq' = [sDispSeq EXCEPT ![s] = 0]
    /\ viewCaughtUp' = [viewCaughtUp EXCEPT ![s] = FALSE]

\* crates/meta/sql/insert_task.sql (`WHERE NOT ended AND applied < $2`)
ClientInsertTask(q) ==
    /\ q \in 1..MaxSeq
    /\ ~dbEndedAt
    /\ sessionAlive
    /\ dbApplied < q
    /\ dbTaskStatus[q] = "absent"
    /\ dbTaskStatus' = [dbTaskStatus EXCEPT ![q] = "pending"]
    /\ dbTaskKind' = [dbTaskKind EXCEPT ![q] = "real"]
    /\ UNCHANGED <<
           sessionAlive, dbOwner, dbLeaseValid, dbGen, dbApplied, dbEndedAt, dbAutoCkptSeq,
           viewCaughtUp, viewStatus,
           sOwned, sGen, sApplied, sSched, sDispatch, sDispSeq,
           unseenDispatched, wrongOutcomeOnView
       >>

CdcSyncOne(s, q) ==
    /\ q \in 1..MaxSeq
    /\ viewStatus[s][q] /= dbTaskStatus[q]
    /\ viewStatus' = [viewStatus EXCEPT ![s][q] = dbTaskStatus[q]]
    /\ UNCHANGED <<
           sessionAlive, dbOwner, dbLeaseValid, dbGen, dbApplied, dbEndedAt,
           dbTaskStatus, dbTaskKind, dbAutoCkptSeq,
           viewCaughtUp,
           sOwned, sGen, sApplied, sSched, sDispatch, sDispSeq,
           unseenDispatched, wrongOutcomeOnView
       >>

ViewCatchUpOnAcquire(s) ==
    /\ sOwned[s]
    /\ ~viewCaughtUp[s]
    /\ viewCaughtUp' = [viewCaughtUp EXCEPT ![s] = TRUE]
    /\ viewStatus' = [viewStatus EXCEPT ![s] = dbTaskStatus]
    /\ UNCHANGED <<
           sessionAlive, dbOwner, dbLeaseValid, dbGen, dbApplied, dbEndedAt,
           dbTaskStatus, dbTaskKind, dbAutoCkptSeq,
           sOwned, sGen, sApplied, sSched, sDispatch, sDispSeq,
           unseenDispatched, wrongOutcomeOnView
       >>

AcquireLease(s) ==
    LET canTake == (dbOwner = s /\ dbLeaseValid) \/ ~dbLeaseValid \/ dbOwner = None
        sameGen == dbOwner = s /\ dbLeaseValid
        newGen == IF sameGen THEN dbGen ELSE dbGen + 1
    IN
    /\ canTake
    /\ ~dbEndedAt
    /\ newGen <= MaxGen
    /\ dbOwner' = s
    /\ dbLeaseValid' = TRUE
    /\ dbGen' = newGen
    /\ IF sOwned[s] /\ sGen[s] = newGen THEN
          UNCHANGED <<viewCaughtUp, sOwned, sGen, sApplied, sSched, sDispatch, sDispSeq>>
       ELSE
          /\ sOwned' = [sOwned EXCEPT ![s] = TRUE]
          /\ sGen' = [sGen EXCEPT ![s] = newGen]
          /\ sApplied' = [sApplied EXCEPT ![s] = dbApplied]
          /\ sSched' = [sSched EXCEPT ![s] = [q \in 1..MaxSeq |-> "none"]]
          /\ sDispatch' = [sDispatch EXCEPT ![s] = "idle"]
          /\ sDispSeq' = [sDispSeq EXCEPT ![s] = 0]
          /\ viewCaughtUp' = [viewCaughtUp EXCEPT ![s] = FALSE]
    /\ UNCHANGED <<
           sessionAlive, dbApplied, dbEndedAt, dbTaskStatus, dbTaskKind, dbAutoCkptSeq,
           viewStatus,
           unseenDispatched, wrongOutcomeOnView
       >>

ExpireLease ==
    /\ dbLeaseValid
    /\ dbLeaseValid' = FALSE
    /\ UNCHANGED <<
           sessionAlive, dbOwner, dbGen, dbApplied, dbEndedAt,
           dbTaskStatus, dbTaskKind, dbAutoCkptSeq,
           viewCaughtUp, viewStatus,
           sOwned, sGen, sApplied, sSched, sDispatch, sDispSeq,
           unseenDispatched, wrongOutcomeOnView
       >>

FeedAndAdvance(s) ==
    LET next == sApplied[s] + 1
    IN
    /\ sOwned[s]
    /\ viewCaughtUp[s]
    /\ sDispatch[s] = "idle"
    /\ next <= MaxSeq
    /\ LET fed == [q \in 1..MaxSeq |->
                     IF q > sApplied[s] /\ sSched[s][q] = "none" /\ viewStatus[s][q] = "pending"
                     THEN "waiting"
                     ELSE sSched[s][q]]
       IN
       IF fed[next] = "waiting" THEN
          /\ unseenDispatched' = (unseenDispatched \/ (sGen[s] = dbGen /\ viewStatus[s][next] \in {"absent", "swept"}))
          /\ sSched' = [sSched EXCEPT ![s] = [fed EXCEPT ![next] = "running"]]
          /\ sDispatch' = [sDispatch EXCEPT ![s] = "exec"]
          /\ sDispSeq' = [sDispSeq EXCEPT ![s] = next]
       ELSE
          /\ fed /= sSched[s]
          /\ sSched' = [sSched EXCEPT ![s] = fed]
          /\ UNCHANGED <<sDispatch, sDispSeq, unseenDispatched>>
    /\ UNCHANGED <<
           sessionAlive, dbOwner, dbLeaseValid, dbGen, dbApplied, dbEndedAt,
           dbTaskStatus, dbTaskKind, dbAutoCkptSeq,
           viewCaughtUp, viewStatus,
           sOwned, sGen, sApplied,
           wrongOutcomeOnView
       >>

GapTimeout(s) ==
    LET next == sApplied[s] + 1
    IN
    /\ sOwned[s]
    /\ viewCaughtUp[s]
    /\ sDispatch[s] = "idle"
    /\ next <= MaxSeq
    /\ sSched[s][next] = "none"
    /\ \E later \in (next + 1)..MaxSeq : sSched[s][later] = "waiting"
    /\ sSched' = [sSched EXCEPT ![s][next] = "failing"]
    /\ sDispatch' = [sDispatch EXCEPT ![s] = "fail_db"]
    /\ sDispSeq' = [sDispSeq EXCEPT ![s] = next]
    /\ UNCHANGED <<
           sessionAlive, dbOwner, dbLeaseValid, dbGen, dbApplied, dbEndedAt,
           dbTaskStatus, dbTaskKind, dbAutoCkptSeq,
           viewCaughtUp, viewStatus,
           sOwned, sGen, sApplied,
           unseenDispatched, wrongOutcomeOnView
       >>

FailMissingDB(s) ==
    LET g == sGen[s]
        q == sDispSeq[s]
    IN
    /\ sOwned[s]
    /\ sDispatch[s] = "fail_db"
    /\ IF g /= dbGen \/ dbEndedAt THEN
          /\ ClearServer(s)
          /\ UNCHANGED <<dbApplied, dbTaskStatus, dbTaskKind>>
       ELSE IF dbApplied = q - 1 /\ dbTaskStatus[q] = "absent" THEN
          /\ dbTaskStatus' = [dbTaskStatus EXCEPT ![q] = "missing_failed"]
          /\ dbTaskKind' = [dbTaskKind EXCEPT ![q] = "missing"]
          /\ dbApplied' = q
          /\ sSched' = [sSched EXCEPT ![s][q] = "none"]
          /\ sApplied' = [sApplied EXCEPT ![s] = q]
          /\ sDispatch' = [sDispatch EXCEPT ![s] = "idle"]
          /\ sDispSeq' = [sDispSeq EXCEPT ![s] = 0]
          /\ UNCHANGED <<viewCaughtUp, sOwned, sGen>>
       ELSE IF CheckAppliedOnRetry /\ dbApplied >= q THEN
          /\ sSched' = [sSched EXCEPT ![s][q] = "none"]
          /\ sApplied' = [sApplied EXCEPT ![s] = q]
          /\ sDispatch' = [sDispatch EXCEPT ![s] = "idle"]
          /\ sDispSeq' = [sDispSeq EXCEPT ![s] = 0]
          /\ UNCHANGED <<dbApplied, dbTaskStatus, dbTaskKind, viewCaughtUp, sOwned, sGen>>
       ELSE
          /\ sDispatch' = [sDispatch EXCEPT ![s] = "fail_wait_view"]
          /\ UNCHANGED <<dbApplied, dbTaskStatus, dbTaskKind, viewCaughtUp, sOwned, sGen, sApplied, sSched, sDispSeq>>
    /\ UNCHANGED <<
           sessionAlive, dbOwner, dbLeaseValid, dbGen, dbEndedAt, dbAutoCkptSeq,
           viewStatus,
           unseenDispatched, wrongOutcomeOnView
       >>

FailMissingDBTimeout(s) ==
    LET g == sGen[s]
        q == sDispSeq[s]
    IN
    /\ sOwned[s]
    /\ sDispatch[s] = "fail_db"
    /\ g = dbGen
    /\ ~dbEndedAt
    /\ dbApplied = q - 1
    /\ dbTaskStatus[q] = "absent"
    /\ dbTaskStatus' = [dbTaskStatus EXCEPT ![q] = "missing_failed"]
    /\ dbTaskKind' = [dbTaskKind EXCEPT ![q] = "missing"]
    /\ dbApplied' = q
    /\ UNCHANGED <<
           sessionAlive, dbOwner, dbLeaseValid, dbGen, dbEndedAt, dbAutoCkptSeq,
           viewCaughtUp, viewStatus,
           sOwned, sGen, sApplied, sSched, sDispatch, sDispSeq,
           unseenDispatched, wrongOutcomeOnView
       >>

FailMissingWaitView(s) ==
    LET q == sDispSeq[s]
    IN
    /\ sOwned[s]
    /\ sDispatch[s] = "fail_wait_view"
    /\ viewStatus[s][q] \notin {"absent", "swept"}
    /\ IF viewStatus[s][q] = "pending" THEN
          /\ wrongOutcomeOnView' = (wrongOutcomeOnView \/ (dbTaskStatus[q] = "missing_failed"))
          /\ sSched' = [sSched EXCEPT ![s][q] = "running"]
          /\ sDispatch' = [sDispatch EXCEPT ![s] = "exec"]
          /\ UNCHANGED <<viewCaughtUp, sOwned, sGen, sApplied, sDispSeq>>
       ELSE
          /\ ClearServer(s)
          /\ UNCHANGED wrongOutcomeOnView
    /\ UNCHANGED <<
           sessionAlive, dbOwner, dbLeaseValid, dbGen, dbApplied, dbEndedAt,
           dbTaskStatus, dbTaskKind, dbAutoCkptSeq,
           viewStatus,
           unseenDispatched
       >>

ExecuteAndCommit(s) ==
    LET g == sGen[s]
        q == sDispSeq[s]
    IN
    /\ sOwned[s]
    /\ sDispatch[s] = "exec"
    /\ IF g /= dbGen \/ dbEndedAt THEN
          /\ ClearServer(s)
          /\ UNCHANGED <<dbApplied, dbTaskStatus, dbAutoCkptSeq>>
       ELSE
          /\ IF dbTaskStatus[q] = "pending" /\ dbApplied < q THEN
                /\ dbTaskStatus' = [dbTaskStatus EXCEPT ![q] = "ok"]
                /\ dbApplied' = q
                /\ dbAutoCkptSeq' = q
             ELSE
                UNCHANGED <<dbTaskStatus, dbApplied, dbAutoCkptSeq>>
          /\ sSched' = [sSched EXCEPT ![s][q] = "none"]
          /\ sApplied' = [sApplied EXCEPT ![s] = q]
          /\ sDispatch' = [sDispatch EXCEPT ![s] = "idle"]
          /\ sDispSeq' = [sDispSeq EXCEPT ![s] = 0]
          /\ UNCHANGED <<viewCaughtUp, sOwned, sGen>>
    /\ UNCHANGED <<
           sessionAlive, dbOwner, dbLeaseValid, dbGen, dbEndedAt, dbTaskKind,
           viewStatus,
           unseenDispatched, wrongOutcomeOnView
       >>

SweepAppliedTask(q) ==
    /\ q \in 1..MaxSeq
    /\ dbTaskStatus[q] \in {"ok", "missing_failed"}
    /\ q <= dbAutoCkptSeq
    /\ dbTaskStatus' = [dbTaskStatus EXCEPT ![q] = "swept"]
    /\ UNCHANGED <<
           sessionAlive, dbOwner, dbLeaseValid, dbGen, dbApplied, dbEndedAt, dbTaskKind, dbAutoCkptSeq,
           viewCaughtUp, viewStatus,
           sOwned, sGen, sApplied, sSched, sDispatch, sDispSeq,
           unseenDispatched, wrongOutcomeOnView
       >>

Next ==
    \/ ExpireLease
    \/ \E q \in 1..MaxSeq :
        \/ ClientInsertTask(q)
        \/ SweepAppliedTask(q)
    \/ \E s \in Servers :
        \/ AcquireLease(s)
        \/ ViewCatchUpOnAcquire(s)
        \/ \E q \in 1..MaxSeq : CdcSyncOne(s, q)
        \/ FeedAndAdvance(s)
        \/ GapTimeout(s)
        \/ FailMissingDB(s)
        \/ FailMissingDBTimeout(s)
        \/ FailMissingWaitView(s)
        \/ ExecuteAndCommit(s)

Spec == Init /\ [][Next]_vars

\* ==================== SAFETY INVARIANTS ====================

AppliedAlwaysSettled ==
    \A q \in 1..MaxSeq : (q <= dbApplied) => (dbTaskStatus[q] \in {"ok", "missing_failed", "swept"})

UnappliedNeverSettled ==
    \A q \in 1..MaxSeq : (q > dbApplied) => (dbTaskStatus[q] \in {"absent", "pending"})

KindMatchesOutcome ==
    \A q \in 1..MaxSeq :
        /\ (dbTaskKind[q] = "real") => (dbTaskStatus[q] /= "missing_failed")
        /\ (dbTaskKind[q] = "missing") => (dbTaskStatus[q] /= "ok")

NoUnseenOrWrongDispatch == ~unseenDispatched /\ ~wrongOutcomeOnView

\* ==================== GAP LIVENESS ====================

InitWithGap ==
    /\ sessionAlive = TRUE
    /\ dbOwner = 1
    /\ dbLeaseValid = TRUE
    /\ dbGen = 1
    /\ dbApplied = 0
    /\ dbEndedAt = FALSE
    /\ dbTaskStatus = << "absent", "pending" >>
    /\ dbTaskKind = << "none", "real" >>
    /\ dbAutoCkptSeq = 0
    /\ viewCaughtUp = [s \in Servers |-> s = 1]
    /\ viewStatus = [s \in Servers |-> << "absent", "pending" >>]
    /\ sOwned = [s \in Servers |-> s = 1]
    /\ sGen = [s \in Servers |-> IF s = 1 THEN 1 ELSE 0]
    /\ sApplied = [s \in Servers |-> 0]
    /\ sSched = [s \in Servers |-> << "none", "none" >>]
    /\ sDispatch = [s \in Servers |-> "idle"]
    /\ sDispSeq = [s \in Servers |-> 0]
    /\ unseenDispatched = FALSE
    /\ wrongOutcomeOnView = FALSE

NextGapLive ==
    \/ ClientInsertTask(1)
    \/ \E q \in 1..MaxSeq : CdcSyncOne(1, q)
    \/ FeedAndAdvance(1)
    \/ GapTimeout(1)
    \/ FailMissingDB(1)
    \/ FailMissingDBTimeout(1)
    \/ FailMissingWaitView(1)
    \/ ExecuteAndCommit(1)

FairnessGap ==
    /\ \A q \in 1..MaxSeq : WF_vars(CdcSyncOne(1, q))
    /\ WF_vars(FeedAndAdvance(1))
    /\ WF_vars(GapTimeout(1))
    /\ WF_vars(FailMissingDB(1))
    /\ WF_vars(FailMissingWaitView(1))
    /\ WF_vars(ExecuteAndCommit(1))

SpecGapLive == InitWithGap /\ [][NextGapLive]_vars /\ FairnessGap

EventuallyAdvancesPastGap == <>(dbApplied = 2)

====
