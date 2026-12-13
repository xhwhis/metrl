---- MODULE FencingAndEnd ----
EXTENDS Naturals, FiniteSets, TLC

\* ADR 0004: generation + worker_epoch fenced Bind/record_worker/Execute/complete_task,
\* model ending, trainer release (ReleaseRequest without generation),
\* late record_worker recovery, and orphan held-model cleanup (including same-generation
\* trainer switches).
\*
\* Source mapping:
\*   crates/meta/sql/renew_leases.sql             -> RenewLease
\*   crates/meta/sql/insert_task.sql              -> InsertTask
\*   crates/meta/sql/finish_session.sql           -> FinishSession
\*   crates/meta/sql/record_worker.sql            -> RecordWorkerStep, RecordUnrecordedStep,
\*                                                   DeliverOrphRecordWorker
\*   crates/meta/sql/complete_task.sql            -> CommitTaskStep, DeliverOrphCommit
\*   crates/meta/sql/lock_model_to_end.sql +
\*     crates/meta/sql/end_model.sql              -> EndModelMarkStep
\*   crates/meta/sql/record_released.sql          -> RecordReleasedStep, DeliverOrphRecordReleased
\*   crates/meta/sql/select_stale_held_models.sql -> WorkerRegister
\*   crates/worker/src/training.rs::release_stale -> DeliverReleaseStale
\*   crates/server/src/model/{lease,actor,dispatch,end}.rs
\*   crates/worker/src/{training,runtime}.rs

CONSTANTS
    Servers,                \* {s1, s2}
    Workers,                \* {w1, w2}
    None,                   \* model value
    MaxGen,                 \* 2
    MaxEpoch,               \* 2 or 3
    MaxSeq,                 \* 1
    CheckEndedOnCommit,     \* TRUE: real `AND ended_at IS NULL`; FALSE: mutation test
    CheckWorkerEpoch,       \* TRUE: real `(generation, worker_epoch)` check; FALSE: mutation test
    CheckReleaseStaleGuard, \* TRUE: real `(bound.gen, bound.epoch) <= (gen, epoch)` guard; FALSE: mutation test
    DropStaleCleanup        \* FALSE: real select_stale_held_models; TRUE: mutation test

Sym == Permutations(Servers) \cup Permutations(Workers)

Newer(g1, e1, g2, e2) ==
    (g1 > g2) \/ (g1 = g2 /\ e1 > e2)

VARIABLES
    \* Postgres state
    sessionAlive,
    dbOwner,
    dbLeaseValid,
    dbGen,
    dbWorkerEpoch,
    dbApplied,
    dbWorker,
    dbEndedAt,
    dbTask,             \* [1..MaxSeq -> {"absent", "pending", "ok", "ended"}]
    dbWorkerReg,        \* [Workers -> BOOLEAN]
    \* Worker local state (crates/worker/src/training.rs)
    wHeld,
    wGen,
    wEpoch,
    wAt,
    wKept,
    \* Per-server supervisor and actor state
    sFenced,
    sMode,
    sGen,
    sEpoch,
    sApplied,
    sEndedTok,
    sRecorded,
    sUnrecorded,
    sUnrecordedEpoch,
    sPrevUnrecorded,
    sPrevUnrecordedEpoch,
    sWorker,
    sBound,
    sSeq,
    sEndTarget,
    \* In-flight orphaned RPCs/SQLs surviving actor abort/cancel/timeout and async worker release_stale tasks
    orphBind,
    orphRecordWorker,
    orphExec,
    orphCommit,
    orphRelease,
    orphRecordReleased,
    orphReleaseStale,
    \* Ghost safety monitors
    releaseWipedLive,
    cleanupWipedFreshBind

vars == <<
    sessionAlive, dbOwner, dbLeaseValid, dbGen, dbWorkerEpoch, dbApplied, dbWorker, dbEndedAt, dbTask, dbWorkerReg,
    wHeld, wGen, wEpoch, wAt, wKept,
    sFenced, sMode, sGen, sEpoch, sApplied, sEndedTok, sRecorded, sUnrecorded, sUnrecordedEpoch, sPrevUnrecorded, sPrevUnrecordedEpoch, sWorker, sBound, sSeq, sEndTarget,
    orphBind, orphRecordWorker, orphExec, orphCommit, orphRelease, orphRecordReleased, orphReleaseStale,
    releaseWipedLive, cleanupWipedFreshBind
>>

Modes == {
    "none",
    "idle",
    "binding",
    "recording_worker",
    "executing",
    "committing",
    "recording_unrecorded",
    "end_mark",
    "end_release",
    "end_record_released"
}

TypeOK ==
    /\ sessionAlive \in BOOLEAN
    /\ dbOwner \in Servers \cup {None}
    /\ dbLeaseValid \in BOOLEAN
    /\ dbGen \in 0..MaxGen
    /\ dbWorkerEpoch \in 0..MaxEpoch
    /\ dbApplied \in 0..MaxSeq
    /\ dbWorker \in Workers \cup {None}
    /\ dbEndedAt \in BOOLEAN
    /\ dbTask \in [1..MaxSeq -> {"absent", "pending", "ok", "ended"}]
    /\ dbWorkerReg \in [Workers -> BOOLEAN]
    /\ wHeld \in [Workers -> BOOLEAN]
    /\ wGen \in [Workers -> 0..MaxGen]
    /\ wEpoch \in [Workers -> 0..MaxEpoch]
    /\ wAt \in [Workers -> 0..MaxSeq]
    /\ wKept \in [Workers -> 0..MaxSeq]
    /\ sFenced \in [Servers -> BOOLEAN]
    /\ sMode \in [Servers -> Modes]
    /\ sGen \in [Servers -> 0..MaxGen]
    /\ sEpoch \in [Servers -> 0..MaxEpoch]
    /\ sApplied \in [Servers -> 0..MaxSeq]
    /\ sEndedTok \in [Servers -> BOOLEAN]
    /\ sRecorded \in [Servers -> Workers \cup {None}]
    /\ sUnrecorded \in [Servers -> Workers \cup {None}]
    /\ sUnrecordedEpoch \in [Servers -> 0..MaxEpoch]
    /\ sPrevUnrecorded \in [Servers -> Workers \cup {None}]
    /\ sPrevUnrecordedEpoch \in [Servers -> 0..MaxEpoch]
    /\ sWorker \in [Servers -> Workers \cup {None}]
    /\ sBound \in [Servers -> BOOLEAN]
    /\ sSeq \in [Servers -> 0..MaxSeq]
    /\ sEndTarget \in [Servers -> Workers \cup {None}]
    /\ orphBind \subseteq [gen : 1..MaxGen, epoch : 1..MaxEpoch, w : Workers, rebuild : BOOLEAN]
    /\ orphRecordWorker \subseteq [gen : 1..MaxGen, epoch : 1..MaxEpoch, w : Workers]
    /\ orphExec \subseteq [gen : 1..MaxGen, epoch : 1..MaxEpoch, w : Workers, seq : 1..MaxSeq]
    /\ orphCommit \subseteq [gen : 1..MaxGen, seq : 1..MaxSeq]
    /\ orphRelease \subseteq Workers
    /\ orphRecordReleased \subseteq [gen : 1..MaxGen, w : Workers]
    /\ orphReleaseStale \subseteq [w : Workers, gen : 1..MaxGen, epoch : 1..MaxEpoch]
    /\ releaseWipedLive \in BOOLEAN
    /\ cleanupWipedFreshBind \in BOOLEAN

OrphanConstraint ==
    Cardinality(orphBind)
    + Cardinality(orphRecordWorker)
    + Cardinality(orphExec)
    + Cardinality(orphCommit)
    + Cardinality(orphRelease)
    + Cardinality(orphRecordReleased)
    + Cardinality(orphReleaseStale) <= 2

Init ==
    /\ sessionAlive = TRUE
    /\ dbOwner = None
    /\ dbLeaseValid = FALSE
    /\ dbGen = 0
    /\ dbWorkerEpoch = 0
    /\ dbApplied = 0
    /\ dbWorker = None
    /\ dbEndedAt = FALSE
    /\ dbTask = [q \in 1..MaxSeq |-> "absent"]
    /\ dbWorkerReg = [w \in Workers |-> TRUE]
    /\ wHeld = [w \in Workers |-> FALSE]
    /\ wGen = [w \in Workers |-> 0]
    /\ wEpoch = [w \in Workers |-> 0]
    /\ wAt = [w \in Workers |-> 0]
    /\ wKept = [w \in Workers |-> 0]
    /\ sFenced = [s \in Servers |-> FALSE]
    /\ sMode = [s \in Servers |-> "none"]
    /\ sGen = [s \in Servers |-> 0]
    /\ sEpoch = [s \in Servers |-> 0]
    /\ sApplied = [s \in Servers |-> 0]
    /\ sEndedTok = [s \in Servers |-> FALSE]
    /\ sRecorded = [s \in Servers |-> None]
    /\ sUnrecorded = [s \in Servers |-> None]
    /\ sUnrecordedEpoch = [s \in Servers |-> 0]
    /\ sPrevUnrecorded = [s \in Servers |-> None]
    /\ sPrevUnrecordedEpoch = [s \in Servers |-> 0]
    /\ sWorker = [s \in Servers |-> None]
    /\ sBound = [s \in Servers |-> FALSE]
    /\ sSeq = [s \in Servers |-> 0]
    /\ sEndTarget = [s \in Servers |-> None]
    /\ orphBind = {}
    /\ orphRecordWorker = {}
    /\ orphExec = {}
    /\ orphCommit = {}
    /\ orphRelease = {}
    /\ orphRecordReleased = {}
    /\ orphReleaseStale = {}
    /\ releaseWipedLive = FALSE
    /\ cleanupWipedFreshBind = FALSE

ClearActor(s) ==
    /\ sMode' = [sMode EXCEPT ![s] = "none"]
    /\ sGen' = [sGen EXCEPT ![s] = 0]
    /\ sEpoch' = [sEpoch EXCEPT ![s] = 0]
    /\ sApplied' = [sApplied EXCEPT ![s] = 0]
    /\ sEndedTok' = [sEndedTok EXCEPT ![s] = FALSE]
    /\ sRecorded' = [sRecorded EXCEPT ![s] = None]
    /\ sUnrecorded' = [sUnrecorded EXCEPT ![s] = None]
    /\ sUnrecordedEpoch' = [sUnrecordedEpoch EXCEPT ![s] = 0]
    /\ sPrevUnrecorded' = [sPrevUnrecorded EXCEPT ![s] = None]
    /\ sPrevUnrecordedEpoch' = [sPrevUnrecordedEpoch EXCEPT ![s] = 0]
    /\ sWorker' = [sWorker EXCEPT ![s] = None]
    /\ sBound' = [sBound EXCEPT ![s] = FALSE]
    /\ sSeq' = [sSeq EXCEPT ![s] = 0]
    /\ sEndTarget' = [sEndTarget EXCEPT ![s] = None]

OrphanOnAbort(s) ==
    /\ orphBind' = IF sMode[s] = "binding"
                   THEN orphBind \cup {[gen |-> sGen[s], epoch |-> sEpoch[s], w |-> sWorker[s], rebuild |-> (sRecorded[s] /= sWorker[s])]}
                   ELSE orphBind
    /\ orphRecordWorker' = IF sMode[s] \in {"recording_worker", "recording_unrecorded"}
                           THEN orphRecordWorker \cup {[
                               gen |-> sGen[s],
                               epoch |-> IF sMode[s] = "recording_worker" THEN sEpoch[s] ELSE sUnrecordedEpoch[s],
                               w |-> IF sMode[s] = "recording_worker" THEN sWorker[s] ELSE sUnrecorded[s]
                           ]}
                           ELSE orphRecordWorker
    /\ orphExec' = IF sMode[s] = "executing"
                   THEN orphExec \cup {[gen |-> sGen[s], epoch |-> sEpoch[s], w |-> sWorker[s], seq |-> sSeq[s]]}
                   ELSE orphExec
    /\ orphCommit' = IF sMode[s] = "committing"
                     THEN orphCommit \cup {[gen |-> sGen[s], seq |-> sSeq[s]]}
                     ELSE orphCommit
    /\ orphRelease' = IF sMode[s] = "end_release"
                      THEN orphRelease \cup {sEndTarget[s]}
                      ELSE orphRelease
    /\ orphRecordReleased' = IF sMode[s] = "end_record_released"
                             THEN orphRecordReleased \cup {[gen |-> sGen[s], w |-> sEndTarget[s]]}
                             ELSE orphRecordReleased
    /\ UNCHANGED orphReleaseStale

\* ---- Client and session actions ----

InsertTask(q) ==
    /\ q \in 1..MaxSeq
    /\ dbTask[q] = "absent"
    /\ ~dbEndedAt
    /\ sessionAlive
    /\ dbApplied < q
    /\ dbTask' = [dbTask EXCEPT ![q] = "pending"]
    /\ UNCHANGED <<
           sessionAlive, dbOwner, dbLeaseValid, dbGen, dbWorkerEpoch, dbApplied, dbWorker, dbEndedAt, dbWorkerReg,
           wHeld, wGen, wEpoch, wAt, wKept,
           sFenced, sMode, sGen, sEpoch, sApplied, sEndedTok, sRecorded, sUnrecorded, sUnrecordedEpoch, sPrevUnrecorded, sPrevUnrecordedEpoch, sWorker, sBound, sSeq, sEndTarget,
           orphBind, orphRecordWorker, orphExec, orphCommit, orphRelease, orphRecordReleased, orphReleaseStale,
           releaseWipedLive, cleanupWipedFreshBind
       >>

FinishSession ==
    /\ sessionAlive
    /\ sessionAlive' = FALSE
    /\ UNCHANGED <<
           dbOwner, dbLeaseValid, dbGen, dbWorkerEpoch, dbApplied, dbWorker, dbEndedAt, dbTask, dbWorkerReg,
           wHeld, wGen, wEpoch, wAt, wKept,
           sFenced, sMode, sGen, sEpoch, sApplied, sEndedTok, sRecorded, sUnrecorded, sUnrecordedEpoch, sPrevUnrecorded, sPrevUnrecordedEpoch, sWorker, sBound, sSeq, sEndTarget,
           orphBind, orphRecordWorker, orphExec, orphCommit, orphRelease, orphRecordReleased, orphReleaseStale,
           releaseWipedLive, cleanupWipedFreshBind
       >>

\* ---- Lease renewal and self-fencing ----

LeaseEnded == dbEndedAt \/ ~sessionAlive

RenewLease(s) ==
    LET wantModel == (~dbEndedAt \/ dbWorker /= None)
        canTake == (dbOwner = s /\ dbLeaseValid) \/ ~dbLeaseValid \/ dbOwner = None
        acquired == wantModel /\ canTake
        sameGen == dbOwner = s /\ dbLeaseValid /\ ~sFenced[s]
        newGen == IF acquired THEN (IF sameGen THEN dbGen ELSE dbGen + 1) ELSE dbGen
    IN
    /\ newGen <= MaxGen
    /\ IF acquired THEN
          /\ dbOwner' = s
          /\ dbLeaseValid' = TRUE
          /\ dbGen' = newGen
          /\ dbWorkerEpoch' = IF sameGen THEN dbWorkerEpoch ELSE 0
       ELSE
          UNCHANGED <<dbOwner, dbLeaseValid, dbGen, dbWorkerEpoch>>
    /\ sFenced' = [sFenced EXCEPT ![s] = FALSE]
    /\ IF acquired THEN
          IF sMode[s] /= "none" /\ sGen[s] = newGen THEN
             /\ sEndedTok' = [sEndedTok EXCEPT ![s] = sEndedTok[s] \/ LeaseEnded]
             /\ UNCHANGED <<
                    sMode, sGen, sEpoch, sApplied, sRecorded, sUnrecorded, sUnrecordedEpoch, sPrevUnrecorded, sPrevUnrecordedEpoch, sWorker, sBound, sSeq, sEndTarget,
                    orphBind, orphRecordWorker, orphExec, orphCommit, orphRelease, orphRecordReleased, orphReleaseStale
                >>
          ELSE
             /\ OrphanOnAbort(s)
             /\ sMode' = [sMode EXCEPT ![s] = IF LeaseEnded THEN "end_mark" ELSE "idle"]
             /\ sGen' = [sGen EXCEPT ![s] = newGen]
             /\ sEpoch' = [sEpoch EXCEPT ![s] = 0]
             /\ sApplied' = [sApplied EXCEPT ![s] = dbApplied]
             /\ sEndedTok' = [sEndedTok EXCEPT ![s] = LeaseEnded]
             /\ sRecorded' = [sRecorded EXCEPT ![s] = dbWorker]
             /\ sUnrecorded' = [sUnrecorded EXCEPT ![s] = None]
             /\ sUnrecordedEpoch' = [sUnrecordedEpoch EXCEPT ![s] = 0]
             /\ sPrevUnrecorded' = [sPrevUnrecorded EXCEPT ![s] = None]
             /\ sPrevUnrecordedEpoch' = [sPrevUnrecordedEpoch EXCEPT ![s] = 0]
             /\ sWorker' = [sWorker EXCEPT ![s] = dbWorker]
             /\ sBound' = [sBound EXCEPT ![s] = FALSE]
             /\ sSeq' = [sSeq EXCEPT ![s] = 0]
             /\ sEndTarget' = [sEndTarget EXCEPT ![s] = None]
       ELSE
          /\ OrphanOnAbort(s)
          /\ ClearActor(s)
    /\ UNCHANGED <<
           sessionAlive, dbApplied, dbWorker, dbEndedAt, dbTask, dbWorkerReg,
           wHeld, wGen, wEpoch, wAt, wKept,
           releaseWipedLive, cleanupWipedFreshBind
       >>

ExpireLease ==
    /\ dbLeaseValid
    /\ dbLeaseValid' = FALSE
    /\ UNCHANGED <<
           sessionAlive, dbOwner, dbGen, dbWorkerEpoch, dbApplied, dbWorker, dbEndedAt, dbTask, dbWorkerReg,
           wHeld, wGen, wEpoch, wAt, wKept,
           sFenced, sMode, sGen, sEpoch, sApplied, sEndedTok, sRecorded, sUnrecorded, sUnrecordedEpoch, sPrevUnrecorded, sPrevUnrecordedEpoch, sWorker, sBound, sSeq, sEndTarget,
           orphBind, orphRecordWorker, orphExec, orphCommit, orphRelease, orphRecordReleased, orphReleaseStale,
           releaseWipedLive, cleanupWipedFreshBind
       >>

SelfFence(s) ==
    /\ sMode[s] /= "none"
    /\ sFenced' = [sFenced EXCEPT ![s] = TRUE]
    /\ OrphanOnAbort(s)
    /\ ClearActor(s)
    /\ UNCHANGED <<
           sessionAlive, dbOwner, dbLeaseValid, dbGen, dbWorkerEpoch, dbApplied, dbWorker, dbEndedAt, dbTask, dbWorkerReg,
           wHeld, wGen, wEpoch, wAt, wKept,
           releaseWipedLive, cleanupWipedFreshBind
       >>

\* ---- Actor dispatch, bind, execute, commit ----

ActorDispatch(s, w) ==
    LET nextSeq == sApplied[s] + 1
    IN
    /\ sMode[s] = "idle"
    /\ ~sEndedTok[s]
    /\ nextSeq <= MaxSeq
    /\ dbTask[nextSeq] = "pending"
    /\ w \in Workers
    /\ dbWorkerReg[w]
    /\ IF sWorker[s] /= None /\ dbWorkerReg[sWorker[s]]
       THEN w = sWorker[s]
       ELSE TRUE
    /\ LET needBind == (~sBound[s]) \/ (w /= sWorker[s])
       IN
       /\ (~needBind \/ sEpoch[s] < MaxEpoch)
       /\ sSeq' = [sSeq EXCEPT ![s] = nextSeq]
       /\ sWorker' = [sWorker EXCEPT ![s] = w]
       /\ IF needBind THEN
             LET nextEpoch == sEpoch[s] + 1
             IN
             /\ sEpoch' = [sEpoch EXCEPT ![s] = nextEpoch]
             /\ sBound' = [sBound EXCEPT ![s] = FALSE]
             /\ sPrevUnrecorded' = [sPrevUnrecorded EXCEPT ![s] = sUnrecorded[s]]
             /\ sPrevUnrecordedEpoch' = [sPrevUnrecordedEpoch EXCEPT ![s] = sUnrecordedEpoch[s]]
             /\ sUnrecorded' = [sUnrecorded EXCEPT ![s] = IF sRecorded[s] /= w \/ sUnrecorded[s] /= None THEN w ELSE sUnrecorded[s]]
             /\ sUnrecordedEpoch' = [sUnrecordedEpoch EXCEPT ![s] = IF sRecorded[s] /= w \/ sUnrecorded[s] /= None THEN nextEpoch ELSE sUnrecordedEpoch[s]]
             /\ sMode' = [sMode EXCEPT ![s] = "binding"]
          ELSE
             /\ UNCHANGED <<sEpoch, sBound, sUnrecorded, sUnrecordedEpoch, sPrevUnrecorded, sPrevUnrecordedEpoch>>
             /\ sMode' = [sMode EXCEPT ![s] = "executing"]
    /\ UNCHANGED <<
           sessionAlive, dbOwner, dbLeaseValid, dbGen, dbWorkerEpoch, dbApplied, dbWorker, dbEndedAt, dbTask, dbWorkerReg,
           wHeld, wGen, wEpoch, wAt, wKept,
           sFenced, sGen, sApplied, sEndedTok, sRecorded, sEndTarget,
           orphBind, orphRecordWorker, orphExec, orphCommit, orphRelease, orphRecordReleased, orphReleaseStale,
           releaseWipedLive, cleanupWipedFreshBind
       >>

ActorIdleToEnd(s) ==
    /\ sMode[s] = "idle"
    /\ sEndedTok[s]
    /\ sMode' = [sMode EXCEPT ![s] = IF sUnrecorded[s] /= None THEN "recording_unrecorded" ELSE "end_mark"]
    /\ UNCHANGED <<
           sessionAlive, dbOwner, dbLeaseValid, dbGen, dbWorkerEpoch, dbApplied, dbWorker, dbEndedAt, dbTask, dbWorkerReg,
           wHeld, wGen, wEpoch, wAt, wKept,
           sFenced, sGen, sEpoch, sApplied, sEndedTok, sRecorded, sUnrecorded, sUnrecordedEpoch, sPrevUnrecorded, sPrevUnrecordedEpoch, sWorker, sBound, sSeq, sEndTarget,
           orphBind, orphRecordWorker, orphExec, orphCommit, orphRelease, orphRecordReleased, orphReleaseStale,
           releaseWipedLive, cleanupWipedFreshBind
       >>

BindSucceeds(s) ==
    LET w == sWorker[s]
        g == sGen[s]
        e == sEpoch[s]
        rebuild == (sRecorded[s] /= w)
    IN
    /\ sMode[s] = "binding"
    /\ dbWorkerReg[w]
    /\ (~wHeld[w] \/ ~Newer(wGen[w], wEpoch[w], g, e))
    /\ IF wHeld[w] /\ (~rebuild \/ (wKept[w] = 0 /\ wAt[w] = 0)) THEN
          /\ wGen' = [wGen EXCEPT ![w] = g]
          /\ wEpoch' = [wEpoch EXCEPT ![w] = e]
          /\ UNCHANGED <<wHeld, wAt, wKept>>
       ELSE
          /\ wHeld' = [wHeld EXCEPT ![w] = TRUE]
          /\ wGen' = [wGen EXCEPT ![w] = g]
          /\ wEpoch' = [wEpoch EXCEPT ![w] = e]
          /\ wAt' = [wAt EXCEPT ![w] = 0]
          /\ wKept' = [wKept EXCEPT ![w] = 0]
    /\ sPrevUnrecorded' = [sPrevUnrecorded EXCEPT ![s] = None]
    /\ sPrevUnrecordedEpoch' = [sPrevUnrecordedEpoch EXCEPT ![s] = 0]
    /\ sMode' = [sMode EXCEPT ![s] = "recording_worker"]
    /\ UNCHANGED <<
           sessionAlive, dbOwner, dbLeaseValid, dbGen, dbWorkerEpoch, dbApplied, dbWorker, dbEndedAt, dbTask, dbWorkerReg,
           sFenced, sGen, sEpoch, sApplied, sEndedTok, sRecorded, sUnrecorded, sUnrecordedEpoch, sWorker, sBound, sSeq, sEndTarget,
           orphBind, orphRecordWorker, orphExec, orphCommit, orphRelease, orphRecordReleased, orphReleaseStale,
           releaseWipedLive, cleanupWipedFreshBind
       >>

BindSuperseded(s) ==
    LET w == sWorker[s]
        g == sGen[s]
        e == sEpoch[s]
    IN
    /\ sMode[s] = "binding"
    /\ wHeld[w]
    /\ Newer(wGen[w], wEpoch[w], g, e)
    /\ IF sEndedTok[s] THEN
          /\ sUnrecorded' = [sUnrecorded EXCEPT ![s] = sPrevUnrecorded[s]]
          /\ sUnrecordedEpoch' = [sUnrecordedEpoch EXCEPT ![s] = sPrevUnrecordedEpoch[s]]
          /\ sPrevUnrecorded' = [sPrevUnrecorded EXCEPT ![s] = None]
          /\ sPrevUnrecordedEpoch' = [sPrevUnrecordedEpoch EXCEPT ![s] = 0]
          /\ sMode' = [sMode EXCEPT ![s] = IF sPrevUnrecorded[s] /= None THEN "recording_unrecorded" ELSE "end_mark"]
          /\ UNCHANGED <<sGen, sEpoch, sApplied, sEndedTok, sRecorded, sWorker, sBound, sSeq, sEndTarget>>
       ELSE
          ClearActor(s)
    /\ UNCHANGED <<
           sessionAlive, dbOwner, dbLeaseValid, dbGen, dbWorkerEpoch, dbApplied, dbWorker, dbEndedAt, dbTask, dbWorkerReg,
           wHeld, wGen, wEpoch, wAt, wKept,
           sFenced,
           orphBind, orphRecordWorker, orphExec, orphCommit, orphRelease, orphRecordReleased, orphReleaseStale,
           releaseWipedLive, cleanupWipedFreshBind
       >>

\* Bind rejected with FailedPrecondition (wrong worker at address or missing base):
\* worker left no new state, so binding.unrecorded restores previous_unrecorded.
BindRejectedNoState(s) ==
    /\ sMode[s] = "binding"
    /\ sUnrecorded' = [sUnrecorded EXCEPT ![s] = sPrevUnrecorded[s]]
    /\ sUnrecordedEpoch' = [sUnrecordedEpoch EXCEPT ![s] = sPrevUnrecordedEpoch[s]]
    /\ sPrevUnrecorded' = [sPrevUnrecorded EXCEPT ![s] = None]
    /\ sPrevUnrecordedEpoch' = [sPrevUnrecordedEpoch EXCEPT ![s] = 0]
    /\ IF sEndedTok[s] THEN
          sMode' = [sMode EXCEPT ![s] = IF sPrevUnrecorded[s] /= None THEN "recording_unrecorded" ELSE "end_mark"]
       ELSE
          sMode' = [sMode EXCEPT ![s] = "idle"]
    /\ UNCHANGED <<
           sessionAlive, dbOwner, dbLeaseValid, dbGen, dbWorkerEpoch, dbApplied, dbWorker, dbEndedAt, dbTask, dbWorkerReg,
           wHeld, wGen, wEpoch, wAt, wKept,
           sFenced, sGen, sEpoch, sApplied, sEndedTok, sRecorded, sWorker, sBound, sSeq, sEndTarget,
           orphBind, orphRecordWorker, orphExec, orphCommit, orphRelease, orphRecordReleased, orphReleaseStale,
           releaseWipedLive, cleanupWipedFreshBind
       >>

BindTimeout(s) ==
    LET w == sWorker[s]
        g == sGen[s]
        e == sEpoch[s]
        rebuild == (sRecorded[s] /= w)
    IN
    /\ sMode[s] = "binding"
    /\ orphBind' = orphBind \cup {[gen |-> g, epoch |-> e, w |-> w, rebuild |-> rebuild]}
    /\ sPrevUnrecorded' = [sPrevUnrecorded EXCEPT ![s] = None]
    /\ sPrevUnrecordedEpoch' = [sPrevUnrecordedEpoch EXCEPT ![s] = 0]
    /\ IF sEndedTok[s] THEN
          sMode' = [sMode EXCEPT ![s] = IF sUnrecorded[s] /= None THEN "recording_unrecorded" ELSE "end_mark"]
       ELSE
          sMode' = [sMode EXCEPT ![s] = "idle"]
    /\ UNCHANGED <<
           sessionAlive, dbOwner, dbLeaseValid, dbGen, dbWorkerEpoch, dbApplied, dbWorker, dbEndedAt, dbTask, dbWorkerReg,
           wHeld, wGen, wEpoch, wAt, wKept,
           sFenced, sGen, sEpoch, sApplied, sEndedTok, sRecorded, sUnrecorded, sUnrecordedEpoch, sWorker, sBound, sSeq, sEndTarget,
           orphRecordWorker, orphExec, orphCommit, orphRelease, orphRecordReleased, orphReleaseStale,
           releaseWipedLive, cleanupWipedFreshBind
       >>

RecordWorkerStep(s) ==
    LET w == sWorker[s]
        g == sGen[s]
        e == sEpoch[s]
    IN
    /\ sMode[s] = "recording_worker"
    /\ IF g = dbGen /\ dbWorkerEpoch <= e THEN
          /\ dbWorker' = w
          /\ dbWorkerEpoch' = e
          /\ sRecorded' = [sRecorded EXCEPT ![s] = w]
          /\ sUnrecorded' = [sUnrecorded EXCEPT ![s] = None]
          /\ sUnrecordedEpoch' = [sUnrecordedEpoch EXCEPT ![s] = 0]
          /\ IF sEndedTok[s] THEN
                /\ sMode' = [sMode EXCEPT ![s] = "end_mark"]
                /\ UNCHANGED sBound
             ELSE
                /\ sBound' = [sBound EXCEPT ![s] = TRUE]
                /\ sMode' = [sMode EXCEPT ![s] = "executing"]
          /\ UNCHANGED <<sGen, sEpoch, sApplied, sEndedTok, sPrevUnrecorded, sPrevUnrecordedEpoch, sWorker, sSeq, sEndTarget>>
       ELSE
          /\ UNCHANGED <<dbWorker, dbWorkerEpoch>>
          /\ ClearActor(s)
    /\ UNCHANGED <<
           sessionAlive, dbOwner, dbLeaseValid, dbGen, dbApplied, dbEndedAt, dbTask, dbWorkerReg,
           wHeld, wGen, wEpoch, wAt, wKept,
           sFenced,
           orphBind, orphRecordWorker, orphExec, orphCommit, orphRelease, orphRecordReleased, orphReleaseStale,
           releaseWipedLive, cleanupWipedFreshBind
       >>

RecordWorkerTimeout(s) ==
    /\ sMode[s] = "recording_worker"
    /\ orphRecordWorker' = orphRecordWorker \cup {[gen |-> sGen[s], epoch |-> sEpoch[s], w |-> sWorker[s]]}
    /\ IF sEndedTok[s] THEN
          sMode' = [sMode EXCEPT ![s] = IF sUnrecorded[s] /= None THEN "recording_unrecorded" ELSE "end_mark"]
       ELSE
          sMode' = [sMode EXCEPT ![s] = "idle"]
    /\ UNCHANGED <<
           sessionAlive, dbOwner, dbLeaseValid, dbGen, dbWorkerEpoch, dbApplied, dbWorker, dbEndedAt, dbTask, dbWorkerReg,
           wHeld, wGen, wEpoch, wAt, wKept,
           sFenced, sGen, sEpoch, sApplied, sEndedTok, sRecorded, sUnrecorded, sUnrecordedEpoch, sPrevUnrecorded, sPrevUnrecordedEpoch, sWorker, sBound, sSeq, sEndTarget,
           orphBind, orphExec, orphCommit, orphRelease, orphRecordReleased, orphReleaseStale,
           releaseWipedLive, cleanupWipedFreshBind
       >>

RecordUnrecordedStep(s) ==
    LET w == sUnrecorded[s]
        g == sGen[s]
        e == sUnrecordedEpoch[s]
    IN
    /\ sMode[s] = "recording_unrecorded"
    /\ w /= None
    /\ IF g = dbGen /\ dbWorkerEpoch <= e THEN
          /\ dbWorker' = w
          /\ dbWorkerEpoch' = e
          /\ sRecorded' = [sRecorded EXCEPT ![s] = w]
          /\ sUnrecorded' = [sUnrecorded EXCEPT ![s] = None]
          /\ sUnrecordedEpoch' = [sUnrecordedEpoch EXCEPT ![s] = 0]
          /\ sMode' = [sMode EXCEPT ![s] = "end_mark"]
          /\ UNCHANGED <<sGen, sEpoch, sApplied, sEndedTok, sPrevUnrecorded, sPrevUnrecordedEpoch, sWorker, sBound, sSeq, sEndTarget>>
       ELSE
          /\ UNCHANGED <<dbWorker, dbWorkerEpoch>>
          /\ ClearActor(s)
    /\ UNCHANGED <<
           sessionAlive, dbOwner, dbLeaseValid, dbGen, dbApplied, dbEndedAt, dbTask, dbWorkerReg,
           wHeld, wGen, wEpoch, wAt, wKept,
           sFenced,
           orphBind, orphRecordWorker, orphExec, orphCommit, orphRelease, orphRecordReleased, orphReleaseStale,
           releaseWipedLive, cleanupWipedFreshBind
       >>

ExecuteCancelledByEnd(s) ==
    /\ sMode[s] = "executing"
    /\ sEndedTok[s]
    /\ orphExec' = orphExec \cup {[gen |-> sGen[s], epoch |-> sEpoch[s], w |-> sWorker[s], seq |-> sSeq[s]]}
    /\ sMode' = [sMode EXCEPT ![s] = IF sUnrecorded[s] /= None THEN "recording_unrecorded" ELSE "end_mark"]
    /\ UNCHANGED <<
           sessionAlive, dbOwner, dbLeaseValid, dbGen, dbWorkerEpoch, dbApplied, dbWorker, dbEndedAt, dbTask, dbWorkerReg,
           wHeld, wGen, wEpoch, wAt, wKept,
           sFenced, sGen, sEpoch, sApplied, sEndedTok, sRecorded, sUnrecorded, sUnrecordedEpoch, sPrevUnrecorded, sPrevUnrecordedEpoch, sWorker, sBound, sSeq, sEndTarget,
           orphBind, orphRecordWorker, orphCommit, orphRelease, orphRecordReleased, orphReleaseStale,
           releaseWipedLive, cleanupWipedFreshBind
       >>

ExecuteSucceeds(s) ==
    LET w == sWorker[s]
        g == sGen[s]
        e == sEpoch[s]
        q == sSeq[s]
    IN
    /\ sMode[s] = "executing"
    /\ ~sEndedTok[s]
    /\ dbWorkerReg[w]
    /\ wHeld[w]
    /\ wGen[w] = g
    /\ wEpoch[w] = e
    /\ (wKept[w] = q \/ q > wAt[w])
    /\ IF wKept[w] = q THEN
          UNCHANGED <<wAt, wKept>>
       ELSE
          /\ wAt' = [wAt EXCEPT ![w] = q]
          /\ wKept' = [wKept EXCEPT ![w] = q]
    /\ sMode' = [sMode EXCEPT ![s] = "committing"]
    /\ UNCHANGED <<
           sessionAlive, dbOwner, dbLeaseValid, dbGen, dbWorkerEpoch, dbApplied, dbWorker, dbEndedAt, dbTask, dbWorkerReg,
           wHeld, wGen, wEpoch,
           sFenced, sGen, sEpoch, sApplied, sEndedTok, sRecorded, sUnrecorded, sUnrecordedEpoch, sPrevUnrecorded, sPrevUnrecordedEpoch, sWorker, sBound, sSeq, sEndTarget,
           orphBind, orphRecordWorker, orphExec, orphCommit, orphRelease, orphRecordReleased, orphReleaseStale,
           releaseWipedLive, cleanupWipedFreshBind
       >>

ExecuteRejected(s) ==
    LET w == sWorker[s]
        g == sGen[s]
        e == sEpoch[s]
    IN
    /\ sMode[s] = "executing"
    /\ ~sEndedTok[s]
    /\ (~wHeld[w] \/ wGen[w] /= g \/ wEpoch[w] /= e)
    /\ IF wHeld[w] /\ Newer(wGen[w], wEpoch[w], g, e) THEN
          ClearActor(s)
       ELSE
          /\ sBound' = [sBound EXCEPT ![s] = FALSE]
          /\ sMode' = [sMode EXCEPT ![s] = "idle"]
          /\ UNCHANGED <<sGen, sEpoch, sApplied, sEndedTok, sRecorded, sUnrecorded, sUnrecordedEpoch, sPrevUnrecorded, sPrevUnrecordedEpoch, sWorker, sSeq, sEndTarget>>
    /\ UNCHANGED <<
           sessionAlive, dbOwner, dbLeaseValid, dbGen, dbWorkerEpoch, dbApplied, dbWorker, dbEndedAt, dbTask, dbWorkerReg,
           wHeld, wGen, wEpoch, wAt, wKept,
           sFenced,
           orphBind, orphRecordWorker, orphExec, orphCommit, orphRelease, orphRecordReleased, orphReleaseStale,
           releaseWipedLive, cleanupWipedFreshBind
       >>

CommitCancelledByEnd(s) ==
    /\ sMode[s] = "committing"
    /\ sEndedTok[s]
    /\ orphCommit' = orphCommit \cup {[gen |-> sGen[s], seq |-> sSeq[s]]}
    /\ sMode' = [sMode EXCEPT ![s] = IF sUnrecorded[s] /= None THEN "recording_unrecorded" ELSE "end_mark"]
    /\ UNCHANGED <<
           sessionAlive, dbOwner, dbLeaseValid, dbGen, dbWorkerEpoch, dbApplied, dbWorker, dbEndedAt, dbTask, dbWorkerReg,
           wHeld, wGen, wEpoch, wAt, wKept,
           sFenced, sGen, sEpoch, sApplied, sEndedTok, sRecorded, sUnrecorded, sUnrecordedEpoch, sPrevUnrecorded, sPrevUnrecordedEpoch, sWorker, sBound, sSeq, sEndTarget,
           orphBind, orphRecordWorker, orphExec, orphRelease, orphRecordReleased, orphReleaseStale,
           releaseWipedLive, cleanupWipedFreshBind
       >>

CommitTaskStep(s) ==
    LET g == sGen[s]
        q == sSeq[s]
        allowed == g = dbGen /\ (~CheckEndedOnCommit \/ ~dbEndedAt)
    IN
    /\ sMode[s] = "committing"
    /\ ~sEndedTok[s]
    /\ IF allowed THEN
          /\ IF dbTask[q] = "pending" /\ dbApplied < q THEN
                /\ dbTask' = [dbTask EXCEPT ![q] = "ok"]
                /\ dbApplied' = q
             ELSE
                UNCHANGED <<dbTask, dbApplied>>
          /\ sApplied' = [sApplied EXCEPT ![s] = q]
          /\ sMode' = [sMode EXCEPT ![s] = "idle"]
          /\ UNCHANGED <<sGen, sEpoch, sEndedTok, sRecorded, sUnrecorded, sUnrecordedEpoch, sPrevUnrecorded, sPrevUnrecordedEpoch, sWorker, sBound, sSeq, sEndTarget>>
       ELSE
          /\ UNCHANGED <<dbTask, dbApplied>>
          /\ ClearActor(s)
    /\ UNCHANGED <<
           sessionAlive, dbOwner, dbLeaseValid, dbGen, dbWorkerEpoch, dbWorker, dbEndedAt, dbWorkerReg,
           wHeld, wGen, wEpoch, wAt, wKept,
           sFenced,
           orphBind, orphRecordWorker, orphExec, orphCommit, orphRelease, orphRecordReleased, orphReleaseStale,
           releaseWipedLive, cleanupWipedFreshBind
       >>

\* ---- Model end and trainer release ----

EndModelMarkStep(s) ==
    LET g == sGen[s]
    IN
    /\ sMode[s] = "end_mark"
    /\ IF g = dbGen THEN
          /\ IF ~dbEndedAt THEN
                /\ dbEndedAt' = TRUE
                /\ dbTask' = [q \in 1..MaxSeq |-> IF dbTask[q] = "pending" THEN "ended" ELSE dbTask[q]]
             ELSE
                UNCHANGED <<dbEndedAt, dbTask>>
          /\ IF dbWorker = None THEN
                ClearActor(s)
             ELSE
                /\ sEndTarget' = [sEndTarget EXCEPT ![s] = dbWorker]
                /\ sMode' = [sMode EXCEPT ![s] = "end_release"]
                /\ UNCHANGED <<sGen, sEpoch, sApplied, sEndedTok, sRecorded, sUnrecorded, sUnrecordedEpoch, sPrevUnrecorded, sPrevUnrecordedEpoch, sWorker, sBound, sSeq>>
       ELSE
          /\ UNCHANGED <<dbEndedAt, dbTask>>
          /\ ClearActor(s)
    /\ UNCHANGED <<
           sessionAlive, dbOwner, dbLeaseValid, dbGen, dbWorkerEpoch, dbApplied, dbWorker, dbWorkerReg,
           wHeld, wGen, wEpoch, wAt, wKept,
           sFenced,
           orphBind, orphRecordWorker, orphExec, orphCommit, orphRelease, orphRecordReleased, orphReleaseStale,
           releaseWipedLive, cleanupWipedFreshBind
       >>

EndReleaseStep(s) ==
    LET w == sEndTarget[s]
    IN
    /\ sMode[s] = "end_release"
    /\ w /= None
    /\ IF dbWorkerReg[w] THEN
          /\ releaseWipedLive' = (releaseWipedLive \/ (~dbEndedAt /\ wHeld[w]))
          /\ wHeld' = [wHeld EXCEPT ![w] = FALSE]
          /\ wGen' = [wGen EXCEPT ![w] = 0]
          /\ wEpoch' = [wEpoch EXCEPT ![w] = 0]
          /\ wAt' = [wAt EXCEPT ![w] = 0]
          /\ wKept' = [wKept EXCEPT ![w] = 0]
       ELSE
          UNCHANGED <<wHeld, wGen, wEpoch, wAt, wKept, releaseWipedLive>>
    /\ sMode' = [sMode EXCEPT ![s] = "end_record_released"]
    /\ UNCHANGED <<
           sessionAlive, dbOwner, dbLeaseValid, dbGen, dbWorkerEpoch, dbApplied, dbWorker, dbEndedAt, dbTask, dbWorkerReg,
           sFenced, sGen, sEpoch, sApplied, sEndedTok, sRecorded, sUnrecorded, sUnrecordedEpoch, sPrevUnrecorded, sPrevUnrecordedEpoch, sWorker, sBound, sSeq, sEndTarget,
           orphBind, orphRecordWorker, orphExec, orphCommit, orphRelease, orphRecordReleased, orphReleaseStale,
           cleanupWipedFreshBind
       >>

EndReleaseFail(s) ==
    /\ sMode[s] = "end_release"
    /\ dbWorkerReg[sEndTarget[s]]
    /\ orphRelease' = orphRelease \cup {sEndTarget[s]}
    /\ ClearActor(s)
    /\ UNCHANGED <<
           sessionAlive, dbOwner, dbLeaseValid, dbGen, dbWorkerEpoch, dbApplied, dbWorker, dbEndedAt, dbTask, dbWorkerReg,
           wHeld, wGen, wEpoch, wAt, wKept,
           sFenced,
           orphBind, orphRecordWorker, orphExec, orphCommit, orphRecordReleased, orphReleaseStale,
           releaseWipedLive, cleanupWipedFreshBind
       >>

RecordReleasedStep(s) ==
    LET g == sGen[s]
        w == sEndTarget[s]
    IN
    /\ sMode[s] = "end_record_released"
    /\ IF g = dbGen /\ dbEndedAt /\ dbWorker = w THEN
          dbWorker' = None
       ELSE
          UNCHANGED dbWorker
    /\ ClearActor(s)
    /\ UNCHANGED <<
           sessionAlive, dbOwner, dbLeaseValid, dbGen, dbWorkerEpoch, dbApplied, dbEndedAt, dbTask, dbWorkerReg,
           wHeld, wGen, wEpoch, wAt, wKept,
           sFenced,
           orphBind, orphRecordWorker, orphExec, orphCommit, orphRelease, orphRecordReleased, orphReleaseStale,
           releaseWipedLive, cleanupWipedFreshBind
       >>

\* ---- Worker lifecycle and stale-held cleanup ----

WorkerDeregisterPartition(w) ==
    /\ dbWorkerReg[w]
    /\ dbWorkerReg' = [dbWorkerReg EXCEPT ![w] = FALSE]
    /\ UNCHANGED <<
           sessionAlive, dbOwner, dbLeaseValid, dbGen, dbWorkerEpoch, dbApplied, dbWorker, dbEndedAt, dbTask,
           wHeld, wGen, wEpoch, wAt, wKept,
           sFenced, sMode, sGen, sEpoch, sApplied, sEndedTok, sRecorded, sUnrecorded, sUnrecordedEpoch, sPrevUnrecorded, sPrevUnrecordedEpoch, sWorker, sBound, sSeq, sEndTarget,
           orphBind, orphRecordWorker, orphExec, orphCommit, orphRelease, orphRecordReleased, orphReleaseStale,
           releaseWipedLive, cleanupWipedFreshBind
       >>

WorkerCrash(w) ==
    /\ dbWorkerReg[w] \/ wHeld[w]
    /\ dbWorkerReg' = [dbWorkerReg EXCEPT ![w] = FALSE]
    /\ wHeld' = [wHeld EXCEPT ![w] = FALSE]
    /\ wGen' = [wGen EXCEPT ![w] = 0]
    /\ wEpoch' = [wEpoch EXCEPT ![w] = 0]
    /\ wAt' = [wAt EXCEPT ![w] = 0]
    /\ wKept' = [wKept EXCEPT ![w] = 0]
    /\ orphReleaseStale' = {m \in orphReleaseStale : m.w /= w}
    /\ UNCHANGED <<
           sessionAlive, dbOwner, dbLeaseValid, dbGen, dbWorkerEpoch, dbApplied, dbWorker, dbEndedAt, dbTask,
           sFenced, sMode, sGen, sEpoch, sApplied, sEndedTok, sRecorded, sUnrecorded, sUnrecordedEpoch, sPrevUnrecorded, sPrevUnrecordedEpoch, sWorker, sBound, sSeq, sEndTarget,
           orphBind, orphRecordWorker, orphExec, orphCommit, orphRelease, orphRecordReleased,
           releaseWipedLive, cleanupWipedFreshBind
       >>

\* Worker calls Register (select_stale_held_models.sql) and spawns async release_stale
\* tasks rather than dropping state atomically during registration.
WorkerRegister(w) ==
    LET superseded == IF CheckWorkerEpoch
                      THEN Newer(dbGen, dbWorkerEpoch, wGen[w], wEpoch[w])
                      ELSE dbGen > wGen[w]
        isStale == ~DropStaleCleanup /\ wHeld[w] /\ (dbEndedAt \/ (superseded /\ dbWorker /= w))
        msg == [w |-> w, gen |-> wGen[w], epoch |-> wEpoch[w]]
    IN
    /\ (~dbWorkerReg[w] \/ (isStale /\ msg \notin orphReleaseStale))
    /\ dbWorkerReg' = [dbWorkerReg EXCEPT ![w] = TRUE]
    /\ orphReleaseStale' = IF isStale THEN orphReleaseStale \cup {msg} ELSE orphReleaseStale
    /\ UNCHANGED <<
           sessionAlive, dbOwner, dbLeaseValid, dbGen, dbWorkerEpoch, dbApplied, dbWorker, dbEndedAt, dbTask,
           wHeld, wGen, wEpoch, wAt, wKept,
           sFenced, sMode, sGen, sEpoch, sApplied, sEndedTok, sRecorded, sUnrecorded, sUnrecordedEpoch, sPrevUnrecorded, sPrevUnrecordedEpoch, sWorker, sBound, sSeq, sEndTarget,
           orphBind, orphRecordWorker, orphExec, orphCommit, orphRelease, orphRecordReleased,
           releaseWipedLive, cleanupWipedFreshBind
       >>

\* Async training::release_stale acquires the slot and re-checks
\* `(bound.generation, bound.worker_epoch) <= (generation, worker_epoch)`.
DeliverReleaseStale(msg) ==
    /\ msg \in orphReleaseStale
    /\ orphReleaseStale' = orphReleaseStale \ {msg}
    /\ LET w == msg.w
           shouldDrop == wHeld[w] /\ (~CheckReleaseStaleGuard \/ ~Newer(wGen[w], wEpoch[w], msg.gen, msg.epoch))
           freshActive == \E s \in Servers :
               sMode[s] \in {"recording_worker", "executing", "committing"}
               /\ sGen[s] = dbGen
               /\ sWorker[s] = w
               /\ wGen[w] = sGen[s]
               /\ wEpoch[w] = sEpoch[s]
               /\ ~dbEndedAt
       IN
       /\ cleanupWipedFreshBind' = (cleanupWipedFreshBind \/ (shouldDrop /\ freshActive))
       /\ IF shouldDrop THEN
             /\ wHeld' = [wHeld EXCEPT ![w] = FALSE]
             /\ wGen' = [wGen EXCEPT ![w] = 0]
             /\ wEpoch' = [wEpoch EXCEPT ![w] = 0]
             /\ wAt' = [wAt EXCEPT ![w] = 0]
             /\ wKept' = [wKept EXCEPT ![w] = 0]
          ELSE
             UNCHANGED <<wHeld, wGen, wEpoch, wAt, wKept>>
    /\ UNCHANGED <<
           sessionAlive, dbOwner, dbLeaseValid, dbGen, dbWorkerEpoch, dbApplied, dbWorker, dbEndedAt, dbTask, dbWorkerReg,
           sFenced, sMode, sGen, sEpoch, sApplied, sEndedTok, sRecorded, sUnrecorded, sUnrecordedEpoch, sPrevUnrecorded, sPrevUnrecordedEpoch, sWorker, sBound, sSeq, sEndTarget,
           orphBind, orphRecordWorker, orphExec, orphCommit, orphRelease, orphRecordReleased,
           releaseWipedLive
       >>

\* ---- Delivery of in-flight orphaned messages ----

DeliverOrphBind(msg) ==
    /\ msg \in orphBind
    /\ orphBind' = orphBind \ {msg}
    /\ LET w == msg.w
           g == msg.gen
           e == msg.epoch
           rebuild == msg.rebuild
       IN
       IF ~dbWorkerReg[w] \/ (wHeld[w] /\ Newer(wGen[w], wEpoch[w], g, e)) THEN
          UNCHANGED <<wHeld, wGen, wEpoch, wAt, wKept>>
       ELSE IF wHeld[w] /\ (~rebuild \/ (wKept[w] = 0 /\ wAt[w] = 0)) THEN
          /\ wGen' = [wGen EXCEPT ![w] = g]
          /\ wEpoch' = [wEpoch EXCEPT ![w] = e]
          /\ UNCHANGED <<wHeld, wAt, wKept>>
       ELSE
          /\ wHeld' = [wHeld EXCEPT ![w] = TRUE]
          /\ wGen' = [wGen EXCEPT ![w] = g]
          /\ wEpoch' = [wEpoch EXCEPT ![w] = e]
          /\ wAt' = [wAt EXCEPT ![w] = 0]
          /\ wKept' = [wKept EXCEPT ![w] = 0]
    /\ UNCHANGED <<
           sessionAlive, dbOwner, dbLeaseValid, dbGen, dbWorkerEpoch, dbApplied, dbWorker, dbEndedAt, dbTask, dbWorkerReg,
           sFenced, sMode, sGen, sEpoch, sApplied, sEndedTok, sRecorded, sUnrecorded, sUnrecordedEpoch, sPrevUnrecorded, sPrevUnrecordedEpoch, sWorker, sBound, sSeq, sEndTarget,
           orphRecordWorker, orphExec, orphCommit, orphRelease, orphRecordReleased, orphReleaseStale,
           releaseWipedLive, cleanupWipedFreshBind
       >>

DeliverOrphRecordWorker(msg) ==
    /\ msg \in orphRecordWorker
    /\ orphRecordWorker' = orphRecordWorker \ {msg}
    /\ IF msg.gen = dbGen /\ dbWorkerEpoch <= msg.epoch THEN
          /\ dbWorker' = msg.w
          /\ dbWorkerEpoch' = msg.epoch
       ELSE
          UNCHANGED <<dbWorker, dbWorkerEpoch>>
    /\ UNCHANGED <<
           sessionAlive, dbOwner, dbLeaseValid, dbGen, dbApplied, dbEndedAt, dbTask, dbWorkerReg,
           wHeld, wGen, wEpoch, wAt, wKept,
           sFenced, sMode, sGen, sEpoch, sApplied, sEndedTok, sRecorded, sUnrecorded, sUnrecordedEpoch, sPrevUnrecorded, sPrevUnrecordedEpoch, sWorker, sBound, sSeq, sEndTarget,
           orphBind, orphExec, orphCommit, orphRelease, orphRecordReleased, orphReleaseStale,
           releaseWipedLive, cleanupWipedFreshBind
       >>

DeliverOrphExec(msg) ==
    /\ msg \in orphExec
    /\ orphExec' = orphExec \ {msg}
    /\ LET w == msg.w
           g == msg.gen
           e == msg.epoch
           q == msg.seq
       IN
       IF dbWorkerReg[w] /\ wHeld[w] /\ wGen[w] = g /\ wEpoch[w] = e /\ q > wAt[w] THEN
          /\ wAt' = [wAt EXCEPT ![w] = q]
          /\ wKept' = [wKept EXCEPT ![w] = q]
       ELSE
          UNCHANGED <<wAt, wKept>>
    /\ UNCHANGED <<
           sessionAlive, dbOwner, dbLeaseValid, dbGen, dbWorkerEpoch, dbApplied, dbWorker, dbEndedAt, dbTask, dbWorkerReg,
           wHeld, wGen, wEpoch,
           sFenced, sMode, sGen, sEpoch, sApplied, sEndedTok, sRecorded, sUnrecorded, sUnrecordedEpoch, sPrevUnrecorded, sPrevUnrecordedEpoch, sWorker, sBound, sSeq, sEndTarget,
           orphBind, orphRecordWorker, orphCommit, orphRelease, orphRecordReleased, orphReleaseStale,
           releaseWipedLive, cleanupWipedFreshBind
       >>

DeliverOrphCommit(msg) ==
    /\ msg \in orphCommit
    /\ orphCommit' = orphCommit \ {msg}
    /\ IF msg.gen = dbGen /\ (~CheckEndedOnCommit \/ ~dbEndedAt) /\ dbApplied < msg.seq
          /\ (dbTask[msg.seq] = "pending" \/ ~CheckEndedOnCommit) THEN
          /\ dbTask' = [dbTask EXCEPT ![msg.seq] = "ok"]
          /\ dbApplied' = msg.seq
       ELSE
          UNCHANGED <<dbTask, dbApplied>>
    /\ UNCHANGED <<
           sessionAlive, dbOwner, dbLeaseValid, dbGen, dbWorkerEpoch, dbWorker, dbEndedAt, dbWorkerReg,
           wHeld, wGen, wEpoch, wAt, wKept,
           sFenced, sMode, sGen, sEpoch, sApplied, sEndedTok, sRecorded, sUnrecorded, sUnrecordedEpoch, sPrevUnrecorded, sPrevUnrecordedEpoch, sWorker, sBound, sSeq, sEndTarget,
           orphBind, orphRecordWorker, orphExec, orphRelease, orphRecordReleased, orphReleaseStale,
           releaseWipedLive, cleanupWipedFreshBind
       >>

DeliverOrphRelease(w) ==
    /\ w \in orphRelease
    /\ orphRelease' = orphRelease \ {w}
    /\ releaseWipedLive' = (releaseWipedLive \/ (~dbEndedAt /\ wHeld[w]))
    /\ IF dbWorkerReg[w] THEN
          /\ wHeld' = [wHeld EXCEPT ![w] = FALSE]
          /\ wGen' = [wGen EXCEPT ![w] = 0]
          /\ wEpoch' = [wEpoch EXCEPT ![w] = 0]
          /\ wAt' = [wAt EXCEPT ![w] = 0]
          /\ wKept' = [wKept EXCEPT ![w] = 0]
       ELSE
          UNCHANGED <<wHeld, wGen, wEpoch, wAt, wKept>>
    /\ UNCHANGED <<
           sessionAlive, dbOwner, dbLeaseValid, dbGen, dbWorkerEpoch, dbApplied, dbWorker, dbEndedAt, dbTask, dbWorkerReg,
           sFenced, sMode, sGen, sEpoch, sApplied, sEndedTok, sRecorded, sUnrecorded, sUnrecordedEpoch, sPrevUnrecorded, sPrevUnrecordedEpoch, sWorker, sBound, sSeq, sEndTarget,
           orphBind, orphRecordWorker, orphExec, orphCommit, orphRecordReleased, orphReleaseStale,
           cleanupWipedFreshBind
       >>

DeliverOrphRecordReleased(msg) ==
    /\ msg \in orphRecordReleased
    /\ orphRecordReleased' = orphRecordReleased \ {msg}
    /\ IF msg.gen = dbGen /\ dbEndedAt /\ dbWorker = msg.w THEN
          dbWorker' = None
       ELSE
          UNCHANGED dbWorker
    /\ UNCHANGED <<
           sessionAlive, dbOwner, dbLeaseValid, dbGen, dbWorkerEpoch, dbApplied, dbEndedAt, dbTask, dbWorkerReg,
           wHeld, wGen, wEpoch, wAt, wKept,
           sFenced, sMode, sGen, sEpoch, sApplied, sEndedTok, sRecorded, sUnrecorded, sUnrecordedEpoch, sPrevUnrecorded, sPrevUnrecordedEpoch, sWorker, sBound, sSeq, sEndTarget,
           orphBind, orphRecordWorker, orphExec, orphCommit, orphRelease, orphReleaseStale,
           releaseWipedLive, cleanupWipedFreshBind
       >>

Next ==
    \/ \E q \in 1..MaxSeq : InsertTask(q)
    \/ FinishSession
    \/ ExpireLease
    \/ \E s \in Servers :
        \/ RenewLease(s)
        \/ SelfFence(s)
        \/ ActorIdleToEnd(s)
        \/ \E w \in Workers : ActorDispatch(s, w)
        \/ BindSucceeds(s)
        \/ BindSuperseded(s)
        \/ BindRejectedNoState(s)
        \/ BindTimeout(s)
        \/ RecordWorkerStep(s)
        \/ RecordWorkerTimeout(s)
        \/ RecordUnrecordedStep(s)
        \/ ExecuteCancelledByEnd(s)
        \/ ExecuteSucceeds(s)
        \/ ExecuteRejected(s)
        \/ CommitCancelledByEnd(s)
        \/ CommitTaskStep(s)
        \/ EndModelMarkStep(s)
        \/ EndReleaseStep(s)
        \/ EndReleaseFail(s)
        \/ RecordReleasedStep(s)
    \/ \E w \in Workers :
        \/ WorkerDeregisterPartition(w)
        \/ WorkerCrash(w)
        \/ WorkerRegister(w)
    \/ \E msg \in orphReleaseStale : DeliverReleaseStale(msg)
    \/ \E msg \in orphBind : DeliverOrphBind(msg)
    \/ \E msg \in orphRecordWorker : DeliverOrphRecordWorker(msg)
    \/ \E msg \in orphExec : DeliverOrphExec(msg)
    \/ \E msg \in orphCommit : DeliverOrphCommit(msg)
    \/ \E w \in orphRelease : DeliverOrphRelease(w)
    \/ \E msg \in orphRecordReleased : DeliverOrphRecordReleased(msg)

Spec == Init /\ [][Next]_vars

\* ==================== SAFETY INVARIANTS ====================

NoPendingAfterEnd ==
    dbEndedAt => \A q \in 1..MaxSeq : dbTask[q] /= "pending"

AppliedConsistent ==
    \A q \in 1..MaxSeq : (q <= dbApplied) <=> (dbTask[q] = "ok")

ReleaseNeverWipesLive == ~releaseWipedLive

CleanupNeverWipesFreshBind == ~cleanupWipedFreshBind

UniqueActiveGen ==
    \A s1, s2 \in Servers :
        (sMode[s1] /= "none" /\ sMode[s2] /= "none" /\ sGen[s1] = dbGen /\ sGen[s2] = dbGen /\ dbGen > 0)
        => s1 = s2

WorkerNotFarAhead ==
    \A w \in Workers : (wHeld[w] /\ w = dbWorker) => wAt[w] <= dbApplied + 1

MonotonicEndAndOutcomes ==
    [][ /\ (dbEndedAt => (dbEndedAt' /\ dbApplied' = dbApplied))
        /\ \A q \in 1..MaxSeq :
               (dbTask[q] \in {"ok", "ended"}) => dbTask'[q] = dbTask[q]
        /\ dbGen' >= dbGen
        /\ dbApplied' >= dbApplied
    ]_vars

\* ==================== END-CLEANUP LIVENESS ====================

S1 == CHOOSE s \in Servers : TRUE
W1 == CHOOSE w \in Workers : TRUE
W2 == CHOOSE w \in Workers : w /= W1

\* Post-FinishSession states with in-flight Bind/record_worker, partitioned workers,
\* and pending tasks. Under fairness of renewals, end steps, worker heartbeats, and
\* orphan delivery, every run must reach and remain in Clean.
InitEnded ==
    /\ sessionAlive = FALSE
    /\ dbOwner = S1
    /\ dbLeaseValid \in BOOLEAN
    /\ dbGen = 1
    /\ dbWorkerEpoch \in {0, 1}
    /\ dbApplied = 0
    /\ dbWorker \in {None, W1}
    /\ dbEndedAt = FALSE
    /\ dbTask \in {[q \in 1..MaxSeq |-> "absent"], [q \in 1..MaxSeq |-> "pending"]}
    /\ dbWorkerReg \in [Workers -> BOOLEAN]
    /\ wHeld \in [Workers -> BOOLEAN]
    /\ wGen = [w \in Workers |-> IF wHeld[w] THEN 1 ELSE 0]
    /\ wEpoch = [w \in Workers |-> IF wHeld[w] THEN 1 ELSE 0]
    /\ wAt = [w \in Workers |-> 0]
    /\ wKept = [w \in Workers |-> 0]
    /\ sFenced = [s \in Servers |-> FALSE]
    /\ sMode \in {
           [s \in Servers |-> "none"],
           [s \in Servers |-> IF s = S1 THEN "binding" ELSE "none"],
           [s \in Servers |-> IF s = S1 THEN "recording_worker" ELSE "none"],
           [s \in Servers |-> IF s = S1 THEN "recording_unrecorded" ELSE "none"]
       }
    /\ sGen = [s \in Servers |-> IF sMode[s] = "none" THEN 0 ELSE 1]
    /\ sEpoch = [s \in Servers |-> IF sMode[s] = "none" THEN 0 ELSE 1]
    /\ sApplied = [s \in Servers |-> 0]
    /\ sEndedTok = [s \in Servers |-> sMode[s] /= "none"]
    /\ sRecorded = [s \in Servers |-> None]
    /\ sUnrecorded = [s \in Servers |-> IF sMode[s] \in {"binding", "recording_worker", "recording_unrecorded"} THEN W1 ELSE None]
    /\ sUnrecordedEpoch = [s \in Servers |-> IF sMode[s] \in {"binding", "recording_worker", "recording_unrecorded"} THEN 1 ELSE 0]
    /\ sPrevUnrecorded = [s \in Servers |-> None]
    /\ sPrevUnrecordedEpoch = [s \in Servers |-> 0]
    /\ sWorker = [s \in Servers |-> IF sMode[s] = "none" THEN None ELSE W1]
    /\ sBound = [s \in Servers |-> FALSE]
    /\ sSeq = [s \in Servers |-> 0]
    /\ sEndTarget = [s \in Servers |-> None]
    /\ orphBind \in { {}, {[gen |-> 1, epoch |-> 1, w |-> W1, rebuild |-> TRUE]}, {[gen |-> 1, epoch |-> 1, w |-> W2, rebuild |-> TRUE]} }
    /\ orphRecordWorker \in { {}, {[gen |-> 1, epoch |-> 1, w |-> W1]} }
    /\ orphExec = {}
    /\ orphCommit = {}
    /\ orphRelease = {}
    /\ orphRecordReleased = {}
    /\ orphReleaseStale = {}
    /\ releaseWipedLive = FALSE
    /\ cleanupWipedFreshBind = FALSE

NextEnded ==
    \/ \E s \in Servers :
        \/ RenewLease(s)
        \/ BindSucceeds(s)
        \/ BindSuperseded(s)
        \/ RecordWorkerStep(s)
        \/ RecordUnrecordedStep(s)
        \/ EndModelMarkStep(s)
        \/ EndReleaseStep(s)
        \/ RecordReleasedStep(s)
    \/ \E w \in Workers : WorkerRegister(w)
    \/ \E msg \in orphReleaseStale : DeliverReleaseStale(msg)
    \/ \E msg \in orphBind : DeliverOrphBind(msg)
    \/ \E msg \in orphRecordWorker : DeliverOrphRecordWorker(msg)
    \/ \E w \in orphRelease : DeliverOrphRelease(w)
    \/ \E msg \in orphRecordReleased : DeliverOrphRecordReleased(msg)

FairnessEnded ==
    /\ \A s \in Servers :
        /\ WF_vars(RenewLease(s))
        /\ WF_vars(BindSucceeds(s))
        /\ WF_vars(BindSuperseded(s))
        /\ WF_vars(RecordWorkerStep(s))
        /\ WF_vars(RecordUnrecordedStep(s))
        /\ WF_vars(EndModelMarkStep(s))
        /\ WF_vars(EndReleaseStep(s))
        /\ WF_vars(RecordReleasedStep(s))
    /\ \A w \in Workers : WF_vars(WorkerRegister(w))
    /\ WF_vars(\E msg \in orphReleaseStale : DeliverReleaseStale(msg))
    /\ WF_vars(\E msg \in orphBind : DeliverOrphBind(msg))
    /\ WF_vars(\E msg \in orphRecordWorker : DeliverOrphRecordWorker(msg))
    /\ WF_vars(\E w \in orphRelease : DeliverOrphRelease(w))
    /\ WF_vars(\E msg \in orphRecordReleased : DeliverOrphRecordReleased(msg))

SpecEnded == InitEnded /\ [][NextEnded]_vars /\ FairnessEnded

Clean ==
    /\ dbEndedAt
    /\ dbWorker = None
    /\ \A q \in 1..MaxSeq : dbTask[q] /= "pending"
    /\ \A w \in Workers : ~wHeld[w]

EventuallyCleanForever == <>[]Clean

\* ==================== SAME-GENERATION TRAINER-SWITCH LIVENESS ====================

\* Active live model at generation 1: W1 was bound at epoch 1 and temporarily lost
\* registration while keeping its state; S1 stays at generation 1 and starts binding
\* W2 at epoch 2 (with optional delayed epoch-1 record_worker from W1). W2 must never
\* be wiped while unrecorded, delayed epoch-1 record_worker must not clobber W2, and
\* W1 must drop its orphaned state without ending the model or bumping generation.
InitSameGenSwitch ==
    /\ sessionAlive = TRUE
    /\ dbOwner = S1
    /\ dbLeaseValid = TRUE
    /\ dbGen = 1
    /\ dbWorkerEpoch = 1
    /\ dbApplied = 0
    /\ dbWorker = W1
    /\ dbEndedAt = FALSE
    /\ dbTask = [q \in 1..MaxSeq |-> "pending"]
    /\ dbWorkerReg = [w \in Workers |-> IF w = W1 THEN FALSE ELSE TRUE]
    /\ wHeld = [w \in Workers |-> IF w = W1 THEN TRUE ELSE FALSE]
    /\ wGen = [w \in Workers |-> IF w = W1 THEN 1 ELSE 0]
    /\ wEpoch = [w \in Workers |-> IF w = W1 THEN 1 ELSE 0]
    /\ wAt = [w \in Workers |-> 0]
    /\ wKept = [w \in Workers |-> 0]
    /\ sFenced = [s \in Servers |-> FALSE]
    /\ sMode = [s \in Servers |-> IF s = S1 THEN "binding" ELSE "none"]
    /\ sGen = [s \in Servers |-> IF s = S1 THEN 1 ELSE 0]
    /\ sEpoch = [s \in Servers |-> IF s = S1 THEN 2 ELSE 0]
    /\ sApplied = [s \in Servers |-> 0]
    /\ sEndedTok = [s \in Servers |-> FALSE]
    /\ sRecorded = [s \in Servers |-> IF s = S1 THEN W1 ELSE None]
    /\ sUnrecorded = [s \in Servers |-> IF s = S1 THEN W2 ELSE None]
    /\ sUnrecordedEpoch = [s \in Servers |-> IF s = S1 THEN 2 ELSE 0]
    /\ sPrevUnrecorded = [s \in Servers |-> None]
    /\ sPrevUnrecordedEpoch = [s \in Servers |-> 0]
    /\ sWorker = [s \in Servers |-> IF s = S1 THEN W2 ELSE None]
    /\ sBound = [s \in Servers |-> FALSE]
    /\ sSeq = [s \in Servers |-> 1]
    /\ sEndTarget = [s \in Servers |-> None]
    /\ orphBind = {}
    /\ orphRecordWorker \in { {}, {[gen |-> 1, epoch |-> 1, w |-> W1]} }
    /\ orphExec = {}
    /\ orphCommit = {}
    /\ orphRelease = {}
    /\ orphRecordReleased = {}
    /\ orphReleaseStale = {}
    /\ releaseWipedLive = FALSE
    /\ cleanupWipedFreshBind = FALSE

NextSameGenSwitch ==
    \/ BindSucceeds(S1)
    \/ RecordWorkerStep(S1)
    \/ ExecuteSucceeds(S1)
    \/ CommitTaskStep(S1)
    \/ \E w \in Workers : WorkerRegister(w)
    \/ \E msg \in orphReleaseStale : DeliverReleaseStale(msg)
    \/ \E msg \in orphRecordWorker : DeliverOrphRecordWorker(msg)

FairnessSameGenSwitch ==
    /\ WF_vars(BindSucceeds(S1))
    /\ WF_vars(RecordWorkerStep(S1))
    /\ WF_vars(ExecuteSucceeds(S1))
    /\ WF_vars(CommitTaskStep(S1))
    /\ \A w \in Workers : WF_vars(WorkerRegister(w))
    /\ WF_vars(\E msg \in orphReleaseStale : DeliverReleaseStale(msg))
    /\ WF_vars(\E msg \in orphRecordWorker : DeliverOrphRecordWorker(msg))

SpecSameGenSwitch == InitSameGenSwitch /\ [][NextSameGenSwitch]_vars /\ FairnessSameGenSwitch

SameGenOrphanReclaimed ==
    /\ dbGen = 1
    /\ ~dbEndedAt
    /\ dbWorker = W2
    /\ ~wHeld[W1]
    /\ wHeld[W2]

EventuallySameGenReclaimed == <>[]SameGenOrphanReclaimed

====
