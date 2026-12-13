---- MODULE RecoveryAndSweep ----
EXTENDS Naturals, Sequences, FiniteSets, TLC

\* ADR 0005: task execution, kept responses, dirty-state drop, Bind/rebuild,
\* (generation, worker_epoch) fencing, replay, auto checkpoints (keep latest 2),
\* multi-file upload freshness (both auto checkpoints and task outputs, including
\* cross-generation Sent::Kept handoff) vs sweep.grace, task sweep, and object sweep.
\*
\* Source mapping:
\*   crates/server/src/model/dispatch.rs          -> StartAttempt, BindLookup, BindRPC,
\*                                                   RecordWorker, ReplayStep, ExecuteRPC,
\*                                                   ExecuteSave*, CommitTask, SaveAutoCkpt*,
\*                                                   RecordAutoCkpt
\*   crates/worker/src/training.rs                -> worker Bind, Execute, refresh_stale,
\*                                                   Checkpoint, UploadState::flush
\*   crates/meta/sql/record_worker.sql            -> RecordWorker
\*   crates/meta/sql/record_auto_checkpoint.sql   -> RecordAutoCkpt
\*   crates/meta/sql/delete_expired_tasks.sql     -> SweepExpiredTask
\*   crates/meta/sql/select_retained_prefixes.sql +
\*     crates/server/src/sweep.rs                 -> SweepUnreferenced*

CONSTANTS
    Servers,              \* {s1, s2}
    Workers,              \* {w1, w2}
    None,                 \* model value
    MaxGen,               \* 2
    MaxEpoch,             \* 2 or 3
    MaxSeq,               \* 2 or 3
    TaskKinds,            \* sequence of length MaxSeq over {"step", "noop", "save"}
    AllowPartition,       \* TRUE: include non-crashing worker partition; FALSE: faster 3-step sweep/trim
    ModelMultiFileUpload, \* TRUE: split auto-ckpt upload into part1/part2 with aging past sweep.grace
    ModelTaskUpload,      \* TRUE: split "save" task upload into part1/part2 with commit & Sent::Kept aging
    RefreshStaleUpload,   \* TRUE: worker restarts/refreshes stale upload & server retries/abandons; FALSE: mutation test
    RespectGrace,         \* TRUE: object sweep respects sweep.grace; FALSE: mutation test
    CheckKept,            \* TRUE: real worker kept-response dedupe; FALSE: mutation test
    CheckRebuild          \* TRUE: real `rebuild = (recorded != worker)`; FALSE: mutation test

Sym == Permutations(Servers) \cup Permutations(Workers)
TwoSteps == <<"step", "step">>
AllSteps == <<"step", "step", "step">>
StepNoopStep == <<"step", "noop", "step">>
StepSave == <<"step", "save">>

Newer(g1, e1, g2, e2) == (g1 > g2) \/ (g1 = g2 /\ e1 > e2)

VARIABLES
    \* Postgres state
    dbOwner,
    dbLeaseValid,
    dbGen,
    dbWorkerEpoch,
    dbApplied,
    dbWorker,
    dbTask,            \* [1..MaxSeq -> {"pending", "ok", "failed", "swept"}]
    dbTaskOutGen,      \* [1..MaxSeq -> 0..MaxGen] (generation prefix recorded for committed "save" task)
    dbAutoCkpts,       \* SUBSET [seq: 1..MaxSeq, gen: 1..MaxGen]
    dbWorkerReg,       \* [Workers -> BOOLEAN]
    \* Object store:
    \*   auto checkpoint files:
    \*     objPart1: SUBSET [seq: 1..MaxSeq, gen: 1..MaxGen, hist: Seq(1..MaxSeq), aged: BOOLEAN]
    \*     objPart2: SUBSET [seq: 1..MaxSeq, gen: 1..MaxGen, aged: BOOLEAN]
    \*   task output files ("save" tasks):
    \*     taskObjPart1, taskObjPart2: SUBSET [seq: 1..MaxSeq, gen: 1..MaxGen, aged: BOOLEAN]
    objPart1,
    objPart2,
    taskObjPart1,
    taskObjPart2,
    \* Worker local state (crates/worker/src/training.rs)
    wHeld,
    wGen,
    wEpoch,
    wStart,
    wLastSeq,
    wLastOutcome,
    wLastOutGen,       \* [Workers -> 0..MaxGen] (prefix generation embedded in bound.last.response)
    wTaskUpload,       \* [Workers -> {"none", "part0", "part1", "written"}]
    wTaskAged,         \* [Workers -> BOOLEAN] (task first_put aged past UPLOAD_FRESH)
    wHist,             \* actual sequence of state-mutating seqs applied to the engine
    wCkptPart,         \* [Workers -> {0, 1}] (1 = part1 uploaded, waiting to upload part2)
    wCkptAged,         \* [Workers -> BOOLEAN] (auto-ckpt first_put aged past UPLOAD_FRESH)
    \* Per-server actor state (crates/server/src/model/dispatch.rs)
    sMode,
    sGen,
    sEpoch,
    sApplied,
    sWorker,
    sRecorded,
    sBound,
    sSeq,
    sSrcSeq,
    sSrcGen,
    sAt,
    sReplayCur,
    sKept,
    sOutcome,
    sOutGen,           \* [Servers -> 0..MaxGen] (prefix generation of task outcome being committed)
    sCommitAged,       \* [Servers -> BOOLEAN] (task commit retries aged past UPLOAD_FRESH + 5s)
    sCkptRecAged,      \* [Servers -> BOOLEAN] (uploaded aged past UPLOAD_FRESH before record_auto_checkpoint)
    \* Ghost truth and safety violation flags
    committedOk,
    committedFailed,
    badStateAtCommit,
    badAutoCkptState,
    missingCkptError,
    keptMissingTask,
    replayDeadEnd,
    outcomeFlipped

vars == <<
    dbOwner, dbLeaseValid, dbGen, dbWorkerEpoch, dbApplied, dbWorker, dbTask, dbTaskOutGen, dbAutoCkpts, dbWorkerReg,
    objPart1, objPart2, taskObjPart1, taskObjPart2,
    wHeld, wGen, wEpoch, wStart, wLastSeq, wLastOutcome, wLastOutGen, wTaskUpload, wTaskAged, wHist, wCkptPart, wCkptAged,
    sMode, sGen, sEpoch, sApplied, sWorker, sRecorded, sBound, sSeq, sSrcSeq, sSrcGen, sAt, sReplayCur, sKept, sOutcome, sOutGen, sCommitAged, sCkptRecAged,
    committedOk, committedFailed,
    badStateAtCommit, badAutoCkptState, missingCkptError, keptMissingTask, replayDeadEnd, outcomeFlipped
>>

Modes == {
    "none",
    "idle",
    "bind_lookup",
    "binding",
    "recording_worker",
    "replaying",
    "executing",
    "committing",
    "ckpt_save",
    "ckpt_record"
}

WAt(w) == IF wLastSeq[w] > 0 THEN wLastSeq[w] ELSE wStart[w]

RECURSIVE CanonicalHistRec(_)
CanonicalHistRec(k) ==
    IF k = 0 THEN <<>>
    ELSE IF committedOk[k] /\ TaskKinds[k] = "step"
         THEN Append(CanonicalHistRec(k - 1), k)
         ELSE CanonicalHistRec(k - 1)

CanonicalHist(k) == CanonicalHistRec(k)

HasAutoCkpt == dbAutoCkpts /= {}
MaxAutoCkptSeq == CHOOSE q \in {c.seq : c \in dbAutoCkpts} : \A c \in dbAutoCkpts : c.seq <= q
LatestAutoCkpt == CHOOSE c \in dbAutoCkpts : c.seq = MaxAutoCkptSeq

Init ==
    /\ dbOwner = None
    /\ dbLeaseValid = FALSE
    /\ dbGen = 0
    /\ dbWorkerEpoch = 0
    /\ dbApplied = 0
    /\ dbWorker = None
    /\ dbTask = [q \in 1..MaxSeq |-> "pending"]
    /\ dbTaskOutGen = [q \in 1..MaxSeq |-> 0]
    /\ dbAutoCkpts = {}
    /\ dbWorkerReg = [w \in Workers |-> TRUE]
    /\ objPart1 = {}
    /\ objPart2 = {}
    /\ taskObjPart1 = {}
    /\ taskObjPart2 = {}
    /\ wHeld = [w \in Workers |-> FALSE]
    /\ wGen = [w \in Workers |-> 0]
    /\ wEpoch = [w \in Workers |-> 0]
    /\ wStart = [w \in Workers |-> 0]
    /\ wLastSeq = [w \in Workers |-> 0]
    /\ wLastOutcome = [w \in Workers |-> "none"]
    /\ wLastOutGen = [w \in Workers |-> 0]
    /\ wTaskUpload = [w \in Workers |-> "none"]
    /\ wTaskAged = [w \in Workers |-> FALSE]
    /\ wHist = [w \in Workers |-> <<>>]
    /\ wCkptPart = [w \in Workers |-> 0]
    /\ wCkptAged = [w \in Workers |-> FALSE]
    /\ sMode = [s \in Servers |-> "none"]
    /\ sGen = [s \in Servers |-> 0]
    /\ sEpoch = [s \in Servers |-> 0]
    /\ sApplied = [s \in Servers |-> 0]
    /\ sWorker = [s \in Servers |-> None]
    /\ sRecorded = [s \in Servers |-> None]
    /\ sBound = [s \in Servers |-> FALSE]
    /\ sSeq = [s \in Servers |-> 0]
    /\ sSrcSeq = [s \in Servers |-> 0]
    /\ sSrcGen = [s \in Servers |-> 0]
    /\ sAt = [s \in Servers |-> 0]
    /\ sReplayCur = [s \in Servers |-> 0]
    /\ sKept = [s \in Servers |-> FALSE]
    /\ sOutcome = [s \in Servers |-> "none"]
    /\ sOutGen = [s \in Servers |-> 0]
    /\ sCommitAged = [s \in Servers |-> FALSE]
    /\ sCkptRecAged = [s \in Servers |-> FALSE]
    /\ committedOk = [q \in 1..MaxSeq |-> FALSE]
    /\ committedFailed = [q \in 1..MaxSeq |-> FALSE]
    /\ badStateAtCommit = FALSE
    /\ badAutoCkptState = FALSE
    /\ missingCkptError = FALSE
    /\ keptMissingTask = FALSE
    /\ replayDeadEnd = FALSE
    /\ outcomeFlipped = FALSE

ClearActor(s) ==
    /\ sMode' = [sMode EXCEPT ![s] = "none"]
    /\ sGen' = [sGen EXCEPT ![s] = 0]
    /\ sEpoch' = [sEpoch EXCEPT ![s] = 0]
    /\ sApplied' = [sApplied EXCEPT ![s] = 0]
    /\ sWorker' = [sWorker EXCEPT ![s] = None]
    /\ sRecorded' = [sRecorded EXCEPT ![s] = None]
    /\ sBound' = [sBound EXCEPT ![s] = FALSE]
    /\ sSeq' = [sSeq EXCEPT ![s] = 0]
    /\ sSrcSeq' = [sSrcSeq EXCEPT ![s] = 0]
    /\ sSrcGen' = [sSrcGen EXCEPT ![s] = 0]
    /\ sAt' = [sAt EXCEPT ![s] = 0]
    /\ sReplayCur' = [sReplayCur EXCEPT ![s] = 0]
    /\ sKept' = [sKept EXCEPT ![s] = FALSE]
    /\ sOutcome' = [sOutcome EXCEPT ![s] = "none"]
    /\ sOutGen' = [sOutGen EXCEPT ![s] = 0]
    /\ sCommitAged' = [sCommitAged EXCEPT ![s] = FALSE]
    /\ sCkptRecAged' = [sCkptRecAged EXCEPT ![s] = FALSE]

ClearWorker(w) ==
    /\ wHeld' = [wHeld EXCEPT ![w] = FALSE]
    /\ wGen' = [wGen EXCEPT ![w] = 0]
    /\ wEpoch' = [wEpoch EXCEPT ![w] = 0]
    /\ wStart' = [wStart EXCEPT ![w] = 0]
    /\ wLastSeq' = [wLastSeq EXCEPT ![w] = 0]
    /\ wLastOutcome' = [wLastOutcome EXCEPT ![w] = "none"]
    /\ wLastOutGen' = [wLastOutGen EXCEPT ![w] = 0]
    /\ wTaskUpload' = [wTaskUpload EXCEPT ![w] = "none"]
    /\ wTaskAged' = [wTaskAged EXCEPT ![w] = FALSE]
    /\ wHist' = [wHist EXCEPT ![w] = <<>>]
    /\ wCkptPart' = [wCkptPart EXCEPT ![w] = 0]
    /\ wCkptAged' = [wCkptAged EXCEPT ![w] = FALSE]

\* ---- Lease takeover and renewal ----

AcquireOrRenew(s) ==
    LET canTake == (dbOwner = s /\ dbLeaseValid) \/ ~dbLeaseValid \/ dbOwner = None
        sameGen == dbOwner = s /\ dbLeaseValid
        newGen == IF sameGen THEN dbGen ELSE dbGen + 1
    IN
    /\ canTake
    /\ newGen <= MaxGen
    /\ dbOwner' = s
    /\ dbLeaseValid' = TRUE
    /\ dbGen' = newGen
    /\ dbWorkerEpoch' = IF sameGen THEN dbWorkerEpoch ELSE 0
    /\ IF sMode[s] /= "none" /\ sGen[s] = newGen THEN
          UNCHANGED <<sMode, sGen, sEpoch, sApplied, sWorker, sRecorded, sBound, sSeq, sSrcSeq, sSrcGen, sAt, sReplayCur, sKept, sOutcome, sOutGen, sCommitAged, sCkptRecAged>>
       ELSE
          /\ sMode' = [sMode EXCEPT ![s] = "idle"]
          /\ sGen' = [sGen EXCEPT ![s] = newGen]
          /\ sEpoch' = [sEpoch EXCEPT ![s] = 0]
          /\ sApplied' = [sApplied EXCEPT ![s] = dbApplied]
          /\ sWorker' = [sWorker EXCEPT ![s] = dbWorker]
          /\ sRecorded' = [sRecorded EXCEPT ![s] = dbWorker]
          /\ sBound' = [sBound EXCEPT ![s] = FALSE]
          /\ sSeq' = [sSeq EXCEPT ![s] = 0]
          /\ sSrcSeq' = [sSrcSeq EXCEPT ![s] = 0]
          /\ sSrcGen' = [sSrcGen EXCEPT ![s] = 0]
          /\ sAt' = [sAt EXCEPT ![s] = 0]
          /\ sReplayCur' = [sReplayCur EXCEPT ![s] = 0]
          /\ sKept' = [sKept EXCEPT ![s] = FALSE]
          /\ sOutcome' = [sOutcome EXCEPT ![s] = "none"]
          /\ sOutGen' = [sOutGen EXCEPT ![s] = 0]
          /\ sCommitAged' = [sCommitAged EXCEPT ![s] = FALSE]
          /\ sCkptRecAged' = [sCkptRecAged EXCEPT ![s] = FALSE]
    /\ UNCHANGED <<
           dbApplied, dbWorker, dbTask, dbTaskOutGen, dbAutoCkpts, dbWorkerReg,
           objPart1, objPart2, taskObjPart1, taskObjPart2,
           wHeld, wGen, wEpoch, wStart, wLastSeq, wLastOutcome, wLastOutGen, wTaskUpload, wTaskAged, wHist, wCkptPart, wCkptAged,
           committedOk, committedFailed,
           badStateAtCommit, badAutoCkptState, missingCkptError, keptMissingTask, replayDeadEnd, outcomeFlipped
       >>

ExpireLease ==
    /\ dbLeaseValid
    /\ dbLeaseValid' = FALSE
    /\ UNCHANGED <<
           dbOwner, dbGen, dbWorkerEpoch, dbApplied, dbWorker, dbTask, dbTaskOutGen, dbAutoCkpts, dbWorkerReg,
           objPart1, objPart2, taskObjPart1, taskObjPart2,
           wHeld, wGen, wEpoch, wStart, wLastSeq, wLastOutcome, wLastOutGen, wTaskUpload, wTaskAged, wHist, wCkptPart, wCkptAged,
           sMode, sGen, sEpoch, sApplied, sWorker, sRecorded, sBound, sSeq, sSrcSeq, sSrcGen, sAt, sReplayCur, sKept, sOutcome, sOutGen, sCommitAged, sCkptRecAged,
           committedOk, committedFailed,
           badStateAtCommit, badAutoCkptState, missingCkptError, keptMissingTask, replayDeadEnd, outcomeFlipped
       >>

\* ---- Dispatch: attempt -> bind -> replay -> execute -> commit -> auto-checkpoint ----

StartAttempt(s, w) ==
    LET nextSeq == sApplied[s] + 1
        needBind == (~sBound[s]) \/ (w /= sWorker[s])
    IN
    /\ sMode[s] = "idle"
    /\ nextSeq <= MaxSeq
    /\ w \in Workers
    /\ dbWorkerReg[w]
    /\ IF sWorker[s] /= None /\ dbWorkerReg[sWorker[s]]
       THEN w = sWorker[s]
       ELSE TRUE
    /\ (~needBind \/ sEpoch[s] < MaxEpoch)
    /\ sSeq' = [sSeq EXCEPT ![s] = nextSeq]
    /\ sWorker' = [sWorker EXCEPT ![s] = w]
    /\ IF needBind THEN
          /\ sEpoch' = [sEpoch EXCEPT ![s] = sEpoch[s] + 1]
          /\ sBound' = [sBound EXCEPT ![s] = FALSE]
          /\ sMode' = [sMode EXCEPT ![s] = "bind_lookup"]
       ELSE
          /\ UNCHANGED <<sEpoch, sBound>>
          /\ sMode' = [sMode EXCEPT ![s] = "executing"]
    /\ UNCHANGED <<
           dbOwner, dbLeaseValid, dbGen, dbWorkerEpoch, dbApplied, dbWorker, dbTask, dbTaskOutGen, dbAutoCkpts, dbWorkerReg,
           objPart1, objPart2, taskObjPart1, taskObjPart2,
           wHeld, wGen, wEpoch, wStart, wLastSeq, wLastOutcome, wLastOutGen, wTaskUpload, wTaskAged, wHist, wCkptPart, wCkptAged,
           sGen, sApplied, sRecorded, sSrcSeq, sSrcGen, sAt, sReplayCur, sKept, sOutcome, sOutGen, sCommitAged, sCkptRecAged,
           committedOk, committedFailed,
           badStateAtCommit, badAutoCkptState, missingCkptError, keptMissingTask, replayDeadEnd, outcomeFlipped
       >>

BindLookup(s) ==
    /\ sMode[s] = "bind_lookup"
    /\ IF HasAutoCkpt THEN
          LET c == LatestAutoCkpt
          IN
          /\ sSrcSeq' = [sSrcSeq EXCEPT ![s] = c.seq]
          /\ sSrcGen' = [sSrcGen EXCEPT ![s] = c.gen]
       ELSE
          /\ sSrcSeq' = [sSrcSeq EXCEPT ![s] = 0]
          /\ sSrcGen' = [sSrcGen EXCEPT ![s] = 0]
    /\ sMode' = [sMode EXCEPT ![s] = "binding"]
    /\ UNCHANGED <<
           dbOwner, dbLeaseValid, dbGen, dbWorkerEpoch, dbApplied, dbWorker, dbTask, dbTaskOutGen, dbAutoCkpts, dbWorkerReg,
           objPart1, objPart2, taskObjPart1, taskObjPart2,
           wHeld, wGen, wEpoch, wStart, wLastSeq, wLastOutcome, wLastOutGen, wTaskUpload, wTaskAged, wHist, wCkptPart, wCkptAged,
           sGen, sEpoch, sApplied, sWorker, sRecorded, sBound, sSeq, sAt, sReplayCur, sKept, sOutcome, sOutGen, sCommitAged, sCkptRecAged,
           committedOk, committedFailed,
           badStateAtCommit, badAutoCkptState, missingCkptError, keptMissingTask, replayDeadEnd, outcomeFlipped
       >>

BindRPC(s) ==
    LET w == sWorker[s]
        g == sGen[s]
        e == sEpoch[s]
        rebuild == CheckRebuild /\ (sRecorded[s] /= w)
        srcSeq == sSrcSeq[s]
        srcGen == sSrcGen[s]
        matchingP1 == {o \in objPart1 : o.seq = srcSeq /\ o.gen = srcGen}
        matchingP2 == {o \in objPart2 : o.seq = srcSeq /\ o.gen = srcGen}
    IN
    /\ sMode[s] = "binding"
    /\ dbWorkerReg[w]
    /\ IF wHeld[w] /\ Newer(wGen[w], wEpoch[w], g, e) THEN
          /\ ClearActor(s)
          /\ UNCHANGED <<wHeld, wGen, wEpoch, wStart, wLastSeq, wLastOutcome, wLastOutGen, wTaskUpload, wTaskAged, wHist, wCkptPart, wCkptAged, missingCkptError>>
       ELSE IF wHeld[w] /\ ~rebuild THEN
          /\ wGen' = [wGen EXCEPT ![w] = g]
          /\ wEpoch' = [wEpoch EXCEPT ![w] = e]
          /\ sAt' = [sAt EXCEPT ![s] = WAt(w)]
          /\ sMode' = [sMode EXCEPT ![s] = "recording_worker"]
          /\ UNCHANGED <<
                 wHeld, wStart, wLastSeq, wLastOutcome, wLastOutGen, wTaskUpload, wTaskAged, wHist, wCkptPart, wCkptAged,
                 sGen, sEpoch, sApplied, sWorker, sRecorded, sBound, sSeq, sSrcSeq, sSrcGen, sReplayCur, sKept, sOutcome, sOutGen, sCommitAged, sCkptRecAged,
                 missingCkptError
             >>
       ELSE IF wHeld[w] /\ wLastSeq[w] = 0 /\ wStart[w] = srcSeq THEN
          \* Same-source rebuild reuse (training.rs)
          /\ wGen' = [wGen EXCEPT ![w] = g]
          /\ wEpoch' = [wEpoch EXCEPT ![w] = e]
          /\ sAt' = [sAt EXCEPT ![s] = wStart[w]]
          /\ sMode' = [sMode EXCEPT ![s] = "recording_worker"]
          /\ UNCHANGED <<
                 wHeld, wStart, wLastSeq, wLastOutcome, wLastOutGen, wTaskUpload, wTaskAged, wHist, wCkptPart, wCkptAged,
                 sGen, sEpoch, sApplied, sWorker, sRecorded, sBound, sSeq, sSrcSeq, sSrcGen, sReplayCur, sKept, sOutcome, sOutGen, sCommitAged, sCkptRecAged,
                 missingCkptError
             >>
       ELSE
          IF srcSeq > 0 /\ (matchingP1 = {} \/ matchingP2 = {}) THEN
             /\ missingCkptError' = (missingCkptError \/ (g = dbGen))
             /\ sMode' = [sMode EXCEPT ![s] = "idle"]
             /\ UNCHANGED <<
                    wHeld, wGen, wEpoch, wStart, wLastSeq, wLastOutcome, wLastOutGen, wTaskUpload, wTaskAged, wHist, wCkptPart, wCkptAged,
                    sGen, sEpoch, sApplied, sWorker, sRecorded, sBound, sSeq, sSrcSeq, sSrcGen, sAt, sReplayCur, sKept, sOutcome, sOutGen, sCommitAged, sCkptRecAged
                >>
          ELSE
             LET loadedHist == IF srcSeq = 0 THEN <<>>
                               ELSE (CHOOSE o \in matchingP1 : TRUE).hist
             IN
             /\ wHeld' = [wHeld EXCEPT ![w] = TRUE]
             /\ wGen' = [wGen EXCEPT ![w] = g]
             /\ wEpoch' = [wEpoch EXCEPT ![w] = e]
             /\ wStart' = [wStart EXCEPT ![w] = srcSeq]
             /\ wLastSeq' = [wLastSeq EXCEPT ![w] = 0]
             /\ wLastOutcome' = [wLastOutcome EXCEPT ![w] = "none"]
             /\ wLastOutGen' = [wLastOutGen EXCEPT ![w] = 0]
             /\ wTaskUpload' = [wTaskUpload EXCEPT ![w] = "none"]
             /\ wTaskAged' = [wTaskAged EXCEPT ![w] = FALSE]
             /\ wHist' = [wHist EXCEPT ![w] = loadedHist]
             /\ wCkptPart' = [wCkptPart EXCEPT ![w] = 0]
             /\ wCkptAged' = [wCkptAged EXCEPT ![w] = FALSE]
             /\ sAt' = [sAt EXCEPT ![s] = srcSeq]
             /\ sMode' = [sMode EXCEPT ![s] = "recording_worker"]
             /\ UNCHANGED <<
                    sGen, sEpoch, sApplied, sWorker, sRecorded, sBound, sSeq, sSrcSeq, sSrcGen, sReplayCur, sKept, sOutcome, sOutGen, sCommitAged, sCkptRecAged,
                    missingCkptError
                >>
    /\ UNCHANGED <<
           dbOwner, dbLeaseValid, dbGen, dbWorkerEpoch, dbApplied, dbWorker, dbTask, dbTaskOutGen, dbAutoCkpts, dbWorkerReg,
           objPart1, objPart2, taskObjPart1, taskObjPart2,
           committedOk, committedFailed,
           badStateAtCommit, badAutoCkptState, keptMissingTask, replayDeadEnd, outcomeFlipped
       >>

BindRPCTimeoutAfterWork(s) ==
    LET w == sWorker[s]
        g == sGen[s]
        e == sEpoch[s]
        rebuild == CheckRebuild /\ (sRecorded[s] /= w)
        srcSeq == sSrcSeq[s]
        srcGen == sSrcGen[s]
        matchingP1 == {o \in objPart1 : o.seq = srcSeq /\ o.gen = srcGen}
        matchingP2 == {o \in objPart2 : o.seq = srcSeq /\ o.gen = srcGen}
    IN
    /\ sMode[s] = "binding"
    /\ dbWorkerReg[w]
    /\ (~wHeld[w] \/ ~Newer(wGen[w], wEpoch[w], g, e))
    /\ (srcSeq = 0 \/ (matchingP1 /= {} /\ matchingP2 /= {}))
    /\ IF wHeld[w] /\ (~rebuild \/ (wLastSeq[w] = 0 /\ wStart[w] = srcSeq)) THEN
          /\ wGen' = [wGen EXCEPT ![w] = g]
          /\ wEpoch' = [wEpoch EXCEPT ![w] = e]
          /\ UNCHANGED <<wHeld, wStart, wLastSeq, wLastOutcome, wLastOutGen, wTaskUpload, wTaskAged, wHist, wCkptPart, wCkptAged>>
       ELSE
          LET loadedHist == IF srcSeq = 0 THEN <<>>
                            ELSE (CHOOSE o \in matchingP1 : TRUE).hist
          IN
          /\ wHeld' = [wHeld EXCEPT ![w] = TRUE]
          /\ wGen' = [wGen EXCEPT ![w] = g]
          /\ wEpoch' = [wEpoch EXCEPT ![w] = e]
          /\ wStart' = [wStart EXCEPT ![w] = srcSeq]
          /\ wLastSeq' = [wLastSeq EXCEPT ![w] = 0]
          /\ wLastOutcome' = [wLastOutcome EXCEPT ![w] = "none"]
          /\ wLastOutGen' = [wLastOutGen EXCEPT ![w] = 0]
          /\ wTaskUpload' = [wTaskUpload EXCEPT ![w] = "none"]
          /\ wTaskAged' = [wTaskAged EXCEPT ![w] = FALSE]
          /\ wHist' = [wHist EXCEPT ![w] = loadedHist]
          /\ wCkptPart' = [wCkptPart EXCEPT ![w] = 0]
          /\ wCkptAged' = [wCkptAged EXCEPT ![w] = FALSE]
    /\ sMode' = [sMode EXCEPT ![s] = "idle"]
    /\ UNCHANGED <<
           dbOwner, dbLeaseValid, dbGen, dbWorkerEpoch, dbApplied, dbWorker, dbTask, dbTaskOutGen, dbAutoCkpts, dbWorkerReg,
           objPart1, objPart2, taskObjPart1, taskObjPart2,
           sGen, sEpoch, sApplied, sWorker, sRecorded, sBound, sSeq, sSrcSeq, sSrcGen, sAt, sReplayCur, sKept, sOutcome, sOutGen, sCommitAged, sCkptRecAged,
           committedOk, committedFailed,
           badStateAtCommit, badAutoCkptState, missingCkptError, keptMissingTask, replayDeadEnd, outcomeFlipped
       >>

RecordWorker(s) ==
    LET w == sWorker[s]
        g == sGen[s]
        e == sEpoch[s]
        q == sSeq[s]
        at == sAt[s]
    IN
    /\ sMode[s] = "recording_worker"
    /\ IF g = dbGen /\ dbWorkerEpoch <= e THEN
          /\ dbWorker' = w
          /\ dbWorkerEpoch' = e
          /\ sRecorded' = [sRecorded EXCEPT ![s] = w]
          /\ IF at >= q THEN
                /\ sKept' = [sKept EXCEPT ![s] = TRUE]
                /\ sBound' = [sBound EXCEPT ![s] = TRUE]
                /\ sMode' = [sMode EXCEPT ![s] = "executing"]
                /\ UNCHANGED sReplayCur
             ELSE IF at + 1 < q THEN
                /\ sKept' = [sKept EXCEPT ![s] = FALSE]
                /\ sReplayCur' = [sReplayCur EXCEPT ![s] = at + 1]
                /\ sMode' = [sMode EXCEPT ![s] = "replaying"]
                /\ UNCHANGED sBound
             ELSE
                /\ sKept' = [sKept EXCEPT ![s] = FALSE]
                /\ sBound' = [sBound EXCEPT ![s] = TRUE]
                /\ sMode' = [sMode EXCEPT ![s] = "executing"]
                /\ UNCHANGED sReplayCur
          /\ UNCHANGED <<sGen, sEpoch, sApplied, sWorker, sSeq, sSrcSeq, sSrcGen, sAt, sOutcome, sOutGen, sCommitAged, sCkptRecAged>>
       ELSE
          /\ UNCHANGED <<dbWorker, dbWorkerEpoch>>
          /\ ClearActor(s)
    /\ UNCHANGED <<
           dbOwner, dbLeaseValid, dbGen, dbApplied, dbTask, dbTaskOutGen, dbAutoCkpts, dbWorkerReg,
           objPart1, objPart2, taskObjPart1, taskObjPart2,
           wHeld, wGen, wEpoch, wStart, wLastSeq, wLastOutcome, wLastOutGen, wTaskUpload, wTaskAged, wHist, wCkptPart, wCkptAged,
           committedOk, committedFailed,
           badStateAtCommit, badAutoCkptState, missingCkptError, keptMissingTask, replayDeadEnd, outcomeFlipped
       >>

ReplayStep(s) ==
    LET w == sWorker[s]
        g == sGen[s]
        e == sEpoch[s]
        q == sSeq[s]
        r == sReplayCur[s]
        anySwept == \E k \in (sAt[s] + 1)..(q - 1) : dbTask[k] = "swept"
    IN
    /\ sMode[s] = "replaying"
    /\ r < q
    /\ IF anySwept THEN
          IF HasAutoCkpt /\ LatestAutoCkpt.seq > sAt[s] THEN
             /\ sBound' = [sBound EXCEPT ![s] = FALSE]
             /\ sRecorded' = [sRecorded EXCEPT ![s] = None]
             /\ sMode' = [sMode EXCEPT ![s] = "idle"]
             /\ UNCHANGED <<
                    wHeld, wGen, wEpoch, wStart, wLastSeq, wLastOutcome, wLastOutGen, wTaskUpload, wTaskAged, wHist, wCkptPart, wCkptAged,
                    sGen, sEpoch, sApplied, sWorker, sSeq, sSrcSeq, sSrcGen, sAt, sReplayCur, sKept, sOutcome, sOutGen, sCommitAged, sCkptRecAged,
                    replayDeadEnd
                >>
          ELSE
             /\ replayDeadEnd' = (replayDeadEnd \/ (g = dbGen))
             /\ ClearActor(s)
             /\ UNCHANGED <<wHeld, wGen, wEpoch, wStart, wLastSeq, wLastOutcome, wLastOutGen, wTaskUpload, wTaskAged, wHist, wCkptPart, wCkptAged>>
       ELSE IF dbTask[r] = "pending" THEN
          UNCHANGED <<
              wHeld, wGen, wEpoch, wStart, wLastSeq, wLastOutcome, wLastOutGen, wTaskUpload, wTaskAged, wHist, wCkptPart, wCkptAged,
              sMode, sGen, sEpoch, sApplied, sWorker, sRecorded, sBound, sSeq, sSrcSeq, sSrcGen, sAt, sReplayCur, sKept, sOutcome, sOutGen, sCommitAged, sCkptRecAged,
              replayDeadEnd
          >>
       ELSE IF dbTask[r] = "failed" \/ TaskKinds[r] \in {"noop", "save"} THEN
          /\ IF r + 1 = q THEN
                /\ sBound' = [sBound EXCEPT ![s] = TRUE]
                /\ sMode' = [sMode EXCEPT ![s] = "executing"]
                /\ UNCHANGED sReplayCur
             ELSE
                /\ sReplayCur' = [sReplayCur EXCEPT ![s] = r + 1]
                /\ UNCHANGED <<sBound, sMode>>
          /\ UNCHANGED <<
                 wHeld, wGen, wEpoch, wStart, wLastSeq, wLastOutcome, wLastOutGen, wTaskUpload, wTaskAged, wHist, wCkptPart, wCkptAged,
                 sGen, sEpoch, sApplied, sWorker, sRecorded, sSeq, sSrcSeq, sSrcGen, sAt, sKept, sOutcome, sOutGen, sCommitAged, sCkptRecAged,
                 replayDeadEnd
             >>
       ELSE
          /\ dbWorkerReg[w]
          /\ IF ~wHeld[w] \/ wGen[w] /= g \/ wEpoch[w] /= e THEN
                IF wHeld[w] /\ Newer(wGen[w], wEpoch[w], g, e) THEN
                   /\ ClearActor(s)
                   /\ UNCHANGED <<wHeld, wGen, wEpoch, wStart, wLastSeq, wLastOutcome, wLastOutGen, wTaskUpload, wTaskAged, wHist, wCkptPart, wCkptAged, replayDeadEnd>>
                ELSE
                   /\ sBound' = [sBound EXCEPT ![s] = FALSE]
                   /\ sMode' = [sMode EXCEPT ![s] = "idle"]
                   /\ UNCHANGED <<
                          wHeld, wGen, wEpoch, wStart, wLastSeq, wLastOutcome, wLastOutGen, wTaskUpload, wTaskAged, wHist, wCkptPart, wCkptAged,
                          sGen, sEpoch, sApplied, sWorker, sRecorded, sSeq, sSrcSeq, sSrcGen, sAt, sReplayCur, sKept, sOutcome, sOutGen, sCommitAged, sCkptRecAged,
                          replayDeadEnd
                      >>
             ELSE
                /\ IF wLastSeq[w] = r THEN
                      UNCHANGED <<wLastSeq, wLastOutcome, wLastOutGen, wTaskUpload, wTaskAged, wHist, wCkptPart, wCkptAged>>
                   ELSE IF r > WAt(w) THEN
                      /\ wLastSeq' = [wLastSeq EXCEPT ![w] = r]
                      /\ wLastOutcome' = [wLastOutcome EXCEPT ![w] = "ok"]
                      /\ wLastOutGen' = [wLastOutGen EXCEPT ![w] = 0]
                      /\ wTaskUpload' = [wTaskUpload EXCEPT ![w] = "none"]
                      /\ wTaskAged' = [wTaskAged EXCEPT ![w] = FALSE]
                      /\ wHist' = [wHist EXCEPT ![w] = Append(wHist[w], r)]
                      /\ wCkptPart' = [wCkptPart EXCEPT ![w] = 0]
                      /\ wCkptAged' = [wCkptAged EXCEPT ![w] = FALSE]
                   ELSE
                      UNCHANGED <<wLastSeq, wLastOutcome, wLastOutGen, wTaskUpload, wTaskAged, wHist, wCkptPart, wCkptAged>>
                /\ IF r + 1 = q THEN
                      /\ sBound' = [sBound EXCEPT ![s] = TRUE]
                      /\ sMode' = [sMode EXCEPT ![s] = "executing"]
                      /\ UNCHANGED sReplayCur
                   ELSE
                      /\ sReplayCur' = [sReplayCur EXCEPT ![s] = r + 1]
                      /\ UNCHANGED <<sBound, sMode>>
                /\ UNCHANGED <<
                       wHeld, wGen, wEpoch, wStart,
                       sGen, sEpoch, sApplied, sWorker, sRecorded, sSeq, sSrcSeq, sSrcGen, sAt, sKept, sOutcome, sOutGen, sCommitAged, sCkptRecAged,
                       replayDeadEnd
                   >>
    /\ UNCHANGED <<
           dbOwner, dbLeaseValid, dbGen, dbWorkerEpoch, dbApplied, dbWorker, dbTask, dbTaskOutGen, dbAutoCkpts, dbWorkerReg,
           objPart1, objPart2, taskObjPart1, taskObjPart2,
           committedOk, committedFailed,
           badStateAtCommit, badAutoCkptState, missingCkptError, keptMissingTask, outcomeFlipped
       >>

ReplayFailedOnWorker(s) ==
    LET w == sWorker[s]
        g == sGen[s]
        e == sEpoch[s]
        q == sSeq[s]
        r == sReplayCur[s]
        anySwept == \E k \in (sAt[s] + 1)..(q - 1) : dbTask[k] = "swept"
    IN
    /\ sMode[s] = "replaying"
    /\ r < q
    /\ ~anySwept
    /\ dbTask[r] = "ok"
    /\ TaskKinds[r] = "step"
    /\ dbWorkerReg[w]
    /\ wHeld[w]
    /\ wGen[w] = g
    /\ wEpoch[w] = e
    /\ r > WAt(w)
    /\ ClearWorker(w)
    /\ sOutcome' = [sOutcome EXCEPT ![s] = "failed"]
    /\ sOutGen' = [sOutGen EXCEPT ![s] = 0]
    /\ sCommitAged' = [sCommitAged EXCEPT ![s] = FALSE]
    /\ sMode' = [sMode EXCEPT ![s] = "committing"]
    /\ UNCHANGED <<
           dbOwner, dbLeaseValid, dbGen, dbWorkerEpoch, dbApplied, dbWorker, dbTask, dbTaskOutGen, dbAutoCkpts, dbWorkerReg,
           objPart1, objPart2, taskObjPart1, taskObjPart2,
           sGen, sEpoch, sApplied, sWorker, sRecorded, sBound, sSeq, sSrcSeq, sSrcGen, sAt, sReplayCur, sKept, sCkptRecAged,
           committedOk, committedFailed,
           badStateAtCommit, badAutoCkptState, missingCkptError, keptMissingTask, replayDeadEnd, outcomeFlipped
       >>

ExecuteRPC(s, failKind) ==
    LET w == sWorker[s]
        g == sGen[s]
        e == sEpoch[s]
        q == sSeq[s]
        isMultiSave == ModelTaskUpload /\ TaskKinds[q] = "save"
    IN
    /\ sMode[s] = "executing"
    /\ failKind \in {"ok", "ok_timeout", "clean_fail", "dirty_fail"}
    /\ dbWorkerReg[w]
    /\ IF ~wHeld[w] \/ wGen[w] /= g \/ wEpoch[w] /= e THEN
          IF wHeld[w] /\ Newer(wGen[w], wEpoch[w], g, e) THEN
             /\ ClearActor(s)
             /\ UNCHANGED <<wHeld, wGen, wEpoch, wStart, wLastSeq, wLastOutcome, wLastOutGen, wTaskUpload, wTaskAged, wHist, wCkptPart, wCkptAged, keptMissingTask>>
          ELSE
             /\ sBound' = [sBound EXCEPT ![s] = FALSE]
             /\ sMode' = [sMode EXCEPT ![s] = "idle"]
             /\ UNCHANGED <<
                    wHeld, wGen, wEpoch, wStart, wLastSeq, wLastOutcome, wLastOutGen, wTaskUpload, wTaskAged, wHist, wCkptPart, wCkptAged,
                    sGen, sEpoch, sApplied, sWorker, sRecorded, sSeq, sSrcSeq, sSrcGen, sAt, sReplayCur, sKept, sOutcome, sOutGen, sCommitAged, sCkptRecAged,
                    keptMissingTask
                >>
       ELSE IF CheckKept /\ wLastSeq[w] = q /\ (~isMultiSave \/ wLastOutcome[w] = "failed") THEN
          /\ sOutcome' = [sOutcome EXCEPT ![s] = wLastOutcome[w]]
          /\ sOutGen' = [sOutGen EXCEPT ![s] = 0]
          /\ sCommitAged' = [sCommitAged EXCEPT ![s] = FALSE]
          /\ sMode' = [sMode EXCEPT ![s] = "committing"]
          /\ UNCHANGED <<
                 wHeld, wGen, wEpoch, wStart, wLastSeq, wLastOutcome, wLastOutGen, wTaskUpload, wTaskAged, wHist, wCkptPart, wCkptAged,
                 sGen, sEpoch, sApplied, sWorker, sRecorded, sBound, sSeq, sSrcSeq, sSrcGen, sAt, sReplayCur, sKept, sCkptRecAged,
                 keptMissingTask
             >>
       ELSE IF CheckKept /\ wLastSeq[w] = q /\ isMultiSave THEN
          \* Handled by ExecuteSavePart1 / ExecuteSavePart2 / ExecuteSaveKept / ExecuteSaveTimeout
          FALSE
       ELSE IF sKept[s] THEN
          /\ keptMissingTask' = TRUE
          /\ sMode' = [sMode EXCEPT ![s] = "idle"]
          /\ UNCHANGED <<
                 wHeld, wGen, wEpoch, wStart, wLastSeq, wLastOutcome, wLastOutGen, wTaskUpload, wTaskAged, wHist, wCkptPart, wCkptAged,
                 sGen, sEpoch, sApplied, sWorker, sRecorded, sBound, sSeq, sSrcSeq, sSrcGen, sAt, sReplayCur, sKept, sOutcome, sOutGen, sCommitAged, sCkptRecAged
             >>
       ELSE IF q <= WAt(w) THEN
          /\ ClearActor(s)
          /\ UNCHANGED <<wHeld, wGen, wEpoch, wStart, wLastSeq, wLastOutcome, wLastOutGen, wTaskUpload, wTaskAged, wHist, wCkptPart, wCkptAged, keptMissingTask>>
       ELSE IF isMultiSave /\ failKind \in {"ok", "ok_timeout"} THEN
          \* Handled by ExecuteSaveRun -> ExecuteSavePart1 -> ExecuteSavePart2
          FALSE
       ELSE IF failKind = "ok" THEN
          /\ wLastSeq' = [wLastSeq EXCEPT ![w] = q]
          /\ wLastOutcome' = [wLastOutcome EXCEPT ![w] = "ok"]
          /\ wLastOutGen' = [wLastOutGen EXCEPT ![w] = 0]
          /\ wTaskUpload' = [wTaskUpload EXCEPT ![w] = "none"]
          /\ wTaskAged' = [wTaskAged EXCEPT ![w] = FALSE]
          /\ wHist' = [wHist EXCEPT ![w] = IF TaskKinds[q] = "step" THEN Append(wHist[w], q) ELSE wHist[w]]
          /\ wCkptPart' = [wCkptPart EXCEPT ![w] = 0]
          /\ wCkptAged' = [wCkptAged EXCEPT ![w] = FALSE]
          /\ sOutcome' = [sOutcome EXCEPT ![s] = "ok"]
          /\ sOutGen' = [sOutGen EXCEPT ![s] = 0]
          /\ sCommitAged' = [sCommitAged EXCEPT ![s] = FALSE]
          /\ sMode' = [sMode EXCEPT ![s] = "committing"]
          /\ UNCHANGED <<
                 wHeld, wGen, wEpoch, wStart,
                 sGen, sEpoch, sApplied, sWorker, sRecorded, sBound, sSeq, sSrcSeq, sSrcGen, sAt, sReplayCur, sKept, sCkptRecAged,
                 keptMissingTask
             >>
       ELSE IF failKind = "ok_timeout" THEN
          /\ wLastSeq' = [wLastSeq EXCEPT ![w] = q]
          /\ wLastOutcome' = [wLastOutcome EXCEPT ![w] = "ok"]
          /\ wLastOutGen' = [wLastOutGen EXCEPT ![w] = 0]
          /\ wTaskUpload' = [wTaskUpload EXCEPT ![w] = "none"]
          /\ wTaskAged' = [wTaskAged EXCEPT ![w] = FALSE]
          /\ wHist' = [wHist EXCEPT ![w] = IF TaskKinds[q] = "step" THEN Append(wHist[w], q) ELSE wHist[w]]
          /\ wCkptPart' = [wCkptPart EXCEPT ![w] = 0]
          /\ wCkptAged' = [wCkptAged EXCEPT ![w] = FALSE]
          /\ sMode' = [sMode EXCEPT ![s] = "idle"]
          /\ UNCHANGED <<
                 wHeld, wGen, wEpoch, wStart,
                 sGen, sEpoch, sApplied, sWorker, sRecorded, sBound, sSeq, sSrcSeq, sSrcGen, sAt, sReplayCur, sKept, sOutcome, sOutGen, sCommitAged, sCkptRecAged,
                 keptMissingTask
             >>
       ELSE IF failKind = "clean_fail" THEN
          /\ wLastSeq' = [wLastSeq EXCEPT ![w] = q]
          /\ wLastOutcome' = [wLastOutcome EXCEPT ![w] = "failed"]
          /\ wLastOutGen' = [wLastOutGen EXCEPT ![w] = 0]
          /\ wTaskUpload' = [wTaskUpload EXCEPT ![w] = "none"]
          /\ wTaskAged' = [wTaskAged EXCEPT ![w] = FALSE]
          /\ wCkptPart' = [wCkptPart EXCEPT ![w] = 0]
          /\ wCkptAged' = [wCkptAged EXCEPT ![w] = FALSE]
          /\ sOutcome' = [sOutcome EXCEPT ![s] = "failed"]
          /\ sOutGen' = [sOutGen EXCEPT ![s] = 0]
          /\ sCommitAged' = [sCommitAged EXCEPT ![s] = FALSE]
          /\ sMode' = [sMode EXCEPT ![s] = "committing"]
          /\ UNCHANGED <<
                 wHeld, wGen, wEpoch, wStart, wHist,
                 sGen, sEpoch, sApplied, sWorker, sRecorded, sBound, sSeq, sSrcSeq, sSrcGen, sAt, sReplayCur, sKept, sCkptRecAged,
                 keptMissingTask
             >>
       ELSE
          /\ ClearWorker(w)
          /\ sOutcome' = [sOutcome EXCEPT ![s] = "failed"]
          /\ sOutGen' = [sOutGen EXCEPT ![s] = 0]
          /\ sCommitAged' = [sCommitAged EXCEPT ![s] = FALSE]
          /\ sMode' = [sMode EXCEPT ![s] = "committing"]
          /\ UNCHANGED <<
                 sGen, sEpoch, sApplied, sWorker, sRecorded, sBound, sSeq, sSrcSeq, sSrcGen, sAt, sReplayCur, sKept, sCkptRecAged,
                 keptMissingTask
             >>
    /\ UNCHANGED <<
           dbOwner, dbLeaseValid, dbGen, dbWorkerEpoch, dbApplied, dbWorker, dbTask, dbTaskOutGen, dbAutoCkpts, dbWorkerReg,
           objPart1, objPart2, taskObjPart1, taskObjPart2,
           committedOk, committedFailed,
           badStateAtCommit, badAutoCkptState, missingCkptError, replayDeadEnd, outcomeFlipped
       >>

\* ---- Multi-file task output upload ("save" tasks, ModelTaskUpload = TRUE) ----

ExecuteSaveRun(s) ==
    LET w == sWorker[s]
        g == sGen[s]
        e == sEpoch[s]
        q == sSeq[s]
    IN
    /\ ModelTaskUpload
    /\ sMode[s] = "executing"
    /\ TaskKinds[q] = "save"
    /\ ~sKept[s]
    /\ dbWorkerReg[w]
    /\ wHeld[w]
    /\ wGen[w] = g
    /\ wEpoch[w] = e
    /\ q > WAt(w)
    /\ wLastSeq' = [wLastSeq EXCEPT ![w] = q]
    /\ wLastOutcome' = [wLastOutcome EXCEPT ![w] = "ok"]
    /\ wLastOutGen' = [wLastOutGen EXCEPT ![w] = g]
    /\ wTaskUpload' = [wTaskUpload EXCEPT ![w] = "part0"]
    /\ wTaskAged' = [wTaskAged EXCEPT ![w] = FALSE]
    /\ wCkptPart' = [wCkptPart EXCEPT ![w] = 0]
    /\ wCkptAged' = [wCkptAged EXCEPT ![w] = FALSE]
    /\ UNCHANGED <<
           dbOwner, dbLeaseValid, dbGen, dbWorkerEpoch, dbApplied, dbWorker, dbTask, dbTaskOutGen, dbAutoCkpts, dbWorkerReg,
           objPart1, objPart2, taskObjPart1, taskObjPart2,
           wHeld, wGen, wEpoch, wStart, wHist,
           sMode, sGen, sEpoch, sApplied, sWorker, sRecorded, sBound, sSeq, sSrcSeq, sSrcGen, sAt, sReplayCur, sKept, sOutcome, sOutGen, sCommitAged, sCkptRecAged,
           committedOk, committedFailed,
           badStateAtCommit, badAutoCkptState, missingCkptError, keptMissingTask, replayDeadEnd, outcomeFlipped
       >>

ExecuteSavePart1(s) ==
    LET w == sWorker[s]
        g == sGen[s]
        e == sEpoch[s]
        q == sSeq[s]
        og == wLastOutGen[w]
    IN
    /\ ModelTaskUpload
    /\ sMode[s] = "executing"
    /\ TaskKinds[q] = "save"
    /\ dbWorkerReg[w]
    /\ wHeld[w]
    /\ wGen[w] = g
    /\ wEpoch[w] = e
    /\ wLastSeq[w] = q
    /\ wLastOutcome[w] = "ok"
    /\ wTaskUpload[w] = "part0"
    /\ taskObjPart1' = {o \in taskObjPart1 : ~(o.seq = q /\ o.gen = og)} \cup {[seq |-> q, gen |-> og, aged |-> FALSE]}
    /\ wTaskUpload' = [wTaskUpload EXCEPT ![w] = "part1"]
    /\ wTaskAged' = [wTaskAged EXCEPT ![w] = FALSE]
    /\ UNCHANGED <<
           dbOwner, dbLeaseValid, dbGen, dbWorkerEpoch, dbApplied, dbWorker, dbTask, dbTaskOutGen, dbAutoCkpts, dbWorkerReg,
           objPart1, objPart2, taskObjPart2,
           wHeld, wGen, wEpoch, wStart, wLastSeq, wLastOutcome, wLastOutGen, wHist, wCkptPart, wCkptAged,
           sMode, sGen, sEpoch, sApplied, sWorker, sRecorded, sBound, sSeq, sSrcSeq, sSrcGen, sAt, sReplayCur, sKept, sOutcome, sOutGen, sCommitAged, sCkptRecAged,
           committedOk, committedFailed,
           badStateAtCommit, badAutoCkptState, missingCkptError, keptMissingTask, replayDeadEnd, outcomeFlipped
       >>

ExecuteSavePart2(s) ==
    LET w == sWorker[s]
        g == sGen[s]
        e == sEpoch[s]
        q == sSeq[s]
        og == wLastOutGen[w]
    IN
    /\ ModelTaskUpload
    /\ sMode[s] = "executing"
    /\ TaskKinds[q] = "save"
    /\ dbWorkerReg[w]
    /\ wHeld[w]
    /\ wGen[w] = g
    /\ wEpoch[w] = e
    /\ wLastSeq[w] = q
    /\ wLastOutcome[w] = "ok"
    /\ wTaskUpload[w] = "part1"
    /\ IF RefreshStaleUpload /\ wTaskAged[w] THEN
          \* UploadState::flush restarts from file 0 when first_put aged past UPLOAD_FRESH.
          /\ wTaskUpload' = [wTaskUpload EXCEPT ![w] = "part0"]
          /\ wTaskAged' = [wTaskAged EXCEPT ![w] = FALSE]
          /\ UNCHANGED <<taskObjPart2, sOutcome, sOutGen, sCommitAged, sMode>>
       ELSE
          /\ taskObjPart2' = {o \in taskObjPart2 : ~(o.seq = q /\ o.gen = og)} \cup {[seq |-> q, gen |-> og, aged |-> FALSE]}
          /\ wTaskUpload' = [wTaskUpload EXCEPT ![w] = "written"]
          /\ wTaskAged' = [wTaskAged EXCEPT ![w] = FALSE]
          /\ sOutcome' = [sOutcome EXCEPT ![s] = "ok"]
          /\ sOutGen' = [sOutGen EXCEPT ![s] = og]
          /\ sCommitAged' = [sCommitAged EXCEPT ![s] = FALSE]
          /\ sMode' = [sMode EXCEPT ![s] = "committing"]
    /\ UNCHANGED <<
           dbOwner, dbLeaseValid, dbGen, dbWorkerEpoch, dbApplied, dbWorker, dbTask, dbTaskOutGen, dbAutoCkpts, dbWorkerReg,
           objPart1, objPart2, taskObjPart1,
           wHeld, wGen, wEpoch, wStart, wLastSeq, wLastOutcome, wLastOutGen, wHist, wCkptPart, wCkptAged,
           sGen, sEpoch, sApplied, sWorker, sRecorded, sBound, sSeq, sSrcSeq, sSrcGen, sAt, sReplayCur, sKept, sCkptRecAged,
           committedOk, committedFailed,
           badStateAtCommit, badAutoCkptState, missingCkptError, keptMissingTask, replayDeadEnd, outcomeFlipped
       >>

\* Repeat Execute on a worker that already wrote the task's outputs (same generation
\* after timeout/commit-aging, or cross-generation Sent::Kept handoff).
ExecuteSaveKept(s) ==
    LET w == sWorker[s]
        g == sGen[s]
        e == sEpoch[s]
        q == sSeq[s]
        og == wLastOutGen[w]
    IN
    /\ ModelTaskUpload
    /\ sMode[s] = "executing"
    /\ TaskKinds[q] = "save"
    /\ dbWorkerReg[w]
    /\ wHeld[w]
    /\ wGen[w] = g
    /\ wEpoch[w] = e
    /\ wLastSeq[w] = q
    /\ wLastOutcome[w] = "ok"
    /\ wTaskUpload[w] = "written"
    /\ IF RefreshStaleUpload /\ wTaskAged[w] THEN
          \* training::refresh_stale re-stages pending outputs when first_put >= UPLOAD_FRESH.
          /\ wTaskUpload' = [wTaskUpload EXCEPT ![w] = "part0"]
          /\ wTaskAged' = [wTaskAged EXCEPT ![w] = FALSE]
          /\ UNCHANGED <<sOutcome, sOutGen, sCommitAged, sMode>>
       ELSE
          /\ sOutcome' = [sOutcome EXCEPT ![s] = "ok"]
          /\ sOutGen' = [sOutGen EXCEPT ![s] = og]
          /\ sCommitAged' = [sCommitAged EXCEPT ![s] = FALSE]
          /\ sMode' = [sMode EXCEPT ![s] = "committing"]
          /\ UNCHANGED <<wTaskUpload, wTaskAged>>
    /\ UNCHANGED <<
           dbOwner, dbLeaseValid, dbGen, dbWorkerEpoch, dbApplied, dbWorker, dbTask, dbTaskOutGen, dbAutoCkpts, dbWorkerReg,
           objPart1, objPart2, taskObjPart1, taskObjPart2,
           wHeld, wGen, wEpoch, wStart, wLastSeq, wLastOutcome, wLastOutGen, wHist, wCkptPart, wCkptAged,
           sGen, sEpoch, sApplied, sWorker, sRecorded, sBound, sSeq, sSrcSeq, sSrcGen, sAt, sReplayCur, sKept, sCkptRecAged,
           committedOk, committedFailed,
           badStateAtCommit, badAutoCkptState, missingCkptError, keptMissingTask, replayDeadEnd, outcomeFlipped
       >>

ExecuteSaveTimeout(s) ==
    LET w == sWorker[s]
        g == sGen[s]
        e == sEpoch[s]
        q == sSeq[s]
    IN
    /\ ModelTaskUpload
    /\ sMode[s] = "executing"
    /\ TaskKinds[q] = "save"
    /\ dbWorkerReg[w]
    /\ wHeld[w]
    /\ wGen[w] = g
    /\ wEpoch[w] = e
    /\ wLastSeq[w] = q
    /\ wLastOutcome[w] = "ok"
    /\ wTaskUpload[w] \in {"part0", "part1", "written"}
    /\ sMode' = [sMode EXCEPT ![s] = "idle"]
    /\ UNCHANGED <<
           dbOwner, dbLeaseValid, dbGen, dbWorkerEpoch, dbApplied, dbWorker, dbTask, dbTaskOutGen, dbAutoCkpts, dbWorkerReg,
           objPart1, objPart2, taskObjPart1, taskObjPart2,
           wHeld, wGen, wEpoch, wStart, wLastSeq, wLastOutcome, wLastOutGen, wTaskUpload, wTaskAged, wHist, wCkptPart, wCkptAged,
           sGen, sEpoch, sApplied, sWorker, sRecorded, sBound, sSeq, sSrcSeq, sSrcGen, sAt, sReplayCur, sKept, sOutcome, sOutGen, sCommitAged, sCkptRecAged,
           committedOk, committedFailed,
           badStateAtCommit, badAutoCkptState, missingCkptError, keptMissingTask, replayDeadEnd, outcomeFlipped
       >>

\* Wall-clock aging of an unrecorded "save" prefix (q, og) past UPLOAD_FRESH and
\* sweep.grace. Because every server that received an Execute response for (q, og)
\* did so while `now - first_put < UPLOAD_FRESH`, once `now - first_put >= sweep.grace`
\* both the worker's UPLOAD_FRESH check and every committing server's
\* `UPLOAD_FRESH + 5s` check have elapsed.
AgeTaskObjects(q, og) ==
    /\ ModelTaskUpload
    /\ q \in 1..MaxSeq
    /\ og \in 1..MaxGen
    /\ TaskKinds[q] = "save"
    /\ ~(committedOk[q] /\ dbTaskOutGen[q] = og)
    /\ \/ \E o \in taskObjPart1 : o.seq = q /\ o.gen = og /\ ~o.aged
       \/ \E o \in taskObjPart2 : o.seq = q /\ o.gen = og /\ ~o.aged
       \/ \E w \in Workers : wHeld[w] /\ wLastSeq[w] = q /\ wLastOutGen[w] = og /\ wTaskUpload[w] \in {"part1", "written"} /\ ~wTaskAged[w]
       \/ \E s \in Servers : sMode[s] = "committing" /\ sSeq[s] = q /\ sOutGen[s] = og /\ sOutcome[s] = "ok" /\ ~sCommitAged[s]
    /\ taskObjPart1' = {IF o.seq = q /\ o.gen = og THEN [o EXCEPT !.aged = TRUE] ELSE o : o \in taskObjPart1}
    /\ taskObjPart2' = {IF o.seq = q /\ o.gen = og THEN [o EXCEPT !.aged = TRUE] ELSE o : o \in taskObjPart2}
    /\ wTaskAged' = [w \in Workers |->
           IF wHeld[w] /\ wLastSeq[w] = q /\ wLastOutGen[w] = og /\ wTaskUpload[w] \in {"part1", "written"}
           THEN TRUE
           ELSE wTaskAged[w]]
    /\ sCommitAged' = [s \in Servers |->
           IF sMode[s] = "committing" /\ sSeq[s] = q /\ sOutGen[s] = og /\ sOutcome[s] = "ok"
           THEN TRUE
           ELSE sCommitAged[s]]
    /\ UNCHANGED <<
           dbOwner, dbLeaseValid, dbGen, dbWorkerEpoch, dbApplied, dbWorker, dbTask, dbTaskOutGen, dbAutoCkpts, dbWorkerReg,
           objPart1, objPart2,
           wHeld, wGen, wEpoch, wStart, wLastSeq, wLastOutcome, wLastOutGen, wTaskUpload, wHist, wCkptPart, wCkptAged,
           sMode, sGen, sEpoch, sApplied, sWorker, sRecorded, sBound, sSeq, sSrcSeq, sSrcGen, sAt, sReplayCur, sKept, sOutcome, sOutGen, sCkptRecAged,
           committedOk, committedFailed,
           badStateAtCommit, badAutoCkptState, missingCkptError, keptMissingTask, replayDeadEnd, outcomeFlipped
       >>

CommitTask(s) ==
    LET g == sGen[s]
        e == sEpoch[s]
        q == sSeq[s]
        w == sWorker[s]
        out == sOutcome[s]
        og == sOutGen[s]
    IN
    /\ sMode[s] = "committing"
    /\ IF RefreshStaleUpload /\ ModelTaskUpload /\ TaskKinds[q] = "save" /\ out = "ok" /\ sCommitAged[s] THEN
          \* dispatch::execute jumps back to 'dispatch to refresh stale outputs before committing.
          /\ sMode' = [sMode EXCEPT ![s] = "idle"]
          /\ sCommitAged' = [sCommitAged EXCEPT ![s] = FALSE]
          /\ UNCHANGED <<
                 dbTask, dbTaskOutGen, dbApplied, committedOk, committedFailed, badStateAtCommit, outcomeFlipped,
                 sGen, sEpoch, sApplied, sWorker, sRecorded, sBound, sSeq, sSrcSeq, sSrcGen, sAt, sReplayCur, sKept, sOutcome, sOutGen, sCkptRecAged
             >>
       ELSE IF g = dbGen THEN
          /\ IF dbTask[q] = "pending" /\ dbApplied < q THEN
                LET expectedHist == IF out = "ok" /\ TaskKinds[q] = "step"
                                    THEN Append(CanonicalHist(q - 1), q)
                                    ELSE CanonicalHist(q - 1)
                IN
                /\ dbTask' = [dbTask EXCEPT ![q] = out]
                /\ dbTaskOutGen' = [dbTaskOutGen EXCEPT ![q] = IF out = "ok" /\ TaskKinds[q] = "save" THEN og ELSE 0]
                /\ dbApplied' = q
                /\ committedOk' = [committedOk EXCEPT ![q] = (out = "ok")]
                /\ committedFailed' = [committedFailed EXCEPT ![q] = (out = "failed")]
                /\ badStateAtCommit' = (badStateAtCommit \/ (wHeld[w] /\ wGen[w] = g /\ wEpoch[w] = e /\ wHist[w] /= expectedHist))
                /\ UNCHANGED outcomeFlipped
             ELSE
                /\ outcomeFlipped' = (outcomeFlipped \/ (out = "ok" /\ committedFailed[q]) \/ (out = "failed" /\ committedOk[q]))
                /\ UNCHANGED <<dbTask, dbTaskOutGen, dbApplied, committedOk, committedFailed, badStateAtCommit>>
          /\ sApplied' = [sApplied EXCEPT ![s] = q]
          /\ sKept' = [sKept EXCEPT ![s] = FALSE]
          /\ sOutGen' = [sOutGen EXCEPT ![s] = 0]
          /\ sCommitAged' = [sCommitAged EXCEPT ![s] = FALSE]
          /\ sCkptRecAged' = [sCkptRecAged EXCEPT ![s] = FALSE]
          /\ IF out = "ok" /\ TaskKinds[q] = "step" /\ sBound[s] THEN
                sMode' = [sMode EXCEPT ![s] = "ckpt_save"]
             ELSE
                sMode' = [sMode EXCEPT ![s] = "idle"]
          /\ UNCHANGED <<sGen, sEpoch, sWorker, sRecorded, sBound, sSeq, sSrcSeq, sSrcGen, sAt, sReplayCur, sOutcome>>
       ELSE
          /\ UNCHANGED <<dbTask, dbTaskOutGen, dbApplied, committedOk, committedFailed, badStateAtCommit, outcomeFlipped>>
          /\ ClearActor(s)
    /\ UNCHANGED <<
           dbOwner, dbLeaseValid, dbGen, dbWorkerEpoch, dbWorker, dbAutoCkpts, dbWorkerReg,
           objPart1, objPart2, taskObjPart1, taskObjPart2,
           wHeld, wGen, wEpoch, wStart, wLastSeq, wLastOutcome, wLastOutGen, wTaskUpload, wTaskAged, wHist, wCkptPart, wCkptAged,
           badAutoCkptState, missingCkptError, keptMissingTask, replayDeadEnd
       >>

CommitTimeoutAfterDB(s) ==
    LET g == sGen[s]
        e == sEpoch[s]
        q == sSeq[s]
        w == sWorker[s]
        out == sOutcome[s]
        og == sOutGen[s]
    IN
    /\ sMode[s] = "committing"
    \* Postgres pool statement_timeout (30s) bounds client-timed-out queries well
    \* inside sweep.grace, so a timed-out query only commits while fresh.
    /\ ~sCommitAged[s]
    /\ g = dbGen
    /\ dbTask[q] = "pending"
    /\ dbApplied < q
    /\ LET expectedHist == IF out = "ok" /\ TaskKinds[q] = "step"
                           THEN Append(CanonicalHist(q - 1), q)
                           ELSE CanonicalHist(q - 1)
       IN
       /\ dbTask' = [dbTask EXCEPT ![q] = out]
       /\ dbTaskOutGen' = [dbTaskOutGen EXCEPT ![q] = IF out = "ok" /\ TaskKinds[q] = "save" THEN og ELSE 0]
       /\ dbApplied' = q
       /\ committedOk' = [committedOk EXCEPT ![q] = (out = "ok")]
       /\ committedFailed' = [committedFailed EXCEPT ![q] = (out = "failed")]
       /\ badStateAtCommit' = (badStateAtCommit \/ (wHeld[w] /\ wGen[w] = g /\ wEpoch[w] = e /\ wHist[w] /= expectedHist))
    /\ UNCHANGED <<
           dbOwner, dbLeaseValid, dbGen, dbWorkerEpoch, dbWorker, dbAutoCkpts, dbWorkerReg,
           objPart1, objPart2, taskObjPart1, taskObjPart2,
           wHeld, wGen, wEpoch, wStart, wLastSeq, wLastOutcome, wLastOutGen, wTaskUpload, wTaskAged, wHist, wCkptPart, wCkptAged,
           sMode, sGen, sEpoch, sApplied, sWorker, sRecorded, sBound, sSeq, sSrcSeq, sSrcGen, sAt, sReplayCur, sKept, sOutcome, sOutGen, sCommitAged, sCkptRecAged,
           badAutoCkptState, missingCkptError, keptMissingTask, replayDeadEnd, outcomeFlipped
       >>

\* Single-step auto checkpoint upload (used when ModelMultiFileUpload = FALSE for fast 3-step trim/noop checks)
SaveAutoCkptRPC(s) ==
    LET w == sWorker[s]
        g == sGen[s]
        e == sEpoch[s]
        q == sSeq[s]
    IN
    /\ ~ModelMultiFileUpload
    /\ sMode[s] = "ckpt_save"
    /\ IF ~dbWorkerReg[w] THEN
          /\ sMode' = [sMode EXCEPT ![s] = "idle"]
          /\ UNCHANGED <<objPart1, objPart2, sBound, badAutoCkptState>>
       ELSE IF ~wHeld[w] \/ wGen[w] /= g \/ wEpoch[w] /= e THEN
          IF wHeld[w] /\ Newer(wGen[w], wEpoch[w], g, e) THEN
             /\ ClearActor(s)
             /\ UNCHANGED <<objPart1, objPart2, badAutoCkptState>>
          ELSE
             /\ sBound' = [sBound EXCEPT ![s] = FALSE]
             /\ sMode' = [sMode EXCEPT ![s] = "idle"]
             /\ UNCHANGED <<objPart1, objPart2, badAutoCkptState>>
       ELSE IF WAt(w) /= q THEN
          /\ sMode' = [sMode EXCEPT ![s] = "idle"]
          /\ UNCHANGED <<objPart1, objPart2, sBound, badAutoCkptState>>
       ELSE
          /\ objPart1' = {o \in objPart1 : ~(o.seq = q /\ o.gen = g)} \cup {[seq |-> q, gen |-> g, hist |-> wHist[w], aged |-> FALSE]}
          /\ objPart2' = {o \in objPart2 : ~(o.seq = q /\ o.gen = g)} \cup {[seq |-> q, gen |-> g, aged |-> FALSE]}
          /\ badAutoCkptState' = (badAutoCkptState \/ (wHist[w] /= CanonicalHist(q)))
          /\ sMode' = [sMode EXCEPT ![s] = "ckpt_record"]
          /\ UNCHANGED sBound
    /\ UNCHANGED <<
           dbOwner, dbLeaseValid, dbGen, dbWorkerEpoch, dbApplied, dbWorker, dbTask, dbTaskOutGen, dbAutoCkpts, dbWorkerReg,
           taskObjPart1, taskObjPart2,
           wHeld, wGen, wEpoch, wStart, wLastSeq, wLastOutcome, wLastOutGen, wTaskUpload, wTaskAged, wHist, wCkptPart, wCkptAged,
           sGen, sEpoch, sApplied, sWorker, sRecorded, sSeq, sSrcSeq, sSrcGen, sAt, sReplayCur, sKept, sOutcome, sOutGen, sCommitAged, sCkptRecAged,
           committedOk, committedFailed,
           badStateAtCommit, missingCkptError, keptMissingTask, replayDeadEnd, outcomeFlipped
       >>

\* Multi-file auto checkpoint upload: part 1 (weights), optional aging past UPLOAD_FRESH / sweep.grace,
\* then part 2 (manifest) which restarts from part 1 when aged (training.rs UploadState::flush).
SaveAutoCkptPart1(s) ==
    LET w == sWorker[s]
        g == sGen[s]
        e == sEpoch[s]
        q == sSeq[s]
    IN
    /\ ModelMultiFileUpload
    /\ sMode[s] = "ckpt_save"
    /\ IF ~dbWorkerReg[w] THEN
          /\ sMode' = [sMode EXCEPT ![s] = "idle"]
          /\ UNCHANGED <<objPart1, wCkptPart, wCkptAged, sBound, badAutoCkptState>>
       ELSE IF ~wHeld[w] \/ wGen[w] /= g \/ wEpoch[w] /= e THEN
          IF wHeld[w] /\ Newer(wGen[w], wEpoch[w], g, e) THEN
             /\ ClearActor(s)
             /\ UNCHANGED <<objPart1, wCkptPart, wCkptAged, badAutoCkptState>>
          ELSE
             /\ sBound' = [sBound EXCEPT ![s] = FALSE]
             /\ sMode' = [sMode EXCEPT ![s] = "idle"]
             /\ UNCHANGED <<objPart1, wCkptPart, wCkptAged, badAutoCkptState>>
       ELSE IF WAt(w) /= q THEN
          /\ sMode' = [sMode EXCEPT ![s] = "idle"]
          /\ UNCHANGED <<objPart1, wCkptPart, wCkptAged, sBound, badAutoCkptState>>
       ELSE
          /\ wCkptPart[w] = 0
          /\ objPart1' = {o \in objPart1 : ~(o.seq = q /\ o.gen = g)} \cup {[seq |-> q, gen |-> g, hist |-> wHist[w], aged |-> FALSE]}
          /\ wCkptPart' = [wCkptPart EXCEPT ![w] = 1]
          /\ wCkptAged' = [wCkptAged EXCEPT ![w] = FALSE]
          /\ badAutoCkptState' = (badAutoCkptState \/ (wHist[w] /= CanonicalHist(q)))
          /\ UNCHANGED <<sMode, sBound>>
    /\ UNCHANGED <<
           dbOwner, dbLeaseValid, dbGen, dbWorkerEpoch, dbApplied, dbWorker, dbTask, dbTaskOutGen, dbAutoCkpts, dbWorkerReg,
           objPart2, taskObjPart1, taskObjPart2,
           wHeld, wGen, wEpoch, wStart, wLastSeq, wLastOutcome, wLastOutGen, wTaskUpload, wTaskAged, wHist,
           sGen, sEpoch, sApplied, sWorker, sRecorded, sSeq, sSrcSeq, sSrcGen, sAt, sReplayCur, sKept, sOutcome, sOutGen, sCommitAged, sCkptRecAged,
           committedOk, committedFailed,
           badStateAtCommit, missingCkptError, keptMissingTask, replayDeadEnd, outcomeFlipped
       >>

AgeAutoCkptUpload(s) ==
    LET w == sWorker[s]
        g == sGen[s]
        e == sEpoch[s]
        q == sSeq[s]
    IN
    /\ ModelMultiFileUpload
    /\ IF sMode[s] = "ckpt_save" /\ wHeld[w] /\ wGen[w] = g /\ wEpoch[w] = e /\ wCkptPart[w] = 1 /\ ~wCkptAged[w] THEN
          /\ wCkptAged' = [wCkptAged EXCEPT ![w] = TRUE]
          /\ objPart1' = {IF o.seq = q /\ o.gen = g THEN [o EXCEPT !.aged = TRUE] ELSE o : o \in objPart1}
          /\ UNCHANGED <<objPart2, sCkptRecAged>>
       ELSE IF sMode[s] = "ckpt_record" /\ ~sCkptRecAged[s] THEN
          /\ sCkptRecAged' = [sCkptRecAged EXCEPT ![s] = TRUE]
          /\ objPart1' = {IF o.seq = q /\ o.gen = g THEN [o EXCEPT !.aged = TRUE] ELSE o : o \in objPart1}
          /\ objPart2' = {IF o.seq = q /\ o.gen = g THEN [o EXCEPT !.aged = TRUE] ELSE o : o \in objPart2}
          /\ UNCHANGED wCkptAged
       ELSE
          FALSE
    /\ UNCHANGED <<
           dbOwner, dbLeaseValid, dbGen, dbWorkerEpoch, dbApplied, dbWorker, dbTask, dbTaskOutGen, dbAutoCkpts, dbWorkerReg,
           taskObjPart1, taskObjPart2,
           wHeld, wGen, wEpoch, wStart, wLastSeq, wLastOutcome, wLastOutGen, wTaskUpload, wTaskAged, wHist, wCkptPart,
           sMode, sGen, sEpoch, sApplied, sWorker, sRecorded, sBound, sSeq, sSrcSeq, sSrcGen, sAt, sReplayCur, sKept, sOutcome, sOutGen, sCommitAged,
           committedOk, committedFailed,
           badStateAtCommit, badAutoCkptState, missingCkptError, keptMissingTask, replayDeadEnd, outcomeFlipped
       >>

SaveAutoCkptPart2(s) ==
    LET w == sWorker[s]
        g == sGen[s]
        e == sEpoch[s]
        q == sSeq[s]
    IN
    /\ ModelMultiFileUpload
    /\ sMode[s] = "ckpt_save"
    /\ dbWorkerReg[w]
    /\ wHeld[w]
    /\ wGen[w] = g
    /\ wEpoch[w] = e
    /\ WAt(w) = q
    /\ wCkptPart[w] = 1
    /\ IF RefreshStaleUpload /\ wCkptAged[w] THEN
          \* Stale upload past UPLOAD_FRESH: restart from part 1 before part 2.
          /\ wCkptPart' = [wCkptPart EXCEPT ![w] = 0]
          /\ wCkptAged' = [wCkptAged EXCEPT ![w] = FALSE]
          /\ UNCHANGED <<objPart2, sMode, sCkptRecAged>>
       ELSE
          /\ objPart2' = {o \in objPart2 : ~(o.seq = q /\ o.gen = g)} \cup {[seq |-> q, gen |-> g, aged |-> FALSE]}
          /\ wCkptPart' = [wCkptPart EXCEPT ![w] = 0]
          /\ wCkptAged' = [wCkptAged EXCEPT ![w] = FALSE]
          /\ sMode' = [sMode EXCEPT ![s] = "ckpt_record"]
          /\ sCkptRecAged' = [sCkptRecAged EXCEPT ![s] = FALSE]
    /\ UNCHANGED <<
           dbOwner, dbLeaseValid, dbGen, dbWorkerEpoch, dbApplied, dbWorker, dbTask, dbTaskOutGen, dbAutoCkpts, dbWorkerReg,
           objPart1, taskObjPart1, taskObjPart2,
           wHeld, wGen, wEpoch, wStart, wLastSeq, wLastOutcome, wLastOutGen, wTaskUpload, wTaskAged, wHist,
           sGen, sEpoch, sApplied, sWorker, sRecorded, sBound, sSeq, sSrcSeq, sSrcGen, sAt, sReplayCur, sKept, sOutcome, sOutGen, sCommitAged,
           committedOk, committedFailed,
           badStateAtCommit, badAutoCkptState, missingCkptError, keptMissingTask, replayDeadEnd, outcomeFlipped
       >>

RecordAutoCkpt(s) ==
    LET g == sGen[s]
        q == sSeq[s]
    IN
    /\ sMode[s] = "ckpt_record"
    /\ IF RefreshStaleUpload /\ sCkptRecAged[s] THEN
          \* Database retries outlasted UPLOAD_FRESH: give up rather than commit a possibly-swept prefix.
          /\ sMode' = [sMode EXCEPT ![s] = "idle"]
          /\ sCkptRecAged' = [sCkptRecAged EXCEPT ![s] = FALSE]
          /\ UNCHANGED <<dbAutoCkpts, sGen, sEpoch, sApplied, sWorker, sRecorded, sBound, sSeq, sSrcSeq, sSrcGen, sAt, sReplayCur, sKept, sOutcome, sOutGen, sCommitAged>>
       ELSE IF g = dbGen THEN
          LET alreadySeq == \E c \in dbAutoCkpts : c.seq = q
              withNew == IF alreadySeq THEN dbAutoCkpts ELSE dbAutoCkpts \cup {[seq |-> q, gen |-> g]}
              olderSeqs == {c.seq : c \in {x \in withNew : x.seq < q}}
              trimmed == IF olderSeqs = {} THEN withNew
                         ELSE LET prevMax == CHOOSE m \in olderSeqs : \A k \in olderSeqs : k <= m
                              IN {c \in withNew : c.seq >= prevMax}
          IN
          /\ dbAutoCkpts' = trimmed
          /\ sMode' = [sMode EXCEPT ![s] = "idle"]
          /\ sCkptRecAged' = [sCkptRecAged EXCEPT ![s] = FALSE]
          /\ UNCHANGED <<sGen, sEpoch, sApplied, sWorker, sRecorded, sBound, sSeq, sSrcSeq, sSrcGen, sAt, sReplayCur, sKept, sOutcome, sOutGen, sCommitAged>>
       ELSE
          /\ UNCHANGED dbAutoCkpts
          /\ ClearActor(s)
    /\ UNCHANGED <<
           dbOwner, dbLeaseValid, dbGen, dbWorkerEpoch, dbApplied, dbWorker, dbTask, dbTaskOutGen, dbWorkerReg,
           objPart1, objPart2, taskObjPart1, taskObjPart2,
           wHeld, wGen, wEpoch, wStart, wLastSeq, wLastOutcome, wLastOutGen, wTaskUpload, wTaskAged, wHist, wCkptPart, wCkptAged,
           committedOk, committedFailed,
           badStateAtCommit, badAutoCkptState, missingCkptError, keptMissingTask, replayDeadEnd, outcomeFlipped
       >>

\* ---- Worker lifecycle and background sweep ----

WorkerPartition(w) ==
    /\ AllowPartition
    /\ dbWorkerReg[w]
    /\ dbWorkerReg' = [dbWorkerReg EXCEPT ![w] = FALSE]
    /\ UNCHANGED <<
           dbOwner, dbLeaseValid, dbGen, dbWorkerEpoch, dbApplied, dbWorker, dbTask, dbTaskOutGen, dbAutoCkpts,
           objPart1, objPart2, taskObjPart1, taskObjPart2,
           wHeld, wGen, wEpoch, wStart, wLastSeq, wLastOutcome, wLastOutGen, wTaskUpload, wTaskAged, wHist, wCkptPart, wCkptAged,
           sMode, sGen, sEpoch, sApplied, sWorker, sRecorded, sBound, sSeq, sSrcSeq, sSrcGen, sAt, sReplayCur, sKept, sOutcome, sOutGen, sCommitAged, sCkptRecAged,
           committedOk, committedFailed,
           badStateAtCommit, badAutoCkptState, missingCkptError, keptMissingTask, replayDeadEnd, outcomeFlipped
       >>

WorkerCrash(w) ==
    /\ dbWorkerReg[w] \/ wHeld[w]
    /\ dbWorkerReg' = [dbWorkerReg EXCEPT ![w] = FALSE]
    /\ ClearWorker(w)
    /\ UNCHANGED <<
           dbOwner, dbLeaseValid, dbGen, dbWorkerEpoch, dbApplied, dbWorker, dbTask, dbTaskOutGen, dbAutoCkpts,
           objPart1, objPart2, taskObjPart1, taskObjPart2,
           sMode, sGen, sEpoch, sApplied, sWorker, sRecorded, sBound, sSeq, sSrcSeq, sSrcGen, sAt, sReplayCur, sKept, sOutcome, sOutGen, sCommitAged, sCkptRecAged,
           committedOk, committedFailed,
           badStateAtCommit, badAutoCkptState, missingCkptError, keptMissingTask, replayDeadEnd, outcomeFlipped
       >>

WorkerRegister(w) ==
    /\ ~dbWorkerReg[w]
    /\ dbWorkerReg' = [dbWorkerReg EXCEPT ![w] = TRUE]
    /\ UNCHANGED <<
           dbOwner, dbLeaseValid, dbGen, dbWorkerEpoch, dbApplied, dbWorker, dbTask, dbTaskOutGen, dbAutoCkpts,
           objPart1, objPart2, taskObjPart1, taskObjPart2,
           wHeld, wGen, wEpoch, wStart, wLastSeq, wLastOutcome, wLastOutGen, wTaskUpload, wTaskAged, wHist, wCkptPart, wCkptAged,
           sMode, sGen, sEpoch, sApplied, sWorker, sRecorded, sBound, sSeq, sSrcSeq, sSrcGen, sAt, sReplayCur, sKept, sOutcome, sOutGen, sCommitAged, sCkptRecAged,
           committedOk, committedFailed,
           badStateAtCommit, badAutoCkptState, missingCkptError, keptMissingTask, replayDeadEnd, outcomeFlipped
       >>

SweepExpiredTask(q) ==
    /\ q \in 1..MaxSeq
    /\ dbTask[q] \in {"ok", "failed"}
    /\ HasAutoCkpt
    /\ q <= MaxAutoCkptSeq
    /\ dbTask' = [dbTask EXCEPT ![q] = "swept"]
    /\ UNCHANGED <<
           dbOwner, dbLeaseValid, dbGen, dbWorkerEpoch, dbApplied, dbWorker, dbTaskOutGen, dbAutoCkpts, dbWorkerReg,
           objPart1, objPart2, taskObjPart1, taskObjPart2,
           wHeld, wGen, wEpoch, wStart, wLastSeq, wLastOutcome, wLastOutGen, wTaskUpload, wTaskAged, wHist, wCkptPart, wCkptAged,
           sMode, sGen, sEpoch, sApplied, sWorker, sRecorded, sBound, sSeq, sSrcSeq, sSrcGen, sAt, sReplayCur, sKept, sOutcome, sOutGen, sCommitAged, sCkptRecAged,
           committedOk, committedFailed,
           badStateAtCommit, badAutoCkptState, missingCkptError, keptMissingTask, replayDeadEnd, outcomeFlipped
       >>

SweepUnreferencedPart1(o) ==
    /\ o \in objPart1
    /\ [seq |-> o.seq, gen |-> o.gen] \notin dbAutoCkpts
    /\ (~RespectGrace
        \/ o.aged
        \/ ~(\E s \in Servers : sMode[s] \in {"ckpt_save", "ckpt_record"} /\ sSeq[s] = o.seq /\ sGen[s] = o.gen))
    /\ objPart1' = objPart1 \ {o}
    /\ UNCHANGED <<
           dbOwner, dbLeaseValid, dbGen, dbWorkerEpoch, dbApplied, dbWorker, dbTask, dbTaskOutGen, dbAutoCkpts, dbWorkerReg,
           objPart2, taskObjPart1, taskObjPart2,
           wHeld, wGen, wEpoch, wStart, wLastSeq, wLastOutcome, wLastOutGen, wTaskUpload, wTaskAged, wHist, wCkptPart, wCkptAged,
           sMode, sGen, sEpoch, sApplied, sWorker, sRecorded, sBound, sSeq, sSrcSeq, sSrcGen, sAt, sReplayCur, sKept, sOutcome, sOutGen, sCommitAged, sCkptRecAged,
           committedOk, committedFailed,
           badStateAtCommit, badAutoCkptState, missingCkptError, keptMissingTask, replayDeadEnd, outcomeFlipped
       >>

SweepUnreferencedPart2(o) ==
    /\ o \in objPart2
    /\ [seq |-> o.seq, gen |-> o.gen] \notin dbAutoCkpts
    /\ (~RespectGrace
        \/ o.aged
        \/ ~(\E s \in Servers : sMode[s] \in {"ckpt_save", "ckpt_record"} /\ sSeq[s] = o.seq /\ sGen[s] = o.gen))
    /\ objPart2' = objPart2 \ {o}
    /\ UNCHANGED <<
           dbOwner, dbLeaseValid, dbGen, dbWorkerEpoch, dbApplied, dbWorker, dbTask, dbTaskOutGen, dbAutoCkpts, dbWorkerReg,
           objPart1, taskObjPart1, taskObjPart2,
           wHeld, wGen, wEpoch, wStart, wLastSeq, wLastOutcome, wLastOutGen, wTaskUpload, wTaskAged, wHist, wCkptPart, wCkptAged,
           sMode, sGen, sEpoch, sApplied, sWorker, sRecorded, sBound, sSeq, sSrcSeq, sSrcGen, sAt, sReplayCur, sKept, sOutcome, sOutGen, sCommitAged, sCkptRecAged,
           committedOk, committedFailed,
           badStateAtCommit, badAutoCkptState, missingCkptError, keptMissingTask, replayDeadEnd, outcomeFlipped
       >>

TaskObjInGrace(seq, gen) ==
    \/ \E w \in Workers : wHeld[w] /\ wLastSeq[w] = seq /\ wLastOutGen[w] = gen /\ wTaskUpload[w] \in {"part1", "written"} /\ ~wTaskAged[w]
    \/ \E s \in Servers : sMode[s] = "committing" /\ sSeq[s] = seq /\ sOutGen[s] = gen /\ ~sCommitAged[s]

SweepUnreferencedTaskPart1(o) ==
    /\ ModelTaskUpload
    /\ o \in taskObjPart1
    /\ ~(committedOk[o.seq] /\ dbTaskOutGen[o.seq] = o.gen)
    /\ (~RespectGrace \/ o.aged \/ ~TaskObjInGrace(o.seq, o.gen))
    /\ taskObjPart1' = taskObjPart1 \ {o}
    /\ UNCHANGED <<
           dbOwner, dbLeaseValid, dbGen, dbWorkerEpoch, dbApplied, dbWorker, dbTask, dbTaskOutGen, dbAutoCkpts, dbWorkerReg,
           objPart1, objPart2, taskObjPart2,
           wHeld, wGen, wEpoch, wStart, wLastSeq, wLastOutcome, wLastOutGen, wTaskUpload, wTaskAged, wHist, wCkptPart, wCkptAged,
           sMode, sGen, sEpoch, sApplied, sWorker, sRecorded, sBound, sSeq, sSrcSeq, sSrcGen, sAt, sReplayCur, sKept, sOutcome, sOutGen, sCommitAged, sCkptRecAged,
           committedOk, committedFailed,
           badStateAtCommit, badAutoCkptState, missingCkptError, keptMissingTask, replayDeadEnd, outcomeFlipped
       >>

SweepUnreferencedTaskPart2(o) ==
    /\ ModelTaskUpload
    /\ o \in taskObjPart2
    /\ ~(committedOk[o.seq] /\ dbTaskOutGen[o.seq] = o.gen)
    /\ (~RespectGrace \/ o.aged \/ ~TaskObjInGrace(o.seq, o.gen))
    /\ taskObjPart2' = taskObjPart2 \ {o}
    /\ UNCHANGED <<
           dbOwner, dbLeaseValid, dbGen, dbWorkerEpoch, dbApplied, dbWorker, dbTask, dbTaskOutGen, dbAutoCkpts, dbWorkerReg,
           objPart1, objPart2, taskObjPart1,
           wHeld, wGen, wEpoch, wStart, wLastSeq, wLastOutcome, wLastOutGen, wTaskUpload, wTaskAged, wHist, wCkptPart, wCkptAged,
           sMode, sGen, sEpoch, sApplied, sWorker, sRecorded, sBound, sSeq, sSrcSeq, sSrcGen, sAt, sReplayCur, sKept, sOutcome, sOutGen, sCommitAged, sCkptRecAged,
           committedOk, committedFailed,
           badStateAtCommit, badAutoCkptState, missingCkptError, keptMissingTask, replayDeadEnd, outcomeFlipped
       >>

Next ==
    \/ ExpireLease
    \/ \E s \in Servers :
        \/ AcquireOrRenew(s)
        \/ \E w \in Workers : StartAttempt(s, w)
        \/ BindLookup(s)
        \/ BindRPC(s)
        \/ BindRPCTimeoutAfterWork(s)
        \/ RecordWorker(s)
        \/ ReplayStep(s)
        \/ ReplayFailedOnWorker(s)
        \/ \E fk \in {"ok", "ok_timeout", "clean_fail", "dirty_fail"} : ExecuteRPC(s, fk)
        \/ ExecuteSaveRun(s)
        \/ ExecuteSavePart1(s)
        \/ ExecuteSavePart2(s)
        \/ ExecuteSaveKept(s)
        \/ ExecuteSaveTimeout(s)
        \/ CommitTask(s)
        \/ CommitTimeoutAfterDB(s)
        \/ SaveAutoCkptRPC(s)
        \/ SaveAutoCkptPart1(s)
        \/ AgeAutoCkptUpload(s)
        \/ SaveAutoCkptPart2(s)
        \/ RecordAutoCkpt(s)
    \/ \E q \in 1..MaxSeq, og \in 1..MaxGen : AgeTaskObjects(q, og)
    \/ \E w \in Workers :
        \/ WorkerPartition(w)
        \/ WorkerCrash(w)
        \/ WorkerRegister(w)
    \/ \E q \in 1..MaxSeq : SweepExpiredTask(q)
    \/ \E o \in objPart1 : SweepUnreferencedPart1(o)
    \/ \E o \in objPart2 : SweepUnreferencedPart2(o)
    \/ \E o \in taskObjPart1 : SweepUnreferencedTaskPart1(o)
    \/ \E o \in taskObjPart2 : SweepUnreferencedTaskPart2(o)

Spec == Init /\ [][Next]_vars

\* ==================== SAFETY INVARIANTS ====================

StateEquivalenceAtCommit == ~badStateAtCommit
AutoCkptStateExact == ~badAutoCkptState
CurrentOwnerNeverMissingCkpt == ~missingCkptError
KeptResponseAlwaysPresent == ~keptMissingTask
ReplayNeverStuckMissingTask == ~replayDeadEnd
NoOutcomeOverwrite == ~outcomeFlipped

AutoCkptsBackedByObjects ==
    \A c \in dbAutoCkpts :
        /\ (\E o \in objPart1 : o.seq = c.seq /\ o.gen = c.gen)
        /\ (\E o \in objPart2 : o.seq = c.seq /\ o.gen = c.gen)

CommittedTaskOutputsBackedByObjects ==
    \A q \in 1..MaxSeq :
        (ModelTaskUpload /\ committedOk[q] /\ TaskKinds[q] = "save") =>
            /\ (\E o \in taskObjPart1 : o.seq = q /\ o.gen = dbTaskOutGen[q])
            /\ (\E o \in taskObjPart2 : o.seq = q /\ o.gen = dbTaskOutGen[q])

====
