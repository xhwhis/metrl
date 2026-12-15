---- MODULE CheckpointRetention ----
EXTENDS Naturals, FiniteSets, TLC

\* ADR 0008 & ADR 0014: cross-table checkpoint/upload object retention vs
\* multi-step `sweep::round`.
\*
\* Models all 6 prefix retention sources in `select_retained_prefixes.sql`:
\*   1. `checkpoints` (live or expired until swept)
\*   2. `retired_prefixes` (deleted/overwritten/expired checkpoints, expired or
\*      finished uploads, and retired `models.source_prefix` on first auto
\*      checkpoint, retained for `sweep.grace`)
\*   3. `auto_checkpoints` (until model ended and trainer released)
\*   4. `models.source_prefix` (while model live or trainer held, and no auto_checkpoints)
\*   5. `samplers.checkpoint_prefix` (until session ended + 600s and deleted)
\*   6. `uploads.prefix` (until finished or expired and deleted)
\*
\* Interleaved with:
\*   - Two-phase `load_weights` (`checkpoint::by_path` -> `create_model`) +
\*     two-phase trainer Bind from `source_prefix` (`latest_auto_checkpoint` ->
\*     object read) racing delayed first `record_auto_checkpoint` -> Bind from
\*     `auto_checkpoints` -> end
\*   - Zero-copy `copy_weights` (`copy_checkpoint.sql` with `FOR KEY SHARE OF c`)
\*     cloning a live named checkpoint into a second `checkpoints` row sharing
\*     the same prefix with independent delete/expiry and `retired_prefixes`
\*     `ON CONFLICT` timestamp refresh
\*   - Two-phase `create_checkpoint_sampler` (`checkpoint::by_path` -> `insert_sampler`) +
\*     concurrent `sample` reader + session end & delayed deletion
\*   - Checkpoint overwrite (`complete_save`), delete (`delete_named_checkpoint`), and TTL expiry
\*   - Concurrent 2-caller `finish_upload` (`select_upload` -> private copy ->
\*     `UPLOAD_FRESH` check -> `finish_upload.sql` -> loser `discard`) and upload expiry
\*   - Exact 4-step `sweep::round` ordering:
\*       1. `SweepPreDeletes`   (`delete_ended_auto_checkpoints`, `delete_retired_prefixes(grace)`,
\*                               take object `before` cutoff)
\*       2. `SweepSnapshot`     (`select_retained_prefixes.sql` in REPEATABLE READ)
\*       3. `SweepDeleteObject` (delete unreferenced objects older than `before`, one at a time)
\*       4. `SweepPostDeletes`  (`delete_expired_sessions(600s)`, `delete_expired_checkpoints`,
\*                               `delete_expired_uploads`)
\*
\* Source mapping:
\*   crates/server/src/sweep.rs                        -> Sweep*
\*   crates/meta/sql/select_retained_prefixes.sql      -> RetainedPrefixes
\*   crates/meta/sql/delete_retired_prefixes.sql       -> SweepPreDeletes
\*   crates/meta/sql/delete_ended_auto_checkpoints.sql -> SweepPreDeletes
\*   crates/meta/sql/delete_expired_checkpoints.sql    -> SweepPostDeletes
\*   crates/meta/sql/delete_expired_sessions.sql       -> SweepPostDeletes
\*   crates/meta/sql/delete_expired_uploads.sql        -> SweepPostDeletes
\*   crates/meta/sql/delete_named_checkpoint.sql       -> DeleteCheckpoint, DeleteCopy
\*   crates/meta/sql/copy_checkpoint.sql               -> CopyWeights
\*   crates/meta/sql/complete_save.sql                 -> CommitOverwrite
\*   crates/meta/sql/record_auto_checkpoint.sql        -> ModelRecordAutoCkpt
\*   crates/meta/sql/finish_upload.sql +
\*     crates/server/src/external.rs                   -> Finish*, AgeStagedUpload
\*   crates/server/src/training.rs                     -> LoadWeights*
\*   crates/server/src/model/dispatch.rs               -> ModelBind*
\*   crates/server/src/sampling/service.rs             -> CreateSampler*, Sample*

CONSTANTS
    Callers,                     \* {c1, c2}
    P1, P2, PA, PU, PF1, PF2,    \* model values for object prefixes
    None,                        \* model value
    EnableNamedAndSampler,       \* TRUE: model P1/P2 overwrite, delete/expire, load_weights, sampler/session
    EnableCopy,                  \* TRUE: model zero-copy `copy_weights` sharing a named checkpoint prefix
    EnableUpload,                \* TRUE: model upload PU + 2-caller finish_upload -> external ckpt -> load_weights
    RetireOnDeleteAndOverwrite,  \* TRUE: delete/overwrite/finish_upload insert into retired_prefixes
    RetireOnExpiry,              \* TRUE: delete_expired_checkpoints & delete_expired_uploads insert into retired_prefixes
    RetireSourceOnFirstAutoCkpt, \* TRUE: record_auto_checkpoint retires models.source_prefix (refreshing retired_at)
    RefreshRetiredOnConflict,    \* TRUE: ON CONFLICT (prefix) DO UPDATE SET retired_at = GREATEST(..., now())
    CheckStageFresh,             \* TRUE: stage_upload abandons staged prefix past UPLOAD_FRESH before finish_upload
    RetainSourceWithoutAutoCkpt, \* TRUE: select_retained_prefixes includes models.source_prefix
    RespectGrace                 \* TRUE: object sweep respects cutoff/grace before SweepSnapshot

Prefixes == {P1, P2, PA, PU, PF1, PF2}
CkptPrefixes == {P1, P2, PF1, PF2}
NamedPrefixes == {P1, P2}

\* Deterministic private staging prefix per finish_upload caller (unique UUIDv7 in code).
CallerDst(c) == IF c = CHOOSE x \in Callers : TRUE THEN PF1 ELSE PF2

VARIABLES
    \* Object store
    objPresent,        \* SUBSET Prefixes
    objAged,           \* [Prefixes -> BOOLEAN] (TRUE => older than sweep.grace; FALSE when absent)
    \* Postgres tables
    ckpt,              \* [CkptPrefixes -> {"none", "live", "expired"}]
    copyState,         \* {"none", "live", "expired"} (zero-copy `copy_weights` row)
    copyPrefix,        \* NamedPrefixes \cup {None} (shared prefix of zero-copy clone)
    copyDone,          \* BOOLEAN (at most one clone created per run)
    retired,           \* [Prefixes -> {"none", "fresh", "aged"}]
    \* Overwrite of named checkpoint P1 -> P2
    overwriteStaged,   \* BOOLEAN (P2 written to object store, awaiting complete_save)
    overwriteDone,     \* BOOLEAN
    \* Two-phase load_weights -> models row -> two-phase trainer Bind -> auto_checkpoint -> end
    lwPhase,           \* {"idle", "resolved", "done"}
    lwPrefix,          \* CkptPrefixes \cup {None}
    mExists,           \* BOOLEAN
    mSource,           \* CkptPrefixes \cup {None}
    mBindPhase,        \* {"idle", "reading_source"}
    mAutoCkpt,         \* BOOLEAN (auto_checkpoints row for PA)
    mEnded,            \* BOOLEAN
    mWorkerHeld,       \* BOOLEAN
    \* Two-phase create_checkpoint_sampler -> samplers row -> sample reader & session
    csPhase,           \* {"idle", "resolved", "done"}
    csPrefix,          \* NamedPrefixes \cup {None}
    sessState,         \* {"live", "ended_fresh", "ended_aged", "deleted"}
    smpExists,         \* BOOLEAN
    smpPrefix,         \* NamedPrefixes \cup {None}
    sampleReader,      \* {"idle", "reading"}
    samplePrefix,      \* NamedPrefixes \cup {None}
    \* Upload & concurrent 2-caller finish_upload
    uState,            \* {"none", "live", "expired", "finished", "deleted"}
    fcMode,            \* [Callers -> {"idle", "read", "staged", "discard", "done_ok", "done_404"}]
    fcStagedAged,      \* [Callers -> BOOLEAN] (staged prefix aged past UPLOAD_FRESH / sweep.grace)
    \* Multi-step sweep::round state
    sweepPhase,        \* {"idle", "pre_deleted", "snapshotted"}
    sweepEligible,     \* SUBSET Prefixes (objects already aged past grace at SweepPreDeletes cutoff)
    sweepRetained,     \* SUBSET Prefixes (result of select_retained_prefixes.sql)
    \* Safety monitors
    missingReadError,  \* BOOLEAN (a live reader/Bind/finish_upload tried to read a deleted object)
    discardWipedLive   \* BOOLEAN (finish_upload loser discard deleted a retained prefix)

vars == <<
    objPresent, objAged,
    ckpt, copyState, copyPrefix, copyDone, retired,
    overwriteStaged, overwriteDone,
    lwPhase, lwPrefix, mExists, mSource, mBindPhase, mAutoCkpt, mEnded, mWorkerHeld,
    csPhase, csPrefix, sessState, smpExists, smpPrefix, sampleReader, samplePrefix,
    uState, fcMode, fcStagedAged,
    sweepPhase, sweepEligible, sweepRetained,
    missingReadError, discardWipedLive
>>

\* Exact SQL union of `crates/meta/sql/select_retained_prefixes.sql`.
\* Both original checkpoints (`ckpt`) and zero-copy clones (`copyState`) live
\* in the `checkpoints` table; the ended clone model has `worker_id IS NULL` so
\* only its `checkpoints` row retains the shared prefix.
RetainedPrefixes ==
    {p \in CkptPrefixes : ckpt[p] /= "none"}
    \cup (IF copyState /= "none" /\ copyPrefix /= None THEN {copyPrefix} ELSE {})
    \cup {p \in Prefixes : retired[p] /= "none"}
    \cup (IF mAutoCkpt THEN {PA} ELSE {})
    \cup (IF RetainSourceWithoutAutoCkpt /\ mExists /\ mSource /= None /\ (~mEnded \/ mWorkerHeld) /\ ~mAutoCkpt
          THEN {mSource} ELSE {})
    \cup (IF smpExists /\ smpPrefix /= None THEN {smpPrefix} ELSE {})
    \cup (IF uState \in {"live", "expired"} THEN {PU} ELSE {})

\* Whether a live checkpoint row (original or zero-copy clone) currently names `p`.
LiveCheckpointPrefix(p) ==
    ckpt[p] = "live" \/ (copyState = "live" /\ copyPrefix = p)

\* Models `INSERT INTO retired_prefixes ... ON CONFLICT (prefix) DO UPDATE SET
\* retired_at = GREATEST(retired_prefixes.retired_at, now())` vs buggy DO NOTHING.
RetirePrefix(r, p) ==
    IF r[p] = "none" \/ RefreshRetiredOnConflict
    THEN [r EXCEPT ![p] = "fresh"]
    ELSE r

\* Whether a single-request two-phase operation is currently holding `p` between
\* Phase 1 (`checkpoint::by_path` / `latest_auto_checkpoint` / `select_upload`)
\* and Phase 2 (inserting its row or reading the object). Such a request completes
\* well below `sweep.grace` (600s), so a freshly retired prefix cannot age out
\* past `sweep.grace` during that window.
InFlightResolve(p) ==
    \/ (lwPhase = "resolved" /\ lwPrefix = p)
    \/ (csPhase = "resolved" /\ csPrefix = p)
    \/ (mBindPhase = "reading_source" /\ mSource = p)
    \/ (\E c \in Callers : fcMode[c] = "read" /\ p = PU)

\* Whether `p` is freshly staged by an active task save (whose UPLOAD_FRESH
\* refresh/retry cycle is modeled separately in `RecoveryAndSweepTaskUpload.cfg`).
\* `finish_upload` staging aging is modeled explicitly via `AgeStagedUpload(c)`.
InFlightOverwriteStage(p) == (p = P2 /\ overwriteStaged)

TypeOK ==
    /\ objPresent \subseteq Prefixes
    /\ objAged \in [Prefixes -> BOOLEAN]
    /\ ckpt \in [CkptPrefixes -> {"none", "live", "expired"}]
    /\ copyState \in {"none", "live", "expired"}
    /\ copyPrefix \in NamedPrefixes \cup {None}
    /\ copyDone \in BOOLEAN
    /\ retired \in [Prefixes -> {"none", "fresh", "aged"}]
    /\ overwriteStaged \in BOOLEAN
    /\ overwriteDone \in BOOLEAN
    /\ lwPhase \in {"idle", "resolved", "done"}
    /\ lwPrefix \in CkptPrefixes \cup {None}
    /\ mExists \in BOOLEAN
    /\ mSource \in CkptPrefixes \cup {None}
    /\ mBindPhase \in {"idle", "reading_source"}
    /\ mAutoCkpt \in BOOLEAN
    /\ mEnded \in BOOLEAN
    /\ mWorkerHeld \in BOOLEAN
    /\ csPhase \in {"idle", "resolved", "done"}
    /\ csPrefix \in NamedPrefixes \cup {None}
    /\ sessState \in {"live", "ended_fresh", "ended_aged", "deleted"}
    /\ smpExists \in BOOLEAN
    /\ smpPrefix \in NamedPrefixes \cup {None}
    /\ sampleReader \in {"idle", "reading"}
    /\ samplePrefix \in NamedPrefixes \cup {None}
    /\ uState \in {"none", "live", "expired", "finished", "deleted"}
    /\ fcMode \in [Callers -> {"idle", "read", "staged", "discard", "done_ok", "done_404"}]
    /\ fcStagedAged \in [Callers -> BOOLEAN]
    /\ sweepPhase \in {"idle", "pre_deleted", "snapshotted"}
    /\ sweepEligible \subseteq Prefixes
    /\ sweepRetained \subseteq Prefixes
    /\ missingReadError \in BOOLEAN
    /\ discardWipedLive \in BOOLEAN

Init ==
    LET initObjs == (IF EnableNamedAndSampler THEN {P1} ELSE {}) \cup (IF EnableUpload THEN {PU} ELSE {})
    IN
    /\ objPresent = initObjs
    /\ objAged = [p \in Prefixes |-> p \in initObjs]
    /\ ckpt = [p \in CkptPrefixes |-> IF EnableNamedAndSampler /\ p = P1 THEN "live" ELSE "none"]
    /\ copyState = "none"
    /\ copyPrefix = None
    /\ copyDone = ~EnableCopy
    /\ retired = [p \in Prefixes |-> "none"]
    /\ overwriteStaged = FALSE
    /\ overwriteDone = ~EnableNamedAndSampler
    /\ lwPhase = "idle"
    /\ lwPrefix = None
    /\ mExists = FALSE
    /\ mSource = None
    /\ mBindPhase = "idle"
    /\ mAutoCkpt = FALSE
    /\ mEnded = FALSE
    /\ mWorkerHeld = FALSE
    /\ csPhase = IF EnableNamedAndSampler THEN "idle" ELSE "done"
    /\ csPrefix = None
    /\ sessState = IF EnableNamedAndSampler THEN "live" ELSE "deleted"
    /\ smpExists = FALSE
    /\ smpPrefix = None
    /\ sampleReader = "idle"
    /\ samplePrefix = None
    /\ uState = IF EnableUpload THEN "live" ELSE "none"
    /\ fcMode = [c \in Callers |-> IF EnableUpload THEN "idle" ELSE "done_ok"]
    /\ fcStagedAged = [c \in Callers |-> FALSE]
    /\ sweepPhase = "idle"
    /\ sweepEligible = {}
    /\ sweepRetained = {}
    /\ missingReadError = FALSE
    /\ discardWipedLive = FALSE

\* ---- Checkpoint lifecycle: overwrite, delete, expire ----

WriteOverwritePrefix ==
    /\ EnableNamedAndSampler
    /\ ~overwriteStaged
    /\ ~overwriteDone
    /\ ckpt[P1] = "live"
    /\ overwriteStaged' = TRUE
    /\ objPresent' = objPresent \cup {P2}
    /\ objAged' = [objAged EXCEPT ![P2] = FALSE]
    /\ UNCHANGED <<
           ckpt, copyState, copyPrefix, copyDone, retired, overwriteDone,
           lwPhase, lwPrefix, mExists, mSource, mBindPhase, mAutoCkpt, mEnded, mWorkerHeld,
           csPhase, csPrefix, sessState, smpExists, smpPrefix, sampleReader, samplePrefix,
           uState, fcMode, fcStagedAged,
           sweepPhase, sweepEligible, sweepRetained,
           missingReadError, discardWipedLive
       >>

CommitOverwrite ==
    /\ EnableNamedAndSampler
    /\ overwriteStaged
    /\ ~overwriteDone
    /\ overwriteStaged' = FALSE
    /\ overwriteDone' = TRUE
    /\ IF ckpt[P1] /= "none" THEN
          /\ ckpt' = [ckpt EXCEPT ![P1] = "none", ![P2] = "live"]
          /\ retired' = IF RetireOnDeleteAndOverwrite
                        THEN RetirePrefix(retired, P1)
                        ELSE retired
       ELSE
          /\ ckpt' = [ckpt EXCEPT ![P2] = "live"]
          /\ UNCHANGED retired
    /\ UNCHANGED <<
           objPresent, objAged, copyState, copyPrefix, copyDone,
           lwPhase, lwPrefix, mExists, mSource, mBindPhase, mAutoCkpt, mEnded, mWorkerHeld,
           csPhase, csPrefix, sessState, smpExists, smpPrefix, sampleReader, samplePrefix,
           uState, fcMode, fcStagedAged,
           sweepPhase, sweepEligible, sweepRetained,
           missingReadError, discardWipedLive
       >>

DeleteCheckpoint(p) ==
    /\ p \in CkptPrefixes
    /\ ckpt[p] = "live"
    /\ ckpt' = [ckpt EXCEPT ![p] = "none"]
    /\ retired' = IF RetireOnDeleteAndOverwrite
                  THEN RetirePrefix(retired, p)
                  ELSE retired
    /\ UNCHANGED <<
           objPresent, objAged, copyState, copyPrefix, copyDone, overwriteStaged, overwriteDone,
           lwPhase, lwPrefix, mExists, mSource, mBindPhase, mAutoCkpt, mEnded, mWorkerHeld,
           csPhase, csPrefix, sessState, smpExists, smpPrefix, sampleReader, samplePrefix,
           uState, fcMode, fcStagedAged,
           sweepPhase, sweepEligible, sweepRetained,
           missingReadError, discardWipedLive
       >>

ExpireCheckpoint(p) ==
    /\ p \in CkptPrefixes
    /\ ckpt[p] = "live"
    /\ ckpt' = [ckpt EXCEPT ![p] = "expired"]
    /\ UNCHANGED <<
           objPresent, objAged, copyState, copyPrefix, copyDone, retired, overwriteStaged, overwriteDone,
           lwPhase, lwPrefix, mExists, mSource, mBindPhase, mAutoCkpt, mEnded, mWorkerHeld,
           csPhase, csPrefix, sessState, smpExists, smpPrefix, sampleReader, samplePrefix,
           uState, fcMode, fcStagedAged,
           sweepPhase, sweepEligible, sweepRetained,
           missingReadError, discardWipedLive
       >>

\* ---- Zero-copy `copy_weights` (`copy_checkpoint.sql` with `FOR KEY SHARE OF c`) ----

CopyWeights(p) ==
    /\ EnableCopy
    /\ ~copyDone
    /\ copyState = "none"
    /\ p \in NamedPrefixes
    /\ ckpt[p] = "live"
    /\ copyState' = "live"
    /\ copyPrefix' = p
    /\ copyDone' = TRUE
    /\ UNCHANGED <<
           objPresent, objAged, ckpt, retired, overwriteStaged, overwriteDone,
           lwPhase, lwPrefix, mExists, mSource, mBindPhase, mAutoCkpt, mEnded, mWorkerHeld,
           csPhase, csPrefix, sessState, smpExists, smpPrefix, sampleReader, samplePrefix,
           uState, fcMode, fcStagedAged,
           sweepPhase, sweepEligible, sweepRetained,
           missingReadError, discardWipedLive
       >>

DeleteCopy ==
    /\ copyState = "live"
    /\ copyState' = "none"
    /\ copyPrefix' = None
    /\ retired' = IF RetireOnDeleteAndOverwrite
                  THEN RetirePrefix(retired, copyPrefix)
                  ELSE retired
    /\ UNCHANGED <<
           objPresent, objAged, ckpt, copyDone, overwriteStaged, overwriteDone,
           lwPhase, lwPrefix, mExists, mSource, mBindPhase, mAutoCkpt, mEnded, mWorkerHeld,
           csPhase, csPrefix, sessState, smpExists, smpPrefix, sampleReader, samplePrefix,
           uState, fcMode, fcStagedAged,
           sweepPhase, sweepEligible, sweepRetained,
           missingReadError, discardWipedLive
       >>

ExpireCopy ==
    /\ copyState = "live"
    /\ copyState' = "expired"
    /\ UNCHANGED <<
           objPresent, objAged, ckpt, copyPrefix, copyDone, retired, overwriteStaged, overwriteDone,
           lwPhase, lwPrefix, mExists, mSource, mBindPhase, mAutoCkpt, mEnded, mWorkerHeld,
           csPhase, csPrefix, sessState, smpExists, smpPrefix, sampleReader, samplePrefix,
           uState, fcMode, fcStagedAged,
           sweepPhase, sweepEligible, sweepRetained,
           missingReadError, discardWipedLive
       >>

\* ---- Two-phase load_weights, two-phase trainer Bind, auto checkpoint, model end ----

LoadWeightsResolve(p) ==
    /\ lwPhase = "idle"
    /\ p \in CkptPrefixes
    /\ LiveCheckpointPrefix(p)
    /\ lwPhase' = "resolved"
    /\ lwPrefix' = p
    /\ UNCHANGED <<
           objPresent, objAged, ckpt, copyState, copyPrefix, copyDone, retired, overwriteStaged, overwriteDone,
           mExists, mSource, mBindPhase, mAutoCkpt, mEnded, mWorkerHeld,
           csPhase, csPrefix, sessState, smpExists, smpPrefix, sampleReader, samplePrefix,
           uState, fcMode, fcStagedAged,
           sweepPhase, sweepEligible, sweepRetained,
           missingReadError, discardWipedLive
       >>

LoadWeightsCreateModel ==
    /\ lwPhase = "resolved"
    /\ lwPhase' = "done"
    /\ lwPrefix' = None
    /\ mExists' = TRUE
    /\ mSource' = lwPrefix
    /\ mBindPhase' = "idle"
    /\ mAutoCkpt' = FALSE
    /\ mEnded' = FALSE
    /\ mWorkerHeld' = FALSE
    /\ UNCHANGED <<
           objPresent, objAged, ckpt, copyState, copyPrefix, copyDone, retired, overwriteStaged, overwriteDone,
           csPhase, csPrefix, sessState, smpExists, smpPrefix, sampleReader, samplePrefix,
           uState, fcMode, fcStagedAged,
           sweepPhase, sweepEligible, sweepRetained,
           missingReadError, discardWipedLive
       >>

\* Phase 1 of trainer Bind: `latest_auto_checkpoint` returns None, so Bind targets
\* `models.source_prefix`. Allowed both on initial Bind and on a rebind before an
\* auto checkpoint is visible (so a delayed `record_auto_checkpoint` can race it).
ModelBindResolveSource ==
    /\ mExists
    /\ ~mEnded
    /\ ~mAutoCkpt
    /\ mBindPhase = "idle"
    /\ mBindPhase' = "reading_source"
    /\ UNCHANGED <<
           objPresent, objAged, ckpt, copyState, copyPrefix, copyDone, retired, overwriteStaged, overwriteDone,
           lwPhase, lwPrefix, mExists, mSource, mAutoCkpt, mEnded, mWorkerHeld,
           csPhase, csPrefix, sessState, smpExists, smpPrefix, sampleReader, samplePrefix,
           uState, fcMode, fcStagedAged,
           sweepPhase, sweepEligible, sweepRetained,
           missingReadError, discardWipedLive
       >>

\* Phase 2 of trainer Bind: worker fetches `mSource` from the object store.
ModelBindReadSource ==
    /\ mExists
    /\ mBindPhase = "reading_source"
    /\ missingReadError' = (missingReadError \/ (mSource \notin objPresent))
    /\ mBindPhase' = "idle"
    /\ mWorkerHeld' = TRUE
    /\ UNCHANGED <<
           objPresent, objAged, ckpt, copyState, copyPrefix, copyDone, retired, overwriteStaged, overwriteDone,
           lwPhase, lwPrefix, mExists, mSource, mAutoCkpt, mEnded,
           csPhase, csPrefix, sessState, smpExists, smpPrefix, sampleReader, samplePrefix,
           uState, fcMode, fcStagedAged,
           sweepPhase, sweepEligible, sweepRetained,
           discardWipedLive
       >>

\* First `record_auto_checkpoint.sql`: inserts `PA` and retires non-null
\* `models.source_prefix` with `ON CONFLICT DO UPDATE SET retired_at = GREATEST(..., now())`,
\* refreshing its grace timer even if it was already in `retired_prefixes`.
ModelRecordAutoCkpt ==
    /\ mExists
    /\ ~mEnded
    /\ mWorkerHeld
    /\ ~mAutoCkpt
    /\ objPresent' = objPresent \cup {PA}
    /\ objAged' = [objAged EXCEPT ![PA] = FALSE]
    /\ mAutoCkpt' = TRUE
    /\ retired' = IF RetireSourceOnFirstAutoCkpt /\ mSource /= None
                  THEN RetirePrefix(retired, mSource)
                  ELSE retired
    /\ UNCHANGED <<
           ckpt, copyState, copyPrefix, copyDone, overwriteStaged, overwriteDone,
           lwPhase, lwPrefix, mExists, mSource, mBindPhase, mEnded, mWorkerHeld,
           csPhase, csPrefix, sessState, smpExists, smpPrefix, sampleReader, samplePrefix,
           uState, fcMode, fcStagedAged,
           sweepPhase, sweepEligible, sweepRetained,
           missingReadError, discardWipedLive
       >>

ModelBindFromAutoCkpt ==
    /\ mExists
    /\ ~mEnded
    /\ mAutoCkpt
    /\ missingReadError' = (missingReadError \/ (PA \notin objPresent))
    /\ UNCHANGED <<
           objPresent, objAged, ckpt, copyState, copyPrefix, copyDone, retired, overwriteStaged, overwriteDone,
           lwPhase, lwPrefix, mExists, mSource, mBindPhase, mAutoCkpt, mEnded, mWorkerHeld,
           csPhase, csPrefix, sessState, smpExists, smpPrefix, sampleReader, samplePrefix,
           uState, fcMode, fcStagedAged,
           sweepPhase, sweepEligible, sweepRetained,
           discardWipedLive
       >>

ModelEnd ==
    /\ mExists
    /\ ~mEnded
    /\ mBindPhase = "idle"
    /\ mEnded' = TRUE
    /\ UNCHANGED <<
           objPresent, objAged, ckpt, copyState, copyPrefix, copyDone, retired, overwriteStaged, overwriteDone,
           lwPhase, lwPrefix, mExists, mSource, mBindPhase, mAutoCkpt, mWorkerHeld,
           csPhase, csPrefix, sessState, smpExists, smpPrefix, sampleReader, samplePrefix,
           uState, fcMode, fcStagedAged,
           sweepPhase, sweepEligible, sweepRetained,
           missingReadError, discardWipedLive
       >>

ModelReleaseWorker ==
    /\ mExists
    /\ mEnded
    /\ mWorkerHeld
    /\ mWorkerHeld' = FALSE
    /\ UNCHANGED <<
           objPresent, objAged, ckpt, copyState, copyPrefix, copyDone, retired, overwriteStaged, overwriteDone,
           lwPhase, lwPrefix, mExists, mSource, mBindPhase, mAutoCkpt, mEnded,
           csPhase, csPrefix, sessState, smpExists, smpPrefix, sampleReader, samplePrefix,
           uState, fcMode, fcStagedAged,
           sweepPhase, sweepEligible, sweepRetained,
           missingReadError, discardWipedLive
       >>

\* ---- Two-phase create_checkpoint_sampler, sample reader, session lifecycle ----

CreateSamplerResolve(p) ==
    /\ EnableNamedAndSampler
    /\ csPhase = "idle"
    /\ sessState = "live"
    /\ p \in NamedPrefixes
    /\ LiveCheckpointPrefix(p)
    /\ csPhase' = "resolved"
    /\ csPrefix' = p
    /\ UNCHANGED <<
           objPresent, objAged, ckpt, copyState, copyPrefix, copyDone, retired, overwriteStaged, overwriteDone,
           lwPhase, lwPrefix, mExists, mSource, mBindPhase, mAutoCkpt, mEnded, mWorkerHeld,
           sessState, smpExists, smpPrefix, sampleReader, samplePrefix,
           uState, fcMode, fcStagedAged,
           sweepPhase, sweepEligible, sweepRetained,
           missingReadError, discardWipedLive
       >>

CreateSamplerInsert ==
    /\ EnableNamedAndSampler
    /\ csPhase = "resolved"
    /\ csPhase' = "done"
    /\ csPrefix' = None
    /\ IF sessState = "live" THEN
          /\ smpExists' = TRUE
          /\ smpPrefix' = csPrefix
       ELSE
          UNCHANGED <<smpExists, smpPrefix>>
    /\ UNCHANGED <<
           objPresent, objAged, ckpt, copyState, copyPrefix, copyDone, retired, overwriteStaged, overwriteDone,
           lwPhase, lwPrefix, mExists, mSource, mBindPhase, mAutoCkpt, mEnded, mWorkerHeld,
           sessState, sampleReader, samplePrefix,
           uState, fcMode, fcStagedAged,
           sweepPhase, sweepEligible, sweepRetained,
           missingReadError, discardWipedLive
       >>

SampleResolve ==
    /\ EnableNamedAndSampler
    /\ sampleReader = "idle"
    /\ sessState = "live"
    /\ smpExists
    /\ sampleReader' = "reading"
    /\ samplePrefix' = smpPrefix
    /\ UNCHANGED <<
           objPresent, objAged, ckpt, copyState, copyPrefix, copyDone, retired, overwriteStaged, overwriteDone,
           lwPhase, lwPrefix, mExists, mSource, mBindPhase, mAutoCkpt, mEnded, mWorkerHeld,
           csPhase, csPrefix, sessState, smpExists, smpPrefix,
           uState, fcMode, fcStagedAged,
           sweepPhase, sweepEligible, sweepRetained,
           missingReadError, discardWipedLive
       >>

SampleReadObject ==
    /\ EnableNamedAndSampler
    /\ sampleReader = "reading"
    /\ missingReadError' = (missingReadError \/ (samplePrefix \notin objPresent))
    /\ sampleReader' = "idle"
    /\ samplePrefix' = None
    /\ UNCHANGED <<
           objPresent, objAged, ckpt, copyState, copyPrefix, copyDone, retired, overwriteStaged, overwriteDone,
           lwPhase, lwPrefix, mExists, mSource, mBindPhase, mAutoCkpt, mEnded, mWorkerHeld,
           csPhase, csPrefix, sessState, smpExists, smpPrefix,
           uState, fcMode, fcStagedAged,
           sweepPhase, sweepEligible, sweepRetained,
           discardWipedLive
       >>

EndSession ==
    /\ EnableNamedAndSampler
    /\ sessState = "live"
    /\ sessState' = "ended_fresh"
    /\ UNCHANGED <<
           objPresent, objAged, ckpt, copyState, copyPrefix, copyDone, retired, overwriteStaged, overwriteDone,
           lwPhase, lwPrefix, mExists, mSource, mBindPhase, mAutoCkpt, mEnded, mWorkerHeld,
           csPhase, csPrefix, smpExists, smpPrefix, sampleReader, samplePrefix,
           uState, fcMode, fcStagedAged,
           sweepPhase, sweepEligible, sweepRetained,
           missingReadError, discardWipedLive
       >>

\* 600s pass after session ended; any in-flight `sample` started while the
\* session was live completes within that grace window.
AgeEndedSession ==
    /\ sessState = "ended_fresh"
    /\ sampleReader = "idle"
    /\ sessState' = "ended_aged"
    /\ UNCHANGED <<
           objPresent, objAged, ckpt, copyState, copyPrefix, copyDone, retired, overwriteStaged, overwriteDone,
           lwPhase, lwPrefix, mExists, mSource, mBindPhase, mAutoCkpt, mEnded, mWorkerHeld,
           csPhase, csPrefix, smpExists, smpPrefix, sampleReader, samplePrefix,
           uState, fcMode, fcStagedAged,
           sweepPhase, sweepEligible, sweepRetained,
           missingReadError, discardWipedLive
       >>

\* ---- Upload expiry and concurrent 2-caller finish_upload (ADR 0014) ----

UploadExpire ==
    /\ EnableUpload
    /\ uState = "live"
    /\ uState' = "expired"
    /\ UNCHANGED <<
           objPresent, objAged, ckpt, copyState, copyPrefix, copyDone, retired, overwriteStaged, overwriteDone,
           lwPhase, lwPrefix, mExists, mSource, mBindPhase, mAutoCkpt, mEnded, mWorkerHeld,
           csPhase, csPrefix, sessState, smpExists, smpPrefix, sampleReader, samplePrefix,
           fcMode, fcStagedAged,
           sweepPhase, sweepEligible, sweepRetained,
           missingReadError, discardWipedLive
       >>

FinishReadUpload(c) ==
    /\ EnableUpload
    /\ c \in Callers
    /\ fcMode[c] = "idle"
    /\ uState = "live"
    /\ fcMode' = [fcMode EXCEPT ![c] = "read"]
    /\ UNCHANGED <<
           objPresent, objAged, ckpt, copyState, copyPrefix, copyDone, retired, overwriteStaged, overwriteDone,
           lwPhase, lwPrefix, mExists, mSource, mBindPhase, mAutoCkpt, mEnded, mWorkerHeld,
           csPhase, csPrefix, sessState, smpExists, smpPrefix, sampleReader, samplePrefix,
           uState, fcStagedAged,
           sweepPhase, sweepEligible, sweepRetained,
           missingReadError, discardWipedLive
       >>

FinishStageCopy(c) ==
    LET dst == CallerDst(c)
    IN
    /\ EnableUpload
    /\ c \in Callers
    /\ fcMode[c] = "read"
    /\ IF PU \in objPresent THEN
          /\ objPresent' = objPresent \cup {dst}
          /\ objAged' = [objAged EXCEPT ![dst] = FALSE]
          /\ fcMode' = [fcMode EXCEPT ![c] = "staged"]
          /\ fcStagedAged' = [fcStagedAged EXCEPT ![c] = FALSE]
          /\ UNCHANGED missingReadError
       ELSE IF uState = "finished" THEN
          \* Concurrent caller already finished the upload; `upload_finished` answers 200.
          /\ fcMode' = [fcMode EXCEPT ![c] = "done_ok"]
          /\ UNCHANGED <<objPresent, objAged, fcStagedAged, missingReadError>>
       ELSE
          \* Either live upload lost its object or expired upload was swept without grace!
          /\ missingReadError' = TRUE
          /\ fcMode' = [fcMode EXCEPT ![c] = "done_404"]
          /\ UNCHANGED <<objPresent, objAged, fcStagedAged>>
    /\ UNCHANGED <<
           ckpt, copyState, copyPrefix, copyDone, retired, overwriteStaged, overwriteDone,
           lwPhase, lwPrefix, mExists, mSource, mBindPhase, mAutoCkpt, mEnded, mWorkerHeld,
           csPhase, csPrefix, sessState, smpExists, smpPrefix, sampleReader, samplePrefix,
           uState,
           sweepPhase, sweepEligible, sweepRetained,
           discardWipedLive
       >>

\* Slow copy/validation ages a staged `finish_upload` prefix past `UPLOAD_FRESH`
\* and `sweep.grace`, making it eligible for sweep before `store.finish_upload`.
AgeStagedUpload(c) ==
    LET dst == CallerDst(c)
    IN
    /\ EnableUpload
    /\ c \in Callers
    /\ fcMode[c] = "staged"
    /\ ~fcStagedAged[c]
    /\ fcStagedAged' = [fcStagedAged EXCEPT ![c] = TRUE]
    /\ objAged' = [objAged EXCEPT ![dst] = (dst \in objPresent)]
    /\ UNCHANGED <<
           objPresent, ckpt, copyState, copyPrefix, copyDone, retired, overwriteStaged, overwriteDone,
           lwPhase, lwPrefix, mExists, mSource, mBindPhase, mAutoCkpt, mEnded, mWorkerHeld,
           csPhase, csPrefix, sessState, smpExists, smpPrefix, sampleReader, samplePrefix,
           uState, fcMode,
           sweepPhase, sweepEligible, sweepRetained,
           missingReadError, discardWipedLive
       >>

FinishCommit(c) ==
    LET dst == CallerDst(c)
    IN
    /\ EnableUpload
    /\ c \in Callers
    /\ fcMode[c] = "staged"
    /\ fcStagedAged' = [fcStagedAged EXCEPT ![c] = FALSE]
    /\ IF CheckStageFresh /\ fcStagedAged[c] THEN
          \* `stage_upload` discards and returns 503 past `UPLOAD_FRESH` instead of committing.
          /\ fcMode' = [fcMode EXCEPT ![c] = "discard"]
          /\ UNCHANGED <<uState, ckpt, retired>>
       ELSE IF uState = "live" THEN
          /\ uState' = "finished"
          /\ ckpt' = [ckpt EXCEPT ![dst] = "live"]
          /\ retired' = IF RetireOnDeleteAndOverwrite
                        THEN RetirePrefix(retired, PU)
                        ELSE retired
          /\ fcMode' = [fcMode EXCEPT ![c] = "done_ok"]
       ELSE
          /\ fcMode' = [fcMode EXCEPT ![c] = "discard"]
          /\ UNCHANGED <<uState, ckpt, retired>>
    /\ UNCHANGED <<
           objPresent, objAged, copyState, copyPrefix, copyDone, overwriteStaged, overwriteDone,
           lwPhase, lwPrefix, mExists, mSource, mBindPhase, mAutoCkpt, mEnded, mWorkerHeld,
           csPhase, csPrefix, sessState, smpExists, smpPrefix, sampleReader, samplePrefix,
           sweepPhase, sweepEligible, sweepRetained,
           missingReadError, discardWipedLive
       >>

FinishDiscard(c) ==
    LET dst == CallerDst(c)
    IN
    /\ c \in Callers
    /\ fcMode[c] = "discard"
    /\ discardWipedLive' = (discardWipedLive \/ (dst \in RetainedPrefixes))
    /\ objPresent' = objPresent \ {dst}
    /\ objAged' = [objAged EXCEPT ![dst] = FALSE]
    /\ fcMode' = [fcMode EXCEPT ![c] = IF uState = "finished" THEN "done_ok" ELSE "done_404"]
    /\ UNCHANGED <<
           ckpt, copyState, copyPrefix, copyDone, retired, overwriteStaged, overwriteDone,
           lwPhase, lwPrefix, mExists, mSource, mBindPhase, mAutoCkpt, mEnded, mWorkerHeld,
           csPhase, csPrefix, sessState, smpExists, smpPrefix, sampleReader, samplePrefix,
           uState, fcStagedAged,
           sweepPhase, sweepEligible, sweepRetained,
           missingReadError
       >>

\* ---- Aging of objects and retired_prefixes past sweep.grace ----

AgeObject(p) ==
    /\ p \in objPresent
    /\ ~objAged[p]
    /\ ~InFlightOverwriteStage(p)
    /\ ~(\E c \in Callers : fcMode[c] = "staged" /\ CallerDst(c) = p)
    /\ objAged' = [objAged EXCEPT ![p] = TRUE]
    /\ UNCHANGED <<
           objPresent, ckpt, copyState, copyPrefix, copyDone, retired, overwriteStaged, overwriteDone,
           lwPhase, lwPrefix, mExists, mSource, mBindPhase, mAutoCkpt, mEnded, mWorkerHeld,
           csPhase, csPrefix, sessState, smpExists, smpPrefix, sampleReader, samplePrefix,
           uState, fcMode, fcStagedAged,
           sweepPhase, sweepEligible, sweepRetained,
           missingReadError, discardWipedLive
       >>

AgeRetiredPrefix(p) ==
    /\ p \in Prefixes
    /\ retired[p] = "fresh"
    /\ ~InFlightResolve(p)
    /\ retired' = [retired EXCEPT ![p] = "aged"]
    /\ UNCHANGED <<
           objPresent, objAged, ckpt, copyState, copyPrefix, copyDone, overwriteStaged, overwriteDone,
           lwPhase, lwPrefix, mExists, mSource, mBindPhase, mAutoCkpt, mEnded, mWorkerHeld,
           csPhase, csPrefix, sessState, smpExists, smpPrefix, sampleReader, samplePrefix,
           uState, fcMode, fcStagedAged,
           sweepPhase, sweepEligible, sweepRetained,
           missingReadError, discardWipedLive
       >>

\* ---- Multi-step sweep::round (crates/server/src/sweep.rs) ----

\* Step 1: delete ended auto_checkpoints and aged retired_prefixes, then take
\* the object `before` cutoff BEFORE reading retained rows.
SweepPreDeletes ==
    /\ sweepPhase = "idle"
    /\ mAutoCkpt' = IF mAutoCkpt /\ mEnded /\ ~mWorkerHeld THEN FALSE ELSE mAutoCkpt
    /\ retired' = [p \in Prefixes |-> IF retired[p] = "aged" THEN "none" ELSE retired[p]]
    /\ sweepEligible' = {p \in objPresent : objAged[p]}
    /\ sweepRetained' = {}
    /\ sweepPhase' = "pre_deleted"
    /\ UNCHANGED <<
           objPresent, objAged, ckpt, copyState, copyPrefix, copyDone, overwriteStaged, overwriteDone,
           lwPhase, lwPrefix, mExists, mSource, mBindPhase, mEnded, mWorkerHeld,
           csPhase, csPrefix, sessState, smpExists, smpPrefix, sampleReader, samplePrefix,
           uState, fcMode, fcStagedAged,
           missingReadError, discardWipedLive
       >>

\* Step 2: REPEATABLE READ snapshot of `select_retained_prefixes.sql`.
SweepSnapshot ==
    /\ sweepPhase = "pre_deleted"
    /\ sweepRetained' = RetainedPrefixes
    /\ sweepPhase' = "snapshotted"
    /\ UNCHANGED <<
           objPresent, objAged, ckpt, copyState, copyPrefix, copyDone, retired, overwriteStaged, overwriteDone,
           lwPhase, lwPrefix, mExists, mSource, mBindPhase, mAutoCkpt, mEnded, mWorkerHeld,
           csPhase, csPrefix, sessState, smpExists, smpPrefix, sampleReader, samplePrefix,
           uState, fcMode, fcStagedAged,
           sweepEligible,
           missingReadError, discardWipedLive
       >>

\* Step 3: delete unreferenced objects whose last_modified < before.
SweepDeleteObject(p) ==
    /\ sweepPhase = "snapshotted"
    /\ p \in objPresent
    /\ p \notin sweepRetained
    /\ (~RespectGrace \/ p \in sweepEligible)
    /\ objPresent' = objPresent \ {p}
    /\ objAged' = [objAged EXCEPT ![p] = FALSE]
    /\ UNCHANGED <<
           ckpt, copyState, copyPrefix, copyDone, retired, overwriteStaged, overwriteDone,
           lwPhase, lwPrefix, mExists, mSource, mBindPhase, mAutoCkpt, mEnded, mWorkerHeld,
           csPhase, csPrefix, sessState, smpExists, smpPrefix, sampleReader, samplePrefix,
           uState, fcMode, fcStagedAged,
           sweepPhase, sweepEligible, sweepRetained,
           missingReadError, discardWipedLive
       >>

\* Step 4: delete expired sessions (cascading samplers), expired checkpoints
\* (retiring them to retired_prefixes), and expired uploads (also retiring them
\* to retired_prefixes) AFTER object sweep.
SweepPostDeletes ==
    /\ sweepPhase = "snapshotted"
    /\ IF sessState = "ended_aged" THEN
          /\ sessState' = "deleted"
          /\ smpExists' = FALSE
          /\ smpPrefix' = None
       ELSE
          UNCHANGED <<sessState, smpExists, smpPrefix>>
    /\ LET expiredCkpts == {p \in CkptPrefixes : ckpt[p] = "expired"}
           expiredCopy == IF copyState = "expired" THEN {copyPrefix} ELSE {}
           retireUpload == IF uState = "expired" THEN {PU} ELSE {}
           toRetire == expiredCkpts \cup expiredCopy \cup retireUpload
       IN
       /\ ckpt' = [p \in CkptPrefixes |-> IF p \in expiredCkpts THEN "none" ELSE ckpt[p]]
       /\ copyState' = IF copyState = "expired" THEN "none" ELSE copyState
       /\ copyPrefix' = IF copyState = "expired" THEN None ELSE copyPrefix
       /\ retired' = [p \in Prefixes |->
              IF RetireOnExpiry /\ p \in toRetire
              THEN IF retired[p] = "none" \/ RefreshRetiredOnConflict THEN "fresh" ELSE retired[p]
              ELSE retired[p]]
    /\ uState' = IF uState = "expired" THEN "deleted" ELSE uState
    /\ sweepPhase' = "idle"
    /\ sweepEligible' = {}
    /\ sweepRetained' = {}
    /\ UNCHANGED <<
           objPresent, objAged, copyDone, overwriteStaged, overwriteDone,
           lwPhase, lwPrefix, mExists, mSource, mBindPhase, mAutoCkpt, mEnded, mWorkerHeld,
           csPhase, csPrefix, sampleReader, samplePrefix,
           fcMode, fcStagedAged,
           missingReadError, discardWipedLive
       >>

Next ==
    \/ WriteOverwritePrefix
    \/ CommitOverwrite
    \/ \E p \in CkptPrefixes : DeleteCheckpoint(p)
    \/ \E p \in CkptPrefixes : ExpireCheckpoint(p)
    \/ \E p \in NamedPrefixes : CopyWeights(p)
    \/ DeleteCopy
    \/ ExpireCopy
    \/ \E p \in CkptPrefixes : LoadWeightsResolve(p)
    \/ LoadWeightsCreateModel
    \/ ModelBindResolveSource
    \/ ModelBindReadSource
    \/ ModelRecordAutoCkpt
    \/ ModelBindFromAutoCkpt
    \/ ModelEnd
    \/ ModelReleaseWorker
    \/ \E p \in NamedPrefixes : CreateSamplerResolve(p)
    \/ CreateSamplerInsert
    \/ SampleResolve
    \/ SampleReadObject
    \/ EndSession
    \/ AgeEndedSession
    \/ UploadExpire
    \/ \E c \in Callers :
        \/ FinishReadUpload(c)
        \/ FinishStageCopy(c)
        \/ AgeStagedUpload(c)
        \/ FinishCommit(c)
        \/ FinishDiscard(c)
    \/ \E p \in Prefixes : AgeObject(p)
    \/ \E p \in Prefixes : AgeRetiredPrefix(p)
    \/ SweepPreDeletes
    \/ SweepSnapshot
    \/ \E p \in Prefixes : SweepDeleteObject(p)
    \/ SweepPostDeletes

Spec == Init /\ [][Next]_vars

\* ==================== SAFETY INVARIANTS ====================

\* Every live database reference that a user or trainer can read must have its
\* backing object present in the object store.
LiveRowsBackedByObjects ==
    /\ \A p \in CkptPrefixes : ckpt[p] = "live" => p \in objPresent
    /\ (copyState = "live") => copyPrefix \in objPresent
    /\ (mExists /\ (~mEnded \/ mWorkerHeld) /\ ~mAutoCkpt) => mSource \in objPresent
    /\ mAutoCkpt => PA \in objPresent
    /\ smpExists => smpPrefix \in objPresent
    /\ (uState = "live") => PU \in objPresent

\* No active reader, trainer Bind, or finish_upload ever sees a missing object.
ReadersNeverHitMissingObject == ~missingReadError

\* A losing concurrent finish_upload caller's `discard` never deletes a live prefix.
DiscardNeverWipesLive == ~discardWipedLive

\* At most one caller ever wins finish_upload and commits an external checkpoint.
AtMostOneUploadWinner ==
    ~(ckpt[PF1] /= "none" /\ ckpt[PF2] /= "none")

\* ==================== RECLAMATION LIVENESS ====================

\* Starting from a quiescent state where every checkpoint is expired or retired,
\* the model ended and released its trainer (still holding an auto checkpoint),
\* the session ended (still holding a sampler pinning P1), and the upload either
\* expired or finished (with PU retired on finish and loser still discarding PF2),
\* repeated sweeps must eventually reclaim every object, retired prefix, auto
\* checkpoint, and sampler.
InitReclaim ==
    /\ objPresent = {P1, P2, PA, PU, PF1, PF2}
    /\ objAged = [p \in Prefixes |-> p \in {P1, PU, PF1}]
    /\ ckpt = [p \in CkptPrefixes |-> IF p \in {P1, PF1} THEN "expired" ELSE "none"]
    /\ copyState = "expired"
    /\ copyPrefix = P1
    /\ copyDone = TRUE
    /\ uState \in {"expired", "finished"}
    /\ retired = [p \in Prefixes |->
           IF p = P2 \/ (uState = "finished" /\ p = PU) THEN "fresh" ELSE "none"]
    /\ overwriteStaged = FALSE
    /\ overwriteDone = TRUE
    /\ lwPhase = "done"
    /\ lwPrefix = None
    /\ mExists = TRUE
    /\ mSource = P1
    /\ mBindPhase = "idle"
    /\ mAutoCkpt = TRUE
    /\ mEnded = TRUE
    /\ mWorkerHeld = FALSE
    /\ csPhase = "done"
    /\ csPrefix = None
    /\ sessState = "ended_fresh"
    /\ smpExists = TRUE
    /\ smpPrefix = P1
    /\ sampleReader = "idle"
    /\ samplePrefix = None
    /\ fcMode = [c \in Callers |-> IF CallerDst(c) = PF2 THEN "discard" ELSE "done_ok"]
    /\ fcStagedAged = [c \in Callers |-> FALSE]
    /\ sweepPhase = "idle"
    /\ sweepEligible = {}
    /\ sweepRetained = {}
    /\ missingReadError = FALSE
    /\ discardWipedLive = FALSE

NextReclaim ==
    \/ AgeEndedSession
    \/ \E c \in Callers : FinishDiscard(c)
    \/ \E p \in Prefixes : AgeObject(p)
    \/ \E p \in Prefixes : AgeRetiredPrefix(p)
    \/ SweepPreDeletes
    \/ SweepSnapshot
    \/ \E p \in Prefixes : SweepDeleteObject(p)
    \/ SweepPostDeletes

FairnessReclaim ==
    /\ WF_vars(AgeEndedSession)
    /\ \A c \in Callers : WF_vars(FinishDiscard(c))
    /\ \A p \in Prefixes : WF_vars(AgeObject(p))
    /\ \A p \in Prefixes : WF_vars(AgeRetiredPrefix(p))
    /\ WF_vars(SweepPreDeletes)
    /\ WF_vars(SweepSnapshot)
    /\ \A p \in Prefixes : SF_vars(SweepDeleteObject(p))
    /\ WF_vars(SweepPostDeletes)

SpecReclaim == InitReclaim /\ [][NextReclaim]_vars /\ FairnessReclaim

AllReclaimed ==
    /\ objPresent = {}
    /\ \A p \in CkptPrefixes : ckpt[p] = "none"
    /\ copyState = "none"
    /\ \A p \in Prefixes : retired[p] = "none"
    /\ ~mAutoCkpt
    /\ ~smpExists
    /\ sessState = "deleted"
    /\ uState \in {"finished", "deleted"}

EventuallyAllReclaimed == <>[]AllReclaimed

====
