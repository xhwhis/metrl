# Protocol Specs

TLA+ models for Metrl's cross-process distributed protocols in
[ADR 0003](../decisions/0003-multi-server-topology.md),
[ADR 0004](../decisions/0004-leases-and-fencing.md),
[ADR 0005](../decisions/0005-task-log-and-recovery.md),
[ADR 0008](../decisions/0008-checkpoints.md), and
[ADR 0014](../decisions/0014-sampler-weights.md), checked with
[`everystate`](https://github.com/mattzcarey/everystate) (standard TLA+, so Java TLC also
runs them).

## Running

```sh
just specs
```

`just specs` is optional and stays outside `just check` and CI. A full run takes about
a minute on a multi-core machine.

## Models

| Spec | ADR | Code modeled | Bounds | Properties |
| --- | --- | --- | --- | --- |
| `LeaseOwnership.tla` (`LeaseOwnership.cfg`) | 0004 | `crates/meta/sql/{renew,release}_leases.sql`, `crates/server/src/model/lease.rs`, `crates/server/src/peer.rs` | 3 servers, `MaxGen = 3`, `<= 2` delayed in-flight renewals/writes | Single active owner per generation, no reused stopped generation, no stale write after restart |
| `LeaseOwnership.tla` (`LeaseOwnershipStaleTop.cfg`, `LeaseOwnershipJoinTop.cfg`) | 0004 | Same | 3 servers, `MaxGen = 3` | Liveness: healthy server takes over when top-ranked server is dead or has a stale CDC view; healthy top-ranked server receives handoff |
| `FencingAndEnd.tla` (`FencingAndEnd.cfg`) | 0004 | `crates/meta/sql/{renew_leases,insert_task,finish_session,record_worker,complete_task,lock_model_to_end,end_model,record_released,select_stale_held_models}.sql`, `crates/server/src/model/{lease,actor,dispatch,end}.rs`, `crates/worker/src/training/{runner,slots}.rs` | 2 servers, 2 workers, `MaxGen = 2`, `MaxEpoch = 2`, `MaxSeq = 1`, `<= 2` in-flight orphaned RPCs/SQLs/async `release_stale` calls | No pending tasks after end, `applied` matches committed tasks, `ReleaseRequest` (no generation) never wipes a live model, async `release_stale` never wipes a fresh `Bind` (even after rejected `Bind` restores an earlier unrecorded trainer), monotonic end and outcomes |
| `FencingAndEnd.tla` (`FencingAndEndLiveness.cfg`, `FencingAndEndSameGenSwitch.cfg`) | 0004 | Same | 2 servers, 2 workers, `MaxGen = 2`, `MaxSeq = 1` | Liveness: once the session ends, `ended_at` is set, `worker_id` clears, no pending tasks remain, and every worker drops the model; when one generation switches from `w1` to `w2`, `w2` is not wiped while unrecorded and `w1` drops its orphaned state without bumping generation or ending the model |
| `RecoveryAndSweep.tla` (`RecoveryAndSweep.cfg`, `RecoveryAndSweepUpload.cfg`, `RecoveryAndSweepTaskUpload.cfg`, `RecoveryAndSweepTrim.cfg`, `RecoveryAndSweepNoop.cfg`) | 0005 | `crates/server/src/model/{actor,checkpoint,dispatch}.rs`, `crates/worker/src/training/{checkpoint,runner,slots}.rs`, `crates/meta/sql/{record_worker,record_auto_checkpoint,delete_expired_tasks,select_retained_prefixes}.sql`, `crates/server/src/sweep.rs` | 2 servers, 2 workers, `MaxGen = 2`, `MaxEpoch = 2`; two-phase async auto checkpoints (`StageCheckpoint` + concurrent background `FlushCheckpoint`/`RecordAutoCkpt` overlapping later tasks), 2 steps with worker partition, 2 steps with split 2-file auto-ckpt upload + aging, 2 tasks (`StepSave`) with split 2-file task upload + commit & cross-gen `Sent::Kept` aging, or 3 steps (`AllSteps` / `StepNoopStep`) exercising 3rd-checkpoint trim and skipped replay | Engine history equals canonical committed log on every commit and auto checkpoint (even while later tasks advance worker state during background flush), kept response never missing, replay never stuck on a swept task, no outcome overwrite, auto checkpoints and committed save task outputs backed by both files even across object-store/DB outages past `sweep.grace` |
| `GapAndFailMissing.tla` (`GapAndFailMissing.cfg`, `GapAndFailMissingLive.cfg`) | 0005 | `crates/meta/sql/{insert_task,fail_missing_task,complete_task,delete_expired_tasks}.sql`, `crates/scheduler/src/model/schedule.rs`, `crates/server/src/model/dispatch.rs`, `crates/meta/src/view.rs` | 2 servers, `MaxGen = 2`, `MaxSeq = 3` (safety); 1 server, `MaxSeq = 2` (liveness) | Applied seqs are settled, missing placeholders never overwrite real tasks, current owner never dispatches an absent task; liveness: `applied` advances past a gap whether or not the missing seq arrives late |
| `CheckpointRetention.tla` (`CheckpointRetention.cfg`, `CheckpointRetentionUpload.cfg`, `CheckpointRetentionLiveness.cfg`) | 0008, 0014 | `crates/server/src/{sweep,training,external}.rs`, `crates/server/src/model/dispatch.rs`, `crates/server/src/sampling/service.rs`, `crates/meta/sql/{select_retained_prefixes,delete_retired_prefixes,delete_ended_auto_checkpoints,delete_expired_checkpoints,delete_expired_sessions,delete_expired_uploads,delete_named_checkpoint,copy_checkpoint,complete_save,record_auto_checkpoint,finish_upload}.sql` | 6 prefixes covering all 6 `select_retained_prefixes.sql` arms, zero-copy `copy_weights` shared-prefix clone (`FOR KEY SHARE OF c`) with independent delete/expiry and `retired_prefixes` conflict refresh, two-phase `load_weights`, two-phase `Bind` from `source_prefix` racing first `record_auto_checkpoint`, two-phase `create_checkpoint_sampler`, `sample` reader, overwrite/delete/expire, 2-caller `finish_upload` with `UPLOAD_FRESH` staging aging, 4-phase `sweep::round` | Every live checkpoint (including zero-copy clones), model `source_prefix`, auto checkpoint, sampler, and live upload stays backed by objects; no reader, Bind, or `finish_upload` hits a missing object; losing `finish_upload` `discard` never wipes a live prefix; at most one upload winner; liveness: all unreferenced objects and rows are eventually reclaimed |
| `SamplingFutures.tla` (`SamplingFutures.cfg`, `SamplingFuturesProbe.cfg`, `SamplingFuturesPause.cfg`, `SamplingFuturesPauseProbe.cfg`, `SamplingFuturesLiveness.cfg`, `SamplingFuturesFlapLiveness.cfg`, `SamplingFuturesPauseLiveness.cfg`, `SamplingFuturesDropLiveness.cfg`, `SamplingFuturesEvict.cfg`) | 0003 | `crates/server/src/sampling/{futures,service,held,peer}.rs`, `crates/server/src/peer.rs` | 3 servers (rank `1 > 2 > 3`, tags `3, 2, 1`), RF 3 (`StartedReplicas = 2`), up to 2 crashes (`f = 2`), server pause/resume with stale in-memory state (`MaxPause = 1`), bounded `A -> B -> A` flaps (`MaxFlaps = 1..2`), `MaxEpoch = 1..2`, `MaxSeq = 1..2`, transient `NotifySample` drops, async remote holder probe with 2 samples (with and without pause/resume), `observe()` expiry backup drops, and unread queue eviction (`MaxEvents = 1`) | Monotonic owner-tagged cursors across flaps, pauses/resumes, and `MAX_EPOCH` saturation (including smaller-tag failover), live holders never false-failed by async probes (including post-resume admissions), no spurious `Failed` after acked `Finished`, no zombie `in_flight` after `DropSamples` on live peers; liveness: every sample whose `Started` replication completed eventually delivers `Finished` or `Failed` across up to 2 simultaneous server kills, pause/resume cycles (preserving unread remote queue events on higher-ranked rejoin), routing flaps, transient `NotifySample` drops, and unread queue eviction |

## Assumptions and known boundaries

- Single model per run, finite generation, binding-epoch, and sequence bounds, and
  Postgres statements modeled at their actual transaction and row-lock boundaries.
- **Upload freshness vs `sweep.grace`**: `RecoveryAndSweepUpload.cfg`,
  `RecoveryAndSweepTaskUpload.cfg`, and `CheckpointRetentionUpload.cfg` model clock
  progression past `UPLOAD_FRESH` (`MIN_GRACE / 4 = 150s`) as a single aging step that
  makes unreferenced files eligible for sweep while setting the worker/server freshness
  flags; actual safety relies on monotonic elapsed checks (`2 * UPLOAD_FRESH + 5s +
  worker_rpc_timeout + 5s client timeout + 30s statement_timeout`, which is 370s at the
  default 30s `worker_rpc_timeout`; `load_server` requires `worker_rpc_timeout + 340s <
  sweep.grace`, and
  for `finish_upload` staging `UPLOAD_FRESH + 5s pool wait + 30s statement_timeout =
  185s < 600s`) with `sweep.rs` taking its `before` cutoff before reading retained rows.
- **Two-phase operations vs `sweep.grace`**: `CheckpointRetention.tla` assumes a single
  HTTP request or trainer `Bind` between Phase 1 (`checkpoint::by_path` /
  `latest_auto_checkpoint` / `select_upload` / `select_sampler`) and Phase 2 (row insert
  or object read) completes within `sweep.grace` (`600s` minimum), so a freshly retired
  prefix or newly ended session cannot age out past `600s` before the in-flight operation
  finishes.
- **Same-generation trainer switches share `g{generation}` object prefixes**: object keys
  in `crates/object/src/keys.rs` include `generation` (`g{generation}`) but not
  `worker_epoch`. Within one generation, if an old trainer loses registration while a
  detached task upload is still writing to the object store and the owner switches to a
  second trainer for the same seq, both trainers target the same prefix (which can mix
  files only if engine serialization is non-deterministic across workers).
  `RecoveryAndSweepUpload.cfg` and `RecoveryAndSweepTaskUpload.cfg` set
  `AllowPartition = FALSE`.
- **Sampling `retrieve_futures` bounds**: `SamplingFutures.tla` checks `f = 2`
  simultaneous crash survival (`SamplingFuturesLiveness.cfg`, and with `MaxFlaps = 1`
  in `SamplingFuturesFlapLiveness.cfg`), server pause/resume with stale in-memory state
  (`SamplingFuturesPause.cfg`, `SamplingFuturesPauseProbe.cfg`,
  `SamplingFuturesPauseLiveness.cfg`), transient
  `NotifySample` drop recovery (`SamplingFuturesDropLiveness.cfg`), and unread queue
  eviction (`SamplingFuturesEvict.cfg`) separately, because dropping a `Started` replica
  below RF 3 reduces fault tolerance below `f = 2`. Safety configs bound non-home flaps
  (`MaxFlaps = 2`) so repeated unacked re-delivery across flaps cannot exhaust the small
  modeled `MaxPrevCursor` ceiling (in code, `i64::MAX` leaves 2^48 increments after
  `MAX_EPOCH`). Liveness configs keep `EnableObserveExpire = FALSE`, because a sample
  that genuinely expires past `SAMPLE_TTL` is intentionally unrecoverable if home
  crashes before delivery. A peer that was paused or suffered a transient `DropSamples`
  RPC error (logged and ignored after `COORD_TIMEOUT`) misses that cleanup until its
  stale entries expire past `SAMPLE_TTL` (or `probe_holders` clears stale `in_flight`
  entries on home). While the acking home and peers that already hold a queue for the
  target record `completed` to suppress re-delivery, redelivery can still occur before
  `SAMPLE_TTL` if a newly joined server or a live peer that had no queue for the target
  becomes home, or if `completed` FIFO-evicts the id after 16K newer completions; in
  the spec, `NoZombieInFlightAfterCleanup` excludes servers in `sMissedDrop[r]` and
  `NoSpuriousFailAfterFinished` requires `sMissedDrop[r] = {}`. Under a routing flap
  where a non-home peer hydrated a pending sample whose `Started` RPC to it had dropped,
  `observe()` clears only the holder's `acked_backups`; the non-home peer clears its
  hydrated entry via `DropSamples`, `probe_holders`, or `SAMPLE_TTL`.

## Negative checks

Each spec exposes boolean constants to confirm the invariants fail when a guard is
removed:

- `LeaseOwnership.tla`: `CheckFenceFlag = FALSE` violates `NoReusedStoppedGen`;
  `UseFreeLong = FALSE` violates `EventuallyHealthyOwner`.
- `FencingAndEnd.tla`: `CheckEndedOnCommit = FALSE` violates `MonotonicEndAndOutcomes`;
  `CheckWorkerEpoch = FALSE` violates `EventuallySameGenReclaimed`;
  `CheckReleaseStaleGuard = FALSE` violates `CleanupNeverWipesFreshBind`;
  `DropStaleCleanup = TRUE` violates `EventuallyCleanForever`.
- `RecoveryAndSweep.tla`: `CheckKept = FALSE` violates `KeptResponseAlwaysPresent`;
  `CheckRebuild = FALSE` violates `StateEquivalenceAtCommit`; `RespectGrace = FALSE` or
  `RefreshStaleUpload = FALSE` violates `AutoCkptsBackedByObjects` and
  `CommittedTaskOutputsBackedByObjects`.
- `GapAndFailMissing.tla`: `CheckAppliedOnRetry = FALSE` violates
  `EventuallyAdvancesPastGap`.
- `CheckpointRetention.tla`: `RetireOnDeleteAndOverwrite = FALSE`,
  `RetireOnExpiry = FALSE`, `RefreshRetiredOnConflict = FALSE`,
  `CheckStageFresh = FALSE`, `RetainSourceWithoutAutoCkpt = FALSE`, or
  `RespectGrace = FALSE` violates `LiveRowsBackedByObjects` or
  `ReadersNeverHitMissingObject`; `RetireSourceOnFirstAutoCkpt = FALSE` violates
  `ReadersNeverHitMissingObject`.
- `SamplingFutures.tla`: `CheckMarkUnhydratedOnEmptyTimeout = FALSE` violates
  `EventuallyTerminalDelivery` (`SamplingFuturesDropLiveness.cfg`,
  `SamplingFuturesPauseLiveness.cfg`); `JoinStartedBeforeTerminal = FALSE` violates
  `NoZombieInFlightAfterCleanup` (`SamplingFutures.cfg`, `SamplingFuturesPause.cfg`);
  `KeepBackupsUntilAckOrExpire = FALSE` violates `EventuallyTerminalDelivery`
  (`SamplingFuturesLiveness.cfg`, `SamplingFuturesFlapLiveness.cfg`,
  `SamplingFuturesPauseLiveness.cfg`); `CheckPreProbeSnapshot = FALSE` violates
  `NoFalseFailureForLiveHolder` (`SamplingFuturesProbe.cfg`,
  `SamplingFuturesPauseProbe.cfg`); `CheckCursorSaturation = FALSE` violates
  `CursorStrictlyMonotonic` (`SamplingFuturesProbe.cfg`, `SamplingFuturesPause.cfg`);
  `CheckEvictUnmarksCompleted = FALSE` violates `EventuallyTerminalDelivery`
  (`SamplingFuturesEvict.cfg`); `CheckHydrateListsUnreadEvents = FALSE` violates
  `EventuallyTerminalDelivery` (`SamplingFuturesPauseLiveness.cfg`);
  `CheckDropClearsUnreadEvents = FALSE` violates `NoSpuriousFailAfterFinished`
  (`SamplingFuturesPause.cfg`).
