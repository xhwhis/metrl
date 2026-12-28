# 0005. Task log and recovery

## Context

Training is a sequence of stateful steps on one model. After a crash the new owner must
continue without losing or repeating steps, and SDK retries must not double-apply.

## Decision

- The task sequence is the SDK `seq_id`. Tasks are inserted with
  `ON CONFLICT (model_id, seq) DO NOTHING`; a retry returns the existing `request_id`,
  and a retry whose input differs gets 400. Forward-backward inputs compare as
  re-encoded protobufs with sorted maps.
- Only `seq == applied + 1` is dispatched, so a model runs one task at a time.
- A gap is timed from when the earliest task behind the missing `applied + 1` entered
  the log (`tasks.created_at`), so a takeover does not restart it. After 10 minutes
  the owner inserts a failed placeholder task for the missing seq ("seq N was never
  received") and advances `applied` to it in one statement, fenced by generation, so
  waiting tasks run in order. If the missing seq entered Postgres first, the insert
  does nothing and the owner waits for CDC and runs it instead. A submission of that
  seq after the owner skipped it answers 400.
- A failed task is a no-op: `applied` advances and replay skips it.
- The task row holds the result; `task_attempts` holds the execution history, one row
  each time an owner sent the task to a trainer, with its generation, worker, times,
  and answer. Owners only write it and nothing reads it but the operator command, so a
  failed write is logged and the task runs on. The owner records an attempt while the
  trainer runs it, since recording first added about 3ms to every task. Replays record
  no attempts.
- Ownership changes reset the scheduler: the new owner starts from the `applied`
  recorded in Postgres and rescans the log, so it never trusts another generation's
  in-memory state. It dispatches nothing until its view holds every commit made
  before the takeover, so it counts applied steps accurately and sees tasks that
  arrived right before takeover before timing any gap.
- The worker keeps the last task's response from the moment the engine returns, and
  never abandons an engine call: a timed-out or repeated call waits for the model and
  gets that response. A transient object store failure returns `UNAVAILABLE`: on the
  input it keeps nothing, and on the output a repeated call writes the remaining files
  while inside `UPLOAD_FRESH` (`MIN_GRACE / 4 = 150s`), or restarts from the first file
  once earlier files age past `UPLOAD_FRESH` so a sweep cannot delete part of a prefix
  before its database row commits. A stale kept-response repeat past `UPLOAD_FRESH`
  refreshes its objects before returning (re-reading saves from the engine, or rewriting
  the kept forward-backward output), and the owner refreshes outputs rather than
  committing a task row past `UPLOAD_FRESH`. Because `flush()` restarts from the first
  file once an upload pass reaches `UPLOAD_FRESH`, a single save pass must finish within
  150s (larger checkpoints require raising `sweep.grace` and `UPLOAD_FRESH`). Pooled
  Postgres connections enforce a 30s server-side `statement_timeout` (while dedicated
  sweep connections raise it to 300s), so a query cancelled on the client cannot linger
  in Postgres past `sweep.grace` and commit a row naming swept objects. A missing or
  forbidden object fails the
  task instead, so it cannot block the model. A forward-backward pass whose output is
  refused keeps its outcome, because its gradients are pending and replay must apply
  them too; its result reads as a failed task, since the output is missing.
- The model's trainer state stays on the worker recorded in `models.worker_id`, and a
  new owner binds the same worker. A model moves to another worker only once that
  worker is no longer registered. Binding a worker that is not the recorded one sets
  `rebuild`: it drops any state it still holds for the model, which may have fallen
  behind the log or run ahead of it, and starts as a new trainer would. A state it
  already built from the same source, with no task run since, is kept: the owner
  repeats a rebuild that outlasts its call timeout, and rebuilding again would only
  time out again.
- An owner binds before it checks storage. When the trainer reports that it ran the
  seq for an earlier generation, the owner records the response it kept, even if the
  storage changed since.
- Recovery binds another worker with the newest auto checkpoint, or the model's source
  or seed before the first, and replays every applied task after it in seq order. Saves
  and failed tasks are skipped; a replayed forward-backward writes no output, and
  replay never rewrites `tasks.outcome`, so results users already have stay as they
  are. `Bind` reports the last seq the worker's state reflects, so a replay cut short
  resumes where it stopped. A replayed task that fails, or a task that fails a worker
  check after the engine ran it (such as a non-finite metric or mismatched outputs),
  drops the trainer's state so the next task's Bind rebuilds from the log instead of
  diverging. When a forward-backward task consumes MoE R3 provenance spans, the worker
  persists its resolved batch routing snapshot (`routing.bin`) beside `input.pb` so
  crash replay reproduces the same expert routing even after ephemeral per-sequence
  routing objects expire. Recovery is semantically equivalent, not bit-exact; the mock
  engine is bit-exact.
- Binding reads the newest auto checkpoint from Postgres each time rather than the one
  the owner last recorded: a recording whose answer was lost may have committed, and
  sweeps delete the tasks the newest one covers once their results expire. A seq at or
  below `applied` whose task was deleted is never appended again; its retry gets 400.
- Auto checkpoints every 20 optimizer steps; keep the latest 2. A checkpoint is the
  trainer's weights and optimizer state, without gradients pending a step. After the
  step's outcome commits and before the next task runs, the owner takes an in-memory
  snapshot on the worker (`StageCheckpoint`, outside the log) when no background auto
  checkpoint is already in flight, then runs encoding, object-store upload
  (`FlushCheckpoint`), and database recording (`auto_checkpoints`, fenced by generation)
  asynchronously on the actor while subsequent tasks execute. Workers store the staged
  snapshot in an independent per-model slot outside the execution lock (cancelling it on
  rebuild, release, or newer-generation bind), and the owner retries transient call
  failures (including a slow upload that outlasts `worker_rpc_timeout`) and database
  errors while the trainer stays registered so a slow upload writes any remaining files
  and records without repeating engine work. If upload retries age past `UPLOAD_FRESH`,
  the worker restarts from the first file; if database retries for
  `record_auto_checkpoint` age past `UPLOAD_FRESH`, the owner gives up on that auto
  checkpoint rather than committing a prefix a sweep may have deleted. A non-retryable
  failure is tried again after the next step. If replay ever finds tasks after `at`
  already swept once the view has caught up, it checks Postgres and rebinds from the
  newer auto checkpoint. Workers do not save on SIGTERM: a save at shutdown would race
  the process's exit, and replay from the last interval checkpoint covers a worker that
  leaves for any reason.

## Alternatives

- Server-assigned sequence numbers: break SDK retries and idempotency.
- Snapshot after every step: too much I/O for large weights.

## Consequences

Replay time is bounded by the checkpoint interval. A live model's task and its input
stay until its result expired and the newest auto checkpoint covers it, so a live model
that never reaches an auto checkpoint keeps its whole log; once a model ends and its
trainer drops its state, sweeps delete its auto checkpoints and its expired tasks.
