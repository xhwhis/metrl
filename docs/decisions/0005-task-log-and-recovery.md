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
  every waiting task fails with 400
  "missing seq_id N", and so does each task that arrives behind the same gap later.
  The missing seq itself is never skipped: when it arrives it runs, and the log moves
  past the failed tasks after it.
- A failed task is a no-op: `applied` advances and replay skips it.
- Ownership changes reset the scheduler: the new owner starts from the `applied`
  recorded in Postgres and rescans the log, so it never trusts another generation's
  in-memory state. It dispatches nothing until its view holds every commit made
  before the takeover, so a task the previous owner failed is never run.
- The worker keeps the last task's response from the moment the engine returns, and
  never abandons an engine call: a timed-out or repeated call waits for the model and
  gets that response. A transient object store failure returns `UNAVAILABLE`: on the
  input it keeps nothing, and on the output a repeated call writes it again. A
  missing or forbidden object fails the task instead, so it cannot block the model.
  A forward-backward pass whose output is refused keeps its outcome, because its
  gradients are pending and replay must apply them too; its result reads as a failed
  task, since the output is missing.
- The model's trainer state stays on the worker recorded in `models.worker_id`, and a
  new owner binds the same worker. A model moves to another worker only once that
  worker is no longer registered. Binding a worker that is not the recorded one sets
  `rebuild`: it drops any state it still holds for the model, which may have fallen
  behind the log or run ahead of it, and starts as a new trainer would. A state it
  already built from the same source, with no task run since, is kept: the owner
  repeats a rebuild that outlasts its call timeout, and rebuilding again would only
  time out again.
- An owner binds before it resolves a task's checkpoint or checks storage. When the
  trainer reports that it ran the seq for an earlier generation, the owner records the
  response it kept, even if the checkpoint or the storage changed since.
- Recovery binds another worker with the newest auto checkpoint, or the model's source
  or seed before the first, and replays every applied task after it in seq order. Saves
  and failed tasks are skipped; a replayed forward-backward writes no output, and
  replay never rewrites `tasks.outcome`, so results users already have stay as they
  are. `Bind` reports the last seq the worker's state reflects, so a replay cut short
  resumes where it stopped. A replayed task that fails leaves the state where it was and
  fails the task being dispatched with a server error. Recovery is semantically
  equivalent, not bit-exact; the mock engine is bit-exact.
- Binding reads the newest auto checkpoint from Postgres each time rather than the one
  the owner last recorded: a recording whose answer was lost may have committed, and
  sweeps delete the tasks the newest one covers once their results expire. A seq at or
  below `applied` whose task was deleted is never appended again; its retry gets 400.
- Auto checkpoints every 20 optimizer steps; keep the latest 2. A checkpoint is the
  trainer's weights and optimizer state, without gradients pending a step. The owner
  takes one after the step's outcome commits and before the next task runs, through a
  `Checkpoint` call outside the log, and records it in `auto_checkpoints`, fenced by
  generation. A save that fails is tried again after the next step. Workers do
  not save on SIGTERM: a save at shutdown would race the process's exit, and replay
  from the last interval checkpoint covers a worker that leaves for any reason.

## Alternatives

- Server-assigned sequence numbers: break SDK retries and idempotency.
- Snapshot after every step: too much I/O for large weights.

## Consequences

Replay time is bounded by the checkpoint interval. A task and its input stay until its
result expired and the newest auto checkpoint covers it, so a model that never reaches
an auto checkpoint keeps its whole log.
