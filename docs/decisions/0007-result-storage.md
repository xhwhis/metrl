# 0007. Result storage

## Context

Results range from a few numbers to large tensors, and sampling produces many short-lived
results. Writing large tensors into Postgres bloats it; persisting every sample is wasted
I/O for a result the SDK can resubmit.

## Decision

- Small training results go in `tasks.outcome jsonb`, with no size cutoff for them.
- Other tasks' inputs are small and go in `tasks.input jsonb`; forward-backward
  bodies, optional resolved MoE R3 batch routing snapshots (`routing.bin`, retained
  with the task row alongside `input.pb`), and outputs go to the object store under
  `orgs/{org}/tasks/...`. Each generation writes its own `g{generation}/output.pb`, so a
  fenced owner's worker never overwrites the output the next owner records. Samplers with
  `routing_replay = true` write per-sequence expert routing to
  `orgs/{org}/routing/{sequence_id}.bin`, reclaimed automatically by sweeps after the
  grace period.
- Sample results stay in the receiving server's memory with a 1h TTL, at most 16384
  and 1024 per org on each server; other servers read them through it.
- Session heartbeats are kept in memory and flushed to Postgres every 30s; one for a
  session a server does not hold in memory extends it at once.
- Task results expire 1h after their outcome is recorded (`tasks.completed_at`), so a
  task that waited long is still readable for the full hour; then retrieving it or
  retrying its seq returns 400. Task ages (`created_at`, `completed_at`) and checkpoint
  expiry (`expires_at`) are anchored to each server's monotonic clock from Postgres
  scan time or CDC commit time, avoiding wall-clock skew between Postgres and servers.
- Sweeps run on one server at a time, under a Postgres advisory lock. Each database
  records a singleton `cluster` UUID and claims its object-store root with a `cluster`
  marker outside `orgs/` via conditional put; servers refuse to start if the store
  belongs to another cluster or already holds unmarked `orgs/` objects, and every sweep
  re-verifies the marker before deleting objects so two databases pointed at the same
  bucket without separate URL prefixes cannot sweep each other's files. Sweeps delete auto checkpoints of ended released
  models, expired tasks covered by the model's newest auto checkpoint or belonging to
  an ended released model, objects no row names once unchanged for a grace period (1h),
  checkpoints past `expires_at`, and ended released models past the TTL once their
  session, tasks, auto checkpoints, and checkpoints are gone.
- A request whose task or model is gone returns 400 once its UUIDv7 timestamp is older
  than the TTL, and 404 before, so a task's answer never depends on whether a sweep has
  run yet (a model's creation future stays readable as long as its row stays, such as
  while checkpoints keep it alive).

## Alternatives

- Everything in Postgres: table bloat and slow vacuum on tensor payloads.
- Everything in the object store: a write and read per sample.
- Expiry as a missing object: answers depend on sweep timing, and small results in
  `outcome jsonb` would never expire.
- Tombstones for deleted tasks: rows that only grow, when the request id already says
  when it was issued.

## Consequences

Postgres stays small, and the view stops growing once tasks are deleted. A task's input
stays as long as its row, so a retry is compared byte for byte until its result
expires. Sample results are lost when their server dies, so the SDK gets
410 and resubmits (0003).
