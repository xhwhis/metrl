# 0007. Result storage

## Context

Results range from a few numbers to large tensors, and sampling produces many short-lived
results. Writing large tensors into Postgres bloats it; persisting every sample is wasted
I/O for a result the SDK can resubmit.

## Decision

- Small training results go in `tasks.outcome jsonb`, with no size cutoff for them.
- Task inputs and fwd/bwd outputs go to the object store under `orgs/{org}/tasks/...`.
  Each generation writes its own `g{generation}/output.pb`, so a fenced owner's
  worker never overwrites the output the next owner records.
- Sample results stay in the receiving server's memory with a 1h TTL, at most 16384
  and 1024 per org on each server; other servers read them through it.
- Session heartbeats are kept in memory and flushed to Postgres every 30s; one for a
  session a server does not hold in memory extends it at once.
- Task results expire 1h after their outcome is recorded (`tasks.completed_at`), so a
  task that waited long is still readable for the full hour; then retrieving it or
  retrying its seq returns 400.
- Sweeps run on one server at a time, under a Postgres advisory lock. They delete
  expired tasks that the model's newest auto checkpoint covers, objects no row names
  once unchanged for a grace period (1h), and checkpoints past `expires_at`.
- A request whose task is gone returns 400 once its UUIDv7 timestamp is older than the
  TTL, and 404 before, so an answer never depends on whether a sweep has run yet.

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
