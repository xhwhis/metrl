# 0004. Leases and fencing

## Context

Each model's task log must be executed by exactly one server at a time, but servers
crash, pause, and lose network. A server that believes it still owns a model must not
corrupt state after another server takes over.

## Decision

- A model has one owner server, held by a 10s lease in Postgres, renewed every 3s and
  timed by Postgres `now()`. Each renewal is one statement that extends the server's
  leases and takes over the models handed to it and the free or expired ones it ranks
  first for.
- Placement is rendezvous hashing of the model id over the live rows in `servers`,
  computed in that statement, so every server ranks against the same table. A free or
  expired lease ranks the servers other than its last owner, which released it or
  stopped renewing it, except that the last owner counts when it is the server
  renewing: it is running, so a sole server takes its models back at once, and one
  whose renewal stalled takes back those it ranks first for, unless the runner-up
  renews first and hands them back. One free for longer than a TTL goes to any server,
  since a server that crashed keeps a live row for up to 30s.
- An owner hands a model that ranks another live server first by naming it in
  `models.handoff_to`, and runs the model until that server's renewal takes the lease.
  A target that never renews, being dead or stale, leaves the model where it is.
- A server releases its leases on shutdown, so its models move at the next renewal.
- A server that has not sent a renewal for 7s stops its model actors. A renewal sent
  before then gives up after 2s, so it lands before the lease it extends lapses.
- Taking over—or renewing after this server fenced itself, even before its lease
  lapsed—increments `models.generation` and resets `models.worker_epoch` to 0.
  Within one generation, each `Bind` increments `worker_epoch`, which `record_worker`
  writes monotonically (`worker_epoch <= $5`).
- Binds, executes, checkpoints, and commits carry the generation (and trainer RPCs carry
  `worker_epoch`); workers reject any older `(generation, worker_epoch)` and Postgres
  rejects any older generation. Workers report held `(model_id, generation, worker_epoch)`
  on registration so Postgres identifies orphaned trainer state whose model ended, moved
  to a newer generation, or moved to a newer binding epoch within the same generation
  without ever wiping an in-flight unrecorded `Bind`. A commit locks the model row with
  `FOR NO KEY UPDATE`, so it serializes with takeovers but not with task inserts.
- A worker keeps each model's last task response. When a new owner repeats that seq,
  the worker returns the response instead of running the task again.
- A model ends with its session. Its owner stops starting tasks for it, lets any `Bind`
  in flight record its trainer, then, fenced by generation, marks it ended and fails its
  pending tasks under a row lock that task inserts wait on, has the trainer that lock
  read drop its state, and clears `worker_id` if it still names that trainer. Commits
  are rejected once the model is marked. Renewals take an ended model only until
  `worker_id` is clear, so a crash midway leaves the rest to the next owner, and a
  trainer recorded late is released at the next renewal.

## Alternatives

- Ranking by each server's view of `servers`: views lag differently, and a crashed
  server's row stays live long after its leases lapse, so owners would hand it models
  it never takes.
- Releasing a lease to hand a model over: the model has no owner until the target
  renews, or for a whole TTL when the target is gone.
- Worker-held leases: ownership belongs to the task log, which servers manage.
- etcd or a consensus library for leader election: a second coordination plane (0002).
- Lease time alone without fencing: a paused owner can still write after expiry.

## Consequences

Failover takes up to one lease period after a crash and one renewal after a shutdown;
a join moves only the models that rank the new server first, within two renewals. Every
write path must carry and check the generation, and work rejected for an old generation
is dropped silently. A commit that Postgres received before the fence can still land
after it; the worker's kept response makes the new owner's repeat of that seq harmless.
A handoff is a takeover like any other, so it relies on the same fencing.
