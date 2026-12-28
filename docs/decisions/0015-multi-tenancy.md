# 0015. Multi-tenancy and admission

## Context

Several orgs share servers and workers. One org must never see another's data, and one
org's load must not starve the others.

## Decision

- The org is the isolation boundary: `org_id` on every tenant row and query, tenant
  object keys under `orgs/{org_id}/` (beside the root `cluster` marker), and 404 for
  cross-org access. A request id of another org
  answers as an unknown one: 404, or 400 once its UUIDv7 is older than the result TTL,
  so the answer reveals neither that the request exists nor whether a sweep ran. Org
  ids match `[A-Za-z0-9_-]+`, so no id reaches outside its key prefix. Shared cluster
  rows (`workers`, `servers`, `cluster`) have no `org_id`. The change stream and its scan bring
  every org's key hashes, quotas, tasks, and checkpoints to every view; lease renewal
  and release update every org's models a server owns or takes; sweeps read and
  delete every org's expired rows and unnamed objects; and operator commands
  (`metrl-server key`, `task`) read across orgs. No tenant reaches any of them. Keys
  built from a row embed its org, so a sweep never keeps one org's object for
  another's row.
- An API key belongs to an org, which is all it identifies; Metrl has no users or
  roles. `metrl-server key create|list|revoke` manages keys, Postgres stores their
  sha256 hashes, and servers cache them through CDC, so a revoked key is refused once
  its deletion reaches each view.
- Requests are accepted, then queued. Limits: 413 above 256 MiB for `forward_backward`
  (both compressed and decompressed, with at most 4 concurrent zstd decompressions),
  32 MiB for `asample`, and 2 MiB elsewhere, checked after the API key.
- Quotas are per org in `orgs`, published so every server applies them: `max_models`
  with a live session, `max_pending_per_model`, and `max_sampling_inflight`, which each
  live server enforces for its share. Fixed per-org caps also bound live sessions
  (1024), sampling sessions (1024), and unfinished external uploads (16). Creations of
  sessions, sampling sessions, models, and uploads serialize per org and kind under a
  transaction advisory lock so concurrent calls cannot bypass their limit together.
  Over a quota a request fails early with 429, as Tinker does (tinker-cookbook #55). A
  training request answers 408 `paused_capacity`
  only while no registered worker trains its base revision; `paused_rate_limit` is
  never sent.
- Storage is limited per org, over the bytes all of its live checkpoints hold (named
  and unnamed alike, excluding auto checkpoints). A save that runs while the org's
  other live checkpoints hold at least the limit fails as a user error instead of
  answering 429: the SDK retries a 429 for 5 minutes and then drops the save's seq,
  leaving every later task of the model blocked for the 10-minute gap timeout. A
  `save_weights` with `overwrite` excludes the existing checkpoint of that model, kind,
  and name so an org at its limit can replace it without creating new ones. Unnamed
  sampler saves default to and cap `ttl_seconds` at 24h (inflight saves refuse
  `ttl_seconds`), and count in both the limit and reported storage usage until they
  expire.
  A model's pending limit never rejects the seq it runs next, since every waiting task
  may sit behind it; when a sweep deleted its predecessor, the model's `applied`
  decides. `/client/config` turns off `parallel_fwdbwd_chunks`: the SDK would
  otherwise send a split call's first chunk last, and a pending limit's worth of later
  chunks would leave it rejected for good.
- Workers are shared. Each worker lets at most `max_engine_calls` calls into the engine
  and hands each freed place to the next waiting org by smooth weighted round robin
  over `orgs.weight`. Every server sends calls to every worker, so only the worker sees
  all the calls that compete for its engine.

## Alternatives

- Keys in config files: no revocation without restarts.
- Users and roles on keys: nothing in the Tinker API distinguishes the callers of one
  org, so they would gate nothing.
- Projects as the boundary: in Tinker a project is a grouping inside an org.
- 404 for every request id of another org: an old one would then answer unlike an
  unknown old id, which gets 400, and the status would reveal that it exists.
- Dedicated workers per org by default: loses shared bases; can come later with labels.
- Queueing a request over its quota with 408 `paused_rate_limit`: Tinker fails early,
  and the SDK retries a 429 on its own.
- Fair ordering in the server's scheduler: a server sees only its own calls to a worker
  that every server shares, so orgs on different servers would still compete in
  arrival order.
- No limit on engine calls: the engine's compute thread runs calls in arrival order,
  so every call would get there before any order is applied.
- A storage limit checked when the save commits: exact, but the files are written
  first and discarded; checked before the save runs, the limit is soft by the saves
  that run at once.

## Consequences

Every tenant query and key builder must take `org_id`. Fairness lives in the worker's
gate, so the weight travels with every call from server to worker.
