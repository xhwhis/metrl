# 0015. Multi-tenancy and admission

## Context

Several orgs share servers and workers. One org must never see another's data, and one
org's load must not starve the others.

## Decision

- The org is the isolation boundary: `org_id` on every tenant row and query, object keys
  under `orgs/{org_id}/`, and 404 for cross-org access. A request id of another org
  answers as an unknown one: 404, or 400 once its UUIDv7 is older than the result TTL,
  so the answer reveals neither that the request exists nor whether a sweep ran. Org
  ids match `[A-Za-z0-9_-]+`, so no id reaches outside its key prefix. Shared cluster
  rows (`workers`) have no `org_id`; the CDC scan reads every org's key hashes to
  authenticate requests, and sweeps read and delete every org's expired rows and
  unnamed objects. Keys built from a row embed its org, so a sweep never keeps one
  org's object for another's row.
- API keys are static and belong to an owner in an org; Postgres stores their sha256
  hashes, and servers cache them through CDC.
- Requests are accepted, then queued. Limits: 413 above 256 MiB for `forward_backward`
  and 2 MiB elsewhere, checked after the API key; 429 on model, pending, or sampling
  quotas; 408 `paused_capacity` or `paused_rate_limit` while queued.
- Storage is limited per org, over the bytes its named checkpoints hold. A named save
  that runs while they hold at least the limit fails as a user error instead of
  answering 429: the SDK retries a 429 for 5 minutes and then drops the save's seq, and
  every later task of the model would wait behind that gap and fail. Unnamed sampler
  saves back one sampling client, as in Tinker, so they do not count; they expire after
  24h unless they set a ttl.
  A model's pending limit never rejects the seq it runs next, since every waiting task
  may sit behind it; when a sweep deleted its predecessor, the model's `applied`
  decides. `/client/config` turns off `parallel_fwdbwd_chunks`: the SDK would
  otherwise send a split call's first chunk last, and 64 later chunks would leave it
  rejected for good.
- Workers are shared and scheduled weighted round-robin per org.

## Alternatives

- Keys in config files: no revocation without restarts.
- Projects as the boundary: in Tinker a project is a grouping inside an org.
- 404 for every request id of another org: an old one would then answer unlike an
  unknown old id, which gets 400, and the status would reveal that it exists.
- Dedicated workers per org by default: loses shared bases; can come later with labels.
- A storage limit checked when the save commits: exact, but the files are written
  first and discarded; checked before the save runs, the limit is soft by the saves
  that run at once.

## Consequences

Every tenant query and key builder must take `org_id`. Fairness lives in the scheduler's
`cluster/`.
