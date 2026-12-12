# 0017. Error design

## Context

Errors serve two readers. Callers need to know what to do (retry, give up, return 4xx);
operators need to know what happened, with business context. Forwarding source errors
with `?` serves neither.

## Decision

- `ErrorKind` lives in `metrl-error` and is defined by the action it implies:
  `InvalidArgument` (400), `Unauthorized` (401), `NotFound` (404, including cross-org),
  `Expired` (400), `Gone` (410), `Overloaded` (429 with retry-after), `Unavailable`
  (503), `PreconditionFailed` (412 / gRPC `FAILED_PRECONDITION`), `Fenced` (409 / gRPC
  `ABORTED`), `Internal` (500). Body size limits (413) are enforced by axum's body
  limit layer before handlers run.
- Errors use `error-stack` with `default-features = false, features = ["std"]`: no
  backtraces, no span traces.
- Each crate has one error context and returns `Result<T, Report<Context>>`. Contexts
  whose callers branch on the action (`ObjectError`, `ServerError`, `WorkerError`) carry
  `{kind: ErrorKind, message}`; startup-only or uniformly-mapped crates (`ConfigError`,
  `TelemetryError`, `MetaError`) carry only their display context.
- Crossing a crate boundary requires `change_context` and attaches business context such
  as `model_id` and `seq`.
- Only protocol boundaries map kinds to statuses, each service in one place: `api` for
  HTTP, and each gRPC service implementation. The full report is logged inside the
  request span.
- No `anyhow`, no `#[from]`. `thiserror` only derives `Display`.

## Alternatives

- Source-shaped enums with `#[from]`: say where an error came from, not what to do.
- `anyhow` or `eyre`: type erasure doesn't force boundary context.
- `tracing-error`: span traces only, and stale.
- `exn`: viable, but `error-stack` is more established.
- `snafu`: heavier, variant-per-source style.

## Consequences

Every boundary needs a deliberate `change_context`, which is more code but makes reports
readable. Python exceptions from engines are mapped to kinds in `metrl-py`.
