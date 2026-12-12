# 0016. Telemetry

## Context

A request crosses the SDK, a server, possibly the owner server, a worker, and an engine.
Operators need one trace per request and standard metrics.

## Decision

- `tracing` with `tracing-opentelemetry`; W3C `traceparent` across HTTP and gRPC.
- Tasks store `trace_ctx`, so the owner continues the submitter's trace.
- A request's span carries its org as `metrl.org_id`, so one org's traces can be found;
  metric labels never carry it, since every org would add series.
- OTLP export is optional, enabled by configuration.
- A trace is sampled where its request enters the cluster, and every span below follows
  that decision. Spans without a parent that are not server spans, such as background
  loops that last as long as their process, are never sampled. An entering request
  links a caller's `traceparent` instead of continuing it, so no tenant decides what
  is traced.
- Engines mark phases of a call with `ctx.span(name)`, which opens a Rust span in the
  call's trace, so Python needs no OpenTelemetry.
- A span that may outlive the one it belongs under follows that span's trace context
  instead of being its tracing child, which would hold the parent open.
- Metrics use the `metrics` crate with a Prometheus exporter at `/metrics` on the system
  port. Labels are limited to `kind`, `role`, and `status`.
- The system port also serves `/live`, which answers while the process runs once the
  port is open, for restarts, and `/ready`, which answers only while it can serve, for
  routing.
- Logs go through the same `tracing` subscriber in both processes, filtered by
  `METRL_LOG` and written as text or JSON lines (`METRL_LOG_FORMAT`). A worker routes
  Python's `logging` into it, so an engine's logs share its filter and format.
- Servers on Linux allocate with jemalloc, with heap profiling always on at one sample
  per 512 KiB, and serve a symbolized pprof heap profile at `/debug/pprof/heap` on the
  system port. Under glibc malloc, a server's per-thread arenas kept the memory it
  freed, so its RSS grew with uptime while the memory it held stayed flat.

## Alternatives

- fastrace: lower span overhead doesn't matter next to ML step times, and it splits from
  the tonic, hyper, and tower ecosystem.
- OpenTelemetry metrics export: version churn, and Prometheus pull is the norm.
- OpenTelemetry in Python: Rust-side spans cover engine calls, and `ctx.span` covers
  their phases.
- `RUST_LOG`: the worker is a Python process, and other Rust libraries in it read that
  variable too.
- Python's own log handlers: two filters and two formats per worker, so a log collector
  would parse two kinds of lines from one process.
- Sampling at a ratio: requests are few next to the work each one does, so all are kept;
  a ratio can be added at the entry sampler when that changes.
- glibc with `MALLOC_ARENA_MAX` or periodic `malloc_trim`: bounds what the arenas keep
  but gives no heap profile to tell a leak from fragmentation.
- Unsymbolized profiles: `go tool pprof` would need the exact server binary.

## Consequences

Trace context must be propagated by hand across CDC and actor boundaries. Every engine
method takes a `Context` first.
