# Architecture Decision Records

Decisions are numbered in order and edited in place as Metrl evolves. See
[ARCHITECTURE.md](../../ARCHITECTURE.md) for the current system overview and
[docs/specs/README.md](../specs/README.md) for TLA+ protocol models checked with
`everystate`.

## Control Plane and Recovery

| ADR | Title | Summary |
| --- | --- | --- |
| [0001](0001-process-ownership.md) | Process ownership | Rust servers own the API, scheduling, tasks, and history; Python engines own compute and accelerator memory; only servers talk to Postgres. |
| [0002](0002-control-plane.md) | Control plane | Postgres is the single source of truth; servers stream binary pgoutput over temporary logical replication slots with heartbeat liveness checks. |
| [0003](0003-multi-server-topology.md) | Multi-server topology | Leaderless peer servers behind a load balancer; training routes via Postgres, while `PeerService` handles in-memory sampling results, cancellation, and `retrieve_futures` failover. |
| [0004](0004-leases-and-fencing.md) | Leases and fencing | Per-model 10s Postgres leases renewed every 3s via rendezvous hashing; monotonic `models.generation` fences stale owners and trainer bindings. |
| [0005](0005-task-log-and-recovery.md) | Task log and recovery | Ordered per-model `seq_id` log with idempotent inserts, 10-minute gap placeholders, `task_attempts` history, auto checkpoints, and replay. |
| [0006](0006-pure-scheduler.md) | Pure scheduler | Sans-I/O `scheduler::model` (`on_event`, `next_deadline`); placement and fairness live in Postgres leases, server registries, and the worker gate. |

## Storage, API, and Tenancy

| ADR | Title | Summary |
| --- | --- | --- |
| [0007](0007-result-storage.md) | Result storage | Small inputs/outcomes in Postgres `jsonb`, forward-backward protobufs in object storage under `g{generation}/`, sample results in server memory, advisory-locked sweeps. |
| [0008](0008-checkpoints.md) | Checkpoints | Write-once objects with `manifest.json` written last, logical `tinker://` paths, retired-prefix grace windows, and verified external uploads. |
| [0009](0009-tinker-compatibility.md) | Tinker compatibility | Tinker SDK HTTP API as the sole external contract; `proto/tinker.proto` generated from the locked SDK; 400 (not 501) for unimplemented routes. |
| [0015](0015-multi-tenancy.md) | Multi-tenancy and admission | Org-scoped SQL queries and `orgs/{org_id}/` keys with 404 cross-org isolation, org quotas and storage limits, and smooth weighted round-robin fairness in the worker gate. |

## Workers and Engines

| ADR | Title | Summary |
| --- | --- | --- |
| [0010](0010-worker-protocol.md) | Worker protocol | Flat `proto/` gRPC contracts carrying `model_id`, `generation`, `seq`, object keys, W3C `traceparent`, and idle held-model reconciliation on `Register`. |
| [0011](0011-python-binding.md) | Python binding | `crates/py` builds the `metrl` wheel (`metrl._core` + `metrl.worker`), pyo3 async cancellation on uvloop, and generated `_core.pyi` stubs. |
| [0012](0012-engine-model.md) | Engine model | Async `Trainer` and `Sampler` Protocols, `ComputeThread` isolation for blocking device work, and shared base weights across models. |
| [0013](0013-base-models.md) | Base models | Workers advertise `Base` descriptors (`revision`, `max_context_length`, `max_lora_rank`, `lora_modules`); servers reject inconsistent metadata across live workers. |
| [0014](0014-sampler-weights.md) | Sampler weights | Lazy LRU adapter loading on samplers with singleflight Rust downloads and bounded-load rendezvous routing with hot-adapter spillover. |
| [0019](0019-gpu-engines.md) | Production GPU engines | Disaggregated `engines/megatron` trainer (Megatron-Core 0.21 + Megatron-Bridge 0.8 + TE 2.22) and `engines/sglang` sampler (SGLang 1.0.1) sharing `metrl.worker.hf`. |

## Observability, Errors, and Verification

| ADR | Title | Summary |
| --- | --- | --- |
| [0016](0016-telemetry.md) | Telemetry | `tracing` + optional OTLP gRPC spans propagating W3C `traceparent` into tasks and engine `ctx.span` phases; Prometheus metrics with bounded labels. |
| [0017](0017-error-design.md) | Error design | Action-oriented `ErrorKind` in `metrl-error`, `error-stack` context propagation across crates, and single-point status mapping at HTTP/gRPC boundaries. |
| [0018](0018-testing-strategy.md) | Testing strategy | Real-process Tinker SDK E2E and chaos tests with mock state-hash verification, scheduler proptests, worker shuttle tests, release benchmarks, and TLA+ specs. |
