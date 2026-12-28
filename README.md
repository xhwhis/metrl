# Metrl

English | [简体中文](README.zh-CN.md)

Metrl is a multi-replica reinforcement learning orchestration layer with a
Tinker-compatible HTTP API. Rust servers own the HTTP/gRPC API, scheduling, durable task
log, leases, and execution history; Python engines own accelerator compute and memory
state. The task log makes training recoverable across server and worker failures, while
user saves provide durable snapshots in object storage.

```diagram
┌──────────┐ HTTP  ┌────────────────────┐ gRPC  ┌────────────────────────────┐
│ Tinker   │──────▶│ server × N         │──────▶│ worker × M                 │
│ SDK      │       │ api · model actors │◀──────│ Rust runtime + Python      │
└──────────┘       │ scheduler · meta   │ peer  │ engine (trainer / sampler) │
                   └──┬──────────────┬──┘       └─────────────┬──────────────┘
                 SQL+CDC         input blobs          weights, outputs
                   ┌──▼───────┐   ┌──▼────────────────────────▼──┐
                   │ Postgres │   │ object store (S3 / RustFS)   │
                   └──────────┘   └──────────────────────────────┘
```

## Capabilities

- **Tinker SDK HTTP API (0.43)**: supports LoRA training (`forward`, `forward_backward`
  with optional `zstd` compression, `optim_step` with AdamW, selective `train_attn` /
  `train_mlp` / `train_unembed`), six built-in losses (`cross_entropy` 1-D/2-D dense and
  CSR, `importance_sampling`, `ppo`, `cispo`, `dro`, `gspo`), sampling (`asample`,
  `cancel_future`, `retrieve_futures`, `join_sampling_session`, prompt/sample/top-K and
  target logprobs), training/sampler/inflight/external checkpoints, `copy_weights`, and
  REST query/search endpoints.
- **Multi-replica, leaderless control plane**: servers stream Postgres logical
  replication (binary pgoutput CDC) into an in-memory view, acquire per-model 10s leases
  with monotonic generation fencing, auto-checkpoint every 20 steps, replay missing steps
  on trainer failover, and replicate in-memory `retrieve_futures` state across peer
  servers (RF 3). Core distributed protocols are model-checked in TLA+
  ([docs/specs/README.md](docs/specs/README.md)).
- **Disaggregated engine runtime**: a single Rust worker runtime (`metrl._core` +
  `metrl.worker` on `uvloop` and PyO3) hosts pluggable Python engines:
  - `engines/mock`: zero-dependency deterministic engine for E2E and chaos tests.
  - `engines/mlx`: local Apple silicon trainer and sampler on `mlx-lm`.
  - `engines/megatron`: production NVIDIA CUDA trainer on `Megatron-Core 0.21` +
    `Megatron-Bridge 0.8` + `Transformer Engine 2.22` (dense, hybrid Gated DeltaNet
    VLMs such as `Qwen/Qwen3.8-27B`, and packed 3-D MoE + PLE models such as
    `Qwen/Qwen4-35B-A3B`).
  - `engines/sglang`: production NVIDIA CUDA continuous-batching sampler on `SGLang 1.0.1`
    with dynamic in-memory multi-LoRA and cooperative cancellation.
- **Multi-tenancy and fairness**: per-org SQL and `orgs/{org_id}/` object isolation (404
  cross-org), sha256 API keys cached over CDC, per-org model/pending/sampling/storage
  quotas, smooth weighted round-robin scheduling in the worker gate, least-loaded trainer
  placement, and bounded-load rendezvous sampler routing with hot-LoRA spillover.
- **Observability**: Prometheus `/metrics`, `/live`, `/ready`, structured `tracing` logs
  (unifying Rust and Python `logging`), optional OTLP gRPC tracing with W3C `traceparent`
  propagation into engine `ctx.span` phases, Linux jemalloc `/debug/pprof/heap`, and a
  provisioned Grafana dashboard.

## Repository Layout

```text
crates/
  common/{config,error,proto,telemetry,types,utils}  Shared workspace crates
  scheduler         Pure sans-I/O per-model task-log state machine
  meta              Postgres store, schema.sql, SQL queries, logical replication CDC
  object            Object store keys, checkpoint manifests, retention helpers
  api               Tinker-compatible HTTP routes (axum)
  server            Model actors, lease manager, worker registry, peer sampling
  worker            Rust gRPC worker runtime, WRR gate, singleflight adapter loader
  bin               metrl-server CLI and server binary
  py                metrl-py (src/ → metrl._core) + metrl/worker/ → metrl wheel
engines/
  megatron          NVIDIA GPU trainer (Megatron-Core + Megatron-Bridge)
  sglang            NVIDIA GPU sampler (SGLang 1.0)
  mlx               Apple silicon trainer and sampler (MLX)
  mock              Deterministic mock engine for E2E and chaos tests
proto/              Flat protobuf definitions (worker, server, peer, tinker)
config/             Default server/worker TOML configs and Grafana dashboard
docker/             compose.yaml, Dockerfile (server + mock), {megatron,sglang}.Dockerfile
docs/               ADRs (decisions/), TLA+ specs (specs/), GPU guide (gpu.md)
scripts/            GPU install scripts, RL acceptance loop, benchmarks, proto sync
tests/              Tinker SDK E2E, chaos, MLX, GPU, and scenario benchmarks
```

## Quickstart

### Prerequisites

- Rust nightly (with `rustfmt` and `clippy`), Rust `1.100.0` (for `cargo-hawk`), `protoc`
- Python 3.12, `uv`, `just`, Docker, `psql`
- Optional dev tools: `prek`, `taplo`, `typos`, `cargo-shear`, `deslop-please`,
  `cargo-nextest`, `samply`, `everystate`

### 1. Local single server + worker (mock or Apple silicon MLX)

```sh
just setup
just db-reset                          # Start Postgres + RustFS and apply schema
just dev                               # Server on :7580 (HTTP), :7581 (gRPC), :7582 (system)
```

In a second terminal, start either the mock worker or (on Apple silicon) the MLX worker,
then mint an API key:

```sh
just worker                            # Mock engine (config/worker.toml)
# or on Apple silicon:
just worker config/worker-mlx.toml     # MLX engine on Qwen/Qwen3-0.6B

just key local                         # Prints a tml-... API key for org "local"
```

Connect using the standard Tinker Python SDK:

```python
import tinker

client = tinker.ServiceClient(
    base_url="http://127.0.0.1:7580",
    api_key="tml-...",
)
caps = client.get_server_capabilities()
print([m.model_name for m in caps.supported_models])
```

With the MLX worker running, `just rl <key>` runs `scripts/rl_loop.py` to train
`Qwen/Qwen3-0.6B` on two-digit multiplication via RL through the SDK.

### 2. Multi-replica cluster + Grafana (Docker Compose)

Run three `metrl-server` replicas behind Caddy on `127.0.0.1:7580` plus a mock worker
built from `docker/Dockerfile`:

```sh
just cluster                           # 3 servers + mock worker + Caddy (:7580)
just cluster observability             # Same + Grafana/Prometheus/Tempo (:3000, OTLP :4317)
just key local                         # Create an API key against the cluster DB
```

Stop the cluster while preserving local Postgres and RustFS data:

```sh
just down
```

### 3. Production NVIDIA GPU cluster (Megatron + SGLang)

Build standalone Python 3.12 environments or container images for disaggregated GPU
trainers and samplers:

```sh
bash scripts/install_megatron.sh       # Creates .venv-megatron
bash scripts/install_sglang.sh         # Creates .venv-sglang
```

Or build the Docker images (`docker/megatron.Dockerfile` and `docker/sglang.Dockerfile`).
On 4 GPUs (148 BF16 TFLOPS/GPU), full-stack `Qwen/Qwen4-35B-A3B` (`r = 16`) reaches
**20,451 tok/s** across 8 multi-tenant jobs (`95.5–96.2%` CUPTI GPU busy, `53.1%` measured /
`49.6%` spec executed LoRA MFU) and **16,591–18,479 tok/s** on a single 4-GPU SPMD training
job (`torchrun`, frozen-base layer sharding `63.36 -> 15.84 GiB/GPU`, `26–27 ms` GPU-sharded
`optim_step`). See [docs/gpu.md](docs/gpu.md) for full setup, config keys, SPMD launch, and
`just test-gpu`.

## Operator CLI and Common Commands

`metrl-server` manages schema migration, API keys, org quotas, and task attempt history:

```sh
metrl-server migrate
metrl-server key create --org <org>
metrl-server key list [--org <org>]
metrl-server key revoke --hash <sha256>
metrl-server org set-quotas --org <org> [--weight N] [--max-models N] \
    [--max-pending-per-model N] [--max-sampling-inflight N]  # omitted flags reset to defaults
metrl-server org set-storage-limit --org <org> [--max-bytes N]
metrl-server task attempts --model <model_id> [--seq N]
```

Common `just` targets:

| Command | Description |
| --- | --- |
| `just setup` | Sync Python dependencies, build `metrl._core` + stubs, install `prek` hooks |
| `just fmt` | Format Rust (`rustfmt`), TOML (`taplo`), and Python (`ruff`) |
| `just lint` | Run `cargo shear`, `typos`, `taplo`, `fmt`, `clippy`, `hawk`, `deslop-please`, `ruff`, `ty` |
| `just test` | Run Rust nextest, `metrl-worker` shuttle concurrency tests, and Tinker SDK E2E/chaos suite |
| `just test-mlx` | Run Apple silicon MLX E2E tests (`tests/test_mlx.py`) |
| `just test-gpu` | Run disaggregated and SPMD Megatron + SGLang CUDA E2E tests (`tests/gpu/`) |
| `just check` | Run `_wheel`, `lint`, and `test` (mirrors CI minus stable Rust, images, and macOS MLX) |
| `just bench` | Run release-mode control-plane scenario benchmarks (`tests/bench.py`) |
| `just specs` | Model-check all TLA+ protocol specs in `docs/specs/` with `everystate` |
| `just tinker-proto` | Regenerate `proto/tinker.proto` from the locked `tinker` SDK |

## Documentation

- [ARCHITECTURE.md](ARCHITECTURE.md): system topology, control plane, task log, sampling,
  checkpoints, tenancy, observability, and benchmark numbers.
- [docs/gpu.md](docs/gpu.md): NVIDIA GPU deployment guide for `engines/megatron` and
  `engines/sglang`.
- [docs/decisions/README.md](docs/decisions/README.md): index of all Architecture
  Decision Records (`0001`–`0019`).
- [docs/specs/README.md](docs/specs/README.md): TLA+ formal specs for leases, fencing,
  recovery, checkpoint retention, and sampling futures failover.

## License

Released into the public domain under the [Unlicense](LICENSE).
