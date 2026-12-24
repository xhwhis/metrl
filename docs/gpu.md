# Production GPU Deployment (Megatron + SGLang)

Metrl disaggregates GPU training and sampling into separate worker processes that share
only the control plane (`metrl-server` + Postgres) and the object store (S3 / RustFS):

- **Trainer (`engines/megatron`)**: `Megatron-Core 0.21` + `Megatron-Bridge 0.8` +
  `Transformer Engine 2.22` (`config/worker-megatron.toml`, `roles = ["trainer"]`).
- **Sampler (`engines/sglang`)**: `SGLang 1.0.1` (`config/worker-sglang.toml`,
  `roles = ["sampler"]`).

Both engines inspect Hugging Face checkpoints with the shared stdlib module
`metrl.worker.hf.inspect_hf_base` so every trainer and sampler registers byte-identical
`Base` metadata (`revision`, `arch`, `tokenizer_id`, `max_context_length`,
`max_lora_rank`, `lora_modules`). See [ADR 0019](decisions/0019-gpu-engines.md) for the
design rationale and implementation details.

## Prerequisites

- Linux `x86_64` with NVIDIA CUDA 13-capable GPUs and driver (tested on 4x H20-3e, 96 GiB
  HBM3e each).
- Python 3.12 (`uv` downloads or uses an installed 3.12 toolchain), Rust (stable, e.g.
  `1.100+`, for building `metrl-server` and the `metrl._core` wheel), `protoc`, and a C++
  compiler (`g++` / `build-essential`) for building `transformer-engine-torch`. System
  `nvcc` is not required: both install scripts use pip-installed CUDA 13 headers and
  toolchains.
- Reachable Postgres 17+ (`wal_level=logical`) and S3-compatible object store (for
  example RustFS or AWS S3).

Because `megatron-bridge 0.8.0` and `sglang 1.0.1` require incompatible `transformers`
versions, the two GPU engines stay outside the root `uv.lock` workspace and install into
separate Python 3.12 virtual environments (or separate containers).

## Installation

### Option 1: Standalone Python 3.12 virtual environments

Run from the repository root on the GPU host:

```sh
# Trainer venv (.venv-megatron)
bash scripts/install_megatron.sh

# Sampler venv (.venv-sglang)
bash scripts/install_sglang.sh
```

Both scripts support environment overrides:

| Variable | Default | Purpose |
| --- | --- | --- |
| `VENV_DIR` | `.venv-megatron` / `.venv-sglang` | Target virtualenv path |
| `UV_INDEX_URL` | PyPI | Optional PyPI mirror |
| `CACHE_DIR` | `~/.cache/metrl-gpu` | Cache for `flashinfer_cubin` (Megatron only) |
| `MAX_JOBS` | `nproc` | Parallel C++ build jobs for `transformer-engine-torch` (Megatron only) |
| `DEPS_ONLY` | `0` | Install third-party GPU packages only (used by Docker layer caching) |
| `METRL_WHEEL` / `ENGINE_WHEEL` | editable install | Install prebuilt wheels instead of editable source |

Note: `install_megatron.sh` downloads `flashinfer_cubin-0.7.6-py3-none-any.whl` (~1.69 GB,
SHA-256 verified) from GitHub releases into `CACHE_DIR` on first run and reuses it
across rebuilds.

### Option 2: Docker images

Build the disaggregated worker images from the repository root:

```sh
docker build -f docker/Dockerfile --target server -t metrl-server .
docker build -f docker/megatron.Dockerfile -t metrl-worker-megatron .
docker build -f docker/sglang.Dockerfile -t metrl-worker-sglang .
```

Both GPU images build Python 3.12 wheels, run as unprivileged `uid 65532`, and keep
`/etc/metrl/worker.toml` as the default config overridden by `METRL_*` environment
variables.

## Running a Disaggregated GPU Cluster

1. Start `metrl-server` (or multiple replicas behind a load balancer) and create an API
   key. Because `config/server.toml` defaults `grpc_addr` to loopback, bind `0.0.0.0:7581`
   and set `METRL_PEER_ADDR` when GPU workers or peer servers connect from other hosts
   (also set `METRL_DATABASE_URL` and `METRL_OBJECT__ENDPOINT` if Postgres or object
   storage is remote):

   ```sh
   metrl-server --config config/server.toml migrate
   METRL_GRPC_ADDR=0.0.0.0:7581 \
   METRL_PEER_ADDR=<server-host>:7581 \
   METRL_OBJECT__SECRET_ACCESS_KEY=... \
   metrl-server --config config/server.toml
   metrl-server --config config/server.toml key create --org prod
   ```

2. Launch one Megatron trainer worker per training GPU. Each worker binds its own
   `grpc_addr` / `system_addr` and `CUDA_VISIBLE_DEVICES`:

   ```sh
   CUDA_VISIBLE_DEVICES=0 \
   METRL_GRPC_ADDR=0.0.0.0:7590 \
   METRL_ADVERTISE_ADDR=<host-ip>:7590 \
   METRL_SYSTEM_ADDR=0.0.0.0:7591 \
   METRL_SERVERS=http://<server-host>:7581 \
   METRL_OBJECT__SECRET_ACCESS_KEY=... \
   .venv-megatron/bin/metrl-worker --config config/worker-megatron.toml
   ```

   When running multiple single-GPU trainer workers on one host, Metrl places each new
   model on the live trainer serving its base with the fewest bound models (breaking ties
   by rendezvous rank), naturally spreading 4 jobs `[1, 1, 1, 1]` across 4 GPUs.

3. Launch one or more SGLang sampler workers on sampling GPUs:

   ```sh
   CUDA_VISIBLE_DEVICES=1 \
   METRL_GRPC_ADDR=0.0.0.0:7592 \
   METRL_ADVERTISE_ADDR=<host-ip>:7592 \
   METRL_SYSTEM_ADDR=0.0.0.0:7593 \
   METRL_SERVERS=http://<server-host>:7581 \
   METRL_OBJECT__SECRET_ACCESS_KEY=... \
   .venv-sglang/bin/metrl-worker --config config/worker-sglang.toml
   ```

   Multiple sampler workers serving the same base receive bounded-load rendezvous routing:
   cold adapters stay pinned to their primary replica for LoRA cache affinity, while hot
   rollouts spill evenly across lower-ranked replicas.

## Configuration Reference

All settings below live in `worker.toml` and can be overridden with `METRL_` environment
variables (`__` separates nested tables, for example
`METRL_ENGINE__MEGATRON__PACK_MAX_TOKENS=4096`).

### Trainer: `[engine.megatron]` (`config/worker-megatron.toml`)

| Key | Default | Notes |
| --- | --- | --- |
| `device` | `0` | Local CUDA device index (use `0` when isolating GPUs via `CUDA_VISIBLE_DEVICES`) |
| `dtype` | `"bfloat16"` | Phase 1 supports `"bfloat16"` / `"bf16"` only |
| `max_lora_rank` | `64` | Advertised LoRA rank cap (MoE bases require a multiple of 8); must match sampler workers for the same base |
| `gpu_slots` | `4` (dense) / capped on MoE | Active GPU `MultiLoRA` slot pool per base (`>= 2` enables async H2D weight prefetch from `metrl-optim` on single-GPU workers); when omitted on MoE bases, defaults to `min(4, 1023 // (num_experts // ep_size))` (e.g. `3` on 256-expert Qwen4) |
| `unembed_lora` | `true` | Wrap `lm_head` / `output_layer` with LoRA; must match sampler workers for the same base |
| `recompute_activations` | `true` | Transformer layer activation checkpointing (forced off on `Qwen4ExpModelConfig` bases even when `true`) |
| `score_chunk_size` | `1024` | Chunk size for sync-free chunked unembedding forward/backward on long sequences |
| `pack_max_tokens` | `0` | Token budget for variable-length THD microbatch packing (`0` disables packing; set e.g. `4096` to pack multiple datums per backbone pass when VRAM allows) |
| `tp_size`, `pp_size`, `ep_size` | `1`, `1`, `1` | Phase 1 requires `1` (single-GPU worker per process) |

Recommended `worker.toml` top-level setting for Megatron: `max_engine_calls = 4` (allows
CPU AdamW on `metrl-optim` and CPU export/checkpoint I/O on `metrl-io` to overlap GPU
forward/backward across tenants while the worker gate enforces per-org fairness).

### Sampler: `[engine.sglang]` (`config/worker-sglang.toml`)

| Key | Default | Notes |
| --- | --- | --- |
| `dtype` | `"bfloat16"` | `"bfloat16"` / `"bf16"` or `"float16"` / `"fp16"` |
| `max_lora_rank` | `64` | Must match trainer workers for the same base |
| `unembed_lora` | `true` | Must match trainer workers for the same base |
| `tp_size` | `1` | Tensor-parallel degree for the SGLang engine |
| `dp_size` | `1` | Must stay `1` (SGLang 1.0 dynamic LoRA does not support DP replicas) |
| `max_device_loras` | `8` | Active LoRA slots in GPU memory (`max_host_loras` stays unbounded so `SglangAdapterCache` owns eviction) |
| `lora_backend` | `"csgmv"` | `"csgmv"` (default) or `"triton_v2"` (auto-pairs `moe_runner_backend = "lora_triton"` on MoE bases) |
| `moe_runner_backend` | unset | Optional SGLang MoE runner override; must match `lora_backend` constraints |
| `mem_fraction_static` | unset | Optional SGLang KV-cache memory fraction (e.g. `0.85`) |
| `attention_backend` | unset | Optional SGLang attention backend override |
| `sampling_backend` | unset | Optional SGLang sampling backend override |
| `disable_cuda_graph` | `false` | Set `true` to disable CUDA graphs for debugging |
| `trust_remote_code` | `false` | Required only for checkpoints needing custom Hugging Face modeling code |
| `enable_lora_overlap_loading` | `false` | Must stay `false` (rejected if `true`, because Metrl leaves `max_host_loras` unbounded so `SglangAdapterCache` owns adapter eviction) |
| `cuda_home` | unset | Explicit CUDA toolkit path; when unset, Metrl uses `$CUDA_HOME` or `/usr/local/cuda` when complete, otherwise synthesizes a shim from pip `nvidia-cu13` / `nvidia-cu12` packages |

Recommended `worker.toml` top-level settings for SGLang: `max_engine_calls = 32` (for
continuous batching across orgs) and `cached_adapters = 16`.

## Verified Models and Benchmarks

### Supported Architectures

- **Dense causal LMs** (e.g. `Qwen/Qwen3-0.6B`, `Qwen3` family).
- **Hybrid Gated DeltaNet + gated-attention VLMs** (e.g. `Qwen/Qwen3.8-27B`): unwraps
  nested `text_config` language models, disables unused MTP layers, supports 3-D M-RoPE,
  and fuses/splits `linear_attn` `in_proj_qkv` + `in_proj_z` across Megatron and SGLang.
- **Packed 3-D MoE models with PLE** (e.g. `Qwen/Qwen4-35B-A3B`): supports `qwen4_moe` /
  `qwen4_exp`, host-RAM offload of the frozen 38 GiB PLE n-gram table with async H2D
  prefetch overlapping Layer 0, `MultiLoRAGroupedExpertLinear` with `TE grouped_tensor` /
  `torch._grouped_mm` single-slot fast paths, post-wrap non-GEMM operator fusions, and
  SGLang external `Qwen4ExpForConditionalGeneration` LoRA + FP32 router parity.

### Full-Stack Measurements (4x NVIDIA H20-3e, 96 GiB HBM3e)

Measured through the full Metrl stack (HTTP API -> Postgres + CDC -> gRPC ->
`engines/megatron`, `bfloat16` base, FP32 host master LoRA + AdamW, `r = 16`,
`pack_max_tokens = 4096`, `grad_clip_norm = 1.0`):

| Model | Workload | Throughput | GPU Busy (CUPTI) | Executed LoRA MFU |
| --- | --- | --- | --- | --- |
| `Qwen/Qwen4-35B-A3B` | 8 tenants (`[2, 2, 2, 2]`), `4 x 2048` datums | 20,327 tok/s | 95.5–96.2% | 53.1% measured / 49.6% spec |
| `Qwen/Qwen4-35B-A3B` | 8 tenants (`[2, 2, 2, 2]`), `8 x 2048` datums | 20,451 tok/s | 95.5–96.2% | 53.1% measured / 49.6% spec |

On `Qwen/Qwen3.8-27B`, 4 concurrent single-GPU trainer jobs place evenly `[1, 1, 1, 1]`
across 4x H20-3e and pass the full disaggregated Megatron + SGLang E2E suite (`4/4`).
PEFT `AdapterWeights` transfer in `bfloat16` end to end (halving `Qwen4-35B-A3B` `r = 16`
adapter payloads from 3.52 GiB to 1.76 GiB while keeping `save_state` / `load_state` in
FP32).

## GPU End-to-End Tests

`just test-gpu` runs `tests/test_gpu.py` (disaggregated `metrl-server` + Megatron trainer
on GPU 0 + SGLang sampler on GPU 1 through the real Tinker SDK, testing LoRA training,
all RL losses, trainer/sampler logprob parity, concurrent multi-tenant adapters, and
cooperative cancellation):

```sh
# Default: Qwen/Qwen3-0.6B on GPUs 0 and 1
just test-gpu

# Example: local Qwen4-35B-A3B checkpoint on GPUs 0 and 1
METRL_GPU_BASE=Qwen/Qwen4-35B-A3B \
METRL_GPU_BASE_PATH=/path/to/Qwen4-35B-A3B \
METRL_PACK_MAX_TOKENS=4096 \
just test-gpu
```

Key test environment variables:

| Variable | Default | Purpose |
| --- | --- | --- |
| `METRL_GPU_BASE` | `Qwen/Qwen3-0.6B` | Advertised base model name |
| `METRL_GPU_BASE_PATH` | unset | Local checkpoint directory (avoids Hub download) |
| `METRL_MEGATRON_VENV` | `.venv-megatron` | Trainer virtualenv path |
| `METRL_SGLANG_VENV` | `.venv-sglang` | Sampler virtualenv path |
| `METRL_TRAINER_GPU` / `METRL_SAMPLER_GPU` | `0` / `1` | CUDA device IDs for trainer and sampler |
| `METRL_PACK_MAX_TOKENS` | `4096` | Megatron THD packing budget during tests |
| `METRL_SGLANG_LORA_BACKEND` | `csgmv` | SGLang LoRA backend (`csgmv` or `triton_v2`) |
| `METRL_SGLANG_MOE_RUNNER_BACKEND` | unset | Optional SGLang MoE runner override |
| `METRL_SGLANG_TRUST_REMOTE_CODE` | `false` | Pass `trust_remote_code = true` to SGLang |
| `METRL_GPU_STARTUP` | `300` | Worker startup timeout in seconds |

## Known Phase 1 Boundaries

- **Single-GPU Megatron trainers (`tp_size = pp_size = ep_size = 1`)**: scale out by
  running one trainer worker per GPU; multi-GPU SPMD training (`tp > 1`, `pp > 1`,
  `ep > 1`) is planned for Phase 2.
- **SGLang `prompt_alt_tokens_k`**: requests setting `prompt_alt_tokens_k > 0` return a
  user error on SGLang until upstream exposes prompt-position alternative token sampling.
- **SGLang token-id `stop` lists**: SGLang 1.0 keeps the base model's EOS tokens as stops
  even when explicit `stop` token IDs are supplied (`ignore_eos` also disables
  `stop_token_ids` in SGLang 1.0).
- **Exact train/inference KL = 0 and FP8 frozen-base GEMMs**: intentionally deferred.
