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

- Linux `x86_64` with NVIDIA CUDA 13-capable GPUs and driver.
- Python 3.12 (`uv` downloads or uses an installed 3.12 toolchain), Rust (stable, e.g.
  `1.100+`, for building `metrl-server` and the `metrl._core` wheel), `protoc`, and a C++
  compiler (`g++` / `build-essential`) for building `transformer-engine-torch`. System
  `nvcc` is not required: both install scripts use pip-installed CUDA 13 headers and
  toolchains.
- Reachable Postgres 17+ (tested on Postgres 18, `wal_level=logical`) and S3-compatible
  object store (for example RustFS or AWS S3).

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
variables. `docker/megatron.Dockerfile` sets
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` to reduce allocator fragmentation on
variable-length THD and long-context runs (recommended for standalone `.venv-megatron`
launches too) and defaults `HF_HOME`, `TRITON_CACHE_DIR`, and `TORCHINDUCTOR_CACHE_DIR`
under `/tmp`: mount persistent host volumes on those cache paths in production to avoid
re-downloading weights and re-running cold kernel compilation across restarts. To run
multi-GPU SPMD inside `metrl-worker-megatron`, override `--entrypoint torchrun` and pass
`--ipc=host` (or a large `--shm-size`) for NCCL.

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
   PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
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

   To scale a **single training model across multiple GPUs** (SPMD data parallelism with
   frozen-base layer sharding, ZeRO-2 GPU-sharded LoRA AdamW, shared local-rank PLE via
   `memfd_create`, host-RAM boundary offloading, and dynamic contiguous `CP = WORLD_SIZE`
   above `cp_min_tokens` on supported mRoPE QSA + GDN + PLE models), launch one
   `torchrun` worker group instead of separate single-GPU workers. Only rank 0 binds
   gRPC and registers with `metrl-server`; follower ranks receive work over an
   authenticated TCP bus (`SpmdBus`, binding `MASTER_ADDR`) and execute in lockstep over
   NCCL:

   ```sh
   CUDA_VISIBLE_DEVICES=0,1,2,3 \
   PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
   METRL_GRPC_ADDR=0.0.0.0:7590 \
   METRL_ADVERTISE_ADDR=<host-ip>:7590 \
   METRL_SYSTEM_ADDR=0.0.0.0:7591 \
   METRL_SERVERS=http://<server-host>:7581 \
   METRL_ENGINE__MEGATRON__PACK_MAX_TOKENS=16384 \
   METRL_ENGINE__MEGATRON__GPU_SLOTS=1 \
   METRL_OBJECT__SECRET_ACCESS_KEY=... \
   .venv-megatron/bin/torchrun --standalone --nproc_per_node=4 \
     -m metrl.worker --config config/worker-megatron.toml
   ```

   For long-context training (`128k–1M` tokens), also set `max_context_length` on
   `[[bases]]` (for example `1048576`), raise `metrl-server`'s `worker_rpc_timeout` and
   `sweep.grace` (for example `METRL_WORKER_RPC_TIMEOUT=600` and
   `METRL_SWEEP__GRACE=1200`, since a `1M` `forward_backward` takes ~100s on 4 GPUs), and
   provision sufficient host RAM (`~600–720 GiB` for 4-GPU `Qwen4-35B-A3B` at `1M` with
   double-buffered boundary offloading and the shared 38 GiB PLE table; boundary
   offloading reads container cgroup v1/v2 limits excluding clean reclaimable page cache
   and caps offloaded layers automatically when host RAM is tighter).

   `save_state` / `load_state` checkpoints and `save_weights_for_sampler` adapters are
   100% portable between 1-GPU and N-GPU SPMD trainer workers.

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
| `dtype` | `"bfloat16"` | Supports `"bfloat16"` / `"bf16"` |
| `max_lora_rank` | `64` | Advertised LoRA rank cap (MoE bases require a multiple of 8); must match sampler workers for the same base |
| `gpu_slots` | `4` (dense) / capped on MoE | Active GPU LoRA slot pool per base (`>= 2` enables async H2D weight prefetch on 1-GPU workers; `1` is recommended for SPMD workers); on MoE bases defaults to `min(4, 1023 // (num_experts // ep_size))` (e.g. `3` on 256-expert Qwen4) |
| `unembed_lora` | `true` | Wrap `lm_head` / `output_layer` with LoRA; must match sampler workers for the same base |
| `recompute_activations` | `true` | Adaptive per-layer activation checkpointing from live VRAM, paired with host-RAM boundary offloading and token-chunked MoE MLP above 65,536 tokens; set `false` to disable recomputation |
| `score_chunk_size` | `1024` | Chunk size for sync-free chunked unembedding forward/backward on long sequences |
| `pack_max_tokens` | `0` | Per-rank token budget for variable-length THD microbatch packing (`0` disables packing; e.g. `4096–16384` on 1-GPU or `16384–24576` on sharded 4-GPU SPMD) |
| `cp_min_tokens` | `65536` (`0` when `kl0 = true`) | Sequence length threshold above which SPMD workers switch a datum to dynamic contiguous `CP = WORLD_SIZE` on supported mRoPE QSA + GDN + PLE models (`0` disables dynamic CP; rejected if `> 0` when `kl0 = true`; lowering to e.g. `32768` reduces single-rank stragglers on `32k–64k` datasets) |
| `shard_base` | `true` | On `WORLD_SIZE > 1` SPMD workers, shard frozen decoder-layer weights (including packed MoE base slabs) `1/W` across DP ranks with 1-layer overlapped `all_gather_into_tensor` prefetch; ignored on single-GPU workers |
| `tp_size`, `pp_size`, `ep_size` | `1`, `1`, `1` | Supports `DP = WORLD_SIZE` and dynamic `CP = WORLD_SIZE` via `torchrun` with `tp = pp = ep = 1`; `tp/pp/ep > 1` is deferred |
| `kl0` | `false` | Opt-in bitwise train-inference parity on dense, standard MoE, GDN hybrid, and Qwen4 BF16 bases across single-GPU and SPMD DP workers (`tp_size = pp_size = ep_size = 1`, `cp_min_tokens = 0`). Enables Megatron-Core batch-invariant Triton kernels, disables `@jit_fuser` / TorchDynamo, uses fixed-tile MoE grouped GEMMs, recurrent GDN kernels, unified `QG = 1` QSA kernels with tie-free top-k, FA4, unfused RoPE and SwiGLU, non-`addmm` dense LoRA, BF16 MoE router alignment (skipping R3 routing replay), and exact THD probes. |

The server's `worker_rpc_timeout` (`config/server.toml`, or `METRL_WORKER_RPC_TIMEOUT`) caps how long a server waits for one worker call. Its default is `30`, and the minimum is `30`. Raise it for long-context evaluation or large checkpoint transfers, keeping `worker_rpc_timeout + 340` below `sweep.grace`.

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
| `lora_backend` | `"csgmv"` | `"csgmv"` (default), `"triton_v2"` (auto-pairs `moe_runner_backend = "lora_triton"` on MoE bases), or `"torch_native"` (auto-selected when `kl0 = true`) |
| `moe_runner_backend` | unset | Optional SGLang MoE runner override; must match `lora_backend` constraints |
| `kl0` | `false` | Opt-in bitwise train-inference parity on dense, standard MoE, GDN hybrid, and Qwen4 BF16 bases with `tp_size = 1` and `dp_size = 1`. Enables SGLang deterministic inference, defaults `attention_backend = "fa4"` and `lora_backend = "torch_native"`, sets BF16 KV cache and QSA indexer dtypes on Qwen4, rejects `routing_replay = true` and custom `moe_runner_backend`, and loads `metrl.engines.sglang.kl0` subprocess hooks. |
| `routing_replay` | `false` | Opt-in MoE Rollout Routing Replay (R3): enables SGLang `enable_return_routed_experts` on MoE bases and stores per-sequence `MRR1` `int16` expert indices under `orgs/{org_id}/routing/{sequence_id}.bin` (swept automatically after `sweep.grace`); harmlessly ignored on dense bases |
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
  `qwen4_exp`, host-RAM offload of the frozen 38 GiB PLE n-gram table (shared across
  local SPMD ranks via Linux `memfd_create` with async H2D prefetch overlapping Layer 0),
  `MultiLoRAGroupedExpertLinear` with `TE grouped_tensor` / `torch._grouped_mm`
  single-slot fast paths, linear-time Triton block-sparse QSA (`qsa.py`), post-wrap
  non-GEMM fusions (including 64-bit Triton HyperConnection `_inject`, grouped RMSNorm,
  and length-invariant GDN `l2norm`), long-context multi-threaded host-RAM boundary
  offloading and token-chunked MoE MLP (`offload.py`), dynamic `CP = WORLD_SIZE` up to
  1M tokens on 4 GPUs (`spmd/cp.py`), and SGLang external
  `Qwen4ExpForConditionalGeneration` LoRA + FP32 router parity.

### Full-Stack Real-Dataset Benchmarks (4 GPUs, 148 BF16 TFLOPS/GPU)

Measured end to end through the full Metrl stack (Tinker SDK -> HTTP API -> Postgres +
CDC -> gRPC -> `engines/megatron`, `bfloat16` base, `r = 16`, `grad_clip_norm = 1.0`,
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, zero errors / zero OOM retries;
throughput includes both `forward_backward` and `optim_step`):

| Model | Dataset & Workload | Mode & Key Settings | Throughput | `optim_step` | Peak VRAM / GPU | GPU Util |
| --- | --- | --- | --- | --- | --- | --- |
| `Qwen/Qwen4-35B-A3B` | `aimar00/OpenFrontier-10K` full epoch (10,051 rows, 50.53M tok, max 66.4k, 203 steps) | 4-GPU SPMD (`shard_base = true`), `pack_max_tokens = 24576` | 13,288 tok/s (step p50 14,746, p90 17,033) | 23.6 ms med (GPU) | 115.1 GiB | 100% med / 97.3% mean |
| `Qwen/Qwen4-35B-A3B` | `zai-org/LongAlign-10k` SFT (5.2k–62.6k, p50 11.8k, 50 steps / 762 rows / 12.53M tok) | 4-GPU SPMD (`shard_base = true`), `pack_max_tokens = 16384`, `cp_min_tokens = 65536` | 10,411 tok/s (step p50 10,670, peak 13,013) | 23.4 ms med (GPU) | 118.6 GiB | 98.4% med / 97.9% mean |
| `Qwen/Qwen4-35B-A3B` | `zai-org/LongBench-v2` QA (11.4k–1M, p50 121.8k, 42/57 dynamic CP, 22 steps / 10.30M tok) | 4-GPU SPMD (`shard_base = true`), `pack_max_tokens = 16384`, `cp_min_tokens = 65536` | 10,735 tok/s (step p50 10,771, 1M steps 10,621–10,699) | 23.6 ms med (GPU) | 137.5 GiB | 94.9% med / 93.7% mean |

With `shard_base = true` on 4 GPUs, frozen decoder weights drop from `63.36 GiB` to
`15.84 GiB/GPU` on `Qwen/Qwen4-35B-A3B` (40 layers) and from `45.36 GiB` to
`11.34 GiB/GPU` on `Qwen/Qwen3.8-27B` (128 layers). PEFT `AdapterWeights` transfer in
`bfloat16` end to end (halving `Qwen4-35B-A3B` `r = 16` adapter payloads from 3.52 GiB to
1.76 GiB while keeping `save_state` / `load_state` in FP32).

### MoE Rollout Routing Replay (R3)

On large MoE checkpoints such as `Qwen/Qwen4-35B-A3B` (40 layers x 256 experts, top-8),
BF16 rounding between SGLang decode and Megatron prefill/THD training flips router top-k
choices and creates `mean |Δlogp| = 0.20-0.50` (`max 2.3-7.9`). To close that gap:

1. Enable `routing_replay = true` under `[engine.sglang]` on sampler workers. SGLang
   captures `[P + G - 1, num_layers, topk]` expert IDs (including `num_samples > 1`
   RadixCache prefix hits) and the Rust worker writes each sequence to
   `orgs/{org_id}/routing/{sequence_id}.bin` before returning `SampledSequence.sequence_id`.
2. Attach Tinker `Datum.with_provenance(model_input=..., loss_fn_inputs=...)` using
   `PromptProvenanceSpan` and `SampledProvenanceSpan` referencing `sequence_id`.
3. Megatron trainers resolve those tenant-scoped objects before acquiring the worker
   gate, split replayed and plain datums into separate THD packs (in both 1-GPU and SPMD
   workers), and replay the recorded expert IDs across every non-MTP `TopKRouter` under
   `REPLAY_FORWARD` (compatible with `AdaptiveRecompute` activation checkpointing).

Full-stack verification on `Qwen/Qwen4-35B-A3B` (`metrl-server` + Megatron 1-GPU /
2-GPU SPMD + SGLang, BF16, 128-token RL rollouts and trained LoRA updates) reduces
`|logprob_megatron - logprob_sglang|` from `mean 0.20-0.50 / max 2.3-7.9` to
`mean 0.02-0.05 / p50 0.0001-0.03 / p95 0.08-0.19` (~9-13x mean reduction), with ~2.5%
`forward_backward` overhead. Per-sequence routing objects under
`orgs/{org_id}/routing/` are reclaimed automatically after `sweep.grace`; when a training
task consumes provenance spans, Metrl persists its resolved batch routing snapshot beside
`input.pb` (`routing.bin`, retained by `retained.tasks` until the next auto checkpoint
covers `seq`) so trainer crash replay remains deterministic even after the original
sequence object expires.

### Bitwise train-inference parity (KL0)

Set `kl0 = true` under both `[engine.megatron]` and `[engine.sglang]` to match Megatron
and SGLang logprobs bit for bit with zero difference across dense, standard MoE, GDN
hybrid (`Qwen3.5` / `Qwen3.8`), and Qwen4 BF16 models. Shared bitwise-exact Triton
forward kernels (`moe`, `gdn`, `qsa`) live in `crates/py/metrl/kl0` (`metrl.kl0`) and
startup architecture validation is shared via `metrl.worker.hf.validate_kl0_base`.

On Megatron trainers, `kl0 = true` enables Megatron-Core batch-invariant Triton GEMMs
and reductions, disables `@jit_fuser` / TorchDynamo before importing batch-invariant
kernels so Inductor fast-math fusion never alters elementwise ops (such as gated
attention output sigmoid), and selects FlashAttention 4 (`flash_attention_version = 4`).
It disables fused RoPE, SwiGLU, GDN fusions, and MoE router fusion, skips fused
`torch.addmm` in dense LoRA, runs standard MoE expert base and LoRA projections through
the shared fixed-tile (`64x128x64`) batch-invariant Triton grouped GEMM (`kl0_moe.py` +
`metrl.kl0.moe`), runs Gated DeltaNet layers through the shared fixed-order
4-tap FP32 causal conv1d, L2 norm, and FP32-state recurrent delta-rule kernels
(`kl0_gdn.py` + `metrl.kl0.gdn`) restoring exact HF `linear_attn.norm.weight`
and FP32 `A_log`, runs Qwen4 QSA layers (`qsa.py` + `metrl.kl0.qsa`) through
tie-free `int64` top-k block selection and a unified `QG = 1` fixed-tile Triton forward
kernel, aligns MoE router precision to BF16 logits with FP32 softmax and BF16
probabilities, skips R3 routing replay hooks, defaults `cp_min_tokens` to `0` (rejecting
explicit `cp_min_tokens > 0`), and requires zero drift in packed THD probes. Multi-GPU
`torchrun` SPMD data parallelism (`WORLD_SIZE > 1` with `shard_base = true` and
`tp_size = pp_size = ep_size = 1`) works directly under `kl0 = true`.

On SGLang samplers, `kl0 = true` turns on `enable_deterministic_inference`, defaults
`attention_backend` to `"fa4"` and `lora_backend` to `"torch_native"`, forces FP32
Mamba/GDN recurrent state on linear-attention bases and BF16 KV cache and QSA indexer
dtypes on Qwen4 bases, and rejects `routing_replay = true` because KL0 produces
identical expert routing without R3 overhead. It loads `metrl.engines.sglang.kl0`
through `SGLANG_EXTERNAL_MODEL_PACKAGE` so SGLang's scheduler subprocess installs parity
hooks before model creation and CUDA graph capture. Those hooks align BF16 residual
addition, RMSNorm / GemmaRMSNorm, native RoPE and M-RoPE, native SwiGLU, gated full
attention (`kl0/hooks.py`), max-rank-spaced batch-invariant `torch_native` LoRA across
eager prefill, decode CUDA graphs, and pruned/chunked `lm_head` passes (`kl0/lora.py`),
MoE layers (`kl0/moe.py` + `metrl.kl0.moe`, including gated shared experts),
Gated DeltaNet layers (`kl0/gdn.py` + `metrl.kl0.gdn`), and Qwen4 layers
(`kl0/qwen4.py` + `metrl.kl0.qsa`: HyperConnections grouped RMSNorm and eager
`GatedResidual`, PLE grouped RMSNorm and 4-tap FP32 dilated causal conv, tie-free `int64`
QSA indexer top-k, and the unified `QG = 1` QSA forward kernel).

KL0 supports dense, bias-free SiLU softmax MoE (including `qwen2_moe` with gated shared
experts), GDN hybrid (`qwen3_5*`), and Qwen4 (`qwen4*`) BF16 models with
`tp_size = pp_size = ep_size = 1` and `cp_min_tokens = 0` on Megatron (1-GPU or SPMD DP)
and `tp_size = 1`, `dp_size = 1` on SGLang. Both engines reject quantized checkpoints,
MLA, logit softcapping, active sliding-window attention, non-SiLU activations, grouped
MoE routing (`> 1`), non-softmax MoE scoring, router or expert bias, non-4-tap or biased
GDN convs, and multi-KV-head QSA indexers at startup via `validate_kl0_base` when
`kl0 = true`.

## GPU End-to-End Tests

`just test-gpu` runs discovered engine unit tests (`engines/megatron/tests` and
`engines/sglang/tests`) followed by `tests/gpu/` through the real Tinker SDK
(CPU-only KL0 validation and safetensors-index tests run under `just test` in
`tests/test_registry.py`):

- `tests/gpu/test_disaggregated.py`: disaggregated `metrl-server` + 1-GPU Megatron trainer +
  SGLang sampler (LoRA training, all RL losses, trainer/sampler logprob parity,
  concurrent multi-tenant adapters, and cooperative cancellation).
- `tests/gpu/test_spmd.py`: N-GPU `torchrun` SPMD Megatron trainer (`shard_base = true`)
  vs 1-GPU reference (same-pack and mixed-batch numerical parity, bidirectional 1-GPU <->
  N-GPU `save_state`/`load_state` and `load_adapter` portability, multi-RPC accumulation
  with dummy waves, partial `lora_layers`, `gspo` zero-chunk lockstep, and multi-tenant
  LRU slot + optimizer offload).
- `tests/gpu/test_kl0.py`: disaggregated Megatron trainer and SGLang sampler with
  `kl0 = true` across dense (`Qwen/Qwen3-0.6B`), standard MoE (`Qwen3MoeForCausalLM`),
  GDN hybrid MoE (`Qwen3_5MoeForCausalLM`), Qwen4 (`Qwen4ExpForConditionalGeneration`
  with HyperConnections, PLE, GDN, and block-sparse QSA above budget), and 2-GPU
  `torchrun` SPMD DP (`shard_base = true`). Verifies exact zero-diff logprob parity
  across bare base, trained multi-LoRA, 2-D top-K cross-entropy, odd-rank and
  layer-toggle adapters, concurrent mixed-adapter CUDA-graph decode, variable-length
  THD packing, and 2,200-token sequences.

```sh
# Default: Qwen/Qwen3-0.6B on GPUs 0..3
just test-gpu

# Example: local Qwen4-35B-A3B checkpoint
METRL_GPU_BASE=Qwen/Qwen4-35B-A3B \
METRL_GPU_BASE_PATH=/path/to/Qwen4-35B-A3B \
METRL_SGLANG_TRUST_REMOTE_CODE=1 \
METRL_PACK_MAX_TOKENS=16384 \
just test-gpu
```

Engine-level unit and 2-GPU distributed tests under `engines/megatron/tests/` and
`engines/sglang/tests/` can also be run directly (1-GPU unit tests also run under
`just test-gpu`, honoring `METRL_MEGATRON_VENV`, `METRL_SGLANG_VENV`, `METRL_TRAINER_GPU`,
and `METRL_SAMPLER_GPU`; 2-GPU `torchrun` SPMD tests run separately):

```sh
# KL0 kernel and hook unit tests (1 GPU)
CUDA_VISIBLE_DEVICES=0 .venv-megatron/bin/python -m unittest engines/megatron/tests/test_kl0.py -v
CUDA_VISIBLE_DEVICES=0 .venv-sglang/bin/python -m unittest engines/sglang/tests/test_kl0.py -v

# QSA Triton kernels, fusions, and boundary offload parity (1 GPU)
CUDA_VISIBLE_DEVICES=0 .venv-megatron/bin/python -m unittest engines/megatron/tests/test_qsa.py -v

# SPMD bus, DP planner, and 2-GPU sharder + CP invariants
.venv-megatron/bin/python -m unittest discover -s engines/megatron/tests -p 'test_spmd.py' -v
CUDA_VISIBLE_DEVICES=0,1 .venv-megatron/bin/torchrun --standalone --nproc_per_node=2 \
  engines/megatron/tests/test_spmd.py
```

Key test environment variables:

| Variable | Default | Purpose |
| --- | --- | --- |
| `METRL_GPU_BASE` | `Qwen/Qwen3-0.6B` | Advertised base model name |
| `METRL_GPU_BASE_PATH` | unset | Local checkpoint directory (avoids Hub download) |
| `METRL_GPU_MOE_BASE` | `Qwen/Qwen3-MoE-KL0-Test` | Advertised standard MoE base name for `test_kl0.py` |
| `METRL_GPU_MOE_BASE_PATH` | unset | Optional local standard MoE checkpoint directory (synthesizes a 4-layer `Qwen3MoeForCausalLM` checkpoint when unset) |
| `METRL_GPU_QWEN35_MOE_BASE` | `Qwen/Qwen3.5-MoE-KL0-Test` | Advertised GDN hybrid MoE base name for `test_kl0.py` |
| `METRL_GPU_QWEN35_MOE_BASE_PATH` | unset | Optional local GDN hybrid MoE checkpoint directory (synthesizes a 4-layer `Qwen3_5MoeForCausalLM` checkpoint when unset) |
| `METRL_GPU_QWEN4_BASE` | `Qwen/Qwen4-KL0-Test` | Advertised Qwen4 base name for `test_kl0.py` |
| `METRL_GPU_QWEN4_BASE_PATH` | unset | Optional local Qwen4 checkpoint directory (synthesizes a 4-layer `Qwen4ExpForConditionalGeneration` checkpoint with GDN, QSA, PLE, and HyperConnections when unset) |
| `METRL_MEGATRON_VENV` | `.venv-megatron` | Trainer virtualenv path |
| `METRL_SGLANG_VENV` | `.venv-sglang` | Sampler virtualenv path |
| `METRL_TRAINER_GPU` / `METRL_SAMPLER_GPU` | `0` / `1` | CUDA device IDs for `test_disaggregated.py` and `test_kl0.py` |
| `METRL_SPMD_GPUS` | first 4 GPUs | Comma-separated CUDA device IDs for `test_spmd.py` and SPMD cases in `test_kl0.py` |
| `METRL_PACK_MAX_TOKENS` | `4096` | Megatron THD packing budget during tests |
| `METRL_SGLANG_LORA_BACKEND` | `csgmv` | SGLang LoRA backend (`csgmv` or `triton_v2`) |
| `METRL_SGLANG_MOE_RUNNER_BACKEND` | unset | Optional SGLang MoE runner override |
| `METRL_SGLANG_TRUST_REMOTE_CODE` | `false` | Pass `trust_remote_code = true` to SGLang |
| `METRL_GPU_STARTUP` | `300` (`360` SPMD) | Worker startup timeout in seconds |

## Known GPU Engine Boundaries

- **SPMD model parallelism (`tp_size`, `pp_size`, `ep_size > 1`)**: SPMD workers scale
  single models via `DP = WORLD_SIZE` with frozen-base layer sharding, ZeRO-2
  GPU-sharded LoRA AdamW, and dynamic contiguous `CP = WORLD_SIZE` on supported mRoPE
  QSA + GDN + PLE models (`cp_min_tokens`); TP/PP/EP > 1 (and CP on non-QSA models)
  are deferred to later phases.
- **SGLang `prompt_alt_tokens_k`**: requests setting `prompt_alt_tokens_k > 0` return a
  user error on SGLang until upstream exposes prompt-position alternative token sampling.
- **SGLang token-id `stop` lists**: SGLang 1.0 keeps the base model's EOS tokens as stops
  even when explicit `stop` token IDs are supplied (`ignore_eos` also disables
  `stop_token_ids` in SGLang 1.0).
- **Model-parallel / CP KL = 0 and FP8 frozen-base GEMMs.** KL0 (`kl0 = true`) provides
  bitwise logprob parity on dense, standard MoE, GDN hybrid, and Qwen4 BF16 bases with
  `tp_size = pp_size = ep_size = 1` and `cp_min_tokens = 0` (including multi-GPU SPMD DP
  with `shard_base = true`). Rollout Routing Replay closes non-KL0 MoE router divergence
  to dense BF16 parity. Bitwise KL = 0 under context parallelism (`cp_min_tokens > 0`),
  `tp_size > 1`, MLA, sliding-window attention, grouped/biased MoE, and FP8 frozen-base
  GEMMs remains deferred.
