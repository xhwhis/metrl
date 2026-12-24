# 0019. Production GPU engines (Megatron trainer and SGLang sampler)

## Context

Metrl previously had two engines: `mock` for deterministic tests and `mlx` for Apple
silicon. Production RL training and sampling on NVIDIA GPUs needs:

- A trainer that handles large dense and MoE models with multi-tenant LoRA (including
  `lm_head` / unembedding LoRA), all Tinker 0.43 RL losses, activation checkpointing,
  and memory-bounded long-sequence unembedding.
- A sampler that serves high-throughput continuous batching with dynamic in-memory
  multi-LoRA (including `lm_head` LoRA), prompt and sample logprobs, top-K logprobs,
  target prompt logprobs, and instant cancellation.
- Decoupled trainer and sampler processes that register the exact same `Base` metadata
  (`revision`, `arch`, `tokenizer_id`, `max_context_length`, `max_lora_rank`,
  `lora_modules`) against `metrl-server` without sharing a Python environment.

## Decision

- Implement two separate GPU engine packages under `engines/`, matching Metrl's
  role-disaggregated worker architecture:
  - `engines/megatron` (`metrl.engines.megatron`): trainer-only worker built on
    `Megatron-Core 0.21` + `Megatron-Bridge 0.8` + `Transformer Engine 2.22`.
  - `engines/sglang` (`metrl.engines.sglang`): sampler-only worker built on
    `SGLang 1.0.1`.
- Keep both GPU engines outside the root `uv.lock` workspace and install them in
  separate Python 3.12 virtual environments (via `scripts/install_megatron.sh`,
  `scripts/install_sglang.sh`, and `docker/Dockerfile.{megatron,sglang}`), because
  SGLang 1.0.1 (`torch 2.15`, `transformers 5.19`) and Megatron-Bridge 0.8
  (`torch 2.15`, `transformers 5.23`) have incompatible dependency pins.
  Lower `requires-python` on `metrl`, `engines/mock`, and `engines/mlx` to `>=3.12`
  so the same `metrl._core` wheel builds for both Python 3.12 GPU workers and Python
  3.14 local/CI environments.
- Share base-model inspection in `python/metrl/worker/hf.py` (`inspect_hf_base`), a
  pure-stdlib reader of Hugging Face `config.json` (including nested `text_config` on
  multimodal checkpoints such as Qwen3.5/Qwen3.8/Qwen4 VLMs) and `.safetensors` headers
  that computes the deterministic `blake2b` `revision` and PEFT `lora_modules` map
  (preserving `model.language_model.layers.*` keys verbatim via `layer_prefix`,
  falling back from `lm_head` to tied `embed_tokens.weight`, covering Gated DeltaNet
  `linear_attn` projections `in_proj_qkv`/`in_proj_z`/`out_proj`, shared MoE experts
  `mlp.shared_expert.*`, and 3-D packed routed MoE expert projections
  `mlp.experts.{gate_up_proj,down_proj}` with `num_experts` alongside standard attention
  and MLP modules).
  Both `engines/megatron` and `engines/sglang` call `inspect_hf_base` so trainers and
  samplers advertise byte-identical `Base` descriptors (ADR 0013).
- In `engines/megatron`:
  - Wrap the frozen Megatron language `GPTModel` (unwrapped from VLM wrappers when
    present, disabling unused MTP layers via `mtp_num_layers = None` and supporting 3D
    M-RoPE position IDs when `provider.position_embedding_type == "mrope"`) with
    Megatron-Bridge `MultiLoRA` (up to `max_lora_rank`, `gpu_slots` slots, optional
    `output_layer` when `unembed_lora = true`, `gradient_accumulation_fusion = false` for
    wheel-only deployments without APEX).
  - Keep each tenant model's FP32 master LoRA weights (`a`, `b`), FP32 AdamW moments,
    and pending gradients in host memory — updating weights and moments in place via
    single-pass fused CPU AdamW (`torch._fused_adamw_`) on a dedicated single-thread
    optimizer executor (`metrl-optim`) and running multi-GiB CPU weight initialization,
    adapter export, and checkpoint serialization/deserialization (`create_model` init,
    `save_weights_for_sampler`, `save_state`, `load_state`, `load_adapter`) on a
    separate single-thread CPU I/O executor (`metrl-io`), both decoupled from GPU
    `ComputeThread` and guarded by per-`model_id` serialization (event-loop and
    thread-level for cancellation safety) plus a leaf metadata lock over `_models`,
    `_model_locks`, `_grad_pool`, `_pin_cap`, `pending`, and `dirty_slot`, so another
    tenant's GPU forward/backward overlaps both host AdamW updates and checkpoint/export
    work on shared GPUs without oversubscribing OpenMP threads, pinned RAM, or transient
    serialization memory; recycling one contiguous flat
    host gradient slab (`FlatGradBuffer` in `transfer.py`) per base so `grad_clip_norm`
    runs a single flat `.dot()`, copying GPU gradients via paced 32 MiB `inflight = 1`
    async pinned D2H slices on a dedicated CUDA stream and `metrl-d2h` thread
    (`d2h_stream`, letting the GPU's DtoH Copy Engine drain between slices so another
    tenant's small MoE/THD DtoH copies never stall behind a monolithic multi-GiB DMA;
    capped to at most one in-flight GPU gradient slab per base via `_wait_prev_d2h` and
    guarded by `FlatGradBuffer.ready_future` so `optim_step` and host accumulation
    overlap the next tenant's forward pass) up to
    4 GiB FP32 (falling back to a 64 MiB double-buffered pinned staging pool into a
    pageable slab for larger ranks and multi-`forward_backward` accumulation so pinned
    host RAM stays bounded), and swapping active tenants onto GPU `MultiLoRA` slots with
    an LRU pool through 64 MiB double-buffered pinned staging pools so PCIe H2D DMA
    overlaps CPU FP32→BF16 conversion (prefetching updated weights asynchronously from
    `metrl-optim` on a dedicated `h2d_stream` into already-bound slots whenever
    `gpu_slots >= 2` and `single_slot` isolates slot reads, synchronized with GPU
    compute via per-slot CUDA events and eviction pinning), zeroing padded rank slices
    (`rank < max_lora_rank`) and disabling unselected `LoraLayers` groups via zero
    `alpha`.
  - Run a sync-free single-backbone chunked unembedding VJP when a sequence exceeds
    `score_chunk_size` and load-time parity confirms `post_process=False` plus
    `output_layer` matches full `forward_logits` (checking chunk activity from host
    `Example.active_tokens`, accumulating scalar losses on GPU in FP64, combining
    scoring and VJP in a single `output_layer` pass for token-additive losses via fused
    `-F.cross_entropy`, keeping the two-pass path with a single batched chunk-activity
    transfer for sequence-coupled `gspo`, and reading scalars and concatenated logprobs
    back to CPU once before enqueueing async gradient D2H so the small pageable readback
    never queues behind the multi-GiB pinned gradient DMA on the Copy Engine),
    accumulating microbatch gradients into one contiguous FP32 GPU slab before copying
    once to host memory.
  - Install a per-base single-active-slot `MultiLoRA` fast path (`single_slot.py`) on
    single-GPU (`tp_size == ep_size == 1`) workers that bypasses inactive-slot
    `torch.stack`, per-layer `repeat_interleave` stream syncs, and MoE `(slot, expert)`
    re-sorting, slices active ranks (8-aligned for SM90 BF16 grouped GEMMs) so
    `max_lora_rank = 64` fits 256-expert MoE checkpoints without OOM, applies LoRA
    `alpha / rank` scaling on the rank-`r` intermediate before `lora_B` instead of the
    full `[M, out_dim]` output, packs frozen
    bias-free `TEGroupedLinear` expert weights (`weight0..weight{E-1}`) layer-by-layer
    into contiguous `(E, out, in)` BF16 buffers (zero net VRAM delta), and dispatches
    MoE grouped GEMMs with bit-exact parity: `TE grouped_tensor` (`cuBLASLt`, zero
    `Fp8Padding`, pure GPU offsets) for low-rank MoE LoRA (`A`/`B`) and small-token
    frozen base (`<= 64` tokens/expert), `torch._grouped_mm` for larger frozen-base
    microbatches sharing the same packed buffer, a per-instance
    `MoEAlltoAllTokenDispatcher` + `TEGroupedMLP` bypass that skips both the redundant
    identity `[0..E-1]` `sort_chunks_by_idxs` split+cat round trip and the GPU→CPU→GPU
    `tokens_per_expert` DtoH/H2D round trip when `ep_size == tp_size == 1`,
    `moe_expert_capacity_factor` is unset, and both `linear_fc1` and `linear_fc2` use
    packed GPU offsets, per-instance sync-free GDN `_resolve_cu_seqlens` checks backed
    by host-validated `SingleSlotRoute.thd_context`, a `QwenSparseSelfAttention`
    `_can_skip_indexer` THD check bounded by host `packed_seq_params.max_seqlen_q` so
    packed short documents skip redundant `QSAIndexer` runs and stream syncs, and async
    `metrl-ple` host n-gram lookup + pinned H2D prefetch (`PlePrefetcher` in `qwen4.py`)
    overlapping Layer 0 on Qwen4 PLE bases.
  - Install post-wrap non-GEMM operator fusions (`fusions.py`) on CUDA bases: enable
    Megatron-Core and Transformer Engine built-in `bias_activation_fusion` (Triton
    SwiGLU on dense `MLP`, `SharedExpertMLP`, and `TEGroupedMLP`), `moe_router_fusion`
    (TE fused top-k routing on `TopKRouter`), and post-wrap `moe_permute_fusion` (TE
    fused permute/unpermute on every `BaseMoELayer` whose `MoEAlltoAllTokenDispatcher`
    and `MultiLoRAGroupedExpertLinear` wrappers were taken over by `single_slot.py` with
    GPU-resident `tokens_per_expert`, pre-warming TE's `hidden_size`-keyed Triton
    permutation autotuner at `T=4096` before startup probes) across all per-layer config
    objects, and install per-instance `@torch.compile` kernels with token-dim-only
    `torch._dynamo.mark_dynamic(t, 0)` (pre-warmed at startup at large sequence hints
    so Inductor picks SM90 vectorized Triton block sizes without variable-shape
    recompilations or cold compile delays on the first live RPC) for Qwen4
    HyperConnection `_inject`, HyperConnection `mix_residual_streams`, and
    `Qwen4ExpGatedDeltaNet._apply_gated_norm` fused RMSNorm+sigmoid.
  - Support optional variable-length THD microbatch packing (`pack_max_tokens`, default
    `0` disabled): greedy first-fit-decreasing bin packing by token length builds
    `PackedSeqParams(qkv_format="thd")` packs (with host-precomputed `seq_idx` avoiding
    CUDA `repeat_interleave` syncs, per-doc reset M-RoPE/RoPE positions, and chunked
    unembedding across mixed 1-D/2-D targets and per-example `gspo`),
    verified at load time by `probe_packed_thd`. Whenever deterministic algorithms are
    enabled (MoE models and `pack_max_tokens > 0`), set
    `torch.utils.deterministic.fill_uninitialized_memory = False` so deterministic CUDA
    kernels stay active without NaN-filling freshly allocated buffers. Whenever
    `pack_max_tokens > 0`, select `AttnBackend.flash` so Transformer Engine uses
    FlashAttention (`~0.22 GiB` backward workspace, NaN-free on short packed sequences)
    instead of cuDNN's THD backward (`~16 GiB` deterministic workspace on MoE and NaN
    `dK`/`dV` on short `head_dim = 256` packs).
  - Support hybrid Gated DeltaNet + gated-attention models (such as Qwen3.8-27B):
    detect `provider.attention_output_gate` when splitting/fusing `linear_qkv` into
    `q_proj` (`2 * num_heads * head_dim`) plus `k_proj`/`v_proj`; on `linear_attn`
    `in_proj`, zero the trailing `in_proj_b`/`in_proj_a` scalar-gate gradient rows on GPU
    before CPU transfer and AdamW (keeping those weight rows exact
    zero so exported adapters target only `in_proj_qkv` and `in_proj_z` with shared
    `lora_A`).
  - Export PEFT `AdapterWeights` directly from each model's FP32 CPU master weights
    (`export_weights_to_peft`, splitting fused `linear_qkv` per KV head group,
    `linear_fc1`, and `linear_attn.in_proj` while asserting trailing `in_proj_b`/
    `in_proj_a` rows stay zero) on `metrl-io` in `bfloat16` (matching GPU slot and
    SGLang sampler execution precision while halving object-store and IPC payload size;
    `save_state`/`load_state` stay FP32 for master weights and AdamW moments), avoiding
    GPU slot binding/eviction and `ComputeThread` stalls. Multi-GiB CPU tensor
    copies across the Rust/Python boundary use `TensorData.from_buffer` and
    `TensorData.copy_into`, which release the Python GIL (`py.detach`) around the
    C-contiguous buffer copy so `save_weights_for_sampler`, `save_state`, `load_state`,
    and `load_adapter` do not stall GPU kernel dispatch on `ComputeThread`. Import PEFT adapters
    (accepting both `bfloat16` and `float32`) back into FP32 master weights for fused
    `linear_qkv` (interleaved per KV head group), `linear_fc1`, and `linear_attn.in_proj`
    (zero-padding `in_proj_b`/`in_proj_a`), rejecting adapters whose fused `lora_A`
    matrices differ rather than silently dropping weights.
  - Support packed 3-D routed MoE models (including `Qwen/Qwen4-35B-A3B` via thin
    `qwen4_moe` -> `qwen4_exp` config/bridge aliases in `qwen4.py`, host-RAM offload of
    the frozen 38 GiB PLE n-gram table before weight streaming, `moe_permute_fusion =
    false` at `MultiLoRA` wrap time (enabled post-wrap on single-slot `tp = ep = 1`
    layers by `fusions.py`) with aux loss disabled and deterministic `index_add_`
    unpermute fallback, 3-D
    `MultiLoRAGroupedExpertLinear` tensors `[num_experts, r, in]` /
    `[num_experts, out, r]`, capping default `gpu_slots` (and explicit `gpu_slots` when
    `tp_size > 1` or `ep_size > 1`) to `gpu_slots * local_experts <= 1023` to stay
    within PyTorch CUDA `torch._grouped_mm`'s group limit while exempting single-GPU
    `tp = ep = 1` runs whose single-active-slot fast path runs `local_experts` groups
    per grouped GEMM regardless of `gpu_slots`).
  - Phase 1 runs dense, hybrid-linear-attention, and packed-MoE models in `bfloat16` on
    one single-GPU trainer process per GPU (`tp_size = pp_size = ep_size = 1`) with
    single-rank NCCL; multi-GPU SPMD (`tp_size > 1` / `pp_size > 1` / `ep_size > 1`) is
    deferred to Phase 2.
- In `engines/sglang`:
  - Run `SglangSampler.sample` directly on the worker's `uvloop` event loop (not on
    `ComputeThread`) so SGLang continuously batches across orgs while Rust's worker
    `Gate` enforces deficit round-robin fairness; offload adapter tensor loading
    (accepting both `bfloat16` and `float32` via GIL-free `TensorData.copy_into`,
    streaming directly into target-dtype CPU tensors without an intermediate FP32 dict)
    and serialization to `ComputeThread` so `uvloop` stays responsive. On hybrid Gated
    DeltaNet checkpoints, fuse matching HF `linear_attn.in_proj_qkv` and
    `linear_attn.in_proj_z` LoRA tensors (which must share `lora_A` and compatible 2D
    `lora_B` shapes) into SGLang's `in_proj_qkvz` module, rejecting mismatches as user
    errors. Default to `lora_backend = "csgmv"` across all bases; on MoE checkpoints,
    enable `disable_shared_experts_fusion` so LoRA attaches to `shared_expert.*` and
    routed `experts.*` stays sized to `num_experts`, and automatically pair
    `moe_runner_backend = "lora_triton"` when `lora_backend = "triton_v2"` is configured
    without an explicit MoE runner (rejecting mismatched `lora_*` / `triton_v2` pairings).
    On Qwen4 (`qwen4`/`qwen4_moe`/`qwen4_exp`), register an external
    `Qwen4ExpForConditionalGeneration` subclass via `SGLANG_EXTERNAL_MODEL_PACKAGE` that
    exposes LoRA hooks, disables `fused_hc_mix` (whose GPU atomics make greedy decoding
    non-deterministic on short prompts and decode steps), and in unquantized BF16 mode
    disables synthetic `kv_fp4_quant` round-trips and computes MoE router logits in FP32
    to match Megatron-Bridge.
  - Manage in-memory LoRA adapters via `SglangAdapterCache`, a reference-counted LRU
    cache over `tokenizer_manager.load_lora_adapter_from_tensors` and
    `async_unload_lora_adapter` that owns eviction exclusively (leaving SGLang's
    host-side `max_host_loras` unbounded and rejecting `enable_lora_overlap_loading =
    true`, while configuring GPU slot count directly via `max_device_loras`), never
    unloads an in-flight adapter, and
    exposes an O(1) `has_adapter(key)` check.
  - Pass `sampling_defaults = "openai"` to `sglang.Engine` so checkpoint
    `generation_config.json` penalties or filters never silently alter Tinker
    sampling parameters, and require `dp_size = 1` (SGLang 1.0 dynamic LoRA does not
    support data-parallel replicas).
  - Upgrade Rust `Context` cancellation to `tokio_util::sync::CancellationToken` and
    expose `await ctx.wait_cancelled()` to Python so `CancelSample` triggers
    `tokenizer_manager.abort_request(rid=...)` without polling. SGLang's own `n > 1`
    gives each sample a random request id that no abort can name, so a request's
    `num_samples` go in as a batch of `n = 1` requests with ids of ours, after a
    prefill-only request that caches the prompt for them as SGLang's `n > 1` does.
  - Token-id `stop` lists keep the model's end-of-sequence tokens as stops, unlike
    MLX: SGLang 1.0's `ignore_eos` also disables `stop_token_ids`.
  - Synthesize a `CUDA_HOME` shim from pip-installed `nvidia-cu13` packages when the
    host lacks system `nvcc`, so SGLang's JIT LoRA/attention kernels compile cleanly.
  - Support `prompt_logprobs`, `prompt_logprobs_last_n`, `topk_prompt_logprobs`,
    `topk_sample_logprobs`, and `target_prompt_logprobs` (up to 256 unique target
    tokens per request via SGLang 1.0's flat `token_ids_logprob`). Reject
    `prompt_alt_tokens_k > 0` as a user error (`ValueError`) until upstream SGLang
    exposes prompt-position alternative token sampling.

## Alternatives

- `vLLM` as sampler: vLLM 0.35 disables `prompt_logprobs` whenever an adapter targets
  `lm_head`, which breaks RL on-policy scoring with unembedding LoRA.
- `PEFT + PyTorch` trainer instead of Megatron-Bridge: simpler install, but cannot
  scale to Megatron TP/PP/EP and MoE models without rewriting the trainer layer.
- Single combined venv for trainer and sampler: impossible without forking upstream
  `torch` and `transformers` pins, and couples compute lifecycles unnecessarily since
  Metrl already disaggregates `roles = ["trainer"]` and `roles = ["sampler"]`.

## Consequences

- Operators run disaggregated GPU workers (`config/worker-megatron.toml` and
  `config/worker-sglang.toml`) in separate venvs or containers; CPU CI and macOS MLX
  builds remain completely unaffected.
- `tests/test_gpu.py` (invoked by `just test-gpu`) exercises the full disaggregated
  trainer + sampler stack against `metrl-server` on real NVIDIA GPUs.
