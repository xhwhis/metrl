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
  `scripts/install_sglang.sh`, and `docker/{megatron,sglang}.Dockerfile`), because
  SGLang 1.0.1 (`torch 2.15`, `transformers 5.19`) and Megatron-Bridge 0.8
  (`torch 2.15`, `transformers 5.23`) have incompatible dependency pins.
  Pin `.python-version` to `3.12` and keep `requires-python = ">=3.12"` on `metrl`,
  `engines/mock`, and `engines/mlx` so local, CI, and GPU workers share one Python 3.12
  runtime.
- Share base-model inspection in `crates/py/metrl/worker/hf.py`
  (`inspect_hf_base`), a
  pure-stdlib reader of Hugging Face `config.json` (including nested `text_config` on
  multimodal checkpoints such as Qwen3.5/Qwen3.8/Qwen4 VLMs) and `.safetensors` headers
  that computes the deterministic `blake2b` `revision` and PEFT `lora_modules` map
  (preserving `model.language_model.layers.*` keys verbatim via `layer_prefix`,
  falling back from `lm_head` to tied `embed_tokens.weight`, covering Gated DeltaNet
  `linear_attn` projections `in_proj_qkv`/`in_proj_z`/`out_proj`, shared MoE experts
  `mlp.shared_expert.*`, and routed MoE expert projections (both 3-D packed
  `mlp.experts.{gate_up_proj,down_proj}` and contiguous unpacked per-expert 2-D
  `mlp.experts.{0..E-1}.{gate_proj,up_proj,down_proj}.weight`, normalized into canonical
  3-D `mlp.experts.{gate_up_proj,down_proj}` descriptors with `num_experts`) alongside
  standard attention and MLP modules).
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
    capped to at most one in-flight GPU gradient slab per base via `_wait_prev_d2h`
    so `optim_step` and host accumulation overlap the next tenant's forward pass) up to
    4 GiB FP32 (falling back to a 64 MiB double-buffered pinned staging pool into a
    pageable slab for larger ranks and multi-`forward_backward` accumulation so pinned
    host RAM stays bounded), and swapping active tenants onto GPU `MultiLoRA` slots with
    an LRU pool through 64 MiB double-buffered pinned staging pools so host-to-device DMA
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
    all `tp_size == ep_size == 1` workers (both 1-GPU and multi-GPU SPMD) that bypasses
    inactive-slot
    `torch.stack`, per-layer `repeat_interleave` stream syncs, and MoE `(slot, expert)`
    re-sorting, slices active ranks (8-aligned for BF16 grouped GEMMs) so
    `max_lora_rank = 64` fits 256-expert MoE checkpoints without OOM, applies LoRA
    `alpha / rank` scaling on the rank-`r` intermediate before `lora_B` instead of the
    full `[M, out_dim]` output, packs frozen
    bias-free `TEGroupedLinear` expert weights (`weight0..weight{E-1}`) layer-by-layer
    into contiguous `(E, out, in)` BF16 buffers (zero net VRAM delta), and dispatches
    MoE grouped GEMMs with bit-exact parity: `TE grouped_tensor` (`cuBLASLt`, zero
    `Fp8Padding`, pure GPU offsets) for low-rank MoE LoRA (`A`/`B`, accumulating `lora_B`
    directly into the freshly allocated frozen `base_out` via `accumulate=True` to avoid
    separate 400+ MiB temporaries and BF16 add kernels; dense `MultiLoRALinear` uses
    `torch.addmm` similarly) and frozen base up to `_TE_BASE_MAX_TOKENS_PER_EXPERT = 1024`
    tokens/expert, `torch._grouped_mm` above that threshold sharing the same packed
    buffer, a per-instance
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
  - Keep at most one active FP32 gradient slab resident in VRAM per base across
    back-to-back `forward_backward` RPCs for the same model, eliminating redundant
    multi-GiB GPU→CPU copies and host `.add_()` passes during multi-RPC gradient
    accumulation. On `optim_step` (from `metrl-optim`), `forward()`, or when another
    tenant runs on the same base, detach the GPU slab atomically and flush it
    asynchronously on `metrl-d2h` (`d2h_stream`, paced 32 MiB slices, masking
    unsupported GDN rows on GPU before transfer) so multi-tenant D2H/compute/AdamW/H2D
    overlap stays intact while VRAM never stacks two slabs.
  - Install per-pack adaptive selective activation checkpointing on every Megatron
    base after wrapping (`install_adaptive_recompute` / `AdaptiveRecompute`
    in `recompute.py`) with reentrant `torch.utils.checkpoint` (replacing Megatron
    Core's static full-layer uniform recompute, working uniformly on Qwen4 whose
    `Qwen4ExpModelConfig` rejects built-in recompute, on split-layer hybrids like
    Qwen3.8, on dense models, and on sharded-base SPMD where checkpointing stays
    inside `FrozenBaseSharder`). Before each backward pack, `AdaptiveRecompute.choose`
    reads live CUDA memory (`mem_get_info` + free allocator cache) and assigns per-layer
    modes (`"full"`, `"mlp"`, `"none"`) from HF config dims and each layer's actual
    submodules (accounting for full-layer boundary tensors, MoE MLP vs linear-attention
    activation asymmetry, sparse attention layers, and split MLP/attention/GDN layers):
    sparse-attention MoE layers (Qwen4 QSA) upgrade `"full" -> "mlp"` (keeping QSA +
    indexer uncheckpointed) and `"mlp" -> "none"` first, split-layer hybrids upgrade
    high-compute-per-byte MLP layers then full-attention layers before linear-attention
    layers, and uniform stacks upgrade trailing layers `"full" -> "none"`, so shorter
    packs avoid unnecessary recompute while long packs fit within VRAM; on all
    `tp = ep = 1` CUDA workers, `offload.py` streams leading checkpoint boundaries to
    reusable host-RAM slabs (`BoundaryOffloadPool`) when boundaries exceed live VRAM and
    chunks long MoE MLP passes (`install_chunked_moe_mlp`, `chunk_tokens = 32768`,
    trigger `> 65536`), with `docker/megatron.Dockerfile` setting
    `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`; on single-GPU
    workers an unexpected `OutOfMemoryError` widens the activation slope (`×1.5`), forces
    full `K = L` recomputation (expanding boundary offload within host RAM when
    available), spills any resident GPU gradient slab to CPU, clears
    transient caches (`transient.py`) and slot `.grad`, and retries once. Keep
    `SingleSlotRoute.thd_context` active across `backward()` so checkpointed GDN layers
    stay sync-free during recomputation, and release sequence-length transient buffers
    after every pack and after the startup probes.
  - Install post-wrap non-GEMM operator fusions (`fusions.py`) on CUDA bases: enable
    Megatron-Core and Transformer Engine built-in `bias_activation_fusion` (Triton
    SwiGLU on dense `MLP`, `SharedExpertMLP`, and `TEGroupedMLP`), `moe_router_fusion`
    (TE fused top-k routing on `TopKRouter`), and post-wrap `moe_permute_fusion` (TE
    fused permute/unpermute on every `BaseMoELayer` whose `MoEAlltoAllTokenDispatcher`
    and `MultiLoRAGroupedExpertLinear` wrappers were taken over by `single_slot.py` with
    GPU-resident `tokens_per_expert`, pre-warming TE's `hidden_size`-keyed Triton
    permutation autotuner at `T=4096` before startup probes) across all per-layer config
    objects, install direct 64-bit Triton kernels for Qwen4 HyperConnection `_inject`
    and grouped RMSNorm (avoiding `int32` indexing overflows on 1M-token sequences), and
    install per-instance `@torch.compile` kernels with token-dim-only
    `torch._dynamo.mark_dynamic(t, 0)` (pre-warmed at startup at large sequence hints
    so Inductor picks vectorized Triton block sizes without variable-shape
    recompilations or cold compile delays on the first live RPC) for Qwen4
    HyperConnection `mix_residual_streams` and
    `Qwen4ExpGatedDeltaNet._apply_gated_norm` fused RMSNorm+sigmoid. After startup
    probes, run a bounded startup training warmup (`warmup_training` in `warmup.py`:
    2 distinct single-sequence lengths, 2 distinct multi-sequence THD packs scaled above
    64 tok/expert to warm MoE grouped GEMMs and Triton permute/unpermute kernels when
    applicable, sparse-attention indexer passes above `block_topk * compress_ratio` when
    within `max_context_length` exercising `"mlp"` checkpointing on single-GPU workers so
    MLP-only reentrant checkpoint graphs compile before `/ready`,
    and tiny `all_gather_into_tensor`/`reduce_scatter_tensor` collectives on `dp_group`)
    so backward Triton autotuning, Dynamo dynamic-shape compilation, and NCCL
    communicators finish in parallel across all ranks before `/ready` rather than
    stalling the first live training steps.
  - Install a deterministic `O(L * budget)` Triton block-sparse attention fast path for
    Qwen4 QSA layers (`install_qsa_fast_path` in `qsa.py`) on CUDA bases when
    `sequence_parallel` is off: replaces upstream `QSAIndexer`'s host syncs (using
    `packed_seq_params.cu_seqlens_q_cpu` on THD packs and GPU-resident MRoPE offsets) and
    replaces `QSACoreAttention`'s `O(L^2)` `FlexAttention` + `128x128` `BlockMask`
    path with compact GPU `int32` block indices (plus one disjoint causal tail slot),
    FP32 post-dot scaling, and deterministic grouped Triton kernels exploiting real
    adjacent-query and adjacent-KV block overlap: `QG = 4` grouped-query forward and
    `dQ` (32 real query rows per block across 8 GQA heads via deterministic union lists
    and `_qsa_scatter_heads_kernel`) and `KVG = 4` grouped-KV inverted-CSR split-Q
    `dK`/`dV` (16 real KV tokens per block, sorted via `torch.sort(..., stable=True)` +
    `torch.searchsorted`, zero atomics, zero stream syncs, CUDA-Graph-capturable at
    `seq_len > indexer_budget`).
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
    within PyTorch CUDA `torch._grouped_mm`'s group limit while exempting `tp = ep = 1`
    runs (1-GPU and SPMD) whose single-active-slot fast path runs `local_experts` groups
    per grouped GEMM regardless of `gpu_slots`).
  - Multi-GPU SPMD training (`WORLD_SIZE > 1` via
    `torchrun --standalone --nproc_per_node=N -m metrl.worker`) runs with zero Rust
    control-plane or protobuf changes:
    - `metrl.worker.Engine` exposes optional `follower` and `close` hooks; only rank 0
      runs `_core.serve` and broadcasts shutdown on drain, while follower ranks run
      `SpmdTrainer.run_follower` on `ComputeThread` (preserving thread-local CUDA device
      binding) over an authenticated TCP `SpmdBus` (avoiding NCCL/Gloo idle timeouts).
    - `share_frozen_ple_across_local_ranks` (`qwen4.py`) deduplicates frozen 38 GiB
      host-RAM PLE tables across local ranks on the same host via Linux `memfd_create` +
      read-only `MAP_SHARED` (for both DP and CP waves).
    - `FrozenBaseSharder` (`spmd/base_shard.py`) shards frozen decoder-layer `base.dtype` CUDA
      parameters and `single_slot.py`'s `PackedWeightHolder` MoE buffers into 1024-byte-
      aligned `1/W` slices (`shard_base = true`, default) with 1-layer overlapped
      `all_gather_into_tensor` prefetch on `comm_stream` (bounded by deferred CUDA-event
      backpressure), wrapping outside generalized `AdaptiveRecompute` (`recompute.py`) so
      checkpointed backward keeps 1 forward + 1 backward `AllGather` per layer and skips
      frozen prefix layers when `lora_layers` freezes early blocks.
    - ZeRO-2 GPU-sharded LoRA AdamW (`spmd/gpu_optim.py`) stores `1/W` of each model's FP32
      master weights and moments in a 256-float-aligned 1-D GPU slab (`init_sharded_weights`
      matches 1-GPU RNG order bit-for-bit). `optim_step` runs one `reduce_scatter_tensor(SUM)`,
      overflow-safe global FP64 norm clipping, single-tensor GPU `torch._fused_adamw_`,
      and one BF16 `all_gather_into_tensor` copied directly into the active GPU slot
      (`~19–28 ms` across 4 GPUs). `save_state`/`load_state` gather/scatter chunks via
      `all_gather_into_tensor` and `reduce_scatter_tensor(SUM)` (never lazy NCCL P2P
      channels) into rank 0 CPU slabs, keeping `TrainingState` checkpoints 100% portable
      between 1-GPU and N-GPU workers.
    - `SpmdTrainer` (`spmd/trainer.py`, with TCP `SpmdBus` in `spmd/bus.py` and DP wave
      planner in `spmd/plan.py`) runs cost-aware LPT rank assignment (`quad_cost_coeff`),
      per-rank FFD packing, descending-cost wave alignment (`plan_dp_waves`), 2-token
      zero-grad dummy waves when a batch has fewer packs than ranks, lockstep backward
      guards for zero-active-token CE/RL and zero-active-chunk GSPO, and LRU GPU slot +
      optimizer shard CPU offload for multi-tenant isolation.
    - Dynamic contiguous Context Parallelism (`spmd/cp.py`, enabled when
      `cp_min_tokens > 0`, default `65536`) switches individual sequences longer than
      `cp_min_tokens` onto `CP = WORLD_SIZE` across the existing `dp_group` and
      `FrozenBaseSharder` layout on supported mRoPE QSA + GDN + PLE models (such as
      Qwen4 up to `1,048,576` tokens on 4 GPUs) while shorter datums stay on DP waves:
      GDN layers run FLA's native contiguous `FLACPContext`, PLE layers exchange a
      differentiable halo for fused `F.conv1d`, and QSA layers all-gather compressed
      indexer keys and differentiable K/V with balanced causal query pairing and cached
      selection reuse across backward recomputation.
    - Model parallelism (`tp_size > 1`, `pp_size > 1`, `ep_size > 1`) and CP on non-QSA
      models remain deferred to later phases.
  - Support Rollout Routing Replay (R3) for MoE models (`routing.py`): attach
    Megatron-Core `RouterReplay` hooks to every non-MTP `TopKRouter` on loaded MoE bases
    (indexed by global decoder layer position so dense+MoE hybrids stay aligned with
    SGLang's `[T, num_hidden_layers, topk]` layout) and execute replayed microbatches
    under `REPLAY_FORWARD` (preserving target expert indices across `AdaptiveRecompute`
    backward recomputation) while temporarily disabling `moe_router_fusion` inside `try:`
    (which otherwise runs TE's fused top-k kernel and bypasses `router_replay`) and
    restoring all state in `finally:`. Keep replayed and plain datums in separate THD
    packs (`packs.py` and `spmd/plan.py`) so mixed batches never drop or corrupt replay
    indices, and reject `routed_experts` on non-MoE bases.
  - Support opt-in bitwise train-inference parity (`kl0 = true`, default `false`) on
    dense, bias-free SiLU softmax MoE, GDN hybrid (`Qwen3.5`/`Qwen3.8`), and Qwen4 BF16
    bases across 1-GPU and SPMD DP (`WORLD_SIZE > 1`, `shard_base = true`) workers with
    `tp_size = pp_size = ep_size = 1` and `cp_min_tokens = 0`. Shared bitwise-exact Triton
    forward kernels (`moe`, `gdn`, `qsa`) live in `crates/py/metrl/kl0` (`metrl.kl0`) so
    Megatron and SGLang stay bit-for-bit aligned without duplicating kernels, and both
    engines call `metrl.worker.hf.validate_kl0_base` at startup (rejecting quantized
    checkpoints, MLA, logit softcapping, active sliding-window attention, non-SiLU
    activations, grouped MoE routing `> 1`, non-softmax MoE scoring, router or expert
    bias, non-4-tap or biased GDN convs, and multi-KV-head QSA indexers; Megatron also
    rejects explicit `cp_min_tokens > 0` and capacity-dropped MoE). Before importing
    `batch_invariant_kernels` or initializing CUDA/cuBLASLt, `kl0 = true` disables
    Megatron `@jit_fuser` and TorchDynamo (preventing Inductor fast-math fusion on gated
    attention output sigmoid and elementwise ops) and enables Megatron-Core
    batch-invariant Triton mode (`enable_batch_invariant_mode(backend="triton")`) and
    deterministic CUDA algorithms. It selects FlashAttention 4 (`AttnBackend.flash` with
    `flash_attention_version = 4`), disables `bias_activation_fusion`,
    `apply_rope_fusion`, `moe_router_fusion`, GDN fusions, and post-wrap non-GEMM
    fusions, sets `moe_router_dtype = None` (BF16 router GEMM, FP32 softmax, BF16 probs),
    and skips `install_router_replay` because routing is bitwise identical. In
    `single_slot.py`, dense LoRA skips `torch.addmm` so `lora_B` dispatches through
    batch-invariant `F.linear` and a BF16 add, and MoE base and LoRA projections dispatch
    through `kl0_moe.py` (delegating forward and `dX` to `metrl.kl0.moe`'s
    fixed-tile `64x128x64` batch-invariant Triton grouped GEMM with exact active-rank
    slicing without 8-alignment padding, plus a deterministic Triton `dW` kernel across
    all ranks). On hybrid Gated DeltaNet layers, `kl0_gdn.py` restores exact HF
    `linear_attn.norm.weight` and FP32 `A_log` via `metrl.worker.hf.index_safetensors_shards`
    and runs `metrl.kl0.gdn` forward kernels with 2-pass deterministic backward
    kernels (supporting both `silu` and Qwen4 `sigmoid` output gates). On Qwen4 QSA
    layers, `qsa.py` disables indexer skipping and dense fallbacks under `kl0 = true` and
    delegates tie-free packed `int64` top-k block selection and the unified `QG = 1`
    fixed-tile forward kernel to `metrl.kl0.qsa`, while `qwen4.py` gates in-place
    chunked PLE/HC/output-gate reuse behind per-base `Qwen4ChunkedOps.inplace_no_grad()`
    (entered only by `packs.forward_pack`) and bypasses zero-halo chunked PLE whenever CP
    is active. In `loss.py`, 2-D `gather_logprobs` uses `F.log_softmax` to match 1-D
    `-F.cross_entropy` bit for bit. At load time, `probe_chunked_head` runs with
    `fail_fast = True` and `probe_packed_thd` runs with `fail_fast = True` and
    `exact = True`, rejecting any non-zero packed-THD drift at startup.
- In `engines/sglang`:
  - Run `SglangSampler.sample` directly on the worker's `uvloop` event loop (not on
    `ComputeThread`) so SGLang continuously batches across orgs while Rust's worker
    `Gate` enforces smooth weighted round-robin fairness; offload adapter tensor loading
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
  - Synthesize a `CUDA_HOME` shim from pip-installed `nvidia-cu13` / `nvidia-cu12`
    packages when the host lacks system `nvcc`, so SGLang's JIT LoRA/attention kernels
    compile cleanly.
  - Support `prompt_logprobs`, `prompt_logprobs_last_n`, `topk_prompt_logprobs`,
    `topk_sample_logprobs`, and `target_prompt_logprobs` (up to 256 unique target
    tokens per request via SGLang 1.0's flat `token_ids_logprob`). Reject
    `prompt_alt_tokens_k > 0` as a user error (`ValueError`) until upstream SGLang
    exposes prompt-position alternative token sampling.
  - Support opt-in MoE Rollout Routing Replay (`routing_replay = true`, default `false`):
    on MoE checkpoints, enable `enable_return_routed_experts = true` on `sglang.Engine`
    and pass `return_routed_experts = true` per generation (covering both `num_samples = 1`
    and `num_samples > 1` RadixCache prefix hits), decoding base64 `int32` indices into
    `int16` `[max(0, P + G - 1), num_layers, topk]` `TensorData` on `SampledSequence`.
    Rust `metrl-worker` persists each sequence in the compact `MRR1` binary layout under
    tenant-scoped `orgs/{org_id}/routing/{sequence_id}.bin` (outside the worker gate and
    automatically reclaimed by the server sweeper after `sweep.grace`) and resolves
    Tinker `PromptProvenanceSpan` / `SampledProvenanceSpan` references with bounded
    concurrency before trainer gate admission, writing the resolved `MRB1` batch snapshot
    beside `input.pb` (`routing.bin`, retained with `retained.tasks`) so crash replay
    survives expiration of `orgs/{org_id}/routing/`. On non-MoE bases, `routing_replay =
    true` is ignored harmlessly.
  - Support opt-in bitwise train-inference parity (`kl0 = true`, default `false`) on
    dense, bias-free SiLU softmax MoE, GDN hybrid (`Qwen3.5`/`Qwen3.8`), and Qwen4 BF16
    bases with `tp_size = 1` and `dp_size = 1`. Startup validation delegates architecture
    checks to `metrl.worker.hf.validate_kl0_base` and also rejects FP16, `tp_size > 1`,
    `routing_replay = true`, explicit `moe_runner_backend`, and conflicting backend
    overrides. Enabling `kl0` sets `enable_deterministic_inference = True`, defaults
    `attention_backend` to `"fa4"` and `lora_backend` to `"torch_native"`, sets
    `mamba_ssm_dtype = "float32"` on GDN hybrids, and forces `kv_cache_dtype = "bfloat16"`
    and `qsa_indexer_dtype = "bfloat16"` on Qwen4. Startup scopes
    `SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_DEEPGEMM = "0"`,
    `SGLANG_ENABLE_DETERMINISTIC_FLASHINFER_BI_KERNELS = "0"`,
    `SGLANG_ENABLE_QWEN_MOE_FINALIZE_GATE_FUSION = "0"`, GDN unfused-decode/FP32-state
    env flags, and `SGLANG_EXTERNAL_MODEL_PACKAGE = "metrl.engines.sglang.kl0"` around
    `sglang.Engine` so scheduler subprocesses load `kl0/hooks.py`, `kl0/lora.py`,
    `kl0/moe.py`, `kl0/gdn.py`, and `kl0/qwen4.py` before model setup and CUDA graph
    capture. Those hooks align BF16 residual addition, RMSNorm and GemmaRMSNorm, native
    RoPE and M-RoPE (disabling fused RoPE-KV store and `alt_stream` Q/K norm races),
    native SwiGLU, gated attention output FP32 sigmoid, max-rank-spaced
    `TorchNativeLoRABackend` dense LoRA (`kl0/lora.py`) across eager prefill, decode CUDA
    graphs, and pruned/chunked `lm_head` passes, MoE layers (`kl0/moe.py` +
    `metrl.kl0.moe`, including gated shared experts), GDN layers (`kl0/gdn.py` +
    `metrl.kl0.gdn`, across extend, RadixCache tracking, and CUDA-graph decode),
    and Qwen4 layers (`kl0/qwen4.py` + `metrl.kl0.qsa`:
    `Qwen4ExpForConditionalGeneration` with BF16 router and `alt_stream = None`,
    HyperConnections grouped RMSNorm and eager `GatedResidual`, PLE grouped RMSNorm and
    4-tap FP32 dilated causal conv, tie-free `int64` QSA indexer top-k, and the unified
    `QG = 1` QSA forward kernel).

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
- `tests/gpu/` (`test_disaggregated.py`, `test_spmd.py`, and `test_kl0.py`, invoked by
  `just test-gpu`) exercises disaggregated 1-GPU trainer and sampler flows, multi-GPU
  `torchrun` SPMD parity and portability, and dense, standard MoE, GDN hybrid MoE,
  Qwen4, and SPMD DP KL0 bitwise logprob parity against `metrl-server` on real NVIDIA
  GPUs.
