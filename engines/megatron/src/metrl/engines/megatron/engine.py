"""Megatron-Core + Megatron-Bridge trainer engine entrypoint
(`metrl.engines.megatron.load`)."""

import importlib
import importlib.util
import logging
import os
import sys
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Protocol, cast

import torch
from huggingface_hub import snapshot_download
from metrl.engines.megatron.dist import DistContext, ensure_initialized
from metrl.engines.megatron.fusions import install_non_gemm_fusions
from metrl.engines.megatron.kl0_gdn import install_kl0_gdn
from metrl.engines.megatron.model import (
    ALPHA,
    AdapterPair,
    LoadedBase,
    inspect_wrappers,
    probe_chunked_head,
    probe_packed_thd,
    verify_wrappers_match_spec,
)
from metrl.engines.megatron.offload import install_chunked_moe_mlp
from metrl.engines.megatron.qsa import install_qsa_fast_path
from metrl.engines.megatron.qwen4 import (
    configure_qwen4_exp_config,
    install_chunked_qwen4_ops,
    install_ple_prefetcher,
    offload_frozen_ple_to_cpu,
    register_qwen4_moe,
    share_frozen_ple_across_local_ranks,
)
from metrl.engines.megatron.recompute import install_adaptive_recompute
from metrl.engines.megatron.routing import install_router_replay
from metrl.engines.megatron.single_slot import install_single_slot_fast_path
from metrl.engines.megatron.spmd.base_shard import install_base_sharding
from metrl.engines.megatron.spmd.bus import SpmdBus
from metrl.engines.megatron.spmd.cp import install_spmd_cp
from metrl.engines.megatron.spmd.trainer import SpmdTrainer
from metrl.engines.megatron.trainer import MegatronTrainer
from metrl.engines.megatron.transient import clear_transient_caches, collect_transient_caches
from metrl.engines.megatron.warmup import warmup_training
from metrl.worker import (
    Adapter,
    BaseConfig,
    ComputeThread,
    Context,
    Engine,
    HFModelSpec,
    SampleOptions,
    SampleResponse,
    SamplingParams,
    inspect_hf_base,
    validate_kl0_base,
)

_LOG = logging.getLogger(__name__)

_ALLOWED_SETTINGS = frozenset(
    {
        "cp_min_tokens",
        "device",
        "dtype",
        "ep_size",
        "gpu_slots",
        "kl0",
        "max_lora_rank",
        "pack_max_tokens",
        "pp_size",
        "recompute_activations",
        "score_chunk_size",
        "shard_base",
        "tp_size",
        "unembed_lora",
    }
)

# Trains in bfloat16 only; float16 requires dynamic loss scaling (GradScaler).
_DTYPES: dict[str, torch.dtype] = {
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
}

_DEFAULT_GPU_SLOTS = 4
_DEFAULT_CP_MIN_TOKENS = 65536
# PyTorch CUDA `torch._grouped_mm` rejects `>= 1024` groups (`RuntimeError:
# Can't process more than 1024 groups`), and `MultiLoRAGroupedExpertLinear`
# creates `gpu_slots * (num_experts // ep_size)` groups per MoE layer.
_MAX_GROUPED_MM_GROUPS = 1023


@dataclass(frozen=True, slots=True)
class _Settings:
    device_index: int
    dtype: torch.dtype
    max_lora_rank: int
    gpu_slots: int | None
    unembed_lora: bool
    recompute_activations: bool
    score_chunk_size: int
    pack_max_tokens: int
    cp_min_tokens: int
    shard_base: bool
    tp_size: int
    pp_size: int
    ep_size: int
    kl0: bool


async def load(
    settings: Mapping[str, object],
    bases: Sequence[BaseConfig],
    compute: ComputeThread,
    cached_adapters: int,
) -> Engine:
    """Loads every configured trainer base via `Megatron-Bridge` with
    `MultiLoRA` slots enabled."""
    _ = cached_adapters
    parsed = _parse_settings(settings)
    if not bases:
        raise ValueError("the megatron engine requires at least one base")
    for config in bases:
        if "sampler" in config.roles:
            raise ValueError(
                f"base {config.name!r} configures role 'sampler', which the megatron engine "
                "does not serve; run a separate sampler worker (such as sglang)"
            )
        if "trainer" not in config.roles:
            raise ValueError(f"base {config.name!r} must enable role 'trainer' for megatron")

    if not os.environ.get("OMP_NUM_THREADS"):
        # Cap PyTorch's CPU OpenMP pool when operators leave OMP_NUM_THREADS
        # unset or empty; multi-worker hosts otherwise oversubscribe host cores
        # and livelock during concurrent CPU AdamW updates. Give larger hosts
        # up to 8 threads per worker for single-pass fused CPU AdamW.
        per_gpu = (os.cpu_count() or 4) // max(torch.cuda.device_count(), 1)
        torch.set_num_threads(min(torch.get_num_threads(), max(4, min(per_gpu, 8))))

    inspected = [await compute.run(partial(_inspect_base, config, parsed)) for config in bases]
    if parsed.kl0:
        for _, _, spec in inspected:
            validate_kl0_base(spec)
        await compute.run(_enable_batch_invariant_mode)
        await compute.run(_enable_deterministic_algorithms)
    elif parsed.pack_max_tokens > 0 or any(
        mod.num_experts > 0 for _, _, spec in inspected for mod in spec.base.lora_modules.values()
    ):
        await compute.run(_enable_deterministic_algorithms)

    dist_ctx = await compute.run(
        partial(
            ensure_initialized,
            device_index=parsed.device_index,
            tp_size=parsed.tp_size,
            pp_size=parsed.pp_size,
            ep_size=parsed.ep_size,
        )
    )
    loaded_list = [
        await compute.run(partial(_load_base, config, directory, spec, parsed, dist_ctx))
        for config, directory, spec in inspected
    ]
    loaded = {item.spec.base.name: item for item in loaded_list}
    base_descs = [item.spec.base for item in loaded_list]
    if dist_ctx.world_size == 1:
        single_trainer = MegatronTrainer(compute, loaded)
        return Engine(
            bases=base_descs,
            trainer=single_trainer,
            sampler=_UnsupportedSampler(),
            close=single_trainer.close,
        )

    bus = await compute.run(partial(SpmdBus.connect, dist_ctx))
    trainer = SpmdTrainer(compute, loaded, dist_ctx, bus)
    if dist_ctx.rank == 0:
        return Engine(
            bases=base_descs,
            trainer=trainer,
            sampler=_UnsupportedSampler(),
            close=trainer.close,
        )
    return Engine(
        bases=base_descs,
        trainer=trainer,
        sampler=_UnsupportedSampler(),
        follower=trainer.run_follower,
    )


def _inspect_base(config: BaseConfig, settings: _Settings) -> tuple[BaseConfig, Path, HFModelSpec]:
    source = config.path or config.name
    directory = Path(source) if Path(source).is_dir() else Path(snapshot_download(source))
    spec = inspect_hf_base(
        config,
        directory,
        max_lora_rank=settings.max_lora_rank,
        unembed_lora=settings.unembed_lora,
    )
    return config, directory, spec


def _load_base(
    config: BaseConfig,
    directory: Path,
    spec: HFModelSpec,
    settings: _Settings,
    dist_ctx: DistContext,
) -> LoadedBase:
    device = dist_ctx.device
    will_shard = dist_ctx.world_size > 1 and settings.shard_base and dist_ctx.dp_group is not None
    gpu_slots = _resolve_gpu_slots(spec, settings)

    _install_fla_compat()
    register_qwen4_moe()

    import megatron.bridge.peft.multi_lora_layers as mll
    from megatron.bridge import AutoBridge
    from megatron.bridge.models.conversion.model_bridge import ModelConfigNotSupportedError
    from megatron.bridge.peft.multi_lora import MultiLoRA
    from megatron.core.transformer.module import MegatronModule

    bridge = AutoBridge.from_hf_pretrained(str(directory), torch_dtype=settings.dtype)

    has_linear_attn = any(".linear_attn." in name for name in spec.base.lora_modules)
    raw_targets = ["linear_qkv", "linear_proj", "linear_fc1", "linear_fc2"]
    if has_linear_attn:
        raw_targets.extend(("in_proj", "out_proj"))
    if settings.unembed_lora:
        raw_targets.append("output_layer")
    # VLMs wrap `vision_model` and `language_model` in one root module; scope
    # wildcard targets to `language_model` so frozen vision blocks stay unwrapped.
    if spec.layer_prefix == "model.language_model.layers":
        targets = [
            f"language_model.{t}" if t == "output_layer" else f"language_model.*.{t}"
            for t in raw_targets
        ]
    else:
        targets = raw_targets
    multi_lora = MultiLoRA(
        target_modules=targets,
        n_adapters=gpu_slots,
        dim=settings.max_lora_rank,
        alpha=int(ALPHA),
        dropout=0.0,
    )

    try:
        model_config: object | None = bridge.get_model_config()
    except ModelConfigNotSupportedError:
        model_config = None

    is_qwen4 = False
    if model_config is not None:
        cfg_source: object = model_config
        is_qwen4 = configure_qwen4_exp_config(model_config)
        _configure_common(model_config, config, spec, settings)

        if is_qwen4:
            # Move the 38 GiB frozen PLE table to host RAM before streaming HF
            # shards so `PLENGramEmbeddingMapping` copies directly into CPU RAM
            # instead of allocating a second 38 GiB GPU buffer during load.
            def _offload_load_and_wrap(model: list[MegatronModule]) -> list[MegatronModule]:
                offload_frozen_ple_to_cpu(model, copy_weights=False)
                bridge.load_hf_weights(model)
                return cast(list[MegatronModule], multi_lora(model, training=True))

            model_config.pre_wrap_hooks.append(_offload_load_and_wrap)
            chunks = cast(
                list[torch.nn.Module],
                bridge.get_model(model_config, load_weights=False, wrap_with_ddp=False),
            )
        else:
            model_config.pre_wrap_hooks.append(
                lambda model: cast(list[MegatronModule], multi_lora(model, training=True))
            )
            chunks = cast(
                list[torch.nn.Module],
                bridge.get_model(model_config, load_weights=True, wrap_with_ddp=False),
            )
    else:
        provider = bridge.to_megatron_provider(load_weights=True)
        cfg_source = provider
        _configure_common(provider, config, spec, settings)
        provider.register_pre_wrap_hook(lambda model: multi_lora(model, training=True))
        provider.finalize()
        chunks = cast(
            list[torch.nn.Module], provider.provide_distributed_model(wrap_with_ddp=False)
        )

    text_cfg = spec.text_config
    hf_num_layers = _cfg_pos_int(text_cfg, "num_hidden_layers")
    hybrid_pattern = getattr(cfg_source, "hybrid_layer_pattern", None)
    megatron_num_layers = getattr(cfg_source, "num_layers", None)
    layer_index_divisor = (
        2
        if isinstance(hybrid_pattern, str)
        and hybrid_pattern
        and megatron_num_layers == 2 * hf_num_layers
        else 1
    )

    wrappers = inspect_wrappers(chunks[0], layer_index_divisor=layer_index_divisor)
    for slot in range(gpu_slots):
        mll.clear_adapter_slot(chunks, slot)
        for info in wrappers.values():
            adapter = cast(AdapterPair, info.module.adapters[slot])
            in_w = cast(torch.Tensor, adapter.linear_in.weight)
            out_w = cast(torch.Tensor, adapter.linear_out.weight)
            in_w.requires_grad_(False)
            out_w.requires_grad_(False)
            in_w.grad = None
            out_w.grad = None

    num_heads = _cfg_pos_int(text_cfg, "num_attention_heads")
    num_kv_heads = _cfg_pos_int(text_cfg, "num_key_value_heads", default=num_heads)
    head_dim = _cfg_pos_int(text_cfg, "head_dim", default=spec.hidden_size // num_heads)
    attn_output_gate = bool(getattr(cfg_source, "attention_output_gate", False))
    use_mrope = getattr(cfg_source, "position_embedding_type", None) == "mrope" or bool(
        getattr(cfg_source, "qwen4_mrope", False)
    )
    if settings.kl0:
        unsupported: list[str] = []
        if getattr(cfg_source, "num_moe_experts", None):
            score_fn = getattr(cfg_source, "moe_router_score_function", None)
            num_groups = getattr(cfg_source, "moe_router_num_groups", None)
            group_topk = getattr(cfg_source, "moe_router_group_topk", None)
            unsupported.extend(
                label
                for flag, label in (
                    (bool(getattr(cfg_source, "add_bias_linear", False)), "MoE linear bias"),
                    (
                        bool(getattr(cfg_source, "moe_router_enable_expert_bias", False)),
                        "MoE router expert bias",
                    ),
                    (
                        (isinstance(num_groups, int) and num_groups > 1)
                        or (isinstance(group_topk, int) and group_topk > 1),
                        "grouped MoE routing",
                    ),
                    (
                        score_fn is not None and str(score_fn).lower() != "softmax",
                        "non-softmax MoE router scoring",
                    ),
                    (
                        getattr(cfg_source, "moe_expert_capacity_factor", None) is not None,
                        "MoE expert capacity factor",
                    ),
                    (
                        bool(getattr(cfg_source, "moe_apply_probs_on_input", False)),
                        "MoE input probability scaling",
                    ),
                    (
                        getattr(cfg_source, "moe_mlp_glu_interleave_size", None) is not None,
                        "interleaved MoE GLU",
                    ),
                    (
                        getattr(cfg_source, "activation_func_clamp_value", None) is not None
                        or getattr(cfg_source, "activation_func_tanh_clamp_scale", None)
                        is not None,
                        "clamped MoE activation",
                    ),
                    (
                        float(getattr(cfg_source, "glu_linear_offset", 0.0) or 0.0) != 0.0,
                        "non-zero MoE GLU linear offset",
                    ),
                )
                if flag
            )
        if unsupported:
            raise ValueError(
                f"base {config.name!r}: kl0=true does not support {', '.join(unsupported)}"
            )
    gdn_qkv_dim: int | None = None
    gdn_qkvz_dim: int | None = None
    gdn_beta_alpha_dim: int | None = None
    if has_linear_attn:
        k_heads = _cfg_pos_int(text_cfg, "linear_num_key_heads")
        v_heads = _cfg_pos_int(text_cfg, "linear_num_value_heads")
        k_dim = _cfg_pos_int(text_cfg, "linear_key_head_dim")
        v_dim = _cfg_pos_int(text_cfg, "linear_value_head_dim")
        gdn_qkv_dim = 2 * k_heads * k_dim + v_heads * v_dim
        gdn_qkvz_dim = gdn_qkv_dim + v_heads * v_dim
        gdn_beta_alpha_dim = 2 * v_heads
    verify_wrappers_match_spec(
        spec,
        wrappers,
        num_attention_heads=num_heads,
        num_key_value_heads=num_kv_heads,
        head_dim=head_dim,
        attn_output_gate=attn_output_gate,
        gdn_qkv_dim=gdn_qkv_dim,
        gdn_qkvz_dim=gdn_qkvz_dim,
        gdn_beta_alpha_dim=gdn_beta_alpha_dim,
    )

    single_slot = (
        install_single_slot_fast_path(chunks, wrappers, device, kl0=settings.kl0)
        if settings.tp_size == 1 and settings.ep_size == 1
        else None
    )
    if settings.kl0 and has_linear_attn:
        gdn_patched = install_kl0_gdn(
            chunks,
            directory,
            spec.layer_prefix,
            layer_index_divisor=layer_index_divisor,
        )
        if gdn_patched == 0:
            raise RuntimeError(
                f"base {config.name!r}: kl0=true detected linear_attn weights "
                "but patched 0 GatedDeltaNet layers"
            )
    if not settings.kl0:
        install_non_gemm_fusions(
            chunks,
            device,
            permute_fusion_layers=(
                single_slot.gpu_splits_moe_layers if single_slot is not None else frozenset()
            ),
        )
    chunked_moe = install_chunked_moe_mlp(chunks) if single_slot is not None else {}
    qsa_cp = install_qsa_fast_path(chunks, device, kl0=settings.kl0)
    qwen4_ops = install_chunked_qwen4_ops(
        chunks,
        kl0=settings.kl0,
        cp_active=(lambda: qsa_cp.active is not None) if qsa_cp is not None else None,
    )
    share_frozen_ple_across_local_ranks(
        chunks,
        dist_ctx.dp_group,
        rank=dist_ctx.rank,
        world_size=dist_ctx.world_size,
    )
    ple_prefetch = install_ple_prefetcher(chunks, device)
    router_replay = (
        None
        if settings.kl0
        else install_router_replay(chunks, device, layer_index_divisor=layer_index_divisor)
    )
    recompute = (
        install_adaptive_recompute(
            chunks,
            device,
            text_cfg,
            local_world_size=dist_ctx.local_world_size,
            chunked_moe=chunked_moe,
        )
        if settings.recompute_activations
        else None
    )
    base_shard = (
        install_base_sharding(
            chunks,
            device,
            settings.dtype,
            dist_ctx.dp_group,
            rank=dist_ctx.rank,
            world_size=dist_ctx.world_size,
        )
        if will_shard and dist_ctx.dp_group is not None
        else None
    )
    transient_caches = collect_transient_caches(chunks)
    route_slots = None if single_slot is not None else gpu_slots
    sharded_probe = base_shard is not None
    try:
        supports_chunked_head = probe_chunked_head(
            chunks,
            device,
            spec.vocab_size,
            use_mrope=use_mrope,
            route_slots=route_slots,
            fail_fast=sharded_probe or settings.kl0,
        )
    finally:
        if base_shard is not None:
            base_shard.reshard_all()
    if dist_ctx.world_size > 1 and dist_ctx.dp_group is not None:
        flag = torch.tensor(1 if supports_chunked_head else 0, dtype=torch.int32, device=device)
        torch.distributed.all_reduce(
            flag, op=torch.distributed.ReduceOp.MIN, group=dist_ctx.dp_group
        )
        supports_chunked_head = bool(flag.item())
    cp_ctrl = (
        install_spmd_cp(chunks, device, dist_ctx, qsa_cp, use_mrope=use_mrope)
        if settings.cp_min_tokens > 0 and supports_chunked_head
        else None
    )
    try:
        supports_packed_thd = (
            probe_packed_thd(
                chunks,
                device,
                spec.vocab_size,
                use_mrope=use_mrope,
                check_chunked_head=supports_chunked_head,
                route_slots=route_slots,
                single_slot=single_slot,
                ple_prefetch=ple_prefetch,
                fail_fast=sharded_probe or settings.kl0,
                exact=settings.kl0,
            )
            if settings.pack_max_tokens > 0
            else False
        )
    finally:
        if base_shard is not None:
            base_shard.reshard_all()
    if dist_ctx.world_size > 1 and dist_ctx.dp_group is not None:
        flag = torch.tensor(1 if supports_packed_thd else 0, dtype=torch.int32, device=device)
        torch.distributed.all_reduce(
            flag, op=torch.distributed.ReduceOp.MIN, group=dist_ctx.dp_group
        )
        supports_packed_thd = bool(flag.item())
    clear_transient_caches(transient_caches)

    base = LoadedBase(
        spec=spec,
        chunks=chunks,
        wrappers=wrappers,
        device=device,
        dtype=settings.dtype,
        max_lora_rank=settings.max_lora_rank,
        gpu_slots=gpu_slots,
        score_chunk_size=settings.score_chunk_size,
        supports_chunked_head=supports_chunked_head,
        num_attention_heads=num_heads,
        num_key_value_heads=num_kv_heads,
        head_dim=head_dim,
        attn_output_gate=attn_output_gate,
        use_mrope=use_mrope,
        gdn_qkv_dim=gdn_qkv_dim,
        gdn_qkvz_dim=gdn_qkvz_dim,
        gdn_beta_alpha_dim=gdn_beta_alpha_dim,
        single_slot=single_slot,
        ple_prefetch=ple_prefetch,
        qwen4_ops=qwen4_ops if qwen4_ops.patched > 0 else None,
        recompute=recompute,
        router_replay=router_replay,
        base_shard=base_shard,
        cp=cp_ctrl,
        cp_min_tokens=settings.cp_min_tokens,
        pack_max_tokens=settings.pack_max_tokens,
        supports_packed_thd=supports_packed_thd,
        transient_caches=transient_caches,
    )
    if device.type == "cuda":
        warmup_training(base, dist_ctx)
    return base


class _DeterministicModule(Protocol):
    fill_uninitialized_memory: bool


class _DynamoConfig(Protocol):
    disable: bool


class _BatchInvariantRMSNormCls(Protocol):
    forward: Callable[[object, torch.Tensor, torch.Tensor, float, bool], torch.Tensor]


class _ChunkedMarker(Protocol):
    _metrl_chunked: bool


def _enable_batch_invariant_mode() -> None:
    """Enables Megatron-Core's batch-invariant Triton kernels before CUDA or
    cuBLASLt handles initialize and disables `@jit_fuser` / TorchDynamo so
    Inductor fast-math fusion never alters elementwise ops (such as gated
    attention output sigmoid)."""
    import torch._dynamo.config as dynamo_config

    from megatron.core import jit

    jit.disable_jit_fuser()
    cast(_DynamoConfig, dynamo_config).disable = True

    from megatron.core.transformer.custom_layers.batch_invariant_kernels import (
        BatchInvariantRMSNormFn,
        enable_batch_invariant_mode,
        mean_dim,
    )

    enable_batch_invariant_mode(backend="triton")

    rms_cls = cast(_BatchInvariantRMSNormCls, BatchInvariantRMSNormFn)
    orig_fwd = rms_cls.forward
    if not getattr(orig_fwd, "_metrl_chunked", False):

        def _chunked_rmsnorm_fwd(
            ctx: object,
            x: torch.Tensor,
            weight: torch.Tensor,
            eps: float,
            zero_centered_gamma: bool,
        ) -> torch.Tensor:
            if (
                not torch.is_grad_enabled()
                and x.is_cuda
                and x.ndim >= 2
                and int(x.shape[0]) > 65536
                and int(x.numel()) > 65536 * 2048
            ):
                # Slice no-grad long-context RMSNorm along the sequence axis so
                # FP32 temporaries (`x_fp32`, `x_fp32 * x_fp32`, `out_fp32`) stay
                # bounded instead of peaking at 3x full-sequence FP32.
                out = torch.empty_like(x)
                w_fp32 = weight.to(device=x.device, dtype=torch.float32)
                if zero_centered_gamma:
                    w_fp32 = w_fp32 + 1.0
                rows = int(x.shape[0])
                for lo in range(0, rows, 32768):
                    hi = min(lo + 32768, rows)
                    c_fp32 = x[lo:hi].float()
                    ms = mean_dim(c_fp32 * c_fp32, dim=-1, keepdim=True)
                    out[lo:hi].copy_(((c_fp32 * torch.rsqrt(ms + eps)) * w_fp32).to(x.dtype))
                return out
            return orig_fwd(ctx, x, weight, eps, zero_centered_gamma)

        cast(_ChunkedMarker, _chunked_rmsnorm_fwd)._metrl_chunked = True
        rms_cls.forward = staticmethod(_chunked_rmsnorm_fwd)


def _enable_deterministic_algorithms() -> None:
    """Enables deterministic CUDA kernels (MoE `index_add_` unpermute and
    FlashAttention THD dQ) without NaN-filling freshly allocated buffers."""
    torch.use_deterministic_algorithms(True, warn_only=True)
    cast(_DeterministicModule, torch.utils.deterministic).fill_uninitialized_memory = False


def _configure_common(
    cfg: object,
    config: BaseConfig,
    spec: HFModelSpec,
    settings: _Settings,
) -> None:
    """Applies Metrl's deterministic single-GPU LoRA training settings to either
    a legacy `GPTModelProvider` or a builder-backed `ModelConfig`."""
    target = cast(_ConfigurableModel, cfg)
    target.tensor_model_parallel_size = settings.tp_size
    target.pipeline_model_parallel_size = settings.pp_size
    target.bf16 = settings.dtype is torch.bfloat16
    target.fp16 = False
    target.params_dtype = settings.dtype
    target.autocast_dtype = settings.dtype
    # Model stays in `.train()` for activation recomputation; zero dropout keeps
    # `forward`, `probe_chunked_head`, and chunked unembedding VJP deterministic.
    target.hidden_dropout = 0.0
    target.attention_dropout = 0.0
    # Avoid vocab padding on single-GPU Phase 1 so `output_layer` LoRA matches HF `lm_head`.
    target.make_vocab_size_divisible_by = 1
    # APEX fused_weight_gradient_mlp_cuda is not installed in wheel-only envs.
    target.gradient_accumulation_fusion = False
    # Metrl does not train MTP heads; keeping `mtp_num_layers` doubles `hidden`
    # when `post_process=False` and breaks chunked unembedding.
    if hasattr(cfg, "mtp_num_layers"):
        target.mtp_num_layers = None
    if hasattr(cfg, "language_max_sequence_length"):
        target.language_max_sequence_length = (
            config.max_context_length or spec.base.max_context_length
        )
    if getattr(cfg, "num_moe_experts", None):
        # `MultiLoRAGroupedExpertLinear.__init__` rejects `moe_permute_fusion=True`
        # at wrap time; `fusions.py` enables it post-wrap on single-slot `tp=ep=1`
        # layers once `single_slot.py` bypasses upstream MoE slot routing. Disabling
        # aux loss keeps frozen-router training aligned with Tinker's exact `loss_fn`.
        target.moe_permute_fusion = False
        target.moe_router_load_balancing_type = "none"
        target.moe_aux_loss_coeff = 0.0
        # Unfused MoE `unpermute` falls back to non-deterministic `scatter_add_`
        # unless deterministic algorithms are enabled (in which case it uses
        # deterministic, faster `index_add_`).
        _enable_deterministic_algorithms()
    if settings.pack_max_tokens > 0:
        # TE 2.22 cuDNN FusedAttention THD backward both allocates a ~16 GiB
        # workspace under deterministic MoE mode and produces NaN dK/dV on
        # short packed sequences (`head_dim = 256`); FlashAttention avoids both
        # and stays consistent across all bases in a process. Enable
        # deterministic algorithms so TE sets `DotProductAttention.deterministic`
        # and FlashAttention uses deterministic dQ reductions on dense bases too.
        from megatron.core.transformer.enums import AttnBackend

        _enable_deterministic_algorithms()
        target.attention_backend = AttnBackend.flash
    if settings.kl0:
        from megatron.core.transformer.enums import AttnBackend

        target.batch_invariant_mode = True
        target.batch_invariant_backend = "triton"
        target.attention_backend = AttnBackend.flash
        target.flash_attention_version = 4
        target.bias_activation_fusion = False
        target.apply_rope_fusion = False
        if hasattr(cfg, "gdn_pre_gated_delta_rule_fusion"):
            target.gdn_pre_gated_delta_rule_fusion = False
        if hasattr(cfg, "gdn_gated_output_norm_fusion"):
            target.gdn_gated_output_norm_fusion = False
        if getattr(cfg, "num_moe_experts", None):
            # BF16 router GEMM via batch-invariant mm + FP32 softmax + BF16 probs matches SGLang.
            target.moe_router_fusion = False
            target.moe_router_dtype = None


def _install_fla_compat() -> None:
    """Aliases `flash-linear-attention` 0.6 submodules back to the 0.5 module
    paths `megatron-core` 0.20 checks for `GatedDeltaNet` (`HAVE_FLA`)."""
    if importlib.util.find_spec("fla") is None:
        return
    for legacy, current in (
        ("fla.modules.convolution", "fla.modules.causal_conv1d"),
        ("fla.modules.l2norm", "fla.modules.norm.l2norm"),
    ):
        if legacy in sys.modules:
            continue
        with suppress(ImportError):
            if importlib.util.find_spec(legacy) is None:
                sys.modules[legacy] = importlib.import_module(current)


def _cfg_pos_int(cfg: Mapping[str, object], key: str, *, default: int | None = None) -> int:
    value = cfg.get(key)
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        return value
    if default is not None:
        return default
    raise ValueError(f"model config missing positive integer {key!r}")


def _parse_settings(settings: Mapping[str, object]) -> _Settings:
    unknown = set(settings) - _ALLOWED_SETTINGS
    if unknown:
        raise ValueError(f"unknown megatron engine settings: {', '.join(sorted(unknown))}")
    dtype_raw = _opt_str(settings, "dtype") or "bfloat16"
    dtype = _DTYPES.get(dtype_raw.lower())
    if dtype is None:
        raise ValueError(f"megatron dtype must be one of {sorted(_DTYPES)}, got {dtype_raw!r}")
    kl0 = _bool(settings, "kl0", False)
    tp_size = _pos_int(settings, "tp_size", 1)
    pp_size = _pos_int(settings, "pp_size", 1)
    ep_size = _pos_int(settings, "ep_size", 1)
    if kl0 and (tp_size != 1 or pp_size != 1 or ep_size != 1):
        raise ValueError(
            f"megatron kl0=true requires tp_size=pp_size=ep_size=1, "
            f"got tp_size={tp_size}, pp_size={pp_size}, ep_size={ep_size}"
        )
    cp_min_tokens = _nonneg_int(settings, "cp_min_tokens", 0 if kl0 else _DEFAULT_CP_MIN_TOKENS)
    if kl0 and cp_min_tokens > 0:
        raise ValueError(
            f"megatron kl0=true does not support context parallelism; "
            f"set cp_min_tokens=0, got {cp_min_tokens}"
        )
    return _Settings(
        device_index=_nonneg_int(settings, "device", 0),
        dtype=dtype,
        max_lora_rank=_pos_int(settings, "max_lora_rank", 64),
        gpu_slots=_opt_pos_int(settings, "gpu_slots"),
        unembed_lora=_bool(settings, "unembed_lora", True),
        recompute_activations=_bool(settings, "recompute_activations", True),
        score_chunk_size=_pos_int(settings, "score_chunk_size", 1024),
        pack_max_tokens=_nonneg_int(settings, "pack_max_tokens", 0),
        cp_min_tokens=cp_min_tokens,
        shard_base=_bool(settings, "shard_base", True),
        tp_size=tp_size,
        pp_size=pp_size,
        ep_size=ep_size,
        kl0=kl0,
    )


def _resolve_gpu_slots(spec: HFModelSpec, settings: _Settings) -> int:
    num_experts = max((m.num_experts for m in spec.base.lora_modules.values()), default=0)
    if num_experts == 0:
        return _DEFAULT_GPU_SLOTS if settings.gpu_slots is None else settings.gpu_slots
    if settings.max_lora_rank % 8 != 0:
        raise ValueError(
            f"megatron max_lora_rank ({settings.max_lora_rank}) must be a multiple of 8 "
            "for MoE bases (16-byte BF16 grouped-GEMM alignment)"
        )
    if num_experts % settings.ep_size != 0:
        raise ValueError(
            f"megatron ep_size ({settings.ep_size}) must divide num_experts ({num_experts})"
        )
    local_experts = num_experts // settings.ep_size
    max_slots = _MAX_GROUPED_MM_GROUPS // local_experts
    if max_slots <= 0:
        raise ValueError(
            f"megatron local experts ({local_experts}) exceeds torch._grouped_mm "
            f"limit {_MAX_GROUPED_MM_GROUPS}; increase ep_size"
        )
    if settings.gpu_slots is None:
        return min(_DEFAULT_GPU_SLOTS, max_slots)
    # Single-GPU runs use the single-active-slot fast path (`local_experts`
    # groups per grouped GEMM regardless of `gpu_slots`); multi-rank TP/EP
    # falls back to upstream MultiLoRA (`gpu_slots * local_experts` groups).
    if (settings.tp_size > 1 or settings.ep_size > 1) and settings.gpu_slots > max_slots:
        raise ValueError(
            f"megatron gpu_slots ({settings.gpu_slots}) * local experts ({local_experts}) = "
            f"{settings.gpu_slots * local_experts} exceeds torch._grouped_mm limit "
            f"{_MAX_GROUPED_MM_GROUPS}; set gpu_slots <= {max_slots} or increase ep_size"
        )
    return settings.gpu_slots


def _opt_pos_int(settings: Mapping[str, object], key: str) -> int | None:
    if key not in settings or settings[key] is None:
        return None
    return _pos_int(settings, key, 1)


def _nonneg_int(settings: Mapping[str, object], key: str, default: int) -> int:
    if key not in settings:
        return default
    raw = settings[key]
    if isinstance(raw, bool) or not isinstance(raw, (int, str)):
        raise ValueError(f"megatron setting {key!r} must be a non-negative integer, got {raw!r}")
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(
            f"megatron setting {key!r} must be a non-negative integer, got {raw!r}"
        ) from exc
    if value < 0:
        raise ValueError(f"megatron setting {key!r} must be non-negative, got {value}")
    return value


def _pos_int(settings: Mapping[str, object], key: str, default: int) -> int:
    value = _nonneg_int(settings, key, default)
    if value <= 0:
        raise ValueError(f"megatron setting {key!r} must be positive, got {value}")
    return value


def _bool(settings: Mapping[str, object], key: str, default: bool) -> bool:
    if key not in settings:
        return default
    raw = settings[key]
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, str):
        lowered = raw.strip().lower()
        if lowered in ("true", "1", "yes"):
            return True
        if lowered in ("false", "0", "no"):
            return False
    raise ValueError(f"megatron setting {key!r} must be a boolean, got {raw!r}")


def _opt_str(settings: Mapping[str, object], key: str) -> str | None:
    if key not in settings or settings[key] is None:
        return None
    raw = settings[key]
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"megatron setting {key!r} must be a non-empty string")
    return raw.strip()


class _ConfigurableModel(Protocol):
    tensor_model_parallel_size: int
    pipeline_model_parallel_size: int
    bf16: bool
    fp16: bool
    params_dtype: torch.dtype
    autocast_dtype: torch.dtype
    hidden_dropout: float
    attention_dropout: float
    make_vocab_size_divisible_by: int
    gradient_accumulation_fusion: bool
    mtp_num_layers: int | None
    language_max_sequence_length: int
    moe_permute_fusion: bool
    moe_router_fusion: bool
    moe_router_dtype: str | None
    moe_router_load_balancing_type: str
    moe_aux_loss_coeff: float
    attention_backend: object
    batch_invariant_mode: bool
    batch_invariant_backend: str
    flash_attention_version: int
    bias_activation_fusion: bool
    apply_rope_fusion: bool
    gdn_pre_gated_delta_rule_fusion: bool
    gdn_gated_output_norm_fusion: bool


class _UnsupportedSampler:
    """Trainer-only stub satisfying `metrl.worker.Sampler`."""

    def has_adapter(self, key: str) -> bool:
        _ = key
        return False

    async def sample(
        self,
        ctx: Context,
        model_id: str,
        base_model: str,
        adapter: Adapter | None,
        prompt: list[int],
        num_samples: int,
        sampling_params: SamplingParams,
        options: SampleOptions,
    ) -> SampleResponse:
        raise ValueError("the megatron engine only serves the trainer role")
