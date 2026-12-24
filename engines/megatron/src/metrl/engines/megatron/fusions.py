"""Post-wrap non-GEMM operator fusions for Megatron CUDA bases.

Enables Megatron-Core and Transformer Engine zero-overhead built-in fusions
(`bias_activation_fusion`, `moe_router_fusion`, and post-wrap single-slot
`moe_permute_fusion`) across every per-layer config object, and installs
per-instance `@torch.compile` kernels (dynamic only on the flattened token
dimension via `torch._dynamo.mark_dynamic`, keeping feature widths static for
Inductor vectorization) for the three heavyweight unfused non-GEMM hotspots:
- `GatedResidualHyperConnection._inject`
- `GatedResidualHyperConnection` `mix_residual_streams`
- `Qwen4ExpGatedDeltaNet._apply_gated_norm` (fused RMSNorm + sigmoid gate)
"""

import logging
import types
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Protocol, cast

import torch
import torch._dynamo
import torch.nn.functional as F

_LOG = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class NonGemmFusions:
    """Summary of non-GEMM fusions activated on a loaded Megatron base."""

    bias_activation_configs: int = 0
    moe_router_configs: int = 0
    moe_permute_configs: int = 0
    hc_inject_modules: int = 0
    hc_mix_modules: int = 0
    gdn_norm_modules: int = 0

    def any_active(self) -> bool:
        return bool(
            self.bias_activation_configs
            or self.moe_router_configs
            or self.moe_permute_configs
            or self.hc_inject_modules
            or self.hc_mix_modules
            or self.gdn_norm_modules
        )


class _FusionConfig(Protocol):
    bias_activation_fusion: bool
    moe_router_fusion: bool
    moe_permute_fusion: bool


class _HasWeight(Protocol):
    weight: torch.Tensor


class _HyperConnectionModule(Protocol):
    n: int
    hidden_size: int
    norm_eps: float
    hc_norm: _HasWeight
    input_mix_weight_down: Callable[[torch.Tensor], torch.Tensor]
    input_mix_weight_up: Callable[[torch.Tensor], torch.Tensor]
    block_inject_weight: Callable[[torch.Tensor], torch.Tensor] | None
    _inject: Callable[
        [torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, int], torch.Tensor
    ]
    _mix: Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor | None]]


class _Qwen4GdnModule(Protocol):
    out_norm: _HasWeight
    _apply_gated_norm: Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


def install_non_gemm_fusions(
    chunks: Sequence[torch.nn.Module],
    device: torch.device,
    *,
    permute_fusion_layers: frozenset[int] = frozenset(),
) -> NonGemmFusions:
    """Activates safe built-in Megatron/TE fusions and targeted per-instance
    `@torch.compile` kernels on `chunks` for CUDA execution.

    `permute_fusion_layers` must contain only `id(moe_layer)` values whose
    `MultiLoRAGroupedExpertLinear` wrappers and `MoEAlltoAllTokenDispatcher`
    have been replaced by `single_slot.py` with GPU-resident `tokens_per_expert`,
    because upstream `MultiLoRAGroupedExpertLinear` cannot follow TE's fused
    `row_id_map`.
    """
    if device.type != "cuda":
        return NonGemmFusions()

    with torch.cuda.device(device):
        bias_act = _enable_bias_activation_fusion(chunks)
        moe_router = _enable_moe_router_fusion(chunks)
        moe_permute = _enable_moe_permute_fusion(chunks, permute_fusion_layers)
        if moe_permute:
            _warmup_moe_permute_fusion(chunks, permute_fusion_layers, device)
        hc_inject, hc_mix = _patch_hyper_connection_ops(chunks, device)
        gdn_norm = _patch_gdn_gated_norm(chunks, device)

    summary = NonGemmFusions(
        bias_activation_configs=bias_act,
        moe_router_configs=moe_router,
        moe_permute_configs=moe_permute,
        hc_inject_modules=hc_inject,
        hc_mix_modules=hc_mix,
        gdn_norm_modules=gdn_norm,
    )
    if summary.any_active():
        _LOG.info(
            "enabled non-GEMM fusions: bias_activation=%d, moe_router=%d, "
            "moe_permute=%d, hc_inject=%d, hc_mix=%d, gdn_norm=%d",
            summary.bias_activation_configs,
            summary.moe_router_configs,
            summary.moe_permute_configs,
            summary.hc_inject_modules,
            summary.hc_mix_modules,
            summary.gdn_norm_modules,
        )
    return summary


def _enable_bias_activation_fusion(chunks: Sequence[torch.nn.Module]) -> int:
    try:
        from megatron.core.fusions import fused_bias_swiglu
        from megatron.core.transformer.mlp import MLP
        from megatron.core.transformer.moe.experts import TEGroupedMLP
    except ImportError:
        return 0
    if not bool(getattr(fused_bias_swiglu, "HAVE_TRITON", False)):
        return 0

    configs: dict[int, object] = {}
    eligible: dict[int, bool] = {}
    for chunk in chunks:
        for module in chunk.modules():
            if not isinstance(module, (MLP, TEGroupedMLP)):
                continue
            cfg = getattr(module, "config", None)
            if cfg is None:
                continue
            cfg_id = id(cfg)
            configs[cfg_id] = cfg
            ok = (
                hasattr(cfg, "bias_activation_fusion")
                and not bool(getattr(cfg, "add_bias_linear", False))
                and not bool(getattr(cfg, "use_te_activation_func", False))
                and bool(getattr(cfg, "gated_linear_unit", False))
                and getattr(module, "activation_func", None) == F.silu
                and getattr(cfg, "glu_linear_offset", 0.0) == 0.0
                and getattr(cfg, "activation_func_clamp_value", None) is None
                and getattr(cfg, "activation_func_tanh_clamp_scale", None) is None
                and getattr(cfg, "activation_func_tanh_clamp_scale_linear", None) is None
            )
            if ok and isinstance(module, TEGroupedMLP):
                ok = getattr(cfg, "moe_mlp_glu_interleave_size", None) is None and not bool(
                    getattr(module, "_with_fused_impl", False)
                )
            eligible[cfg_id] = eligible.get(cfg_id, True) and ok

    enabled = 0
    for cfg_id, ok in eligible.items():
        if ok:
            cast(_FusionConfig, configs[cfg_id]).bias_activation_fusion = True
            enabled += 1
    return enabled


def _enable_moe_router_fusion(chunks: Sequence[torch.nn.Module]) -> int:
    try:
        from megatron.core.transformer.moe import moe_utils
        from megatron.core.transformer.moe.router import TopKRouter
    except ImportError:
        return 0
    if (
        not bool(getattr(moe_utils, "HAVE_TE", False))
        or getattr(moe_utils, "fused_topk_with_score_function", None) is None
    ):
        return 0

    configs: dict[int, object] = {}
    eligible: dict[int, bool] = {}
    for chunk in chunks:
        for module in chunk.modules():
            if not isinstance(module, TopKRouter):
                continue
            cfg = getattr(module, "config", None)
            if cfg is None:
                continue
            cfg_id = id(cfg)
            configs[cfg_id] = cfg
            ok = (
                hasattr(cfg, "moe_router_fusion")
                and not bool(getattr(module, "is_hash_layer", False))
                and getattr(module, "routing_type", None) not in ("sinkhorn", "quantile_balancing")
                and getattr(module, "score_function", None) in ("softmax", "sigmoid")
                and getattr(module, "expert_bias", None) is None
                and getattr(cfg, "moe_router_dtype", None) != "fp64"
                and getattr(cfg, "moe_router_num_groups", None) is None
                and getattr(cfg, "moe_router_group_topk", None) is None
            )
            eligible[cfg_id] = eligible.get(cfg_id, True) and ok

    enabled = 0
    for cfg_id, ok in eligible.items():
        if ok:
            cast(_FusionConfig, configs[cfg_id]).moe_router_fusion = True
            enabled += 1
    return enabled


def _enable_moe_permute_fusion(
    chunks: Sequence[torch.nn.Module], permute_fusion_layers: frozenset[int]
) -> int:
    if not permute_fusion_layers:
        return 0
    try:
        from megatron.core.transformer.moe import moe_utils
        from megatron.core.transformer.moe.moe_layer import BaseMoELayer
        from megatron.core.transformer.moe.token_dispatcher import MoEAlltoAllTokenDispatcher
    except ImportError:
        return 0
    if (
        not bool(getattr(moe_utils, "HAVE_TE", False))
        or getattr(moe_utils, "fused_permute_with_probs", None) is None
        or getattr(moe_utils, "fused_unpermute", None) is None
    ):
        return 0
    batch_invariant_fn = getattr(moe_utils, "is_batch_invariant_mode_enabled", None)
    if callable(batch_invariant_fn) and bool(batch_invariant_fn()):
        return 0

    configs: dict[int, object] = {}
    eligible: dict[int, bool] = {}
    for chunk in chunks:
        for module in chunk.modules():
            if not isinstance(module, BaseMoELayer):
                continue
            disp = getattr(module, "token_dispatcher", None)
            cfg = getattr(disp, "config", None)
            if cfg is None:
                continue
            cfg_id = id(cfg)
            configs[cfg_id] = cfg
            ok = (
                id(module) in permute_fusion_layers
                and isinstance(disp, MoEAlltoAllTokenDispatcher)
                and hasattr(cfg, "moe_permute_fusion")
                and not bool(getattr(disp, "drop_and_pad", True))
                and getattr(cfg, "moe_expert_capacity_factor", None) is None
                and not bool(getattr(cfg, "moe_router_padding_for_quantization", False))
                and getattr(cfg, "moe_router_dtype", None) != "fp64"
                and not bool(getattr(cfg, "batch_invariant_mode", False))
                and not bool(getattr(cfg, "fp8", None))
                and not bool(getattr(cfg, "fp4", None))
            )
            eligible[cfg_id] = eligible.get(cfg_id, True) and ok

    enabled = 0
    for cfg_id, ok in eligible.items():
        if ok:
            cast(_FusionConfig, configs[cfg_id]).moe_permute_fusion = True
            enabled += 1
    return enabled


# Sequence-length hint used when pre-warming compiled kernels and TE Triton
# permutation autotuning at startup (and on any unseen specialization key
# arriving on a short sequence), so Inductor and Triton choose large-tensor
# SM90 block sizes instead of tuning on startup probes (`T=2`).
_PERMUTE_WARMUP_TOKENS = 4096
_HC_WARMUP_TOKENS = 2048
_HC_WARMUP_THRESHOLD = 1024
_GDN_WARMUP_ROWS = 65536
_GDN_WARMUP_THRESHOLD = 32768


def _warmup_moe_permute_fusion(
    chunks: Sequence[torch.nn.Module],
    permute_fusion_layers: frozenset[int],
    device: torch.device,
) -> None:
    """Runs one `T=4096` forward+backward pass of Megatron's fused MoE permute
    and unpermute before startup probes (`T=2`) so TE's Triton autotuner (which
    keys only on `hidden_size`) locks optimal large-batch `BLOCK_SIZE` configs."""
    try:
        from megatron.core.transformer.moe import moe_utils
        from megatron.core.transformer.moe.moe_layer import BaseMoELayer
    except ImportError:
        return

    seen: set[tuple[int, int, int, torch.dtype, torch.dtype]] = set()
    for chunk in chunks:
        for module in chunk.modules():
            if not isinstance(module, BaseMoELayer) or id(module) not in permute_fusion_layers:
                continue
            disp = getattr(module, "token_dispatcher", None)
            cfg = getattr(disp, "config", None)
            if cfg is None or not bool(getattr(cfg, "moe_permute_fusion", False)):
                continue
            hidden_size = getattr(cfg, "hidden_size", None)
            num_experts = getattr(cfg, "num_moe_experts", None)
            topk = getattr(cfg, "moe_router_topk", None)
            dtype = getattr(cfg, "params_dtype", torch.bfloat16)
            if (
                not isinstance(hidden_size, int)
                or hidden_size <= 0
                or not isinstance(num_experts, int)
                or num_experts <= 0
                or not isinstance(topk, int)
                or topk <= 0
                or topk > num_experts
                or not isinstance(dtype, torch.dtype)
            ):
                continue
            router_dtype = getattr(cfg, "moe_router_dtype", None)
            prob_dtype = (
                {"fp32": torch.float32, "fp64": torch.float64}.get(router_dtype, dtype)
                if isinstance(router_dtype, str)
                else dtype
            )
            spec = (hidden_size, num_experts, topk, dtype, prob_dtype)
            if spec in seen:
                continue
            seen.add(spec)

            num_tokens = _PERMUTE_WARMUP_TOKENS
            num_out_tokens = num_tokens * topk
            tokens = torch.zeros(
                (num_tokens, hidden_size), dtype=dtype, device=device, requires_grad=True
            )
            expert_idx = (
                torch.arange(num_tokens, device=device).unsqueeze(1) * topk
                + torch.arange(topk, device=device).unsqueeze(0)
            ) % num_experts
            routing_map = torch.zeros((num_tokens, num_experts), dtype=torch.bool, device=device)
            routing_map.scatter_(1, expert_idx, True)
            probs = (routing_map.to(dtype=prob_dtype) * (1.0 / topk)).detach().requires_grad_(True)
            with torch.enable_grad():
                permuted, permuted_probs, row_id_map, _, _ = moe_utils.permute(
                    tokens,
                    routing_map,
                    probs=probs,
                    num_out_tokens=num_out_tokens,
                    fused=True,
                    drop_and_pad=False,
                )
                assert permuted_probs is not None, (
                    "fused permute with probs must return permuted_probs"
                )
                weighted = (permuted * permuted_probs.unsqueeze(-1)).to(dtype=dtype)
                restored = moe_utils.unpermute(
                    weighted,
                    row_id_map,
                    restore_shape=tokens.shape,
                    probs=None,
                    routing_map=routing_map,
                    fused=True,
                    drop_and_pad=False,
                )
                restored.backward(torch.zeros_like(restored))
            del (
                tokens,
                expert_idx,
                routing_map,
                probs,
                permuted,
                permuted_probs,
                row_id_map,
                weighted,
                restored,
            )


def _make_warmup_tensor(
    shape: tuple[int, ...],
    *,
    dtype: torch.dtype,
    device: torch.device,
    requires_grad: bool,
    is_leaf: bool,
) -> torch.Tensor:
    if requires_grad and not is_leaf:
        return torch.zeros(shape, dtype=dtype, device=device, requires_grad=True).view(shape)
    return torch.zeros(shape, dtype=dtype, device=device, requires_grad=requires_grad)


def _warmup_dynamic(
    compiled: Callable[..., torch.Tensor],
    tensors: tuple[torch.Tensor, ...],
    dim0_hint: int,
    *,
    dynamic_indices: tuple[int, ...],
) -> None:
    """Compiles forward (and backward when autograd is active) on temporary
    tensors sized to `dim0_hint` so Inductor selects high-throughput Triton
    configs even when the first live call has a short sequence length."""
    dummies: list[torch.Tensor] = []
    for idx, t in enumerate(tensors):
        if idx in dynamic_indices:
            shape = (dim0_hint, *t.shape[1:])
            d = _make_warmup_tensor(
                shape,
                dtype=t.dtype,
                device=t.device,
                requires_grad=t.requires_grad,
                is_leaf=t.is_leaf,
            )
            torch._dynamo.mark_dynamic(d, 0)
            dummies.append(d)
        else:
            dummies.append(t)
    out = compiled(*dummies)
    if torch.is_grad_enabled() and out.requires_grad:
        out.backward(torch.zeros_like(out))


def _make_inject_runner(
    n: int, width: int, *, dtype: torch.dtype, device: torch.device
) -> Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]:
    def _inject_inner(
        residual: torch.Tensor, inject: torch.Tensor, x: torch.Tensor
    ) -> torch.Tensor:
        s, b, n_c = residual.shape
        update = inject.unsqueeze(-1) * x.unsqueeze(2)
        return (residual.view(s, b, n, width) + update).view(s, b, n_c).to(residual.dtype)

    compiled = cast(
        Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
        torch.compile(_inject_inner),
    )
    marked: set[
        tuple[bool, bool, bool, bool, bool, bool, bool, torch.dtype, torch.dtype, torch.dtype]
    ] = set()

    # Pre-warm the three standard inference/training specialization keys during
    # model load so startup probes (`T=2`) and the first live RPC never trigger
    # cold Inductor compilation or small-tensor Triton block heuristics.
    n_width = n * width
    for grad_on, reqs, leaves in (
        (False, (False, False, False), (True, True, True)),
        (True, (False, False, True), (True, True, False)),
        (True, (True, True, True), (False, False, False)),
    ):
        key = (grad_on, *reqs, *leaves, dtype, dtype, dtype)
        with torch.set_grad_enabled(grad_on):
            dummies = (
                _make_warmup_tensor(
                    (_HC_WARMUP_TOKENS, 1, n_width),
                    dtype=dtype,
                    device=device,
                    requires_grad=reqs[0],
                    is_leaf=leaves[0],
                ),
                _make_warmup_tensor(
                    (_HC_WARMUP_TOKENS, 1, n),
                    dtype=dtype,
                    device=device,
                    requires_grad=reqs[1],
                    is_leaf=leaves[1],
                ),
                _make_warmup_tensor(
                    (_HC_WARMUP_TOKENS, 1, width),
                    dtype=dtype,
                    device=device,
                    requires_grad=reqs[2],
                    is_leaf=leaves[2],
                ),
            )
            for d in dummies:
                torch._dynamo.mark_dynamic(d, 0)
            out = compiled(*dummies)
            if grad_on and out.requires_grad:
                out.backward(torch.zeros_like(out))
            del out, dummies
        marked.add(key)

    def run(residual: torch.Tensor, inject: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        key = (
            torch.is_grad_enabled(),
            residual.requires_grad,
            inject.requires_grad,
            x.requires_grad,
            residual.is_leaf,
            inject.is_leaf,
            x.is_leaf,
            residual.dtype,
            inject.dtype,
            x.dtype,
        )
        if key not in marked:
            if int(residual.shape[0]) < _HC_WARMUP_THRESHOLD:
                _warmup_dynamic(
                    compiled,
                    (residual, inject, x),
                    _HC_WARMUP_TOKENS,
                    dynamic_indices=(0, 1, 2),
                )
            else:
                torch._dynamo.mark_dynamic(residual, 0)
                torch._dynamo.mark_dynamic(inject, 0)
                torch._dynamo.mark_dynamic(x, 0)
            out = compiled(residual, inject, x)
            marked.add(key)
            return out
        return compiled(residual, inject, x)

    return run


def _make_mix_runner(
    n: int, width: int, *, dtype: torch.dtype, device: torch.device
) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
    def _mix_inner(up: torch.Tensor, normalized: torch.Tensor) -> torch.Tensor:
        gates = up.sigmoid().unflatten(-1, (n, width))
        return (gates * normalized.unflatten(-1, (n, width))).mean(-2)

    compiled = cast(
        Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        torch.compile(_mix_inner),
    )
    marked: set[tuple[bool, bool, bool, bool, bool, torch.dtype, torch.dtype]] = set()

    n_width = n * width
    for grad_on, reqs, leaves in (
        (False, (False, False), (True, True)),
        (True, (False, False), (True, True)),
        (True, (True, True), (False, False)),
    ):
        key = (grad_on, *reqs, *leaves, dtype, dtype)
        with torch.set_grad_enabled(grad_on):
            dummies = (
                _make_warmup_tensor(
                    (_HC_WARMUP_TOKENS, 1, n_width),
                    dtype=dtype,
                    device=device,
                    requires_grad=reqs[0],
                    is_leaf=leaves[0],
                ),
                _make_warmup_tensor(
                    (_HC_WARMUP_TOKENS, 1, n_width),
                    dtype=dtype,
                    device=device,
                    requires_grad=reqs[1],
                    is_leaf=leaves[1],
                ),
            )
            for d in dummies:
                torch._dynamo.mark_dynamic(d, 0)
            out = compiled(*dummies)
            if grad_on and out.requires_grad:
                out.backward(torch.zeros_like(out))
            del out, dummies
        marked.add(key)

    def run(up: torch.Tensor, normalized: torch.Tensor) -> torch.Tensor:
        key = (
            torch.is_grad_enabled(),
            up.requires_grad,
            normalized.requires_grad,
            up.is_leaf,
            normalized.is_leaf,
            up.dtype,
            normalized.dtype,
        )
        if key not in marked:
            if int(up.shape[0]) < _HC_WARMUP_THRESHOLD:
                _warmup_dynamic(
                    compiled,
                    (up, normalized),
                    _HC_WARMUP_TOKENS,
                    dynamic_indices=(0, 1),
                )
            else:
                torch._dynamo.mark_dynamic(up, 0)
                torch._dynamo.mark_dynamic(normalized, 0)
            out = compiled(up, normalized)
            marked.add(key)
            return out
        return compiled(up, normalized)

    return run


def _patch_hyper_connection_ops(
    chunks: Sequence[torch.nn.Module], device: torch.device
) -> tuple[int, int]:
    try:
        from megatron.bridge.models.qwen.modeling_qwen4_exp.gated_residual import (
            GatedResidualHyperConnection,
            gated_residual_group_rmsnorm,
        )
        from megatron.bridge.models.qwen.modeling_qwen4_exp.gated_residual_math import (
            activate_residual_gate,
            mix_residual_streams,
        )
    except ImportError:
        return 0, 0

    inject_runners: dict[
        tuple[int, int, torch.dtype],
        Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
    ] = {}
    mix_runners: dict[
        tuple[int, int, torch.dtype], Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
    ] = {}
    failed_inject: set[tuple[int, int, torch.dtype]] = set()
    failed_mix: set[tuple[int, int, torch.dtype]] = set()
    patched_inject = 0
    patched_mix = 0

    for chunk in chunks:
        for module in chunk.modules():
            if not isinstance(module, GatedResidualHyperConnection):
                continue
            n = getattr(module, "n", None)
            width = getattr(module, "hidden_size", None)
            norm_eps = getattr(module, "norm_eps", None)
            hc_norm = getattr(module, "hc_norm", None)
            hc_weight = getattr(hc_norm, "weight", None) if hc_norm is not None else None
            if (
                not isinstance(n, int)
                or n <= 0
                or not isinstance(width, int)
                or width <= 0
                or not isinstance(norm_eps, float)
                or not isinstance(hc_weight, torch.Tensor)
                or not hasattr(module, "input_mix_weight_down")
                or not hasattr(module, "input_mix_weight_up")
                or not hasattr(module, "_mix")
            ):
                continue

            hc_dtype = hc_weight.dtype
            shape_key = (n, width, hc_dtype)
            n_width = n * width
            hc = cast(_HyperConnectionModule, module)

            if shape_key not in failed_mix:
                mix_run = mix_runners.get(shape_key)
                if mix_run is None:
                    try:
                        mix_run = _make_mix_runner(n, width, dtype=hc_dtype, device=device)
                    except Exception:
                        _LOG.warning(
                            "disabling compiled HC mix fusion for %s; falling back to eager",
                            shape_key,
                            exc_info=True,
                        )
                        failed_mix.add(shape_key)
                    else:
                        mix_runners[shape_key] = mix_run
                if mix_run is not None:
                    hc._mix = types.MethodType(
                        _make_patched_hc_mix(
                            n=n,
                            n_width=n_width,
                            mix_run=mix_run,
                            group_rmsnorm=gated_residual_group_rmsnorm,
                            activate_gate=activate_residual_gate,
                            fallback_mix=mix_residual_streams,
                        ),
                        hc,
                    )
                    patched_mix += 1

            if (
                hc.block_inject_weight is not None
                and hasattr(module, "_inject")
                and shape_key not in failed_inject
            ):
                inject_run = inject_runners.get(shape_key)
                if inject_run is None:
                    try:
                        inject_run = _make_inject_runner(n, width, dtype=hc_dtype, device=device)
                    except Exception:
                        _LOG.warning(
                            "disabling compiled HC inject fusion for %s; falling back to eager",
                            shape_key,
                            exc_info=True,
                        )
                        failed_inject.add(shape_key)
                    else:
                        inject_runners[shape_key] = inject_run
                if inject_run is not None:
                    # Plain function on instance `__dict__` preserves `@staticmethod`
                    # call semantics (`self._inject(residual, inject, x, bias, n)`).
                    hc._inject = _make_patched_hc_inject(
                        n=n,
                        width=width,
                        n_width=n_width,
                        inject_run=inject_run,
                        orig_inject=hc._inject,
                    )
                    patched_inject += 1

    return patched_inject, patched_mix


def _make_patched_hc_inject(
    *,
    n: int,
    width: int,
    n_width: int,
    inject_run: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
    orig_inject: Callable[
        [torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, int], torch.Tensor
    ],
) -> Callable[[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, int], torch.Tensor]:
    def _patched_inject(
        residual: torch.Tensor,
        inject: torch.Tensor,
        x: torch.Tensor,
        bias: torch.Tensor | None,
        streams: int,
    ) -> torch.Tensor:
        if (
            bias is None
            and streams == n
            and residual.is_cuda
            and residual.ndim == 3
            and inject.ndim == 3
            and x.ndim == 3
            and residual.shape[0] >= 2
            and residual.shape[1] == 1
            and residual.shape[:2] == inject.shape[:2] == x.shape[:2]
            and residual.shape[2] == n_width
            and inject.shape[2] == n
            and x.shape[2] == width
            and residual.is_contiguous()
            and inject.is_contiguous()
            and x.is_contiguous()
        ):
            return inject_run(residual, inject, x)
        return orig_inject(residual, inject, x, bias, streams)

    return _patched_inject


def _make_patched_hc_mix(
    *,
    n: int,
    n_width: int,
    mix_run: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    group_rmsnorm: Callable[[torch.Tensor, torch.Tensor, int, float], torch.Tensor],
    activate_gate: Callable[[torch.Tensor, int], torch.Tensor],
    fallback_mix: Callable[[torch.Tensor, torch.Tensor, int], torch.Tensor],
) -> Callable[[_HyperConnectionModule, torch.Tensor], tuple[torch.Tensor, torch.Tensor | None]]:
    def _patched_mix(
        self: _HyperConnectionModule, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        streams = self.n
        xn = group_rmsnorm(hidden_states, self.hc_norm.weight, streams, self.norm_eps)
        down = activate_gate(self.input_mix_weight_down(xn), streams)
        up = self.input_mix_weight_up(down)
        if (
            streams == n
            and up.is_cuda
            and up.ndim == 3
            and up.shape == xn.shape
            and up.shape[0] >= 2
            and up.shape[1] == 1
            and up.shape[2] == n_width
            and up.is_contiguous()
            and xn.is_contiguous()
        ):
            block_input = mix_run(up, xn)
        else:
            block_input = fallback_mix(up, xn, streams)
        if self.block_inject_weight is None:
            return block_input, None
        inject = 2.0 * torch.sigmoid(self.block_inject_weight(xn) / streams)
        return block_input, inject

    return _patched_mix


def _make_gdn_norm_runner(
    head_dim: int,
    eps: float,
    zero_centered: bool,
    *,
    weight_template: torch.Tensor,
    device: torch.device,
) -> Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]:
    def _gdn_norm_inner(x: torch.Tensor, weight: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        x_dtype = x.dtype
        x_f = x.float()
        rstd = torch.rsqrt(x_f.square().mean(-1, keepdim=True) + eps)
        gamma = (1.0 + weight.float()) if zero_centered else weight.float()
        normalized = (x_f * rstd * gamma).to(x_dtype)
        return (normalized * torch.sigmoid(gate.float())).to(x_dtype)

    compiled = cast(
        Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
        torch.compile(_gdn_norm_inner),
    )
    marked: set[tuple[bool, bool, bool, bool, bool, torch.dtype, torch.dtype, torch.dtype]] = set()

    w_dtype = weight_template.dtype
    for grad_on, reqs, leaves in (
        (False, (False, False), (True, True)),
        (True, (True, True), (False, False)),
    ):
        key = (grad_on, *reqs, *leaves, w_dtype, w_dtype, w_dtype)
        with torch.set_grad_enabled(grad_on):
            dx = _make_warmup_tensor(
                (_GDN_WARMUP_ROWS, head_dim),
                dtype=w_dtype,
                device=device,
                requires_grad=reqs[0],
                is_leaf=leaves[0],
            )
            dg = _make_warmup_tensor(
                (_GDN_WARMUP_ROWS, head_dim),
                dtype=w_dtype,
                device=device,
                requires_grad=reqs[1],
                is_leaf=leaves[1],
            )
            torch._dynamo.mark_dynamic(dx, 0)
            torch._dynamo.mark_dynamic(dg, 0)
            out = compiled(dx, weight_template, dg)
            if grad_on and out.requires_grad:
                out.backward(torch.zeros_like(out))
            del out, dx, dg
        marked.add(key)

    def run(x: torch.Tensor, weight: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        # Upstream `Qwen4ExpGatedDeltaNet._apply_gated_norm` takes 4-D inputs
        # `[batch, seq_len, num_v_heads_local, value_head_dim]`, flattens both
        # to 2-D `(-1, head_dim)`, and returns 2-D in `x.dtype` (callers
        # immediately `.reshape(batch, seq_len, -1)`).
        x_2d = x.reshape(-1, head_dim)
        if not x_2d.is_contiguous():
            x_2d = x_2d.contiguous()
        g_2d = gate.reshape(-1, head_dim)
        if not g_2d.is_contiguous():
            g_2d = g_2d.contiguous()
        key = (
            torch.is_grad_enabled(),
            x_2d.requires_grad,
            g_2d.requires_grad,
            x_2d.is_leaf,
            g_2d.is_leaf,
            x_2d.dtype,
            weight.dtype,
            g_2d.dtype,
        )
        if key not in marked:
            if int(x_2d.shape[0]) < _GDN_WARMUP_THRESHOLD:
                _warmup_dynamic(
                    compiled,
                    (x_2d, weight, g_2d),
                    _GDN_WARMUP_ROWS,
                    dynamic_indices=(0, 2),
                )
            else:
                torch._dynamo.mark_dynamic(x_2d, 0)
                torch._dynamo.mark_dynamic(g_2d, 0)
            out = compiled(x_2d, weight, g_2d)
            marked.add(key)
            return out
        return compiled(x_2d, weight, g_2d)

    return run


def _patch_gdn_gated_norm(chunks: Sequence[torch.nn.Module], device: torch.device) -> int:
    try:
        from megatron.bridge.models.qwen.modeling_qwen4_exp.model import Qwen4ExpGatedDeltaNet
    except ImportError:
        return 0

    runners: dict[
        tuple[int, float, bool, torch.dtype],
        Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
    ] = {}
    failed: set[tuple[int, float, bool, torch.dtype]] = set()
    patched = 0
    for chunk in chunks:
        for module in chunk.modules():
            if not isinstance(module, Qwen4ExpGatedDeltaNet):
                continue
            cfg = getattr(module, "config", None)
            if getattr(cfg, "linear_attention_output_gate_activation", None) != "sigmoid":
                continue
            out_norm = getattr(module, "out_norm", None)
            if (
                not isinstance(out_norm, torch.nn.Module)
                or "RMSNorm" not in type(out_norm).__name__
                or getattr(out_norm, "bias", None) is not None
                or getattr(out_norm, "normalization", "RMSNorm") != "RMSNorm"
            ):
                continue
            weight = getattr(out_norm, "weight", None)
            eps = getattr(out_norm, "eps", None)
            zero_centered = getattr(out_norm, "zero_centered_gamma", None)
            if (
                not isinstance(weight, torch.Tensor)
                or weight.ndim != 1
                or not weight.is_cuda
                or weight.requires_grad
                or not isinstance(eps, float)
                or not isinstance(zero_centered, bool)
            ):
                continue

            head_dim = int(weight.shape[0])
            norm_key = (head_dim, eps, zero_centered, weight.dtype)
            if norm_key in failed:
                continue
            runner = runners.get(norm_key)
            if runner is None:
                try:
                    runner = _make_gdn_norm_runner(
                        head_dim, eps, zero_centered, weight_template=weight, device=device
                    )
                except Exception:
                    _LOG.warning(
                        "disabling compiled GDN gated-norm fusion for %s; falling back to eager",
                        norm_key,
                        exc_info=True,
                    )
                    failed.add(norm_key)
                    continue
                runners[norm_key] = runner
            gdn = cast(_Qwen4GdnModule, module)
            orig_apply = gdn._apply_gated_norm
            gdn._apply_gated_norm = types.MethodType(
                _make_patched_gdn_norm(head_dim=head_dim, runner=runner, orig_apply=orig_apply),
                gdn,
            )
            patched += 1
    return patched


def _make_patched_gdn_norm(
    *,
    head_dim: int,
    runner: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
    orig_apply: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
) -> Callable[[_Qwen4GdnModule, torch.Tensor, torch.Tensor], torch.Tensor]:
    def _patched_apply(self: _Qwen4GdnModule, x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        weight = self.out_norm.weight
        if (
            x.is_cuda
            and gate.is_cuda
            and weight.is_cuda
            and not weight.requires_grad
            and x.shape[-1] == head_dim
            and gate.shape[-1] == head_dim
            and x.numel() == gate.numel()
            and x.numel() >= 2 * head_dim
            and weight.shape == (head_dim,)
        ):
            return runner(x, weight, gate)
        return orig_apply(x, gate)

    return _patched_apply
