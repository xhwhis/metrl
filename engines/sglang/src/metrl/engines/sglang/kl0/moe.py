"""KL0 hooks for bitwise Megatron-SGLang parity on standard BF16 MoE models.

Replaces SGLang's MoE TopK routing, grouped GEMM execution, LoRA B pre-scaling,
and expert combine with the shared `metrl.kl0.moe` fixed-tile
(`64x128x64`) batch-invariant Triton kernel and ascending-expert-ID
FP64->FP32->BF16 combine across eager prefill and CUDA graph decode.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol, cast

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from metrl.kl0.moe import (
    TileTable,
    build_tiles_from_group_ids,
    run_grouped_gemm,
)

from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
from sglang.srt.layers.moe import topk as moe_topk
from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
from sglang.srt.lora.backend import base_backend as lora_base_backend
from sglang.srt.lora.backend.torch_backend import (
    TorchNativeLoRABackend,
    TorchNativeLoRABatchInfo,
)
from sglang.srt.lora.layers import FusedMoEWithLoRA
from sglang.srt.lora.mem_pool import LoRAMemoryPool
from sglang.srt.lora.utils import MoELoRABatchInfo, get_batch_token_counts
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.runner import get_is_capture_mode
from sglang.srt.models import qwen2_moe
from sglang.srt.runtime_context import LoRABatchLayout

__all__ = [
    "MoELoRAPayload",
    "install_kl0_moe_hooks",
    "kl0_fused_topk_torch_native",
    "kl0_moe_forward",
]


@dataclass(frozen=True, slots=True)
class MoELoRAPayload:
    """Per-layer MoE LoRA weights and per-batch routing metadata."""

    gate_up_lora_a: torch.Tensor
    gate_up_lora_b: torch.Tensor
    down_lora_a: torch.Tensor
    down_lora_b: torch.Tensor
    token_lora_mapping: torch.Tensor
    lora_ranks: torch.Tensor
    scalings: torch.Tensor
    max_lora_rank: int
    has_active_lora: bool
    experts_shared_outer_loras: bool


class _Kl0Marker(Protocol):
    _metrl_kl0: bool


class _MoeRunnerConfigLike(Protocol):
    activation: str
    is_gated: bool
    apply_router_weight_on_input: bool
    no_combine: bool
    routed_scaling_factor: float | None
    gemm1_alpha: float | None
    gemm1_clamp_limit: float | None
    swiglu_limit: float | None
    num_fused_shared_experts: int | None


class _FusedMoELike(Protocol):
    w13_weight: torch.Tensor
    w2_weight: torch.Tensor
    moe_runner_config: _MoeRunnerConfigLike
    should_fuse_routed_scaling_factor_in_topk: bool
    moe_tp_size: int
    moe_ep_size: int
    quant_method: object


class _FusedMoECls(Protocol):
    forward_impl: Callable[
        [_FusedMoELike, torch.Tensor, moe_topk.TopKOutput, tuple[object, ...] | None],
        torch.Tensor,
    ]


class _BatchInfoLike(Protocol):
    scalings: torch.Tensor


class _LoRABackendLike(Protocol):
    def get_batch_info(self, layout: LoRABatchLayout | None = None) -> _BatchInfoLike | None: ...


class _LoRAInfoLike(Protocol):
    gate_up_lora_a_weights: torch.Tensor
    gate_up_lora_b_weights: torch.Tensor
    down_lora_a_weights: torch.Tensor
    down_lora_b_weights: torch.Tensor
    token_lora_mapping: torch.Tensor
    lora_ranks: torch.Tensor
    max_lora_rank: int
    has_active_lora: bool
    experts_shared_outer_loras: bool


class _FusedMoEWithLoRALike(Protocol):
    base_layer: _FusedMoELike
    lora_backend: _LoRABackendLike

    def _get_lora_info(self) -> _LoRAInfoLike: ...


class _FusedMoEWithLoRAForwardFn(Protocol):
    def __call__(
        self,
        layer: _FusedMoEWithLoRALike,
        /,
        hidden_states: torch.Tensor,
        topk_output: moe_topk.TopKOutput,
        **kwargs: object,
    ) -> torch.Tensor: ...


class _FusedMoEWithLoRACls(Protocol):
    forward: _FusedMoEWithLoRAForwardFn


class _TopKLike(Protocol):
    def forward_native(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        *,
        num_token_non_padded: torch.Tensor | None = None,
        expert_location_dispatch_info: object = None,
        dynamic_expert_bias: torch.Tensor | None = None,
        router_logits_partials: torch.Tensor | None = None,
    ) -> moe_topk.TopKOutput: ...


class _TopKForwardFn(Protocol):
    def __call__(
        self,
        layer: _TopKLike,
        /,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        *,
        num_token_non_padded: torch.Tensor | None = None,
        expert_location_dispatch_info: object = None,
        dynamic_expert_bias: torch.Tensor | None = None,
        router_logits_partials: torch.Tensor | None = None,
    ) -> moe_topk.TopKOutput: ...


class _TopKCls(Protocol):
    forward_cuda: _TopKForwardFn


class _FusedTopKFn(Protocol):
    def __call__(
        self,
        hidden_states: torch.Tensor,
        gating_output: torch.Tensor,
        topk: int,
        renormalize: bool,
        correction_bias: torch.Tensor | None = None,
        scoring_func: str = "softmax",
    ) -> tuple[torch.Tensor, torch.Tensor]: ...


class _TopKModule(Protocol):
    TopK: _TopKCls
    fused_topk_torch_native: _FusedTopKFn
    fused_topk_native: _FusedTopKFn


class _LoRAAdapterLike(Protocol):
    scaling: float


class _LoadLoraWeightFn(Protocol):
    def __call__(
        self,
        pool: object,
        /,
        uid: str | None,
        buffer_id: int,
        lora_adapter: _LoRAAdapterLike | None,
        lora_modules: object,
        lora_embed_tokens_module: object,
        lora_lm_head_module: object,
    ) -> None: ...


class _LoRAMemoryPoolCls(Protocol):
    load_lora_weight_to_buffer: _LoadLoraWeightFn


class _Qwen2MoeBlockLike(Protocol):
    shared_expert_gate: Callable[[torch.Tensor], torch.Tensor] | None


class _Qwen2MoeBlockCls(Protocol):
    _gate_shared_output_out_of_place: Callable[
        [_Qwen2MoeBlockLike, torch.Tensor, torch.Tensor], torch.Tensor
    ]


class _Qwen2MoeModule(Protocol):
    Qwen2MoeSparseMoeBlock: _Qwen2MoeBlockCls
    fused_gate_sigmoid_mul_add: Callable[
        [torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], None
    ]


class _TorchNativeMoeBackendLike(Protocol):
    is_moe_lora: bool


class _TorchNativeMoeBackendCls(Protocol):
    _add_moe_lora_info: Callable[
        [_TorchNativeMoeBackendLike, ForwardBatch, TorchNativeLoRABatchInfo],
        TorchNativeLoRABatchInfo,
    ]


class _ComputeMoeLoraInfoFn(Protocol):
    def __call__(
        self,
        num_tokens: int,
        seg_indptr: torch.Tensor,
        lora_ranks: torch.Tensor,
        weight_indices: torch.Tensor,
        adapter_enabled: torch.Tensor | None,
        token_lora_mapping: torch.Tensor | None,
        max_len: int,
        bucket_len: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]: ...


class _LoraBaseBackendModule(Protocol):
    _compute_moe_lora_info: _ComputeMoeLoraInfoFn


@triton.jit
def _kl0_moe_combine_kernel(
    fc2_ptr: tl.tensor,
    topk_ids_ptr: tl.tensor,
    slot_order_ptr: tl.tensor,
    out_ptr: tl.tensor,
    hidden: int,
    num_experts: int,
    stride_fc2_t: int,
    stride_fc2_k: int,
    stride_fc2_h: int,
    stride_id_t: int,
    stride_id_k: int,
    stride_ord_t: int,
    stride_ord_k: int,
    stride_out_t: int,
    stride_out_h: int,
    TOPK: tl.constexpr,
    BLOCK_H: tl.constexpr,
) -> None:
    token = tl.program_id(0).to(tl.int64)
    offsets = tl.program_id(1).to(tl.int64) * BLOCK_H + tl.arange(0, BLOCK_H).to(tl.int64)
    in_hidden = offsets < hidden
    acc = tl.zeros([BLOCK_H], dtype=tl.float32)
    rank_partial = tl.zeros([BLOCK_H], dtype=tl.float64)
    for step in tl.static_range(TOPK):
        slot = tl.load(slot_order_ptr + token * stride_ord_t + step * stride_ord_k).to(tl.int64)
        eid = tl.load(topk_ids_ptr + token * stride_id_t + slot * stride_id_k)
        valid = (eid >= 0) & (eid < num_experts)
        vals = tl.load(
            fc2_ptr + token * stride_fc2_t + slot * stride_fc2_k + offsets * stride_fc2_h,
            mask=in_hidden & valid,
            other=0.0,
        )
        rank_partial += vals.to(tl.float64)
    acc += rank_partial.to(tl.float32)
    tl.store(
        out_ptr + token * stride_out_t + offsets * stride_out_h,
        acc.to(out_ptr.dtype.element_ty),
        mask=in_hidden,
    )


def kl0_fused_topk_torch_native(
    hidden_states: torch.Tensor,
    gating_output: torch.Tensor,
    topk: int,
    renormalize: bool,
    correction_bias: torch.Tensor | None = None,
    scoring_func: str = "softmax",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Matches Megatron `topk_routing_with_score_function` bit for bit."""
    if correction_bias is not None or scoring_func.lower() != "softmax":
        raise RuntimeError(
            f"KL0 MoE TopK requires bias-free softmax routing, "
            f"got correction_bias={correction_bias is not None}, scoring_func={scoring_func!r}"
        )
    if gating_output.dtype is not torch.bfloat16:
        raise RuntimeError(
            f"KL0 MoE TopK requires bfloat16 router logits, got {gating_output.dtype}"
        )
    assert hidden_states.shape[0] == gating_output.shape[0], (
        f"token count mismatch between hidden_states ({hidden_states.shape[0]}) "
        f"and gating_output ({gating_output.shape[0]})"
    )
    if renormalize:
        scores, topk_ids = torch.topk(gating_output, k=topk, dim=-1, sorted=True)
        topk_weights = torch.softmax(scores, dim=-1, dtype=torch.float32)
    else:
        scores = torch.softmax(gating_output, dim=-1, dtype=torch.float32)
        topk_weights, topk_ids = torch.topk(scores, k=topk, dim=-1, sorted=True)
    return topk_weights, topk_ids.to(torch.int32)


def kl0_moe_forward(
    layer: _FusedMoELike,
    hidden_states: torch.Tensor,
    topk_output: moe_topk.TopKOutput,
    *,
    lora_payload: MoELoRAPayload | None = None,
) -> torch.Tensor:
    """Executes standard unquantized BF16 MoE (base + optional LoRA) with
    Megatron-identical fixed-tile grouped GEMMs and combine order."""
    w13 = getattr(layer, "w13_weight", None)
    w2 = getattr(layer, "w2_weight", None)
    b13 = getattr(layer, "w13_weight_bias", None)
    b2 = getattr(layer, "w2_weight_bias", None)
    cfg = layer.moe_runner_config
    if (
        not isinstance(w13, torch.Tensor)
        or not isinstance(w2, torch.Tensor)
        or w13.dtype is not torch.bfloat16
        or w2.dtype is not torch.bfloat16
        or b13 is not None
        or b2 is not None
        or cfg.activation != "silu"
        or not cfg.is_gated
        or cfg.apply_router_weight_on_input
        or cfg.no_combine
        or cfg.gemm1_alpha is not None
        or cfg.gemm1_clamp_limit is not None
        or cfg.swiglu_limit is not None
        or cfg.num_fused_shared_experts not in (None, 0)
        or layer.moe_tp_size != 1
        or layer.moe_ep_size != 1
        or getattr(layer.quant_method, "w13_swiglu_interleaved", False)
    ):
        raise RuntimeError(
            "KL0 MoE requires standard unquantized bias-free BF16 gated SiLU MoE with "
            "moe_tp_size=1 and moe_ep_size=1"
        )
    if hidden_states.shape[0] == 0:
        return torch.empty_like(hidden_states)
    if hidden_states.ndim != 2 or hidden_states.dtype is not torch.bfloat16:
        raise RuntimeError(
            f"KL0 MoE expects 2-D bfloat16 hidden_states, got {tuple(hidden_states.shape)} "
            f"{hidden_states.dtype}"
        )
    if not moe_topk.TopKOutputChecker.format_is_standard(topk_output):
        raise RuntimeError(f"KL0 MoE requires StandardTopKOutput, got {type(topk_output).__name__}")

    num_experts = int(w13.shape[0])
    intermediate_size = int(w13.shape[1]) // 2
    hidden_size = int(w13.shape[2])
    assert int(w13.shape[1]) == 2 * intermediate_size, "w13 must hold gate and up projections"
    assert int(w2.shape[0]) == num_experts and int(w2.shape[1]) == hidden_size, (
        "w2 shape must match w13 expert count and hidden_size"
    )
    assert int(w2.shape[2]) == intermediate_size, "w2 input dim must match intermediate_size"
    assert int(hidden_states.shape[1]) == hidden_size, (
        "hidden_states width must match w13 input dim"
    )

    topk_ids = topk_output.topk_ids
    topk_weights = topk_output.topk_weights
    num_tokens = int(topk_ids.shape[0])
    top_k = int(topk_ids.shape[1])
    num_routes = num_tokens * top_k
    assert num_tokens == int(hidden_states.shape[0]), (
        "topk_ids token count must match hidden_states"
    )

    routed_scaling = cfg.routed_scaling_factor
    if routed_scaling not in (None, 1.0) and not layer.should_fuse_routed_scaling_factor_in_topk:
        topk_weights = topk_weights.float() * float(routed_scaling)
    probs = topk_weights.to(hidden_states.dtype)

    valid_route = (topk_ids >= 0) & (topk_ids < num_experts)
    b_tiles = build_tiles_from_group_ids(topk_ids.reshape(-1), num_experts)
    fc1 = run_grouped_gemm(hidden_states, w13, b_tiles, num_routes, in_div=top_k)

    run_lora = (
        lora_payload is not None
        and lora_payload.max_lora_rank > 0
        and (get_is_capture_mode() or lora_payload.has_active_lora)
    )
    l_tiles: TileTable | None = None
    route_scale: torch.Tensor | None = None
    if run_lora:
        assert lora_payload is not None, "run_lora requires lora_payload"
        assert not lora_payload.experts_shared_outer_loras, (
            "KL0 MoE does not support experts_shared_outer_loras"
        )
        max_r = lora_payload.max_lora_rank
        num_loras = int(lora_payload.gate_up_lora_a.shape[0])
        tok_lid = lora_payload.token_lora_mapping[:num_tokens]
        lora_ranks = lora_payload.lora_ranks
        scalings = lora_payload.scalings
        lid_clamped = tok_lid.clamp_min(0).long()
        active = (tok_lid >= 0) & (lora_ranks[lid_clamped] > 0)
        v_gids = torch.where(
            active[:, None] & valid_route,
            tok_lid[:, None] * num_experts + topk_ids,
            -1,
        ).reshape(-1)
        l_tiles = build_tiles_from_group_ids(v_gids, num_loras * num_experts)
        route_scale = (
            torch.where(active, scalings[lid_clamped].float(), 0.0)[:, None]
            .expand(num_tokens, top_k)
            .reshape(num_routes, 1)
        )
        # SGLang duplicates shared gate_up lora_A across [0:max_r] and [max_r:2*max_r];
        # slicing [:max_r] keeps a zero-copy 4-D strided view matching Megatron's FC1 A.
        a13_slice = lora_payload.gate_up_lora_a[:, :, :max_r, :]
        mid1 = torch.zeros(
            (num_routes, max_r), dtype=hidden_states.dtype, device=hidden_states.device
        )
        run_grouped_gemm(
            hidden_states,
            a13_slice,
            l_tiles,
            num_routes,
            in_div=top_k,
            out=mid1,
            has_lora_dim=True,
            experts_per_lora=num_experts,
        )
        mid1 = (mid1.float() * route_scale).to(hidden_states.dtype)
        run_grouped_gemm(
            mid1,
            lora_payload.gate_up_lora_b,
            l_tiles,
            num_routes,
            in_div=1,
            out=fc1,
            add_to_out=True,
            has_lora_dim=True,
            group_k=lora_ranks,
            experts_per_lora=num_experts,
        )

    act = F.silu(fc1[:, :intermediate_size]) * fc1[:, intermediate_size:]
    act = (act * probs.reshape(num_routes, 1)).to(hidden_states.dtype)
    fc2 = run_grouped_gemm(act, w2, b_tiles, num_routes, in_div=1)

    if run_lora:
        assert lora_payload is not None, "run_lora requires lora_payload"
        assert l_tiles is not None, "run_lora requires l_tiles"
        assert route_scale is not None, "run_lora requires route_scale"
        max_r = lora_payload.max_lora_rank
        mid2 = torch.zeros(
            (num_routes, max_r), dtype=hidden_states.dtype, device=hidden_states.device
        )
        run_grouped_gemm(
            act,
            lora_payload.down_lora_a,
            l_tiles,
            num_routes,
            in_div=1,
            out=mid2,
            has_lora_dim=True,
            experts_per_lora=num_experts,
        )
        mid2 = (mid2.float() * route_scale).to(hidden_states.dtype)
        run_grouped_gemm(
            mid2,
            lora_payload.down_lora_b,
            l_tiles,
            num_routes,
            in_div=1,
            out=fc2,
            add_to_out=True,
            has_lora_dim=True,
            group_k=lora_payload.lora_ranks,
            experts_per_lora=num_experts,
        )

    sort_keys = torch.where(valid_route, topk_ids, num_experts)
    _, slot_order = sort_keys.sort(dim=-1, stable=True)
    out = torch.empty(
        (num_tokens, hidden_size), dtype=hidden_states.dtype, device=hidden_states.device
    )
    block_h = min(int(triton.next_power_of_2(hidden_size)), 512)
    fc2_3d = fc2.view(num_tokens, top_k, hidden_size)
    with torch.cuda.device(hidden_states.device):
        _kl0_moe_combine_kernel[(num_tokens, triton.cdiv(hidden_size, block_h))](
            fc2_3d,
            topk_ids,
            slot_order,
            out,
            hidden_size,
            num_experts,
            fc2_3d.stride(0),
            fc2_3d.stride(1),
            fc2_3d.stride(2),
            topk_ids.stride(0),
            topk_ids.stride(1),
            slot_order.stride(0),
            slot_order.stride(1),
            out.stride(0),
            out.stride(1),
            TOPK=top_k,
            BLOCK_H=block_h,
            num_warps=4,
        )
    return out


def install_kl0_moe_hooks() -> None:
    """Installs idempotent KL0 MoE hooks on SGLang's TopK, MoE, and LoRA
    memory pool classes."""
    if getattr(FusedMoE.forward_impl, "_metrl_kl0", False):
        return

    for obj, attr in (
        (moe_topk.TopK, "forward_cuda"),
        (moe_topk, "fused_topk_torch_native"),
        (moe_topk, "fused_topk_native"),
        (LoRAMemoryPool, "load_lora_weight_to_buffer"),
        (FusedMoEWithLoRA, "forward"),
        (FusedMoE, "forward_impl"),
        (qwen2_moe.Qwen2MoeSparseMoeBlock, "_gate_shared_output_out_of_place"),
        (qwen2_moe, "fused_gate_sigmoid_mul_add"),
        (TorchNativeLoRABackend, "_add_moe_lora_info"),
        (lora_base_backend, "_compute_moe_lora_info"),
    ):
        if not hasattr(obj, attr):
            raise RuntimeError(f"KL0 MoE hook target {obj!r}.{attr} is missing in SGLang")

    topk_mod = cast(_TopKModule, moe_topk)
    topk_cls = topk_mod.TopK
    pool_cls = cast(_LoRAMemoryPoolCls, LoRAMemoryPool)
    fused_moe_cls = cast(_FusedMoECls, FusedMoE)
    fused_moe_lora_cls = cast(_FusedMoEWithLoRACls, FusedMoEWithLoRA)
    qwen2_mod = cast(_Qwen2MoeModule, qwen2_moe)
    qwen2_block_cls = qwen2_mod.Qwen2MoeSparseMoeBlock
    torch_backend_cls = cast(_TorchNativeMoeBackendCls, TorchNativeLoRABackend)
    base_backend_mod = cast(_LoraBaseBackendModule, lora_base_backend)

    orig_topk_forward_cuda = topk_cls.forward_cuda
    orig_fused_topk_torch_native = topk_mod.fused_topk_torch_native
    orig_fused_topk_native = topk_mod.fused_topk_native
    orig_load_lora_weight_to_buffer = pool_cls.load_lora_weight_to_buffer
    orig_fused_moe_forward_impl = fused_moe_cls.forward_impl
    orig_fused_moe_lora_forward = fused_moe_lora_cls.forward
    orig_qwen2_gate_shared = qwen2_block_cls._gate_shared_output_out_of_place
    orig_qwen2_fused_gate_add = qwen2_mod.fused_gate_sigmoid_mul_add
    orig_add_moe_lora_info = torch_backend_cls._add_moe_lora_info

    def _kl0_topk_forward_cuda(
        self: _TopKLike,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        *,
        num_token_non_padded: torch.Tensor | None = None,
        expert_location_dispatch_info: object = None,
        dynamic_expert_bias: torch.Tensor | None = None,
        router_logits_partials: torch.Tensor | None = None,
    ) -> moe_topk.TopKOutput:
        if is_batch_invariant_mode_enabled():
            return self.forward_native(
                hidden_states,
                router_logits,
                num_token_non_padded=num_token_non_padded,
                expert_location_dispatch_info=expert_location_dispatch_info,
                dynamic_expert_bias=dynamic_expert_bias,
                router_logits_partials=router_logits_partials,
            )
        return orig_topk_forward_cuda(
            self,
            hidden_states,
            router_logits,
            num_token_non_padded=num_token_non_padded,
            expert_location_dispatch_info=expert_location_dispatch_info,
            dynamic_expert_bias=dynamic_expert_bias,
            router_logits_partials=router_logits_partials,
        )

    def _kl0_load_lora_weight_to_buffer(
        self: object,
        uid: str | None,
        buffer_id: int,
        lora_adapter: _LoRAAdapterLike | None,
        lora_modules: object,
        lora_embed_tokens_module: object,
        lora_lm_head_module: object,
    ) -> None:
        if not is_batch_invariant_mode_enabled() or lora_adapter is None:
            orig_load_lora_weight_to_buffer(
                self,
                uid,
                buffer_id,
                lora_adapter,
                lora_modules,
                lora_embed_tokens_module,
                lora_lm_head_module,
            )
            return
        # Keep MoE lora_B unscaled in the GPU pool so KL0 scales the rank-r intermediate
        # in FP32 between A and B (matching Megatron), while leaving adapter.scaling intact
        # for batch_info.scalings.
        orig_scaling = lora_adapter.scaling
        lora_adapter.scaling = 1.0
        try:
            orig_load_lora_weight_to_buffer(
                self,
                uid,
                buffer_id,
                lora_adapter,
                lora_modules,
                lora_embed_tokens_module,
                lora_lm_head_module,
            )
        finally:
            lora_adapter.scaling = orig_scaling

    def _kl0_fused_moe_lora_forward(
        self: _FusedMoEWithLoRALike,
        hidden_states: torch.Tensor,
        topk_output: moe_topk.TopKOutput,
        **kwargs: object,
    ) -> torch.Tensor:
        if not is_batch_invariant_mode_enabled():
            return orig_fused_moe_lora_forward(self, hidden_states, topk_output, **kwargs)
        if kwargs.get("pre_quant_input") is not None:
            raise RuntimeError("KL0 MoE does not support pre_quant_input")
        batch_info = self.lora_backend.get_batch_info(LoRABatchLayout.TP_GLOBAL)
        if batch_info is None:
            return kl0_moe_forward(self.base_layer, hidden_states, topk_output, lora_payload=None)
        lora_info = self._get_lora_info()
        payload = MoELoRAPayload(
            gate_up_lora_a=lora_info.gate_up_lora_a_weights,
            gate_up_lora_b=lora_info.gate_up_lora_b_weights,
            down_lora_a=lora_info.down_lora_a_weights,
            down_lora_b=lora_info.down_lora_b_weights,
            token_lora_mapping=lora_info.token_lora_mapping,
            lora_ranks=lora_info.lora_ranks,
            scalings=batch_info.scalings,
            max_lora_rank=lora_info.max_lora_rank,
            has_active_lora=lora_info.has_active_lora,
            experts_shared_outer_loras=lora_info.experts_shared_outer_loras,
        )
        return kl0_moe_forward(self.base_layer, hidden_states, topk_output, lora_payload=payload)

    def _kl0_fused_moe_forward_impl(
        self: _FusedMoELike,
        hidden_states: torch.Tensor,
        topk_output: moe_topk.TopKOutput,
        pre_quant_input: tuple[object, ...] | None = None,
    ) -> torch.Tensor:
        if not is_batch_invariant_mode_enabled():
            return orig_fused_moe_forward_impl(self, hidden_states, topk_output, pre_quant_input)
        if pre_quant_input is not None:
            raise RuntimeError("KL0 MoE does not support pre_quant_input")
        return kl0_moe_forward(self, hidden_states, topk_output, lora_payload=None)

    def _kl0_qwen2_gate_shared_out_of_place(
        self: _Qwen2MoeBlockLike,
        hidden_states: torch.Tensor,
        shared_output: torch.Tensor,
    ) -> torch.Tensor:
        if not is_batch_invariant_mode_enabled():
            return orig_qwen2_gate_shared(self, hidden_states, shared_output)
        if self.shared_expert_gate is None:
            return shared_output
        return shared_output * F.sigmoid(self.shared_expert_gate(hidden_states))

    def _kl0_qwen2_fused_gate_sigmoid_mul_add(
        hidden_states: torch.Tensor,
        gate_weight: torch.Tensor,
        shared_output: torch.Tensor,
        final_hidden_states: torch.Tensor,
    ) -> None:
        if not is_batch_invariant_mode_enabled():
            orig_qwen2_fused_gate_add(
                hidden_states, gate_weight, shared_output, final_hidden_states
            )
            return
        w = gate_weight.unsqueeze(0) if gate_weight.ndim == 1 else gate_weight
        gated = shared_output * F.sigmoid(F.linear(hidden_states, w))
        final_hidden_states.add_(gated)

    def _kl0_add_moe_lora_info(
        self: _TorchNativeMoeBackendLike,
        forward_batch: ForwardBatch,
        batch_info: TorchNativeLoRABatchInfo,
    ) -> TorchNativeLoRABatchInfo:
        # Upstream `TorchNativeLoRABackend.prepare_lora_batch` merges consecutive
        # same-adapter eager requests into `batch_info.seg_indptr` without populating
        # `req_seg_indptr`, while `BaseLoRABackend._add_moe_lora_info` sizes the
        # Triton mapping grid from the unmerged per-request `max_len`. Use the merged
        # segment max length so every token in a merged segment is initialized.
        if (
            not is_batch_invariant_mode_enabled()
            or not self.is_moe_lora
            or batch_info.use_cuda_graph
            or batch_info.req_seg_indptr is not None
            or batch_info.req_weight_indices is not None
        ):
            return orig_add_moe_lora_info(self, forward_batch, batch_info)
        num_tokens, req_max_len = get_batch_token_counts(forward_batch)
        seg_max_len = (
            max(req_max_len, int(batch_info.max_len))
            if batch_info.max_len is not None
            else req_max_len
        )
        seg_indptr = batch_info.seg_indptr[: batch_info.num_segments + 1]
        req_to_lora = batch_info.weight_indices[: batch_info.num_segments]
        adapter_enabled, token_lora_mapping = base_backend_mod._compute_moe_lora_info(
            num_tokens,
            seg_indptr,
            batch_info.lora_ranks,
            req_to_lora,
            None,
            None,
            max_len=seg_max_len,
        )
        batch_info.moe_lora_info = MoELoRABatchInfo(
            seg_indptr=seg_indptr,
            req_to_lora=req_to_lora,
            adapter_enabled=adapter_enabled,
            token_lora_mapping=token_lora_mapping,
        )
        return batch_info

    def _guarded_fused_topk_torch_native(
        hidden_states: torch.Tensor,
        gating_output: torch.Tensor,
        topk: int,
        renormalize: bool,
        correction_bias: torch.Tensor | None = None,
        scoring_func: str = "softmax",
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not is_batch_invariant_mode_enabled():
            return orig_fused_topk_torch_native(
                hidden_states,
                gating_output,
                topk,
                renormalize,
                correction_bias=correction_bias,
                scoring_func=scoring_func,
            )
        return kl0_fused_topk_torch_native(
            hidden_states,
            gating_output,
            topk,
            renormalize,
            correction_bias=correction_bias,
            scoring_func=scoring_func,
        )

    def _guarded_fused_topk_native(
        hidden_states: torch.Tensor,
        gating_output: torch.Tensor,
        topk: int,
        renormalize: bool,
        correction_bias: torch.Tensor | None = None,
        scoring_func: str = "softmax",
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not is_batch_invariant_mode_enabled():
            return orig_fused_topk_native(
                hidden_states,
                gating_output,
                topk,
                renormalize,
                correction_bias=correction_bias,
                scoring_func=scoring_func,
            )
        return kl0_fused_topk_torch_native(
            hidden_states,
            gating_output,
            topk,
            renormalize,
            correction_bias=correction_bias,
            scoring_func=scoring_func,
        )

    cast(_Kl0Marker, _kl0_fused_moe_forward_impl)._metrl_kl0 = True

    topk_cls.forward_cuda = _kl0_topk_forward_cuda
    topk_mod.fused_topk_torch_native = _guarded_fused_topk_torch_native
    topk_mod.fused_topk_native = _guarded_fused_topk_native
    pool_cls.load_lora_weight_to_buffer = _kl0_load_lora_weight_to_buffer
    fused_moe_lora_cls.forward = _kl0_fused_moe_lora_forward
    fused_moe_cls.forward_impl = _kl0_fused_moe_forward_impl
    qwen2_block_cls._gate_shared_output_out_of_place = _kl0_qwen2_gate_shared_out_of_place
    qwen2_mod.fused_gate_sigmoid_mul_add = _kl0_qwen2_fused_gate_sigmoid_mul_add
    torch_backend_cls._add_moe_lora_info = _kl0_add_moe_lora_info
