"""Single-active-slot fast path, hybrid grouped-GEMM MoE acceleration, and
EP=1 identity dispatcher bypass for single-GPU (`tp_size == ep_size == 1`)
Megatron-Bridge `MultiLoRA` wrappers.

Upstream `MultiLoRALinear` and `MultiLoRAGroupedExpertLinear` support
heterogeneous multi-slot microbatches by stacking all `gpu_slots` adapter
weights, running `torch.repeat_interleave` (which forces a per-layer CUDA
stream sync), and sorting MoE expert tokens by `(slot, expert)` across
`gpu_slots * num_local_experts` groups. On 256-expert MoE checkpoints at
`max_lora_rank = 64`, that `torch.stack` alone overflows single-GPU memory.

In addition, Transformer Engine's default `TEGroupedLinear` stores `E` separate
frozen `weight0..weight{E-1}` parameters and dispatches `E` per-expert cuBLASLt
GEMMs in both forward and `dgrad` backward. Packing those frozen expert weights
layer-by-layer into contiguous `(E, out, in)` BF16 buffers (zero net VRAM delta)
and dispatching grouped GEMMs directly via cuBLASLt (`TE grouped_tensor` without
`Fp8Padding`) or `torch._grouped_mm` eliminates tens of thousands of small
kernel launches per step with bit-exact parity:
- Frozen base uses `TE grouped_tensor` up to `_TE_BASE_MAX_TOKENS_PER_EXPERT`
  (`<= 1024` tokens/expert, where cuBLASLt's per-expert tile selection beats
  CUTLASS's fixed 128x128 tile) and `torch._grouped_mm` above that
  threshold, sharing the same packed buffer.
- Active MoE LoRA (`A` and `B`) uses `TE grouped_tensor` (`~2.4x` faster than
  `torch._grouped_mm` on low-rank `r=16..64` because cuBLASLt picks narrow tiles).

Finally, MCore's `MoEAlltoAllTokenDispatcher` gates `sort_chunks_by_idxs` only
on `num_local_experts > 1`, running an identity `[0..E-1]` split+cat round trip
in forward and backward even when `ep_size == tp_size == 1`, and copies
`tokens_per_expert` GPU→CPU only for `TEGroupedMLP` and our hook to copy it
back. When `ep_size == tp_size == 1`, `moe_expert_capacity_factor` is unset,
and both `linear_fc1` and `linear_fc2` are packed bias-free GPU-offset experts,
we also keep `tokens_per_expert` resident on GPU (skipping `_maybe_dtoh_and_synchronize`
and `TEGroupedMLP.forward`'s `.tolist()`). For THD packs, we further install
per-instance sync-free GDN `_resolve_cu_seqlens` checks (backed by host-validated
`SingleSlotRoute.thd_context`) and a `QwenSparseSelfAttention._can_skip_indexer`
check bounded by host `packed_seq_params.max_seqlen_q` so packed short documents
never waste `QSAIndexer` runs or per-layer stream syncs.
"""

import contextlib
import inspect
import logging
import types
from collections.abc import Callable, Generator, Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol, cast

import torch
import torch.nn.functional as F
from metrl.engines.megatron.kl0_moe import frozen_kl0_grouped_mm, trainable_kl0_grouped_mm

_LOG = logging.getLogger(__name__)
_MAX_GROUPED_MM_GROUPS = 1023
# TE cuBLASLt grouped GEMM beats CUTLASS `torch._grouped_mm` across skewed
# 256-expert MoE packs (1.05x-1.29x faster through ~400+ tok/expert)
# because cuBLASLt selects per-expert tiles instead of a fixed 128x128.
_TE_BASE_MAX_TOKENS_PER_EXPERT = 1024


@dataclass(frozen=True, slots=True)
class _TEGroupedOps:
    gemm: Callable[..., object]
    storage: Callable[..., object]


def _load_te_grouped_ops(device: torch.device) -> _TEGroupedOps | None:
    if device.type != "cuda":
        return None
    try:
        from transformer_engine.pytorch.cpp_extensions.gemm import (
            general_grouped_gemm_for_grouped_tensor,
        )
        from transformer_engine.pytorch.module.grouped_linear import (
            is_module_grouped_tensor_path_supported,
        )
        from transformer_engine.pytorch.tensor.storage.grouped_tensor_storage import (
            GroupedTensorStorage,
        )
    except ImportError:
        return None
    if not is_module_grouped_tensor_path_supported(None, torch.bfloat16, device):
        return None
    return _TEGroupedOps(
        gemm=general_grouped_gemm_for_grouped_tensor,
        storage=GroupedTensorStorage,
    )


def _make_grouped_weight(te_ops: _TEGroupedOps, weight: torch.Tensor) -> object:
    num_experts, out_f, in_f = int(weight.shape[0]), int(weight.shape[1]), int(weight.shape[2])
    return te_ops.storage(
        shape=(num_experts * out_f, in_f),
        dtype=weight.dtype,
        num_tensors=num_experts,
        shapes=[(out_f, in_f)] * num_experts,
        quantizer=None,
        data=weight.reshape(-1),
    )


def _make_grouped_act(
    te_ops: _TEGroupedOps,
    x: torch.Tensor,
    split_sizes: torch.Tensor,
    offsets: torch.Tensor,
) -> object:
    return te_ops.storage(
        shape=(int(x.shape[0]), int(x.shape[1])),
        dtype=x.dtype,
        num_tensors=int(split_sizes.shape[0]),
        quantizer=None,
        data=x,
        first_dims=split_sizes,
        tensor_offsets=offsets,
    )


@dataclass(slots=True)
class PackedWeightHolder:
    """Mutable handle to a packed `(E, out, in)` frozen MoE weight buffer and
    its derived TE `GroupedTensorStorage`. Lets frozen-base sharding release
    and re-materialize the backing storage across forward and backward without
    leaving stale pointers in autograd contexts."""

    weight: torch.Tensor
    te_ops: _TEGroupedOps | None
    grouped: object | None = None

    def refresh_grouped(self) -> None:
        if self.te_ops is not None and self.weight.untyped_storage().nbytes() > 0:
            self.grouped = _make_grouped_weight(self.te_ops, self.weight)

    def clear_grouped(self) -> None:
        self.grouped = None


class _GradCtx(Protocol):
    needs_input_grad: Sequence[bool]
    saved_tensors: tuple[torch.Tensor, ...]

    def save_for_backward(self, *tensors: torch.Tensor) -> None: ...


class _FrozenGroupedCtx(_GradCtx, Protocol):
    holder: PackedWeightHolder


class _FrozenTECtx(_GradCtx, Protocol):
    holder: PackedWeightHolder
    in_f: int
    weight_dtype: torch.dtype
    te_ops: _TEGroupedOps


class _TrainableTECtx(_GradCtx, Protocol):
    te_ops: _TEGroupedOps
    has_accum: bool


class _FrozenGroupedMM(torch.autograd.Function):
    """Frozen-weight grouped BF16 linear (`y = x @ W^T`, `dX = dY @ W`) via
    `torch._grouped_mm`, skipping `dW` because base weights stay frozen."""

    @staticmethod
    def forward(
        ctx: object,
        x: torch.Tensor,
        holder: PackedWeightHolder,
        offsets: torch.Tensor,
    ) -> torch.Tensor:
        g_ctx = cast(_FrozenGroupedCtx, ctx)
        g_ctx.holder = holder
        g_ctx.save_for_backward(offsets)
        return torch._grouped_mm(x, holder.weight.transpose(-2, -1), offs=offsets)

    @staticmethod
    def backward(
        ctx: object,
        *grad_outputs: torch.Tensor,
    ) -> tuple[torch.Tensor | None, None, None]:
        grad_ctx = cast(_FrozenGroupedCtx, ctx)
        if not grad_ctx.needs_input_grad[0]:
            return None, None, None
        (offsets,) = grad_ctx.saved_tensors
        weight = grad_ctx.holder.weight
        grad_out = grad_outputs[0]
        if grad_out.dtype is not weight.dtype:
            grad_out = grad_out.to(dtype=weight.dtype)
        if not grad_out.is_contiguous():
            grad_out = grad_out.contiguous()
        grad_x = torch._grouped_mm(grad_out, weight, offs=offsets)
        return grad_x, None, None


class _FrozenTEGroupedMM(torch.autograd.Function):
    """Frozen-weight grouped BF16 linear via TE cuBLASLt `grouped_tensor`
    without `Fp8Padding`, skipping `dW` and saving only offset tensors."""

    @staticmethod
    def forward(
        ctx: object,
        x: torch.Tensor,
        holder: PackedWeightHolder,
        split_sizes: torch.Tensor,
        in_offs: torch.Tensor,
        out_offs: torch.Tensor,
        in_f: int,
        out_f: int,
        weight_dtype: torch.dtype,
        te_ops: _TEGroupedOps,
    ) -> torch.Tensor:
        grouped_weight = holder.grouped
        assert grouped_weight is not None, "grouped weight must be materialized before forward"
        out = torch.empty((int(x.shape[0]), out_f), dtype=x.dtype, device=x.device)
        te_ops.gemm(
            grouped_weight,
            _make_grouped_act(te_ops, x, split_sizes, in_offs),
            _make_grouped_act(te_ops, out, split_sizes, out_offs),
            layout="TN",
            use_split_accumulator=False,
        )
        te_ctx = cast(_FrozenTECtx, ctx)
        te_ctx.holder = holder
        te_ctx.in_f = in_f
        te_ctx.weight_dtype = weight_dtype
        te_ctx.te_ops = te_ops
        te_ctx.save_for_backward(split_sizes, in_offs, out_offs)
        return out

    @staticmethod
    def backward(
        ctx: object,
        *grad_outputs: torch.Tensor,
    ) -> tuple[torch.Tensor | None, None, None, None, None, None, None, None, None]:
        te_ctx = cast(_FrozenTECtx, ctx)
        if not te_ctx.needs_input_grad[0]:
            return None, None, None, None, None, None, None, None, None
        grouped_weight = te_ctx.holder.grouped
        assert grouped_weight is not None, "grouped weight must be materialized before backward"
        split_sizes, in_offs, out_offs = te_ctx.saved_tensors
        grad_out = grad_outputs[0]
        if grad_out.dtype is not te_ctx.weight_dtype:
            grad_out = grad_out.to(dtype=te_ctx.weight_dtype)
        if not grad_out.is_contiguous():
            grad_out = grad_out.contiguous()
        grad_x = torch.empty(
            (int(grad_out.shape[0]), te_ctx.in_f),
            dtype=grad_out.dtype,
            device=grad_out.device,
        )
        te_ops = te_ctx.te_ops
        te_ops.gemm(
            grouped_weight,
            _make_grouped_act(te_ops, grad_out, split_sizes, out_offs),
            _make_grouped_act(te_ops, grad_x, split_sizes, in_offs),
            layout="NN",
            use_split_accumulator=False,
        )
        return grad_x, None, None, None, None, None, None, None, None


class _TrainableTEGroupedMM(torch.autograd.Function):
    """Trainable grouped BF16 linear (`y = x @ W^T`, or `y = accum + x @ W^T`
    when `accum_out` is passed as a freshly allocated unshared buffer;
    `dX = dY @ W`, `dW = dY^T @ x`) via TE cuBLASLt `grouped_tensor`."""

    @staticmethod
    def forward(
        ctx: object,
        x: torch.Tensor,
        weight: torch.Tensor,
        split_sizes: torch.Tensor,
        in_offs: torch.Tensor,
        out_offs: torch.Tensor,
        te_ops: _TEGroupedOps,
        accum_out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x_contig = x if x.is_contiguous() else x.contiguous()
        w_contig = weight if weight.is_contiguous() else weight.contiguous()
        out_f = int(w_contig.shape[1])
        if accum_out is not None:
            out = accum_out
            accumulate = True
        else:
            out = torch.empty(
                (int(x_contig.shape[0]), out_f), dtype=x_contig.dtype, device=x_contig.device
            )
            accumulate = False
        te_ops.gemm(
            _make_grouped_weight(te_ops, w_contig),
            _make_grouped_act(te_ops, x_contig, split_sizes, in_offs),
            _make_grouped_act(te_ops, out, split_sizes, out_offs),
            layout="TN",
            accumulate=accumulate,
            use_split_accumulator=False,
        )
        te_ctx = cast(_TrainableTECtx, ctx)
        te_ctx.te_ops = te_ops
        te_ctx.has_accum = accum_out is not None
        if accum_out is not None:
            cast(torch.autograd.function.FunctionCtx, ctx).mark_dirty(accum_out)
        # Save the original sliced parameter view (not `w_contig`) so forward
        # does not pin a contiguous copy across all layers when `rank < max_rank`.
        te_ctx.save_for_backward(x_contig, weight, split_sizes, in_offs, out_offs)
        return out

    @staticmethod
    def backward(
        ctx: object,
        *grad_outputs: torch.Tensor,
    ) -> tuple[
        torch.Tensor | None,
        torch.Tensor | None,
        None,
        None,
        None,
        None,
        torch.Tensor | None,
    ]:
        te_ctx = cast(_TrainableTECtx, ctx)
        grad_accum = grad_outputs[0] if (te_ctx.has_accum and te_ctx.needs_input_grad[6]) else None
        need_x = te_ctx.needs_input_grad[0]
        need_w = te_ctx.needs_input_grad[1]
        if not need_x and not need_w:
            return None, None, None, None, None, None, grad_accum
        x_contig, weight, split_sizes, in_offs, out_offs = te_ctx.saved_tensors
        num_experts = int(weight.shape[0])
        out_f = int(weight.shape[1])
        in_f = int(weight.shape[2])
        grad_out = grad_outputs[0]
        if grad_out.dtype is not weight.dtype:
            grad_out = grad_out.to(dtype=weight.dtype)
        if not grad_out.is_contiguous():
            grad_out = grad_out.contiguous()
        te_ops = te_ctx.te_ops
        g_dy = _make_grouped_act(te_ops, grad_out, split_sizes, out_offs)
        grad_x: torch.Tensor | None = None
        grad_w: torch.Tensor | None = None
        if need_x:
            w_contig = weight if weight.is_contiguous() else weight.contiguous()
            grad_x = torch.empty(
                (int(grad_out.shape[0]), in_f), dtype=grad_out.dtype, device=grad_out.device
            )
            te_ops.gemm(
                _make_grouped_weight(te_ops, w_contig),
                g_dy,
                _make_grouped_act(te_ops, grad_x, split_sizes, in_offs),
                layout="NN",
                use_split_accumulator=False,
            )
        if need_w:
            grad_w = torch.empty(
                (num_experts, out_f, in_f), dtype=grad_out.dtype, device=grad_out.device
            )
            te_ops.gemm(
                _make_grouped_act(te_ops, x_contig, split_sizes, in_offs),
                g_dy,
                _make_grouped_weight(te_ops, grad_w),
                layout="NT",
                use_split_accumulator=False,
            )
        return grad_x, grad_w, None, None, None, None, grad_accum


class _AdapterPair(Protocol):
    linear_in: torch.nn.Module
    linear_out: torch.nn.Module


class _WrapperModule(Protocol):
    _adapter_enabled: bool
    adapters: torch.nn.ModuleList

    def base_linear_forward(
        self, x: torch.Tensor, *args: object, **kwargs: object
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]: ...


class _RemovableHandle(Protocol):
    def remove(self) -> None: ...


class _HasForward(Protocol):
    forward: Callable[..., tuple[torch.Tensor, torch.Tensor | None]]


class _ExpertsModule(Protocol):
    _multi_lora_slot_routing_handle: _RemovableHandle | None

    def modules(self) -> Sequence[torch.nn.Module]: ...

    def register_forward_pre_hook(
        self, hook: Callable[[torch.nn.Module, tuple[object, ...]], None]
    ) -> _RemovableHandle: ...


class _TEGroupedMLP(Protocol):
    config: object
    linear_fc1: object
    linear_fc2: object
    forward: Callable[..., tuple[torch.Tensor, torch.Tensor | None]]

    def _unfused_forward(
        self,
        permuted_local_hidden_states: torch.Tensor,
        tokens_per_expert: torch.Tensor,
        permuted_probs: torch.Tensor | None,
    ) -> torch.Tensor: ...


class _GdnModule(Protocol):
    _resolve_cu_seqlens: Callable[..., torch.Tensor]


class _QsaIndexer(Protocol):
    block_topk: int
    compress_ratio: int


class _QsaAttention(Protocol):
    config: object
    indexer: _QsaIndexer
    _can_skip_indexer: Callable[[torch.Tensor], bool]
    forward: Callable[..., object]


class _IdentityDispatcher(Protocol):
    ep_size: int
    tp_size: int
    num_experts: int
    num_local_experts: int
    local_expert_indices: Sequence[int]
    drop_and_pad: bool
    config: object
    sort_input_by_local_experts: torch.Tensor
    restore_output_by_local_experts: torch.Tensor
    tokens_per_expert: torch.Tensor | None
    dispatch_postprocess: Callable[
        [torch.Tensor, torch.Tensor | None],
        tuple[torch.Tensor, torch.Tensor, torch.Tensor | None],
    ]
    combine_preprocess: Callable[[torch.Tensor], torch.Tensor]
    _maybe_dtoh_and_synchronize: Callable[[str, torch.Tensor | None], torch.Tensor | None]


@dataclass(slots=True)
class SingleSlotRoute:
    """Per-base mutable routing state for the currently executing tenant."""

    active: bool = False
    slot: int = 0
    rank: int = 0
    aligned_rank: int = 0
    scale: float = 0.0
    enabled: frozenset[str] = frozenset()
    thd_cu_seqlens: torch.Tensor | None = None
    thd_total_tokens: int | None = None
    gpu_splits_moe_layers: frozenset[int] = frozenset()
    kl0: bool = False

    def set_active(
        self,
        *,
        slot: int,
        rank: int,
        max_rank: int,
        alpha: float,
        enabled: frozenset[str],
    ) -> None:
        self.active = True
        self.slot = slot
        self.rank = rank
        # BF16 SM90 grouped GEMMs (`torch._grouped_mm` and cuBLASLt Tensor Cores)
        # align best at 16-byte (8-element) boundaries; padded rows/cols stay zeroed.
        self.aligned_rank = min(max_rank, ((rank + 7) // 8) * 8)
        self.scale = alpha / float(rank)
        self.enabled = enabled

    def clear(self) -> None:
        self.active = False
        self.enabled = frozenset()
        self.thd_cu_seqlens = None
        self.thd_total_tokens = None

    @contextlib.contextmanager
    def thd_context(
        self, cu_seqlens: torch.Tensor, total_tokens: int
    ) -> Generator[None, None, None]:
        """Publishes host-validated THD `(cu_seqlens, total_tokens)` for the
        duration of one packed `GPTModel` call so GDN `_resolve_cu_seqlens`
        skips per-layer GPU `.item()` syncs without weakening validation."""
        prev_cu = self.thd_cu_seqlens
        prev_total = self.thd_total_tokens
        self.thd_cu_seqlens = cu_seqlens
        self.thd_total_tokens = total_tokens
        try:
            yield
        finally:
            self.thd_cu_seqlens = prev_cu
            self.thd_total_tokens = prev_total


@dataclass(slots=True)
class _MoELayerState:
    """Per-MoE-layer expert splits and offsets published by the `experts` pre-hook."""

    offsets_i32: torch.Tensor | None = None
    split_sizes_i64: torch.Tensor | None = None
    base_offs_i64: torch.Tensor | None = None
    num_tokens: int = 0


def install_single_slot_fast_path(
    chunks: Sequence[torch.nn.Module],
    wrappers: Mapping[str, object],
    device: torch.device,
    *,
    kl0: bool = False,
) -> SingleSlotRoute:
    """Replaces the multi-slot `forward`, MoE routing pre-hook, and EP=1
    identity `sort_chunks_by_idxs` steps on this base's own modules for
    single-GPU (`tp == ep == 1`) execution."""
    from megatron.bridge.peft.multi_lora_layers import (
        MultiLoRAGroupedExpertLinear,
        MultiLoRALinear,
    )
    from megatron.core.transformer.moe.experts import TEGroupedMLP
    from megatron.core.transformer.moe.moe_layer import BaseMoELayer
    from megatron.core.transformer.moe.token_dispatcher import MoEAlltoAllTokenDispatcher

    gdn_base_cls: type[object] | None = None
    with contextlib.suppress(ImportError):
        from megatron.core.ssm.gated_delta_net.common import _GDNBase

        gdn_base_cls = _GDNBase

    qsa_attn_cls: type[object] | None = None
    with contextlib.suppress(ImportError):
        from megatron.bridge.models.qwen.modeling_qwen4_exp.qsa import QwenSparseSelfAttention

        qsa_attn_cls = QwenSparseSelfAttention

    route = SingleSlotRoute(kl0=kl0)
    te_ops = _load_te_grouped_ops(device)
    module_names: dict[int, str] = {}
    for name, info in wrappers.items():
        mod = getattr(info, "module", None)
        if mod is not None:
            module_names[id(mod)] = name

    moe_states: dict[int, _MoELayerState] = {}
    packed_holders: dict[int, PackedWeightHolder] = {}
    bypassed_dispatchers = 0
    gpu_splits_layers = 0
    gpu_splits_moe_ids: set[int] = set()
    bypassed_gdn = 0
    patched_qsa = 0
    for chunk in chunks:
        for module in chunk.modules():
            if gdn_base_cls is not None and isinstance(module, gdn_base_cls):
                if _maybe_bypass_gdn_cu_seqlens(module, route):
                    bypassed_gdn += 1
                continue
            if not kl0 and qsa_attn_cls is not None and isinstance(module, qsa_attn_cls):
                if _maybe_patch_qsa_thd_skip(module):
                    patched_qsa += 1
                continue
            if not isinstance(module, BaseMoELayer):
                continue
            experts_obj = getattr(module, "experts", None)
            if not isinstance(experts_obj, torch.nn.Module):
                if _maybe_bypass_identity_dispatcher(
                    module, MoEAlltoAllTokenDispatcher, gpu_tokens_per_expert=False
                )[0]:
                    bypassed_dispatchers += 1
                continue
            expert_layers = [
                m
                for m in experts_obj.modules()
                if isinstance(m, MultiLoRAGroupedExpertLinear) and id(m) in module_names
            ]
            if not expert_layers:
                if _maybe_bypass_identity_dispatcher(
                    module, MoEAlltoAllTokenDispatcher, gpu_tokens_per_expert=False
                )[0]:
                    bypassed_dispatchers += 1
                continue
            experts = cast(_ExpertsModule, experts_obj)
            old_handle = getattr(experts_obj, "_multi_lora_slot_routing_handle", None)
            if old_handle is not None:
                cast(_RemovableHandle, old_handle).remove()
            layer_state = _MoELayerState()
            layer_names = frozenset(module_names[id(layer)] for layer in expert_layers)
            has_packed_base = False
            packed_layer_ids: set[int] = set()
            for layer in expert_layers:
                moe_states[id(layer)] = layer_state
                packed = _pack_frozen_grouped_base(layer)
                if packed is not None:
                    holder = PackedWeightHolder(weight=packed, te_ops=te_ops)
                    holder.refresh_grouped()
                    to_wrap = getattr(layer, "to_wrap", None)
                    if isinstance(to_wrap, torch.nn.Module):
                        to_wrap._metrl_packed_holder = holder
                    packed_holders[id(layer)] = holder
                    packed_layer_ids.add(id(layer))
                    has_packed_base = True
            experts._multi_lora_slot_routing_handle = experts.register_forward_pre_hook(
                _make_moe_pre_hook(
                    route,
                    layer_state,
                    layer_names,
                    always_compute_offsets=has_packed_base,
                )
            )
            can_gpu_splits = _can_use_gpu_splits_experts(
                experts_obj, TEGroupedMLP, packed_layer_ids
            )
            bypassed, gpu_splits = _maybe_bypass_identity_dispatcher(
                module,
                MoEAlltoAllTokenDispatcher,
                gpu_tokens_per_expert=can_gpu_splits,
            )
            if bypassed:
                bypassed_dispatchers += 1
            if gpu_splits:
                _patch_gpu_splits_experts(cast(_TEGroupedMLP, experts_obj))
                gpu_splits_layers += 1
                gpu_splits_moe_ids.add(id(module))

    if packed_holders:
        _LOG.info(
            "packed %d frozen grouped MoE base linears (te_grouped=%s)",
            len(packed_holders),
            te_ops is not None,
        )
        torch.cuda.empty_cache()
    if bypassed_dispatchers:
        _LOG.info(
            "bypassed identity sort_chunks_by_idxs on %d EP=1 MoE dispatchers "
            "(gpu_tokens_per_expert=%d)",
            bypassed_dispatchers,
            gpu_splits_layers,
        )
    if bypassed_gdn:
        _LOG.info("installed sync-free THD cu_seqlens check on %d GDN layer(s)", bypassed_gdn)
    if patched_qsa:
        _LOG.info("installed THD max_seqlen_q indexer skip on %d QSA layer(s)", patched_qsa)

    for name, info in wrappers.items():
        wrapper = getattr(info, "module", None)
        if isinstance(wrapper, MultiLoRAGroupedExpertLinear):
            layer_state = moe_states.get(id(wrapper))
            if layer_state is None:
                raise RuntimeError(
                    f"MoE wrapper {name!r} is missing its BaseMoELayer experts pre-hook"
                )
            holder = packed_holders.get(id(wrapper))
            if kl0 and holder is None:
                raise ValueError(f"kl0=true requires packed frozen BF16 MoE weights on {name!r}")
            cast(_HasForward, wrapper).forward = types.MethodType(
                _make_moe_forward(
                    name,
                    route,
                    layer_state,
                    holder,
                    te_ops,
                ),
                wrapper,
            )
        elif isinstance(wrapper, MultiLoRALinear):
            cast(_HasForward, wrapper).forward = types.MethodType(
                _make_dense_forward(name, route), wrapper
            )

    route.gpu_splits_moe_layers = frozenset(gpu_splits_moe_ids)
    return route


def _maybe_bypass_gdn_cu_seqlens(module: torch.nn.Module, route: SingleSlotRoute) -> bool:
    """Replaces `_GDNBase._resolve_cu_seqlens` per instance to skip GPU `.item()`
    and modulo syncs when `cp_size == 1` and `route.thd_context` already
    validated the exact `cu_seqlens` tensor and total token count on host."""
    if not hasattr(module, "_resolve_cu_seqlens"):
        return False
    gdn = cast(_GdnModule, module)
    orig_resolve = gdn._resolve_cu_seqlens

    def _resolve_cu_seqlens(
        _self: object,
        cu_seqlens_padded: torch.Tensor | None,
        cu_seqlens_actual: torch.Tensor | None,
        total_seq_len: int,
        name: str,
        cp_size: int = 1,
    ) -> torch.Tensor:
        cu_seqlens = cu_seqlens_padded if cu_seqlens_padded is not None else cu_seqlens_actual
        if (
            cp_size == 1
            and cu_seqlens is not None
            and route.thd_cu_seqlens is cu_seqlens
            and route.thd_total_tokens == total_seq_len
        ):
            return cu_seqlens
        return orig_resolve(
            cu_seqlens_padded, cu_seqlens_actual, total_seq_len, name, cp_size=cp_size
        )

    gdn._resolve_cu_seqlens = types.MethodType(_resolve_cu_seqlens, gdn)
    return True


def _maybe_patch_qsa_thd_skip(module: torch.nn.Module) -> bool:
    """Teaches `QwenSparseSelfAttention._can_skip_indexer` to bound each THD
    document by host `packed_seq_params.max_seqlen_q` instead of the packed
    total `hidden_states.shape[0]`, avoiding wasted `QSAIndexer` runs and
    per-layer GPU syncs when every packed document fits in `block_topk`."""
    if not (
        hasattr(module, "_can_skip_indexer")
        and hasattr(module, "indexer")
        and hasattr(module, "config")
    ):
        return False
    qsa = cast(_QsaAttention, module)
    if bool(getattr(qsa.config, "qsa_force_sparse", False)) or bool(
        getattr(qsa.config, "sequence_parallel", False)
    ):
        return False
    indexer = qsa.indexer
    if not (
        isinstance(getattr(indexer, "block_topk", None), int)
        and isinstance(getattr(indexer, "compress_ratio", None), int)
    ):
        return False
    orig_can_skip = qsa._can_skip_indexer
    orig_forward = qsa.forward
    active_thd_max: list[int | None] = [None]
    packed_idx: int | None = None
    with contextlib.suppress(TypeError, ValueError):
        for idx, param in enumerate(inspect.signature(orig_forward).parameters.values()):
            if param.name == "packed_seq_params":
                if param.kind in (
                    inspect.Parameter.POSITIONAL_ONLY,
                    inspect.Parameter.POSITIONAL_OR_KEYWORD,
                ):
                    packed_idx = idx
                break

    def _can_skip_indexer(_self: object, hidden_states: torch.Tensor) -> bool:
        max_doc = active_thd_max[0]
        if (
            max_doc is not None
            and not bool(getattr(qsa.config, "qsa_force_sparse", False))
            and not bool(getattr(qsa.config, "sequence_parallel", False))
        ):
            limit = indexer.block_topk * indexer.compress_ratio + indexer.compress_ratio - 1
            return 0 < max_doc <= limit
        return orig_can_skip(hidden_states)

    def _forward(_self: object, *args: object, **kwargs: object) -> object:
        packed = kwargs.get("packed_seq_params")
        if packed is None and packed_idx is not None and len(args) > packed_idx:
            packed = args[packed_idx]
        max_seqlen = getattr(packed, "max_seqlen_q", None) if packed is not None else None
        if (
            packed is not None
            and getattr(packed, "qkv_format", None) == "thd"
            and isinstance(max_seqlen, int)
            and getattr(packed, "cu_seqlens_q_padded", None) is None
        ):
            active_thd_max[0] = max_seqlen
        else:
            active_thd_max[0] = None
        try:
            return orig_forward(*args, **kwargs)
        finally:
            active_thd_max[0] = None

    qsa._can_skip_indexer = types.MethodType(_can_skip_indexer, qsa)
    qsa.forward = types.MethodType(_forward, qsa)
    return True


def _can_use_gpu_splits_experts(
    experts_obj: torch.nn.Module,
    te_grouped_mlp_cls: type[object],
    packed_layer_ids: set[int],
) -> bool:
    """Returns True when `experts_obj` is a bias-free unfused `TEGroupedMLP`
    whose `linear_fc1` and `linear_fc2` both use packed GPU-offset execution
    and never read host `tokens_per_expert`."""
    if not isinstance(experts_obj, te_grouped_mlp_cls):
        return False
    fc1 = getattr(experts_obj, "linear_fc1", None)
    fc2 = getattr(experts_obj, "linear_fc2", None)
    if id(fc1) not in packed_layer_ids or id(fc2) not in packed_layer_ids:
        return False
    cfg = getattr(experts_obj, "config", None)
    return (
        cfg is not None
        and not bool(getattr(experts_obj, "_with_fused_impl", False))
        and not bool(getattr(experts_obj, "_use_grouped_tensor", False))
        and not bool(getattr(cfg, "fp8", None))
        and not bool(getattr(cfg, "fp4", None))
        and not bool(getattr(cfg, "moe_paged_stash", False))
        and hasattr(experts_obj, "_unfused_forward")
    )


def _patch_gpu_splits_experts(experts: _TEGroupedMLP) -> None:
    """Bypasses `TEGroupedMLP.forward`'s host `tokens_per_expert.tolist()` sync
    when both `linear_fc1` and `linear_fc2` consume GPU offsets directly."""

    def forward(
        self: _TEGroupedMLP,
        permuted_local_hidden_states: torch.Tensor,
        tokens_per_expert: torch.Tensor,
        permuted_probs: torch.Tensor | None,
        output_buffer: torch.Tensor | None = None,
        grad_input_buffer: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        assert output_buffer is None and grad_input_buffer is None, (
            "output_buffer/grad_input_buffer require the TE op-fuser (fused) path"
        )
        probs = None if permuted_probs is None else permuted_probs.unsqueeze(-1)
        output = self._unfused_forward(permuted_local_hidden_states, tokens_per_expert, probs)
        return output, None

    experts.forward = types.MethodType(forward, experts)


def _maybe_bypass_identity_dispatcher(
    moe_layer: torch.nn.Module,
    dispatcher_cls: type[object],
    *,
    gpu_tokens_per_expert: bool,
) -> tuple[bool, bool]:
    """Replaces `dispatch_postprocess` and `combine_preprocess` on a single
    `MoEAlltoAllTokenDispatcher` instance when `ep_size == tp_size == 1` makes
    both `sort_chunks_by_idxs` calls exact identity permutations.

    When `gpu_tokens_per_expert` is True and `moe_expert_capacity_factor` is
    unset (so `num_out_tokens` stays a Python `int`), also makes
    `_maybe_dtoh_and_synchronize` a pass-through so `tokens_per_expert` stays
    on GPU with zero `s100` DtoH copies or `d2h_event.synchronize()` stalls.
    Returns `(bypassed_identity, kept_tokens_per_expert_on_gpu)`.
    """
    disp_obj = getattr(moe_layer, "token_dispatcher", None)
    if not isinstance(disp_obj, dispatcher_cls):
        return False, False
    disp = cast(_IdentityDispatcher, disp_obj)
    if (
        disp.ep_size != 1
        or disp.tp_size != 1
        or disp.num_local_experts <= 1
        or disp.num_local_experts != disp.num_experts
        or list(disp.local_expert_indices) != list(range(disp.num_experts))
        or disp.drop_and_pad
        or bool(getattr(disp.config, "moe_router_padding_for_quantization", False))
        or not hasattr(disp_obj, "_maybe_dtoh_and_synchronize")
    ):
        return False, False
    identity = torch.arange(disp.num_experts)
    sort_idx = getattr(disp_obj, "sort_input_by_local_experts", None)
    restore_idx = getattr(disp_obj, "restore_output_by_local_experts", None)
    if (
        not isinstance(sort_idx, torch.Tensor)
        or not isinstance(restore_idx, torch.Tensor)
        or not torch.equal(sort_idx.cpu(), identity)
        or not torch.equal(restore_idx.cpu(), identity)
    ):
        return False, False

    keep_on_gpu = (
        gpu_tokens_per_expert and getattr(disp.config, "moe_expert_capacity_factor", None) is None
    )

    if keep_on_gpu:

        def _noop_dtoh(
            _self: _IdentityDispatcher,
            _point: str,
            tokens_per_expert: torch.Tensor | None = None,
        ) -> torch.Tensor | None:
            return tokens_per_expert

        def dispatch_postprocess_gpu(
            self: _IdentityDispatcher,
            global_input_tokens: torch.Tensor,
            global_probs: torch.Tensor | None,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
            tokens_per_expert = self.tokens_per_expert
            self.tokens_per_expert = None
            assert tokens_per_expert is not None, (
                "dispatch_preprocess must populate tokens_per_expert before dispatch_postprocess"
            )
            return global_input_tokens, tokens_per_expert, global_probs

        disp._maybe_dtoh_and_synchronize = types.MethodType(_noop_dtoh, disp)
        disp.dispatch_postprocess = types.MethodType(dispatch_postprocess_gpu, disp)
    else:

        def dispatch_postprocess(
            self: _IdentityDispatcher,
            global_input_tokens: torch.Tensor,
            global_probs: torch.Tensor | None,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
            self.tokens_per_expert = self._maybe_dtoh_and_synchronize(
                "before_permutation_2", self.tokens_per_expert
            )
            tokens_per_expert = self._maybe_dtoh_and_synchronize(
                "before_finish", self.tokens_per_expert
            )
            self.tokens_per_expert = None
            assert tokens_per_expert is not None, (
                "dispatch_preprocess must populate tokens_per_expert before dispatch_postprocess"
            )
            return global_input_tokens, tokens_per_expert, global_probs

        disp.dispatch_postprocess = types.MethodType(dispatch_postprocess, disp)

    def combine_preprocess(self: _IdentityDispatcher, hidden_states: torch.Tensor) -> torch.Tensor:
        return hidden_states

    disp.combine_preprocess = types.MethodType(combine_preprocess, disp)
    return True, keep_on_gpu


def _pack_frozen_grouped_base(wrapper: torch.nn.Module) -> torch.Tensor | None:
    """Packs a frozen bias-free `TEGroupedLinear` (`weight0..weight{E-1}`) into
    one contiguous `(E, out, in)` BF16 buffer and removes the per-expert
    parameter tensors so steady-state VRAM stays unchanged."""
    to_wrap = getattr(wrapper, "to_wrap", None)
    if not isinstance(to_wrap, torch.nn.Module):
        return None
    existing = getattr(to_wrap, "_metrl_packed_weight", None)
    if isinstance(existing, torch.Tensor):
        return existing
    num_experts = getattr(to_wrap, "num_gemms", None)
    if (
        not isinstance(num_experts, int)
        or num_experts <= 0
        or num_experts > _MAX_GROUPED_MM_GROUPS
        or getattr(to_wrap, "use_bias", True) is not False
        or bool(getattr(to_wrap, "sequence_parallel", False))
    ):
        return None
    weights: list[torch.Tensor] = []
    first_shape: tuple[int, int] | None = None
    first_device: torch.device | None = None
    for i in range(num_experts):
        w = getattr(to_wrap, f"weight{i}", None)
        if (
            not isinstance(w, torch.Tensor)
            or w.ndim != 2
            or w.requires_grad
            or not w.is_cuda
            or w.dtype is not torch.bfloat16
        ):
            return None
        shape = (int(w.shape[0]), int(w.shape[1]))
        if first_shape is None:
            if shape[0] % 8 != 0 or shape[1] % 8 != 0:
                return None
            first_shape = shape
            first_device = w.device
        elif shape != first_shape or w.device != first_device:
            return None
        weights.append(w)
    assert first_shape is not None and first_device is not None, (
        "num_experts > 0 guarantees at least one expert weight"
    )
    packed = torch.empty(
        (num_experts, first_shape[0], first_shape[1]),
        dtype=torch.bfloat16,
        device=first_device,
    )
    with torch.no_grad():
        for i, w in enumerate(weights):
            packed[i].copy_(w.detach())
    for i in range(num_experts):
        delattr(to_wrap, f"weight{i}")
    del weights
    to_wrap.register_buffer("_metrl_packed_weight", packed, persistent=False)
    return packed


def _make_moe_pre_hook(
    route: SingleSlotRoute,
    state: _MoELayerState,
    layer_names: frozenset[str],
    *,
    always_compute_offsets: bool,
) -> Callable[[torch.nn.Module, tuple[object, ...]], None]:
    def hook(_module: torch.nn.Module, args: tuple[object, ...]) -> None:
        if not always_compute_offsets and (
            not route.active or (layer_names and not (route.enabled & layer_names))
        ):
            state.offsets_i32 = None
            state.split_sizes_i64 = None
            state.base_offs_i64 = None
            state.num_tokens = 0
            return
        if len(args) < 2:
            raise RuntimeError(
                f"expected experts forward args (hidden_states, tokens_per_expert, ...); "
                f"got {len(args)}"
            )
        hidden_states = cast(torch.Tensor, args[0])
        tokens_per_expert = args[1]
        if isinstance(tokens_per_expert, torch.Tensor):
            if (
                tokens_per_expert.device == hidden_states.device
                and tokens_per_expert.dtype is torch.int64
            ):
                split_sizes = tokens_per_expert
            else:
                split_sizes = tokens_per_expert.to(device=hidden_states.device, dtype=torch.int64)
        else:
            split_sizes = torch.tensor(
                list(cast(Sequence[int], tokens_per_expert)),
                device=hidden_states.device,
                dtype=torch.int64,
            )
        base_offs = torch.empty(
            int(split_sizes.shape[0]) + 1, dtype=torch.int64, device=hidden_states.device
        )
        base_offs[0] = 0
        torch.cumsum(split_sizes, dim=0, out=base_offs[1:])
        state.split_sizes_i64 = split_sizes
        state.base_offs_i64 = base_offs
        state.offsets_i32 = base_offs[1:].to(dtype=torch.int32)
        state.num_tokens = int(hidden_states.shape[0])

    return hook


def _make_dense_forward(
    name: str, route: SingleSlotRoute
) -> Callable[..., tuple[torch.Tensor, torch.Tensor | None]]:
    def forward(
        self: _WrapperModule, x: torch.Tensor, *args: object, **kwargs: object
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        linear_output, bias, layernorm_output = self.base_linear_forward(x, *args, **kwargs)
        if not self._adapter_enabled or not route.active or name not in route.enabled:
            return linear_output, bias
        x_flat = layernorm_output.reshape(-1, layernorm_output.shape[-1])
        adapter = cast(_AdapterPair, self.adapters[route.slot])
        rank = route.rank
        a_w = cast(torch.Tensor, adapter.linear_in.weight)[:rank, :]
        b_w = cast(torch.Tensor, adapter.linear_out.weight)[:, :rank]
        if x_flat.dtype is not a_w.dtype:
            x_flat = x_flat.to(dtype=a_w.dtype)
        # Bound no-grad long-context peak VRAM on wide projections (e.g. QKV at 1M tokens)
        # by chunking LoRA A/B and accumulating in-place; batch-invariant `F.linear` makes
        # every slice bit-identical to the full-sequence add.
        if (
            not torch.is_grad_enabled()
            and int(x_flat.shape[0]) > 65536
            and linear_output.dtype is b_w.dtype
            and linear_output.is_contiguous()
        ):
            base_2d = linear_output.reshape(-1, linear_output.shape[-1])
            for lo in range(0, int(x_flat.shape[0]), 32768):
                hi = min(lo + 32768, int(x_flat.shape[0]))
                mid_c = F.linear(x_flat[lo:hi], a_w)
                if route.scale != 1.0:
                    mid_c = mid_c * route.scale
                base_2d[lo:hi].add_(F.linear(mid_c, b_w))
            return linear_output, bias
        mid = F.linear(x_flat, a_w)
        # KL0 skips fused addmm so B projection dispatches through batch-invariant aten::mm.
        if not route.kl0 and linear_output.dtype is b_w.dtype and linear_output.is_contiguous():
            base_2d = linear_output.reshape(-1, linear_output.shape[-1])
            return (
                torch.addmm(base_2d, mid, b_w.T, alpha=route.scale).reshape(linear_output.shape),
                bias,
            )
        if route.scale != 1.0:
            mid = mid * route.scale
        out = F.linear(mid, b_w)
        return linear_output + out.reshape(linear_output.shape), bias

    return forward


def _make_moe_forward(
    name: str,
    route: SingleSlotRoute,
    state: _MoELayerState,
    packed_holder: PackedWeightHolder | None,
    te_ops: _TEGroupedOps | None,
) -> Callable[..., tuple[torch.Tensor, torch.Tensor | None]]:
    def forward(
        self: _WrapperModule, x: torch.Tensor, *args: object, **kwargs: object
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        in_offs: torch.Tensor | None = None
        out_offs: torch.Tensor | None = None
        base_out: torch.Tensor | None = None
        if packed_holder is not None:
            packed_weight = packed_holder.weight
            num_experts = int(packed_weight.shape[0])
            out_dim = int(packed_weight.shape[1])
            in_dim = int(packed_weight.shape[2])
            out_shape = (*x.shape[:-1], out_dim)
            x_flat = x.reshape(-1, x.shape[-1])
            if x_flat.shape[0] == 0:
                empty = (x_flat.to(dtype=packed_weight.dtype) @ packed_weight[0].T).reshape(
                    out_shape
                )
                return empty, None
            offsets_i32 = state.offsets_i32
            split_sizes = state.split_sizes_i64
            base_offs = state.base_offs_i64
            if (
                offsets_i32 is None
                or split_sizes is None
                or base_offs is None
                or x_flat.shape[0] != state.num_tokens
            ):
                raise RuntimeError(
                    f"{name}: single-slot MoE routing mismatch "
                    f"(rows={x_flat.shape[0]}, routed={state.num_tokens})"
                )
            if x_flat.dtype is not packed_weight.dtype:
                x_flat = x_flat.to(dtype=packed_weight.dtype)
            if not x_flat.is_contiguous():
                x_flat = x_flat.contiguous()
            if route.kl0:
                base_out = frozen_kl0_grouped_mm(x_flat, packed_weight, base_offs)
            elif (
                te_ops is not None
                and packed_holder.grouped is not None
                and x_flat.shape[0] <= _TE_BASE_MAX_TOKENS_PER_EXPERT * num_experts
            ):
                in_offs = base_offs * in_dim
                out_offs = base_offs * out_dim
                base_out = cast(
                    torch.Tensor,
                    _FrozenTEGroupedMM.apply(
                        x_flat,
                        packed_holder,
                        split_sizes,
                        in_offs,
                        out_offs,
                        in_dim,
                        out_dim,
                        packed_weight.dtype,
                        te_ops,
                    ),
                )
            else:
                base_out = cast(
                    torch.Tensor, _FrozenGroupedMM.apply(x_flat, packed_holder, offsets_i32)
                )
            linear_output = base_out.reshape(out_shape)
            bias: torch.Tensor | None = None
        else:
            linear_output, bias, layernorm_output = self.base_linear_forward(x, *args, **kwargs)
            x_flat = layernorm_output.reshape(-1, layernorm_output.shape[-1])

        if not self._adapter_enabled or not route.active or name not in route.enabled:
            return linear_output, bias
        if x_flat.shape[0] == 0:
            return linear_output, bias
        offsets_i32 = state.offsets_i32
        split_sizes = state.split_sizes_i64
        base_offs = state.base_offs_i64
        if (
            offsets_i32 is None
            or split_sizes is None
            or base_offs is None
            or x_flat.shape[0] != state.num_tokens
        ):
            raise RuntimeError(
                f"{name}: single-slot MoE routing mismatch "
                f"(rows={x_flat.shape[0]}, routed={state.num_tokens})"
            )
        adapter = cast(_AdapterPair, self.adapters[route.slot])
        if route.kl0:
            r = route.rank
            a_w = cast(torch.Tensor, adapter.linear_in.weight)[:, :r, :]
            b_w = cast(torch.Tensor, adapter.linear_out.weight)[:, :, :r]
            if x_flat.dtype is not a_w.dtype:
                x_flat = x_flat.to(dtype=a_w.dtype)
            if not x_flat.is_contiguous():
                x_flat = x_flat.contiguous()
            mid = trainable_kl0_grouped_mm(x_flat, a_w, base_offs)
            if route.scale != 1.0:
                mid = mid * route.scale
            out = trainable_kl0_grouped_mm(mid, b_w, base_offs)
            return linear_output + out.reshape(linear_output.shape), bias
        ar = route.aligned_rank
        a_w = cast(torch.Tensor, adapter.linear_in.weight)[:, :ar, :]
        b_w = cast(torch.Tensor, adapter.linear_out.weight)[:, :, :ar]
        if x_flat.dtype is not a_w.dtype:
            x_flat = x_flat.to(dtype=a_w.dtype)
        if not x_flat.is_contiguous():
            x_flat = x_flat.contiguous()
        if (
            te_ops is not None
            and x_flat.dtype is torch.bfloat16
            and a_w.dtype is torch.bfloat16
            and b_w.dtype is torch.bfloat16
            and ar % 8 == 0
            and int(a_w.shape[2]) % 8 == 0
            and int(b_w.shape[1]) % 8 == 0
        ):
            if in_offs is None:
                in_offs = base_offs * int(a_w.shape[2])
            if out_offs is None:
                out_offs = base_offs * int(b_w.shape[1])
            r_offs = base_offs * ar
            mid = cast(
                torch.Tensor,
                _TrainableTEGroupedMM.apply(x_flat, a_w, split_sizes, in_offs, r_offs, te_ops),
            )
            if route.scale != 1.0:
                mid = mid * route.scale
            # When `packed_holder` ran `_FrozenTEGroupedMM` / `_FrozenGroupedMM`,
            # `base_out` is a freshly allocated unshared 2-D buffer never saved
            # for backward, so TE cuBLASLt accumulates `mid @ b_w^T` directly
            # into it without a 400+ MiB temporary or separate BF16 add kernel.
            if base_out is not None and base_out.is_contiguous() and base_out.dtype is mid.dtype:
                fused = cast(
                    torch.Tensor,
                    _TrainableTEGroupedMM.apply(
                        mid, b_w, split_sizes, r_offs, out_offs, te_ops, base_out
                    ),
                )
                return fused.reshape(linear_output.shape), bias
            out = cast(
                torch.Tensor,
                _TrainableTEGroupedMM.apply(mid, b_w, split_sizes, r_offs, out_offs, te_ops),
            )
        else:
            mid = torch._grouped_mm(x_flat, a_w.transpose(-2, -1), offs=offsets_i32)
            if route.scale != 1.0:
                mid = mid * route.scale
            out = torch._grouped_mm(mid, b_w.transpose(-2, -1), offs=offsets_i32)
        return linear_output + out.reshape(linear_output.shape), bias

    return forward
