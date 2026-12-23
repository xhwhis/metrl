"""Single-active-slot fast path, hybrid grouped-GEMM MoE acceleration, and
EP=1 identity dispatcher bypass for single-GPU (`tp_size == ep_size == 1`)
Megatron-Bridge `MultiLoRA` wrappers.

Upstream `MultiLoRALinear` and `MultiLoRAGroupedExpertLinear` support
heterogeneous multi-slot microbatches by stacking all `gpu_slots` adapter
weights, running `torch.repeat_interleave` (which forces a per-layer CUDA
stream sync), and sorting MoE expert tokens by `(slot, expert)` across
`gpu_slots * num_local_experts` groups. On 256-expert MoE checkpoints at
`max_lora_rank = 64`, that `torch.stack` alone overflows a 141 GiB GPU.

In addition, Transformer Engine's default `TEGroupedLinear` stores `E` separate
frozen `weight0..weight{E-1}` parameters and dispatches `E` per-expert cuBLASLt
GEMMs in both forward and `dgrad` backward. Packing those frozen expert weights
layer-by-layer into contiguous `(E, out, in)` BF16 buffers (zero net VRAM delta)
and dispatching grouped GEMMs directly via cuBLASLt (`TE grouped_tensor` without
`Fp8Padding`) or `torch._grouped_mm` eliminates tens of thousands of small
kernel launches per step with bit-exact parity:
- Frozen base uses `TE grouped_tensor` at small per-expert token counts
  (`<= 64` tokens/expert, where CUTLASS's fixed 128x128 tile underutilizes SM90)
  and `torch._grouped_mm` above that threshold, sharing the same packed buffer.
- Active MoE LoRA (`A` and `B`) uses `TE grouped_tensor` (`~2.4x` faster than
  `torch._grouped_mm` on low-rank `r=16..64` because cuBLASLt picks narrow tiles).

Finally, MCore's `MoEAlltoAllTokenDispatcher` gates `sort_chunks_by_idxs` only
on `num_local_experts > 1`, running an identity `[0..E-1]` split+cat round trip
in forward and backward even when `ep_size == tp_size == 1`. Binding per-instance
pass-through `dispatch_postprocess`/`combine_preprocess` methods when all
identity invariants hold removes that redundant copy while preserving the DtoH
synchronization points expected by downstream `TEGroupedMLP`.
"""

import logging
import types
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol, cast

import torch
import torch.nn.functional as F

_LOG = logging.getLogger(__name__)
_MAX_GROUPED_MM_GROUPS = 1023
# Below ~64 tokens/expert, CUTLASS's 128x128 SM90 grouped-MM tile wastes half
# its work and TE cuBLASLt grouped GEMM wins; above it, torch._grouped_mm edges ahead.
_TE_BASE_MAX_TOKENS_PER_EXPERT = 64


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


class _GradCtx(Protocol):
    needs_input_grad: Sequence[bool]
    saved_tensors: tuple[torch.Tensor, ...]

    def save_for_backward(self, *tensors: torch.Tensor) -> None: ...


class _FrozenTECtx(_GradCtx, Protocol):
    grouped_weight: object
    in_f: int
    weight_dtype: torch.dtype
    te_ops: _TEGroupedOps


class _TrainableTECtx(_GradCtx, Protocol):
    te_ops: _TEGroupedOps


class _FrozenGroupedMM(torch.autograd.Function):
    """Frozen-weight grouped BF16 linear (`y = x @ W^T`, `dX = dY @ W`) via
    `torch._grouped_mm`, skipping `dW` because base weights stay frozen."""

    @staticmethod
    def forward(
        ctx: object,
        x: torch.Tensor,
        weight: torch.Tensor,
        offsets: torch.Tensor,
    ) -> torch.Tensor:
        cast(_GradCtx, ctx).save_for_backward(weight, offsets)
        return torch._grouped_mm(x, weight.transpose(-2, -1), offs=offsets)

    @staticmethod
    def backward(
        ctx: object,
        *grad_outputs: torch.Tensor,
    ) -> tuple[torch.Tensor | None, None, None]:
        grad_ctx = cast(_GradCtx, ctx)
        if not grad_ctx.needs_input_grad[0]:
            return None, None, None
        weight, offsets = grad_ctx.saved_tensors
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
        grouped_weight: object,
        split_sizes: torch.Tensor,
        in_offs: torch.Tensor,
        out_offs: torch.Tensor,
        in_f: int,
        out_f: int,
        weight_dtype: torch.dtype,
        te_ops: _TEGroupedOps,
    ) -> torch.Tensor:
        out = torch.empty((int(x.shape[0]), out_f), dtype=x.dtype, device=x.device)
        te_ops.gemm(
            grouped_weight,
            _make_grouped_act(te_ops, x, split_sizes, in_offs),
            _make_grouped_act(te_ops, out, split_sizes, out_offs),
            layout="TN",
            use_split_accumulator=False,
        )
        te_ctx = cast(_FrozenTECtx, ctx)
        te_ctx.grouped_weight = grouped_weight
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
            te_ctx.grouped_weight,
            _make_grouped_act(te_ops, grad_out, split_sizes, out_offs),
            _make_grouped_act(te_ops, grad_x, split_sizes, in_offs),
            layout="NN",
            use_split_accumulator=False,
        )
        return grad_x, None, None, None, None, None, None, None, None


class _TrainableTEGroupedMM(torch.autograd.Function):
    """Trainable grouped BF16 linear (`y = x @ W^T`, `dX = dY @ W`,
    `dW = dY^T @ x`) via TE cuBLASLt `grouped_tensor` for low-rank MoE LoRA."""

    @staticmethod
    def forward(
        ctx: object,
        x: torch.Tensor,
        weight: torch.Tensor,
        split_sizes: torch.Tensor,
        in_offs: torch.Tensor,
        out_offs: torch.Tensor,
        te_ops: _TEGroupedOps,
    ) -> torch.Tensor:
        x_contig = x if x.is_contiguous() else x.contiguous()
        w_contig = weight if weight.is_contiguous() else weight.contiguous()
        out_f = int(w_contig.shape[1])
        out = torch.empty(
            (int(x_contig.shape[0]), out_f), dtype=x_contig.dtype, device=x_contig.device
        )
        te_ops.gemm(
            _make_grouped_weight(te_ops, w_contig),
            _make_grouped_act(te_ops, x_contig, split_sizes, in_offs),
            _make_grouped_act(te_ops, out, split_sizes, out_offs),
            layout="TN",
            use_split_accumulator=False,
        )
        te_ctx = cast(_TrainableTECtx, ctx)
        te_ctx.te_ops = te_ops
        # Save the original sliced parameter view (not `w_contig`) so forward
        # does not pin a contiguous copy across all layers when `rank < max_rank`.
        te_ctx.save_for_backward(x_contig, weight, split_sizes, in_offs, out_offs)
        return out

    @staticmethod
    def backward(
        ctx: object,
        *grad_outputs: torch.Tensor,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, None, None, None, None]:
        te_ctx = cast(_TrainableTECtx, ctx)
        need_x = te_ctx.needs_input_grad[0]
        need_w = te_ctx.needs_input_grad[1]
        if not need_x and not need_w:
            return None, None, None, None, None, None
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
        return grad_x, grad_w, None, None, None, None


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

    def _maybe_dtoh_and_synchronize(
        self, point: str, tokens_per_expert: torch.Tensor | None = None
    ) -> torch.Tensor: ...


@dataclass(slots=True)
class SingleSlotRoute:
    """Per-base mutable routing state for the currently executing tenant."""

    active: bool = False
    slot: int = 0
    rank: int = 0
    aligned_rank: int = 0
    scale: float = 0.0
    enabled: frozenset[str] = frozenset()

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
) -> SingleSlotRoute:
    """Replaces the multi-slot `forward`, MoE routing pre-hook, and EP=1
    identity `sort_chunks_by_idxs` steps on this base's own modules for
    single-GPU (`tp == ep == 1`) execution."""
    from megatron.bridge.peft.multi_lora_layers import (
        MultiLoRAGroupedExpertLinear,
        MultiLoRALinear,
    )
    from megatron.core.transformer.moe.moe_layer import BaseMoELayer
    from megatron.core.transformer.moe.token_dispatcher import MoEAlltoAllTokenDispatcher

    route = SingleSlotRoute()
    te_ops = _load_te_grouped_ops(device)
    module_names: dict[int, str] = {}
    for name, info in wrappers.items():
        mod = getattr(info, "module", None)
        if mod is not None:
            module_names[id(mod)] = name

    moe_states: dict[int, _MoELayerState] = {}
    packed_bases: dict[int, torch.Tensor] = {}
    grouped_bases: dict[int, object] = {}
    bypassed_dispatchers = 0
    for chunk in chunks:
        for module in chunk.modules():
            if not isinstance(module, BaseMoELayer):
                continue
            if _maybe_bypass_identity_dispatcher(module, MoEAlltoAllTokenDispatcher):
                bypassed_dispatchers += 1
            experts_obj = getattr(module, "experts", None)
            if not isinstance(experts_obj, torch.nn.Module):
                continue
            expert_layers = [
                m
                for m in experts_obj.modules()
                if isinstance(m, MultiLoRAGroupedExpertLinear) and id(m) in module_names
            ]
            if not expert_layers:
                continue
            experts = cast(_ExpertsModule, experts_obj)
            old_handle = getattr(experts_obj, "_multi_lora_slot_routing_handle", None)
            if old_handle is not None:
                cast(_RemovableHandle, old_handle).remove()
            layer_state = _MoELayerState()
            layer_names = frozenset(module_names[id(layer)] for layer in expert_layers)
            has_packed_base = False
            for layer in expert_layers:
                moe_states[id(layer)] = layer_state
                packed = _pack_frozen_grouped_base(layer)
                if packed is not None:
                    packed_bases[id(layer)] = packed
                    if te_ops is not None:
                        grouped_bases[id(layer)] = _make_grouped_weight(te_ops, packed)
                    has_packed_base = True
            experts._multi_lora_slot_routing_handle = experts.register_forward_pre_hook(
                _make_moe_pre_hook(
                    route,
                    layer_state,
                    layer_names,
                    always_compute_offsets=has_packed_base,
                )
            )

    if packed_bases:
        _LOG.info(
            "packed %d frozen grouped MoE base linears (te_grouped=%s)",
            len(packed_bases),
            te_ops is not None,
        )
        torch.cuda.empty_cache()
    if bypassed_dispatchers:
        _LOG.info(
            "bypassed identity sort_chunks_by_idxs on %d EP=1 MoE dispatchers",
            bypassed_dispatchers,
        )

    for name, info in wrappers.items():
        wrapper = getattr(info, "module", None)
        if isinstance(wrapper, MultiLoRAGroupedExpertLinear):
            layer_state = moe_states.get(id(wrapper))
            if layer_state is None:
                raise RuntimeError(
                    f"MoE wrapper {name!r} is missing its BaseMoELayer experts pre-hook"
                )
            cast(_HasForward, wrapper).forward = types.MethodType(
                _make_moe_forward(
                    name,
                    route,
                    layer_state,
                    packed_bases.get(id(wrapper)),
                    grouped_bases.get(id(wrapper)),
                    te_ops,
                ),
                wrapper,
            )
        elif isinstance(wrapper, MultiLoRALinear):
            cast(_HasForward, wrapper).forward = types.MethodType(
                _make_dense_forward(name, route), wrapper
            )

    return route


def _maybe_bypass_identity_dispatcher(
    moe_layer: torch.nn.Module,
    dispatcher_cls: type[object],
) -> bool:
    """Replaces `dispatch_postprocess` and `combine_preprocess` on a single
    `MoEAlltoAllTokenDispatcher` instance when `ep_size == tp_size == 1` makes
    both `sort_chunks_by_idxs` calls exact identity permutations."""
    disp_obj = getattr(moe_layer, "token_dispatcher", None)
    if not isinstance(disp_obj, dispatcher_cls):
        return False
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
        return False
    identity = torch.arange(disp.num_experts)
    sort_idx = getattr(disp_obj, "sort_input_by_local_experts", None)
    restore_idx = getattr(disp_obj, "restore_output_by_local_experts", None)
    if (
        not isinstance(sort_idx, torch.Tensor)
        or not isinstance(restore_idx, torch.Tensor)
        or not torch.equal(sort_idx.cpu(), identity)
        or not torch.equal(restore_idx.cpu(), identity)
    ):
        return False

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
        return global_input_tokens, tokens_per_expert, global_probs

    def combine_preprocess(self: _IdentityDispatcher, hidden_states: torch.Tensor) -> torch.Tensor:
        return hidden_states

    disp.dispatch_postprocess = types.MethodType(dispatch_postprocess, disp)
    disp.combine_preprocess = types.MethodType(combine_preprocess, disp)
    return True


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
        mid = F.linear(x_flat, a_w)
        out = F.linear(mid, b_w)
        return linear_output + (out * route.scale).reshape(linear_output.shape), bias

    return forward


def _make_moe_forward(
    name: str,
    route: SingleSlotRoute,
    state: _MoELayerState,
    packed_weight: torch.Tensor | None,
    grouped_weight: object | None,
    te_ops: _TEGroupedOps | None,
) -> Callable[..., tuple[torch.Tensor, torch.Tensor | None]]:
    def forward(
        self: _WrapperModule, x: torch.Tensor, *args: object, **kwargs: object
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        in_offs: torch.Tensor | None = None
        out_offs: torch.Tensor | None = None
        if packed_weight is not None:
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
            if (
                te_ops is not None
                and grouped_weight is not None
                and x_flat.shape[0] <= _TE_BASE_MAX_TOKENS_PER_EXPERT * num_experts
            ):
                in_offs = base_offs * in_dim
                out_offs = base_offs * out_dim
                base_out = cast(
                    torch.Tensor,
                    _FrozenTEGroupedMM.apply(
                        x_flat,
                        grouped_weight,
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
                    torch.Tensor, _FrozenGroupedMM.apply(x_flat, packed_weight, offsets_i32)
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
            out = cast(
                torch.Tensor,
                _TrainableTEGroupedMM.apply(mid, b_w, split_sizes, r_offs, out_offs, te_ops),
            )
        else:
            mid = torch._grouped_mm(x_flat, a_w.transpose(-2, -1), offs=offsets_i32)
            out = torch._grouped_mm(mid, b_w.transpose(-2, -1), offs=offsets_i32)
        return linear_output + (out * route.scale).reshape(linear_output.shape), bias

    return forward
