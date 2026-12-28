"""Per-layer frozen base weight sharding across data-parallel ranks with
overlapped CUDA-stream `all_gather_into_tensor` prefetch and compute-stream
backpressure.

Because Metrl freezes the entire base model (`requires_grad = False`) and
trains only `MultiLoRA` adapters, sharding decoder layers across DP ranks needs
neither backward `reduce_scatter` nor base optimizer state. Each decoder
layer's frozen CUDA weights (including `single_slot.py`'s packed MoE expert
buffers) are packed into one 1024-byte-aligned flat storage, split into `1 / W`
shards per rank, and materialized via `untyped_storage().resize_()` +
`all_gather_into_tensor` on a dedicated `comm_stream` overlapped with layer
compute. `reshard()` records a compute-stream completion event so `prefetch()`
caps live + deferred-free unsharded buffers at three layers rather than letting
CPU dispatch pile up dozens of deferred-free layers in the caching allocator.
"""

import logging
import types
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, Protocol, cast

import torch
from metrl.engines.megatron.recompute import adapter_parameters, decoder_layers
from metrl.engines.megatron.single_slot import PackedWeightHolder

_LOG = logging.getLogger(__name__)

# Skip tiny 1-D norms/biases; sharding only large weights captures >99.9% of
# VRAM savings without fragmenting scalar/norm parameters.
_MIN_SHARD_ELEMS = 4096
# 16-byte inner tensor alignment for cuBLASLt / TE grouped GEMM.
_INNER_ALIGN_BYTES = 16
# 1024-byte per-rank shard alignment avoids the NCCL NVLink unaligned AllGather
# bandwidth cliff (~1.63x slower when `shard_bytes % 16 != 0`).
_SHARD_ALIGN_BYTES = 1024
# Maximum resharded layers allowed in flight on the compute stream before
# `prefetch` waits for the oldest one to finish and return its CUDA block.
_MAX_DEFERRED_FREES = 2

type _ShardState = Literal["sharded", "inflight", "unsharded"]


class _GradCtx(Protocol):
    sharder: "FrozenBaseSharder"
    layer_idx: int


class _PreBackwardUnshard(torch.autograd.Function):
    """Identity in forward; materializes `layer_idx` and prefetches the next
    backward layer right before autograd enters `layer_idx`'s backward ops."""

    @staticmethod
    def forward(
        ctx: object,
        tensor: torch.Tensor,
        layer_idx: int,
        sharder: "FrozenBaseSharder",
    ) -> torch.Tensor:
        g_ctx = cast(_GradCtx, ctx)
        g_ctx.layer_idx = layer_idx
        g_ctx.sharder = sharder
        return tensor.view_as(tensor)

    @staticmethod
    def backward(
        ctx: object,
        *grad_outputs: torch.Tensor,
    ) -> tuple[torch.Tensor, None, None]:
        g_ctx = cast(_GradCtx, ctx)
        g_ctx.sharder.enter_backward(g_ctx.layer_idx)
        return grad_outputs[0], None, None


class _PostBackwardReshard(torch.autograd.Function):
    """Identity in forward; frees `layer_idx`'s unsharded buffer right after
    autograd exits `layer_idx`'s backward ops."""

    @staticmethod
    def forward(
        ctx: object,
        tensor: torch.Tensor,
        layer_idx: int,
        sharder: "FrozenBaseSharder",
    ) -> torch.Tensor:
        g_ctx = cast(_GradCtx, ctx)
        g_ctx.layer_idx = layer_idx
        g_ctx.sharder = sharder
        return tensor.view_as(tensor)

    @staticmethod
    def backward(
        ctx: object,
        *grad_outputs: torch.Tensor,
    ) -> tuple[torch.Tensor, None, None]:
        g_ctx = cast(_GradCtx, ctx)
        g_ctx.sharder.exit_backward(g_ctx.layer_idx)
        return grad_outputs[0], None, None


@dataclass(slots=True)
class _LayerShard:
    index: int
    shard: torch.Tensor
    unsharded: torch.Tensor
    total_bytes: int
    holders: tuple[PackedWeightHolder, ...]
    ready_event: torch.cuda.Event
    state: _ShardState = "sharded"


class FrozenBaseSharder:
    """Manages per-layer frozen base shards and overlapped forward/backward
    prefetch on a dedicated CUDA communication stream."""

    def __init__(
        self,
        layers: list[_LayerShard],
        device: torch.device,
        group: torch.distributed.ProcessGroup,
    ) -> None:
        self._layers = layers
        self._device = device
        self._group = group
        self._comm_stream = torch.cuda.Stream(device=device)
        # Tracks layers whose forward output requires grad so backward prefetches
        # only layers that will actually execute backward hooks.
        self._bwd_prev: dict[int, int] = {}
        self._last_bwd_layer: int | None = None
        # Compute-stream completion events for recently resharded layers so
        # `prefetch` bounds live + deferred-free unsharded buffers cleanly.
        self._pending_frees: deque[torch.cuda.Event] = deque()
        max_layer_bytes = max((entry.total_bytes for entry in layers), default=0)
        # Active compute + next prefetch + 2 deferred-free buffers in flight
        # when NCCL lags compute.
        self.transient_unsharded_bytes = (_MAX_DEFERRED_FREES + 2) * max_layer_bytes

    def reset_pass_schedule(self) -> None:
        self._bwd_prev.clear()
        self._last_bwd_layer = None

    def prefetch(self, layer_idx: int) -> None:
        entry = self._layers[layer_idx]
        if entry.state != "sharded":
            return
        with torch.cuda.device(self._device):
            while len(self._pending_frees) >= _MAX_DEFERRED_FREES:
                self._pending_frees.popleft().synchronize()
            with torch.cuda.stream(self._comm_stream):
                entry.unsharded.untyped_storage().resize_(entry.total_bytes)
                try:
                    torch.distributed.all_gather_into_tensor(
                        entry.unsharded, entry.shard, group=self._group
                    )
                except BaseException:
                    entry.unsharded.untyped_storage().resize_(0)
                    raise
                entry.ready_event.record(self._comm_stream)
                entry.state = "inflight"

    def wait_unshard(self, layer_idx: int) -> None:
        entry = self._layers[layer_idx]
        if entry.state == "unsharded":
            return
        if entry.state == "sharded":
            self.prefetch(layer_idx)
        with torch.cuda.device(self._device):
            cur = torch.cuda.current_stream(self._device)
            cur.wait_event(entry.ready_event)
            entry.unsharded.record_stream(cur)
            for holder in entry.holders:
                holder.refresh_grouped()
            entry.state = "unsharded"

    def reshard(self, layer_idx: int) -> None:
        entry = self._layers[layer_idx]
        if entry.state == "sharded":
            return
        with torch.cuda.device(self._device):
            cur = torch.cuda.current_stream(self._device)
            if entry.state == "inflight":
                cur.wait_event(entry.ready_event)
            for holder in entry.holders:
                holder.clear_grouped()
            entry.unsharded.record_stream(cur)
            entry.unsharded.record_stream(self._comm_stream)
            entry.unsharded.untyped_storage().resize_(0)
            entry.state = "sharded"
            done_event = torch.cuda.Event()
            done_event.record(cur)
            self._pending_frees.append(done_event)

    def reshard_all(self) -> None:
        with torch.cuda.device(self._device):
            for idx in range(len(self._layers)):
                self.reshard(idx)
        self.reset_pass_schedule()

    def enter_forward(self, layer_idx: int) -> None:
        if layer_idx == 0:
            self.reset_pass_schedule()
        self.wait_unshard(layer_idx)
        if layer_idx + 1 < len(self._layers):
            self.prefetch(layer_idx + 1)

    def exit_forward(self, layer_idx: int, *, out_requires_grad: bool) -> None:
        if out_requires_grad:
            if self._last_bwd_layer is not None and self._last_bwd_layer != layer_idx:
                self._bwd_prev[layer_idx] = self._last_bwd_layer
            self._last_bwd_layer = layer_idx
        is_last = layer_idx == len(self._layers) - 1
        if not (is_last and out_requires_grad):
            self.reshard(layer_idx)

    def enter_backward(self, layer_idx: int) -> None:
        self.wait_unshard(layer_idx)
        prev = self._bwd_prev.get(layer_idx)
        if prev is not None:
            self.prefetch(prev)

    def exit_backward(self, layer_idx: int) -> None:
        self.reshard(layer_idx)


def _round_up(value: int, align: int) -> int:
    return ((value + align - 1) // align) * align


def _storage_ptr(t: torch.Tensor) -> int:
    return int(t.untyped_storage().data_ptr())


def _find_shared_storage_ptrs(
    chunks: Sequence[torch.nn.Module],
    layers: Sequence[torch.nn.Module],
    dtype: torch.dtype,
    device: torch.device,
) -> set[int]:
    """Finds CUDA storage pointers shared across multiple decoder layers or
    between a decoder layer and any non-decoder module (e.g. tied embeddings),
    so sharding never resizes a storage that another module still reads."""
    layer_mod_ids: set[int] = set()
    layer_ptrs: dict[int, int] = {}
    for layer in layers:
        ptrs_in_layer: set[int] = set()
        for sub in layer.modules():
            layer_mod_ids.add(id(sub))
            holder = getattr(sub, "_metrl_packed_holder", None)
            if isinstance(holder, PackedWeightHolder):
                t = holder.weight
                if t.device == device and t.dtype is dtype:
                    ptr = _storage_ptr(t)
                    if ptr != 0:
                        ptrs_in_layer.add(ptr)
        for param in layer.parameters():
            if param.device == device and param.dtype is dtype:
                ptr = _storage_ptr(param)
                if ptr != 0:
                    ptrs_in_layer.add(ptr)
        for ptr in ptrs_in_layer:
            layer_ptrs[ptr] = layer_ptrs.get(ptr, 0) + 1

    shared = {ptr for ptr, count in layer_ptrs.items() if count > 1}
    for chunk in chunks:
        for sub in chunk.modules():
            if id(sub) in layer_mod_ids:
                continue
            holder = getattr(sub, "_metrl_packed_holder", None)
            if isinstance(holder, PackedWeightHolder):
                t = holder.weight
                if t.device == device and t.dtype is dtype:
                    ptr = _storage_ptr(t)
                    if ptr in layer_ptrs:
                        shared.add(ptr)
            for param in sub.parameters(recurse=False):
                if param.device == device and param.dtype is dtype:
                    ptr = _storage_ptr(param)
                    if ptr in layer_ptrs:
                        shared.add(ptr)
    return shared


def _collect_layer_tensors(
    layer: torch.nn.Module,
    dtype: torch.dtype,
    device: torch.device,
    shared_storage_ptrs: set[int],
    seen_ptrs: set[int],
) -> tuple[list[torch.Tensor], list[PackedWeightHolder]]:
    excluded = {id(p) for p in adapter_parameters(layer)}
    seen_ids: set[int] = set()
    tensors: list[torch.Tensor] = []
    holders: list[PackedWeightHolder] = []

    def maybe_add(t: torch.Tensor) -> bool:
        if (
            id(t) in excluded
            or id(t) in seen_ids
            or t.requires_grad
            or t.device != device
            or t.dtype is not dtype
            or not t.is_contiguous()
            or int(t.numel()) < _MIN_SHARD_ELEMS
        ):
            return False
        ptr = int(t.data_ptr())
        storage_ptr = _storage_ptr(t)
        if ptr == 0 or storage_ptr in shared_storage_ptrs or ptr in seen_ptrs:
            return False
        seen_ids.add(id(t))
        seen_ptrs.add(ptr)
        tensors.append(t)
        return True

    for sub in layer.modules():
        holder = getattr(sub, "_metrl_packed_holder", None)
        if isinstance(holder, PackedWeightHolder) and maybe_add(holder.weight):
            holders.append(holder)
    for param in layer.parameters():
        maybe_add(param)
    return tensors, holders


def _wrap_layer_forward(
    layer: torch.nn.Module,
    layer_idx: int,
    sharder: FrozenBaseSharder,
) -> None:
    orig_forward = layer.forward

    def forward(
        _self: torch.nn.Module, hidden_states: torch.Tensor, *args: object, **kwargs: object
    ) -> object:
        sharder.enter_forward(layer_idx)
        grad_enabled = torch.is_grad_enabled()
        inp = hidden_states
        if grad_enabled and isinstance(inp, torch.Tensor) and inp.requires_grad:
            inp = cast(torch.Tensor, _PostBackwardReshard.apply(inp, layer_idx, sharder))
        out = orig_forward(inp, *args, **kwargs)
        out_requires_grad = False
        if grad_enabled:
            if isinstance(out, tuple) and out:
                first = out[0]
                if isinstance(first, torch.Tensor) and first.requires_grad:
                    out_requires_grad = True
                    first = cast(torch.Tensor, _PreBackwardUnshard.apply(first, layer_idx, sharder))
                    out = (first, *out[1:])
            elif isinstance(out, torch.Tensor) and out.requires_grad:
                out_requires_grad = True
                out = cast(torch.Tensor, _PreBackwardUnshard.apply(out, layer_idx, sharder))
        sharder.exit_forward(layer_idx, out_requires_grad=out_requires_grad)
        return out

    layer.forward = types.MethodType(forward, layer)


def install_base_sharding(
    chunks: Sequence[torch.nn.Module],
    device: torch.device,
    dtype: torch.dtype,
    group: torch.distributed.ProcessGroup,
    *,
    rank: int,
    world_size: int,
) -> FrozenBaseSharder | None:
    """Shards frozen decoder-layer base weights across `world_size` DP ranks.

    Must run after `install_single_slot_fast_path`, `install_non_gemm_fusions`,
    and `install_adaptive_recompute` so packed MoE weights are included and
    sharding wraps outside per-layer activation checkpointing (keeping exactly
    one forward and one backward `all_gather_into_tensor` per layer).
    """
    if world_size <= 1 or device.type != "cuda":
        return None
    layers = decoder_layers(chunks)
    if not layers:
        _LOG.warning("skipping frozen base sharding: no decoder.layers found")
        return None

    itemsize = dtype.itemsize
    inner_align = max(1, _INNER_ALIGN_BYTES // itemsize)
    shard_align = max(1, _SHARD_ALIGN_BYTES // itemsize)

    sharded_entries: list[_LayerShard] = []
    wrapped_modules: list[torch.nn.Module] = []
    shared_storage_ptrs = _find_shared_storage_ptrs(chunks, layers, dtype, device)
    seen_ptrs: set[int] = set()
    total_orig_bytes = 0
    total_shard_bytes = 0

    with torch.no_grad(), torch.cuda.device(device):
        for layer in layers:
            tensors, holders = _collect_layer_tensors(
                layer, dtype, device, shared_storage_ptrs, seen_ptrs
            )
            if not tensors:
                continue
            offsets: list[int] = []
            cursor = 0
            for t in tensors:
                cursor = _round_up(cursor, inner_align)
                offsets.append(cursor)
                cursor += int(t.numel())
            raw_shard_elems = (cursor + world_size - 1) // world_size
            shard_elems = _round_up(raw_shard_elems, shard_align)
            padded_elems = shard_elems * world_size
            total_bytes = padded_elems * itemsize

            unsharded = torch.empty(padded_elems, dtype=dtype, device=device)
            for t, off in zip(tensors, offsets, strict=True):
                n = int(t.numel())
                unsharded[off : off + n].copy_(t.detach().reshape(-1))
            if cursor < padded_elems:
                unsharded[cursor:padded_elems].zero_()
            lo = rank * shard_elems
            shard = unsharded[lo : lo + shard_elems].clone().contiguous()

            storage = unsharded.untyped_storage()
            for t, off in zip(tensors, offsets, strict=True):
                t.set_(storage, off, t.shape, t.stride())
            for holder in holders:
                holder.clear_grouped()
            storage.resize_(0)

            entry = _LayerShard(
                index=len(sharded_entries),
                shard=shard,
                unsharded=unsharded,
                total_bytes=total_bytes,
                holders=tuple(holders),
                ready_event=torch.cuda.Event(),
            )
            sharded_entries.append(entry)
            wrapped_modules.append(layer)
            total_orig_bytes += cursor * itemsize
            total_shard_bytes += shard_elems * itemsize

        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()

    if not sharded_entries:
        _LOG.warning("skipping frozen base sharding: no eligible frozen weights found")
        return None

    sharder = FrozenBaseSharder(sharded_entries, device, group)
    for idx, layer in enumerate(wrapped_modules):
        _wrap_layer_forward(layer, idx, sharder)
    _LOG.info(
        "sharded %d frozen decoder layer(s) across %d DP ranks (%.2f GiB -> %.2f GiB/GPU)",
        len(sharded_entries),
        world_size,
        total_orig_bytes / (1 << 30),
        total_shard_bytes / (1 << 30),
    )
    return sharder
