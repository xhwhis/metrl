"""Host-device transfer buffers and double-buffered pinned staging for
`MegatronTrainer`.

Keeps per-step GPU gradient accumulation in one contiguous FP32 slab with named
views, transfers host gradients via paced 32 MiB `inflight = 1` async pinned
DMA up to `MAX_PINNED_GRAD_BYTES` (falling back to double-buffered pinned
staging into a pageable slab for larger ranks), and streams FP32→BF16
master-weight syncs into GPU `MultiLoRA` slots through a 64 MiB pinned staging
pair so PCIe DMA overlaps CPU dtype conversion.
"""

import concurrent.futures
import contextlib
import logging
import math
from collections.abc import Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import cast

import torch
from metrl.engines.megatron.model import (
    ALPHA,
    AdapterPair,
    LoadedBase,
    WrappedSlotModule,
)

_LOG = logging.getLogger(__name__)

# `a` (rank, in) and `b` (out, rank) FP32 tensors per wrapped Megatron module.
type Weights = dict[str, dict[str, torch.Tensor]]

# Adapters up to 4 GiB FP32 (`r16` on 256-expert Qwen4 is 3.51 GiB) stay in one
# pinned host slab for paced 32 MiB async D2H DMA; larger ranks (`r32`/`r64`)
# stream through the 64 MiB double buffer into a pageable slab so pinned RAM
# stays bounded.
MAX_PINNED_GRAD_BYTES = 4 * 1024 * 1024 * 1024
_STAGING_HALF_BYTES = 32 * 1024 * 1024
_STAGING_HALF_FLOATS = _STAGING_HALF_BYTES // 4
# Stay well below INT_MAX (2.15B) and 2^24 (16.7M, FP32 mantissa saturation) so
# BLAS `sdot` stays vectorized and accurate even for r=64 256-expert MoE slabs
# (3.77B floats).
_NORM_CHUNK_FLOATS = 4 * 1024 * 1024


@dataclass(slots=True)
class FlatGradBuffer:
    """One contiguous 1-D FP32 gradient slab with named per-module views.

    When populated by an async CUDA D2H transfer, `ready_future` tracks DMA
    completion; callers must invoke `wait_ready()` before reading, mutating,
    recycling, or dropping `flat`.
    """

    flat: torch.Tensor
    views: Weights
    pinned: bool
    ready_future: Future[None] | None = None

    def wait_ready(self, *, check: bool = True) -> None:
        """Waits for any in-flight async D2H transfer writing into `self.flat`."""
        fut = self.ready_future
        if fut is not None:
            if check:
                fut.result()
            else:
                concurrent.futures.wait((fut,))
            self.ready_future = None


class StagingPool:
    """Per-base pair of 32 MiB pinned host slabs (64 MiB total) with CUDA
    completion events, reused across double-buffered H2D weight syncs and D2H
    gradient staging."""

    def __init__(self, device: torch.device) -> None:
        self._device = device
        self._slabs: tuple[torch.Tensor, torch.Tensor] | None = None
        self._events: tuple[torch.cuda.Event, torch.cuda.Event] | None = None
        self._in_flight: list[bool] = [False, False]

    def _ensure_initialized(self) -> None:
        if self._slabs is not None:
            return
        with torch.cuda.device(self._device):
            self._slabs = (
                torch.empty(_STAGING_HALF_FLOATS, dtype=torch.float32, pin_memory=True),
                torch.empty(_STAGING_HALF_FLOATS, dtype=torch.float32, pin_memory=True),
            )
            self._events = (torch.cuda.Event(), torch.cuda.Event())

    def acquire(self, index: int, dtype: torch.dtype) -> torch.Tensor:
        self._ensure_initialized()
        assert self._slabs is not None and self._events is not None, (
            "staging slabs and events are initialized together"
        )
        if self._in_flight[index]:
            self._events[index].synchronize()
            self._in_flight[index] = False
        return self._slabs[index].view(dtype)

    def mark_in_use(self, index: int, stream: torch.cuda.Stream) -> None:
        assert self._events is not None, "staging events exist once acquired"
        self._events[index].record(stream)
        self._in_flight[index] = True

    def wait(self, index: int) -> None:
        assert self._events is not None, "staging events exist once acquired"
        if self._in_flight[index]:
            self._events[index].synchronize()
            self._in_flight[index] = False


def _build_flat_buffer(
    enabled: Mapping[str, WrappedSlotModule],
    rank: int,
    *,
    device: torch.device,
    pinned: bool,
    pin_device: torch.device | None = None,
) -> FlatGradBuffer:
    entries: list[tuple[str, list[int], int, list[int], int]] = []
    total = 0
    for name in sorted(enabled):
        info = enabled[name]
        a_shape = info.a_shape(rank)
        b_shape = info.b_shape(rank)
        a_n = math.prod(a_shape)
        b_n = math.prod(b_shape)
        entries.append((name, a_shape, a_n, b_shape, b_n))
        total += a_n + b_n

    if total == 0:
        return FlatGradBuffer(
            flat=torch.empty(0, dtype=torch.float32, device=device),
            views={},
            pinned=False,
        )

    if pinned:
        try:
            ctx = (
                torch.cuda.device(pin_device)
                if pin_device is not None and pin_device.type == "cuda"
                else contextlib.nullcontext()
            )
            with ctx:
                flat = torch.empty(total, dtype=torch.float32, pin_memory=True)
        except RuntimeError as exc:
            _LOG.warning(
                "pinned host gradient allocation (%.2f GiB) failed (%s); "
                "falling back to pageable staged D2H",
                total * 4 / (1024**3),
                exc,
            )
            pinned = False
            flat = torch.empty(total, dtype=torch.float32, device=device)
    else:
        flat = torch.empty(total, dtype=torch.float32, device=device)
    views: Weights = {}
    cursor = 0
    for name, a_shape, a_n, b_shape, b_n in entries:
        a_view = flat[cursor : cursor + a_n].view(a_shape)
        cursor += a_n
        b_view = flat[cursor : cursor + b_n].view(b_shape)
        cursor += b_n
        views[name] = {"a": a_view, "b": b_view}
    return FlatGradBuffer(flat=flat, views=views, pinned=pinned)


def allocate_flat_gpu_grads(
    enabled: Mapping[str, WrappedSlotModule],
    rank: int,
    device: torch.device,
) -> FlatGradBuffer:
    return _build_flat_buffer(enabled, rank, device=device, pinned=False)


def allocate_flat_cpu_grads(
    enabled: Mapping[str, WrappedSlotModule],
    rank: int,
    device: torch.device,
    *,
    allow_pin: bool = True,
) -> FlatGradBuffer:
    total_elems = sum(
        math.prod(info.a_shape(rank)) + math.prod(info.b_shape(rank)) for info in enabled.values()
    )
    pinned = allow_pin and device.type == "cuda" and total_elems * 4 <= MAX_PINNED_GRAD_BYTES
    return _build_flat_buffer(
        enabled, rank, device=torch.device("cpu"), pinned=pinned, pin_device=device
    )


def grad_norm_fp64(flat: torch.Tensor) -> float:
    """Computes the global L2 norm of a flat 1-D FP32 gradient slab using
    chunked BLAS `torch.dot` accumulated in FP64 via `math.hypot`, falling back
    to FP64 `vector_norm` only on chunks whose FP32 sum of squares overflows.

    Avoids PyTorch CPU's slow mixed-dtype `vector_norm(..., dtype=float64)`
    path on normal gradients while staying safe against `INT_MAX` element-count
    limits (>2.15B at `r=64` on 256-expert MoE) and FP32 squaring overflow."""
    total = int(flat.numel())
    if total == 0:
        return 0.0
    norms: list[float] = []
    for lo in range(0, total, _NORM_CHUNK_FLOATS):
        chunk = flat[lo : lo + _NORM_CHUNK_FLOATS]
        s2 = float(torch.dot(chunk, chunk).item())
        if math.isfinite(s2) and s2 >= 0.0:
            norms.append(math.sqrt(s2))
        elif math.isnan(s2):
            return s2
        else:
            chunk_norm = float(torch.linalg.vector_norm(chunk, dtype=torch.float64).item())
            if not math.isfinite(chunk_norm):
                return chunk_norm
            norms.append(chunk_norm)
    return math.hypot(*norms)


def accumulate_slot_grads_gpu(
    enabled: Mapping[str, WrappedSlotModule],
    rank: int,
    device: torch.device,
    slot: int,
    acc: FlatGradBuffer | None,
) -> FlatGradBuffer:
    """Accumulates the active slot's BF16 gradients into one contiguous FP32
    GPU slab and clears `.grad` on the slot before the next pack runs."""
    with torch.no_grad():
        if acc is None:
            acc = allocate_flat_gpu_grads(enabled, rank, device)
            for name, info in enabled.items():
                adapter = cast(AdapterPair, info.module.adapters[slot])
                in_w = cast(torch.Tensor, adapter.linear_in.weight)
                out_w = cast(torch.Tensor, adapter.linear_out.weight)
                dst = acc.views[name]
                if in_w.grad is not None:
                    dst["a"].copy_(in_w.grad[..., :rank, :].detach())
                    in_w.grad = None
                else:
                    dst["a"].zero_()
                if out_w.grad is not None:
                    dst["b"].copy_(out_w.grad[..., :, :rank].detach())
                    out_w.grad = None
                else:
                    dst["b"].zero_()
            return acc

        for name, info in enabled.items():
            adapter = cast(AdapterPair, info.module.adapters[slot])
            in_w = cast(torch.Tensor, adapter.linear_in.weight)
            out_w = cast(torch.Tensor, adapter.linear_out.weight)
            dst = acc.views[name]
            if in_w.grad is not None:
                dst["a"].add_(in_w.grad[..., :rank, :])
                in_w.grad = None
            if out_w.grad is not None:
                dst["b"].add_(out_w.grad[..., :, :rank])
                out_w.grad = None
        return acc


def _mask_gdn_grads_gpu(
    enabled: Mapping[str, WrappedSlotModule],
    gpu_grads: FlatGradBuffer,
    gdn_qkvz_dim: int | None,
) -> None:
    if gdn_qkvz_dim is None:
        return
    for name, info in enabled.items():
        if info.leaf == "in_proj":
            # SGLang 1.0 has no LoRA support on `in_proj_b`/`in_proj_a`; keep
            # those rows zero so Megatron training stays lossless on export.
            gpu_grads.views[name]["b"][gdn_qkvz_dim:, :].zero_()


def _stream_d2h_staged(
    src_flat: torch.Tensor,
    dst_flat: torch.Tensor,
    staging: StagingPool,
    device: torch.device,
    *,
    accumulate: bool,
) -> None:
    n = int(src_flat.numel())
    if n == 0:
        return
    stream = torch.cuda.current_stream(device)
    spans = [(lo, min(lo + _STAGING_HALF_FLOATS, n)) for lo in range(0, n, _STAGING_HALF_FLOATS)]
    lo0, hi0 = spans[0]
    buf0 = staging.acquire(0, torch.float32)
    buf0[: hi0 - lo0].copy_(src_flat[lo0:hi0], non_blocking=True)
    staging.mark_in_use(0, stream)
    active_bufs: list[torch.Tensor | None] = [buf0, None]

    for idx, (lo, hi) in enumerate(spans):
        cur = idx & 1
        if idx + 1 < len(spans):
            nxt = cur ^ 1
            nlo, nhi = spans[idx + 1]
            nxt_buf = staging.acquire(nxt, torch.float32)
            nxt_buf[: nhi - nlo].copy_(src_flat[nlo:nhi], non_blocking=True)
            staging.mark_in_use(nxt, stream)
            active_bufs[nxt] = nxt_buf
        staging.wait(cur)
        cur_buf = active_bufs[cur]
        assert cur_buf is not None, "current staging buffer was acquired before wait"
        chunk = cur_buf[: hi - lo]
        if accumulate:
            dst_flat[lo:hi].add_(chunk)
        else:
            dst_flat[lo:hi].copy_(chunk)


def _copy_flat_d2h_paced(
    src_holder: list[torch.Tensor],
    dst_flat: torch.Tensor,
    device: torch.device,
    d2h_stream: torch.cuda.Stream,
    compute_done: torch.cuda.Event,
) -> None:
    """Streams `src_holder[0]` into pinned `dst_flat` in 32 MiB slices with
    `inflight = 1` (`synchronize()` after each slice) so the GPU's DtoH Copy
    Engine drains between slices instead of head-of-line blocking another
    tenant's small MoE/THD DtoH copies. Drops the GPU tensor reference before
    returning so callers waiting on the `Future` immediately see freed VRAM."""
    src_flat: torch.Tensor | None = None
    try:
        src_flat = src_holder.pop()
        n = int(src_flat.numel())
        with torch.no_grad(), torch.cuda.device(device):
            d2h_stream.wait_event(compute_done)
            with torch.cuda.stream(d2h_stream):
                for lo in range(0, n, _STAGING_HALF_FLOATS):
                    hi = min(lo + _STAGING_HALF_FLOATS, n)
                    dst_flat[lo:hi].copy_(src_flat[lo:hi], non_blocking=True)
                    d2h_stream.synchronize()
    except Exception:
        with contextlib.suppress(Exception), torch.cuda.device(device):
            d2h_stream.synchronize()
        raise
    finally:
        del src_flat
        src_holder.clear()


def copy_grads_to_cpu(
    enabled: Mapping[str, WrappedSlotModule],
    rank: int,
    base: LoadedBase,
    gpu_grads: FlatGradBuffer,
    reuse: FlatGradBuffer | None,
    staging: StagingPool,
    *,
    allow_pin: bool = True,
    d2h_stream: torch.cuda.Stream | None = None,
    d2h_executor: ThreadPoolExecutor | None = None,
) -> FlatGradBuffer:
    """Masks unsupported GDN rows on GPU and copies the flat FP32 gradient slab
    to host memory via pinned DMA (`D2`, asynchronously paced in 32 MiB slices
    on `d2h_stream` / `d2h_executor` when provided) or double-buffered staging
    (`D3`)."""
    with torch.no_grad():
        _mask_gdn_grads_gpu(enabled, gpu_grads, base.gdn_qkvz_dim)
        dst = (
            allocate_flat_cpu_grads(enabled, rank, base.device, allow_pin=allow_pin)
            if reuse is None
            else reuse
        )
        dst.wait_ready(check=False)
        if dst.flat.numel() == 0:
            return dst
        if (
            base.device.type == "cuda"
            and dst.pinned
            and d2h_stream is not None
            and d2h_executor is not None
        ):
            with torch.cuda.device(base.device):
                compute_done = torch.cuda.Event()
                compute_done.record(torch.cuda.current_stream(base.device))
            src_holder = [gpu_grads.flat]
            dst.ready_future = d2h_executor.submit(
                _copy_flat_d2h_paced,
                src_holder,
                dst.flat,
                base.device,
                d2h_stream,
                compute_done,
            )
        elif base.device.type != "cuda" or dst.pinned:
            dst.flat.copy_(gpu_grads.flat, non_blocking=False)
        else:
            _stream_d2h_staged(gpu_grads.flat, dst.flat, staging, base.device, accumulate=False)
        return dst


def accumulate_grads_to_cpu(
    enabled: Mapping[str, WrappedSlotModule],
    base: LoadedBase,
    gpu_grads: FlatGradBuffer,
    pending: FlatGradBuffer,
    staging: StagingPool,
) -> None:
    """Masks unsupported GDN rows on GPU and accumulates the flat FP32 slab into
    an existing host `pending` buffer without allocating a second adapter copy."""
    with torch.no_grad():
        _mask_gdn_grads_gpu(enabled, gpu_grads, base.gdn_qkvz_dim)
        if gpu_grads.flat.numel() == 0:
            return
        pending.wait_ready()
        if base.device.type != "cuda":
            pending.flat.add_(gpu_grads.flat.to(device="cpu", dtype=torch.float32))
            return
        _stream_d2h_staged(gpu_grads.flat, pending.flat, staging, base.device, accumulate=True)


def _split_for_staging(
    src: torch.Tensor, dst: torch.Tensor, cap: int
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    numel = int(src.numel())
    if numel == 0:
        return []
    if numel <= cap or src.ndim == 0 or src.shape[0] == 0:
        return [(src, dst)]
    row_elems = numel // int(src.shape[0])
    rows_per_chunk = cap // row_elems
    if rows_per_chunk <= 0:
        return [(src, dst)]
    return [
        (src[lo : lo + rows_per_chunk], dst[lo : lo + rows_per_chunk])
        for lo in range(0, int(src.shape[0]), rows_per_chunk)
    ]


def sync_model_to_slot(
    base: LoadedBase,
    enabled: Mapping[str, WrappedSlotModule],
    weights: Weights,
    rank: int,
    slot: int,
    staging: StagingPool,
    *,
    full_clear: bool,
) -> None:
    """Copies a model's FP32 master weights into GPU `MultiLoRA` slot `slot`.

    When `full_clear` is true (initial bind or slot takeover), zeroes padded
    rank slices and disables unselected module groups across every wrapper;
    re-syncing an already-bound model updates only its active rank slices. On
    CUDA, batches FP32→`base.dtype` conversion into a 64 MiB double-buffered
    pinned staging pair so PCIe H2D DMA overlaps CPU conversion.
    """
    copies: list[tuple[torch.Tensor, torch.Tensor]] = []
    with torch.no_grad():
        if not full_clear:
            for name, info in enabled.items():
                adapter = cast(AdapterPair, info.module.adapters[slot])
                in_w = cast(torch.Tensor, adapter.linear_in.weight)
                out_w = cast(torch.Tensor, adapter.linear_out.weight)
                pair = weights[name]
                copies.append((pair["a"], in_w[..., :rank, :]))
                copies.append((pair["b"], out_w[..., :, :rank]))
        else:
            for name, info in base.wrappers.items():
                wrapper = info.module
                adapter = cast(AdapterPair, wrapper.adapters[slot])
                in_w = cast(torch.Tensor, adapter.linear_in.weight)
                out_w = cast(torch.Tensor, adapter.linear_out.weight)
                in_w.requires_grad_(False)
                out_w.requires_grad_(False)
                in_w.grad = None
                out_w.grad = None
                pair = weights.get(name)
                if pair is None:
                    in_w.zero_()
                    out_w.zero_()
                    wrapper.rank_values[slot] = float(wrapper.max_rank)
                    wrapper.alpha_values[slot] = 0.0
                    continue
                in_w.zero_()
                out_w.zero_()
                copies.append((pair["a"], in_w[..., :rank, :]))
                copies.append((pair["b"], out_w[..., :, :rank]))
                wrapper.rank_values[slot] = float(rank)
                wrapper.alpha_values[slot] = ALPHA

        if not copies:
            return
        if base.device.type != "cuda":
            for src, dst in copies:
                dst.copy_(src.to(dtype=dst.dtype))
            return

        dtype = base.dtype
        cap = _STAGING_HALF_BYTES // dtype.itemsize
        stream = torch.cuda.current_stream(base.device)
        cur = 0
        stage = staging.acquire(cur, dtype)
        cursor = 0
        pending_batch: list[tuple[torch.Tensor, torch.Tensor]] = []

        def flush_batch(batch: list[tuple[torch.Tensor, torch.Tensor]], slab_idx: int) -> None:
            enqueued = False
            try:
                for dst_t, view_t in batch:
                    dst_t.copy_(view_t, non_blocking=True)
                    enqueued = True
            finally:
                if enqueued:
                    staging.mark_in_use(slab_idx, stream)

        for raw_src, raw_dst in copies:
            if raw_dst.dtype is not dtype:
                raw_dst.copy_(raw_src.to(dtype=raw_dst.dtype))
                continue
            for src, dst in _split_for_staging(raw_src, raw_dst, cap):
                n = int(src.numel())
                if n > cap:
                    dst.copy_(src.to(dtype=dst.dtype))
                    continue
                if cursor + n > cap and pending_batch:
                    flush_batch(pending_batch, cur)
                    cur ^= 1
                    stage = staging.acquire(cur, dtype)
                    cursor = 0
                    pending_batch.clear()
                view = stage[cursor : cursor + n].view(src.shape)
                view.copy_(src)
                pending_batch.append((dst, view))
                cursor += n

        if pending_batch:
            flush_batch(pending_batch, cur)
