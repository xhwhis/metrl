"""Linear-time Triton block-sparse attention and sync-free block selection for
Qwen4 QSA (`QwenSparseSelfAttention`).

Upstream `megatron-bridge` scatters each query's top-k block indices into a
dense `[T, L / (8 * R)]` bitmap and runs `FlexAttention` with a `128x128`
`BlockMask`, which degrades to O(L^2) dense scans with inner-loop global bitmap
reads once `L > indexer_budget` and performs per-layer D2H stream syncs inside
`QSAIndexer`.

This module keeps the exact top-k block selection as compact GPU `int32`
block indices (with one disjoint causal tail slot), eliminates every host sync
from `QSAIndexer`, and runs deterministic O(L * budget) grouped Triton kernels:
- Forward and `dQ` group `QG` consecutive queries (up to 4 -> 32 real Q rows
  for `G=8`, eliminating MMA padding and reusing K/V loads across the ~3x
  block-selection overlap of adjacent queries via per-block query bitmasks).
- Backward `dK`/`dV` groups `KVG` consecutive KV blocks (up to 4 -> 16 real KV
  tokens for `R=4`, eliminating 75% MMA padding and cutting Q/dO HBM reads via
  a deterministic inverted CSR with 4-bit sub-block masks).
"""

from __future__ import annotations

import concurrent.futures
import contextlib
import logging
import math
import types
from collections.abc import Callable, Generator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import Protocol, cast

import torch
from metrl.kl0.qsa import (
    kl0_qsa_fwd,
    kl0_qsa_indexer_scores_prefill,
    topk_nonneg_tie_free,
)

_LOG = logging.getLogger(__name__)
_LOG2E = 1.4426950408889634
_WORKSPACE_BYTES = 256 << 20
_INDEXER_SCORE_BYTES = 512 << 20
_MAX_SPLIT_TOKENS = 65536
_DKV_SPLITS = 4
_MAX_PACKED_TOKENS = 1 << 26

try:
    import triton
    import triton.language as tl

    _HAVE_TRITON = True
except ImportError:
    _HAVE_TRITON = False


@dataclass(frozen=True, slots=True)
class QsaIndexedSelection:
    """Compact GPU block-index selection consumed by `qsa_sparse_attention`.

    Each query row `t` holds up to `K` complete `compress_ratio`-token blocks
    plus one disjoint causal tail slot (`block_ids[:, -1]`, populated only when
    `(pos + 1) % compress_ratio != 0`), with `-1` marking empty slots.
    """

    block_starts: torch.Tensor
    block_ids: torch.Tensor
    gb_tok_start: torch.Tensor
    gb_tok_end: torch.Tensor
    compress_ratio: int
    all_selected: bool
    q_offset: int = 0
    total_kv_tokens: int = 0


@dataclass(frozen=True, slots=True)
class QsaCpSpec:
    """Active contiguous context-parallel coordinates for QSA layers."""

    group: torch.distributed.ProcessGroup
    rank: int
    world_size: int
    global_len: int
    local_len: int
    q_offset: int


@dataclass(frozen=True, slots=True)
class _CachedQsaSelection:
    block_ids: torch.Tensor
    gb_tok_start: torch.Tensor
    gb_tok_end: torch.Tensor
    compress_ratio: int
    q_offset: int
    total_kv_tokens: int


class QsaCpHolder:
    """Mutable per-base slot holding the active `QsaCpSpec` during a CP wave
    and optional forward-to-recompute block-selection cache with async host
    offload/prefetch when `offload_to_cpu=True`."""

    __slots__ = (
        "_cached",
        "_copy_stream",
        "_cpu_cache_pool",
        "_d2h_inflight",
        "_executor",
        "_h2d_prefetched",
        "_last_h2d_event",
        "_pinned_slab",
        "active",
        "cache_enabled",
        "cache_offload_cpu",
        "patched_modules",
    )

    def __init__(self) -> None:
        self.active: QsaCpSpec | None = None
        self.cache_enabled: bool = False
        self.cache_offload_cpu: bool = False
        self.patched_modules: frozenset[int] = frozenset()
        self._cached: dict[int, _CachedQsaSelection] = {}
        self._cpu_cache_pool: dict[int, torch.Tensor] = {}
        self._copy_stream: torch.cuda.Stream | None = None
        self._executor: ThreadPoolExecutor | None = None
        self._pinned_slab: torch.Tensor | None = None
        self._d2h_inflight: Future[None] | None = None
        self._last_h2d_event: torch.cuda.Event | None = None
        self._h2d_prefetched: dict[int, Future[tuple[torch.Tensor, torch.cuda.Event]]] = {}

    def _drain_async(self) -> None:
        pending: list[Future[object]] = []
        if self._d2h_inflight is not None:
            pending.append(cast(Future[object], self._d2h_inflight))
            self._d2h_inflight = None
        pending.extend(cast(Future[object], fut) for fut in self._h2d_prefetched.values())
        self._h2d_prefetched.clear()
        if pending:
            concurrent.futures.wait(pending)
        if self._copy_stream is not None:
            self._copy_stream.synchronize()
        if self._last_h2d_event is not None:
            self._last_h2d_event.synchronize()
            self._last_h2d_event = None

    def _ensure_async_resources(
        self, device: torch.device, numel: int, dtype: torch.dtype
    ) -> tuple[torch.cuda.Stream, ThreadPoolExecutor, torch.Tensor]:
        if self._copy_stream is None:
            self._copy_stream = torch.cuda.Stream(device=device)
        if self._executor is None:
            self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="metrl-qsa-cache")
        buf = self._pinned_slab
        if buf is None or buf.dtype is not dtype or int(buf.numel()) < numel:
            if buf is not None:
                # Synchronize every in-flight copy before releasing the old
                # pinned slab back to CUDA host memory.
                self._drain_async()
            with torch.cuda.device(device):
                buf = torch.empty(numel, dtype=dtype, pin_memory=True)
            self._pinned_slab = buf
        return self._copy_stream, self._executor, buf

    @contextlib.contextmanager
    def selection_cache(self, *, offload_to_cpu: bool) -> Generator[None, None, None]:
        """Caches `block_ids` computed during checkpointed forward passes so
        backward recomputation skips repeating QSA block selection."""
        self._drain_async()
        self._cached.clear()
        self.cache_enabled = True
        self.cache_offload_cpu = offload_to_cpu
        if not offload_to_cpu:
            self._cpu_cache_pool.clear()
            self._pinned_slab = None
        try:
            yield
        finally:
            self._drain_async()
            self._cached.clear()
            self.cache_enabled = False
            self.cache_offload_cpu = False

    def store_cached_selection(self, layer_slot: int, sel: QsaIndexedSelection) -> None:
        if not self.cache_enabled or sel.all_selected:
            return
        if self.cache_offload_cpu and sel.block_ids.is_cuda:
            if self._d2h_inflight is not None:
                self._d2h_inflight.result()
                self._d2h_inflight = None
            contig = sel.block_ids.detach().contiguous()
            numel = int(contig.numel())
            existing = self._cpu_cache_pool.get(layer_slot)
            if (
                existing is None
                or existing.dtype is not contig.dtype
                or int(existing.numel()) < numel
            ):
                slab = torch.empty(numel, dtype=contig.dtype, device="cpu")
                self._cpu_cache_pool[layer_slot] = slab
            else:
                slab = existing
            host_buf = slab[:numel].view(contig.shape)
            stream, executor, pinned = self._ensure_async_resources(
                contig.device, numel, contig.dtype
            )
            with torch.cuda.device(contig.device):
                cur = torch.cuda.current_stream(contig.device)
                src_ready = torch.cuda.Event()
                src_ready.record(cur)
                with torch.cuda.stream(stream):
                    stream.wait_event(src_ready)
                    pinned[:numel].copy_(contig.reshape(-1), non_blocking=True)
                    d2h_done = torch.cuda.Event()
                    d2h_done.record(stream)
                    contig.record_stream(stream)

            def finish_host_copy() -> None:
                d2h_done.synchronize()
                host_buf.reshape(-1).copy_(pinned[:numel])

            self._d2h_inflight = executor.submit(finish_host_copy)
            stored_ids = host_buf
        elif self.cache_offload_cpu:
            numel = int(sel.block_ids.numel())
            existing = self._cpu_cache_pool.get(layer_slot)
            if (
                existing is None
                or existing.dtype is not sel.block_ids.dtype
                or int(existing.numel()) < numel
            ):
                slab = torch.empty(numel, dtype=sel.block_ids.dtype, device="cpu")
                self._cpu_cache_pool[layer_slot] = slab
            else:
                slab = existing
            host_buf = slab[:numel].view(sel.block_ids.shape)
            host_buf.copy_(sel.block_ids)
            stored_ids = host_buf
        else:
            stored_ids = sel.block_ids.detach()
        self._cached[layer_slot] = _CachedQsaSelection(
            block_ids=stored_ids,
            gb_tok_start=sel.gb_tok_start,
            gb_tok_end=sel.gb_tok_end,
            compress_ratio=sel.compress_ratio,
            q_offset=sel.q_offset,
            total_kv_tokens=sel.total_kv_tokens,
        )

    def _start_prefetch(self, layer_slot: int, device: torch.device) -> None:
        if layer_slot in self._h2d_prefetched or layer_slot not in self._cached:
            return
        entry = self._cached[layer_slot]
        if entry.block_ids.device == device or device.type != "cuda":
            return
        if self._d2h_inflight is not None:
            self._d2h_inflight.result()
            self._d2h_inflight = None
        host_buf = entry.block_ids
        numel = int(host_buf.numel())
        stream, executor, pinned = self._ensure_async_resources(device, numel, host_buf.dtype)
        prev_ev = self._last_h2d_event
        # Allocate on the compute stream so the caching allocator reuses the
        # main segment pool instead of reserving a separate copy-stream pool.
        with torch.cuda.device(device):
            cur = torch.cuda.current_stream(device)
            gpu_buf = torch.empty(host_buf.shape, dtype=host_buf.dtype, device=device)
            alloc_ready = torch.cuda.Event()
            alloc_ready.record(cur)

        def run_prefetch() -> tuple[torch.Tensor, torch.cuda.Event]:
            if prev_ev is not None:
                prev_ev.synchronize()
            pinned[:numel].copy_(host_buf.reshape(-1))
            with torch.cuda.device(device), torch.cuda.stream(stream):
                stream.wait_event(alloc_ready)
                gpu_buf.reshape(-1).copy_(pinned[:numel], non_blocking=True)
                gpu_buf.record_stream(stream)
                ev = torch.cuda.Event()
                ev.record(stream)
            return gpu_buf, ev

        self._h2d_prefetched[layer_slot] = executor.submit(run_prefetch)

    def pop_cached_selection(
        self, layer_slot: int, device: torch.device
    ) -> QsaIndexedSelection | None:
        entry = self._cached.pop(layer_slot, None)
        if entry is None:
            return None
        if entry.block_ids.device == device:
            block_ids = entry.block_ids
        elif device.type == "cuda":
            fut = self._h2d_prefetched.pop(layer_slot, None)
            if fut is None:
                if self._d2h_inflight is not None or self._h2d_prefetched:
                    self._drain_async()
                numel = int(entry.block_ids.numel())
                _, _, pinned = self._ensure_async_resources(device, numel, entry.block_ids.dtype)
                if self._last_h2d_event is not None:
                    self._last_h2d_event.synchronize()
                pinned[:numel].copy_(entry.block_ids.reshape(-1))
                with torch.cuda.device(device):
                    cur = torch.cuda.current_stream(device)
                    block_ids = torch.empty(
                        entry.block_ids.shape, dtype=entry.block_ids.dtype, device=device
                    )
                    block_ids.reshape(-1).copy_(pinned[:numel], non_blocking=True)
                    ev = torch.cuda.Event()
                    ev.record(cur)
                self._last_h2d_event = ev
            else:
                block_ids, ev = fut.result()
                self._last_h2d_event = ev
                with torch.cuda.device(device):
                    cur = torch.cuda.current_stream(device)
                    cur.wait_event(ev)
                    block_ids.record_stream(cur)
            if layer_slot - 1 in self._cached:
                self._start_prefetch(layer_slot - 1, device)
        else:
            block_ids = entry.block_ids.to(device=device)
        block_starts = torch.where(block_ids >= 0, entry.gb_tok_start[block_ids.clamp_min(0)], -1)
        return QsaIndexedSelection(
            block_starts=block_starts,
            block_ids=block_ids,
            gb_tok_start=entry.gb_tok_start,
            gb_tok_end=entry.gb_tok_end,
            compress_ratio=entry.compress_ratio,
            all_selected=False,
            q_offset=entry.q_offset,
            total_kv_tokens=entry.total_kv_tokens,
        )

    def release_cpu_cache(self) -> None:
        self._drain_async()
        self._cached.clear()
        self._cpu_cache_pool.clear()
        self._pinned_slab = None
        if self._executor is not None:
            self._executor.shutdown(wait=False)
            self._executor = None


class _PackedSeqParamsProto(Protocol):
    qkv_format: str | None
    cu_seqlens_q: torch.Tensor
    cu_seqlens_q_padded: torch.Tensor | None
    max_seqlen_q: int | None


class _QsaConfig(Protocol):
    qsa_force_sparse: bool
    sequence_parallel: bool
    qwen4_mrope: bool


class _QsaIndexerProto(Protocol):
    config: _QsaConfig
    n_heads: int
    kv_heads: int
    head_dim: int
    block_topk: int
    compress_ratio: int
    pg_collection: object
    index_qk_proj: Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor | None]]
    q_layernorm: Callable[[torch.Tensor], torch.Tensor]
    k_layernorm: Callable[[torch.Tensor], torch.Tensor]
    _rope_at_positions: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]
    forward: Callable[..., object]


class _QsaCoreAttentionProto(Protocol):
    config: _QsaConfig
    softmax_scale: float
    dense_core_attention: Callable[..., torch.Tensor]
    _selection: object
    sparse_backend: str
    forward: Callable[..., torch.Tensor]


class _QsaSelfAttentionProto(Protocol):
    config: _QsaConfig
    indexer: _QsaIndexerProto
    core_attention: _QsaCoreAttentionProto


if _HAVE_TRITON:

    @triton.jit(do_not_specialize=["M"])
    def _qsa_scatter_heads_kernel(
        bs_ptr: tl.tensor,
        qmask_ptr: tl.tensor,
        is_head_ptr: tl.tensor,
        dest_ptr: tl.tensor,
        out_bs_ptr: tl.tensor,
        out_qmask_ptr: tl.tensor,
        stride_in: int,
        stride_out: int,
        M: int,
        BLOCK: tl.constexpr,
    ) -> None:
        i_g = tl.program_id(0).to(tl.int64)
        offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        m = offs < M
        in_row = i_g * stride_in + offs
        head = tl.load(is_head_ptr + in_row, mask=m, other=0) != 0
        keep = m & head
        d = tl.load(dest_ptr + in_row, mask=keep, other=0).to(tl.int64)
        bs = tl.load(bs_ptr + in_row, mask=keep, other=-1)
        qm = tl.load(qmask_ptr + in_row, mask=keep, other=0)
        out_row = i_g * stride_out + d
        tl.store(out_bs_ptr + out_row, bs, mask=keep)
        tl.store(out_qmask_ptr + out_row, qm, mask=keep)

    @triton.jit(do_not_specialize=["T", "T_KV", "Q_OFFSET"])
    def _qsa_fwd_grouped_kernel(
        q_ptr: tl.tensor,
        k_ptr: tl.tensor,
        v_ptr: tl.tensor,
        o_ptr: tl.tensor,
        lse_ptr: tl.tensor,
        u_starts_ptr: tl.tensor,
        u_qmask_ptr: tl.tensor,
        u_lens_ptr: tl.tensor,
        scale_log2: float,
        stride_qt: int,
        stride_qh: int,
        stride_kt: int,
        stride_kh: int,
        stride_vt: int,
        stride_vh: int,
        stride_out_t: int,
        stride_oh: int,
        stride_lt: int,
        stride_ug: int,
        T: int,
        T_KV: int,
        Q_OFFSET: int,
        G: tl.constexpr,
        QG: tl.constexpr,
        BROWS: tl.constexpr,
        R: tl.constexpr,
        BLOCKS_PER_TILE: tl.constexpr,
        D: tl.constexpr,
        BD: tl.constexpr,
    ) -> None:
        i_g = tl.program_id(0).to(tl.int64)
        i_hkv = tl.program_id(1).to(tl.int64)

        ROWS: tl.constexpr = QG * G
        o_row = tl.arange(0, BROWS)
        o_qi = o_row // G
        o_gh = o_row - o_qi * G
        q_tok = i_g * QG + o_qi
        q_head = i_hkv * G + o_gh
        m_row = (o_row < ROWS) & (q_tok < T)
        q_tok_safe = tl.where(m_row, q_tok, 0).to(tl.int64)
        row_bit = (1 << o_qi).to(tl.int32)

        o_d = tl.arange(0, BD)
        m_d = o_d < D

        q_ptrs = (
            q_ptr + q_tok_safe[:, None] * stride_qt + q_head[:, None] * stride_qh + o_d[None, :]
        )
        b_q = tl.load(q_ptrs, mask=m_row[:, None] & m_d[None, :], other=0.0)

        b_o = tl.zeros([BROWS, BD], dtype=tl.float32)
        b_m = tl.full([BROWS], float("-inf"), dtype=tl.float32)
        b_acc = tl.zeros([BROWS], dtype=tl.float32)

        BN: tl.constexpr = BLOCKS_PER_TILE * R
        o_r = tl.arange(0, R)
        k_h_base = k_ptr + i_hkv * stride_kh
        v_h_base = v_ptr + i_hkv * stride_vh
        us_row = u_starts_ptr + i_g * stride_ug
        um_row = u_qmask_ptr + i_g * stride_ug
        my_len = tl.load(u_lens_ptr + i_g)

        for blk_off in range(0, my_len, BLOCKS_PER_TILE):
            o_b = blk_off + tl.arange(0, BLOCKS_PER_TILE)
            m_b = o_b < my_len
            b_starts = tl.load(us_row + o_b, mask=m_b, other=-1)
            b_qmask = tl.load(um_row + o_b, mask=m_b, other=0).to(tl.int32)

            kv_tok = tl.reshape(b_starts[:, None] + o_r[None, :], [BN])
            kv_valid = tl.reshape(
                tl.broadcast_to(b_starts[:, None] >= 0, [BLOCKS_PER_TILE, R]), [BN]
            )
            kv_qmask = tl.reshape(tl.broadcast_to(b_qmask[:, None], [BLOCKS_PER_TILE, R]), [BN])
            m_kv = kv_valid & (kv_tok < T_KV)
            kv_safe = tl.where(m_kv, kv_tok, 0).to(tl.int64)

            b_k = tl.load(
                k_h_base + kv_safe[:, None] * stride_kt + o_d[None, :],
                mask=m_kv[:, None] & m_d[None, :],
                other=0.0,
            )
            b_s = tl.dot(b_q, tl.trans(b_k)) * scale_log2
            m_pair = (
                m_row[:, None]
                & m_kv[None, :]
                & ((kv_qmask[None, :] & row_bit[:, None]) != 0)
                & (kv_tok[None, :] <= (q_tok[:, None] + Q_OFFSET))
            )
            b_s = tl.where(m_pair, b_s, float("-inf"))

            b_m_tile = tl.max(b_s, 1)
            b_m_new = tl.maximum(b_m, b_m_tile)
            b_m_safe = tl.where(b_m_new > float("-inf"), b_m_new, 0.0)
            b_r = tl.math.exp2(tl.where(b_m_new > float("-inf"), b_m - b_m_new, 0.0))
            b_p = tl.where(m_pair, tl.math.exp2(b_s - b_m_safe[:, None]), 0.0)
            b_acc = b_acc * b_r + tl.sum(b_p, 1)

            b_v = tl.load(
                v_h_base + kv_safe[:, None] * stride_vt + o_d[None, :],
                mask=m_kv[:, None] & m_d[None, :],
                other=0.0,
            )
            b_o = b_o * b_r[:, None] + tl.dot(b_p.to(b_v.dtype), b_v)
            b_m = b_m_new

        b_o = b_o / b_acc[:, None]
        b_lse = b_m + tl.math.log2(b_acc)

        o_ptrs = (
            o_ptr + q_tok_safe[:, None] * stride_out_t + q_head[:, None] * stride_oh + o_d[None, :]
        )
        tl.store(o_ptrs, b_o.to(o_ptr.dtype.element_ty), mask=m_row[:, None] & m_d[None, :])
        tl.store(lse_ptr + q_tok_safe * stride_lt + q_head, b_lse, mask=m_row)

    @triton.jit(do_not_specialize=["T", "T_KV", "Q_OFFSET"])
    def _qsa_bwd_dq_grouped_kernel(
        q_ptr: tl.tensor,
        k_ptr: tl.tensor,
        v_ptr: tl.tensor,
        do_ptr: tl.tensor,
        dq_ptr: tl.tensor,
        lse_ptr: tl.tensor,
        delta_ptr: tl.tensor,
        u_starts_ptr: tl.tensor,
        u_qmask_ptr: tl.tensor,
        u_lens_ptr: tl.tensor,
        scale: float,
        scale_log2: float,
        stride_qt: int,
        stride_qh: int,
        stride_kt: int,
        stride_kh: int,
        stride_vt: int,
        stride_vh: int,
        stride_dot: int,
        stride_doh: int,
        stride_dqt: int,
        stride_dqh: int,
        stride_lt: int,
        stride_ug: int,
        T: int,
        T_KV: int,
        Q_OFFSET: int,
        G: tl.constexpr,
        QG: tl.constexpr,
        BROWS: tl.constexpr,
        R: tl.constexpr,
        BLOCKS_PER_TILE: tl.constexpr,
        D: tl.constexpr,
        BD: tl.constexpr,
    ) -> None:
        i_g = tl.program_id(0).to(tl.int64)
        i_hkv = tl.program_id(1).to(tl.int64)

        ROWS: tl.constexpr = QG * G
        o_row = tl.arange(0, BROWS)
        o_qi = o_row // G
        o_gh = o_row - o_qi * G
        q_tok = i_g * QG + o_qi
        q_head = i_hkv * G + o_gh
        m_row = (o_row < ROWS) & (q_tok < T)
        q_tok_safe = tl.where(m_row, q_tok, 0).to(tl.int64)
        row_bit = (1 << o_qi).to(tl.int32)

        o_d = tl.arange(0, BD)
        m_d = o_d < D

        b_q = tl.load(
            q_ptr + q_tok_safe[:, None] * stride_qt + q_head[:, None] * stride_qh + o_d[None, :],
            mask=m_row[:, None] & m_d[None, :],
            other=0.0,
        )
        b_do = tl.load(
            do_ptr + q_tok_safe[:, None] * stride_dot + q_head[:, None] * stride_doh + o_d[None, :],
            mask=m_row[:, None] & m_d[None, :],
            other=0.0,
        )
        b_lse = tl.load(lse_ptr + q_tok_safe * stride_lt + q_head, mask=m_row, other=0.0)
        b_delta = tl.load(delta_ptr + q_tok_safe * stride_lt + q_head, mask=m_row, other=0.0)

        b_dq = tl.zeros([BROWS, BD], dtype=tl.float32)

        BN: tl.constexpr = BLOCKS_PER_TILE * R
        o_r = tl.arange(0, R)
        k_h_base = k_ptr + i_hkv * stride_kh
        v_h_base = v_ptr + i_hkv * stride_vh
        us_row = u_starts_ptr + i_g * stride_ug
        um_row = u_qmask_ptr + i_g * stride_ug
        my_len = tl.load(u_lens_ptr + i_g)

        for blk_off in range(0, my_len, BLOCKS_PER_TILE):
            o_b = blk_off + tl.arange(0, BLOCKS_PER_TILE)
            m_b = o_b < my_len
            b_starts = tl.load(us_row + o_b, mask=m_b, other=-1)
            b_qmask = tl.load(um_row + o_b, mask=m_b, other=0).to(tl.int32)

            kv_tok = tl.reshape(b_starts[:, None] + o_r[None, :], [BN])
            kv_valid = tl.reshape(
                tl.broadcast_to(b_starts[:, None] >= 0, [BLOCKS_PER_TILE, R]), [BN]
            )
            kv_qmask = tl.reshape(tl.broadcast_to(b_qmask[:, None], [BLOCKS_PER_TILE, R]), [BN])
            m_kv = kv_valid & (kv_tok < T_KV)
            kv_safe = tl.where(m_kv, kv_tok, 0).to(tl.int64)

            b_k = tl.load(
                k_h_base + kv_safe[:, None] * stride_kt + o_d[None, :],
                mask=m_kv[:, None] & m_d[None, :],
                other=0.0,
            )
            b_v = tl.load(
                v_h_base + kv_safe[:, None] * stride_vt + o_d[None, :],
                mask=m_kv[:, None] & m_d[None, :],
                other=0.0,
            )
            b_s = tl.dot(b_q, tl.trans(b_k)) * scale_log2
            m_pair = (
                m_row[:, None]
                & m_kv[None, :]
                & ((kv_qmask[None, :] & row_bit[:, None]) != 0)
                & (kv_tok[None, :] <= (q_tok[:, None] + Q_OFFSET))
            )
            b_p = tl.where(m_pair, tl.math.exp2(b_s - b_lse[:, None]), 0.0)
            b_dp = tl.dot(b_do, tl.trans(b_v))
            b_ds = b_p * (b_dp - b_delta[:, None])
            b_dq = tl.dot(b_ds.to(b_k.dtype), b_k, b_dq)

        b_dq *= scale
        tl.store(
            dq_ptr + q_tok_safe[:, None] * stride_dqt + q_head[:, None] * stride_dqh + o_d[None, :],
            b_dq.to(dq_ptr.dtype.element_ty),
            mask=m_row[:, None] & m_d[None, :],
        )

    @triton.jit(do_not_specialize=["num_blocks", "Q_OFFSET"])
    def _qsa_bwd_dkv_grouped_split_kernel(
        q_ptr: tl.tensor,
        k_ptr: tl.tensor,
        v_ptr: tl.tensor,
        do_ptr: tl.tensor,
        dk_part_ptr: tl.tensor,
        dv_part_ptr: tl.tensor,
        lse_ptr: tl.tensor,
        delta_ptr: tl.tensor,
        csr_qm_ptr: tl.tensor,
        csr_offsets_ptr: tl.tensor,
        gb_tok_start_ptr: tl.tensor,
        gb_tok_end_ptr: tl.tensor,
        scale: float,
        scale_log2: float,
        stride_qt: int,
        stride_qh: int,
        stride_kt: int,
        stride_kh: int,
        stride_vt: int,
        stride_vh: int,
        stride_dot: int,
        stride_doh: int,
        stride_lt: int,
        stride_dk_s: int,
        stride_dk_t: int,
        stride_dk_h: int,
        stride_dv_s: int,
        stride_dv_t: int,
        stride_dv_h: int,
        num_blocks: int,
        Q_OFFSET: int,
        G: tl.constexpr,
        R: tl.constexpr,
        KVG: tl.constexpr,
        BR: tl.constexpr,
        BQ: tl.constexpr,
        D: tl.constexpr,
        BD: tl.constexpr,
        NUM_SPLITS: tl.constexpr,
    ) -> None:
        i_sg = tl.program_id(0).to(tl.int64)
        i_split = tl.program_id(1).to(tl.int64)
        i_hkv = tl.program_id(2).to(tl.int64)

        q_start = tl.load(csr_offsets_ptr + i_sg).to(tl.int64)
        q_end = tl.load(csr_offsets_ptr + i_sg + 1).to(tl.int64)
        nq = q_end - q_start
        chunk_q = tl.cdiv(nq, NUM_SPLITS)
        my_q0 = q_start + i_split * chunk_q
        my_q1 = tl.minimum(my_q0 + chunk_q, q_end)

        o_r = tl.arange(0, BR)
        o_sub = o_r // R
        o_in = o_r - o_sub * R
        gb_idx = i_sg * KVG + o_sub
        m_gb = (o_r < KVG * R) & (gb_idx < num_blocks)
        sub_start = tl.load(gb_tok_start_ptr + gb_idx, mask=m_gb, other=0).to(tl.int64)
        sub_end = tl.load(gb_tok_end_ptr + gb_idx, mask=m_gb, other=0).to(tl.int64)
        kv_tok = sub_start + o_in
        m_kv = m_gb & (kv_tok < sub_end)
        sub_bit = (1 << o_sub).to(tl.int32)
        o_d = tl.arange(0, BD)
        m_d = o_d < D

        if my_q0 >= my_q1:
            if NUM_SPLITS == 1:
                kv_safe = tl.where(m_kv, kv_tok, 0)
                zeros = tl.zeros([BR, BD], dtype=dk_part_ptr.dtype.element_ty)
                tl.store(
                    dk_part_ptr
                    + i_split * stride_dk_s
                    + kv_safe[:, None] * stride_dk_t
                    + i_hkv * stride_dk_h
                    + o_d[None, :],
                    zeros,
                    mask=m_kv[:, None] & m_d[None, :],
                )
                tl.store(
                    dv_part_ptr
                    + i_split * stride_dv_s
                    + kv_safe[:, None] * stride_dv_t
                    + i_hkv * stride_dv_h
                    + o_d[None, :],
                    zeros,
                    mask=m_kv[:, None] & m_d[None, :],
                )
            return

        kv_safe = tl.where(m_kv, kv_tok, 0)
        b_k = tl.load(
            k_ptr + kv_safe[:, None] * stride_kt + i_hkv * stride_kh + o_d[None, :],
            mask=m_kv[:, None] & m_d[None, :],
            other=0.0,
        )
        b_v = tl.load(
            v_ptr + kv_safe[:, None] * stride_vt + i_hkv * stride_vh + o_d[None, :],
            mask=m_kv[:, None] & m_d[None, :],
            other=0.0,
        )

        b_dk = tl.zeros([BR, BD], dtype=tl.float32)
        b_dv = tl.zeros([BR, BD], dtype=tl.float32)

        q_head_base = i_hkv * G
        o_flat = tl.arange(0, BQ * G)
        o_qi = o_flat // G
        o_gh = q_head_base + (o_flat - o_qi * G)

        my_nq = my_q1 - my_q0
        for step in range(0, my_nq, BQ):
            q_pos = step + o_qi
            m_q = q_pos < my_nq
            qm_val = tl.load(csr_qm_ptr + my_q0 + q_pos, mask=m_q, other=0)
            q_idx = (qm_val >> 4).to(tl.int64)
            q_submask = (qm_val & 15).to(tl.int32)

            b_q = tl.load(
                q_ptr + q_idx[:, None] * stride_qt + o_gh[:, None] * stride_qh + o_d[None, :],
                mask=m_q[:, None] & m_d[None, :],
                other=0.0,
            )
            b_do = tl.load(
                do_ptr + q_idx[:, None] * stride_dot + o_gh[:, None] * stride_doh + o_d[None, :],
                mask=m_q[:, None] & m_d[None, :],
                other=0.0,
            )
            b_lse = tl.load(lse_ptr + q_idx * stride_lt + o_gh, mask=m_q, other=0.0)
            b_delta = tl.load(delta_ptr + q_idx * stride_lt + o_gh, mask=m_q, other=0.0)

            b_s = tl.dot(b_k, tl.trans(b_q)) * scale_log2
            m_pair = (
                m_kv[:, None]
                & m_q[None, :]
                & ((q_submask[None, :] & sub_bit[:, None]) != 0)
                & (kv_tok[:, None] <= (q_idx[None, :] + Q_OFFSET))
            )
            b_p = tl.where(m_pair, tl.math.exp2(b_s - b_lse[None, :]), 0.0)

            b_dv = tl.dot(b_p.to(b_do.dtype), b_do, b_dv)
            b_dp = tl.dot(b_v, tl.trans(b_do))
            b_ds = b_p * (b_dp - b_delta[None, :])
            b_dk = tl.dot(b_ds.to(b_q.dtype), b_q, b_dk)

        b_dk *= scale
        tl.store(
            dk_part_ptr
            + i_split * stride_dk_s
            + kv_safe[:, None] * stride_dk_t
            + i_hkv * stride_dk_h
            + o_d[None, :],
            b_dk.to(dk_part_ptr.dtype.element_ty),
            mask=m_kv[:, None] & m_d[None, :],
        )
        tl.store(
            dv_part_ptr
            + i_split * stride_dv_s
            + kv_safe[:, None] * stride_dv_t
            + i_hkv * stride_dv_h
            + o_d[None, :],
            b_dv.to(dv_part_ptr.dtype.element_ty),
            mask=m_kv[:, None] & m_d[None, :],
        )


def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def _dkv_bq(group_size: int) -> int:
    bq = max(1, min(4, 64 // group_size))
    while bq * group_size < 16:
        bq *= 2
    return bq


def _build_qgroup_union(
    block_starts: torch.Tensor,
    total_tokens_q: int,
    total_tokens_kv: int,
    num_blocks: int,
    qg: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Merges each group of `qg` consecutive queries' selected block starts into
    a compact deduplicated list with a per-block `qg`-bit query mask, using
    zero host syncs and strictly collision-free deterministic scatters."""
    assert total_tokens_kv < _MAX_PACKED_TOKENS, "token count must fit in packed int32 block keys"
    device = block_starts.device
    slots = int(block_starts.shape[1])
    sent = total_tokens_kv + 1
    if qg == 1:
        # Each query's selected blocks are strictly distinct, so `qg == 1` only
        # needs sorted ascending starts with `-1` pushed right; chunking keeps
        # peak workspace small at 1M tokens.
        max_u = min(slots, max(1, num_blocks))
        union_starts = torch.empty((total_tokens_q, max_u), dtype=torch.int32, device=device)
        union_qmask = torch.empty((total_tokens_q, max_u), dtype=torch.uint8, device=device)
        union_lens = torch.empty((total_tokens_q,), dtype=torch.int32, device=device)
        for lo in range(0, total_tokens_q, 65536):
            hi = min(lo + 65536, total_tokens_q)
            bs_c = block_starts[lo:hi]
            safe_c = torch.where(bs_c >= 0, bs_c, sent)
            sorted_c, _ = torch.sort(safe_c, dim=-1)
            trimmed = sorted_c[:, :max_u]
            valid_c = trimmed < sent
            union_starts[lo:hi].copy_(torch.where(valid_c, trimmed, -1))
            union_qmask[lo:hi].copy_(valid_c.to(torch.uint8))
            union_lens[lo:hi].copy_(valid_c.sum(dim=-1, dtype=torch.int32))
        return union_starts, union_qmask, union_lens

    n_qgroups = (total_tokens_q + qg - 1) // qg
    padded_t = n_qgroups * qg
    if padded_t > total_tokens_q:
        pad = torch.full((padded_t - total_tokens_q, slots), -1, dtype=torch.int32, device=device)
        bs_pad = torch.cat([block_starts, pad], dim=0)
    else:
        bs_pad = block_starts

    bs_3d = bs_pad.view(n_qgroups, qg, slots)
    bs_safe = torch.where(bs_3d >= 0, bs_3d, sent)
    qi = torch.arange(qg, dtype=torch.int32, device=device).view(1, qg, 1)
    width = qg * slots
    packed = ((bs_safe << 4) | qi).reshape(n_qgroups, width)
    sorted_packed, _ = torch.sort(packed, dim=-1)

    bs_sorted = sorted_packed >> 4
    qi_bit = (1 << (sorted_packed & 15)).to(torch.int32)
    valid = bs_sorted < sent
    is_head = valid.clone()
    if width > 1:
        is_head[:, 1:] = valid[:, 1:] & (bs_sorted[:, 1:] != bs_sorted[:, :-1])

    # Each query's selected blocks are strictly distinct, so any block start
    # appears at most `qg` times consecutively in `bs_sorted`.
    qmask = qi_bit.clone()
    for shift in range(1, qg):
        if shift < width:
            same = valid[:, shift:] & (bs_sorted[:, shift:] == bs_sorted[:, :-shift])
            qmask[:, :-shift] |= torch.where(same, qi_bit[:, shift:], 0)

    dest = torch.cumsum(is_head.to(torch.int32), dim=-1) - 1
    union_lens = is_head.sum(dim=-1, dtype=torch.int32)
    max_u = min(width, max(1, num_blocks))
    union_starts = torch.full((n_qgroups, max_u), -1, dtype=torch.int32, device=device)
    union_qmask = torch.zeros((n_qgroups, max_u), dtype=torch.uint8, device=device)
    if width > 0 and n_qgroups > 0:
        _qsa_scatter_heads_kernel[(n_qgroups, triton.cdiv(width, 256))](
            bs_sorted,
            qmask.to(torch.uint8),
            is_head,
            dest,
            union_starts,
            union_qmask,
            bs_sorted.stride(0),
            union_starts.stride(0),
            width,
            BLOCK=256,
            num_warps=4,
        )
    return union_starts, union_qmask, union_lens


def _build_kvgroup_csr(
    block_ids: torch.Tensor,
    total_tokens: int,
    num_blocks: int,
    kvg: int,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Builds a deterministic, zero-sync inverted CSR mapping each super-block
    of `kvg` consecutive KV blocks to its ascending `(q_idx << 4) | submask`
    entries."""
    assert total_tokens < _MAX_PACKED_TOKENS, "token count must fit in packed int32 CSR keys"
    device = block_ids.device
    slots = int(block_ids.shape[1])
    num_sg = (num_blocks + kvg - 1) // kvg
    sent_gb = num_sg * kvg
    gb_safe = torch.where(block_ids >= 0, block_ids, sent_gb)
    gb_sorted, _ = torch.sort(gb_safe, dim=-1)

    valid_gb = gb_sorted < sent_gb
    sg = torch.div(gb_sorted, kvg, rounding_mode="floor")
    sub = gb_sorted - sg * kvg
    sub_bit = (1 << sub).to(torch.int32)
    is_head = valid_gb.clone()
    if slots > 1:
        is_head[:, 1:] = valid_gb[:, 1:] & (sg[:, 1:] != sg[:, :-1])

    submask = sub_bit.clone()
    for shift in range(1, kvg):
        if shift < slots:
            same = valid_gb[:, shift:] & (sg[:, shift:] == sg[:, :-shift])
            submask[:, :-shift] |= torch.where(same, sub_bit[:, shift:], 0)

    sg_keys = torch.where(is_head, sg, num_sg).reshape(-1)
    q_rows = (
        torch.arange(total_tokens, dtype=torch.int32, device=device)
        .unsqueeze(1)
        .expand(total_tokens, slots)
    )
    q_and_mask = ((q_rows << 4) | submask).reshape(-1)
    sorted_sg, perm = torch.sort(sg_keys, stable=True)
    csr_qm = q_and_mask[perm]
    boundaries = torch.arange(num_sg + 1, dtype=sorted_sg.dtype, device=device)
    csr_offsets = torch.searchsorted(sorted_sg, boundaries)
    return csr_qm, csr_offsets, num_sg


class _QsaSparseAttnCtx(Protocol):
    saved_tensors: tuple[torch.Tensor, ...]
    compress_ratio: int
    scale: float
    qg: int
    q_offset: int

    def save_for_backward(self, *tensors: torch.Tensor) -> None: ...


class _AllGatherKvCtx(Protocol):
    group: torch.distributed.ProcessGroup


class _AllGatherKVFn(torch.autograd.Function):
    """Differentiable sequence-dim AllGather for `(k, v)` across a CP group
    (forward `all_gather_into_tensor`, backward `reduce_scatter_tensor`)."""

    @staticmethod
    def forward(
        ctx: object,
        k_local: torch.Tensor,
        v_local: torch.Tensor,
        group: torch.distributed.ProcessGroup,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        g_ctx = cast(_AllGatherKvCtx, ctx)
        g_ctx.group = group
        world = group.size()
        k_c = k_local.contiguous()
        v_c = v_local.contiguous()
        k_global = torch.empty(
            (world * int(k_c.shape[0]), *k_c.shape[1:]), dtype=k_c.dtype, device=k_c.device
        )
        v_global = torch.empty(
            (world * int(v_c.shape[0]), *v_c.shape[1:]), dtype=v_c.dtype, device=v_c.device
        )
        torch.distributed.all_gather_into_tensor(k_global, k_c, group=group)
        torch.distributed.all_gather_into_tensor(v_global, v_c, group=group)
        return k_global, v_global

    @staticmethod
    def backward(
        ctx: object,
        *grad_outputs: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, None]:
        g_ctx = cast(_AllGatherKvCtx, ctx)
        group = g_ctx.group
        world = group.size()
        dk_global = grad_outputs[0].contiguous()
        dv_global = grad_outputs[1].contiguous()
        local_len = int(dk_global.shape[0]) // world
        dk_local = torch.empty(
            (local_len, *dk_global.shape[1:]), dtype=dk_global.dtype, device=dk_global.device
        )
        dv_local = torch.empty(
            (local_len, *dv_global.shape[1:]), dtype=dv_global.dtype, device=dv_global.device
        )
        torch.distributed.reduce_scatter_tensor(dk_local, dk_global, group=group)
        torch.distributed.reduce_scatter_tensor(dv_local, dv_global, group=group)
        return dk_local, dv_local, None


class _QsaSparseAttentionFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: object,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        block_starts: torch.Tensor,
        block_ids: torch.Tensor,
        gb_tok_start: torch.Tensor,
        gb_tok_end: torch.Tensor,
        compress_ratio: int,
        scale: float,
        q_offset: int,
        kl0: bool,
    ) -> torch.Tensor:
        total_tokens_q, hq, head_dim = int(q.shape[0]), int(q.shape[1]), int(q.shape[2])
        total_tokens_kv, hkv = int(k.shape[0]), int(k.shape[1])
        num_blocks = int(gb_tok_start.shape[0])
        group = hq // hkv
        qg = 1 if kl0 else max(1, min(4, 32 // group))
        brows = max(16, triton.next_power_of_2(qg * group))
        bd = max(16, triton.next_power_of_2(head_dim))
        bpt = max(1, 32 // compress_ratio)

        union_starts, union_qmask, union_lens = _build_qgroup_union(
            block_starts, total_tokens_q, total_tokens_kv, num_blocks, qg
        )
        n_qgroups = int(union_lens.shape[0])

        if kl0:
            req_to_token = torch.arange(
                total_tokens_kv, dtype=torch.int32, device=q.device
            ).unsqueeze(0)
            row_req = torch.zeros(total_tokens_q, dtype=torch.int32, device=q.device)
            q_pos = torch.arange(total_tokens_q, dtype=torch.int32, device=q.device) + q_offset
            out, lse = kl0_qsa_fwd(
                q,
                k,
                v,
                req_to_token,
                row_req,
                q_pos,
                union_starts,
                union_lens,
                scale=scale,
                compress_ratio=compress_ratio,
            )
        else:
            out = torch.empty_like(q)
            lse = torch.empty((total_tokens_q, hq), dtype=torch.float32, device=q.device)
            _qsa_fwd_grouped_kernel[(n_qgroups, hkv)](
                q,
                k,
                v,
                out,
                lse,
                union_starts,
                union_qmask,
                union_lens,
                scale * _LOG2E,
                q.stride(0),
                q.stride(1),
                k.stride(0),
                k.stride(1),
                v.stride(0),
                v.stride(1),
                out.stride(0),
                out.stride(1),
                lse.stride(0),
                union_starts.stride(0),
                total_tokens_q,
                total_tokens_kv,
                q_offset,
                G=group,
                QG=qg,
                BROWS=brows,
                R=compress_ratio,
                BLOCKS_PER_TILE=bpt,
                D=head_dim,
                BD=bd,
                num_warps=4,
                num_stages=2,
            )
        grad_ctx = cast(_QsaSparseAttnCtx, ctx)
        grad_ctx.save_for_backward(
            q,
            k,
            v,
            out,
            lse,
            union_starts,
            union_qmask,
            union_lens,
            block_ids,
            gb_tok_start,
            gb_tok_end,
        )
        grad_ctx.compress_ratio = compress_ratio
        grad_ctx.scale = scale
        grad_ctx.qg = qg
        grad_ctx.q_offset = q_offset
        return out

    @staticmethod
    def backward(
        ctx: object,
        *grad_outputs: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
    ]:
        grad_ctx = cast(_QsaSparseAttnCtx, ctx)
        (
            q,
            k,
            v,
            out,
            lse,
            union_starts,
            union_qmask,
            union_lens,
            block_ids,
            gb_tok_start,
            gb_tok_end,
        ) = grad_ctx.saved_tensors
        do = grad_outputs[0].contiguous()
        total_tokens_q, hq, head_dim = int(q.shape[0]), int(q.shape[1]), int(q.shape[2])
        total_tokens_kv, hkv = int(k.shape[0]), int(k.shape[1])
        num_blocks = int(gb_tok_start.shape[0])
        group = hq // hkv
        qg = grad_ctx.qg
        q_offset = grad_ctx.q_offset
        brows = max(16, triton.next_power_of_2(qg * group))
        bd = max(16, triton.next_power_of_2(head_dim))
        r = grad_ctx.compress_ratio
        bpt = max(1, 32 // r)
        scale = grad_ctx.scale
        n_qgroups = int(union_lens.shape[0])

        delta = (out.float() * do.float()).sum(dim=-1)
        dq = torch.empty_like(q)
        _qsa_bwd_dq_grouped_kernel[(n_qgroups, hkv)](
            q,
            k,
            v,
            do,
            dq,
            lse,
            delta,
            union_starts,
            union_qmask,
            union_lens,
            scale,
            scale * _LOG2E,
            q.stride(0),
            q.stride(1),
            k.stride(0),
            k.stride(1),
            v.stride(0),
            v.stride(1),
            do.stride(0),
            do.stride(1),
            dq.stride(0),
            dq.stride(1),
            lse.stride(0),
            union_starts.stride(0),
            total_tokens_q,
            total_tokens_kv,
            q_offset,
            G=group,
            QG=qg,
            BROWS=brows,
            R=r,
            BLOCKS_PER_TILE=bpt,
            D=head_dim,
            BD=bd,
            num_warps=4,
            num_stages=2,
        )

        kvg = max(1, min(4, 16 // r))
        br = max(16, triton.next_power_of_2(kvg * r))
        csr_qm, csr_offsets, num_sg = _build_kvgroup_csr(block_ids, total_tokens_q, num_blocks, kvg)

        num_splits = _DKV_SPLITS if total_tokens_kv <= _MAX_SPLIT_TOKENS else 1
        if num_splits == 1:
            dk = torch.empty_like(k)
            dv = torch.empty_like(v)
            dk_part = dk.unsqueeze(0)
            dv_part = dv.unsqueeze(0)
        else:
            dk_part = torch.zeros(
                (num_splits, total_tokens_kv, hkv, head_dim), dtype=torch.float32, device=k.device
            )
            dv_part = torch.zeros(
                (num_splits, total_tokens_kv, hkv, head_dim), dtype=torch.float32, device=v.device
            )

        _qsa_bwd_dkv_grouped_split_kernel[(num_sg, num_splits, hkv)](
            q,
            k,
            v,
            do,
            dk_part,
            dv_part,
            lse,
            delta,
            csr_qm,
            csr_offsets,
            gb_tok_start,
            gb_tok_end,
            scale,
            scale * _LOG2E,
            q.stride(0),
            q.stride(1),
            k.stride(0),
            k.stride(1),
            v.stride(0),
            v.stride(1),
            do.stride(0),
            do.stride(1),
            lse.stride(0),
            dk_part.stride(0),
            dk_part.stride(1),
            dk_part.stride(2),
            dv_part.stride(0),
            dv_part.stride(1),
            dv_part.stride(2),
            num_blocks,
            q_offset,
            G=group,
            R=r,
            KVG=kvg,
            BR=br,
            BQ=_dkv_bq(group),
            D=head_dim,
            BD=bd,
            NUM_SPLITS=num_splits,
            num_warps=4,
            num_stages=2,
        )
        if num_splits > 1:
            dk = dk_part.sum(dim=0).to(k.dtype)
            dv = dv_part.sum(dim=0).to(v.dtype)
        return dq, dk, dv, None, None, None, None, None, None, None, None


def qsa_sparse_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    selection: QsaIndexedSelection,
    *,
    scale: float,
    kl0: bool = False,
) -> torch.Tensor:
    """Runs deterministic O(L * budget) grouped Triton block-sparse attention on
    flattened `[T_q, H, D]` queries and `[T_kv, H_kv, D]` keys/values."""
    return cast(
        torch.Tensor,
        _QsaSparseAttentionFn.apply(
            q.contiguous(),
            k.contiguous(),
            v.contiguous(),
            selection.block_starts,
            selection.block_ids,
            selection.gb_tok_start,
            selection.gb_tok_end,
            selection.compress_ratio,
            scale,
            selection.q_offset,
            kl0,
        ),
    )


def _select_qsa_blocks(
    q_flat: torch.Tensor,
    pooled: torch.Tensor,
    doc_starts_host: list[int],
    doc_lens_host: list[int],
    *,
    compress_ratio: int,
    block_topk: int,
    q_offset: int = 0,
    q_len: int | None = None,
    kl0: bool = False,
    need_block_ids: bool = True,
) -> QsaIndexedSelection:
    """Computes exact FP32 QSA top-k block indices and disjoint tail slots
    without materializing bitsets or issuing GPU-to-CPU syncs."""
    device = q_flat.device
    total_tokens_q, n_heads, head_dim = (
        int(q_flat.shape[0]),
        int(q_flat.shape[1]),
        int(q_flat.shape[2]),
    )
    total_tokens_kv = sum(doc_lens_host)
    max_complete_blocks = max((length // compress_ratio for length in doc_lens_host), default=0)
    k_slots = min(block_topk, max_complete_blocks)
    total_slots = k_slots + 1

    gb_starts_parts: list[torch.Tensor] = []
    gb_ends_parts: list[torch.Tensor] = []
    doc_gb_bases: list[int] = []
    cur_gb = 0
    for st, length in zip(doc_starts_host, doc_lens_host, strict=True):
        doc_gb_bases.append(cur_gb)
        n_gb = (length + compress_ratio - 1) // compress_ratio
        if n_gb > 0:
            starts = torch.arange(n_gb, dtype=torch.int32, device=device) * compress_ratio + st
            ends = (starts + compress_ratio).clamp_max(st + length)
            gb_starts_parts.append(starts)
            gb_ends_parts.append(ends)
        cur_gb += n_gb

    if gb_starts_parts:
        gb_tok_start = (
            gb_starts_parts[0] if len(gb_starts_parts) == 1 else torch.cat(gb_starts_parts, dim=0)
        )
        gb_tok_end = (
            gb_ends_parts[0] if len(gb_ends_parts) == 1 else torch.cat(gb_ends_parts, dim=0)
        )
    else:
        gb_tok_start = torch.empty(0, dtype=torch.int32, device=device)
        gb_tok_end = torch.empty(0, dtype=torch.int32, device=device)

    block_ids = (
        torch.full((total_tokens_q, total_slots), -1, dtype=torch.int32, device=device)
        if need_block_ids
        else torch.empty((0, 0), dtype=torch.int32, device=device)
    )
    block_starts = torch.full((total_tokens_q, total_slots), -1, dtype=torch.int32, device=device)

    inv_sqrt_d = 1.0 / math.sqrt(head_dim)
    for d_idx, (st, length, gb_base) in enumerate(
        zip(doc_starts_host, doc_lens_host, doc_gb_bases, strict=True)
    ):
        if length <= 0:
            continue
        if q_len is not None:
            assert len(doc_lens_host) == 1 and st == 0, (
                "CP QSA selection operates on a single global document"
            )
            q_st = 0
            q_en = q_len
            pos_d = torch.arange(q_offset, q_offset + q_len, dtype=torch.int32, device=device)
        else:
            q_st = st
            q_en = st + length
            pos_d = torch.arange(length, dtype=torch.int32, device=device)
        rows_d = q_en - q_st
        n_comp = length // compress_ratio

        if k_slots > 0 and n_comp > 0:
            blk_ids_1d = torch.arange(n_comp, device=device, dtype=torch.long)
            if n_comp <= block_topk:
                # Every visible complete block fits inside budget; skip GEMM + top-k.
                vis = torch.div(pos_d.long() + 1, compress_ratio, rounding_mode="floor").clamp_max(
                    n_comp
                )
                valid = blk_ids_1d.unsqueeze(0) < vis.unsqueeze(1)
                blk_i32 = blk_ids_1d.to(torch.int32).unsqueeze(0)
                if need_block_ids:
                    block_ids[q_st:q_en, :n_comp] = torch.where(valid, gb_base + blk_i32, -1)
                block_starts[q_st:q_en, :n_comp] = torch.where(
                    valid, st + blk_i32 * compress_ratio, -1
                )
            else:
                max_vis_doc = min(
                    n_comp,
                    ((q_offset + rows_d) if q_len is not None else length) // compress_ratio,
                )
                use_triton_scores = (
                    _HAVE_TRITON
                    and device.type == "cuda"
                    and q_flat.dtype in (torch.bfloat16, torch.float16)
                    and pooled.dtype is q_flat.dtype
                    and 1 <= n_heads <= 16
                    and 16 <= head_dim <= 256
                    and _is_power_of_two(head_dim)
                    and _is_power_of_two(compress_ratio)
                )
                if use_triton_scores and max_vis_doc > 0:
                    k_doc = pooled[d_idx, :max_vis_doc].contiguous()
                    chunk = max(64, min(512, _INDEXER_SCORE_BYTES // max(1, max_vis_doc * 4)))
                    # Flat 1-D workspace keeps every `(rows_chunk, max_vis)`
                    # view contiguous so PyTorch `topk` stays on its fast path.
                    score_buf = torch.empty(
                        min(chunk, rows_d) * max_vis_doc, dtype=torch.float32, device=device
                    )
                    q_base_off = q_offset if q_len is not None else 0
                    for start in range(0, rows_d, chunk):
                        end = min(start + chunk, rows_d)
                        rows_chunk = end - start
                        end_pos = q_base_off + end
                        max_vis = min(n_comp, end_pos // compress_ratio)
                        if max_vis <= 0:
                            continue
                        q_chunk = q_flat[q_st + start : q_st + end]
                        scores = score_buf[: rows_chunk * max_vis].view(rows_chunk, max_vis)
                        kl0_qsa_indexer_scores_prefill(
                            q_chunk,
                            k_doc[:max_vis],
                            compress_ratio=compress_ratio,
                            q_offset=q_base_off + start,
                            out=scores,
                        )
                        k_eff = min(k_slots, max_vis)
                        if kl0:
                            sel_i32 = topk_nonneg_tie_free(scores, k_eff)
                            keep = sel_i32 >= 0
                        else:
                            values, selected = scores.topk(k_eff, dim=-1, sorted=True)
                            keep = torch.isfinite(values)
                            sel_i32 = selected.to(torch.int32)
                        if need_block_ids:
                            block_ids[q_st + start : q_st + end, :k_eff] = torch.where(
                                keep, gb_base + sel_i32, -1
                            )
                        block_starts[q_st + start : q_st + end, :k_eff] = torch.where(
                            keep, st + sel_i32 * compress_ratio, -1
                        )
                    del score_buf
                else:
                    if kl0 and max_vis_doc > 0:
                        raise ValueError(
                            "kl0=true QSA indexer requires CUDA BF16/FP16 Triton score kernel"
                        )
                    keys_f32 = pooled[d_idx, :n_comp].float()
                    chunk = max(1, _WORKSPACE_BYTES // max(1, n_heads * max(1, max_vis_doc) * 4))
                    for start in range(0, rows_d, chunk):
                        end = min(start + chunk, rows_d)
                        end_pos = (q_offset + end) if q_len is not None else end
                        max_vis = min(n_comp, end_pos // compress_ratio)
                        if max_vis <= 0:
                            continue
                        q_chunk = q_flat[q_st + start : q_st + end].float()
                        scores = torch.matmul(q_chunk, keys_f32[:max_vis].T).relu_().sum(1)
                        scores *= inv_sqrt_d
                        vis_chunk = torch.div(
                            pos_d[start:end].long() + 1, compress_ratio, rounding_mode="floor"
                        ).clamp_max(max_vis)
                        valid = blk_ids_1d[:max_vis].unsqueeze(0) < vis_chunk.unsqueeze(1)
                        scores.masked_fill_(~valid, float("-inf"))
                        k_eff = min(k_slots, max_vis)
                        values, selected = scores.topk(k_eff, dim=-1)
                        keep = torch.isfinite(values)
                        sel_i32 = selected.to(torch.int32)
                        if need_block_ids:
                            block_ids[q_st + start : q_st + end, :k_eff] = torch.where(
                                keep, gb_base + sel_i32, -1
                            )
                        block_starts[q_st + start : q_st + end, :k_eff] = torch.where(
                            keep, st + sel_i32 * compress_ratio, -1
                        )

        has_tail = ((pos_d + 1) % compress_ratio) != 0
        tail_blk = torch.div(pos_d, compress_ratio, rounding_mode="floor")
        if need_block_ids:
            block_ids[q_st:q_en, k_slots] = torch.where(has_tail, gb_base + tail_blk, -1)
        block_starts[q_st:q_en, k_slots] = torch.where(has_tail, st + tail_blk * compress_ratio, -1)

    return QsaIndexedSelection(
        block_starts=block_starts,
        block_ids=block_ids,
        gb_tok_start=gb_tok_start,
        gb_tok_end=gb_tok_end,
        compress_ratio=compress_ratio,
        all_selected=False,
        q_offset=q_offset,
        total_kv_tokens=total_tokens_kv,
    )


def _select_qsa_blocks_cp_balanced(
    q_flat: torch.Tensor,
    global_pooled: torch.Tensor,
    cp: QsaCpSpec,
    *,
    compress_ratio: int,
    block_topk: int,
) -> QsaIndexedSelection:
    """Balances quadratic causal block selection across CP ranks by pairing
    `(r, W - 1 - r)` and offloading the exact closed-form prefix of `hi`'s
    queries onto `lo`, which already holds `global_pooled`."""
    pooled_3d = global_pooled.unsqueeze(0)
    n_comp = cp.global_len // compress_ratio
    partner = cp.world_size - 1 - cp.rank
    borrow = 0
    if cp.world_size >= 2 and cp.world_size % 2 == 0 and n_comp > block_topk:
        # Check the innermost pair `(W/2 - 1, W/2)`, which has the smallest
        # borrow; only enter P2P when every rank participates so no rank skips
        # ahead to the next layer's `all_gather_into_tensor` on `cp.group`.
        mid_hi = cp.world_size // 2
        mid_off = mid_hi * cp.local_len
        mid_raw = math.isqrt(mid_off * mid_off + cp.local_len * cp.local_len) - mid_off
        min_borrow = (mid_raw // compress_ratio) * compress_ratio
        if 0 < min_borrow < cp.local_len:
            lo, hi = (cp.rank, partner) if cp.rank < partner else (partner, cp.rank)
            hi_off = hi * cp.local_len
            two_delta = (hi - lo) * cp.local_len * cp.local_len
            raw_borrow = math.isqrt(hi_off * hi_off + two_delta) - hi_off
            borrow = (raw_borrow // compress_ratio) * compress_ratio

    if not (0 < borrow < cp.local_len):
        return _select_qsa_blocks(
            q_flat,
            pooled_3d,
            [0],
            [cp.global_len],
            compress_ratio=compress_ratio,
            block_topk=block_topk,
            q_offset=cp.q_offset,
            q_len=cp.local_len,
        )

    peer_global = torch.distributed.get_global_rank(cp.group, partner)
    device = q_flat.device
    if cp.rank > partner:
        q_send = q_flat[:borrow].contiguous()
        for req in torch.distributed.batch_isend_irecv(
            [torch.distributed.P2POp(torch.distributed.isend, q_send, peer_global, group=cp.group)]
        ):
            req.wait()
        del q_send
        suffix_sel = _select_qsa_blocks(
            q_flat[borrow:].contiguous(),
            pooled_3d,
            [0],
            [cp.global_len],
            compress_ratio=compress_ratio,
            block_topk=block_topk,
            q_offset=cp.q_offset + borrow,
            q_len=cp.local_len - borrow,
        )
        prefix_ids = torch.empty((borrow, block_topk + 1), dtype=torch.int32, device=device)
        for req in torch.distributed.batch_isend_irecv(
            [
                torch.distributed.P2POp(
                    torch.distributed.irecv, prefix_ids, peer_global, group=cp.group
                )
            ]
        ):
            req.wait()
        gb_tok_start = suffix_sel.gb_tok_start
        gb_tok_end = suffix_sel.gb_tok_end
        suffix_ids = suffix_sel.block_ids
        del suffix_sel
        block_ids = torch.cat([prefix_ids, suffix_ids], dim=0)
        del prefix_ids, suffix_ids
        block_starts = torch.where(block_ids >= 0, block_ids * compress_ratio, -1)
        return QsaIndexedSelection(
            block_starts=block_starts,
            block_ids=block_ids,
            gb_tok_start=gb_tok_start,
            gb_tok_end=gb_tok_end,
            compress_ratio=compress_ratio,
            all_selected=False,
            q_offset=cp.q_offset,
            total_kv_tokens=cp.global_len,
        )

    q_remote = torch.empty(
        (borrow, int(q_flat.shape[1]), int(q_flat.shape[2])),
        dtype=q_flat.dtype,
        device=device,
    )
    for req in torch.distributed.batch_isend_irecv(
        [torch.distributed.P2POp(torch.distributed.irecv, q_remote, peer_global, group=cp.group)]
    ):
        req.wait()
    local_sel = _select_qsa_blocks(
        q_flat,
        pooled_3d,
        [0],
        [cp.global_len],
        compress_ratio=compress_ratio,
        block_topk=block_topk,
        q_offset=cp.q_offset,
        q_len=cp.local_len,
    )
    remote_sel = _select_qsa_blocks(
        q_remote,
        pooled_3d,
        [0],
        [cp.global_len],
        compress_ratio=compress_ratio,
        block_topk=block_topk,
        q_offset=partner * cp.local_len,
        q_len=borrow,
    )
    del q_remote
    remote_ids = remote_sel.block_ids.contiguous()
    for req in torch.distributed.batch_isend_irecv(
        [torch.distributed.P2POp(torch.distributed.isend, remote_ids, peer_global, group=cp.group)]
    ):
        req.wait()
    return local_sel


def _make_fast_indexer_forward(
    indexer: _QsaIndexerProto,
    core_attn: _QsaCoreAttentionProto,
    orig_forward: Callable[..., object],
    cp_holder: QsaCpHolder,
    layer_slot: int,
    *,
    kl0: bool = False,
) -> Callable[..., object]:
    from megatron.bridge.models.qwen_vl.modelling_qwen3_vl.rope import (
        apply_rotary_pos_emb_absolute as _apply_rope_abs,
    )
    from megatron.core.models.common.embeddings.rope_utils import (
        apply_rotary_pos_emb as _apply_rope,
    )

    apply_rotary_pos_emb_absolute = cast(Callable[..., torch.Tensor], _apply_rope_abs)
    apply_rotary_pos_emb = cast(Callable[..., torch.Tensor], _apply_rope)

    def _forward(
        _self: object,
        hidden_states: torch.Tensor,
        rotary_pos_emb: torch.Tensor | tuple[torch.Tensor, ...] | None,
        packed_seq_params: object = None,
    ) -> object:
        if (
            rotary_pos_emb is None
            or indexer.config.sequence_parallel
            or core_attn.sparse_backend == "dense_masked"
        ):
            if kl0:
                raise RuntimeError(
                    "KL0 QSA requires non-SP rotary_pos_emb and sparse_backend!='dense_masked', "
                    f"got rotary={rotary_pos_emb is not None}, "
                    f"sp={indexer.config.sequence_parallel}, "
                    f"sparse_backend={core_attn.sparse_backend!r}"
                )
            return orig_forward(hidden_states, rotary_pos_emb, packed_seq_params)
        rope = rotary_pos_emb[0] if isinstance(rotary_pos_emb, tuple) else rotary_pos_emb
        is_thd = (
            packed_seq_params is not None
            and getattr(packed_seq_params, "qkv_format", None) == "thd"
        )
        s, b, _ = (
            int(hidden_states.shape[0]),
            int(hidden_states.shape[1]),
            int(hidden_states.shape[2]),
        )
        device = hidden_states.device
        r = indexer.compress_ratio
        cp = cp_holder.active

        if cp is not None:
            if cp_holder.cache_enabled and torch.is_grad_enabled():
                cached = cp_holder.pop_cached_selection(layer_slot, device)
                if cached is not None:
                    return cached
            assert not is_thd and b == 1 and s == cp.local_len, (
                f"CP QSA indexer expects single contiguous slice [local_len={cp.local_len}, 1, H], "
                f"got ({s}, {b}) thd={is_thd}"
            )
            assert cp.local_len % r == 0, (
                f"CP local_len ({cp.local_len}) must be divisible by compress_ratio ({r})"
            )
            assert indexer.config.qwen4_mrope, (
                "CP QSA indexer requires qwen4_mrope so rank > 0 uses offset position_ids"
            )
            local_comp = cp.local_len // r
            with torch.no_grad():
                qk, _ = indexer.index_qk_proj(hidden_states)
                q, raw_keys = torch.split(
                    qk,
                    [indexer.n_heads * indexer.head_dim, indexer.kv_heads * indexer.head_dim],
                    dim=-1,
                )
                q = indexer.q_layernorm(
                    q.reshape(s, 1, indexer.n_heads, indexer.head_dim).reshape(-1, indexer.head_dim)
                ).view(s, 1, indexer.n_heads, indexer.head_dim)
                q = apply_rotary_pos_emb_absolute(q, rope, indexer.config)
                q_flat = q.squeeze(1).contiguous()
                keys_flat = raw_keys.squeeze(1)

                local_pooled = (
                    keys_flat.view(local_comp, r, indexer.head_dim)
                    .float()
                    .mean(dim=1)
                    .to(keys_flat.dtype)
                )
                local_pooled = indexer.k_layernorm(local_pooled)
                local_block_pos = torch.arange(local_comp, device=device, dtype=torch.long) * r
                token_freqs = rope.squeeze(2).transpose(0, 1).reshape(s, -1)
                block_freqs = token_freqs[local_block_pos].unsqueeze(1).unsqueeze(1)
                local_pooled = indexer._rope_at_positions(
                    local_pooled, block_freqs, torch.arange(local_comp, device=device)
                )
                local_pooled = local_pooled.contiguous()
                global_pooled = torch.empty(
                    (cp.world_size * local_comp, indexer.head_dim),
                    dtype=local_pooled.dtype,
                    device=device,
                )
                torch.distributed.all_gather_into_tensor(
                    global_pooled, local_pooled, group=cp.group
                )
                sel = _select_qsa_blocks_cp_balanced(
                    q_flat,
                    global_pooled,
                    cp,
                    compress_ratio=r,
                    block_topk=indexer.block_topk,
                )
            if cp_holder.cache_enabled and not torch.is_grad_enabled():
                cp_holder.store_cached_selection(layer_slot, sel)
            return sel

        if is_thd:
            assert b == 1, "THD packing flattens the batch into a single row"
            packed = cast(_PackedSeqParamsProto, packed_seq_params)
            cu_padded = packed.cu_seqlens_q_padded
            cu_q = packed.cu_seqlens_q
            cu_gpu = cu_padded if cu_padded is not None else cu_q
            cu_cpu = getattr(packed_seq_params, "cu_seqlens_q_cpu", None)
            if cu_padded is None and isinstance(cu_cpu, torch.Tensor):
                offsets_host = [int(x) for x in cu_cpu.tolist()]
            else:
                offsets_host = [int(x) for x in cu_gpu.tolist()]
            doc_starts_host = offsets_host[:-1]
            doc_lens_host = [
                offsets_host[i + 1] - offsets_host[i] for i in range(len(doc_starts_host))
            ]
            doc_starts_gpu = cu_gpu[:-1].to(device=device, dtype=torch.long)
            total_tokens = s
        else:
            packed = None
            doc_starts_host = [i * s for i in range(b)]
            doc_lens_host = [s] * b
            doc_starts_gpu = torch.arange(b, device=device, dtype=torch.long) * s
            total_tokens = b * s

        n_docs = len(doc_lens_host)
        max_doc_len = max(doc_lens_host, default=0)
        max_complete_blocks = max_doc_len // r
        if (
            not kl0
            and max_complete_blocks <= indexer.block_topk
            and not indexer.config.qsa_force_sparse
        ):
            empty = torch.empty(0, dtype=torch.int32, device=device)
            return QsaIndexedSelection(empty, empty, empty, empty, r, all_selected=True)

        outer_grad = torch.is_grad_enabled()
        with torch.no_grad():
            qk, _ = indexer.index_qk_proj(hidden_states)
            q, raw_keys = torch.split(
                qk,
                [indexer.n_heads * indexer.head_dim, indexer.kv_heads * indexer.head_dim],
                dim=-1,
            )
            q = indexer.q_layernorm(
                q.reshape(s, b, indexer.n_heads, indexer.head_dim).reshape(-1, indexer.head_dim)
            ).view(s, b, indexer.n_heads, indexer.head_dim)
            if indexer.config.qwen4_mrope:
                if packed is not None:
                    q = apply_rotary_pos_emb_absolute(
                        q.squeeze(1), rope, indexer.config, cu_seqlens=packed.cu_seqlens_q
                    ).unsqueeze(1)
                else:
                    q = apply_rotary_pos_emb_absolute(q, rope, indexer.config)
            elif packed is not None:
                cp_group = getattr(indexer.pg_collection, "cp", None)
                q = apply_rotary_pos_emb(
                    q.squeeze(1),
                    rope,
                    config=indexer.config,
                    cu_seqlens=packed.cu_seqlens_q,
                    cp_group=cp_group,
                    max_seqlen=packed.max_seqlen_q or max_doc_len,
                ).unsqueeze(1)
            else:
                cp_group = getattr(indexer.pg_collection, "cp", None)
                q = apply_rotary_pos_emb(q, rope, config=indexer.config, cp_group=cp_group)

            q_flat = q.transpose(0, 1).reshape(total_tokens, indexer.n_heads, indexer.head_dim)
            keys_flat = raw_keys.transpose(0, 1).reshape(total_tokens, indexer.head_dim)

            if n_docs == 1 and max_complete_blocks > 0:
                n_comp = doc_lens_host[0] // r
                pooled = (
                    keys_flat[: n_comp * r]
                    .view(n_comp, r, indexer.head_dim)
                    .float()
                    .mean(dim=1)
                    .to(keys_flat.dtype)
                    .unsqueeze(0)
                )
            else:
                pooled = torch.zeros(
                    (n_docs, max_complete_blocks, indexer.head_dim),
                    dtype=keys_flat.dtype,
                    device=device,
                )
                for d_idx, (st, length) in enumerate(
                    zip(doc_starts_host, doc_lens_host, strict=True)
                ):
                    n_comp = length // r
                    if n_comp > 0:
                        pooled[d_idx, :n_comp] = (
                            keys_flat[st : st + n_comp * r]
                            .view(n_comp, r, indexer.head_dim)
                            .float()
                            .mean(dim=1)
                            .to(keys_flat.dtype)
                        )

            if max_complete_blocks > 0:
                pooled = indexer.k_layernorm(pooled.reshape(-1, indexer.head_dim))
                block_positions = (
                    (torch.arange(max_complete_blocks, device=device, dtype=torch.long) * r)
                    .unsqueeze(0)
                    .expand(n_docs, -1)
                )
                if indexer.config.qwen4_mrope:
                    rope_full = (
                        rope.expand(-1, b, *([-1] * (rope.ndim - 2)))
                        if rope.ndim >= 2 and int(rope.shape[1]) == 1 and b > 1
                        else rope
                    )
                    token_freqs = rope_full.squeeze(2).transpose(0, 1).reshape(total_tokens, -1)
                    block_indices = (doc_starts_gpu[:, None] + block_positions).clamp_max(
                        total_tokens - 1
                    )
                    block_freqs = token_freqs[block_indices.reshape(-1)].unsqueeze(1).unsqueeze(1)
                    pooled = indexer._rope_at_positions(
                        pooled, block_freqs, torch.arange(pooled.shape[0], device=device)
                    )
                else:
                    pooled = indexer._rope_at_positions(pooled, rope, block_positions.reshape(-1))
                pooled = pooled.view(n_docs, max_complete_blocks, indexer.head_dim)

            return _select_qsa_blocks(
                q_flat,
                pooled,
                doc_starts_host,
                doc_lens_host,
                compress_ratio=r,
                block_topk=indexer.block_topk,
                kl0=kl0,
                need_block_ids=outer_grad,
            )

    return _forward


def _make_fast_core_attention_forward(
    core_attn: _QsaCoreAttentionProto,
    orig_forward: Callable[..., torch.Tensor],
    cp_holder: QsaCpHolder,
    *,
    kl0: bool = False,
) -> Callable[..., torch.Tensor]:
    def _forward(
        _self: object,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attention_mask: torch.Tensor | None,
        attn_mask_type: object = None,
        attention_bias: torch.Tensor | None = None,
        packed_seq_params: object = None,
    ) -> torch.Tensor:
        selection = core_attn._selection
        if (
            not isinstance(selection, QsaIndexedSelection)
            or core_attn.sparse_backend == "dense_masked"
        ):
            if kl0:
                raise RuntimeError(
                    "KL0 QSA core attention requires QsaIndexedSelection and "
                    f"sparse_backend!='dense_masked', got selection={type(selection).__name__}, "
                    f"sparse_backend={core_attn.sparse_backend!r}"
                )
            return orig_forward(
                query,
                key,
                value,
                attention_mask,
                attn_mask_type=attn_mask_type,
                attention_bias=attention_bias,
                packed_seq_params=packed_seq_params,
            )
        try:
            cp = cp_holder.active
            if (
                not kl0
                and selection.all_selected
                and cp is None
                and not core_attn.config.qsa_force_sparse
            ):
                return core_attn.dense_core_attention(
                    query,
                    key,
                    value,
                    attention_mask,
                    attn_mask_type=attn_mask_type,
                    attention_bias=attention_bias,
                    packed_seq_params=packed_seq_params,
                )
            assert attention_bias is None, "QSA does not support attention bias"
            is_thd = (
                packed_seq_params is not None
                and getattr(packed_seq_params, "qkv_format", None) == "thd"
            )
            if is_thd:
                assert cp is None, "CP QSA does not run on packed THD inputs"
                total_tokens, hq, head_dim = (
                    int(query.shape[0]),
                    int(query.shape[1]),
                    int(query.shape[2]),
                )
                out = qsa_sparse_attention(
                    query.contiguous(),
                    key.contiguous(),
                    value.contiguous(),
                    selection,
                    scale=core_attn.softmax_scale,
                    kl0=kl0,
                )
                return out.reshape(total_tokens, hq * head_dim)

            s, b, hq, head_dim = (
                int(query.shape[0]),
                int(query.shape[1]),
                int(query.shape[2]),
                int(query.shape[3]),
            )
            hkv = int(key.shape[2])
            q_flat = query.transpose(0, 1).reshape(b * s, hq, head_dim).contiguous()
            k_flat = key.transpose(0, 1).reshape(b * s, hkv, head_dim).contiguous()
            v_flat = value.transpose(0, 1).reshape(b * s, hkv, head_dim).contiguous()
            if cp is not None:
                k_flat, v_flat = cast(
                    tuple[torch.Tensor, torch.Tensor],
                    _AllGatherKVFn.apply(k_flat, v_flat, cp.group),
                )
            out = qsa_sparse_attention(
                q_flat,
                k_flat,
                v_flat,
                selection,
                scale=core_attn.softmax_scale,
                kl0=kl0,
            )
            return out.view(b, s, hq * head_dim).transpose(0, 1).contiguous()
        finally:
            core_attn._selection = None

    return _forward


def _make_can_skip_indexer(
    orig_can_skip: Callable[[torch.Tensor], bool],
    cp_holder: QsaCpHolder,
    *,
    kl0: bool = False,
) -> Callable[[object, torch.Tensor], bool]:
    def _can_skip(_self: object, hidden_states: torch.Tensor) -> bool:
        if kl0 or cp_holder.active is not None:
            return False
        return orig_can_skip(hidden_states)

    return _can_skip


def install_qsa_fast_path(
    chunks: Sequence[torch.nn.Module],
    device: torch.device,
    *,
    kl0: bool = False,
) -> QsaCpHolder | None:
    """Replaces `QSAIndexer` and `QSACoreAttention` forward passes on Qwen4
    sparse-attention layers with sync-free block selection and deterministic
    O(L * budget) grouped Triton block-sparse attention, returning a shared
    `QsaCpHolder` when any QSA layers were patched."""
    if device.type != "cuda" or not _HAVE_TRITON:
        return None
    try:
        from megatron.bridge.models.qwen.modeling_qwen4_exp.qsa import (
            QSACoreAttention,
            QSAIndexer,
            QwenSparseSelfAttention,
        )
    except ImportError:
        return None

    cp_holder = QsaCpHolder()
    patched_ids: list[int] = []
    for chunk in chunks:
        for module in chunk.modules():
            if not isinstance(module, QwenSparseSelfAttention):
                continue
            qsa_mod = cast(_QsaSelfAttentionProto, module)
            indexer = qsa_mod.indexer
            core_attn = qsa_mod.core_attention
            if not (isinstance(indexer, QSAIndexer) and isinstance(core_attn, QSACoreAttention)):
                if kl0:
                    raise ValueError(
                        "kl0=true requires QSAIndexer and QSACoreAttention on every QSA layer"
                    )
                continue
            if not _is_power_of_two(indexer.compress_ratio):
                if kl0:
                    raise ValueError(
                        f"kl0=true QSA requires power-of-two compress_ratio, "
                        f"got {indexer.compress_ratio}"
                    )
                continue
            if indexer.kv_heads != 1:
                if kl0:
                    raise ValueError(
                        f"kl0=true QSA requires indexer kv_heads=1, got {indexer.kv_heads}"
                    )
                continue
            if kl0 and not (
                1 <= indexer.n_heads <= 16
                and 16 <= indexer.head_dim <= 256
                and _is_power_of_two(indexer.head_dim)
            ):
                raise ValueError(
                    f"kl0=true QSA requires indexer n_heads in [1, 16] and power-of-two "
                    f"head_dim in [16, 256], got n_heads={indexer.n_heads}, "
                    f"head_dim={indexer.head_dim}"
                )
            if bool(getattr(qsa_mod.config, "sequence_parallel", False)):
                if kl0:
                    raise ValueError("kl0=true QSA does not support sequence_parallel=True")
                continue
            kv_channels = getattr(qsa_mod.config, "kv_channels", None)
            num_q = getattr(qsa_mod.config, "num_attention_heads", None)
            num_kv = getattr(qsa_mod.config, "num_query_groups", None)
            if not (
                isinstance(kv_channels, int)
                and 16 <= kv_channels <= 256
                and isinstance(num_q, int)
                and isinstance(num_kv, int)
                and num_kv > 0
                and num_q % num_kv == 0
                and _is_power_of_two(num_q // num_kv)
            ):
                if kl0:
                    raise ValueError(
                        f"kl0=true QSA requires head_dim in [16, 256] and power-of-two GQA group "
                        f"size, got kv_channels={kv_channels}, num_q={num_q}, num_kv={num_kv}"
                    )
                continue

            indexer.forward = types.MethodType(
                _make_fast_indexer_forward(
                    indexer, core_attn, indexer.forward, cp_holder, len(patched_ids), kl0=kl0
                ),
                indexer,
            )
            core_attn.forward = types.MethodType(
                _make_fast_core_attention_forward(core_attn, core_attn.forward, cp_holder, kl0=kl0),
                core_attn,
            )
            orig_skip = getattr(module, "_can_skip_indexer", None)
            if callable(orig_skip):
                module._can_skip_indexer = types.MethodType(
                    _make_can_skip_indexer(
                        cast(Callable[[torch.Tensor], bool], orig_skip), cp_holder, kl0=kl0
                    ),
                    module,
                )
            elif kl0:
                raise RuntimeError(
                    f"kl0=true QSA expected callable _can_skip_indexer on {type(module).__name__}"
                )
            patched_ids.append(id(module))

    if patched_ids:
        cp_holder.patched_modules = frozenset(patched_ids)
        _LOG.info(
            "installed Triton QSA sparse-attention fast path on %d layer(s)", len(patched_ids)
        )
        return cp_holder
    return None
