"""Shared fixed-tile (`64x128x64`) batch-invariant Triton grouped GEMM for KL0 MoE.

Both Megatron (`metrl.engines.megatron.kl0_moe`) and SGLang
(`metrl.engines.sglang.kl0.moe`) execute this exact kernel so forward BF16-in /
FP32-accum / BF16-out results match bit for bit across token counts, expert
occupancies, and arbitrary LoRA ranks.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

try:
    import triton
    import triton.language as tl

    _HAVE_TRITON = True
except ImportError:
    _HAVE_TRITON = False

KL0_MOE_BLOCK_M = 64
KL0_MOE_BLOCK_N = 128
KL0_MOE_BLOCK_K = 64


@dataclass(frozen=True, slots=True)
class TileTable:
    """Fixed-tile grouped-GEMM schedule built on GPU without host sync."""

    sorted_ids: torch.Tensor
    tile_group: torch.Tensor
    total_blocks: torch.Tensor
    max_m_blocks: int


if _HAVE_TRITON:

    @triton.jit
    def _fill_tile_table_from_order_kernel(
        base_offs_ptr: tl.tensor,
        block_offs_ptr: tl.tensor,
        order_ptr: tl.tensor,
        sorted_ids_ptr: tl.tensor,
        tile_group_ptr: tl.tensor,
        BLOCK_M: tl.constexpr,
    ) -> None:
        gid = tl.program_id(0)
        start = tl.load(base_offs_ptr + gid).to(tl.int64)
        end = tl.load(base_offs_ptr + gid + 1).to(tl.int64)
        count = end - start
        blk_start = tl.load(block_offs_ptr + gid).to(tl.int64)
        blk_end = tl.load(block_offs_ptr + gid + 1).to(tl.int64)
        num_blks = blk_end - blk_start
        offs_m = tl.arange(0, BLOCK_M).to(tl.int64)
        for b in range(0, num_blks):
            tile_idx = blk_start + b
            tl.store(tile_group_ptr + tile_idx, gid)
            local_idx = b * BLOCK_M + offs_m
            valid = local_idx < count
            row_id = tl.load(order_ptr + start + local_idx, mask=valid, other=-1)
            tl.store(sorted_ids_ptr + tile_idx * BLOCK_M + offs_m, row_id)

    @triton.jit
    def _fill_tile_table_from_ranges_kernel(
        base_offs_ptr: tl.tensor,
        block_offs_ptr: tl.tensor,
        sorted_ids_ptr: tl.tensor,
        tile_group_ptr: tl.tensor,
        BLOCK_M: tl.constexpr,
    ) -> None:
        gid = tl.program_id(0)
        start = tl.load(base_offs_ptr + gid).to(tl.int64)
        end = tl.load(base_offs_ptr + gid + 1).to(tl.int64)
        blk_start = tl.load(block_offs_ptr + gid).to(tl.int64)
        blk_end = tl.load(block_offs_ptr + gid + 1).to(tl.int64)
        num_blks = blk_end - blk_start
        offs_m = tl.arange(0, BLOCK_M).to(tl.int64)
        for b in range(0, num_blks):
            tile_idx = blk_start + b
            tok = start + offs_m + b * BLOCK_M
            row_id = tl.where(tok < end, tok.to(tl.int32), -1)
            tl.store(sorted_ids_ptr + tile_idx * BLOCK_M + offs_m, row_id)
            tl.store(tile_group_ptr + tile_idx, gid)

    @triton.jit
    def _bi_grouped_gemm_kernel(
        x_ptr: tl.tensor,
        w_ptr: tl.tensor,
        out_ptr: tl.tensor,
        sorted_ids_ptr: tl.tensor,
        tile_group_ptr: tl.tensor,
        total_blocks_ptr: tl.tensor,
        group_k_ptr: tl.tensor | None,
        N: int,
        K: int,
        stride_xm: int,
        stride_xk: int,
        stride_wl: int,
        stride_we: int,
        stride_wn: int,
        stride_wk: int,
        stride_om: int,
        stride_on: int,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        IN_DIV: tl.constexpr,
        ADD_TO_OUT: tl.constexpr,
        HAS_LORA_DIM: tl.constexpr,
        HAS_GROUP_K: tl.constexpr,
        EXPERTS_PER_LORA: tl.constexpr,
        X_CONTIG_K: tl.constexpr,
        W_CONTIG_K: tl.constexpr,
        OUT_CONTIG_N: tl.constexpr,
    ) -> None:
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        total_blocks = tl.load(total_blocks_ptr)
        if pid_m >= total_blocks:
            return

        pid_m_i64 = pid_m.to(tl.int64)
        gid = tl.load(tile_group_ptr + pid_m_i64)
        offs_m = tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask = offs_n < N
        offs_n_i64 = offs_n.to(tl.int64)

        row_ids = tl.load(sorted_ids_ptr + pid_m_i64 * BLOCK_M + offs_m.to(tl.int64))
        m_mask = row_ids >= 0
        safe_rows = tl.where(m_mask, row_ids, 0).to(tl.int64)
        x_rows = safe_rows // IN_DIV if IN_DIV > 1 else safe_rows

        if HAS_LORA_DIM:
            lid = gid // EXPERTS_PER_LORA
            eid = gid % EXPERTS_PER_LORA
            w_base = w_ptr + lid.to(tl.int64) * stride_wl + eid.to(tl.int64) * stride_we
            k_idx = lid
        else:
            w_base = w_ptr + gid.to(tl.int64) * stride_we
            k_idx = gid

        k_lim = tl.load(group_k_ptr + k_idx.to(tl.int64)) if HAS_GROUP_K else K

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k_start in range(0, k_lim, BLOCK_K):
            offs_k = k_start + tl.arange(0, BLOCK_K)
            k_mask = offs_k < k_lim
            if X_CONTIG_K:
                a_ptrs = x_ptr + x_rows[:, None] * stride_xm + offs_k[None, :]
            else:
                a_ptrs = (
                    x_ptr + x_rows[:, None] * stride_xm + offs_k.to(tl.int64)[None, :] * stride_xk
                )
            a = tl.load(
                a_ptrs,
                mask=m_mask[:, None] & k_mask[None, :],
                other=0.0,
            )
            if W_CONTIG_K:
                b_nk = tl.load(
                    w_base + offs_n_i64[:, None] * stride_wn + offs_k[None, :],
                    mask=n_mask[:, None] & k_mask[None, :],
                    other=0.0,
                )
                b = tl.trans(b_nk)
            else:
                b = tl.load(
                    w_base
                    + offs_n_i64[None, :] * stride_wn
                    + offs_k.to(tl.int64)[:, None] * stride_wk,
                    mask=k_mask[:, None] & n_mask[None, :],
                    other=0.0,
                )
            acc = tl.dot(a, b, acc=acc)

        out_val = acc.to(out_ptr.dtype.element_ty)
        if OUT_CONTIG_N:
            out_ptrs = out_ptr + safe_rows[:, None] * stride_om + offs_n[None, :]
        else:
            out_ptrs = out_ptr + safe_rows[:, None] * stride_om + offs_n_i64[None, :] * stride_on
        out_mask = m_mask[:, None] & n_mask[None, :]
        if ADD_TO_OUT:
            prev = tl.load(out_ptrs, mask=out_mask, other=0.0)
            out_val = prev + out_val
        tl.store(out_ptrs, out_val, mask=out_mask)


def build_tiles_from_group_ids(group_ids: torch.Tensor, num_groups: int) -> TileTable:
    """Partitions arbitrary per-row `group_ids` into `BLOCK_M=64` tiles without CPU sync."""
    if not _HAVE_TRITON:
        raise RuntimeError("build_tiles_from_group_ids requires Triton")
    flat_ids = group_ids.reshape(-1)
    num_rows = int(flat_ids.numel())
    device = flat_ids.device
    max_m_blocks = min(num_rows, num_groups) + (num_rows // KL0_MOE_BLOCK_M)
    if max_m_blocks == 0 or num_groups <= 0:
        return TileTable(
            sorted_ids=torch.empty((0,), dtype=torch.int32, device=device),
            tile_group=torch.empty((0,), dtype=torch.int32, device=device),
            total_blocks=torch.zeros((1,), dtype=torch.int32, device=device),
            max_m_blocks=0,
        )

    keys = torch.where(
        (flat_ids >= 0) & (flat_ids < num_groups),
        flat_ids.to(torch.int32),
        num_groups,
    ).to(torch.int32)
    sorted_keys, order_i64 = keys.sort(stable=True)
    order = order_i64.to(torch.int32)

    boundaries = torch.arange(num_groups + 1, dtype=torch.int32, device=device)
    base_offs = torch.searchsorted(sorted_keys, boundaries)
    counts = base_offs[1:] - base_offs[:-1]
    blocks_per_group = ((counts + KL0_MOE_BLOCK_M - 1) // KL0_MOE_BLOCK_M).to(torch.int32)

    block_offs = torch.empty((num_groups + 1,), dtype=torch.int32, device=device)
    block_offs[0] = 0
    torch.cumsum(blocks_per_group, dim=0, dtype=torch.int32, out=block_offs[1:])
    total_blocks = block_offs[num_groups : num_groups + 1]

    sorted_ids = torch.empty((max_m_blocks * KL0_MOE_BLOCK_M,), dtype=torch.int32, device=device)
    tile_group = torch.empty((max_m_blocks,), dtype=torch.int32, device=device)
    with torch.cuda.device(device):
        _fill_tile_table_from_order_kernel[(num_groups,)](
            base_offs,
            block_offs,
            order,
            sorted_ids,
            tile_group,
            BLOCK_M=KL0_MOE_BLOCK_M,
            num_warps=4,
        )
    return TileTable(
        sorted_ids=sorted_ids,
        tile_group=tile_group,
        total_blocks=total_blocks,
        max_m_blocks=max_m_blocks,
    )


def build_tiles_from_base_offs(base_offs: torch.Tensor, num_tokens: int) -> TileTable:
    """Partitions contiguous pre-permuted `[E + 1]` ranges into `BLOCK_M=64` tiles."""
    if not _HAVE_TRITON:
        raise RuntimeError("build_tiles_from_base_offs requires Triton")
    num_groups = int(base_offs.shape[0]) - 1
    device = base_offs.device
    max_m_blocks = min(num_tokens, num_groups) + (num_tokens // KL0_MOE_BLOCK_M)
    if max_m_blocks == 0 or num_groups <= 0:
        return TileTable(
            sorted_ids=torch.empty((0,), dtype=torch.int32, device=device),
            tile_group=torch.empty((0,), dtype=torch.int32, device=device),
            total_blocks=torch.zeros((1,), dtype=torch.int32, device=device),
            max_m_blocks=0,
        )

    base_offs_i64 = (
        base_offs
        if base_offs.dtype is torch.int64 and base_offs.is_contiguous()
        else base_offs.to(dtype=torch.int64).contiguous()
    )
    counts = base_offs_i64[1:] - base_offs_i64[:-1]
    blocks_per_group = ((counts + (KL0_MOE_BLOCK_M - 1)) // KL0_MOE_BLOCK_M).to(dtype=torch.int32)
    block_offs = torch.empty((num_groups + 1,), dtype=torch.int32, device=device)
    block_offs[0] = 0
    torch.cumsum(blocks_per_group, dim=0, dtype=torch.int32, out=block_offs[1:])
    total_blocks = block_offs[num_groups : num_groups + 1]

    sorted_ids = torch.empty((max_m_blocks * KL0_MOE_BLOCK_M,), dtype=torch.int32, device=device)
    tile_group = torch.empty((max_m_blocks,), dtype=torch.int32, device=device)
    with torch.cuda.device(device):
        _fill_tile_table_from_ranges_kernel[(num_groups,)](
            base_offs_i64,
            block_offs,
            sorted_ids,
            tile_group,
            BLOCK_M=KL0_MOE_BLOCK_M,
            num_warps=4,
        )
    return TileTable(
        sorted_ids=sorted_ids,
        tile_group=tile_group,
        total_blocks=total_blocks,
        max_m_blocks=max_m_blocks,
    )


def run_grouped_gemm(
    x: torch.Tensor,
    w: torch.Tensor,
    tiles: TileTable,
    num_rows: int,
    *,
    in_div: int = 1,
    out: torch.Tensor | None = None,
    add_to_out: bool = False,
    has_lora_dim: bool = False,
    group_k: torch.Tensor | None = None,
    experts_per_lora: int = 1,
) -> torch.Tensor:
    """Runs fixed-tile (`64x128x64`) batch-invariant grouped GEMM `out = x @ w^T`."""
    if not _HAVE_TRITON:
        raise RuntimeError("run_grouped_gemm requires Triton")
    if has_lora_dim:
        out_dim = int(w.shape[2])
        in_dim = int(w.shape[3])
        stride_wl, stride_we, stride_wn, stride_wk = (
            w.stride(0),
            w.stride(1),
            w.stride(2),
            w.stride(3),
        )
    else:
        out_dim = int(w.shape[1])
        in_dim = int(w.shape[2])
        stride_wl = 0
        stride_we, stride_wn, stride_wk = w.stride(0), w.stride(1), w.stride(2)

    if out is None:
        if tiles.max_m_blocks == 0 or num_rows == 0 or out_dim == 0:
            return torch.zeros((num_rows, out_dim), dtype=x.dtype, device=x.device)
        out = torch.empty((num_rows, out_dim), dtype=x.dtype, device=x.device)
    if tiles.max_m_blocks == 0 or num_rows == 0 or out_dim == 0:
        return out
    if in_dim == 0:
        if not add_to_out:
            out.zero_()
        return out

    grid = (tiles.max_m_blocks, triton.cdiv(out_dim, KL0_MOE_BLOCK_N))
    with torch.cuda.device(x.device):
        _bi_grouped_gemm_kernel[grid](
            x,
            w,
            out,
            tiles.sorted_ids,
            tiles.tile_group,
            tiles.total_blocks,
            group_k,
            out_dim,
            in_dim,
            x.stride(0),
            x.stride(1),
            stride_wl,
            stride_we,
            stride_wn,
            stride_wk,
            out.stride(0),
            out.stride(1),
            BLOCK_M=KL0_MOE_BLOCK_M,
            BLOCK_N=KL0_MOE_BLOCK_N,
            BLOCK_K=KL0_MOE_BLOCK_K,
            IN_DIV=in_div,
            ADD_TO_OUT=add_to_out,
            HAS_LORA_DIM=has_lora_dim,
            HAS_GROUP_K=group_k is not None,
            EXPERTS_PER_LORA=experts_per_lora,
            X_CONTIG_K=(x.stride(1) == 1),
            W_CONTIG_K=(stride_wk == 1),
            OUT_CONTIG_N=(out.stride(1) == 1),
            num_warps=4,
            num_stages=3,
        )
    return out
