"""Shared bitwise-exact KL0 Triton kernels for Qwen4 QSA and HyperConnections.

Both Megatron (`metrl.engines.megatron.{qsa,qwen4}`) and SGLang
(`metrl.engines.sglang.kl0.qwen4`) execute these exact kernels so QSA indexer
scoring, tie-free top-k selection, `QG=1` block-sparse attention, and
HyperConnection stream mixing match bit for bit.
"""

from __future__ import annotations

import math

import torch

try:
    import triton
    import triton.language as tl

    _HAVE_TRITON = True
except ImportError:
    _HAVE_TRITON = False

_LOG2E = 1.0 / math.log(2.0)


if _HAVE_TRITON:

    @triton.jit(do_not_specialize=["N_Q", "N_B", "Q_OFFSET"])
    def _kl0_qsa_indexer_scores_prefill_kernel(
        q_ptr: tl.tensor,
        k_ptr: tl.tensor,
        out_ptr: tl.tensor,
        stride_qt: int,
        stride_qh: int,
        stride_qd: int,
        stride_kb: int,
        stride_kd: int,
        stride_out_t: int,
        stride_out_b: int,
        N_Q: int,
        N_B: int,
        Q_OFFSET: int,
        R: tl.constexpr,
        H: tl.constexpr,
        D: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
    ) -> None:
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_m = pid_m * BM + tl.arange(0, BM)
        offs_n = pid_n * BN + tl.arange(0, BN)
        offs_d = tl.arange(0, D)
        offs_m_i64 = offs_m.to(tl.int64)
        offs_n_i64 = offs_n.to(tl.int64)
        offs_d_i64 = offs_d.to(tl.int64)

        max_vis_tile = (Q_OFFSET + tl.minimum((pid_m + 1) * BM, N_Q)) // R
        if pid_n * BN >= max_vis_tile:
            m_o = (offs_m[:, None] < N_Q) & (offs_n[None, :] < N_B)
            tl.store(
                out_ptr + offs_m_i64[:, None] * stride_out_t + offs_n_i64[None, :] * stride_out_b,
                float("-inf"),
                mask=m_o,
            )
            return

        m_m = offs_m < N_Q
        m_n = offs_n < N_B
        k = tl.load(
            k_ptr + offs_n_i64[:, None] * stride_kb + offs_d_i64[None, :] * stride_kd,
            mask=m_n[:, None],
            other=0.0,
        )
        k_t = tl.trans(k)
        acc_sum = tl.zeros([BM, BN], dtype=tl.float32)
        for h in tl.static_range(0, H):
            q = tl.load(
                q_ptr
                + offs_m_i64[:, None] * stride_qt
                + h * stride_qh
                + offs_d_i64[None, :] * stride_qd,
                mask=m_m[:, None],
                other=0.0,
            )
            dot = tl.dot(q, k_t, out_dtype=tl.float32)
            acc_sum += tl.maximum(dot, 0.0)

        vis = (Q_OFFSET + offs_m + 1) // R
        valid = (offs_n[None, :] < vis[:, None]) & m_m[:, None] & m_n[None, :]
        out_val = tl.where(valid, acc_sum, float("-inf"))
        tl.store(
            out_ptr + offs_m_i64[:, None] * stride_out_t + offs_n_i64[None, :] * stride_out_b,
            out_val,
            mask=(offs_m[:, None] < N_Q) & (offs_n[None, :] < N_B),
        )

    @triton.jit(do_not_specialize=["T"])
    def _kl0_qsa_fwd_kernel(
        q_ptr: tl.tensor,
        k_ptr: tl.tensor,
        v_ptr: tl.tensor,
        o_ptr: tl.tensor,
        lse_ptr: tl.tensor,
        req_to_token_ptr: tl.tensor,
        row_req_ptr: tl.tensor,
        q_pos_ptr: tl.tensor,
        blk_starts_ptr: tl.tensor,
        blk_lens_ptr: tl.tensor,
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
        stride_rt: int,
        stride_bs: int,
        T: int,
        G: tl.constexpr,
        BROWS: tl.constexpr,
        R: tl.constexpr,
        BLOCKS_PER_TILE: tl.constexpr,
        D: tl.constexpr,
        BD: tl.constexpr,
    ) -> None:
        i_row = tl.program_id(0).to(tl.int64)
        i_hkv = tl.program_id(1).to(tl.int64)

        o_row = tl.arange(0, BROWS)
        q_head = i_hkv * G + o_row
        m_row = (o_row < G) & (i_row < T)

        o_d = tl.arange(0, BD)
        m_d = o_d < D

        q_ptrs = q_ptr + i_row * stride_qt + q_head[:, None] * stride_qh + o_d[None, :]
        b_q = tl.load(q_ptrs, mask=m_row[:, None] & m_d[None, :], other=0.0)

        b_o = tl.zeros([BROWS, BD], dtype=tl.float32)
        b_m = tl.full([BROWS], float("-inf"), dtype=tl.float32)
        b_acc = tl.zeros([BROWS], dtype=tl.float32)

        BN: tl.constexpr = BLOCKS_PER_TILE * R
        o_r = tl.arange(0, R)
        k_h_base = k_ptr + i_hkv * stride_kh
        v_h_base = v_ptr + i_hkv * stride_vh
        req_id = tl.load(row_req_ptr + i_row).to(tl.int64)
        q_pos = tl.load(q_pos_ptr + i_row).to(tl.int32)
        rt_row = req_to_token_ptr + req_id * stride_rt
        bs_row = blk_starts_ptr + i_row * stride_bs
        my_len = tl.load(blk_lens_ptr + i_row).to(tl.int32)

        for blk_off in range(0, my_len, BLOCKS_PER_TILE):
            o_b = blk_off + tl.arange(0, BLOCKS_PER_TILE)
            m_b = o_b < my_len
            b_starts = tl.load(bs_row + o_b, mask=m_b, other=-1)

            kv_tok = tl.reshape(b_starts[:, None] + o_r[None, :], [BN])
            kv_valid = tl.reshape(
                tl.broadcast_to(b_starts[:, None] >= 0, [BLOCKS_PER_TILE, R]), [BN]
            )
            m_kv = kv_valid & (kv_tok <= q_pos)
            kv_safe = tl.where(m_kv, kv_tok, 0).to(tl.int64)
            phys_slot = tl.load(rt_row + kv_safe, mask=m_kv, other=0).to(tl.int64)

            b_k = tl.load(
                k_h_base + phys_slot[:, None] * stride_kt + o_d[None, :],
                mask=m_kv[:, None] & m_d[None, :],
                other=0.0,
            )
            b_s = tl.dot(b_q, tl.trans(b_k)) * scale_log2
            m_pair = m_row[:, None] & m_kv[None, :]
            b_s = tl.where(m_pair, b_s, float("-inf"))

            b_m_tile = tl.max(b_s, 1)
            b_m_new = tl.maximum(b_m, b_m_tile)
            b_m_safe = tl.where(b_m_new > float("-inf"), b_m_new, 0.0)
            b_r = tl.math.exp2(tl.where(b_m_new > float("-inf"), b_m - b_m_new, 0.0))
            b_p = tl.where(m_pair, tl.math.exp2(b_s - b_m_safe[:, None]), 0.0)
            b_acc = b_acc * b_r + tl.sum(b_p, 1)

            b_v = tl.load(
                v_h_base + phys_slot[:, None] * stride_vt + o_d[None, :],
                mask=m_kv[:, None] & m_d[None, :],
                other=0.0,
            )
            b_o = b_o * b_r[:, None] + tl.dot(b_p.to(b_v.dtype), b_v)
            b_m = b_m_new

        has_acc = b_acc > 0.0
        safe_acc = tl.where(has_acc, b_acc, 1.0)
        b_o = tl.where(has_acc[:, None], b_o / safe_acc[:, None], 0.0)
        b_lse = tl.where(has_acc, b_m + tl.math.log2(safe_acc), float("-inf"))

        o_ptrs = o_ptr + i_row * stride_out_t + q_head[:, None] * stride_oh + o_d[None, :]
        tl.store(o_ptrs, b_o.to(o_ptr.dtype.element_ty), mask=m_row[:, None] & m_d[None, :])
        tl.store(lse_ptr + i_row * stride_lt + q_head, b_lse, mask=m_row)


def kl0_qsa_indexer_scores_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    *,
    compress_ratio: int,
    q_offset: int = 0,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Computes fixed-tile QSA indexer scores `[N_Q, N_B]` in float32."""
    if not _HAVE_TRITON:
        raise RuntimeError("kl0_qsa_indexer_scores_prefill requires Triton")
    n_q, n_heads, head_dim = int(q.shape[0]), int(q.shape[1]), int(q.shape[2])
    n_b = int(k.shape[0])
    scores = torch.empty((n_q, n_b), dtype=torch.float32, device=q.device) if out is None else out
    if n_q == 0 or n_b == 0:
        return scores
    bm = 64
    bn = 256
    with torch.cuda.device(q.device):
        _kl0_qsa_indexer_scores_prefill_kernel[(triton.cdiv(n_q, bm), triton.cdiv(n_b, bn))](
            q,
            k,
            scores,
            q.stride(0),
            q.stride(1),
            q.stride(2),
            k.stride(0),
            k.stride(1),
            scores.stride(0),
            scores.stride(1),
            n_q,
            n_b,
            q_offset,
            R=compress_ratio,
            H=n_heads,
            D=head_dim,
            BM=bm,
            BN=bn,
            num_warps=8,
            num_stages=3,
        )
    return scores


def topk_nonneg_tie_free(scores: torch.Tensor, k: int) -> torch.Tensor:
    """Selects deterministic top-k non-negative block indices, breaking exact
    float32 ties toward smaller block index."""
    assert scores.dtype is torch.float32, "QSA top-k bit packing requires float32 scores"
    cols = int(scores.shape[1])
    blk_idx = torch.arange(cols, dtype=torch.int64, device=scores.device).unsqueeze(0)
    finite = torch.isfinite(scores)
    score_bits = scores.view(torch.int32).to(torch.int64)
    keys = torch.where(finite, (score_bits << 32) | (0x7FFFFFFF - blk_idx), -1)
    top_vals, top_idx = torch.topk(keys, k, dim=-1, sorted=True)
    return torch.where(top_vals >= 0, top_idx.to(torch.int32), -1)


def append_tail_and_sort(
    block_ids: torch.Tensor, query_positions: torch.Tensor, compress_ratio: int
) -> torch.Tensor:
    """Appends the partial causal tail block `pos // compress_ratio` when
    `(pos + 1) % compress_ratio != 0` and sorts active block indices ascending."""
    pos = query_positions.to(device=block_ids.device, dtype=torch.int32)
    has_tail = ((pos + 1) % compress_ratio) != 0
    tail_blk = torch.where(
        has_tail, torch.div(pos, compress_ratio, rounding_mode="floor"), -1
    ).unsqueeze(1)
    combined = torch.cat([block_ids, tail_blk], dim=1)
    sent = 0x7FFFFFFF
    safe = torch.where(combined >= 0, combined, sent)
    sorted_vals, _ = torch.sort(safe, dim=-1)
    return torch.where(sorted_vals < sent, sorted_vals, -1)


def kl0_qsa_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    req_to_token: torch.Tensor,
    row_req_ids: torch.Tensor,
    q_pos: torch.Tensor,
    blk_starts: torch.Tensor,
    blk_lens: torch.Tensor,
    *,
    scale: float,
    compress_ratio: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Runs `QG=1` batch-invariant block-sparse QSA attention returning `(out, lse)`."""
    if not _HAVE_TRITON:
        raise RuntimeError("kl0_qsa_fwd requires Triton")
    total_q, hq, head_dim = int(q.shape[0]), int(q.shape[1]), int(q.shape[2])
    hkv = int(k.shape[1])
    assert hq % hkv == 0, f"QSA Hq ({hq}) must be divisible by Hkv ({hkv})"
    group = hq // hkv
    brows = max(16, int(triton.next_power_of_2(group)))
    bd = max(16, int(triton.next_power_of_2(head_dim)))
    bpt = max(1, 32 // compress_ratio)
    q_c = q.contiguous()
    out = torch.empty_like(q_c)
    lse = torch.empty((total_q, hq), dtype=torch.float32, device=q_c.device)
    if total_q > 0:
        with torch.cuda.device(q_c.device):
            _kl0_qsa_fwd_kernel[(total_q, hkv)](
                q_c,
                k,
                v,
                out,
                lse,
                req_to_token,
                row_req_ids,
                q_pos,
                blk_starts,
                blk_lens,
                float(scale) * _LOG2E,
                q_c.stride(0),
                q_c.stride(1),
                k.stride(0),
                k.stride(1),
                v.stride(0),
                v.stride(1),
                out.stride(0),
                out.stride(1),
                lse.stride(0),
                req_to_token.stride(0),
                blk_starts.stride(0),
                total_q,
                G=group,
                BROWS=brows,
                R=compress_ratio,
                BLOCKS_PER_TILE=bpt,
                D=head_dim,
                BD=bd,
                num_warps=4,
                num_stages=2,
            )
    return out, lse


def kl0_mix_streams(up: torch.Tensor, normalized: torch.Tensor, streams: int) -> torch.Tensor:
    """Computes Qwen4 HyperConnection gated stream average using a fixed-order
    FP32 stream sum instead of non-last-dim `mean(-2)`."""
    width = int(up.shape[-1]) // streams
    gates = up.sigmoid().unflatten(-1, (streams, width))
    weighted = gates * normalized.unflatten(-1, (streams, width))
    acc = weighted.select(-2, 0).float()
    for i in range(1, streams):
        acc = acc + weighted.select(-2, i).float()
    return (acc / streams).to(weighted.dtype)
