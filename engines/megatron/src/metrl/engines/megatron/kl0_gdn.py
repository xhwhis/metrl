"""Deterministic 2-pass Gated DeltaNet (GDN) backward and Megatron KL0 hooks.

Forward 4-tap FP32 causal conv1d, L2 norm, and FP32-state recurrent delta rule
delegate directly to `metrl.kl0.gdn` so Megatron and SGLang execute
identical forward kernels while keeping Megatron backward atomic-free across
unpacked and THD-packed batches.
"""

from __future__ import annotations

import logging
import re
import types
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Protocol, cast

import torch
import torch.nn.functional as F
from metrl.kl0.gdn import (
    KL0_GDN_CONV_WIDTH,
    KL0_GDN_L2NORM_EPS,
    kl0_causal_conv1d_fwd,
    kl0_gdn_recurrent_fwd,
    kl0_gdn_recurrent_fwd_with_bwd,
)
from metrl.kl0.gdn import kl0_l2norm as _kl0_l2norm_fwd
from metrl.worker import index_safetensors_shards

try:
    import triton
    import triton.language as tl

    _HAVE_TRITON = True
except ImportError:
    _HAVE_TRITON = False

_LOG = logging.getLogger(__name__)
_LAYER_RE = re.compile(r"\.layers\.(\d+)\.")

KL0_GDN_BWD_BV = 32
_KL0_GDN_NO_GRAD_CHUNK_TOKENS = 65536

__all__ = [
    "KL0_GDN_BWD_BV",
    "install_kl0_gdn",
    "kl0_causal_conv1d",
    "kl0_gdn_recurrent",
    "kl0_l2norm",
]


class _GradCtx(Protocol):
    needs_input_grad: Sequence[bool]
    saved_tensors: tuple[torch.Tensor, ...]

    def save_for_backward(self, *tensors: torch.Tensor) -> None: ...


class _ConvCtx(_GradCtx, Protocol):
    use_silu: bool


class _L2NormCtx(_GradCtx, Protocol):
    eps: float


class _GdnCtx(_GradCtx, Protocol):
    scale: float


class _OutNormLike(Protocol):
    weight: torch.Tensor
    zero_centered_gamma: bool


class _GdnConfigLike(Protocol):
    sequence_parallel: bool
    gdn_pre_gated_delta_rule_fusion: bool
    gdn_gated_output_norm_fusion: bool


class _Conv1dLike(Protocol):
    weight: torch.Tensor


class _GdnModuleLike(Protocol):
    config: _GdnConfigLike
    conv1d: _Conv1dLike
    conv_kernel_dim: int
    conv_bias: bool
    activation: str
    gdn_pre_gated_delta_rule_fusion: bool
    qk_dim_local_tp: int
    v_dim_local_tp: int
    key_head_dim: int
    value_head_dim: int
    A_log: torch.Tensor
    dt_bias: torch.Tensor
    out_norm: _OutNormLike
    in_proj: Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor | None]]
    out_proj: Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor | None]]
    pre_gated_delta_rule: Callable[..., object]
    gated_delta_rule: Callable[..., tuple[torch.Tensor, torch.Tensor | None]]
    forward: Callable[..., tuple[torch.Tensor, torch.Tensor | None]]

    def _split_projection(
        self, projected: torch.Tensor, batch: int, seq_len: int, cp_size: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]: ...

    def _apply_gated_norm(self, x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor: ...


class _Kl0Marker(Protocol):
    _metrl_kl0: bool


if _HAVE_TRITON:

    @triton.jit
    def _kl0_causal_conv1d_bwd_kernel(
        x_ptr: tl.tensor,
        w_ptr: tl.tensor,
        dy_ptr: tl.tensor,
        dx_ptr: tl.tensor,
        cu_seqlens_ptr: tl.tensor,
        D: int,
        stride_xt: int,
        stride_xd: int,
        stride_wd: int,
        stride_wk: int,
        stride_dyt: int,
        stride_dyd: int,
        stride_dxt: int,
        stride_dxd: int,
        BD: tl.constexpr,
        USE_SILU: tl.constexpr,
    ) -> None:
        i_n = tl.program_id(0).to(tl.int64)
        i_d = tl.program_id(1)
        offs_d = i_d * BD + tl.arange(0, BD)
        m_d = offs_d < D
        od64 = offs_d.to(tl.int64)

        bos = tl.load(cu_seqlens_ptr + i_n).to(tl.int64)
        eos = tl.load(cu_seqlens_ptr + i_n + 1).to(tl.int64)
        seq_len = (eos - bos).to(tl.int32)

        w0 = tl.load(w_ptr + od64 * stride_wd + 0 * stride_wk, mask=m_d, other=0.0).to(tl.float32)
        w1 = tl.load(w_ptr + od64 * stride_wd + 1 * stride_wk, mask=m_d, other=0.0).to(tl.float32)
        w2 = tl.load(w_ptr + od64 * stride_wd + 2 * stride_wk, mask=m_d, other=0.0).to(tl.float32)
        w3 = tl.load(w_ptr + od64 * stride_wd + 3 * stride_wk, mask=m_d, other=0.0).to(tl.float32)

        f1 = tl.zeros([BD], dtype=tl.float32)
        f2 = tl.zeros([BD], dtype=tl.float32)
        f3 = tl.zeros([BD], dtype=tl.float32)

        for rev in range(0, seq_len):
            t = eos - 1 - rev
            dy_t = tl.load(dy_ptr + t * stride_dyt + od64 * stride_dyd, mask=m_d, other=0.0).to(
                tl.float32
            )
            if USE_SILU:
                x0 = tl.load(
                    x_ptr + (t - 3) * stride_xt + od64 * stride_xd,
                    mask=m_d & ((t - 3) >= bos),
                    other=0.0,
                ).to(tl.float32)
                x1 = tl.load(
                    x_ptr + (t - 2) * stride_xt + od64 * stride_xd,
                    mask=m_d & ((t - 2) >= bos),
                    other=0.0,
                ).to(tl.float32)
                x2 = tl.load(
                    x_ptr + (t - 1) * stride_xt + od64 * stride_xd,
                    mask=m_d & ((t - 1) >= bos),
                    other=0.0,
                ).to(tl.float32)
                x3 = tl.load(
                    x_ptr + t * stride_xt + od64 * stride_xd,
                    mask=m_d,
                    other=0.0,
                ).to(tl.float32)
                acc = x0 * w0 + x1 * w1 + x2 * w2 + x3 * w3
                sig = tl.sigmoid(acc)
                g_t = dy_t * (sig * (1.0 + acc * (1.0 - sig)))
            else:
                g_t = dy_t
            dx_t = g_t * w3 + f1 * w2 + f2 * w1 + f3 * w0
            tl.store(
                dx_ptr + t * stride_dxt + od64 * stride_dxd,
                dx_t.to(dx_ptr.dtype.element_ty),
                mask=m_d,
            )
            f3 = f2
            f2 = f1
            f1 = g_t

    @triton.jit
    def _kl0_l2norm_bwd_kernel(
        x_ptr: tl.tensor,
        dy_ptr: tl.tensor,
        dx_ptr: tl.tensor,
        N_ROWS: int,
        D: int,
        stride_xr: int,
        stride_xd: int,
        stride_dyr: int,
        stride_dyd: int,
        stride_dxr: int,
        stride_dxd: int,
        eps: float,
        BD: tl.constexpr,
    ) -> None:
        row = tl.program_id(0).to(tl.int64)
        if row >= N_ROWS:
            return
        offs = tl.arange(0, BD)
        m = offs < D
        o64 = offs.to(tl.int64)
        x = tl.load(x_ptr + row * stride_xr + o64 * stride_xd, mask=m, other=0.0).to(tl.float32)
        dy = tl.load(dy_ptr + row * stride_dyr + o64 * stride_dyd, mask=m, other=0.0).to(tl.float32)
        inv = tl.rsqrt(tl.sum(x * x, axis=0) + eps)
        y = x * inv
        dot = tl.sum(dy * y, axis=0)
        dx = (dy - y * dot) * inv
        tl.store(
            dx_ptr + row * stride_dxr + o64 * stride_dxd,
            dx.to(dx_ptr.dtype.element_ty),
            mask=m,
        )

    @triton.jit
    def _kl0_gdn_bwd_dh_kernel(
        q_ptr: tl.tensor,
        k_ptr: tl.tensor,
        v_ptr: tl.tensor,
        g_ptr: tl.tensor,
        beta_ptr: tl.tensor,
        do_ptr: tl.tensor,
        v_pred_ptr: tl.tensor,
        delta_ptr: tl.tensor,
        dv_ptr: tl.tensor,
        dk_part_ptr: tl.tensor,
        dbeta_part_ptr: tl.tensor,
        dg_diff_ptr: tl.tensor,
        cu_seqlens_ptr: tl.tensor,
        scale: float,
        HV: int,
        HK: int,
        K: int,
        V: int,
        stride_qt: int,
        stride_qh: int,
        stride_qd: int,
        stride_kt: int,
        stride_kh: int,
        stride_kd: int,
        stride_vt: int,
        stride_vh: int,
        stride_vd: int,
        stride_gt: int,
        stride_gh: int,
        stride_bt: int,
        stride_bh: int,
        stride_dot: int,
        stride_doh: int,
        stride_dod: int,
        stride_vpt: int,
        stride_vph: int,
        stride_vpd: int,
        stride_dt: int,
        stride_dh: int,
        stride_dd: int,
        stride_dvt: int,
        stride_dvh: int,
        stride_dvd: int,
        stride_dkt: int,
        stride_dkh: int,
        stride_dkv: int,
        stride_dkk: int,
        stride_dbt: int,
        stride_dbh: int,
        stride_dbv: int,
        stride_dgt: int,
        stride_dgh: int,
        stride_dgv: int,
        BK: tl.constexpr,
        BV: tl.constexpr,
    ) -> None:
        i_sh = tl.program_id(0).to(tl.int64)
        i_v = tl.program_id(1)
        i_v64 = i_v.to(tl.int64)
        i_n = i_sh // HV
        i_hv = i_sh % HV
        i_hk = i_hv // (HV // HK)

        bos = tl.load(cu_seqlens_ptr + i_n).to(tl.int64)
        eos = tl.load(cu_seqlens_ptr + i_n + 1).to(tl.int64)
        seq_len = (eos - bos).to(tl.int32)

        offs_k = tl.arange(0, BK)
        offs_v = i_v * BV + tl.arange(0, BV)
        m_k = offs_k < K
        m_v = offs_v < V
        ok64 = offs_k.to(tl.int64)
        ov64 = offs_v.to(tl.int64)

        b_dh = tl.zeros([BV, BK], dtype=tl.float32)
        for rev in range(0, seq_len):
            t = eos - 1 - rev
            q_t = (
                tl.load(
                    q_ptr + t * stride_qt + i_hk * stride_qh + ok64 * stride_qd,
                    mask=m_k,
                    other=0.0,
                ).to(tl.float32)
                * scale
            )
            k_t = tl.load(
                k_ptr + t * stride_kt + i_hk * stride_kh + ok64 * stride_kd,
                mask=m_k,
                other=0.0,
            ).to(tl.float32)
            v_t = tl.load(
                v_ptr + t * stride_vt + i_hv * stride_vh + ov64 * stride_vd,
                mask=m_v,
                other=0.0,
            ).to(tl.float32)
            g_t = tl.exp(tl.load(g_ptr + t * stride_gt + i_hv * stride_gh).to(tl.float32))
            b_t = tl.load(beta_ptr + t * stride_bt + i_hv * stride_bh).to(tl.float32)
            do_t = tl.load(
                do_ptr + t * stride_dot + i_hv * stride_doh + ov64 * stride_dod,
                mask=m_v,
                other=0.0,
            ).to(tl.float32)
            vp_t = tl.load(
                v_pred_ptr + t * stride_vpt + i_hv * stride_vph + ov64 * stride_vpd,
                mask=m_v,
                other=0.0,
            )
            del_t = tl.load(
                delta_ptr + t * stride_dt + i_hv * stride_dh + ov64 * stride_dd,
                mask=m_v,
                other=0.0,
            )

            b_dh = b_dh + do_t[:, None] * q_t[None, :]
            d_delta = tl.sum(b_dh * k_t[None, :], axis=1)
            dv_t = d_delta * b_t
            dk1_t = tl.sum(b_dh * del_t[:, None], axis=0)
            dbeta_t = tl.sum(d_delta * (v_t - vp_t), axis=0)
            dg_minus = -tl.sum((dv_t * vp_t + d_delta * del_t).to(tl.float64), axis=0)

            tl.store(
                dv_ptr + t * stride_dvt + i_hv * stride_dvh + ov64 * stride_dvd,
                dv_t,
                mask=m_v,
            )
            tl.store(
                dk_part_ptr
                + t * stride_dkt
                + i_hv * stride_dkh
                + i_v64 * stride_dkv
                + ok64 * stride_dkk,
                dk1_t,
                mask=m_k,
            )
            tl.store(
                dbeta_part_ptr + t * stride_dbt + i_hv * stride_dbh + i_v64 * stride_dbv,
                dbeta_t,
            )
            tl.store(
                dg_diff_ptr + t * stride_dgt + i_hv * stride_dgh + i_v64 * stride_dgv,
                dg_minus,
            )

            b_dh = (b_dh - dv_t[:, None] * k_t[None, :]) * g_t

    @triton.jit
    def _kl0_gdn_bwd_h_kernel(
        q_ptr: tl.tensor,
        k_ptr: tl.tensor,
        g_ptr: tl.tensor,
        do_ptr: tl.tensor,
        delta_ptr: tl.tensor,
        dv_ptr: tl.tensor,
        dq_part_ptr: tl.tensor,
        dk_part_ptr: tl.tensor,
        dg_diff_ptr: tl.tensor,
        cu_seqlens_ptr: tl.tensor,
        scale: float,
        HV: int,
        HK: int,
        K: int,
        V: int,
        stride_qt: int,
        stride_qh: int,
        stride_qd: int,
        stride_kt: int,
        stride_kh: int,
        stride_kd: int,
        stride_gt: int,
        stride_gh: int,
        stride_dot: int,
        stride_doh: int,
        stride_dod: int,
        stride_dt: int,
        stride_dh: int,
        stride_dd: int,
        stride_dvt: int,
        stride_dvh: int,
        stride_dvd: int,
        stride_dqt: int,
        stride_dqh: int,
        stride_dqv: int,
        stride_dqk: int,
        stride_dkt: int,
        stride_dkh: int,
        stride_dkv: int,
        stride_dkk: int,
        stride_dgt: int,
        stride_dgh: int,
        stride_dgv: int,
        BK: tl.constexpr,
        BV: tl.constexpr,
    ) -> None:
        i_sh = tl.program_id(0).to(tl.int64)
        i_v = tl.program_id(1)
        i_v64 = i_v.to(tl.int64)
        i_n = i_sh // HV
        i_hv = i_sh % HV
        i_hk = i_hv // (HV // HK)

        bos = tl.load(cu_seqlens_ptr + i_n).to(tl.int64)
        eos = tl.load(cu_seqlens_ptr + i_n + 1).to(tl.int64)
        seq_len = (eos - bos).to(tl.int32)

        offs_k = tl.arange(0, BK)
        offs_v = i_v * BV + tl.arange(0, BV)
        m_k = offs_k < K
        m_v = offs_v < V
        ok64 = offs_k.to(tl.int64)
        ov64 = offs_v.to(tl.int64)

        b_h = tl.zeros([BV, BK], dtype=tl.float32)
        for step in range(0, seq_len):
            t = bos + step
            q_raw = tl.load(
                q_ptr + t * stride_qt + i_hk * stride_qh + ok64 * stride_qd,
                mask=m_k,
                other=0.0,
            ).to(tl.float32)
            k_t = tl.load(
                k_ptr + t * stride_kt + i_hk * stride_kh + ok64 * stride_kd,
                mask=m_k,
                other=0.0,
            ).to(tl.float32)
            g_t = tl.exp(tl.load(g_ptr + t * stride_gt + i_hv * stride_gh).to(tl.float32))
            do_t = tl.load(
                do_ptr + t * stride_dot + i_hv * stride_doh + ov64 * stride_dod,
                mask=m_v,
                other=0.0,
            ).to(tl.float32)
            del_t = tl.load(
                delta_ptr + t * stride_dt + i_hv * stride_dh + ov64 * stride_dd,
                mask=m_v,
                other=0.0,
            )
            dv_t = tl.load(
                dv_ptr + t * stride_dvt + i_hv * stride_dvh + ov64 * stride_dvd,
                mask=m_v,
                other=0.0,
            )

            b_h = b_h * g_t
            dk2_t = -tl.sum(b_h * dv_t[:, None], axis=0)
            b_h = b_h + del_t[:, None] * k_t[None, :]
            dq_t = tl.sum(b_h * do_t[:, None], axis=0) * scale
            o_fp32 = tl.sum(b_h * (q_raw * scale)[None, :], axis=1)
            do_o = tl.sum((do_t * o_fp32).to(tl.float64), axis=0)

            dk_ptrs = (
                dk_part_ptr
                + t * stride_dkt
                + i_hv * stride_dkh
                + i_v64 * stride_dkv
                + ok64 * stride_dkk
            )
            dk_prev = tl.load(dk_ptrs, mask=m_k, other=0.0)
            tl.store(dk_ptrs, dk_prev + dk2_t, mask=m_k)
            tl.store(
                dq_part_ptr
                + t * stride_dqt
                + i_hv * stride_dqh
                + i_v64 * stride_dqv
                + ok64 * stride_dqk,
                dq_t,
                mask=m_k,
            )
            dg_ptr = dg_diff_ptr + t * stride_dgt + i_hv * stride_dgh + i_v64 * stride_dgv
            dg_prev = tl.load(dg_ptr)
            tl.store(dg_ptr, dg_prev + do_o)

    @triton.jit
    def _kl0_gdn_dg_rev_cumsum_kernel(
        dg_step_ptr: tl.tensor,
        dg_out_ptr: tl.tensor,
        cu_seqlens_ptr: tl.tensor,
        stride_st: int,
        stride_sh: int,
        stride_out_t: int,
        stride_oh: int,
    ) -> None:
        i_n = tl.program_id(0).to(tl.int64)
        i_hv = tl.program_id(1).to(tl.int64)
        bos = tl.load(cu_seqlens_ptr + i_n).to(tl.int64)
        eos = tl.load(cu_seqlens_ptr + i_n + 1).to(tl.int64)
        seq_len = (eos - bos).to(tl.int32)
        phi = tl.zeros([], dtype=tl.float64)
        for rev in range(0, seq_len):
            t = eos - 1 - rev
            step_val = tl.load(dg_step_ptr + t * stride_st + i_hv * stride_sh)
            phi = phi + step_val
            tl.store(
                dg_out_ptr + t * stride_out_t + i_hv * stride_oh,
                phi.to(dg_out_ptr.dtype.element_ty),
            )


def _resolve_cu_arg(
    total_tokens: int, cu_seqlens: torch.Tensor | None, device: torch.device
) -> tuple[torch.Tensor, int]:
    if cu_seqlens is None:
        return torch.tensor([0, total_tokens], dtype=torch.int32, device=device), 1
    cu_i32 = (
        cu_seqlens
        if cu_seqlens.dtype is torch.int32 and cu_seqlens.is_contiguous()
        else cu_seqlens.to(device=device, dtype=torch.int32).contiguous()
    )
    return cu_i32, int(cu_i32.shape[0]) - 1


def _sum_dim2_fixed(x: torch.Tensor) -> torch.Tensor:
    """Sums a small axis (`dim=2`) in ascending index order without triggering
    `batch_invariant_ops` non-last-dim transpose fallbacks."""
    count = int(x.shape[2])
    acc = x.select(2, 0).clone()
    for idx in range(1, count):
        acc.add_(x.select(2, idx))
    return acc


class _Kl0CausalConv1dFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: object,
        x: torch.Tensor,
        weight: torch.Tensor,
        cu_seqlens: torch.Tensor | None,
        use_silu: bool,
    ) -> torch.Tensor:
        if not _HAVE_TRITON:
            raise RuntimeError("kl0_causal_conv1d requires Triton")
        assert not weight.requires_grad, "KL0 causal conv1d requires frozen base conv1d weight"
        x_contig = x if x.is_contiguous() else x.contiguous()
        w_contig = weight if weight.is_contiguous() else weight.contiguous()
        total_tokens = int(x_contig.shape[0])
        if total_tokens > 0:
            cu_arg, _ = _resolve_cu_arg(total_tokens, cu_seqlens, x_contig.device)
            out = kl0_causal_conv1d_fwd(x_contig, w_contig, cu_arg, use_silu=use_silu)
        else:
            cu_arg = torch.zeros((1,), dtype=torch.int32, device=x_contig.device)
            out = torch.empty_like(x_contig)
        c_ctx = cast(_ConvCtx, ctx)
        c_ctx.use_silu = use_silu
        c_ctx.save_for_backward(x_contig, w_contig, cu_arg)
        return out

    @staticmethod
    def backward(
        ctx: object,
        *grad_outputs: torch.Tensor,
    ) -> tuple[torch.Tensor | None, None, None, None]:
        c_ctx = cast(_ConvCtx, ctx)
        if not c_ctx.needs_input_grad[0]:
            return None, None, None, None
        x_contig, w_contig, cu_arg = c_ctx.saved_tensors
        dy = grad_outputs[0]
        if dy.dtype is not x_contig.dtype:
            dy = dy.to(dtype=x_contig.dtype)
        if not dy.is_contiguous():
            dy = dy.contiguous()
        total_tokens, channels = int(x_contig.shape[0]), int(x_contig.shape[1])
        dx = torch.empty_like(x_contig)
        if total_tokens > 0:
            num_seqs = int(cu_arg.shape[0]) - 1
            bd = 128
            with torch.cuda.device(x_contig.device):
                _kl0_causal_conv1d_bwd_kernel[(num_seqs, triton.cdiv(channels, bd))](
                    x_contig,
                    w_contig,
                    dy,
                    dx,
                    cu_arg,
                    channels,
                    x_contig.stride(0),
                    x_contig.stride(1),
                    w_contig.stride(0),
                    w_contig.stride(1),
                    dy.stride(0),
                    dy.stride(1),
                    dx.stride(0),
                    dx.stride(1),
                    BD=bd,
                    USE_SILU=c_ctx.use_silu,
                    num_warps=4,
                )
        return dx, None, None, None


class _Kl0L2NormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: object, x: torch.Tensor, eps: float) -> torch.Tensor:
        if not _HAVE_TRITON:
            raise RuntimeError("kl0_l2norm requires Triton")
        orig_shape = x.shape
        dim = int(orig_shape[-1])
        x2 = x.reshape(-1, dim).contiguous()
        out = _kl0_l2norm_fwd(x2, eps=eps)
        l_ctx = cast(_L2NormCtx, ctx)
        l_ctx.eps = eps
        l_ctx.save_for_backward(x2)
        return out.reshape(orig_shape)

    @staticmethod
    def backward(
        ctx: object,
        *grad_outputs: torch.Tensor,
    ) -> tuple[torch.Tensor | None, None]:
        l_ctx = cast(_L2NormCtx, ctx)
        if not l_ctx.needs_input_grad[0]:
            return None, None
        (x2,) = l_ctx.saved_tensors
        grad_out = grad_outputs[0]
        orig_shape = grad_out.shape
        dim = int(x2.shape[-1])
        dy2 = grad_out.reshape(-1, dim)
        if dy2.dtype is not x2.dtype:
            dy2 = dy2.to(dtype=x2.dtype)
        if not dy2.is_contiguous():
            dy2 = dy2.contiguous()
        dx2 = torch.empty_like(x2)
        n_rows = int(x2.shape[0])
        if n_rows > 0:
            bd = int(triton.next_power_of_2(dim))
            with torch.cuda.device(x2.device):
                _kl0_l2norm_bwd_kernel[(n_rows,)](
                    x2,
                    dy2,
                    dx2,
                    n_rows,
                    dim,
                    x2.stride(0),
                    x2.stride(1),
                    dy2.stride(0),
                    dy2.stride(1),
                    dx2.stride(0),
                    dx2.stride(1),
                    l_ctx.eps,
                    BD=bd,
                    num_warps=4,
                )
        return dx2.reshape(orig_shape), None


class _Kl0GdnRecurrentFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: object,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        cu_seqlens: torch.Tensor | None,
        scale: float,
    ) -> torch.Tensor:
        if not _HAVE_TRITON:
            raise RuntimeError("kl0_gdn_recurrent requires Triton")
        q_c = q if q.is_contiguous() else q.contiguous()
        k_c = k if k.is_contiguous() else k.contiguous()
        v_c = v if v.is_contiguous() else v.contiguous()
        g_c = g if g.is_contiguous() else g.contiguous()
        b_c = beta if beta.is_contiguous() else beta.contiguous()

        total_tokens = int(q_c.shape[0])
        g_ctx = cast(_GdnCtx, ctx)
        need_bwd = any(g_ctx.needs_input_grad[:5])
        if total_tokens > 0:
            cu_arg, _ = _resolve_cu_arg(total_tokens, cu_seqlens, q_c.device)
            if need_bwd:
                out, v_pred, delta = kl0_gdn_recurrent_fwd_with_bwd(
                    q_c, k_c, v_c, g_c, b_c, cu_arg, scale=scale
                )
            else:
                out = kl0_gdn_recurrent_fwd(q_c, k_c, v_c, g_c, b_c, cu_arg, scale=scale)
                v_pred = v_c
                delta = v_c
        else:
            cu_arg = torch.zeros((1,), dtype=torch.int32, device=q_c.device)
            out = torch.empty_like(v_c)
            v_pred = v_c
            delta = v_c

        g_ctx.scale = scale
        g_ctx.save_for_backward(q_c, k_c, v_c, g_c, b_c, v_pred, delta, cu_arg)
        return out

    @staticmethod
    def backward(
        ctx: object,
        *grad_outputs: torch.Tensor,
    ) -> tuple[
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        None,
        None,
    ]:
        g_ctx = cast(_GdnCtx, ctx)
        need_q, need_k, need_v, need_g, need_b = g_ctx.needs_input_grad[:5]
        if not any((need_q, need_k, need_v, need_g, need_b)):
            return None, None, None, None, None, None, None
        q_c, k_c, v_c, g_c, b_c, v_pred, delta, cu_arg = g_ctx.saved_tensors
        do = grad_outputs[0]
        if do.dtype is not v_c.dtype:
            do = do.to(dtype=v_c.dtype)
        if not do.is_contiguous():
            do = do.contiguous()

        total_tokens, hk, k_dim = int(q_c.shape[0]), int(q_c.shape[1]), int(q_c.shape[2])
        hv, v_dim = int(v_c.shape[1]), int(v_c.shape[2])
        if total_tokens == 0:
            return (
                torch.empty_like(q_c) if need_q else None,
                torch.empty_like(k_c) if need_k else None,
                torch.empty_like(v_c) if need_v else None,
                torch.empty_like(g_c) if need_g else None,
                torch.empty_like(b_c) if need_b else None,
                None,
                None,
            )

        num_seqs = int(cu_arg.shape[0]) - 1
        bk = int(triton.next_power_of_2(k_dim))
        bv = min(KL0_GDN_BWD_BV, int(triton.next_power_of_2(v_dim)))
        nv_tiles = int(triton.cdiv(v_dim, bv))
        device = q_c.device

        dv_f32 = torch.empty((total_tokens, hv, v_dim), dtype=torch.float32, device=device)
        dk_part = torch.empty(
            (total_tokens, hv, nv_tiles, k_dim), dtype=torch.float32, device=device
        )
        dbeta_part = torch.empty((total_tokens, hv, nv_tiles), dtype=torch.float32, device=device)
        dg_diff = torch.empty((total_tokens, hv, nv_tiles), dtype=torch.float64, device=device)

        with torch.cuda.device(device):
            _kl0_gdn_bwd_dh_kernel[(num_seqs * hv, nv_tiles)](
                q_c,
                k_c,
                v_c,
                g_c,
                b_c,
                do,
                v_pred,
                delta,
                dv_f32,
                dk_part,
                dbeta_part,
                dg_diff,
                cu_arg,
                g_ctx.scale,
                hv,
                hk,
                k_dim,
                v_dim,
                q_c.stride(0),
                q_c.stride(1),
                q_c.stride(2),
                k_c.stride(0),
                k_c.stride(1),
                k_c.stride(2),
                v_c.stride(0),
                v_c.stride(1),
                v_c.stride(2),
                g_c.stride(0),
                g_c.stride(1),
                b_c.stride(0),
                b_c.stride(1),
                do.stride(0),
                do.stride(1),
                do.stride(2),
                v_pred.stride(0),
                v_pred.stride(1),
                v_pred.stride(2),
                delta.stride(0),
                delta.stride(1),
                delta.stride(2),
                dv_f32.stride(0),
                dv_f32.stride(1),
                dv_f32.stride(2),
                dk_part.stride(0),
                dk_part.stride(1),
                dk_part.stride(2),
                dk_part.stride(3),
                dbeta_part.stride(0),
                dbeta_part.stride(1),
                dbeta_part.stride(2),
                dg_diff.stride(0),
                dg_diff.stride(1),
                dg_diff.stride(2),
                BK=bk,
                BV=bv,
                num_warps=4,
            )

        dbeta = _sum_dim2_fixed(dbeta_part).to(b_c.dtype) if need_b else None
        del dbeta_part

        dq_part = torch.empty(
            (total_tokens, hv, nv_tiles, k_dim), dtype=torch.float32, device=device
        )
        with torch.cuda.device(device):
            _kl0_gdn_bwd_h_kernel[(num_seqs * hv, nv_tiles)](
                q_c,
                k_c,
                g_c,
                do,
                delta,
                dv_f32,
                dq_part,
                dk_part,
                dg_diff,
                cu_arg,
                g_ctx.scale,
                hv,
                hk,
                k_dim,
                v_dim,
                q_c.stride(0),
                q_c.stride(1),
                q_c.stride(2),
                k_c.stride(0),
                k_c.stride(1),
                k_c.stride(2),
                g_c.stride(0),
                g_c.stride(1),
                do.stride(0),
                do.stride(1),
                do.stride(2),
                delta.stride(0),
                delta.stride(1),
                delta.stride(2),
                dv_f32.stride(0),
                dv_f32.stride(1),
                dv_f32.stride(2),
                dq_part.stride(0),
                dq_part.stride(1),
                dq_part.stride(2),
                dq_part.stride(3),
                dk_part.stride(0),
                dk_part.stride(1),
                dk_part.stride(2),
                dk_part.stride(3),
                dg_diff.stride(0),
                dg_diff.stride(1),
                dg_diff.stride(2),
                BK=bk,
                BV=bv,
                num_warps=4,
            )

        dv = dv_f32.to(v_c.dtype) if need_v else None
        del dv_f32

        group = hv // hk
        dq = (
            _sum_dim2_fixed(_sum_dim2_fixed(dq_part).view(total_tokens, hk, group, k_dim)).to(
                q_c.dtype
            )
            if need_q
            else None
        )
        del dq_part
        dk = (
            _sum_dim2_fixed(_sum_dim2_fixed(dk_part).view(total_tokens, hk, group, k_dim)).to(
                k_c.dtype
            )
            if need_k
            else None
        )
        del dk_part

        dg: torch.Tensor | None = None
        if need_g:
            dg_step = _sum_dim2_fixed(dg_diff).contiguous()
            del dg_diff
            dg = torch.empty((total_tokens, hv), dtype=g_c.dtype, device=device)
            with torch.cuda.device(device):
                _kl0_gdn_dg_rev_cumsum_kernel[(num_seqs, hv)](
                    dg_step,
                    dg,
                    cu_arg,
                    dg_step.stride(0),
                    dg_step.stride(1),
                    dg.stride(0),
                    dg.stride(1),
                    num_warps=1,
                )
        return dq, dk, dv, dg, dbeta, None, None


def kl0_causal_conv1d(
    x: torch.Tensor,
    weight: torch.Tensor,
    cu_seqlens: torch.Tensor | None = None,
    *,
    use_silu: bool = True,
) -> torch.Tensor:
    """Runs fixed-order 4-tap FP32-accumulated causal depthwise conv1d + optional
    SiLU matching SGLang's KL0 GDN kernel bit for bit."""
    return cast(torch.Tensor, _Kl0CausalConv1dFn.apply(x, weight, cu_seqlens, use_silu))


def kl0_l2norm(x: torch.Tensor, eps: float = KL0_GDN_L2NORM_EPS) -> torch.Tensor:
    """Runs fixed-order FP32 L2 normalization over the last dimension."""
    return cast(torch.Tensor, _Kl0L2NormFn.apply(x, eps))


def kl0_gdn_recurrent(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    cu_seqlens: torch.Tensor | None = None,
    *,
    scale: float | None = None,
) -> torch.Tensor:
    """Runs fixed-order recurrent Gated DeltaNet with deterministic 2-pass
    Triton backward across unpacked and THD-packed inputs."""
    resolved_scale = float(int(q.shape[-1]) ** -0.5) if scale is None else scale
    return cast(
        torch.Tensor,
        _Kl0GdnRecurrentFn.apply(q, k, v, g, beta, cu_seqlens, resolved_scale),
    )


def _kl0_pre_gated_delta_rule(
    self: _GdnModuleLike,
    qkvzba: torch.Tensor,
    batch: int,
    seq_len: int,
    cp_size: int,
    cp_group: object,
    cu_seqlens_q: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    del cp_group
    assert cp_size == 1, f"KL0 GDN requires cp_size=1, got {cp_size}"
    qkvzba_bsd = qkvzba.transpose(0, 1)
    qkv, gate, beta, alpha = self._split_projection(qkvzba_bsd, batch, seq_len, cp_size)
    total_tokens = batch * seq_len
    if cu_seqlens_q is not None:
        assert batch == 1, "THD packing flattens batch into 1"
        cu_arg: torch.Tensor | None = cu_seqlens_q
    elif batch > 1 and seq_len > 0:
        cu_arg = torch.arange(
            0,
            total_tokens + 1,
            seq_len,
            dtype=torch.int32,
            device=qkv.device,
        )
    else:
        cu_arg = None

    qkv_2d = qkv.reshape(total_tokens, -1).contiguous()
    conv_w = self.conv1d.weight.squeeze(1)
    qkv_conv = kl0_causal_conv1d(qkv_2d, conv_w, cu_arg, use_silu=True)

    q_raw, k_raw, v_raw = torch.split(
        qkv_conv,
        [self.qk_dim_local_tp, self.qk_dim_local_tp, self.v_dim_local_tp],
        dim=-1,
    )
    hk = self.qk_dim_local_tp // self.key_head_dim
    hv = self.v_dim_local_tp // self.value_head_dim
    q = kl0_l2norm(q_raw.reshape(total_tokens, hk, self.key_head_dim)).view(
        batch, seq_len, hk, self.key_head_dim
    )
    k = kl0_l2norm(k_raw.reshape(total_tokens, hk, self.key_head_dim)).view(
        batch, seq_len, hk, self.key_head_dim
    )
    v = v_raw.reshape(batch, seq_len, hv, self.value_head_dim)
    g = -self.A_log.float().exp() * F.softplus(alpha.float() + self.dt_bias.float())
    b = beta.float().sigmoid()
    return q, k, v, gate, b, g


def _kl0_gated_delta_rule(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    cu_seqlens: torch.Tensor | None = None,
) -> tuple[torch.Tensor, None]:
    assert initial_state is None and not output_final_state, (
        "KL0 Megatron GDN training does not use recurrent state carry"
    )
    assert not use_qk_l2norm_in_kernel, "KL0 GDN applies L2 norm before gated_delta_rule"
    batch, seq_len, hk, k_dim = (
        int(q.shape[0]),
        int(q.shape[1]),
        int(q.shape[2]),
        int(q.shape[3]),
    )
    hv, v_dim = int(v.shape[2]), int(v.shape[3])
    total_tokens = batch * seq_len
    if cu_seqlens is not None:
        assert batch == 1, "THD packing flattens batch into 1"
        cu_arg: torch.Tensor | None = cu_seqlens
    elif batch > 1 and seq_len > 0:
        cu_arg = torch.arange(0, total_tokens + 1, seq_len, dtype=torch.int32, device=q.device)
    else:
        cu_arg = None
    out = kl0_gdn_recurrent(
        q.reshape(total_tokens, hk, k_dim),
        k.reshape(total_tokens, hk, k_dim),
        v.reshape(total_tokens, hv, v_dim),
        g.reshape(total_tokens, hv),
        beta.reshape(total_tokens, hv),
        cu_arg,
    )
    return out.view(batch, seq_len, hv, v_dim), None


def _run_chunked_no_grad_gdn(
    gdn: _GdnModuleLike,
    hidden_states: torch.Tensor,
    *,
    chunk_tokens: int,
) -> torch.Tensor:
    """Streams a long single-sequence no-grad GDN forward in `chunk_tokens`
    slices while carrying exact conv1d and FP32 SSM state across boundaries."""
    seq_len = int(hidden_states.shape[0])
    device = hidden_states.device
    hk = gdn.qk_dim_local_tp // gdn.key_head_dim
    hv = gdn.v_dim_local_tp // gdn.value_head_dim
    k_dim = gdn.key_head_dim
    v_dim = gdn.value_head_dim
    conv_dim = 2 * gdn.qk_dim_local_tp + gdn.v_dim_local_tp
    conv_w = gdn.conv1d.weight.squeeze(1).contiguous()
    conv_state = torch.zeros(
        (1, conv_dim, KL0_GDN_CONV_WIDTH - 1), dtype=hidden_states.dtype, device=device
    )
    ssm_state = torch.zeros((1, hv, v_dim, k_dim), dtype=torch.float32, device=device)
    slot_zero = torch.zeros((1,), dtype=torch.int32, device=device)
    has_init = torch.ones((1,), dtype=torch.int8, device=device)
    out = torch.empty_like(hidden_states)
    a_log_exp = gdn.A_log.float().exp()
    dt_bias_f = gdn.dt_bias.float()
    scale = float(k_dim**-0.5)

    for lo in range(0, seq_len, chunk_tokens):
        hi = min(lo + chunk_tokens, seq_len)
        c_len = hi - lo
        qkvzba, _ = gdn.in_proj(hidden_states[lo:hi])
        qkv, gate, beta, alpha = gdn._split_projection(qkvzba.transpose(0, 1), 1, c_len, 1)
        del qkvzba
        qkv_2d = qkv.reshape(c_len, conv_dim).contiguous()
        del qkv
        cu_c = torch.tensor([0, c_len], dtype=torch.int32, device=device)
        qkv_conv = kl0_causal_conv1d_fwd(
            qkv_2d,
            conv_w,
            cu_c,
            conv_states=conv_state,
            cache_indices=slot_zero,
            has_initial_state=has_init,
            decode_only=False,
            use_silu=True,
        )
        del qkv_2d
        q_raw, k_raw, v_raw = torch.split(
            qkv_conv,
            [gdn.qk_dim_local_tp, gdn.qk_dim_local_tp, gdn.v_dim_local_tp],
            dim=-1,
        )
        q_c = _kl0_l2norm_fwd(q_raw.reshape(c_len, hk, k_dim)).contiguous()
        k_c = _kl0_l2norm_fwd(k_raw.reshape(c_len, hk, k_dim)).contiguous()
        v_c = v_raw.reshape(c_len, hv, v_dim).contiguous()
        del qkv_conv, q_raw, k_raw, v_raw
        g_c = (-a_log_exp * F.softplus(alpha.float() + dt_bias_f)).reshape(c_len, hv)
        b_c = beta.float().sigmoid().reshape(c_len, hv).contiguous()
        del alpha, beta
        core_out = kl0_gdn_recurrent_fwd(
            q_c,
            k_c,
            v_c,
            g_c,
            b_c,
            cu_c,
            ssm_states=ssm_state,
            cache_indices=slot_zero,
            has_initial_state=has_init,
            decode_only=False,
            scale=scale,
        )
        del q_c, k_c, v_c, g_c, b_c
        norm_out = (
            gdn._apply_gated_norm(core_out.unsqueeze(0), gate)
            .reshape(1, c_len, -1)
            .transpose(0, 1)
            .contiguous()
        )
        del core_out, gate
        chunk_out, chunk_bias = gdn.out_proj(norm_out)
        assert chunk_bias is None, "KL0 chunked GDN requires bias-free out_proj"
        out[lo:hi].copy_(chunk_out)
        del norm_out, chunk_out
    return out


def install_kl0_gdn(
    chunks: Sequence[torch.nn.Module],
    directory: Path,
    layer_prefix: str,
    *,
    layer_index_divisor: int = 1,
    chunk_tokens: int = _KL0_GDN_NO_GRAD_CHUNK_TOKENS,
) -> int:
    """Installs exact KL0 recurrent GDN kernels and exact HF `out_norm` / `A_log`
    weights on every `GatedDeltaNet` module in `chunks`."""
    if not _HAVE_TRITON:
        raise RuntimeError("KL0 GDN requires Triton")
    from safetensors import safe_open

    from megatron.core.ssm.gated_delta_net import GatedDeltaNet

    shard_map = index_safetensors_shards(directory)

    def load_tensor(tensor_name: str) -> torch.Tensor:
        shard_path = shard_map.get(tensor_name)
        if shard_path is None:
            raise ValueError(f"{directory}: HF tensor {tensor_name!r} missing from safetensors")
        with safe_open(str(shard_path), framework="pt", device="cpu") as sf:
            return cast(torch.Tensor, sf.get_tensor(tensor_name))

    patched = 0
    for chunk in chunks:
        for mod_name, module in chunk.named_modules():
            if not isinstance(module, GatedDeltaNet):
                continue
            gdn = cast(_GdnModuleLike, module)
            if getattr(gdn.forward, "_metrl_kl0", False):
                patched += 1
                continue
            if gdn.conv_kernel_dim != KL0_GDN_CONV_WIDTH:
                raise ValueError(
                    f"KL0 GDN requires conv_kernel_dim={KL0_GDN_CONV_WIDTH}, "
                    f"got {gdn.conv_kernel_dim} on {mod_name!r}"
                )
            if gdn.conv_bias:
                raise ValueError(f"KL0 GDN requires bias-free conv1d on {mod_name!r}")
            if gdn.activation not in ("silu", "swish"):
                raise ValueError(
                    f"KL0 GDN requires SiLU conv1d activation, "
                    f"got {gdn.activation!r} on {mod_name!r}"
                )
            if gdn.config.sequence_parallel:
                raise ValueError(f"KL0 GDN does not support sequence_parallel on {mod_name!r}")
            match = _LAYER_RE.search(mod_name)
            if match is None:
                raise ValueError(f"cannot determine HF layer index for GDN module {mod_name!r}")
            hf_layer_idx = int(match.group(1)) // layer_index_divisor
            hf_norm_name = f"{layer_prefix}.{hf_layer_idx}.linear_attn.norm.weight"
            w_hf = load_tensor(hf_norm_name)
            # Megatron-Bridge converts standard `linear_attn.norm.weight` via BF16
            # `w - 1.0`, losing mantissa bits for small weights; restore exact HF weight.
            gdn.out_norm.zero_centered_gamma = False
            gdn.out_norm.weight.data.copy_(
                w_hf.to(device=gdn.out_norm.weight.device, dtype=gdn.out_norm.weight.dtype)
            )
            # SGLang stores `A_log` in FP32 while Megatron allocates it in `params_dtype`
            # (BF16); reload the frozen HF tensor in FP32 so real FP32 checkpoints match.
            hf_a_log_name = f"{layer_prefix}.{hf_layer_idx}.linear_attn.A_log"
            a_log_hf = load_tensor(hf_a_log_name)
            gdn.A_log = torch.nn.Parameter(
                a_log_hf.to(device=gdn.A_log.device, dtype=torch.float32),
                requires_grad=False,
            )
            gdn.gdn_pre_gated_delta_rule_fusion = False
            gdn.config.gdn_pre_gated_delta_rule_fusion = False
            gdn.config.gdn_gated_output_norm_fusion = False
            gdn.pre_gated_delta_rule = types.MethodType(_kl0_pre_gated_delta_rule, gdn)
            gdn.gated_delta_rule = _kl0_gated_delta_rule
            orig_gdn_fwd = gdn.forward

            def _chunked_no_grad_gdn_forward(
                self: _GdnModuleLike,
                hidden_states: torch.Tensor,
                attention_mask: object = None,
                inference_context: object = None,
                packed_seq_params: object = None,
                sequence_len_offset: object = None,
                *,
                inference_params: object = None,
                _orig: Callable[..., tuple[torch.Tensor, torch.Tensor | None]] = orig_gdn_fwd,
                _chunk: int = chunk_tokens,
                **kwargs: object,
            ) -> tuple[torch.Tensor, torch.Tensor | None]:
                seq_len = int(hidden_states.shape[0])
                batch = int(hidden_states.shape[1])
                if (
                    torch.is_grad_enabled()
                    or seq_len <= _chunk
                    or batch != 1
                    or packed_seq_params is not None
                    or inference_context is not None
                    or inference_params is not None
                ):
                    return _orig(
                        hidden_states,
                        attention_mask,
                        inference_context=inference_context,
                        packed_seq_params=packed_seq_params,
                        sequence_len_offset=sequence_len_offset,
                        inference_params=inference_params,
                        **kwargs,
                    )
                return _run_chunked_no_grad_gdn(self, hidden_states, chunk_tokens=_chunk), None

            cast(_Kl0Marker, _chunked_no_grad_gdn_forward)._metrl_kl0 = True
            gdn.forward = types.MethodType(_chunked_no_grad_gdn_forward, gdn)
            patched += 1
    if patched:
        _LOG.info("installed KL0 recurrent GDN kernels on %d layer(s)", patched)
    return patched
