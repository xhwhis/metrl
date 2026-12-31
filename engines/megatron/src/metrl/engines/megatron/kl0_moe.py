"""Fixed-tile batch-invariant Triton grouped GEMM autograd wrappers for Megatron MoE KL0.

Forward and input-gradient (`dX`) GEMMs delegate to the shared
`metrl.kl0.moe` `(64, 128, 64)` Triton kernel so Megatron and SGLang
match bit for bit across all token counts, expert occupancies, and LoRA ranks.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, cast

import torch
from metrl.kl0.moe import build_tiles_from_base_offs, run_grouped_gemm

try:
    import triton
    import triton.language as tl

    _HAVE_TRITON = True
except ImportError:
    _HAVE_TRITON = False

_DW_BLOCK_M = 64
_DW_BLOCK_N = 64
_DW_BLOCK_K = 64

__all__ = [
    "frozen_kl0_grouped_mm",
    "kl0_grouped_mm",
    "trainable_kl0_grouped_mm",
]


class _GradCtx(Protocol):
    needs_input_grad: Sequence[bool]
    saved_tensors: tuple[torch.Tensor, ...]

    def save_for_backward(self, *tensors: torch.Tensor) -> None: ...


class _FrozenKL0Ctx(_GradCtx, Protocol):
    weight: torch.Tensor


if _HAVE_TRITON:

    @triton.jit
    def _grouped_dw_kernel(
        x_ptr: tl.tensor,
        dy_ptr: tl.tensor,
        dw_ptr: tl.tensor,
        base_offs_ptr: tl.tensor,
        N: int,
        K: int,
        stride_xm: int,
        stride_xk: int,
        stride_dym: int,
        stride_dyn: int,
        stride_dwe: int,
        stride_dwn: int,
        stride_dwk: int,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ) -> None:
        pid_nk = tl.program_id(0).to(tl.int64)
        e = tl.program_id(1)
        num_k_tiles = tl.cdiv(K, BLOCK_K)
        pid_n = (pid_nk // num_k_tiles).to(tl.int32)
        pid_k = (pid_nk % num_k_tiles).to(tl.int32)

        start = tl.load(base_offs_ptr + e).to(tl.int64)
        end = tl.load(base_offs_ptr + e + 1).to(tl.int64)
        count = end - start

        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
        valid_n = offs_n < N
        valid_k = offs_k < K
        offs_n_i64 = offs_n.to(tl.int64)
        offs_k_i64 = offs_k.to(tl.int64)

        acc = tl.zeros((BLOCK_N, BLOCK_K), dtype=tl.float32)
        offs_m_base = tl.arange(0, BLOCK_M).to(tl.int64)
        for m_off in range(0, count, BLOCK_M):
            offs_m = m_off + offs_m_base
            valid_m = offs_m < count
            rows = start + offs_m
            dy_t = tl.load(
                dy_ptr + rows[None, :] * stride_dym + offs_n_i64[:, None] * stride_dyn,
                mask=valid_n[:, None] & valid_m[None, :],
                other=0.0,
            )
            x_tile = tl.load(
                x_ptr + rows[:, None] * stride_xm + offs_k_i64[None, :] * stride_xk,
                mask=valid_m[:, None] & valid_k[None, :],
                other=0.0,
            )
            acc = tl.dot(dy_t, x_tile, acc)

        tl.store(
            dw_ptr
            + e.to(tl.int64) * stride_dwe
            + offs_n_i64[:, None] * stride_dwn
            + offs_k_i64[None, :] * stride_dwk,
            acc.to(dw_ptr.dtype.element_ty),
            mask=valid_n[:, None] & valid_k[None, :],
        )


def kl0_grouped_mm(x: torch.Tensor, weight: torch.Tensor, base_offs: torch.Tensor) -> torch.Tensor:
    """Computes batch-invariant grouped GEMM `y_e = x_e @ weight[e].T` for
    expert token ranges given by `base_offs` (`[E + 1] int64`) with zero CPU
    synchronization."""
    if not _HAVE_TRITON:
        raise RuntimeError("kl0_grouped_mm requires Triton")
    if not (x.is_cuda and weight.is_cuda and base_offs.is_cuda):
        raise ValueError("kl0_grouped_mm requires CUDA tensors")
    if x.ndim != 2 or weight.ndim != 3 or base_offs.ndim != 1:
        raise ValueError(
            f"kl0_grouped_mm expects 2D x, 3D weight, 1D base_offs; "
            f"got {tuple(x.shape)}, {tuple(weight.shape)}, {tuple(base_offs.shape)}"
        )
    num_tokens, in_features = int(x.shape[0]), int(x.shape[1])
    num_experts, out_features, weight_in = (
        int(weight.shape[0]),
        int(weight.shape[1]),
        int(weight.shape[2]),
    )
    if num_experts <= 0 or int(base_offs.shape[0]) != num_experts + 1 or in_features != weight_in:
        raise ValueError(
            f"kl0_grouped_mm shape mismatch: x={tuple(x.shape)}, "
            f"weight={tuple(weight.shape)}, base_offs={tuple(base_offs.shape)}"
        )
    if x.dtype is not weight.dtype:
        raise ValueError(f"kl0_grouped_mm dtype mismatch: x={x.dtype}, weight={weight.dtype}")
    if num_tokens == 0 or out_features == 0:
        return torch.empty((num_tokens, out_features), dtype=x.dtype, device=x.device)
    if in_features == 0:
        return torch.zeros((num_tokens, out_features), dtype=x.dtype, device=x.device)

    tiles = build_tiles_from_base_offs(base_offs, num_tokens)
    return run_grouped_gemm(x, weight, tiles, num_tokens)


class _FrozenKL0GroupedMM(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: object,
        x: torch.Tensor,
        weight: torch.Tensor,
        base_offs: torch.Tensor,
    ) -> torch.Tensor:
        f_ctx = cast(_FrozenKL0Ctx, ctx)
        f_ctx.weight = weight
        f_ctx.save_for_backward(base_offs)
        return kl0_grouped_mm(x, weight, base_offs)

    @staticmethod
    def backward(
        ctx: object,
        *grad_outputs: torch.Tensor,
    ) -> tuple[torch.Tensor | None, None, None]:
        f_ctx = cast(_FrozenKL0Ctx, ctx)
        if not f_ctx.needs_input_grad[0]:
            return None, None, None
        (base_offs,) = f_ctx.saved_tensors
        weight = f_ctx.weight
        in_f = int(weight.shape[2])
        grad_out = grad_outputs[0]
        if grad_out.dtype is not weight.dtype:
            grad_out = grad_out.to(dtype=weight.dtype)
        if not grad_out.is_contiguous():
            grad_out = grad_out.contiguous()
        if int(grad_out.shape[0]) == 0:
            return (
                torch.empty((0, in_f), dtype=grad_out.dtype, device=grad_out.device),
                None,
                None,
            )
        grad_x = kl0_grouped_mm(grad_out, weight.transpose(-2, -1), base_offs)
        return grad_x, None, None


class _TrainableKL0GroupedMM(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: object,
        x: torch.Tensor,
        weight: torch.Tensor,
        base_offs: torch.Tensor,
    ) -> torch.Tensor:
        x_contig = x if x.is_contiguous() else x.contiguous()
        out = kl0_grouped_mm(x_contig, weight, base_offs)
        t_ctx = cast(_GradCtx, ctx)
        t_ctx.save_for_backward(x_contig, weight, base_offs)
        return out

    @staticmethod
    def backward(
        ctx: object,
        *grad_outputs: torch.Tensor,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, None]:
        t_ctx = cast(_GradCtx, ctx)
        need_x = t_ctx.needs_input_grad[0]
        need_w = t_ctx.needs_input_grad[1]
        if not need_x and not need_w:
            return None, None, None
        x_contig, weight, base_offs = t_ctx.saved_tensors
        num_experts, out_f, in_f = (
            int(weight.shape[0]),
            int(weight.shape[1]),
            int(weight.shape[2]),
        )
        grad_out = grad_outputs[0]
        if grad_out.dtype is not weight.dtype:
            grad_out = grad_out.to(dtype=weight.dtype)
        if not grad_out.is_contiguous():
            grad_out = grad_out.contiguous()
        if int(grad_out.shape[0]) == 0:
            grad_x = (
                torch.empty((0, in_f), dtype=grad_out.dtype, device=grad_out.device)
                if need_x
                else None
            )
            grad_w = (
                torch.zeros((num_experts, out_f, in_f), dtype=weight.dtype, device=weight.device)
                if need_w
                else None
            )
            return grad_x, grad_w, None

        grad_x = kl0_grouped_mm(grad_out, weight.transpose(-2, -1), base_offs) if need_x else None
        grad_w: torch.Tensor | None = None
        if need_w:
            if not _HAVE_TRITON:
                raise RuntimeError("_grouped_dw_kernel requires Triton")
            grad_w = torch.empty(
                (num_experts, out_f, in_f), dtype=weight.dtype, device=weight.device
            )
            if grad_w.numel() > 0:
                base_offs_i64 = (
                    base_offs
                    if base_offs.dtype is torch.int64 and base_offs.is_contiguous()
                    else base_offs.to(dtype=torch.int64).contiguous()
                )
                grid = (
                    triton.cdiv(out_f, _DW_BLOCK_N) * triton.cdiv(in_f, _DW_BLOCK_K),
                    num_experts,
                )
                with torch.cuda.device(x_contig.device):
                    _grouped_dw_kernel[grid](
                        x_contig,
                        grad_out,
                        grad_w,
                        base_offs_i64,
                        out_f,
                        in_f,
                        x_contig.stride(0),
                        x_contig.stride(1),
                        grad_out.stride(0),
                        grad_out.stride(1),
                        grad_w.stride(0),
                        grad_w.stride(1),
                        grad_w.stride(2),
                        BLOCK_M=_DW_BLOCK_M,
                        BLOCK_N=_DW_BLOCK_N,
                        BLOCK_K=_DW_BLOCK_K,
                        num_warps=4,
                        num_stages=2,
                    )
        return grad_x, grad_w, None


def frozen_kl0_grouped_mm(
    x: torch.Tensor,
    weight: torch.Tensor,
    base_offs: torch.Tensor,
) -> torch.Tensor:
    """Runs batch-invariant frozen grouped GEMM with autograd `dX` support."""
    return cast(torch.Tensor, _FrozenKL0GroupedMM.apply(x, weight, base_offs))


def trainable_kl0_grouped_mm(
    x: torch.Tensor,
    weight: torch.Tensor,
    base_offs: torch.Tensor,
) -> torch.Tensor:
    """Runs batch-invariant trainable grouped GEMM with autograd `dX` and `dW`
    support for arbitrary ranks."""
    return cast(torch.Tensor, _TrainableKL0GroupedMM.apply(x, weight, base_offs))
