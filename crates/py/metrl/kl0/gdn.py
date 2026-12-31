"""Shared fixed-order KL0 Triton kernels for Gated DeltaNet (GDN).

Both Megatron (`metrl.engines.megatron.kl0_gdn`) and SGLang
(`metrl.engines.sglang.kl0.gdn`) call these exact forward kernels so 4-tap FP32
causal conv1d, L2 norm, and FP32-state recurrent delta rule match bit for bit
across training, chunked eval, prefill, and decode.
"""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl

    _HAVE_TRITON = True
except ImportError:
    _HAVE_TRITON = False

KL0_GDN_BV = 4
KL0_GDN_CONV_WIDTH = 4
KL0_GDN_L2NORM_EPS = 1e-6
KL0_GDN_TRACK_CHUNK_SIZE = 64


if _HAVE_TRITON:

    @triton.jit
    def _kl0_causal_conv1d_fwd_kernel(
        x_ptr: tl.tensor,
        w_ptr: tl.tensor,
        out_ptr: tl.tensor,
        conv_state_ptr: tl.tensor,
        cu_seqlens_ptr: tl.tensor,
        cache_indices_ptr: tl.tensor,
        has_init_ptr: tl.tensor,
        D: int,
        stride_xt: int,
        stride_xd: int,
        stride_wd: int,
        stride_wk: int,
        stride_out_t: int,
        stride_od: int,
        stride_cs_slot: int,
        stride_cs_d: int,
        stride_cs_w: int,
        BD: tl.constexpr,
        HAS_STATE: tl.constexpr,
        DECODE_ONLY: tl.constexpr,
        USE_SILU: tl.constexpr,
    ) -> None:
        i_n = tl.program_id(0).to(tl.int64)
        i_d = tl.program_id(1)
        offs_d = i_d * BD + tl.arange(0, BD)
        m_d = offs_d < D
        od64 = offs_d.to(tl.int64)

        if DECODE_ONLY:
            bos = i_n
            seq_len = 1
        else:
            bos = tl.load(cu_seqlens_ptr + i_n).to(tl.int64)
            eos = tl.load(cu_seqlens_ptr + i_n + 1).to(tl.int64)
            seq_len = (eos - bos).to(tl.int32)

        if HAS_STATE:
            slot = tl.load(cache_indices_ptr + i_n).to(tl.int64)
            valid_slot = slot >= 0
            use_init = (
                valid_slot if DECODE_ONLY else valid_slot & (tl.load(has_init_ptr + i_n) != 0)
            )
        else:
            slot = 0
            valid_slot = False
            use_init = False

        if HAS_STATE and DECODE_ONLY and not valid_slot:
            tl.store(
                out_ptr + bos * stride_out_t + od64 * stride_od,
                tl.zeros([BD], dtype=tl.float32).to(out_ptr.dtype.element_ty),
                mask=m_d,
            )
            return

        w0 = tl.load(w_ptr + od64 * stride_wd + 0 * stride_wk, mask=m_d, other=0.0).to(tl.float32)
        w1 = tl.load(w_ptr + od64 * stride_wd + 1 * stride_wk, mask=m_d, other=0.0).to(tl.float32)
        w2 = tl.load(w_ptr + od64 * stride_wd + 2 * stride_wk, mask=m_d, other=0.0).to(tl.float32)
        w3 = tl.load(w_ptr + od64 * stride_wd + 3 * stride_wk, mask=m_d, other=0.0).to(tl.float32)

        if HAS_STATE and use_init:
            cs_base = conv_state_ptr + slot * stride_cs_slot + od64 * stride_cs_d
            s0 = tl.load(cs_base + 0 * stride_cs_w, mask=m_d, other=0.0).to(tl.float32)
            s1 = tl.load(cs_base + 1 * stride_cs_w, mask=m_d, other=0.0).to(tl.float32)
            s2 = tl.load(cs_base + 2 * stride_cs_w, mask=m_d, other=0.0).to(tl.float32)
        else:
            s0 = tl.zeros([BD], dtype=tl.float32)
            s1 = tl.zeros([BD], dtype=tl.float32)
            s2 = tl.zeros([BD], dtype=tl.float32)

        for step in range(0, seq_len):
            t = bos + step
            xt = tl.load(x_ptr + t * stride_xt + od64 * stride_xd, mask=m_d, other=0.0).to(
                tl.float32
            )
            acc = s0 * w0 + s1 * w1 + s2 * w2 + xt * w3
            val = acc * tl.sigmoid(acc) if USE_SILU else acc
            tl.store(
                out_ptr + t * stride_out_t + od64 * stride_od,
                val.to(out_ptr.dtype.element_ty),
                mask=m_d,
            )
            s0 = s1
            s1 = s2
            s2 = xt

        if HAS_STATE and valid_slot:
            cs_base = conv_state_ptr + slot * stride_cs_slot + od64 * stride_cs_d
            tl.store(cs_base + 0 * stride_cs_w, s0.to(conv_state_ptr.dtype.element_ty), mask=m_d)
            tl.store(cs_base + 1 * stride_cs_w, s1.to(conv_state_ptr.dtype.element_ty), mask=m_d)
            tl.store(cs_base + 2 * stride_cs_w, s2.to(conv_state_ptr.dtype.element_ty), mask=m_d)

    @triton.jit
    def _kl0_l2norm_fwd_kernel(
        x_ptr: tl.tensor,
        out_ptr: tl.tensor,
        N_ROWS: int,
        D: int,
        stride_xr: int,
        stride_xd: int,
        stride_or: int,
        stride_od: int,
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
        inv = tl.rsqrt(tl.sum(x * x, axis=0) + eps)
        y = x * inv
        tl.store(
            out_ptr + row * stride_or + o64 * stride_od,
            y.to(out_ptr.dtype.element_ty),
            mask=m,
        )

    @triton.jit
    def _kl0_gdn_recurrent_fwd_kernel(
        q_ptr: tl.tensor,
        k_ptr: tl.tensor,
        v_ptr: tl.tensor,
        g_ptr: tl.tensor,
        beta_ptr: tl.tensor,
        out_ptr: tl.tensor,
        v_pred_ptr: tl.tensor,
        delta_ptr: tl.tensor,
        ssm_state_ptr: tl.tensor,
        cu_seqlens_ptr: tl.tensor,
        cache_indices_ptr: tl.tensor,
        has_init_ptr: tl.tensor,
        track_state_ptr: tl.tensor,
        track_chunk_idx_ptr: tl.tensor,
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
        stride_out_t: int,
        stride_oh: int,
        stride_od: int,
        stride_vpt: int,
        stride_vph: int,
        stride_vpd: int,
        stride_dt: int,
        stride_dh: int,
        stride_dd: int,
        stride_ss_slot: int,
        stride_ss_h: int,
        stride_ss_v: int,
        stride_ss_k: int,
        stride_ts_seq: int,
        stride_ts_h: int,
        stride_ts_v: int,
        stride_ts_k: int,
        BK: tl.constexpr,
        BV: tl.constexpr,
        HAS_STATE: tl.constexpr,
        DECODE_ONLY: tl.constexpr,
        TRACK_STATE: tl.constexpr,
        SAVE_BWD: tl.constexpr,
        TRACK_CHUNK_SIZE: tl.constexpr,
    ) -> None:
        i_sh = tl.program_id(0).to(tl.int64)
        i_v = tl.program_id(1)
        i_n = i_sh // HV
        i_hv = i_sh % HV
        i_hk = i_hv // (HV // HK)

        if DECODE_ONLY:
            bos = i_n
            seq_len = 1
        else:
            bos = tl.load(cu_seqlens_ptr + i_n).to(tl.int64)
            eos = tl.load(cu_seqlens_ptr + i_n + 1).to(tl.int64)
            seq_len = (eos - bos).to(tl.int32)

        if HAS_STATE:
            slot = tl.load(cache_indices_ptr + i_n).to(tl.int64)
            valid_slot = slot >= 0
            use_init = (
                valid_slot if DECODE_ONLY else valid_slot & (tl.load(has_init_ptr + i_n) != 0)
            )
        else:
            slot = 0
            valid_slot = False
            use_init = False

        offs_k = tl.arange(0, BK)
        offs_v = i_v * BV + tl.arange(0, BV)
        m_k = offs_k < K
        m_v = offs_v < V
        ok64 = offs_k.to(tl.int64)
        ov64 = offs_v.to(tl.int64)
        m_vk = m_v[:, None] & m_k[None, :]

        if HAS_STATE and DECODE_ONLY and not valid_slot:
            tl.store(
                out_ptr + bos * stride_out_t + i_hv * stride_oh + ov64 * stride_od,
                tl.zeros([BV], dtype=tl.float32).to(out_ptr.dtype.element_ty),
                mask=m_v,
            )
            return

        if HAS_STATE and use_init:
            s_ptrs = (
                ssm_state_ptr
                + slot * stride_ss_slot
                + i_hv * stride_ss_h
                + ov64[:, None] * stride_ss_v
                + ok64[None, :] * stride_ss_k
            )
            b_h = tl.load(s_ptrs, mask=m_vk, other=0.0).to(tl.float32)
        else:
            b_h = tl.zeros([BV, BK], dtype=tl.float32)

        if TRACK_STATE:
            track_c = tl.load(track_chunk_idx_ptr + i_n).to(tl.int32)
            track_step = track_c * TRACK_CHUNK_SIZE
        else:
            track_c = -1
            track_step = -1

        for step in range(0, seq_len):
            if TRACK_STATE and track_c >= 0 and step == track_step:
                t_ptrs = (
                    track_state_ptr
                    + i_n * stride_ts_seq
                    + i_hv * stride_ts_h
                    + ov64[:, None] * stride_ts_v
                    + ok64[None, :] * stride_ts_k
                )
                tl.store(t_ptrs, b_h, mask=m_vk)
            t = bos + step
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

            b_h = b_h * g_t
            v_pred = tl.sum(b_h * k_t[None, :], axis=1)
            delta = (v_t - v_pred) * b_t
            b_h = b_h + delta[:, None] * k_t[None, :]
            o_t = tl.sum(b_h * q_t[None, :], axis=1)
            tl.store(
                out_ptr + t * stride_out_t + i_hv * stride_oh + ov64 * stride_od,
                o_t.to(out_ptr.dtype.element_ty),
                mask=m_v,
            )
            if SAVE_BWD:
                tl.store(
                    v_pred_ptr + t * stride_vpt + i_hv * stride_vph + ov64 * stride_vpd,
                    v_pred,
                    mask=m_v,
                )
                tl.store(
                    delta_ptr + t * stride_dt + i_hv * stride_dh + ov64 * stride_dd,
                    delta,
                    mask=m_v,
                )

        if HAS_STATE and valid_slot:
            s_ptrs = (
                ssm_state_ptr
                + slot * stride_ss_slot
                + i_hv * stride_ss_h
                + ov64[:, None] * stride_ss_v
                + ok64[None, :] * stride_ss_k
            )
            tl.store(s_ptrs, b_h.to(ssm_state_ptr.dtype.element_ty), mask=m_vk)


def kl0_causal_conv1d_fwd(
    x: torch.Tensor,
    weight: torch.Tensor,
    cu_seqlens: torch.Tensor | None = None,
    *,
    conv_states: torch.Tensor | None = None,
    cache_indices: torch.Tensor | None = None,
    has_initial_state: torch.Tensor | None = None,
    decode_only: bool = False,
    use_silu: bool = True,
) -> torch.Tensor:
    """Runs fixed-order 4-tap FP32 causal depthwise conv1d (+ optional SiLU)."""
    if not _HAVE_TRITON:
        raise RuntimeError("kl0_causal_conv1d_fwd requires Triton")
    total_tokens, channels = int(x.shape[0]), int(x.shape[1])
    assert tuple(weight.shape) == (channels, KL0_GDN_CONV_WIDTH), (
        f"KL0 causal conv1d expects weight {(channels, KL0_GDN_CONV_WIDTH)}, "
        f"got {tuple(weight.shape)}"
    )
    out = torch.empty_like(x)
    if total_tokens == 0 or channels == 0:
        return out
    if decode_only:
        num_seqs = total_tokens
        cu_arg = x
    else:
        if cu_seqlens is None:
            cu_arg = torch.tensor([0, total_tokens], dtype=torch.int32, device=x.device)
            num_seqs = 1
        else:
            cu_arg = cu_seqlens.to(device=x.device, dtype=torch.int32).contiguous()
            num_seqs = int(cu_arg.shape[0]) - 1
    has_state = conv_states is not None
    if has_state:
        assert conv_states is not None, "conv_states required when has_state is True"
        if (
            conv_states.ndim != 3
            or int(conv_states.shape[1]) != channels
            or int(conv_states.shape[2]) < KL0_GDN_CONV_WIDTH - 1
        ):
            raise ValueError(
                f"KL0 conv_states expects [slots, {channels}, >={KL0_GDN_CONV_WIDTH - 1}], "
                f"got {tuple(conv_states.shape)}"
            )
        if cache_indices is None:
            raise ValueError("KL0 causal conv1d with conv_states requires cache_indices")
        ci_arg = cache_indices.to(device=x.device, dtype=torch.int32).contiguous()
        if decode_only:
            hi_arg = ci_arg
        else:
            if has_initial_state is None:
                raise ValueError(
                    "KL0 causal conv1d extend with conv_states requires has_initial_state"
                )
            hi_arg = has_initial_state.to(device=x.device, dtype=torch.int8).contiguous()
        cs_arg = conv_states
    else:
        cs_arg = x
        ci_arg = x
        hi_arg = x
    bd = 128
    with torch.cuda.device(x.device):
        _kl0_causal_conv1d_fwd_kernel[(num_seqs, triton.cdiv(channels, bd))](
            x,
            weight,
            out,
            cs_arg,
            cu_arg,
            ci_arg,
            hi_arg,
            channels,
            x.stride(0),
            x.stride(1),
            weight.stride(0),
            weight.stride(1),
            out.stride(0),
            out.stride(1),
            conv_states.stride(0) if conv_states is not None else 0,
            conv_states.stride(1) if conv_states is not None else 0,
            conv_states.stride(2) if conv_states is not None else 0,
            BD=bd,
            HAS_STATE=has_state,
            DECODE_ONLY=decode_only,
            USE_SILU=use_silu,
            num_warps=4,
        )
    return out


def kl0_l2norm(x: torch.Tensor, eps: float = KL0_GDN_L2NORM_EPS) -> torch.Tensor:
    """Runs fixed-order FP32 L2 normalization along the last dimension."""
    if not _HAVE_TRITON:
        raise RuntimeError("kl0_l2norm requires Triton")
    orig_shape = x.shape
    dim = int(orig_shape[-1])
    x2 = x.reshape(-1, dim)
    out = torch.empty_like(x2)
    n_rows = int(x2.shape[0])
    if n_rows > 0 and dim > 0:
        bd = int(triton.next_power_of_2(dim))
        with torch.cuda.device(x.device):
            _kl0_l2norm_fwd_kernel[(n_rows,)](
                x2,
                out,
                n_rows,
                dim,
                x2.stride(0),
                x2.stride(1),
                out.stride(0),
                out.stride(1),
                eps,
                BD=bd,
                num_warps=4,
            )
    return out.reshape(orig_shape)


def _launch_gdn_recurrent_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    cu_seqlens: torch.Tensor | None,
    *,
    ssm_states: torch.Tensor | None,
    cache_indices: torch.Tensor | None,
    has_initial_state: torch.Tensor | None,
    decode_only: bool,
    track_state: torch.Tensor | None,
    track_chunk_idx: torch.Tensor | None,
    save_bwd: bool,
    scale: float | None,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    if not _HAVE_TRITON:
        raise RuntimeError("kl0_gdn_recurrent_fwd requires Triton")
    total_tokens, hk, k_dim = int(q.shape[0]), int(q.shape[1]), int(q.shape[2])
    hv, v_dim = int(v.shape[1]), int(v.shape[2])
    assert hv % hk == 0, f"GDN HV ({hv}) must be divisible by HK ({hk})"
    out = torch.empty_like(v)
    v_pred = (
        torch.empty((total_tokens, hv, v_dim), dtype=torch.float32, device=v.device)
        if save_bwd
        else None
    )
    delta = (
        torch.empty((total_tokens, hv, v_dim), dtype=torch.float32, device=v.device)
        if save_bwd
        else None
    )
    if total_tokens == 0 or hv == 0 or v_dim == 0 or k_dim == 0:
        return out, v_pred, delta

    resolved_scale = float(k_dim**-0.5) if scale is None else scale
    if decode_only:
        num_seqs = total_tokens
        cu_arg = q
    else:
        if cu_seqlens is None:
            cu_arg = torch.tensor([0, total_tokens], dtype=torch.int32, device=q.device)
            num_seqs = 1
        else:
            cu_arg = cu_seqlens.to(device=q.device, dtype=torch.int32).contiguous()
            num_seqs = int(cu_arg.shape[0]) - 1

    has_state = ssm_states is not None
    if has_state:
        assert ssm_states is not None, "ssm_states required when has_state is True"
        if ssm_states.ndim != 4 or tuple(ssm_states.shape[1:]) != (hv, v_dim, k_dim):
            raise ValueError(
                f"KL0 ssm_states expects [slots, {hv}, {v_dim}, {k_dim}], "
                f"got {tuple(ssm_states.shape)}"
            )
        if cache_indices is None:
            raise ValueError("KL0 GDN recurrent forward with ssm_states requires cache_indices")
        ci_arg = cache_indices.to(device=q.device, dtype=torch.int32).contiguous()
        if decode_only:
            hi_arg = ci_arg
        else:
            if has_initial_state is None:
                raise ValueError("KL0 GDN extend with ssm_states requires has_initial_state")
            hi_arg = has_initial_state.to(device=q.device, dtype=torch.int8).contiguous()
        ss_arg = ssm_states
    else:
        ss_arg = q
        ci_arg = q
        hi_arg = q

    if (track_state is None) != (track_chunk_idx is None):
        raise ValueError("KL0 GDN track_state and track_chunk_idx must be passed together")
    has_track = track_state is not None and track_chunk_idx is not None
    ts_arg = track_state if track_state is not None else ss_arg
    tc_arg = (
        track_chunk_idx.to(device=q.device, dtype=torch.int32).contiguous()
        if track_chunk_idx is not None
        else ci_arg
    )

    bk = int(triton.next_power_of_2(k_dim))
    bv = min(KL0_GDN_BV, int(triton.next_power_of_2(v_dim)))
    vp_arg = v_pred if v_pred is not None else out
    d_arg = delta if delta is not None else out
    with torch.cuda.device(q.device):
        _kl0_gdn_recurrent_fwd_kernel[(num_seqs * hv, triton.cdiv(v_dim, bv))](
            q,
            k,
            v,
            g,
            beta,
            out,
            vp_arg,
            d_arg,
            ss_arg,
            cu_arg,
            ci_arg,
            hi_arg,
            ts_arg,
            tc_arg,
            resolved_scale,
            hv,
            hk,
            k_dim,
            v_dim,
            q.stride(0),
            q.stride(1),
            q.stride(2),
            k.stride(0),
            k.stride(1),
            k.stride(2),
            v.stride(0),
            v.stride(1),
            v.stride(2),
            g.stride(0),
            g.stride(1),
            beta.stride(0),
            beta.stride(1),
            out.stride(0),
            out.stride(1),
            out.stride(2),
            v_pred.stride(0) if v_pred is not None else 0,
            v_pred.stride(1) if v_pred is not None else 0,
            v_pred.stride(2) if v_pred is not None else 0,
            delta.stride(0) if delta is not None else 0,
            delta.stride(1) if delta is not None else 0,
            delta.stride(2) if delta is not None else 0,
            ssm_states.stride(0) if ssm_states is not None else 0,
            ssm_states.stride(1) if ssm_states is not None else 0,
            ssm_states.stride(2) if ssm_states is not None else 0,
            ssm_states.stride(3) if ssm_states is not None else 0,
            track_state.stride(0) if track_state is not None else 0,
            track_state.stride(1) if track_state is not None else 0,
            track_state.stride(2) if track_state is not None else 0,
            track_state.stride(3) if track_state is not None else 0,
            BK=bk,
            BV=bv,
            HAS_STATE=has_state,
            DECODE_ONLY=decode_only,
            TRACK_STATE=has_track,
            SAVE_BWD=save_bwd,
            TRACK_CHUNK_SIZE=KL0_GDN_TRACK_CHUNK_SIZE,
            num_warps=1,
        )
    return out, v_pred, delta


def kl0_gdn_recurrent_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    cu_seqlens: torch.Tensor | None = None,
    *,
    ssm_states: torch.Tensor | None = None,
    cache_indices: torch.Tensor | None = None,
    has_initial_state: torch.Tensor | None = None,
    decode_only: bool = False,
    track_state: torch.Tensor | None = None,
    track_chunk_idx: torch.Tensor | None = None,
    scale: float | None = None,
) -> torch.Tensor:
    """Runs fixed-order FP32-state GDN recurrence without saving backward state."""
    out, _, _ = _launch_gdn_recurrent_fwd(
        q,
        k,
        v,
        g,
        beta,
        cu_seqlens,
        ssm_states=ssm_states,
        cache_indices=cache_indices,
        has_initial_state=has_initial_state,
        decode_only=decode_only,
        track_state=track_state,
        track_chunk_idx=track_chunk_idx,
        save_bwd=False,
        scale=scale,
    )
    return out


def kl0_gdn_recurrent_fwd_with_bwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    cu_seqlens: torch.Tensor | None = None,
    *,
    scale: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Runs fixed-order FP32-state GDN recurrence and saves `(v_pred, delta)`
    for deterministic 2-pass backward."""
    out, v_pred, delta = _launch_gdn_recurrent_fwd(
        q,
        k,
        v,
        g,
        beta,
        cu_seqlens,
        ssm_states=None,
        cache_indices=None,
        has_initial_state=None,
        decode_only=False,
        track_state=None,
        track_chunk_idx=None,
        save_bwd=True,
        scale=scale,
    )
    assert v_pred is not None and delta is not None, "save_bwd=True must allocate v_pred and delta"
    return out, v_pred, delta
