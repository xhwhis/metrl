"""KL0 hooks for bitwise Megatron-SGLang parity on Gated DeltaNet (GDN)
linear-attention layers (`Qwen3.5`, `Qwen3.8`, `Qwen4`).

Routes SGLang's extend and decode GDN kernels to the shared
`metrl.kl0.gdn` 4-tap FP32 causal conv1d, L2 norm, and FP32-state
recurrent delta rule, plus batch-invariant gated RMSNorm.
"""

from collections.abc import Callable
from typing import Protocol, cast

import torch
import torch.nn.functional as F
from metrl.kl0.gdn import (
    kl0_causal_conv1d_fwd,
    kl0_gdn_recurrent_fwd,
    kl0_l2norm,
)

from sglang.kernels.ops.attention.fla import layernorm_gated
from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled, mean_dim
from sglang.srt.layers.attention.linear import gdn_backend
from sglang.srt.model_executor.forward_batch_info import ForwardBatch

__all__ = [
    "install_kl0_gdn_hooks",
]


class _Kl0Marker(Protocol):
    _metrl_kl0: bool


class _RMSNormGatedLike(Protocol):
    eps: float
    group_size: int | None
    norm_before_gate: bool
    activation: str
    weight: torch.Tensor


class _RMSNormGatedCls(Protocol):
    forward_cuda: Callable[[_RMSNormGatedLike, torch.Tensor, torch.Tensor | None], torch.Tensor]


class _GdnLayerLike(Protocol):
    layer_id: int
    conv_weights: torch.Tensor
    bias: torch.Tensor | None
    activation: str
    q_dim: int
    k_dim: int
    v_dim: int
    num_q_heads: int
    num_k_heads: int
    num_v_heads: int
    head_q_dim: int
    head_k_dim: int
    head_v_dim: int
    A_log: torch.Tensor
    dt_bias: torch.Tensor


class _MambaCacheParamsLike(Protocol):
    conv: tuple[torch.Tensor, ...]
    temporal: torch.Tensor


class _GdnMetadataLike(Protocol):
    query_start_loc: torch.Tensor
    mamba_cache_indices: torch.Tensor
    has_mamba_track_mask: bool
    track_conv_indices: torch.Tensor
    conv_states_mask_indices: torch.Tensor
    track_ssm_h_src: torch.Tensor
    track_chunk_idx: torch.Tensor | None


class _GdnBackendLike(Protocol):
    forward_metadata: _GdnMetadataLike

    def state_layer_cache(self, layer_id: int) -> _MambaCacheParamsLike: ...

    def _track_mamba_state_extend(
        self,
        forward_batch: ForwardBatch,
        conv_states: torch.Tensor | None,
        ssm_states: torch.Tensor,
        forward_metadata: _GdnMetadataLike,
        *,
        h_track_buf: torch.Tensor | None = None,
    ) -> None: ...

    def _track_mamba_state_decode(
        self,
        forward_batch: ForwardBatch,
        conv_states: torch.Tensor,
        ssm_states: torch.Tensor,
        cache_indices: torch.Tensor,
        layer_id: int,
    ) -> None: ...


class _GdnForwardFn(Protocol):
    def __call__(
        self,
        backend: _GdnBackendLike,
        /,
        layer: _GdnLayerLike,
        forward_batch: ForwardBatch,
        mixed_qkv: object,
        a: torch.Tensor,
        b: torch.Tensor,
        **kwargs: object,
    ) -> torch.Tensor: ...


class _GdnBackendCls(Protocol):
    forward_extend: _GdnForwardFn
    forward_decode: _GdnForwardFn


def _validate_gdn_layer_and_cache(
    layer: _GdnLayerLike,
    conv_states: torch.Tensor,
    ssm_states: torch.Tensor,
    mixed_qkv_dtype: torch.dtype,
) -> None:
    if layer.bias is not None or layer.activation not in ("silu", "swish"):
        raise RuntimeError(
            f"KL0 GDN requires bias-free SiLU conv1d, got bias={layer.bias is not None}, "
            f"activation={layer.activation!r}"
        )
    if ssm_states.dtype is not torch.float32:
        raise RuntimeError(
            f"KL0 GDN requires float32 ssm_states (set mamba_ssm_dtype='float32'), "
            f"got {ssm_states.dtype}"
        )
    if conv_states.dtype is not mixed_qkv_dtype:
        raise RuntimeError(
            f"KL0 GDN requires conv_states dtype {mixed_qkv_dtype}, got {conv_states.dtype}"
        )


def install_kl0_gdn_hooks() -> None:
    """Installs idempotent KL0 GDN hooks on SGLang's `GDNAttnBackend` and
    `layernorm_gated.RMSNorm`."""
    if getattr(gdn_backend.GDNAttnBackend.forward_extend, "_metrl_kl0", False):
        return

    for obj, attr in (
        (layernorm_gated.RMSNorm, "forward_cuda"),
        (gdn_backend.GDNAttnBackend, "forward_extend"),
        (gdn_backend.GDNAttnBackend, "forward_decode"),
    ):
        if not hasattr(obj, attr):
            raise RuntimeError(f"KL0 GDN hook target {obj!r}.{attr} is missing in SGLang")

    norm_cls = cast(_RMSNormGatedCls, layernorm_gated.RMSNorm)
    backend_cls = cast(_GdnBackendCls, gdn_backend.GDNAttnBackend)

    orig_norm_forward_cuda = norm_cls.forward_cuda
    orig_gdn_extend = backend_cls.forward_extend
    orig_gdn_decode = backend_cls.forward_decode

    def _kl0_rmsnorm_gated_forward_cuda(
        self: _RMSNormGatedLike,
        x: torch.Tensor,
        z: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if not is_batch_invariant_mode_enabled():
            return orig_norm_forward_cuda(self, x, z)
        if x.numel() == 0:
            return x
        if not self.norm_before_gate or self.group_size is not None:
            raise RuntimeError(
                f"KL0 RMSNormGated requires norm_before_gate=True and group_size=None, "
                f"got norm_before_gate={self.norm_before_gate}, group_size={self.group_size}"
            )
        if self.activation not in ("silu", "swish", "sigmoid"):
            raise RuntimeError(
                f"KL0 RMSNormGated supports silu/swish/sigmoid, got {self.activation!r}"
            )
        orig_dtype = x.dtype
        x_fp32 = x.float()
        ms = mean_dim(x_fp32 * x_fp32, -1, keepdim=True)
        rsigma = torch.rsqrt(ms + self.eps)
        w_fp32 = self.weight.data.to(device=x.device, dtype=torch.float32)
        y = ((x_fp32 * rsigma) * w_fp32).to(orig_dtype)
        if z is not None:
            z_f = z.reshape(y.shape).float()
            act = torch.sigmoid(z_f) if self.activation == "sigmoid" else F.silu(z_f)
            y = (y * act).to(orig_dtype)
        return y

    def _kl0_gdn_forward_extend(
        self: _GdnBackendLike,
        layer: _GdnLayerLike,
        forward_batch: ForwardBatch,
        mixed_qkv: object,
        a: torch.Tensor,
        b: torch.Tensor,
        **kwargs: object,
    ) -> torch.Tensor:
        if not is_batch_invariant_mode_enabled():
            return orig_gdn_extend(self, layer, forward_batch, mixed_qkv, a, b, **kwargs)
        if not isinstance(mixed_qkv, torch.Tensor):
            raise RuntimeError(f"KL0 GDN extend requires unpacked tensor, got {type(mixed_qkv)}")
        forward_metadata = self.forward_metadata
        query_start_loc = forward_metadata.query_start_loc
        cache_indices = forward_metadata.mamba_cache_indices
        mamba_cache_params = self.state_layer_cache(layer.layer_id)
        conv_states = mamba_cache_params.conv[0]
        ssm_states = mamba_cache_params.temporal
        _validate_gdn_layer_and_cache(layer, conv_states, ssm_states, mixed_qkv.dtype)

        if forward_metadata.has_mamba_track_mask:
            mixed_qkv_to_track = mixed_qkv[forward_metadata.track_conv_indices].transpose(1, 2)
            conv_states[forward_metadata.conv_states_mask_indices] = mixed_qkv_to_track.to(
                conv_states.dtype
            )

        extend_prefix_lens = forward_batch.extend_prefix_lens
        assert extend_prefix_lens is not None, (
            "GDN extend requires forward_batch.extend_prefix_lens"
        )
        has_init = extend_prefix_lens > 0
        conv_out = kl0_causal_conv1d_fwd(
            mixed_qkv,
            layer.conv_weights,
            query_start_loc,
            conv_states=conv_states,
            cache_indices=cache_indices,
            has_initial_state=has_init,
            decode_only=False,
            use_silu=True,
        )
        seq_len = int(conv_out.shape[0])
        q_raw, k_raw, v_raw = torch.split(conv_out, [layer.q_dim, layer.k_dim, layer.v_dim], dim=-1)
        q = kl0_l2norm(q_raw.reshape(seq_len, layer.num_q_heads, layer.head_q_dim))
        k = kl0_l2norm(k_raw.reshape(seq_len, layer.num_k_heads, layer.head_k_dim))
        v = v_raw.reshape(seq_len, layer.num_v_heads, layer.head_v_dim)
        g = -layer.A_log.float().exp() * F.softplus(a.float() + layer.dt_bias.float())
        beta = b.float().sigmoid()

        h_track_buf: torch.Tensor | None = None
        track_chunk_idx: torch.Tensor | None = None
        if forward_metadata.has_mamba_track_mask and forward_metadata.track_ssm_h_src.numel() > 0:
            assert forward_metadata.track_chunk_idx is not None, (
                "tracked GDN extend must provide track_chunk_idx"
            )
            h_track_buf = torch.empty(
                (len(cache_indices), *ssm_states.shape[1:]),
                dtype=torch.float32,
                device=ssm_states.device,
            )
            track_chunk_idx = forward_metadata.track_chunk_idx

        out = kl0_gdn_recurrent_fwd(
            q,
            k,
            v,
            g,
            beta,
            query_start_loc,
            ssm_states=ssm_states,
            cache_indices=cache_indices,
            has_initial_state=has_init,
            decode_only=False,
            track_state=h_track_buf,
            track_chunk_idx=track_chunk_idx,
        )
        if forward_metadata.has_mamba_track_mask:
            self._track_mamba_state_extend(
                forward_batch, None, ssm_states, forward_metadata, h_track_buf=h_track_buf
            )
        return out.unsqueeze(0)

    def _kl0_gdn_forward_decode(
        self: _GdnBackendLike,
        layer: _GdnLayerLike,
        forward_batch: ForwardBatch,
        mixed_qkv: object,
        a: torch.Tensor,
        b: torch.Tensor,
        **kwargs: object,
    ) -> torch.Tensor:
        if not is_batch_invariant_mode_enabled():
            return orig_gdn_decode(self, layer, forward_batch, mixed_qkv, a, b, **kwargs)
        if not isinstance(mixed_qkv, torch.Tensor):
            raise RuntimeError(
                f"KL0 GDN decode requires unpacked tensor "
                f"(set SGLANG_ENABLE_GDN_DECODE_FUSED_PROJ_CONV=0), got {type(mixed_qkv)}"
            )
        layer_cache = self.state_layer_cache(layer.layer_id)
        conv_states = layer_cache.conv[0]
        ssm_states = layer_cache.temporal
        _validate_gdn_layer_and_cache(layer, conv_states, ssm_states, mixed_qkv.dtype)
        cache_indices = self.forward_metadata.mamba_cache_indices
        conv_out = kl0_causal_conv1d_fwd(
            mixed_qkv,
            layer.conv_weights,
            None,
            conv_states=conv_states,
            cache_indices=cache_indices,
            decode_only=True,
            use_silu=True,
        )
        bs = int(conv_out.shape[0])
        q_raw, k_raw, v_raw = torch.split(conv_out, [layer.q_dim, layer.k_dim, layer.v_dim], dim=-1)
        q = kl0_l2norm(q_raw.reshape(bs, layer.num_q_heads, layer.head_q_dim))
        k = kl0_l2norm(k_raw.reshape(bs, layer.num_k_heads, layer.head_k_dim))
        v = v_raw.reshape(bs, layer.num_v_heads, layer.head_v_dim)
        g = -layer.A_log.float().exp() * F.softplus(a.float() + layer.dt_bias.float())
        beta = b.float().sigmoid()
        out = kl0_gdn_recurrent_fwd(
            q,
            k,
            v,
            g,
            beta,
            None,
            ssm_states=ssm_states,
            cache_indices=cache_indices,
            decode_only=True,
        )
        self._track_mamba_state_decode(
            forward_batch, conv_states, ssm_states, cache_indices, layer.layer_id
        )
        return out.unsqueeze(0)

    cast(_Kl0Marker, _kl0_gdn_forward_extend)._metrl_kl0 = True
    norm_cls.forward_cuda = _kl0_rmsnorm_gated_forward_cuda
    backend_cls.forward_extend = _kl0_gdn_forward_extend
    backend_cls.forward_decode = _kl0_gdn_forward_decode
