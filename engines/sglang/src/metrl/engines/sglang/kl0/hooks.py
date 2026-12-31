"""KL0 hooks for bitwise Megatron-SGLang parity on dense, MoE, GDN, and Qwen4 BF16 models.

Loaded automatically by SGLang's `import_model_classes("metrl.engines.sglang.kl0")`
inside the spawned scheduler subprocess before model creation, `LoRAManager`, or
CUDA graph capture. Intentionally omits `EntryClass`.
"""

from collections.abc import Callable
from typing import Protocol, cast

import torch
from metrl.engines.sglang.kl0.gdn import install_kl0_gdn_hooks
from metrl.engines.sglang.kl0.lora import install_kl0_lora_hooks
from metrl.engines.sglang.kl0.moe import install_kl0_moe_hooks
from metrl.engines.sglang.kl0.qwen4 import install_kl0_qwen4_hooks

from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled, mean_dim
from sglang.srt.layers import activation, layernorm
from sglang.srt.layers.rotary_embedding import base as rope_base
from sglang.srt.layers.rotary_embedding import mrope as rope_mrope
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.models import qwen3_5, qwen3_5_text


class _Kl0Marker(Protocol):
    _metrl_kl0: bool


class _RMSNormLike(Protocol):
    override_orig_dtype: torch.dtype | None
    fp32_residual: bool
    variance_size_override: int | None
    variance_epsilon: float
    cast_x_before_out_mul: bool
    weight: torch.Tensor


class _RMSNormCls(Protocol):
    forward_cuda: Callable[
        [
            _RMSNormLike,
            torch.Tensor,
            torch.Tensor | None,
            torch.Tensor | None,
            torch.nn.Module | None,
        ],
        torch.Tensor | tuple[torch.Tensor, torch.Tensor],
    ]


class _GemmaRMSNormLike(Protocol):
    variance_epsilon: float
    weight: torch.Tensor


class _GemmaRMSNormCls(Protocol):
    forward_cuda: Callable[
        [
            _GemmaRMSNormLike,
            torch.Tensor,
            torch.Tensor | None,
            torch.Tensor | None,
        ],
        torch.Tensor | tuple[torch.Tensor, torch.Tensor],
    ]


class _MRotaryEmbeddingLike(Protocol):
    def forward_native(
        self,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor,
        fused_set_kv_buffer_arg: object = None,
    ) -> tuple[torch.Tensor, torch.Tensor]: ...


class _MRotaryEmbeddingCls(Protocol):
    forward_cuda: Callable[
        [
            _MRotaryEmbeddingLike,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            object,
        ],
        tuple[torch.Tensor, torch.Tensor],
    ]


class _Qwen35AttnLayerLike(Protocol):
    attn_output_gate: bool
    head_dim: int
    q_norm: Callable[[torch.Tensor], torch.Tensor]
    k_norm: Callable[[torch.Tensor], torch.Tensor]
    attn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor, ForwardBatch], torch.Tensor]
    o_proj: Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor | None]]

    def forward_prepare_native(
        self, positions: torch.Tensor, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]: ...

    def _prepare_qkv_gate(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]: ...


class _Qwen35AttnLayerCls(Protocol):
    _apply_qk_norm: Callable[
        [_Qwen35AttnLayerLike, torch.Tensor, torch.Tensor],
        tuple[torch.Tensor, torch.Tensor],
    ]
    _prepare_qkv_gate: Callable[
        [_Qwen35AttnLayerLike, torch.Tensor, torch.Tensor, ForwardBatch],
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None],
    ]
    self_attention: Callable[
        [_Qwen35AttnLayerLike, torch.Tensor, torch.Tensor, ForwardBatch],
        torch.Tensor,
    ]


class _HasModelHiddenDim(Protocol):
    def get_hidden_dim(self, module_name: str, layer_idx: int) -> tuple[int, int]: ...


class _Qwen35TextForCausalLMLike(Protocol):
    model: _HasModelHiddenDim


class _Qwen35TextForCausalLMCls(Protocol):
    get_hidden_dim: Callable[[_Qwen35TextForCausalLMLike, str, int], tuple[int, int]]


class _RotaryEmbeddingLike(Protocol):
    _supports_bf16_rope_store: bool

    def forward_native(
        self,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor,
        offsets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]: ...


class _RotaryInitFn(Protocol):
    def __call__(self, inst: _RotaryEmbeddingLike, /, *args: object, **kwargs: object) -> None: ...


class _RotaryEmbeddingCls(Protocol):
    __init__: _RotaryInitFn
    can_fuse_kv_store: Callable[[_RotaryEmbeddingLike, int], bool]
    forward_cuda: Callable[
        [
            _RotaryEmbeddingLike,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor | None,
            object,
        ],
        tuple[torch.Tensor, torch.Tensor],
    ]


class _SiluAndMulLike(Protocol):
    def forward_native(self, x: torch.Tensor) -> torch.Tensor: ...


class _SiluAndMulCls(Protocol):
    forward_cuda: Callable[[_SiluAndMulLike, torch.Tensor], torch.Tensor]


def install_kl0_hooks() -> None:
    if getattr(layernorm.RMSNorm.forward_cuda, "_metrl_kl0", False):
        return

    for obj, attr in (
        (layernorm.RMSNorm, "forward_cuda"),
        (layernorm.GemmaRMSNorm, "forward_cuda"),
        (rope_base.RotaryEmbedding, "__init__"),
        (rope_base.RotaryEmbedding, "can_fuse_kv_store"),
        (rope_base.RotaryEmbedding, "forward_cuda"),
        (rope_mrope.MRotaryEmbedding, "forward_cuda"),
        (activation.SiluAndMul, "forward_cuda"),
        (qwen3_5.Qwen3_5AttentionDecoderLayer, "_apply_qk_norm"),
        (qwen3_5.Qwen3_5AttentionDecoderLayer, "_prepare_qkv_gate"),
        (qwen3_5.Qwen3_5AttentionDecoderLayer, "self_attention"),
    ):
        if not hasattr(obj, attr):
            raise RuntimeError(f"KL0 hook target {obj!r}.{attr} is missing in SGLang")

    rmsnorm_cls = cast(_RMSNormCls, layernorm.RMSNorm)
    gemma_rmsnorm_cls = cast(_GemmaRMSNormCls, layernorm.GemmaRMSNorm)
    rope_cls = cast(_RotaryEmbeddingCls, rope_base.RotaryEmbedding)
    mrope_cls = cast(_MRotaryEmbeddingCls, rope_mrope.MRotaryEmbedding)
    silu_cls = cast(_SiluAndMulCls, activation.SiluAndMul)
    q35_attn_cls = cast(_Qwen35AttnLayerCls, qwen3_5.Qwen3_5AttentionDecoderLayer)

    orig_rmsnorm_forward_cuda = rmsnorm_cls.forward_cuda
    orig_gemma_forward_cuda = gemma_rmsnorm_cls.forward_cuda
    orig_rope_init = rope_cls.__init__
    orig_rope_can_fuse_kv_store = rope_cls.can_fuse_kv_store
    orig_rope_forward_cuda = rope_cls.forward_cuda
    orig_mrope_forward_cuda = mrope_cls.forward_cuda
    orig_silu_forward_cuda = silu_cls.forward_cuda
    orig_q35_apply_qk_norm = q35_attn_cls._apply_qk_norm
    orig_q35_prepare = q35_attn_cls._prepare_qkv_gate
    orig_q35_self_attn = q35_attn_cls.self_attention

    def _kl0_rmsnorm_forward_cuda(
        self: _RMSNormLike,
        x: torch.Tensor,
        residual: torch.Tensor | None = None,
        post_residual_addition: torch.Tensor | None = None,
        quant_linear: torch.nn.Module | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if not is_batch_invariant_mode_enabled():
            return orig_rmsnorm_forward_cuda(
                self, x, residual, post_residual_addition, quant_linear
            )
        if quant_linear is not None:
            raise RuntimeError("KL0 RMSNorm does not support quantized quant_linear fusion")
        if x.numel() == 0:
            if residual is not None:
                if post_residual_addition is not None:
                    residual = residual + post_residual_addition
                return x, residual
            return x

        orig_dtype = self.override_orig_dtype or x.dtype
        residual_out: torch.Tensor | None = None
        if residual is not None:
            if self.fp32_residual:
                x_fp32 = x.float() + residual.float()
                if post_residual_addition is not None:
                    x_fp32 = x_fp32 + post_residual_addition.float()
                residual_out = x_fp32.clone()
            else:
                if post_residual_addition is not None:
                    residual = residual + post_residual_addition
                # Add residual in native BF16 before upcasting to match Megatron's residual stream.
                x = x + residual
                residual_out = x
                x_fp32 = x.float()
        else:
            x_fp32 = x.float()

        x_var = (
            x_fp32
            if self.variance_size_override is None
            else x_fp32[..., : self.variance_size_override]
        )
        ms = mean_dim(x_var * x_var, -1, keepdim=True)
        rsigma = torch.rsqrt(ms + self.variance_epsilon)
        if self.cast_x_before_out_mul:
            out = self.weight.data * (x_fp32 * rsigma).to(orig_dtype)
        else:
            w_fp32 = self.weight.data.to(device=x.device, dtype=torch.float32)
            out = ((x_fp32 * rsigma) * w_fp32).to(orig_dtype)
        return out if residual_out is None else (out, residual_out)

    def _kl0_gemma_forward_cuda(
        self: _GemmaRMSNormLike,
        x: torch.Tensor,
        residual: torch.Tensor | None = None,
        post_residual_addition: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if not is_batch_invariant_mode_enabled():
            return orig_gemma_forward_cuda(self, x, residual, post_residual_addition)
        if x.numel() == 0:
            if residual is not None:
                if post_residual_addition is not None:
                    residual = residual + post_residual_addition
                return x, residual
            return x
        orig_dtype = x.dtype
        residual_out: torch.Tensor | None = None
        if residual is not None:
            if post_residual_addition is not None:
                residual = residual + post_residual_addition
            x = x + residual
            residual_out = x
        x_fp32 = x.float()
        ms = mean_dim(x_fp32 * x_fp32, -1, keepdim=True)
        rsigma = torch.rsqrt(ms + self.variance_epsilon)
        w_fp32 = self.weight.data.to(device=x.device, dtype=torch.float32) + 1.0
        out = ((x_fp32 * rsigma) * w_fp32).to(orig_dtype)
        return out if residual_out is None else (out, residual_out)

    def _kl0_mrope_forward_cuda(
        self: _MRotaryEmbeddingLike,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor,
        fused_set_kv_buffer_arg: object = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not is_batch_invariant_mode_enabled():
            return orig_mrope_forward_cuda(self, positions, query, key, fused_set_kv_buffer_arg)
        if fused_set_kv_buffer_arg is not None:
            raise RuntimeError("KL0 MRotaryEmbedding does not support fused_set_kv_buffer_arg")
        return self.forward_native(positions, query, key, fused_set_kv_buffer_arg=None)

    def _kl0_q35_apply_qk_norm(
        self: _Qwen35AttnLayerLike,
        q: torch.Tensor,
        k: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not is_batch_invariant_mode_enabled():
            return orig_q35_apply_qk_norm(self, q, k)
        # Run Q/K norm on the current stream instead of `alt_stream` so CUDA
        # graphs never reuse `k`'s un-recorded stream allocation.
        q_normed = self.q_norm(q.reshape(-1, self.head_dim)).reshape(q.shape)
        k_normed = self.k_norm(k.reshape(-1, self.head_dim)).reshape(k.shape)
        return q_normed, k_normed

    def _kl0_q35_prepare_qkv_gate(
        self: _Qwen35AttnLayerLike,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        if is_batch_invariant_mode_enabled():
            return self.forward_prepare_native(positions=positions, hidden_states=hidden_states)
        return orig_q35_prepare(self, positions, hidden_states, forward_batch)

    def _kl0_q35_self_attention(
        self: _Qwen35AttnLayerLike,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        if not is_batch_invariant_mode_enabled():
            return orig_q35_self_attn(self, positions, hidden_states, forward_batch)
        q, k, v, gate = self._prepare_qkv_gate(
            positions=positions, hidden_states=hidden_states, forward_batch=forward_batch
        )
        attn_output = self.attn(q, k, v, forward_batch)
        if self.attn_output_gate:
            assert gate is not None, "attn_output_gate=True requires gate tensor"
            gate_2d = gate.reshape(attn_output.shape)
            attn_output = (attn_output * torch.sigmoid(gate_2d.float())).to(attn_output.dtype)
        output, _ = self.o_proj(attn_output)
        return output

    def _kl0_rope_init(self: _RotaryEmbeddingLike, /, *args: object, **kwargs: object) -> None:
        orig_rope_init(self, *args, **kwargs)
        # Disable fused BF16 RoPE+KV-store kernel so `forward_cuda` routes to `forward_native`.
        self._supports_bf16_rope_store = False

    def _kl0_rope_can_fuse_kv_store(self: _RotaryEmbeddingLike, head_dim: int) -> bool:
        if is_batch_invariant_mode_enabled():
            return False
        return orig_rope_can_fuse_kv_store(self, head_dim)

    def _kl0_rope_forward_cuda(
        self: _RotaryEmbeddingLike,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor,
        offsets: torch.Tensor | None = None,
        fused_set_kv_buffer_arg: object = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not is_batch_invariant_mode_enabled():
            return orig_rope_forward_cuda(
                self, positions, query, key, offsets, fused_set_kv_buffer_arg
            )
        if fused_set_kv_buffer_arg is not None:
            raise RuntimeError("KL0 RotaryEmbedding does not support fused_set_kv_buffer_arg")
        return self.forward_native(positions, query, key, offsets=offsets)

    def _kl0_silu_and_mul_forward_cuda(self: _SiluAndMulLike, x: torch.Tensor) -> torch.Tensor:
        if is_batch_invariant_mode_enabled():
            return self.forward_native(x)
        return orig_silu_forward_cuda(self, x)

    # Upstream SGLang 1.0.1 omits `get_hidden_dim` on text-only `Qwen3_5ForCausalLM`
    # even though `supported_lora_modules` is declared and `self.model` implements it.
    if not hasattr(qwen3_5_text.Qwen3_5ForCausalLM, "get_hidden_dim"):

        def _q35_text_get_hidden_dim(
            self: _Qwen35TextForCausalLMLike, module_name: str, layer_idx: int
        ) -> tuple[int, int]:
            return self.model.get_hidden_dim(module_name, layer_idx)

        cast(
            _Qwen35TextForCausalLMCls, qwen3_5_text.Qwen3_5ForCausalLM
        ).get_hidden_dim = _q35_text_get_hidden_dim

    # Install sub-module hooks first so `RMSNorm.forward_cuda._metrl_kl0` is only
    # set once all hooks succeed.
    install_kl0_lora_hooks()
    install_kl0_moe_hooks()
    install_kl0_gdn_hooks()
    install_kl0_qwen4_hooks()

    cast(_Kl0Marker, _kl0_rmsnorm_forward_cuda)._metrl_kl0 = True
    gemma_rmsnorm_cls.forward_cuda = _kl0_gemma_forward_cuda
    rope_cls.__init__ = _kl0_rope_init
    rope_cls.can_fuse_kv_store = _kl0_rope_can_fuse_kv_store
    rope_cls.forward_cuda = _kl0_rope_forward_cuda
    mrope_cls.forward_cuda = _kl0_mrope_forward_cuda
    silu_cls.forward_cuda = _kl0_silu_and_mul_forward_cuda
    q35_attn_cls._apply_qk_norm = _kl0_q35_apply_qk_norm
    q35_attn_cls._prepare_qkv_gate = _kl0_q35_prepare_qkv_gate
    q35_attn_cls.self_attention = _kl0_q35_self_attention
    rmsnorm_cls.forward_cuda = _kl0_rmsnorm_forward_cuda


install_kl0_hooks()
