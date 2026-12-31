"""SGLang external model override for `Qwen4ExpForConditionalGeneration`:

- Exposes LoRA hooks (`supported_lora_modules`, `get_hidden_dim`) missing from
  upstream SGLang 1.0.1 (upstream SGLang #59505).
- Disables `fused_hc_mix`, whose persistent Triton kernel accumulates across
  CTAs with relaxed GPU-scope `tl.atomic_add`, causing non-deterministic greedy
  decodes and `0.2-0.5` logprob jitter on short prompts (`<= 16` tokens) and
  every decode step.
- Disables BF16-mode synthetic `kv_fp4_quant` round-trips on full-attention
  layers so sampler BF16 attention matches Megatron-Bridge's BF16 trainer.
- Runs MoE router projections (`mlp.gate`) in FP32 to match Megatron-Bridge's
  `moe_router_dtype="fp32"` and avoid BF16 top-k ties across 256 experts.
"""

from collections.abc import Callable
from typing import Protocol, cast

import torch
import torch.nn.functional as F

from sglang.srt.configs.qwen4_exp import Qwen4ExpConfig
from sglang.srt.layers import hyperconnection
from sglang.srt.layers.linear import ReplicatedLinear
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.models.qwen3_5 import Qwen3_5ForCausalLM
from sglang.srt.models.qwen4_exp import (
    Qwen4ExpForConditionalGeneration as _UpstreamQwen4ExpForConditionalGeneration,
)
from sglang.srt.models.qwen4_exp import Qwen4ExpVLModel


class _HasHiddenDim(Protocol):
    def get_hidden_dim(self, module_name: str, layer_idx: int) -> tuple[int, int]: ...


class _HyperconnectionModule(Protocol):
    fused_hc_mix_supported: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], bool]


def _disable_fused_hc_mix(
    hyper_input_normed: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
) -> bool:
    del hyper_input_normed, w_down, w_up
    return False


class _Fp32Router(torch.nn.Module):
    """Wraps a bias-free MoE `gate` parameter so router logits compute in FP32,
    preserving the underlying `nn.Parameter` and its SGLang `weight_loader`."""

    def __init__(self, weight: torch.nn.Parameter) -> None:
        super().__init__()
        self.weight = weight

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, None]:
        return F.linear(x.float(), self.weight.float()), None


class Qwen4ExpForConditionalGeneration(_UpstreamQwen4ExpForConditionalGeneration):
    """Subclass of SGLang 1.0.1's `Qwen4ExpForConditionalGeneration` with LoRA
    hooks and deterministic, Megatron-aligned Qwen4 numerics."""

    supported_lora_modules = Qwen3_5ForCausalLM.supported_lora_modules

    def __init__(
        self,
        config: Qwen4ExpConfig,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        language_model_cls: type[torch.nn.Module] = Qwen4ExpVLModel,
    ) -> None:
        super().__init__(config, quant_config, prefix, language_model_cls)
        cast(_HyperconnectionModule, hyperconnection).fused_hc_mix_supported = _disable_fused_hc_mix
        if quant_config is not None:
            return
        layers = tuple(getattr(self.model, "layers", ()))
        if not layers:
            raise RuntimeError(
                "Qwen4ExpForConditionalGeneration has no model.layers; "
                "cannot apply Qwen4 BF16 parity overrides"
            )
        text_cfg = getattr(config, "text_config", config)
        raw_experts = getattr(text_cfg, "num_experts", None)
        expects_moe = (
            isinstance(raw_experts, int) and not isinstance(raw_experts, bool) and raw_experts > 1
        )
        seen_gates = 0
        wrapped_gates = 0
        for layer in layers:
            if getattr(layer, "kv_fp4_quant", False):
                layer.kv_fp4_quant = False
            # Keep `alt_stream = None` so `_apply_qk_norm` never writes `k` on a
            # secondary stream without `record_stream` during CUDA graph capture.
            if hasattr(layer, "alt_stream"):
                layer.alt_stream = None
            mlp = getattr(layer, "mlp", None)
            gate = getattr(mlp, "gate", None)
            if mlp is None or not isinstance(gate, torch.nn.Module):
                continue
            seen_gates += 1
            weight = getattr(gate, "weight", None)
            params = list(gate.parameters())
            if (
                isinstance(gate, ReplicatedLinear)
                and isinstance(weight, torch.nn.Parameter)
                and getattr(gate, "bias", None) is None
                and len(params) == 1
                and params[0] is weight
                and not list(gate.buffers())
            ):
                mlp.gate = _Fp32Router(weight)
                wrapped_gates += 1
        if (expects_moe and wrapped_gates == 0) or wrapped_gates < seen_gates:
            raise RuntimeError(
                f"wrapped {wrapped_gates}/{seen_gates} Qwen4 MoE router gates with FP32 router "
                f"across {len(layers)} layers"
            )

    def get_hidden_dim(self, module_name: str, layer_idx: int) -> tuple[int, int]:
        return cast(_HasHiddenDim, self.model).get_hidden_dim(module_name, layer_idx)


EntryClass = [Qwen4ExpForConditionalGeneration]
