"""Qwen4-MoE (`qwen4_moe`) config/bridge aliases and host-RAM PLE offload for
Megatron-Bridge 0.8.

`transformers` 5.23 and `megatron-bridge` 0.8 ship the full `Qwen4ExpBridge` /
`Qwen4ExpVLModel` implementation under `model_type="qwen4_exp"`, while released
`Qwen/Qwen4-35B-A3B` checkpoints use `model_type="qwen4_moe"` and omit the
redundant `seed` field from `text_config`. Registering thin aliases here lets
`AutoBridge.from_hf_pretrained` load `qwen4_moe` directly without touching
installed packages, and stays a no-op once upstream registers `qwen4_moe`.
"""

import logging
from collections.abc import Callable, Sequence
from typing import ClassVar, Self, cast

import torch
import torch.nn.functional as F

_LOG = logging.getLogger(__name__)


def register_qwen4_moe() -> None:
    """Idempotently registers `qwen4_moe` with `transformers.AutoConfig` and
    `MegatronModelBridge`."""
    from transformers import AutoConfig
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING

    if any(k not in CONFIG_MAPPING for k in ("qwen4_moe", "qwen4_moe_text", "qwen4_moe_vision")):
        try:
            from huggingface_hub.dataclasses import strict
            from transformers.configuration_utils import SubConfigSpec
            from transformers.models.qwen4_exp.configuration_qwen4_exp import (
                Qwen4ExpConfig,
                Qwen4ExpTextConfig,
                Qwen4ExpVisionConfig,
            )
        except ImportError:
            return

        @strict
        class Qwen4MoeTextConfig(Qwen4ExpTextConfig):
            model_type = "qwen4_moe_text"
            seed: int = 1234

        @strict
        class Qwen4MoeVisionConfig(Qwen4ExpVisionConfig):
            model_type = "qwen4_moe_vision"

        @strict
        class Qwen4MoeConfig(Qwen4ExpConfig):
            model_type = "qwen4_moe"
            sub_configs_defaults: ClassVar[dict[str, SubConfigSpec]] = {
                "text_config": SubConfigSpec(Qwen4MoeTextConfig),
                "vision_config": SubConfigSpec(Qwen4MoeVisionConfig),
            }

        if "qwen4_moe_text" not in CONFIG_MAPPING:
            AutoConfig.register("qwen4_moe_text", Qwen4MoeTextConfig)
        if "qwen4_moe_vision" not in CONFIG_MAPPING:
            AutoConfig.register("qwen4_moe_vision", Qwen4MoeVisionConfig)
        if "qwen4_moe" not in CONFIG_MAPPING:
            AutoConfig.register("qwen4_moe", Qwen4MoeConfig)

    need_vl = not _bridge_registered("Qwen4MoeForConditionalGeneration")
    need_text = not _bridge_registered("Qwen4MoeForCausalLM")
    if not (need_vl or need_text):
        return

    try:
        from megatron.bridge.models.conversion.model_bridge import MegatronModelBridge
        from megatron.bridge.models.qwen.modeling_qwen4_exp.model import Qwen4ExpHybridModel
        from megatron.bridge.models.qwen.modeling_qwen4_exp.vl_model import Qwen4ExpVLModel
        from megatron.bridge.models.qwen.qwen4_exp_bridge import (
            Qwen4ExpBridge,
            Qwen4ExpTextBridge,
        )
    except ImportError:
        return

    if need_vl:

        class Qwen4MoeBridge(Qwen4ExpBridge):
            pass

        register = cast(
            Callable[[type], type],
            MegatronModelBridge.register_bridge(
                source="Qwen4MoeForConditionalGeneration",
                target=Qwen4ExpVLModel,
                model_type="qwen4_moe",
            ),
        )
        register(Qwen4MoeBridge)

    if need_text:

        class Qwen4MoeTextBridge(Qwen4ExpTextBridge):
            pass

        register = cast(
            Callable[[type], type],
            MegatronModelBridge.register_bridge(
                source="Qwen4MoeForCausalLM",
                target=Qwen4ExpHybridModel,
                model_type="qwen4_moe_text",
            ),
        )
        register(Qwen4MoeTextBridge)


def configure_qwen4_exp_config(model_config: object) -> bool:
    """Applies Qwen4-Exp-specific flags (`ple_freeze_ngram_embeddings = True`,
    `transformer.perform_initialization = False`) and returns True when
    `model_config` is a `Qwen4ExpModelConfig` (which forbids activation
    recomputation and CUDA graphs)."""
    try:
        from megatron.bridge.models.qwen.modeling_qwen4_exp.model_config import (
            Qwen4ExpModelConfig,
        )
    except ImportError:
        return False

    if not isinstance(model_config, Qwen4ExpModelConfig):
        return False
    model_config.ple_freeze_ngram_embeddings = True
    # Skip random weight initialization because Metrl offloads the 38 GiB PLE
    # table to host RAM and immediately streams HF weights in a pre-wrap hook.
    model_config.transformer.perform_initialization = False
    return True


def offload_frozen_ple_to_cpu(
    model: Sequence[torch.nn.Module] | torch.nn.Module,
    *,
    copy_weights: bool = True,
) -> int:
    """Moves frozen Qwen4 PLE n-gram embedding tables (~38 GiB BF16) from GPU
    VRAM into host RAM.

    `Qwen4ExpModelConfig` forbids activation recomputation; keeping the frozen
    hashed n-gram lookup table in host RAM frees ~38 GiB of VRAM on a single
    GPU while adding under a millisecond per step for `F.embedding` gathers.
    When `copy_weights=False` (called before `load_hf_weights`), the host table
    is allocated uninitialized so shards stream straight into CPU RAM without
    a second 38 GiB GPU allocation.
    """
    from megatron.bridge.models.qwen.modeling_qwen4_exp.per_layer_embedding import NGramEmbedding
    from megatron.core.tensor_parallel.layers import VocabParallelEmbedding

    chunks = [model] if isinstance(model, torch.nn.Module) else list(model)
    offloaded = 0
    for chunk in chunks:
        for module in chunk.modules():
            if not isinstance(module, NGramEmbedding):
                continue
            table = module.ngram_embedding
            if not isinstance(table, VocabParallelEmbedding):
                continue
            if (
                table.num_embeddings_per_partition != table.num_embeddings
                or table.reduce_scatter_embeddings
            ):
                continue
            weight = table.weight
            if weight.requires_grad:
                continue
            gb = weight.numel() * weight.element_size() / (1 << 30)
            module.add_module(
                "ngram_embedding", _CpuNGramEmbedding(weight, copy_weights=copy_weights)
            )
            del table, weight
            offloaded += 1
            _LOG.info("offloaded frozen Qwen4 PLE n-gram table (%.2f GiB) to host RAM", gb)
    if offloaded:
        torch.cuda.empty_cache()
    return offloaded


class _CpuNGramEmbedding(torch.nn.Module):
    """Host-RAM replacement for a TP=1 frozen `VocabParallelEmbedding` inside
    `NGramEmbedding`."""

    reduce_scatter_embeddings: bool = False

    def __init__(self, weight: torch.Tensor, *, copy_weights: bool = True) -> None:
        super().__init__()
        host = (
            weight.detach().to(device="cpu").contiguous()
            if copy_weights
            else torch.empty(weight.shape, dtype=weight.dtype, device="cpu")
        )
        self.weight = torch.nn.Parameter(host, requires_grad=False)

    def _apply(
        self,
        fn: Callable[[torch.Tensor], torch.Tensor],
        recurse: bool = True,
    ) -> Self:
        # Keep the frozen 38 GiB table pinned to host RAM when Megatron's
        # distributed setup calls `model.cuda()` or `Float16Module` casts.
        return self

    def forward(self, ngram_ids: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            cpu_ids = ngram_ids.to(device="cpu", dtype=torch.long)
            return F.embedding(cpu_ids, self.weight).to(device=ngram_ids.device)


def _bridge_registered(architecture: str) -> bool:
    from megatron.bridge.models.conversion.model_bridge import get_model_bridge

    try:
        get_model_bridge(architecture)
    except NotImplementedError:
        return False
    return True
