"""Per-base MoE Rollout Routing Replay (R3) controller for Megatron-Core.

Attaches a `RouterReplay` instance to every non-MTP `TopKRouter` on a loaded
MoE base (indexed by its global decoder layer position so dense+MoE hybrid
models stay aligned with SGLang's `[T, num_hidden_layers, topk]` layout) and
exposes a scoped `replay()` context manager that:
- performs pure device conversion before mutating any module state,
- temporarily disables `moe_router_fusion` inside `try:` (Megatron-Core's fused
  TE router bypasses `router_replay` when `moe_router_fusion=True`),
- binds each MoE layer's target `[total_tokens, topk]` expert indices under
  `REPLAY_FORWARD` (non-destructive reads, compatible with activation
  checkpoint recomputation during backward), and
- restores prior router fusion settings and clears replay state in `finally:`.
"""

import contextlib
import logging
from collections.abc import Generator, Sequence
from typing import Protocol, cast

import torch
from metrl.engines.megatron.recompute import decoder_layers

_LOG = logging.getLogger(__name__)
_MAX_I16_EXPERTS = 32767


class _RouterConfig(Protocol):
    num_moe_experts: int | None
    moe_router_fusion: bool


class _RouterReplayLike(Protocol):
    layer_number: int | None

    def clear_indices(self) -> None: ...

    def set_target_indices(self, topk_indices: torch.Tensor) -> None: ...

    def set_router_replay_action(self, router_replay_action: object) -> None: ...

    def clear_router_replay_action(self) -> None: ...


class _TopKRouterLike(Protocol):
    topk: int
    config: _RouterConfig
    is_mtp_layer: bool
    router_replay: _RouterReplayLike | None


class RouterReplayController:
    """Scoped MoE expert replay controller for one loaded Megatron base."""

    def __init__(
        self,
        replays: tuple[tuple[int, _RouterReplayLike], ...],
        router_configs: tuple[_RouterConfig, ...],
        replay_forward_action: object,
        *,
        num_layers: int,
        topk: int,
        num_experts: int,
        device: torch.device,
    ) -> None:
        self._replays = replays
        self._router_configs = router_configs
        self._replay_forward = replay_forward_action
        self.num_layers = num_layers
        self.topk = topk
        self.num_experts = num_experts
        self._device = device

    @property
    def shape(self) -> tuple[int, int, int]:
        return (self.num_layers, self.topk, self.num_experts)

    @contextlib.contextmanager
    def replay(self, routed_experts: torch.Tensor) -> Generator[None, None, None]:
        """Replays `[total_tokens, num_layers, topk]` expert ids across every
        MoE layer for the duration of the forward and backward pass."""
        if routed_experts.ndim != 3 or (
            int(routed_experts.shape[1]),
            int(routed_experts.shape[2]),
        ) != (self.num_layers, self.topk):
            raise ValueError(
                f"routed_experts shape {tuple(routed_experts.shape)} does not match "
                f"MoE layout (*, {self.num_layers}, {self.topk})"
            )
        # Transpose to `[num_layers, total_tokens, topk]` before moving to GPU
        # so each `indices[layer_idx]` is a contiguous view with zero mutation
        # if H2D allocation OOMs before entering `try:`.
        indices = (
            routed_experts.permute(1, 0, 2).contiguous().to(device=self._device, dtype=torch.long)
        )
        saved_fusion = [cfg.moe_router_fusion for cfg in self._router_configs]
        try:
            for cfg in self._router_configs:
                cfg.moe_router_fusion = False
            for layer_idx, rr in self._replays:
                rr.clear_indices()
                rr.set_target_indices(indices[layer_idx])
                rr.set_router_replay_action(self._replay_forward)
            yield
        finally:
            for _, rr in self._replays:
                rr.clear_router_replay_action()
                rr.clear_indices()
            for cfg, prev in zip(self._router_configs, saved_fusion, strict=True):
                cfg.moe_router_fusion = prev


def install_router_replay(
    chunks: Sequence[torch.nn.Module],
    device: torch.device,
    *,
    layer_index_divisor: int = 1,
) -> RouterReplayController | None:
    """Attaches `RouterReplay` hooks to every non-MTP `TopKRouter` in `chunks`.
    `layer_index_divisor` maps split-layer hybrid decoder indices (e.g. even
    mixer + odd MLP layers) back to HF layer indices. Returns `None` on dense
    bases or when Megatron-Core lacks `RouterReplay`."""
    try:
        from megatron.core.transformer.moe.router import TopKRouter
        from megatron.core.transformer.moe.router_replay import (
            RouterReplay,
            RouterReplayAction,
        )
    except ImportError:
        return None

    assert layer_index_divisor >= 1, "layer_index_divisor must be positive"
    layers = decoder_layers(chunks)
    routers: list[tuple[int, _TopKRouterLike]] = []
    if layers:
        for layer_idx, layer in enumerate(layers):
            hf_idx = layer_idx // layer_index_divisor
            for module in layer.modules():
                if not isinstance(module, TopKRouter):
                    continue
                if bool(getattr(module, "is_mtp_layer", False)):
                    continue
                routers.append((hf_idx, cast(_TopKRouterLike, module)))
        num_layers = len(layers) // layer_index_divisor
    else:
        for chunk in chunks:
            for module in chunk.modules():
                if not isinstance(module, TopKRouter):
                    continue
                if bool(getattr(module, "is_mtp_layer", False)):
                    continue
                routers.append((len(routers), cast(_TopKRouterLike, module)))
        num_layers = len(routers)
    if not routers or num_layers <= 0 or any(idx >= num_layers for idx, _ in routers):
        return None

    first_topk = int(routers[0][1].topk)
    first_experts = routers[0][1].config.num_moe_experts
    if (
        not isinstance(first_experts, int)
        or first_experts <= 0
        or first_experts > _MAX_I16_EXPERTS
        or first_topk <= 0
    ):
        return None
    for _, router in routers[1:]:
        if int(router.topk) != first_topk or router.config.num_moe_experts != first_experts:
            _LOG.warning("skipping router replay: heterogeneous MoE router shapes across layers")
            return None

    replays: list[tuple[int, _RouterReplayLike]] = []
    configs: list[_RouterConfig] = []
    seen_cfg: set[int] = set()
    for layer_idx, router in routers:
        rr = router.router_replay
        if rr is None:
            rr = cast(_RouterReplayLike, RouterReplay(is_mtp_layer=False))
            rr.layer_number = layer_idx + 1
            router.router_replay = rr
        replays.append((layer_idx, rr))
        cfg = router.config
        if hasattr(cfg, "moe_router_fusion") and id(cfg) not in seen_cfg:
            seen_cfg.add(id(cfg))
            configs.append(cfg)

    _LOG.info(
        "enabled MoE router replay across %d/%d layers (topk=%d, num_experts=%d)",
        len(replays),
        num_layers,
        first_topk,
        first_experts,
    )
    return RouterReplayController(
        tuple(replays),
        tuple(configs),
        RouterReplayAction.REPLAY_FORWARD,
        num_layers=num_layers,
        topk=first_topk,
        num_experts=first_experts,
        device=device,
    )
