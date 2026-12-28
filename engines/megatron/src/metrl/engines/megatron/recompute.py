"""Model-agnostic adaptive per-layer activation checkpointing and decoder
layer discovery shared across all Megatron bases."""

import logging
import types
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal, cast

import torch
import torch.distributed
import torch.utils.checkpoint
from metrl.engines.megatron.offload import (
    BoundaryOffloadPool,
    offloaded_checkpoint,
)

_LOG = logging.getLogger(__name__)

# Reserve at least 4 GiB or 8% of total device VRAM for CUDA caching-allocator
# fragmentation, chunked unembedding logits, and grouped-GEMM workspaces on top
# of the per-pack working activation estimate before uncheckpointing layers.
_MIN_VRAM_RESERVE_BYTES = 4 * (1 << 30)
_VRAM_RESERVE_FRACTION = 0.08
# Variable-length packs leave non-coalescable slabs inside PyTorch's caching
# allocator; discount cached-but-unallocated bytes so long documents do not
# saturate raw driver VRAM and trigger multi-second `cudaMalloc` retry stalls.
_CACHED_FREE_USABLE_FRACTION = 0.78

type _LayerMode = Literal["full", "mlp", "none"]


def cfg_int(cfg: Mapping[str, object], key: str, default: int, *, min_value: int = 0) -> int:
    """Reads an integer field `>= min_value` from an HF config dict."""
    value = cfg.get(key)
    if isinstance(value, int) and not isinstance(value, bool) and value >= min_value:
        return value
    return default


def decoder_layers(chunks: Sequence[torch.nn.Module]) -> list[torch.nn.Module]:
    """Returns every `decoder.layers` module across `chunks`, unwrapping
    `Float16Module` and VLM `language_model` containers."""
    layers: list[torch.nn.Module] = []
    for chunk in chunks:
        model: object = getattr(chunk, "module", chunk)
        language_model = getattr(model, "language_model", None)
        if language_model is not None:
            model = getattr(language_model, "module", language_model)
        decoder = getattr(model, "decoder", None)
        mod_layers = getattr(decoder, "layers", None)
        if isinstance(mod_layers, torch.nn.ModuleList):
            layers.extend(mod_layers)
    return layers


def adapter_parameters(layer: torch.nn.Module) -> list[torch.nn.Parameter]:
    """Returns every `MultiLoRA` adapter parameter inside `layer`."""
    params: list[torch.nn.Parameter] = []
    for sub in layer.modules():
        adapters = getattr(sub, "adapters", None)
        if isinstance(adapters, torch.nn.ModuleList):
            for adapter in adapters:
                params.extend(adapter.parameters())
    return params


def _has_parameters(module: object) -> bool:
    return isinstance(module, torch.nn.Module) and any(True for _ in module.parameters())


def _is_linear_attn_module(module: object) -> bool:
    return isinstance(module, torch.nn.Module) and (
        hasattr(module, "in_proj") or hasattr(module, "conv1d")
    )


def _is_sparse_attn_layer(layer: torch.nn.Module) -> bool:
    """Returns True when `layer` contains a sparse-attention indexer (e.g.
    Qwen4 QSA) whose forward recomputation is much costlier than a linear or
    dense attention layer."""
    return any(getattr(mod, "indexer", None) is not None for mod in layer.modules())


def _moe_mlp_submodule(layer: torch.nn.Module) -> torch.nn.Module | None:
    """Returns `layer.mlp` when it is a bias-free routed MoE MLP suitable for
    MLP-only activation checkpointing."""
    mlp = getattr(layer, "mlp", None)
    if (
        isinstance(mlp, torch.nn.Module)
        and hasattr(mlp, "router")
        and hasattr(mlp, "experts")
        and not bool(getattr(getattr(mlp, "config", None), "add_bias_linear", False))
    ):
        return mlp
    return None


@dataclass(slots=True)
class AdaptiveRecompute:
    """Per-pack selective activation-checkpointing controller.

    Supports three per-layer modes (`"full"`, `"mlp"`, `"none"`). On sparse
    attention MoE layers (such as Qwen4 QSA), `"mlp"` keeps the expensive
    indexer + sparse-attention forward activations while still checkpointing
    the MoE MLP. On split-layer hybrids (such as Qwen3.8 MambaStack where
    MLP, full-attention, and linear-attention live in separate layers),
    `layer_full_bytes` and `priority_none_order` size each layer by its actual
    submodules and uncheckpoint highest-compute-per-byte layers first. Direct
    assignment to `checkpoint_layers` remains supported for callers that pin a
    uniform leading-`K` full-layer schedule.
    """

    num_layers: int
    bytes_per_token_per_layer: int
    base_working_bytes_per_token: int
    device: torch.device
    _checkpoint_layers: int
    attn_bytes_per_token_per_layer: int = 0
    mlp_bytes_per_token_per_layer: int = 0
    sparse_mlp_layers: frozenset[int] = field(default_factory=frozenset)
    layer_full_bytes: list[int] = field(default_factory=list)
    priority_none_order: tuple[int, ...] = ()
    layer_modes: list[_LayerMode] = field(default_factory=list)
    boundary_bytes_per_token: int = 0
    offload_pool: BoundaryOffloadPool | None = None
    chunked_moe_layers: Mapping[int, tuple[int, int]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.layer_modes and self.num_layers > 0:
            self._set_uniform(self._checkpoint_layers)

    def _set_uniform(self, count: int) -> None:
        clamped = max(0, min(self.num_layers, count))
        self._checkpoint_layers = clamped
        self.layer_modes = ["full" if i < clamped else "none" for i in range(self.num_layers)]

    @property
    def checkpoint_layers(self) -> int:
        return self._checkpoint_layers

    @checkpoint_layers.setter
    def checkpoint_layers(self, value: int) -> None:
        self._set_uniform(value)

    def choose(
        self,
        pack_tokens: int,
        *,
        extra_reserved_bytes: int = 0,
        force_full: bool = False,
        min_offload_layers: int = 0,
    ) -> int:
        """Picks per-layer checkpoint modes (`"full"` / `"mlp"` / `"none"`) for
        one pack from live device memory, leaving headroom for fragmentation
        and unallocated gradient buffers. Returns the count of full-layer
        checkpointed layers."""
        if (
            self.device.type != "cuda"
            or pack_tokens <= 0
            or self.bytes_per_token_per_layer <= 0
            or self.num_layers <= 0
        ):
            if self.offload_pool is not None:
                self.offload_pool.configure(0, 0, 0)
            self._set_uniform(self.num_layers)
            return self.num_layers
        if self.offload_pool is not None and self.boundary_bytes_per_token > 0:
            # Working activations of one recomputed decoder layer: chunked MoE
            # MLP (only when `pack_tokens > min_trigger`), attention + HC
            # intermediates, and live backward boundary slabs (`mid`,
            # `grad_out`, `grad_h`, plus `grad_mid` under split-MLP backward).
            moe_per_tok = (
                self.mlp_bytes_per_token_per_layer
                if self.mlp_bytes_per_token_per_layer > 0
                else self.bytes_per_token_per_layer // 2
            )
            attn_per_tok = (
                self.attn_bytes_per_token_per_layer
                if self.attn_bytes_per_token_per_layer > 0
                else self.bytes_per_token_per_layer // 2
            )
            if self.chunked_moe_layers:
                max_chunk = max(chunk for chunk, _ in self.chunked_moe_layers.values())
                min_trigger = min(trigger for _, trigger in self.chunked_moe_layers.values())
                if pack_tokens > min_trigger:
                    mlp_working_tokens = min(pack_tokens, max_chunk)
                    extra_boundaries = 4
                else:
                    mlp_working_tokens = pack_tokens
                    extra_boundaries = 3
            else:
                mlp_working_tokens = pack_tokens
                extra_boundaries = 3
            working_no_boundaries = (
                int(moe_per_tok * 1.5 * mlp_working_tokens)
                + (attn_per_tok + extra_boundaries * self.boundary_bytes_per_token) * pack_tokens
            )
            offloaded = self.offload_pool.configure(
                pack_tokens,
                self.boundary_bytes_per_token,
                working_no_boundaries,
                extra_reserved_bytes=extra_reserved_bytes,
                min_offload_layers=min_offload_layers,
            )
            if offloaded > 0 or force_full:
                self._set_uniform(self.num_layers)
                return self.num_layers
        if force_full:
            self._set_uniform(self.num_layers)
            return self.num_layers
        free_driver, total = torch.cuda.mem_get_info(self.device)
        cached_free = max(
            0,
            int(torch.cuda.memory_reserved(self.device))
            - int(torch.cuda.memory_allocated(self.device)),
        )
        headroom = int(free_driver) + int(cached_free * _CACHED_FREE_USABLE_FRACTION)
        reserve = max(_MIN_VRAM_RESERVE_BYTES, int(int(total) * _VRAM_RESERVE_FRACTION))
        working = self.base_working_bytes_per_token * pack_tokens
        available = headroom - reserve - extra_reserved_bytes - working
        if available <= 0:
            self._set_uniform(self.num_layers)
            return self.num_layers

        per_layer = self.bytes_per_token_per_layer * pack_tokens
        modes: list[_LayerMode] = ["full"] * self.num_layers

        # Pass 1: upgrade sparse-attention MoE layers (e.g. Qwen4 QSA) from
        # full-layer to MLP-only checkpointing first (highest recompute-time
        # saved per byte when VRAM is tight on long packs).
        if (
            self.sparse_mlp_layers
            and 0 < self.attn_bytes_per_token_per_layer < self.bytes_per_token_per_layer
        ):
            attn_cost = self.attn_bytes_per_token_per_layer * pack_tokens
            for idx in sorted(self.sparse_mlp_layers, reverse=True):
                if available >= attn_cost:
                    modes[idx] = "mlp"
                    available -= attn_cost

        # Pass 2: upgrade sparse-attention MoE layers from MLP-only to fully
        # uncheckpointed before uncheckpointing dense/linear-attention layers
        # (keeping an MoE MLP costs ~3x less VRAM than keeping GDN attention
        # while avoiding two grouped GEMMs, permute/unpermute, and SwiGLU).
        mlp_cost = max(
            1,
            (
                self.mlp_bytes_per_token_per_layer
                if self.mlp_bytes_per_token_per_layer > 0
                else self.bytes_per_token_per_layer - self.attn_bytes_per_token_per_layer
            )
            * pack_tokens,
        )
        for idx in sorted(self.sparse_mlp_layers, reverse=True):
            if modes[idx] == "mlp" and available >= mlp_cost:
                modes[idx] = "none"
                available -= mlp_cost

        # Pass 3: upgrade remaining layers from full-layer to uncheckpointed
        # while VRAM headroom permits (highest compute-per-byte split layers
        # first, or trailing layers on uniform stacks so backward frees them
        # before earlier checkpointed layers recompute).
        order = self.priority_none_order or range(self.num_layers - 1, -1, -1)
        for idx in order:
            if modes[idx] != "full":
                continue
            cost = self.layer_full_bytes[idx] * pack_tokens if self.layer_full_bytes else per_layer
            if available >= cost:
                modes[idx] = "none"
                available -= cost
            elif not self.priority_none_order:
                break

        self.layer_modes = modes
        # Count only full-layer checkpoints so OOM recovery sees `chosen_k <
        # num_layers` whenever any layer is in `"mlp"` or `"none"` mode and can
        # tighten all the way to full-layer recomputation on retry.
        self._checkpoint_layers = sum(1 for mode in modes if mode == "full")
        return self._checkpoint_layers

    def on_oom(self, pack_tokens: int) -> None:
        """Conservatively widens the per-layer activation estimate after an OOM
        and forces full recomputation for the retry."""
        self.bytes_per_token_per_layer = int(self.bytes_per_token_per_layer * 1.5) + 1
        self.attn_bytes_per_token_per_layer = int(self.attn_bytes_per_token_per_layer * 1.5) + 1
        self.mlp_bytes_per_token_per_layer = int(self.mlp_bytes_per_token_per_layer * 1.5) + 1
        if self.layer_full_bytes:
            self.layer_full_bytes = [int(b * 1.5) + 1 for b in self.layer_full_bytes]
        self._set_uniform(self.num_layers)
        _LOG.warning(
            "widened adaptive recompute slope to %.1f KiB/tok/layer after OOM on %d-token pack",
            self.bytes_per_token_per_layer / 1024.0,
            pack_tokens,
        )

    def force_full(self) -> None:
        if self.offload_pool is not None:
            self.offload_pool.offload_layers = 0
            self.offload_pool.clear()
        self._set_uniform(self.num_layers)

    def clear_offload(self) -> None:
        if self.offload_pool is not None:
            self.offload_pool.clear()

    def sync_modes(self, group: torch.distributed.ProcessGroup) -> None:
        """Synchronizes per-layer recompute modes and boundary-offload depth
        across a CP group so every rank executes identical backward recompute
        collectives and host-cache decisions."""
        if not self.layer_modes:
            return
        code_map: dict[_LayerMode, int] = {"none": 0, "mlp": 1, "full": 2}
        inv_map: tuple[_LayerMode, ...] = ("none", "mlp", "full")
        codes = torch.tensor(
            [code_map[m] for m in self.layer_modes],
            dtype=torch.int32,
            device=self.device,
        )
        torch.distributed.all_reduce(codes, op=torch.distributed.ReduceOp.MAX, group=group)
        self.layer_modes = [inv_map[int(v)] for v in codes.tolist()]
        self._checkpoint_layers = sum(1 for m in self.layer_modes if m == "full")
        if self.offload_pool is not None and self.offload_pool.sync_group(group) > 0:
            self._set_uniform(self.num_layers)


def _detect_hc_streams(chunks: Sequence[torch.nn.Module]) -> int:
    streams = 1
    for chunk in chunks:
        for module in chunk.modules():
            if hasattr(module, "hc_norm"):
                n = getattr(module, "n", None)
                if isinstance(n, int) and not isinstance(n, bool) and n > streams:
                    streams = n
    return streams


def _estimate_layer_activation_bytes(
    text_config: Mapping[str, object],
    chunks: Sequence[torch.nn.Module],
    layers: Sequence[torch.nn.Module],
) -> tuple[int, int, int, int, list[int], tuple[int, ...]]:
    """Estimates conservative saved activation bytes per token per decoder
    layer `(per_layer, working, attn_and_hc, mlp, layer_full_bytes,
    priority_none_order)` from HF config and actual layer submodules."""
    hidden = max(1, cfg_int(text_config, "hidden_size", 2048))
    num_experts_per_tok = cfg_int(text_config, "num_experts_per_tok", 0)
    moe_inter = cfg_int(text_config, "moe_intermediate_size", 0)
    shared_inter = cfg_int(text_config, "shared_expert_intermediate_size", 0)
    dense_inter = cfg_int(text_config, "intermediate_size", 4 * hidden)
    linear_v_dim = cfg_int(text_config, "linear_num_value_heads", 0) * cfg_int(
        text_config, "linear_value_head_dim", 0
    )
    hc_streams = _detect_hc_streams(chunks)

    moe_mlp_bytes = (
        int(
            2
            * (
                num_experts_per_tok * (hidden + 3 * moe_inter)
                + (hidden + 3 * shared_inter if shared_inter > 0 else 0)
            )
            * 1.15
        )
        if num_experts_per_tok > 0 and moe_inter > 0
        else 0
    )
    # Dense SwiGLU MLP retains fc1 input (hidden), gate+up (2*inter), and fc2
    # input (inter) in BF16, plus a 15% margin for norm/LoRA intermediates.
    dense_mlp_bytes = int(2 * (hidden + 3 * dense_inter) * 1.15)
    sparse_attn_and_hc = 60 * hidden + 4 * hc_streams * hidden
    combined_attn_and_hc = 24 * hidden + 4 * hc_streams * hidden
    split_attn_bytes = 18 * hidden
    split_linear_attn_bytes = int((16 * hidden + 12 * linear_v_dim) * 1.10)
    linear_attn_extra = 12 * linear_v_dim

    layer_full_bytes: list[int] = []
    mlp_only: list[int] = []
    dense_attn_only: list[int] = []
    other_split: list[int] = []
    is_split_stack = False
    for idx, layer in enumerate(layers):
        attn_mod = getattr(layer, "self_attention", None)
        mlp_mod = getattr(layer, "mlp", None)
        has_attn = _has_parameters(attn_mod)
        has_mlp = _has_parameters(mlp_mod)
        is_moe = _moe_mlp_submodule(layer) is not None and moe_mlp_bytes > 0
        is_sparse = _is_sparse_attn_layer(layer)
        is_linear = has_attn and _is_linear_attn_module(attn_mod)

        if has_mlp and not has_attn:
            is_split_stack = True
            layer_full_bytes.append(moe_mlp_bytes if is_moe else dense_mlp_bytes)
            mlp_only.append(idx)
        elif has_attn and not has_mlp:
            is_split_stack = True
            if is_linear:
                layer_full_bytes.append(split_linear_attn_bytes)
                other_split.append(idx)
            else:
                layer_full_bytes.append(sparse_attn_and_hc if is_sparse else split_attn_bytes)
                dense_attn_only.append(idx)
        else:
            mlp_b = moe_mlp_bytes if is_moe else dense_mlp_bytes
            if is_sparse:
                attn_b = sparse_attn_and_hc
            elif is_linear:
                attn_b = sparse_attn_and_hc + linear_attn_extra
            else:
                attn_b = combined_attn_and_hc
            layer_full_bytes.append(attn_b + mlp_b)
            other_split.append(idx)

    per_layer = (
        max(layer_full_bytes) if layer_full_bytes else combined_attn_and_hc + dense_mlp_bytes
    )
    # Full checkpointing still retains one BF16 input boundary per layer plus
    # active-layer forward/backward temporaries.
    boundary_bytes = len(layers) * 2 * hc_streams * hidden
    working = max(boundary_bytes + int(per_layer * 1.5), 256 * 1024)
    # On split-layer hybrids (e.g. Qwen3.8), uncheckpoint MLP layers first
    # (~37 ms/GiB), then full-attention layers (~33 ms/GiB), then linear-attn
    # layers (~16 ms/GiB), working from the tail forward within each group.
    priority_none_order: tuple[int, ...] = (
        tuple(reversed(mlp_only)) + tuple(reversed(dense_attn_only)) + tuple(reversed(other_split))
        if is_split_stack
        else ()
    )
    return (
        per_layer,
        working,
        sparse_attn_and_hc,
        moe_mlp_bytes if moe_mlp_bytes > 0 else dense_mlp_bytes,
        layer_full_bytes,
        priority_none_order,
    )


def install_adaptive_recompute(
    chunks: Sequence[torch.nn.Module],
    device: torch.device,
    text_config: Mapping[str, object],
    *,
    local_world_size: int | None = None,
    chunked_moe: Mapping[int, tuple[int, int]] | None = None,
) -> AdaptiveRecompute | None:
    """Installs adaptive per-layer activation checkpointing on every decoder
    layer after wrapping. Handles all Megatron bases uniformly (dense,
    split-layer hybrids like Qwen3.8, Qwen4 MoE, and sharded-base SPMD where
    checkpointing stays inside `FrozenBaseSharder`)."""
    layers = decoder_layers(chunks)
    if not layers:
        _LOG.warning("per-layer activation checkpointing is off: no decoder layers found")
        return None

    (
        per_layer,
        working,
        attn_and_hc,
        mlp_bytes,
        layer_full_bytes,
        priority_none_order,
    ) = _estimate_layer_activation_bytes(text_config, chunks, layers)
    sparse_mlp_layers = frozenset(
        idx
        for idx, layer in enumerate(layers)
        if _is_sparse_attn_layer(layer) and _moe_mlp_submodule(layer) is not None
    )

    hc_streams = _detect_hc_streams(chunks)
    boundary_bytes_per_token = 2 * hc_streams * cfg_int(text_config, "hidden_size", 2048)
    offload_pool = (
        BoundaryOffloadPool(len(layers), device, local_world_size=local_world_size)
        if device.type == "cuda" and len(layers) > 1
        else None
    )
    controller = AdaptiveRecompute(
        num_layers=len(layers),
        bytes_per_token_per_layer=per_layer,
        base_working_bytes_per_token=working,
        device=device,
        _checkpoint_layers=len(layers),
        attn_bytes_per_token_per_layer=attn_and_hc,
        mlp_bytes_per_token_per_layer=mlp_bytes,
        sparse_mlp_layers=sparse_mlp_layers,
        layer_full_bytes=layer_full_bytes,
        priority_none_order=priority_none_order,
        boundary_bytes_per_token=boundary_bytes_per_token,
        offload_pool=offload_pool,
        chunked_moe_layers=dict(chunked_moe) if chunked_moe else {},
    )
    for layer_idx, layer in enumerate(layers):
        _wrap_module_recompute(layer, adapter_parameters(layer), layer_idx, controller, "full")
        if layer_idx in sparse_mlp_layers:
            mlp = _moe_mlp_submodule(layer)
            assert mlp is not None, "sparse MLP-only layers must expose an MoE MLP submodule"
            _wrap_module_recompute(mlp, adapter_parameters(mlp), layer_idx, controller, "mlp")
    _LOG.info(
        "enabled adaptive activation checkpointing for %d layer(s) "
        "(max %.1f KiB/tok/layer; %d sparse MLP-only, split=%s)",
        len(layers),
        per_layer / 1024.0,
        len(sparse_mlp_layers),
        bool(priority_none_order),
    )
    return controller


def _wrap_module_recompute(
    module: torch.nn.Module,
    adapter_params: Sequence[torch.nn.Parameter],
    layer_idx: int,
    controller: AdaptiveRecompute,
    active_mode: _LayerMode,
) -> None:
    orig_forward = module.forward

    def forward(
        _self: torch.nn.Module, hidden_states: torch.Tensor, *args: object, **kwargs: object
    ) -> object:
        if not torch.is_grad_enabled() or controller.layer_modes[layer_idx] != active_mode:
            return orig_forward(hidden_states, *args, **kwargs)
        if not hidden_states.requires_grad and not any(p.requires_grad for p in adapter_params):
            with torch.no_grad():
                return orig_forward(hidden_states, *args, **kwargs)

        returns_tuple = [False]

        def run(h: torch.Tensor, *_anchor: torch.Tensor) -> torch.Tensor:
            res = orig_forward(h, *args, **kwargs)
            if isinstance(res, tuple):
                out, ctx = res
                assert ctx is None, "per-layer checkpointing needs a module that returns no context"
                returns_tuple[0] = True
                return cast(torch.Tensor, out)
            return cast(torch.Tensor, res)

        use_offload = (
            active_mode == "full"
            and controller.offload_pool is not None
            and layer_idx < controller.offload_pool.offload_layers
        )
        moe_sub = getattr(module, "mlp", None)
        moe_chunk_cfg = (
            controller.chunked_moe_layers.get(id(moe_sub)) if moe_sub is not None else None
        )
        fwd_attn = getattr(module, "_forward_attention", None)
        fwd_mlp = getattr(module, "_forward_mlp", None)
        can_split_mlp = (
            active_mode == "full"
            and moe_chunk_cfg is not None
            and int(hidden_states.shape[0]) > moe_chunk_cfg[1]
            and hidden_states.ndim == 3
            and int(hidden_states.shape[1]) == 1
            and len(args) <= 8
            and kwargs.get("packed_seq_params") is None
            and kwargs.get("padding_mask") is None
            and kwargs.get("inference_context") is None
            and kwargs.get("residual_stream_recompute_context") is None
            and callable(fwd_attn)
            and callable(fwd_mlp)
        )
        if use_offload or can_split_mlp:
            attn_fn = None
            mlp_fn = None
            split_chunk_tokens = moe_chunk_cfg[0] if moe_chunk_cfg is not None else 0
            if can_split_mlp and callable(fwd_attn) and callable(fwd_mlp):
                seq_len_full = int(hidden_states.shape[0])
                raw_input_ids = kwargs.get("input_ids")
                input_ids_t = raw_input_ids if isinstance(raw_input_ids, torch.Tensor) else None
                router = getattr(moe_sub, "router", None)
                rr = getattr(router, "router_replay", None)

                def _attn_only(h: torch.Tensor) -> torch.Tensor:
                    mid, ctx = cast(tuple[torch.Tensor, object], fwd_attn(h, *args, **kwargs))
                    assert ctx is None, (
                        "split-MLP checkpointing requires attention returning no context"
                    )
                    return mid

                def _mlp_chunk(c_in: torch.Tensor, lo: int, hi: int) -> torch.Tensor:
                    sub_ids = input_ids_t[:, lo:hi] if input_ids_t is not None else None
                    saved_target = None
                    sliced_rr = False
                    if rr is not None and getattr(rr, "router_replay_action", None) is not None:
                        target = getattr(rr, "target_topk_idx", None)
                        if (
                            isinstance(target, torch.Tensor)
                            and int(target.shape[0]) == seq_len_full
                        ):
                            saved_target = target
                            rr.target_topk_idx = target[lo:hi]
                            sliced_rr = True
                    try:
                        if sub_ids is not None:
                            return cast(
                                torch.Tensor,
                                fwd_mlp(
                                    c_in,
                                    None,
                                    padding_mask=None,
                                    packed_seq_params=None,
                                    input_ids=sub_ids,
                                ),
                            )
                        return cast(
                            torch.Tensor,
                            fwd_mlp(c_in, None, padding_mask=None, packed_seq_params=None),
                        )
                    finally:
                        if sliced_rr and rr is not None:
                            rr.target_topk_idx = saved_target

                attn_fn = _attn_only
                mlp_fn = _mlp_chunk
            out = offloaded_checkpoint(
                run,
                layer_idx,
                controller.offload_pool,
                hidden_states,
                use_offload=use_offload,
                attn_fn=attn_fn,
                mlp_fn=mlp_fn,
                chunk_tokens=split_chunk_tokens if split_chunk_tokens > 0 else 1,
            )
            return (out, None) if returns_tuple[0] else out

        # Reentrant mode: non-reentrant checkpointing has leaked CUDA storages
        # under the torch.compile wrappers in fusions.py.
        if hidden_states.requires_grad:
            out = torch.utils.checkpoint.checkpoint(
                run, hidden_states, use_reentrant=True, preserve_rng_state=False
            )
            return (out, None) if returns_tuple[0] else out
        # Reentrant checkpointing outputs require grad only when an input does.
        # The first layer's input comes from frozen embeddings, so pass a leaf
        # that requires grad to keep the backward node.
        anchor = hidden_states.new_empty((), requires_grad=True)
        out = torch.utils.checkpoint.checkpoint(
            run, hidden_states, anchor, use_reentrant=True, preserve_rng_state=False
        )
        return (out, None) if returns_tuple[0] else out

    module.forward = types.MethodType(forward, module)
