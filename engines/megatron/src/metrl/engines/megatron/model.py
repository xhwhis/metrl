"""Loaded Megatron-Bridge `GPTModel` wrapped with `MultiLoRA` plus exact HF PEFT
adapter conversion (export and lossless fused-QKV/MLP import)."""

import contextlib
import logging
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Protocol, cast

import torch
import torch.nn.functional as F
from metrl.engines.megatron.qwen4 import PlePrefetcher, Qwen4ChunkedOps
from metrl.engines.megatron.recompute import AdaptiveRecompute
from metrl.engines.megatron.routing import RouterReplayController
from metrl.engines.megatron.single_slot import SingleSlotRoute
from metrl.engines.megatron.transient import TransientCaches
from metrl.worker import (
    ATTN_MODULES,
    LINEAR_ATTN_MODULES,
    MLP_MODULES,
    MOE_EXPERT_MODULES,
    UNEMBEDDING,
    AdapterWeights,
    HFModelSpec,
    LoraLayers,
    TensorData,
)

# Tinker scales LoRA by 32 / rank.
ALPHA = 32.0

_LOG = logging.getLogger(__name__)

_ATTN_MEGATRON = frozenset({"linear_qkv", "linear_proj", "in_proj", "out_proj"})
_MLP_MEGATRON = frozenset({"linear_fc1", "linear_fc2"})
_UNEMBED_MEGATRON = "output_layer"
_LAYER_RE = re.compile(r"\.layers\.(\d+)\.")


class AdapterPair(Protocol):
    """One slot's `ParallelLinearAdapter` inside `MultiLoRALinear.adapters`."""

    linear_in: torch.nn.Module
    linear_out: torch.nn.Module


class MultiLoraModule(Protocol):
    """Megatron-Bridge `MultiLoRALinear` wrapper surface."""

    adapters: torch.nn.ModuleList
    rank_values: list[float] | torch.Tensor
    alpha_values: list[float] | torch.Tensor
    max_rank: int
    n_adapters: int


class BaseSharder(Protocol):
    """Minimal frozen-base sharder surface held on `LoadedBase` so `model.py`
    stays independent of `metrl.engines.megatron.spmd`."""

    transient_unsharded_bytes: int

    def reshard_all(self) -> None: ...


class CpController(Protocol):
    """Minimal context-parallel controller surface held on `LoadedBase` so
    `model.py` stays independent of `metrl.engines.megatron.spmd`."""

    pad_align: int
    ple_lead_max: int

    def release_caches(self) -> None: ...


class GptModel(Protocol):
    """Megatron-Core `GPTModel` surface used to run the backbone and the
    unembedding separately."""

    post_process: bool
    share_embeddings_and_output_weights: bool
    output_layer: torch.nn.Module

    def __call__(
        self,
        *,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        attention_mask: None,
        packed_seq_params: object = None,
    ) -> torch.Tensor: ...

    def shared_embedding_or_output_weight(self) -> torch.Tensor: ...


@dataclass(frozen=True, slots=True)
class WrappedSlotModule:
    """One `MultiLoRALinear` module inside the resident Megatron base."""

    name: str
    leaf: str
    group: str
    layer_index: int | None
    input_dims: int
    output_dims: int
    module: MultiLoraModule
    num_experts: int = 0
    shared_expert: bool = False

    def a_shape(self, rank: int) -> list[int]:
        if self.num_experts > 0:
            return [self.num_experts, rank, self.input_dims]
        return [rank, self.input_dims]

    def b_shape(self, rank: int) -> list[int]:
        if self.num_experts > 0:
            return [self.num_experts, self.output_dims, rank]
        return [self.output_dims, rank]


@dataclass(frozen=True, slots=True)
class LoadedBase:
    """A resident frozen Megatron base model wrapped with `MultiLoRA` slots."""

    spec: HFModelSpec
    chunks: list[torch.nn.Module]
    wrappers: dict[str, WrappedSlotModule]
    device: torch.device
    dtype: torch.dtype
    max_lora_rank: int
    gpu_slots: int
    score_chunk_size: int
    supports_chunked_head: bool
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    attn_output_gate: bool = False
    use_mrope: bool = False
    gdn_qkv_dim: int | None = None
    gdn_qkvz_dim: int | None = None
    gdn_beta_alpha_dim: int | None = None
    single_slot: SingleSlotRoute | None = None
    ple_prefetch: PlePrefetcher | None = None
    qwen4_ops: Qwen4ChunkedOps | None = None
    recompute: AdaptiveRecompute | None = None
    router_replay: RouterReplayController | None = None
    base_shard: BaseSharder | None = None
    cp: CpController | None = None
    cp_min_tokens: int = 0
    pack_max_tokens: int = 0
    supports_packed_thd: bool = False
    transient_caches: TransientCaches = field(default_factory=TransientCaches)


def inspect_wrappers(
    model_chunk: torch.nn.Module,
    *,
    layer_index_divisor: int = 1,
) -> dict[str, WrappedSlotModule]:
    """Finds every `MultiLoRALinear` module in `model_chunk` and classifies it
    into `attn`, `mlp`, or `unembed`. `layer_index_divisor` maps split-hybrid
    Megatron decoder indices (e.g. `megatron-bridge` 0.8 `Qwen35VL` splitting
    each HF block into even mixer + odd MLP layers) back to HF layer indices."""
    from megatron.bridge.peft.multi_lora_layers import MultiLoRALinear

    found: dict[str, WrappedSlotModule] = {}
    for name, module in model_chunk.named_modules():
        if not isinstance(module, MultiLoRALinear):
            continue
        leaf = name.rsplit(".", 1)[-1]
        if leaf in _ATTN_MEGATRON:
            group = "attn"
        elif leaf in _MLP_MEGATRON:
            group = "mlp"
        elif leaf == _UNEMBED_MEGATRON:
            group = "unembed"
        else:
            continue
        match = _LAYER_RE.search(name)
        layer_index = int(match.group(1)) // layer_index_divisor if match else None
        first_adapter = cast(AdapterPair, module.adapters[0])
        in_weight = cast(torch.Tensor, first_adapter.linear_in.weight)
        out_weight = cast(torch.Tensor, first_adapter.linear_out.weight)
        if in_weight.ndim == 3 and out_weight.ndim == 3:
            if in_weight.shape[0] != out_weight.shape[0]:
                raise ValueError(
                    f"Megatron MoE wrapper {name!r} has mismatched expert counts: "
                    f"{tuple(in_weight.shape)} vs {tuple(out_weight.shape)}"
                )
            num_experts = int(in_weight.shape[0])
            input_dims = int(in_weight.shape[2])
            output_dims = int(out_weight.shape[1])
            shared_expert = False
        elif in_weight.ndim == 2 and out_weight.ndim == 2:
            num_experts = 0
            input_dims = int(in_weight.shape[1])
            output_dims = int(out_weight.shape[0])
            shared_expert = ".shared_experts." in name
        else:
            raise ValueError(
                f"Megatron wrapper {name!r} has unsupported adapter shapes "
                f"{tuple(in_weight.shape)} / {tuple(out_weight.shape)}"
            )
        found[name] = WrappedSlotModule(
            name=name,
            leaf=leaf,
            group=group,
            layer_index=layer_index,
            input_dims=input_dims,
            output_dims=output_dims,
            module=cast(MultiLoraModule, module),
            num_experts=num_experts,
            shared_expert=shared_expert,
        )
    if not found:
        raise ValueError("Megatron MultiLoRA wrapped zero target modules")
    return found


def selected_wrappers(
    wrappers: Mapping[str, WrappedSlotModule], lora_layers: LoraLayers
) -> dict[str, WrappedSlotModule]:
    """Subset of `wrappers` enabled by `lora_layers`."""
    selected = {
        name: info
        for name, info in wrappers.items()
        if (info.group == "attn" and lora_layers.attn)
        or (info.group == "mlp" and lora_layers.mlp)
        or (info.group == "unembed" and lora_layers.unembed)
    }
    if not selected:
        raise ValueError("lora_layers selects no modules on this base")
    return selected


def verify_wrappers_match_spec(
    spec: HFModelSpec,
    wrappers: Mapping[str, WrappedSlotModule],
    *,
    num_attention_heads: int,
    num_key_value_heads: int,
    head_dim: int,
    attn_output_gate: bool = False,
    gdn_qkv_dim: int | None = None,
    gdn_qkvz_dim: int | None = None,
    gdn_beta_alpha_dim: int | None = None,
) -> None:
    """Verifies that `wrappers` covers `spec.base.lora_modules` 1:1 with exact
    dimensions, rejecting MoE or padded-vocab mismatches at startup."""
    expected = spec.base.lora_modules
    covered: set[str] = set()
    prefix = spec.layer_prefix
    q_mult = 2 if attn_output_gate else 1
    q_out = q_mult * num_attention_heads * head_dim
    kv_out = num_key_value_heads * head_dim

    def check_dim(path: str, input_dims: int, output_dims: int, *, num_experts: int = 0) -> None:
        mod = expected.get(path)
        if mod is None:
            raise ValueError(f"Megatron wrapped {path!r}, which is absent from HF lora_modules")
        if (mod.input_dims, mod.output_dims, mod.num_experts) != (
            input_dims,
            output_dims,
            num_experts,
        ):
            raise ValueError(
                f"Megatron wrapper for {path!r} has dims "
                f"({input_dims}, {output_dims}, experts={num_experts}), "
                f"expected ({mod.input_dims}, {mod.output_dims}, experts={mod.num_experts})"
            )
        covered.add(path)

    for info in wrappers.values():
        if info.leaf == _UNEMBED_MEGATRON:
            check_dim(UNEMBEDDING, info.input_dims, info.output_dims)
            continue
        if info.layer_index is None:
            raise ValueError(f"Megatron wrapper {info.name!r} has no transformer layer index")
        layer = info.layer_index
        if info.leaf == "linear_proj":
            check_dim(f"{prefix}.{layer}.self_attn.o_proj", info.input_dims, info.output_dims)
        elif info.leaf == "out_proj":
            check_dim(f"{prefix}.{layer}.linear_attn.out_proj", info.input_dims, info.output_dims)
        elif info.leaf == "in_proj":
            if gdn_qkv_dim is None or gdn_qkvz_dim is None or gdn_beta_alpha_dim is None:
                raise ValueError(
                    f"layer {layer}: wrapped GDN in_proj without linear_attn config dimensions"
                )
            if info.output_dims != gdn_qkvz_dim + gdn_beta_alpha_dim:
                raise ValueError(
                    f"layer {layer}: in_proj output_dims {info.output_dims} != "
                    f"qkvz({gdn_qkvz_dim}) + beta_alpha({gdn_beta_alpha_dim})"
                )
            check_dim(f"{prefix}.{layer}.linear_attn.in_proj_qkv", info.input_dims, gdn_qkv_dim)
            check_dim(
                f"{prefix}.{layer}.linear_attn.in_proj_z",
                info.input_dims,
                gdn_qkvz_dim - gdn_qkv_dim,
            )
        elif info.leaf == "linear_fc2":
            if info.num_experts > 0:
                check_dim(
                    f"{prefix}.{layer}.mlp.experts.down_proj",
                    info.input_dims,
                    info.output_dims,
                    num_experts=info.num_experts,
                )
            else:
                mlp = "mlp.shared_expert" if info.shared_expert else "mlp"
                check_dim(f"{prefix}.{layer}.{mlp}.down_proj", info.input_dims, info.output_dims)
        elif info.leaf == "linear_fc1":
            if info.num_experts > 0:
                check_dim(
                    f"{prefix}.{layer}.mlp.experts.gate_up_proj",
                    info.input_dims,
                    info.output_dims,
                    num_experts=info.num_experts,
                )
            else:
                if info.output_dims % 2 != 0:
                    raise ValueError(
                        f"layer {layer}: linear_fc1 output_dims {info.output_dims} is not even"
                    )
                half = info.output_dims // 2
                mlp = "mlp.shared_expert" if info.shared_expert else "mlp"
                check_dim(f"{prefix}.{layer}.{mlp}.gate_proj", info.input_dims, half)
                check_dim(f"{prefix}.{layer}.{mlp}.up_proj", info.input_dims, half)
        elif info.leaf == "linear_qkv":
            if info.output_dims != q_out + 2 * kv_out:
                raise ValueError(
                    f"layer {layer}: linear_qkv output_dims {info.output_dims} != "
                    f"q({q_out}) + 2*kv({kv_out})"
                )
            check_dim(f"{prefix}.{layer}.self_attn.q_proj", info.input_dims, q_out)
            check_dim(f"{prefix}.{layer}.self_attn.k_proj", info.input_dims, kv_out)
            check_dim(f"{prefix}.{layer}.self_attn.v_proj", info.input_dims, kv_out)
        else:
            raise ValueError(f"unsupported Megatron wrapper leaf {info.leaf!r}")

    missing = set(expected) - covered
    if missing:
        sample = ", ".join(sorted(missing)[:5])
        raise ValueError(
            f"Megatron MultiLoRA did not wrap {len(missing)} HF lora_modules (e.g. {sample})"
        )


def _route_probe_slot(
    chunks: list[torch.nn.Module],
    device: torch.device,
    route_slots: int | None,
    tokens: int,
) -> None:
    if route_slots is None:
        return
    assert route_slots > 0, "route_slots must be positive when MultiLoRA routing is active"
    import megatron.bridge.peft.multi_lora_layers as mll

    mll.set_tokens_per_adapter_slot(
        chunks, torch.tensor([tokens, *([0] * (route_slots - 1))], device=device)
    )


def probe_chunked_head(
    chunks: list[torch.nn.Module],
    device: torch.device,
    vocab_size: int,
    *,
    use_mrope: bool = False,
    route_slots: int | None = None,
    fail_fast: bool = False,
) -> bool:
    """Returns True when splitting `GPTModel` at `post_process=False` and
    projecting through `output_layer` matches full `forward_logits`
    identically, allowing chunked unembedding VJP on long sequences."""
    gpt = gpt_model(chunks)
    if not hasattr(gpt, "output_layer") or not hasattr(gpt, "post_process"):
        return False
    probe = torch.tensor([0, min(1, vocab_size - 1)], dtype=torch.long, device=device)
    try:
        with torch.no_grad():
            _route_probe_slot(chunks, device, route_slots, int(probe.shape[0]))
            direct = forward_logits(chunks, probe, vocab_size, use_mrope=use_mrope).unsqueeze(0)
            projected = project_hidden(
                gpt, forward_hidden(chunks, probe, use_mrope=use_mrope), vocab_size
            )
    except torch.OutOfMemoryError:
        raise
    except Exception:
        if fail_fast:
            raise
        _LOG.warning(
            "chunked unembedding head probe failed; falling back to full-sequence logits",
            exc_info=True,
        )
        return False
    if direct.shape != projected.shape:
        return False
    return bool(torch.equal(direct, projected.to(direct.dtype)))


def gpt_model(chunks: list[torch.nn.Module]) -> GptModel:
    """The language `GPTModel` in `chunks[0]`, unwrapped from `Float16Module`
    and any VLM wrapper (`language_model`)."""
    model: object = getattr(chunks[0], "module", chunks[0])
    language_model = getattr(model, "language_model", None)
    if language_model is not None:
        model = getattr(language_model, "module", language_model)
    return cast(GptModel, model)


def _position_ids(seq_len: int, device: torch.device, *, use_mrope: bool) -> torch.Tensor:
    pos = torch.arange(seq_len, dtype=torch.long, device=device)
    if use_mrope:
        return pos.view(1, 1, seq_len).expand(3, 1, seq_len).contiguous()
    return pos.unsqueeze(0)


def project_hidden(gpt: GptModel, hidden: torch.Tensor, vocab_size: int) -> torch.Tensor:
    """Projects `(S, B, H)` or `(B, S, H)` hidden states through Megatron
    `GPTModel.output_layer` into `(B, S, vocab_size)` logits."""
    # Tied embeddings leave `output_layer` without a weight of its own;
    # `GPTModel` passes the embedding in, as here.
    weight = (
        gpt.shared_embedding_or_output_weight() if gpt.share_embeddings_and_output_weights else None
    )
    # Megatron decoder outputs sequence-first `(S, B, H)` when post_process=False;
    # output_layer returns `(logits, bias)` and GPTModel transposes to `(B, S, V)`.
    logits, _ = gpt.output_layer(hidden, weight=weight)
    if hidden.ndim == 3 and hidden.shape[1] == 1:
        return logits.transpose(0, 1)[..., :vocab_size].contiguous()
    return logits[..., :vocab_size]


def forward_hidden(
    chunks: list[torch.nn.Module],
    tokens: torch.Tensor,
    *,
    use_mrope: bool = False,
    ple_prefetch: PlePrefetcher | None = None,
    tokens_cpu: torch.Tensor | None = None,
) -> torch.Tensor:
    """Runs `GPTModel` backbone with `post_process=False`, returning hidden
    states of shape `(S, 1, H)` (or `(1, S, H)` depending on layout) in model
    precision."""
    gpt = gpt_model(chunks)
    ids = tokens.unsqueeze(0)
    pos = _position_ids(int(tokens.shape[0]), tokens.device, use_mrope=use_mrope)
    gpt.post_process = False
    try:
        with contextlib.ExitStack() as stack:
            if ple_prefetch is not None and tokens_cpu is not None:
                stack.enter_context(ple_prefetch.prefetch(tokens_cpu.unsqueeze(0), None))
            return gpt(input_ids=ids, position_ids=pos, attention_mask=None)
    finally:
        gpt.post_process = True


def forward_logits(
    chunks: list[torch.nn.Module],
    tokens: torch.Tensor,
    vocab_size: int,
    *,
    use_mrope: bool = False,
    ple_prefetch: PlePrefetcher | None = None,
    tokens_cpu: torch.Tensor | None = None,
) -> torch.Tensor:
    """Runs the language model, returning `(S, vocab_size)` logits for a single
    sequence."""
    gpt = gpt_model(chunks)
    ids = tokens.unsqueeze(0)
    pos = _position_ids(int(tokens.shape[0]), tokens.device, use_mrope=use_mrope)
    with contextlib.ExitStack() as stack:
        if ple_prefetch is not None and tokens_cpu is not None:
            stack.enter_context(ple_prefetch.prefetch(tokens_cpu.unsqueeze(0), None))
        logits = gpt(input_ids=ids, position_ids=pos, attention_mask=None)
    return logits[0, :, :vocab_size]


class _PackedSeqParamsLike(Protocol):
    total_tokens: int | None
    cu_seqlens_q_cpu: torch.Tensor | None


def _build_thd_inputs(
    token_seqs: Sequence[torch.Tensor], *, use_mrope: bool
) -> tuple[torch.Tensor, torch.Tensor, object, torch.Tensor, int, torch.Tensor]:
    """Builds `(input_ids [1, T], position_ids, PackedSeqParams, cu_seqlens,
    total_tokens, cu_seqlens_cpu)` for THD packed execution across
    `len(token_seqs) >= 2` variable-length sequences.

    Precomputes `seq_idx` on CPU so `PackedSeqParams.__post_init__` never runs
    `torch.repeat_interleave` on CUDA (which triggers a GPU→CPU stream sync).
    """
    from megatron.core.packed_seq_params import PackedSeqParams

    assert len(token_seqs) >= 2, "THD packing requires at least two sequences"
    device = token_seqs[0].device
    lengths = [int(t.shape[0]) for t in token_seqs]
    total_tokens = sum(lengths)
    max_seqlen = max(lengths)

    ids = torch.cat(list(token_seqs), dim=0).unsqueeze(0)
    pos_1d = torch.cat(
        [torch.arange(length, dtype=torch.long, device=device) for length in lengths],
        dim=0,
    )
    if use_mrope:
        pos = pos_1d.view(1, 1, total_tokens).expand(3, 1, total_tokens).contiguous()
    else:
        pos = pos_1d.unsqueeze(0)

    offsets = [0]
    for length in lengths:
        offsets.append(offsets[-1] + length)
    cu_seqlens_cpu = torch.tensor(offsets, dtype=torch.int32)
    cu_seqlens = cu_seqlens_cpu.to(device=device)
    seq_idx = (
        torch.repeat_interleave(
            torch.arange(len(lengths), dtype=torch.int32),
            torch.tensor(lengths, dtype=torch.long),
        )
        .unsqueeze(0)
        .to(device=device)
    )
    packed = PackedSeqParams(
        qkv_format="thd",
        cu_seqlens_q=cu_seqlens,
        cu_seqlens_kv=cu_seqlens,
        max_seqlen_q=max_seqlen,
        max_seqlen_kv=max_seqlen,
        total_tokens=None,
        seq_idx=seq_idx,
    )
    packed_mut = cast(_PackedSeqParamsLike, packed)
    packed_mut.total_tokens = total_tokens
    packed_mut.cu_seqlens_q_cpu = cu_seqlens_cpu
    return ids, pos, packed, cu_seqlens, total_tokens, cu_seqlens_cpu


def forward_hidden_packed(
    chunks: list[torch.nn.Module],
    token_seqs: Sequence[torch.Tensor],
    *,
    use_mrope: bool = False,
    single_slot: SingleSlotRoute | None = None,
    ple_prefetch: PlePrefetcher | None = None,
    token_seqs_cpu: Sequence[torch.Tensor] | None = None,
    thd_stack: contextlib.ExitStack | None = None,
) -> torch.Tensor:
    """Runs `GPTModel` backbone with `post_process=False` and THD
    `PackedSeqParams`, returning hidden states of shape `(T, 1, H)` (or
    `(1, T, H)`) in model precision. When `thd_stack` is given, `thd_context`
    is entered on it so GDN `_resolve_cu_seqlens` stays sync-free across
    activation-checkpointed backward recomputation."""
    gpt = gpt_model(chunks)
    ids, pos, packed, cu_seqlens, total_tokens, cu_seqlens_cpu = _build_thd_inputs(
        token_seqs, use_mrope=use_mrope
    )
    gpt.post_process = False
    try:
        with contextlib.ExitStack() as stack:
            if single_slot is not None:
                target = thd_stack if thd_stack is not None else stack
                target.enter_context(single_slot.thd_context(cu_seqlens, total_tokens))
            if ple_prefetch is not None and token_seqs_cpu is not None:
                tokens_cpu_2d = torch.cat(list(token_seqs_cpu), dim=0).unsqueeze(0)
                stack.enter_context(ple_prefetch.prefetch(tokens_cpu_2d, cu_seqlens_cpu))
            return gpt(
                input_ids=ids,
                position_ids=pos,
                attention_mask=None,
                packed_seq_params=packed,
            )
    finally:
        gpt.post_process = True


def forward_logits_packed(
    chunks: list[torch.nn.Module],
    token_seqs: Sequence[torch.Tensor],
    vocab_size: int,
    *,
    use_mrope: bool = False,
    single_slot: SingleSlotRoute | None = None,
    ple_prefetch: PlePrefetcher | None = None,
    token_seqs_cpu: Sequence[torch.Tensor] | None = None,
    thd_stack: contextlib.ExitStack | None = None,
) -> torch.Tensor:
    """Runs the language model with THD `PackedSeqParams`, returning
    `(T, vocab_size)` concatenated logits across `token_seqs`."""
    gpt = gpt_model(chunks)
    ids, pos, packed, cu_seqlens, total_tokens, cu_seqlens_cpu = _build_thd_inputs(
        token_seqs, use_mrope=use_mrope
    )
    with contextlib.ExitStack() as stack:
        if single_slot is not None:
            target = thd_stack if thd_stack is not None else stack
            target.enter_context(single_slot.thd_context(cu_seqlens, total_tokens))
        if ple_prefetch is not None and token_seqs_cpu is not None:
            tokens_cpu_2d = torch.cat(list(token_seqs_cpu), dim=0).unsqueeze(0)
            stack.enter_context(ple_prefetch.prefetch(tokens_cpu_2d, cu_seqlens_cpu))
        logits = gpt(
            input_ids=ids,
            position_ids=pos,
            attention_mask=None,
            packed_seq_params=packed,
        )
    return logits[0, :, :vocab_size]


def probe_packed_thd(
    chunks: list[torch.nn.Module],
    device: torch.device,
    vocab_size: int,
    *,
    use_mrope: bool = False,
    check_chunked_head: bool = True,
    route_slots: int | None = None,
    single_slot: SingleSlotRoute | None = None,
    ple_prefetch: PlePrefetcher | None = None,
    fail_fast: bool = False,
    exact: bool = False,
) -> bool:
    """Returns True when `GPTModel` accepts `PackedSeqParams(qkv_format='thd')`
    across variable-length sequences without cross-document leakage."""
    seq_a_cpu = torch.tensor([min(i, vocab_size - 1) for i in (0, 1, 2)], dtype=torch.long)
    seq_b_cpu = torch.tensor([min(i, vocab_size - 1) for i in (3, 4, 5, 6)], dtype=torch.long)
    seq_a = seq_a_cpu.to(device=device)
    seq_b = seq_b_cpu.to(device=device)
    a_len = int(seq_a.shape[0])
    b_len = int(seq_b.shape[0])
    total_ab = a_len + b_len
    hidden_ab: torch.Tensor | None = None
    projected_ab: torch.Tensor | None = None
    try:
        with torch.no_grad():
            _route_probe_slot(chunks, device, route_slots, a_len)
            ref_a = forward_logits(
                chunks,
                seq_a,
                vocab_size,
                use_mrope=use_mrope,
                ple_prefetch=ple_prefetch,
                tokens_cpu=seq_a_cpu,
            )
            _route_probe_slot(chunks, device, route_slots, b_len)
            ref_b = forward_logits(
                chunks,
                seq_b,
                vocab_size,
                use_mrope=use_mrope,
                ple_prefetch=ple_prefetch,
                tokens_cpu=seq_b_cpu,
            )
            _route_probe_slot(chunks, device, route_slots, 2 * a_len)
            packed_aa = forward_logits_packed(
                chunks,
                (seq_a, seq_a),
                vocab_size,
                use_mrope=use_mrope,
                single_slot=single_slot,
                ple_prefetch=ple_prefetch,
                token_seqs_cpu=(seq_a_cpu, seq_a_cpu),
            )
            _route_probe_slot(chunks, device, route_slots, total_ab)
            packed_ab = forward_logits_packed(
                chunks,
                (seq_a, seq_b),
                vocab_size,
                use_mrope=use_mrope,
                single_slot=single_slot,
                ple_prefetch=ple_prefetch,
                token_seqs_cpu=(seq_a_cpu, seq_b_cpu),
            )
            if check_chunked_head:
                hidden_ab = forward_hidden_packed(
                    chunks,
                    (seq_a, seq_b),
                    use_mrope=use_mrope,
                    single_slot=single_slot,
                    ple_prefetch=ple_prefetch,
                    token_seqs_cpu=(seq_a_cpu, seq_b_cpu),
                )
                _route_probe_slot(chunks, device, route_slots, total_ab)
                projected_ab = project_hidden(gpt_model(chunks), hidden_ab, vocab_size)[0]
    except torch.OutOfMemoryError:
        raise
    except Exception:
        if fail_fast:
            raise
        _LOG.warning(
            "packed THD probe failed; falling back to single-sequence execution",
            exc_info=True,
        )
        return False

    if (
        ref_a.shape != (a_len, vocab_size)
        or ref_b.shape != (b_len, vocab_size)
        or packed_aa.shape != (2 * a_len, vocab_size)
        or packed_ab.shape != (total_ab, vocab_size)
    ):
        return False
    if not (
        bool(torch.isfinite(ref_a).all().item())
        and bool(torch.isfinite(ref_b).all().item())
        and bool(torch.isfinite(packed_aa).all().item())
        and bool(torch.isfinite(packed_ab).all().item())
    ):
        return False
    proj_diff = 0.0
    if check_chunked_head:
        if (
            hidden_ab is None
            or projected_ab is None
            or projected_ab.shape != packed_ab.shape
            or hidden_ab.ndim != 3
            or hidden_ab.shape[:2] not in ((total_ab, 1), (1, total_ab))
            or not bool(torch.isfinite(hidden_ab).all().item())
            or not bool(torch.isfinite(projected_ab).all().item())
        ):
            return False
        proj_diff = float((projected_ab.float() - packed_ab.float()).abs().max().item())

    # Identical duplicated docs must match each other closely (catches missing
    # position/causal/PLE boundary resets), `project_hidden` must match full
    # packed logits when chunked unembedding is enabled, and variable-length
    # packed logprobs must stay within BF16 MoE rounding tolerance of unpacked B=1.
    lp_a1 = -F.cross_entropy(packed_aa[:a_len].float(), seq_a, reduction="none")
    lp_a2 = -F.cross_entropy(packed_aa[a_len:].float(), seq_a, reduction="none")
    dup_diff = float((lp_a1 - lp_a2).abs().max().item())

    ref_lp_a = -F.cross_entropy(ref_a.float(), seq_a, reduction="none")
    ref_lp_b = -F.cross_entropy(ref_b.float(), seq_b, reduction="none")
    thd_lp_a = -F.cross_entropy(packed_ab[:a_len].float(), seq_a, reduction="none")
    thd_lp_b = -F.cross_entropy(packed_ab[a_len:].float(), seq_b, reduction="none")
    mean_diff_a = float((thd_lp_a - ref_lp_a).abs().mean().item())
    mean_diff_b = float((thd_lp_b - ref_lp_b).abs().mean().item())
    passed = (
        proj_diff == 0.0 and dup_diff == 0.0 and mean_diff_a == 0.0 and mean_diff_b == 0.0
        if exact
        else proj_diff < 1e-2 and dup_diff < 1e-2 and mean_diff_a < 0.5 and mean_diff_b < 0.5
    )
    if not passed:
        if exact and fail_fast:
            raise RuntimeError(
                f"packed THD probe diverged in exact mode "
                f"(proj={proj_diff:.6g}, dup={dup_diff:.6g}, "
                f"diff_a={mean_diff_a:.6g}, diff_b={mean_diff_b:.6g})"
            )
        _LOG.warning(
            "packed THD probe diverged (proj=%.6g, dup=%.6g, diff_a=%.6g, diff_b=%.6g); "
            "falling back to single-sequence execution",
            proj_diff,
            dup_diff,
            mean_diff_a,
            mean_diff_b,
        )
        return False
    return True


def export_weights_to_peft(
    base: LoadedBase,
    enabled: Mapping[str, WrappedSlotModule],
    weights: Mapping[str, Mapping[str, torch.Tensor]],
    rank: int,
    lora_layers: LoraLayers,
) -> AdapterWeights:
    """Exports a model's FP32 CPU master weights directly to standard HF PEFT
    `AdapterWeights` without touching GPU slots or `Megatron-Bridge`.

    Exports in `bfloat16` when the base trains in `bfloat16` (matching the
    precision used on GPU slots and SGLang samplers while halving transfer size),
    and `float32` otherwise.
    """
    allowed_paths = _allowed_peft_paths(base.spec, lora_layers)
    export_dtype = torch.bfloat16 if base.dtype is torch.bfloat16 else torch.float32
    tensors: dict[str, TensorData] = {}
    present_leaves: set[str] = set()
    with torch.no_grad():
        for mod_name in sorted(enabled):
            info = enabled[mod_name]
            pair = weights[mod_name]
            _export_one_module(
                base, info, pair["a"], pair["b"], rank, export_dtype, tensors, present_leaves
            )

    expected_keys = {
        f"base_model.model.{path}.{kind}.weight"
        for path in allowed_paths
        for kind in ("lora_A", "lora_B")
    }
    if tensors.keys() != expected_keys:
        missing = sorted(expected_keys - tensors.keys())[:5]
        extra = sorted(tensors.keys() - expected_keys)[:5]
        raise RuntimeError(
            f"Megatron exported {len(tensors)}/{len(expected_keys)} adapter tensors "
            f"(missing e.g. {missing}, extra e.g. {extra})"
        )

    ordered = (*ATTN_MODULES, *LINEAR_ATTN_MODULES, *MLP_MODULES, *MOE_EXPERT_MODULES, UNEMBEDDING)
    target_modules = list(dict.fromkeys(name for name in ordered if name in present_leaves))
    return AdapterWeights(rank=rank, alpha=ALPHA, target_modules=target_modules, tensors=tensors)


def _to_adapter_tensor_data(tensor: torch.Tensor, target_dtype: torch.dtype) -> TensorData:
    arr = tensor.detach().to(device="cpu", dtype=target_dtype).contiguous()
    if target_dtype is torch.bfloat16:
        return TensorData.from_buffer(
            memoryview(arr.view(torch.int16).numpy()), "bfloat16", list(arr.shape)
        )
    if target_dtype is torch.float32:
        return TensorData.from_buffer(memoryview(arr.numpy()), "float32", list(arr.shape))
    raise ValueError(f"unsupported adapter export dtype {target_dtype}")


def _export_one_module(
    base: LoadedBase,
    info: WrappedSlotModule,
    a: torch.Tensor,
    b: torch.Tensor,
    rank: int,
    export_dtype: torch.dtype,
    tensors: dict[str, TensorData],
    present_leaves: set[str],
) -> None:
    expected_a = info.a_shape(rank)
    expected_b = info.b_shape(rank)
    if list(a.shape) != expected_a or list(b.shape) != expected_b:
        raise RuntimeError(
            f"Megatron master weights for {info.name!r} have shapes "
            f"({list(a.shape)}, {list(b.shape)}), expected ({expected_a}, {expected_b})"
        )

    def put_pair(peft_path: str, a_td: TensorData, b_slice: torch.Tensor) -> None:
        present_leaves.add(peft_path.rsplit(".", 1)[-1])
        tensors[f"base_model.model.{peft_path}.lora_A.weight"] = a_td
        tensors[f"base_model.model.{peft_path}.lora_B.weight"] = _to_adapter_tensor_data(
            b_slice, export_dtype
        )

    a_td = _to_adapter_tensor_data(a, export_dtype)
    if info.leaf == _UNEMBED_MEGATRON:
        put_pair(UNEMBEDDING, a_td, b)
        return

    assert info.layer_index is not None, "transformer layer wrapper must have a layer index"
    layer = info.layer_index
    prefix = base.spec.layer_prefix
    if info.leaf == "linear_proj":
        put_pair(f"{prefix}.{layer}.self_attn.o_proj", a_td, b)
        return
    if info.leaf == "out_proj":
        put_pair(f"{prefix}.{layer}.linear_attn.out_proj", a_td, b)
        return
    if info.leaf == "in_proj":
        assert (
            base.gdn_qkv_dim is not None
            and base.gdn_qkvz_dim is not None
            and base.gdn_beta_alpha_dim is not None
        ), "GDN in_proj wrapper requires linear_attn dimensions"
        # Invariant: trainer zeros gradients on `in_proj_b`/`in_proj_a` rows
        # so dropping them on export is lossless.
        if (
            base.gdn_beta_alpha_dim > 0
            and float(b[base.gdn_qkvz_dim :, :].abs().max().item()) != 0.0
        ):
            raise RuntimeError(
                f"layer {layer}: non-zero unsupported LoRA rows in linear_attn in_proj_b/in_proj_a"
            )
        put_pair(f"{prefix}.{layer}.linear_attn.in_proj_qkv", a_td, b[: base.gdn_qkv_dim, :])
        put_pair(
            f"{prefix}.{layer}.linear_attn.in_proj_z",
            a_td,
            b[base.gdn_qkv_dim : base.gdn_qkvz_dim, :],
        )
        return
    if info.leaf == "linear_fc2":
        if info.num_experts > 0:
            path = f"{prefix}.{layer}.mlp.experts.down_proj"
        else:
            mlp = "mlp.shared_expert" if info.shared_expert else "mlp"
            path = f"{prefix}.{layer}.{mlp}.down_proj"
        put_pair(path, a_td, b)
        return
    if info.leaf == "linear_fc1":
        if info.num_experts > 0:
            put_pair(f"{prefix}.{layer}.mlp.experts.gate_up_proj", a_td, b)
            return
        mlp = "mlp.shared_expert" if info.shared_expert else "mlp"
        half = info.output_dims // 2
        put_pair(f"{prefix}.{layer}.{mlp}.gate_proj", a_td, b[:half, :])
        put_pair(f"{prefix}.{layer}.{mlp}.up_proj", a_td, b[half:, :])
        return
    if info.leaf == "linear_qkv":
        b_contig = b.detach().to(device="cpu", dtype=export_dtype).contiguous()
        ng = base.num_key_value_heads
        q_per_kv = base.num_attention_heads // ng
        hd = base.head_dim
        q_chunk = q_per_kv * hd
        if base.attn_output_gate:
            grouped = b_contig.view(ng, 2 * q_chunk + 2 * hd, rank)
            q_g = grouped[:, :q_chunk, :].reshape(base.num_attention_heads, hd, rank)
            z_g = grouped[:, q_chunk : 2 * q_chunk, :].reshape(base.num_attention_heads, hd, rank)
            q_b = torch.cat([q_g, z_g], dim=1).reshape(2 * base.num_attention_heads * hd, rank)
            k_b = grouped[:, 2 * q_chunk : 2 * q_chunk + hd, :].reshape(ng * hd, rank)
            v_b = grouped[:, 2 * q_chunk + hd :, :].reshape(ng * hd, rank)
        else:
            grouped = b_contig.view(ng, q_chunk + 2 * hd, rank)
            q_b = grouped[:, :q_chunk, :].reshape(base.num_attention_heads * hd, rank)
            k_b = grouped[:, q_chunk : q_chunk + hd, :].reshape(ng * hd, rank)
            v_b = grouped[:, q_chunk + hd :, :].reshape(ng * hd, rank)
        put_pair(f"{prefix}.{layer}.self_attn.q_proj", a_td, q_b)
        put_pair(f"{prefix}.{layer}.self_attn.k_proj", a_td, k_b)
        put_pair(f"{prefix}.{layer}.self_attn.v_proj", a_td, v_b)
        return
    raise ValueError(f"unsupported Megatron wrapper leaf {info.leaf!r}")


def import_peft_to_megatron(
    base: LoadedBase,
    enabled: Mapping[str, WrappedSlotModule],
    rank: int,
    lora_layers: LoraLayers,
    weights: AdapterWeights,
) -> dict[str, dict[str, torch.Tensor]]:
    """Converts HF PEFT `AdapterWeights` into per-Megatron-module FP32 `(a, b)`
    CPU master weights scaled to `ALPHA / rank`.

    Because Megatron `MultiLoRA` fuses Q/K/V (`linear_qkv`) and gate/up
    (`linear_fc1`) with a single `lora_A`, adapters whose Q/K/V or gate/up
    `lora_A` matrices differ are rejected with a clear `ValueError` rather than
    silently losing weights.
    """
    if weights.rank != rank:
        raise ValueError(f"the adapter has rank {weights.rank}, not {rank}")
    raw = weights.tensors
    expected_paths = _allowed_peft_paths(base.spec, lora_layers)
    expected_keys = {
        f"base_model.model.{path}.{kind}.weight"
        for path in expected_paths
        for kind in ("lora_A", "lora_B")
    }
    if raw.keys() != expected_keys:
        raise ValueError("the adapter must adapt exactly the layers this trainer trains")

    scale = weights.alpha / ALPHA
    loaded: dict[str, dict[str, torch.Tensor]] = {}
    for mod_name, info in enabled.items():
        a, b = _load_one_module(base, info, raw, rank)
        if scale != 1.0:
            b.mul_(scale)
        loaded[mod_name] = {"a": a, "b": b}
    return loaded


def _load_one_module(
    base: LoadedBase,
    info: WrappedSlotModule,
    raw: Mapping[str, TensorData],
    rank: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    if info.leaf == _UNEMBED_MEGATRON:
        a = _read_peft_tensor(raw, UNEMBEDDING, "lora_A", [rank, info.input_dims])
        b = _read_peft_tensor(raw, UNEMBEDDING, "lora_B", [info.output_dims, rank])
        return a, b

    assert info.layer_index is not None, "transformer layer wrapper must have a layer index"
    layer = info.layer_index
    prefix = base.spec.layer_prefix
    if info.leaf == "linear_proj":
        path = f"{prefix}.{layer}.self_attn.o_proj"
        a = _read_peft_tensor(raw, path, "lora_A", [rank, info.input_dims])
        b = _read_peft_tensor(raw, path, "lora_B", [info.output_dims, rank])
        return a, b
    if info.leaf == "out_proj":
        path = f"{prefix}.{layer}.linear_attn.out_proj"
        a = _read_peft_tensor(raw, path, "lora_A", [rank, info.input_dims])
        b = _read_peft_tensor(raw, path, "lora_B", [info.output_dims, rank])
        return a, b
    if info.leaf == "in_proj":
        assert (
            base.gdn_qkv_dim is not None
            and base.gdn_qkvz_dim is not None
            and base.gdn_beta_alpha_dim is not None
        ), "GDN in_proj wrapper requires linear_attn dimensions"
        qkv_path = f"{prefix}.{layer}.linear_attn.in_proj_qkv"
        z_path = f"{prefix}.{layer}.linear_attn.in_proj_z"
        qkv_a = _read_peft_tensor(raw, qkv_path, "lora_A", [rank, info.input_dims])
        z_a = _read_peft_tensor(raw, z_path, "lora_A", [rank, info.input_dims])
        if not torch.allclose(qkv_a, z_a, atol=1e-5, rtol=1e-4):
            raise ValueError(
                f"layer {layer}: in_proj_qkv and in_proj_z have distinct lora_A matrices, "
                "which cannot load losslessly into fused Megatron in_proj MultiLoRA"
            )
        qkv_b = _read_peft_tensor(raw, qkv_path, "lora_B", [base.gdn_qkv_dim, rank])
        z_b = _read_peft_tensor(raw, z_path, "lora_B", [base.gdn_qkvz_dim - base.gdn_qkv_dim, rank])
        beta_alpha_zeros = torch.zeros((base.gdn_beta_alpha_dim, rank), dtype=torch.float32)
        return qkv_a, torch.cat([qkv_b, z_b, beta_alpha_zeros], dim=0).contiguous()
    if info.leaf == "linear_fc2":
        if info.num_experts > 0:
            path = f"{prefix}.{layer}.mlp.experts.down_proj"
        else:
            mlp = "mlp.shared_expert" if info.shared_expert else "mlp"
            path = f"{prefix}.{layer}.{mlp}.down_proj"
        a = _read_peft_tensor(raw, path, "lora_A", info.a_shape(rank))
        b = _read_peft_tensor(raw, path, "lora_B", info.b_shape(rank))
        return a, b
    if info.leaf == "linear_fc1":
        if info.num_experts > 0:
            path = f"{prefix}.{layer}.mlp.experts.gate_up_proj"
            a = _read_peft_tensor(raw, path, "lora_A", info.a_shape(rank))
            b = _read_peft_tensor(raw, path, "lora_B", info.b_shape(rank))
            return a, b
        mlp = "mlp.shared_expert" if info.shared_expert else "mlp"
        gate_path = f"{prefix}.{layer}.{mlp}.gate_proj"
        up_path = f"{prefix}.{layer}.{mlp}.up_proj"
        gate_a = _read_peft_tensor(raw, gate_path, "lora_A", [rank, info.input_dims])
        up_a = _read_peft_tensor(raw, up_path, "lora_A", [rank, info.input_dims])
        if not torch.allclose(gate_a, up_a, atol=1e-5, rtol=1e-4):
            raise ValueError(
                f"layer {layer}: gate_proj and up_proj have distinct lora_A matrices, which "
                "cannot load losslessly into fused Megatron linear_fc1 MultiLoRA"
            )
        half = info.output_dims // 2
        gate_b = _read_peft_tensor(raw, gate_path, "lora_B", [half, rank])
        up_b = _read_peft_tensor(raw, up_path, "lora_B", [half, rank])
        return gate_a, torch.cat([gate_b, up_b], dim=0).contiguous()
    if info.leaf == "linear_qkv":
        q_path = f"{prefix}.{layer}.self_attn.q_proj"
        k_path = f"{prefix}.{layer}.self_attn.k_proj"
        v_path = f"{prefix}.{layer}.self_attn.v_proj"
        q_a = _read_peft_tensor(raw, q_path, "lora_A", [rank, info.input_dims])
        k_a = _read_peft_tensor(raw, k_path, "lora_A", [rank, info.input_dims])
        v_a = _read_peft_tensor(raw, v_path, "lora_A", [rank, info.input_dims])
        if not (
            torch.allclose(q_a, k_a, atol=1e-5, rtol=1e-4)
            and torch.allclose(q_a, v_a, atol=1e-5, rtol=1e-4)
        ):
            raise ValueError(
                f"layer {layer}: q_proj, k_proj, and v_proj have distinct lora_A matrices, "
                "which cannot load losslessly into fused Megatron linear_qkv MultiLoRA"
            )
        q_mult = 2 if base.attn_output_gate else 1
        q_out = q_mult * base.num_attention_heads * base.head_dim
        kv_out = base.num_key_value_heads * base.head_dim
        q_b = _read_peft_tensor(raw, q_path, "lora_B", [q_out, rank])
        k_b = _read_peft_tensor(raw, k_path, "lora_B", [kv_out, rank])
        v_b = _read_peft_tensor(raw, v_path, "lora_B", [kv_out, rank])
        # Megatron interleaves per KV group: `[q_g, k_g, v_g]` for standard GQA,
        # or `[q_g, z_g, k_g, v_g]` (chunking each head's `[q, z]`) when
        # `attention_output_gate=True`.
        ng = base.num_key_value_heads
        q_per_kv = base.num_attention_heads // ng
        k_g = k_b.view(ng, base.head_dim, rank)
        v_g = v_b.view(ng, base.head_dim, rank)
        if base.attn_output_gate:
            q_part, z_part = q_b.view(base.num_attention_heads, 2 * base.head_dim, rank).chunk(
                2, dim=1
            )
            q_g = q_part.reshape(ng, q_per_kv * base.head_dim, rank)
            z_g = z_part.reshape(ng, q_per_kv * base.head_dim, rank)
            fused_b = (
                torch.cat([q_g, z_g, k_g, v_g], dim=1).reshape(info.output_dims, rank).contiguous()
            )
        else:
            q_g = q_b.view(ng, q_per_kv * base.head_dim, rank)
            fused_b = torch.cat([q_g, k_g, v_g], dim=1).reshape(info.output_dims, rank).contiguous()
        return q_a, fused_b
    raise ValueError(f"unsupported Megatron wrapper leaf {info.leaf!r}")


def _read_peft_tensor(
    raw: Mapping[str, TensorData], peft_path: str, kind: str, expected_shape: list[int]
) -> torch.Tensor:
    key = f"base_model.model.{peft_path}.{kind}.weight"
    tensor = raw.get(key)
    if tensor is None:
        raise ValueError(f"missing adapter tensor {key}")
    if tensor.shape != expected_shape:
        raise ValueError(
            f"adapter tensor {key} has shape {tensor.shape}, expected {expected_shape}"
        )
    if tensor.dtype == "bfloat16":
        buf = torch.empty(expected_shape, dtype=torch.bfloat16)
        tensor.copy_into(memoryview(buf.view(torch.int16).numpy()))
        return buf.to(dtype=torch.float32)
    if tensor.dtype == "float32":
        out = torch.empty(expected_shape, dtype=torch.float32)
        tensor.copy_into(memoryview(out.numpy()))
        return out
    raise ValueError(
        f"adapter tensor {key} has unsupported dtype {tensor.dtype}, "
        "expected 'bfloat16' or 'float32'"
    )


def _allowed_peft_paths(spec: HFModelSpec, lora_layers: LoraLayers) -> set[str]:
    allowed: set[str] = set()
    for path, module in spec.base.lora_modules.items():
        if (
            (module.group == "attn" and lora_layers.attn)
            or (module.group == "mlp" and lora_layers.mlp)
            or (module.group == "unembed" and lora_layers.unembed)
        ):
            allowed.add(path)
    return allowed
