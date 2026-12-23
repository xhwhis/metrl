"""Multi-tenant Megatron-Bridge `MultiLoRA` trainer implementing Metrl's
`Trainer` Protocol.

Each tenant `model_id` owns isolated FP32 master weights, AdamW moments, and
accumulated gradients in host memory (swapped into an LRU GPU `MultiLoRA` slot
on demand). Long sequences above `score_chunk_size` run a single backbone pass
with chunked unembedding VJP so float32 logits never materialize across the full
sequence length.
"""

import logging
import math
import struct
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import cast

import torch
from metrl.engines.megatron import loss
from metrl.engines.megatron.model import (
    ALPHA,
    AdapterPair,
    LoadedBase,
    WrappedSlotModule,
    export_slot_to_peft,
    forward_hidden,
    forward_hidden_packed,
    forward_logits,
    forward_logits_packed,
    gpt_model,
    import_peft_to_megatron,
    project_hidden,
    selected_wrappers,
)
from metrl.engines.megatron.transfer import (
    MAX_PINNED_GRAD_BYTES,
    FlatGradBuffer,
    StagingPool,
    Weights,
    accumulate_grads_to_cpu,
    accumulate_slot_grads_gpu,
    copy_grads_to_cpu,
    grad_norm_fp64,
    sync_model_to_slot,
)
from metrl.worker import (
    AdamParams,
    AdapterWeights,
    ComputeThread,
    Context,
    Datum,
    ForwardBackwardOutput,
    LoraLayers,
    TensorData,
    TrainingState,
)

_LOG = logging.getLogger(__name__)
type _GradKey = tuple[str, int, frozenset[str]]
type _PackItem = tuple[int, loss.Example]
type _Pack = list[_PackItem]


@dataclass(slots=True)
class _OptimizerState:
    step: int = 0
    m: Weights = field(default_factory=dict)
    v: Weights = field(default_factory=dict)


@dataclass(slots=True)
class _Model:
    base: LoadedBase
    rank: int
    lora_layers: LoraLayers
    enabled: dict[str, WrappedSlotModule]
    weights: Weights
    optimizer: _OptimizerState = field(default_factory=_OptimizerState)
    pending: FlatGradBuffer | None = None
    dirty_slot: bool = True


class _SlotPool:
    """LRU pool mapping active `model_id`s onto a base's `gpu_slots` `MultiLoRA`
    slots."""

    def __init__(self, num_slots: int, staging: StagingPool) -> None:
        self._free: list[int] = list(range(num_slots - 1, -1, -1))
        self._lru: OrderedDict[str, tuple[int, _Model]] = OrderedDict()
        self._staging = staging

    def bind(self, model_id: str, model: _Model) -> int:
        if model_id in self._lru:
            slot, _ = self._lru[model_id]
            self._lru.move_to_end(model_id)
            if model.dirty_slot:
                sync_model_to_slot(
                    model.base,
                    model.enabled,
                    model.weights,
                    model.rank,
                    slot,
                    self._staging,
                    full_clear=False,
                )
                model.dirty_slot = False
            return slot
        if self._free:
            slot = self._free.pop()
        else:
            _, (slot, evicted) = self._lru.popitem(last=False)
            evicted.dirty_slot = True
        try:
            sync_model_to_slot(
                model.base,
                model.enabled,
                model.weights,
                model.rank,
                slot,
                self._staging,
                full_clear=True,
            )
        except Exception:
            self._free.append(slot)
            raise
        self._lru[model_id] = (slot, model)
        model.dirty_slot = False
        return slot

    def release(self, model_id: str) -> None:
        entry = self._lru.pop(model_id, None)
        if entry is None:
            return
        slot, model = entry
        try:
            _clear_slot(model.base, slot)
        finally:
            model.dirty_slot = True
            self._free.append(slot)


class MegatronTrainer:
    """Multi-tenant LoRA trainer over resident Megatron-Bridge bases."""

    def __init__(self, compute: ComputeThread, bases: dict[str, LoadedBase]) -> None:
        self._compute = compute
        self._bases = bases
        self._staging = {name: StagingPool() for name in bases}
        self._slots = {
            name: _SlotPool(base.gpu_slots, self._staging[name]) for name, base in bases.items()
        }
        self._models: dict[str, _Model] = {}
        # At most one recycled host gradient buffer per base, eliminating
        # repeated multi-GiB Linux page-fault and CUDA host-pin stalls between steps.
        self._grad_pool: dict[str, tuple[_GradKey, FlatGradBuffer]] = {}
        # Effective pinned host-memory cap; shrinks on `pin_memory=True` OOM
        # (e.g. low `RLIMIT_MEMLOCK`) so pageable pooled buffers stay reused.
        self._pin_cap = MAX_PINNED_GRAD_BYTES

    async def create_model(
        self,
        ctx: Context,
        model_id: str,
        base_model: str,
        rank: int,
        seed: int,
        lora_layers: LoraLayers,
    ) -> None:
        base = self._bases.get(base_model)
        if base is None:
            raise ValueError(f"this worker does not train {base_model}")
        if rank <= 0 or rank > base.max_lora_rank:
            raise ValueError(f"rank must be in [1, {base.max_lora_rank}], got {rank}")

        def run() -> None:
            # Validate layers and allocate fresh weights before touching any
            # existing state for `model_id` so errors leave it intact.
            enabled = selected_wrappers(base.wrappers, lora_layers)
            gen = torch.Generator(device="cpu")
            gen.manual_seed(seed & ((1 << 63) - 1))
            weights: Weights = {}
            for name, info in enabled.items():
                bound = 1.0 / math.sqrt(info.input_dims)
                a = torch.empty(info.a_shape(rank), dtype=torch.float32)
                a.uniform_(-bound, bound, generator=gen)
                b = torch.zeros(info.b_shape(rank), dtype=torch.float32)
                weights[name] = {"a": a, "b": b}
            old = self._models.pop(model_id, None)
            if old is not None:
                self._slots[old.base.spec.base.name].release(model_id)
            self._models[model_id] = _Model(
                base=base,
                rank=rank,
                lora_layers=lora_layers,
                enabled=enabled,
                weights=weights,
            )
            if old is not None:
                self._retire_grad_buf(old)

        with ctx.span("compute"):
            await self._compute.run(run)

    async def forward(
        self,
        ctx: Context,
        model_id: str,
        data: list[Datum],
        loss_fn: str,
        loss_fn_config: Mapping[str, float | str],
    ) -> ForwardBackwardOutput:
        with ctx.span("compute"):
            return await self._compute.run(
                lambda: self._run(model_id, data, loss_fn, loss_fn_config, backward=False)
            )

    async def forward_backward(
        self,
        ctx: Context,
        model_id: str,
        data: list[Datum],
        loss_fn: str,
        loss_fn_config: Mapping[str, float | str],
    ) -> ForwardBackwardOutput:
        with ctx.span("compute"):
            return await self._compute.run(
                lambda: self._run(model_id, data, loss_fn, loss_fn_config, backward=True)
            )

    async def optim_step(
        self, ctx: Context, model_id: str, adam_params: AdamParams
    ) -> dict[str, float]:
        def run() -> dict[str, float]:
            model = self._require_model(model_id)
            _validate_adam_params(adam_params)
            pending = model.pending
            if pending is None:
                return {}
            applied = _adamw_step(model.weights, model.optimizer, pending, adam_params)
            model.pending = None
            self._release_grad_buf(model, pending)
            if applied:
                model.dirty_slot = True
            return {}

        with ctx.span("compute"):
            return await self._compute.run(run)

    async def save_weights_for_sampler(self, ctx: Context, model_id: str) -> AdapterWeights:
        def run() -> AdapterWeights:
            model = self._require_model(model_id)
            slot = self._slots[model.base.spec.base.name].bind(model_id, model)
            return export_slot_to_peft(model.base, slot, model.rank, model.lora_layers)

        with ctx.span("compute"):
            return await self._compute.run(run)

    async def save_state(self, ctx: Context, model_id: str) -> TrainingState:
        def run() -> TrainingState:
            model = self._require_model(model_id)
            weights = {
                f"{name}.{part}": _to_tensor_data(tensor)
                for name, parts in model.weights.items()
                for part, tensor in parts.items()
            }
            opt = model.optimizer
            optimizer: dict[str, TensorData] = {
                "step": TensorData(struct.pack("<q", opt.step), "int64", [])
            }
            if opt.m:
                for name, parts in model.weights.items():
                    for part in parts:
                        optimizer[f"{name}.{part}.m"] = _to_tensor_data(opt.m[name][part])
                        optimizer[f"{name}.{part}.v"] = _to_tensor_data(opt.v[name][part])
            return TrainingState(weights=weights, optimizer=optimizer)

        with ctx.span("compute"):
            return await self._compute.run(run)

    async def load_state(self, ctx: Context, model_id: str, state: TrainingState) -> None:
        def run() -> None:
            model = self._require_model(model_id)
            shapes = {
                name: {"a": info.a_shape(model.rank), "b": info.b_shape(model.rank)}
                for name, info in model.enabled.items()
            }
            expected_weights = {
                f"{name}.{part}" for name, parts in shapes.items() for part in parts
            }
            raw_weights = state.weights
            if raw_weights.keys() != expected_weights:
                raise ValueError("the state does not fit this model's base, rank, and layers")
            weights: Weights = {
                name: {
                    part: _from_tensor_data(raw_weights[f"{name}.{part}"], "float32", shape)
                    for part, shape in parts.items()
                }
                for name, parts in shapes.items()
            }
            opt = _load_optimizer_state(state.optimizer, shapes)
            old_pending = model.pending
            model.weights = weights
            model.optimizer = opt
            model.pending = None
            if old_pending is not None:
                self._release_grad_buf(model, old_pending)
            model.dirty_slot = True

        with ctx.span("compute"):
            await self._compute.run(run)

    async def load_adapter(self, ctx: Context, model_id: str, weights: AdapterWeights) -> None:
        def run() -> None:
            model = self._require_model(model_id)
            loaded = import_peft_to_megatron(
                model.base, model.enabled, model.rank, model.lora_layers, weights
            )
            old_pending = model.pending
            model.weights = loaded
            model.optimizer = _OptimizerState()
            model.pending = None
            if old_pending is not None:
                self._release_grad_buf(model, old_pending)
            model.dirty_slot = True

        with ctx.span("compute"):
            await self._compute.run(run)

    async def delete_model(self, ctx: Context, model_id: str) -> None:
        def run() -> None:
            model = self._models.pop(model_id, None)
            if model is not None:
                self._slots[model.base.spec.base.name].release(model_id)
                self._retire_grad_buf(model)

        with ctx.span("compute"):
            await self._compute.run(run)

    def _grad_key(self, model: _Model) -> _GradKey:
        return (model.base.spec.base.name, model.rank, frozenset(model.enabled))

    def _pinned_live_bytes(self) -> int:
        return sum(
            int(m.pending.flat.numel()) * 4
            for m in self._models.values()
            if m.pending is not None and m.pending.pinned
        )

    def _pinned_pooled_bytes(self) -> int:
        return sum(
            int(entry[1].flat.numel()) * 4 for entry in self._grad_pool.values() if entry[1].pinned
        )

    def _allow_pinned_grad(self, grad_bytes: int) -> bool:
        cap = min(self._pin_cap, MAX_PINNED_GRAD_BYTES)
        live = self._pinned_live_bytes()
        if grad_bytes <= 0 or live + grad_bytes > cap:
            return False
        pooled = self._pinned_pooled_bytes()
        if live + pooled + grad_bytes <= cap:
            return True
        # Evict idle pooled pinned buffers so an active model can pin within the
        # process-wide pinned cap.
        for key in list(self._grad_pool):
            entry = self._grad_pool[key]
            if not entry[1].pinned:
                continue
            pooled -= int(entry[1].flat.numel()) * 4
            del self._grad_pool[key]
            if live + pooled + grad_bytes <= cap:
                return True
        return live + pooled + grad_bytes <= cap

    def _take_grad_buf(self, model: _Model, grad_bytes: int) -> FlatGradBuffer | None:
        base_name = model.base.spec.base.name
        entry = self._grad_pool.get(base_name)
        if entry is not None and entry[0] == self._grad_key(model):
            del self._grad_pool[base_name]
            buf = entry[1]
            # Upgrade back to single-DMA pinned transfer once contention clears.
            if (
                not buf.pinned
                and model.base.device.type == "cuda"
                and self._allow_pinned_grad(grad_bytes)
            ):
                return None
            return buf
        return None

    def _release_grad_buf(self, model: _Model, buf: FlatGradBuffer) -> None:
        base_name = model.base.spec.base.name
        key = self._grad_key(model)
        existing = self._grad_pool.get(base_name)
        if existing is not None and existing[0] == key and existing[1].pinned and not buf.pinned:
            return
        if any(self._grad_key(m) == key for m in self._models.values()):
            self._grad_pool[base_name] = (key, buf)

    def _retire_grad_buf(self, model: _Model) -> None:
        base_name = model.base.spec.base.name
        key = self._grad_key(model)
        old_pending = model.pending
        model.pending = None
        existing = self._grad_pool.get(base_name)
        if old_pending is not None and any(self._grad_key(m) == key for m in self._models.values()):
            if not (
                existing is not None
                and existing[0] == key
                and existing[1].pinned
                and not old_pending.pinned
            ):
                self._grad_pool[base_name] = (key, old_pending)
            return
        if existing is not None and not any(
            self._grad_key(m) == existing[0] for m in self._models.values()
        ):
            del self._grad_pool[base_name]

    def _require_model(self, model_id: str) -> _Model:
        model = self._models.get(model_id)
        if model is None:
            raise KeyError(f"unknown model {model_id}")
        return model

    def _run(
        self,
        model_id: str,
        data: list[Datum],
        loss_fn: str,
        loss_fn_config: Mapping[str, float | str],
        *,
        backward: bool,
    ) -> ForwardBackwardOutput:
        spec = loss.parse(loss_fn, loss_fn_config)
        model = self._require_model(model_id)
        base = model.base
        examples = [
            loss.check_example(base.spec.vocab_size, spec, loss_fn, datum, idx, base.device)
            for idx, datum in enumerate(data)
        ]
        slot = self._slots[base.spec.base.name].bind(model_id, model)
        budget = base.pack_max_tokens if base.supports_packed_thd else 0
        packs = _pack_examples(examples, budget)
        outputs: list[dict[str, TensorData] | None] = [None] * len(examples)
        total = 0.0
        gspo_log_ratio_sum = 0.0
        gspo_clipped = 0
        gpu_grads: FlatGradBuffer | None = None

        try:
            if base.single_slot is not None:
                base.single_slot.set_active(
                    slot=slot,
                    rank=model.rank,
                    max_rank=base.max_lora_rank,
                    alpha=ALPHA,
                    enabled=frozenset(model.enabled),
                )
            if backward:
                _set_slot_grad(model, slot, enabled=True)
            for pack in packs:
                pack_tokens = sum(int(ex.tokens.shape[0]) for _, ex in pack)
                _route_slot(base, slot, pack_tokens)
                if backward:
                    results = _backward_pack(model, slot, pack, spec)
                    gpu_grads = accumulate_slot_grads_gpu(
                        model.enabled, model.rank, base.device, slot, gpu_grads
                    )
                else:
                    results = _forward_pack(model, slot, pack, spec)

                for orig_idx, value, logprobs, log_ratio in results:
                    total += value
                    if isinstance(spec, loss.Gspo):
                        gspo_log_ratio_sum += log_ratio
                        seq_ratio = math.inf if log_ratio > 709.0 else math.exp(log_ratio)
                        if seq_ratio < spec.clip_low or seq_ratio > spec.clip_high:
                            gspo_clipped += 1
                    lp_cpu = logprobs.detach().to(device="cpu", dtype=torch.float32).contiguous()
                    outputs[orig_idx] = {
                        "logprobs": TensorData(
                            lp_cpu.numpy().tobytes(), "float32", list(lp_cpu.shape)
                        )
                    }
        finally:
            if base.single_slot is not None:
                base.single_slot.clear()
            if backward:
                _set_slot_grad(model, slot, enabled=False)

        ordered_outputs = [item for item in outputs if item is not None]
        assert len(ordered_outputs) == len(examples), "every example must produce a logprobs output"

        if backward and gpu_grads is not None:
            staging = self._staging[base.spec.base.name]
            if model.pending is None:
                grad_bytes = int(gpu_grads.flat.numel()) * 4
                reuse = self._take_grad_buf(model, grad_bytes)
                allow_pin = True if reuse is not None else self._allow_pinned_grad(grad_bytes)
                model.pending = copy_grads_to_cpu(
                    model.enabled,
                    model.rank,
                    base,
                    gpu_grads,
                    reuse,
                    staging,
                    allow_pin=allow_pin,
                )
                if (
                    reuse is None
                    and allow_pin
                    and base.device.type == "cuda"
                    and not model.pending.pinned
                ):
                    # `pin_memory=True` fell back to pageable (e.g. `RLIMIT_MEMLOCK`);
                    # cap future pinning at what is already pinned so pooled pageable
                    # buffers are reused instead of re-failing every step.
                    self._pin_cap = min(
                        self._pin_cap,
                        self._pinned_live_bytes() + self._pinned_pooled_bytes(),
                    )
            else:
                accumulate_grads_to_cpu(model.enabled, base, gpu_grads, model.pending, staging)
            del gpu_grads
        if isinstance(spec, loss.Gspo):
            count = len(examples)
            return ForwardBackwardOutput(
                ordered_outputs,
                {
                    "loss:sum": total,
                    "gspo_sequence_log_ratio:mean": gspo_log_ratio_sum / count if count else 0.0,
                    "gspo_clipped_fraction:mean": gspo_clipped / count if count else 0.0,
                },
            )
        return ForwardBackwardOutput(ordered_outputs, {"loss:sum": total})


def _clear_slot(base: LoadedBase, slot: int) -> None:
    import megatron.bridge.peft.multi_lora_layers as mll

    mll.clear_adapter_slot(base.chunks, slot)
    for info in base.wrappers.values():
        adapter = cast(AdapterPair, info.module.adapters[slot])
        in_w = cast(torch.Tensor, adapter.linear_in.weight)
        out_w = cast(torch.Tensor, adapter.linear_out.weight)
        in_w.requires_grad_(False)
        out_w.requires_grad_(False)
        in_w.grad = None
        out_w.grad = None


def _route_slot(base: LoadedBase, slot: int, seq_len: int) -> None:
    if base.single_slot is not None:
        return
    import megatron.bridge.peft.multi_lora_layers as mll

    counts = torch.zeros(base.gpu_slots, dtype=torch.int64, device=base.device)
    counts[slot] = seq_len
    mll.set_tokens_per_adapter_slot(base.chunks, counts)


def _set_slot_grad(model: _Model, slot: int, *, enabled: bool) -> None:
    for name, info in model.base.wrappers.items():
        adapter = cast(AdapterPair, info.module.adapters[slot])
        in_w = cast(torch.Tensor, adapter.linear_in.weight)
        out_w = cast(torch.Tensor, adapter.linear_out.weight)
        in_w.grad = None
        out_w.grad = None
        active = enabled and name in model.enabled
        in_w.requires_grad_(active)
        out_w.requires_grad_(active)


def _pack_examples(examples: Sequence[loss.Example], budget: int) -> list[_Pack]:
    """First-fit decreasing bin packing by token length under `budget`.
    Examples at or above `budget` run solo on the standard `B=1` path."""
    if budget <= 0 or len(examples) <= 1:
        return [[(idx, ex)] for idx, ex in enumerate(examples)]
    indexed = sorted(
        enumerate(examples),
        key=lambda pair: int(pair[1].tokens.shape[0]),
        reverse=True,
    )
    bins: list[_Pack] = []
    loads: list[int] = []
    for idx, ex in indexed:
        length = int(ex.tokens.shape[0])
        placed = False
        if length < budget:
            for bin_idx, load in enumerate(loads):
                if load + length <= budget:
                    bins[bin_idx].append((idx, ex))
                    loads[bin_idx] = load + length
                    placed = True
                    break
        if not placed:
            bins.append([(idx, ex)])
            loads.append(length)
    return bins


def _pack_spans(pack: _Pack) -> tuple[list[tuple[int, int]], int]:
    spans: list[tuple[int, int]] = []
    cursor = 0
    for _, ex in pack:
        end = cursor + int(ex.tokens.shape[0])
        spans.append((cursor, end))
        cursor = end
    return spans, cursor


def _forward_hidden_pack(base: LoadedBase, pack: _Pack) -> torch.Tensor:
    if len(pack) == 1:
        return forward_hidden(base.chunks, pack[0][1].tokens, use_mrope=base.use_mrope)
    return forward_hidden_packed(
        base.chunks, [ex.tokens for _, ex in pack], use_mrope=base.use_mrope
    )


def _forward_logits_pack(base: LoadedBase, pack: _Pack) -> torch.Tensor:
    vocab_size = base.spec.vocab_size
    if len(pack) == 1:
        return forward_logits(base.chunks, pack[0][1].tokens, vocab_size, use_mrope=base.use_mrope)
    return forward_logits_packed(
        base.chunks, [ex.tokens for _, ex in pack], vocab_size, use_mrope=base.use_mrope
    )


def _forward_pack(
    model: _Model, slot: int, pack: _Pack, spec: loss.Loss
) -> list[tuple[int, float, torch.Tensor, float]]:
    base = model.base
    spans, total_tokens = _pack_spans(pack)
    with torch.no_grad():
        if base.supports_chunked_head and total_tokens > base.score_chunk_size:
            hidden = _forward_hidden_pack(base, pack)
            per_ex_lps = _score_pack_hidden_chunked(base, slot, hidden, pack, spans)
        else:
            logits = _forward_logits_pack(base, pack)
            per_ex_lps = [
                loss.gather_logprobs(logits[lo:hi], ex.targets)
                for (_, ex), (lo, hi) in zip(pack, spans, strict=True)
            ]
        results: list[tuple[int, float, torch.Tensor, float]] = []
        for (orig_idx, ex), lp in zip(pack, per_ex_lps, strict=True):
            value, log_ratio = loss.evaluate(spec, lp, ex.inputs)
            results.append((orig_idx, float(value.item()), lp, float(log_ratio.item())))
    return results


def _backward_pack(
    model: _Model, slot: int, pack: _Pack, spec: loss.Loss
) -> list[tuple[int, float, torch.Tensor, float]]:
    base = model.base
    spans, total_tokens = _pack_spans(pack)
    if base.supports_chunked_head and total_tokens > base.score_chunk_size:
        return _backward_pack_chunked(model, slot, pack, spans, total_tokens, spec)
    logits = _forward_logits_pack(base, pack)
    losses: list[torch.Tensor] = []
    results: list[tuple[int, float, torch.Tensor, float]] = []
    for (orig_idx, ex), (lo, hi) in zip(pack, spans, strict=True):
        lp = loss.gather_logprobs(logits[lo:hi], ex.targets)
        value, log_ratio = loss.evaluate(spec, lp, ex.inputs)
        losses.append(value)
        results.append((orig_idx, float(value.item()), lp.detach(), float(log_ratio.item())))
    total_loss = losses[0] if len(losses) == 1 else torch.stack(losses).sum()
    if total_loss.requires_grad:
        total_loss.backward()
    return results


def _chunk_needs_grad(spec: loss.Loss, inputs: Mapping[str, torch.Tensor]) -> bool:
    """Returns False when a chunk's loss inputs guarantee zero gradient so we
    can score masked prefix chunks under `torch.no_grad()`."""
    match spec:
        case loss.CrossEntropy():
            return bool((inputs["weights"] != 0.0).any().item())
        case loss.ImportanceSampling() | loss.Ppo() | loss.Cispo():
            return bool((inputs["advantages"] != 0.0).any().item())
        case loss.Dro(beta):
            return beta > 0.0 or bool((inputs["advantages"] != 0.0).any().item())
        case loss.Gspo():
            return True


def _backward_pack_chunked(
    model: _Model,
    slot: int,
    pack: _Pack,
    spans: list[tuple[int, int]],
    total_tokens: int,
    spec: loss.Loss,
) -> list[tuple[int, float, torch.Tensor, float]]:
    """Exact single-backbone chunked unembedding backward for one single or
    THD-packed microbatch.

    Token-additive losses (`cross_entropy`, `importance_sampling`, `ppo`,
    `cispo`, `dro`) run `output_layer` once per chunk across all overlapping
    packed examples, combining scoring and unembedding VJP in a single pass.
    Sequence-coupled `gspo` scores detached chunks first to compute each
    example's own sequence log-ratio before running the chunked VJP.
    """
    base = model.base
    gpt = gpt_model(base.chunks)
    chunk_size = base.score_chunk_size
    vocab_size = base.spec.vocab_size
    need_body = any(info.group != "unembed" for info in model.enabled.values())

    if need_body:
        hidden = _forward_hidden_pack(base, pack)
    else:
        with torch.no_grad():
            hidden = _forward_hidden_pack(base, pack)

    hidden_detached = hidden.detach()
    seq_first = hidden_detached.ndim == 3 and hidden_detached.shape[1] == 1

    if not isinstance(spec, loss.Gspo):
        d_hidden = torch.zeros_like(hidden_detached) if need_body else None
        lp_parts: list[list[torch.Tensor]] = [[] for _ in pack]
        loss_vals: list[float] = [0.0] * len(pack)
        has_grad = False
        for start in range(0, total_tokens, chunk_size):
            end = min(start + chunk_size, total_tokens)
            overlaps: list[tuple[int, int, int, torch.Tensor, dict[str, torch.Tensor], bool]] = []
            for k, ((_, ex), (lo, hi)) in enumerate(zip(pack, spans, strict=True)):
                ov_lo = max(start, lo)
                ov_hi = min(end, hi)
                if ov_lo >= ov_hi:
                    continue
                ex_lo = ov_lo - lo
                ex_hi = ov_hi - lo
                sub_inputs = {name: val[ex_lo:ex_hi] for name, val in ex.inputs.items()}
                overlaps.append(
                    (
                        k,
                        ov_lo - start,
                        ov_hi - start,
                        ex.targets[ex_lo:ex_hi],
                        sub_inputs,
                        _chunk_needs_grad(spec, sub_inputs),
                    )
                )
            h_slice = hidden_detached[start:end] if seq_first else hidden_detached[:, start:end]
            _route_slot(base, slot, end - start)
            if any(item[5] for item in overlaps):
                h_chunk = h_slice.detach().requires_grad_(need_body)
                logits_chunk = project_hidden(gpt, h_chunk, vocab_size)[0]
                active_losses: list[torch.Tensor] = []
                for k, rel_lo, rel_hi, sub_targets, sub_inputs, item_grad in overlaps:
                    if item_grad:
                        lp_sub = loss.gather_logprobs(logits_chunk[rel_lo:rel_hi], sub_targets)
                        sub_loss, _ = loss.evaluate(spec, lp_sub, sub_inputs)
                        active_losses.append(sub_loss)
                    else:
                        with torch.no_grad():
                            lp_sub = loss.gather_logprobs(
                                logits_chunk[rel_lo:rel_hi].detach(), sub_targets
                            )
                            sub_loss, _ = loss.evaluate(spec, lp_sub, sub_inputs)
                    loss_vals[k] += float(sub_loss.item())
                    lp_parts[k].append(lp_sub.detach())
                chunk_loss = (
                    active_losses[0]
                    if len(active_losses) == 1
                    else torch.stack(active_losses).sum()
                )
                if chunk_loss.requires_grad:
                    chunk_loss.backward()
                    has_grad = True
                if d_hidden is not None and h_chunk.grad is not None:
                    if seq_first:
                        d_hidden[start:end].copy_(h_chunk.grad)
                    else:
                        d_hidden[:, start:end].copy_(h_chunk.grad)
                del h_chunk, logits_chunk, active_losses, chunk_loss
            else:
                with torch.no_grad():
                    logits_chunk = project_hidden(gpt, h_slice, vocab_size)[0]
                    for k, rel_lo, rel_hi, sub_targets, sub_inputs, _ in overlaps:
                        lp_sub = loss.gather_logprobs(logits_chunk[rel_lo:rel_hi], sub_targets)
                        sub_loss, _ = loss.evaluate(spec, lp_sub, sub_inputs)
                        loss_vals[k] += float(sub_loss.item())
                        lp_parts[k].append(lp_sub.detach())
                del logits_chunk
            del h_slice

        per_ex_lps = [
            parts[0] if len(parts) == 1 else torch.cat(parts, dim=0) for parts in lp_parts
        ]
        del hidden_detached
        if need_body and d_hidden is not None and has_grad:
            _route_slot(base, slot, total_tokens)
            hidden.backward(d_hidden)
        del hidden, d_hidden
        return [
            (orig_idx, loss_vals[k], per_ex_lps[k], 0.0) for k, (orig_idx, _) in enumerate(pack)
        ]

    with torch.no_grad():
        per_ex_lps = _score_pack_hidden_chunked(base, slot, hidden_detached, pack, spans)

    d_lp_parts: list[torch.Tensor] = []
    results: list[tuple[int, float, torch.Tensor, float]] = []
    for (orig_idx, ex), lp_detached in zip(pack, per_ex_lps, strict=True):
        lp_leaf = lp_detached.detach().requires_grad_(True)
        value, log_ratio = loss.evaluate(spec, lp_leaf, ex.inputs)
        value.backward()
        assert lp_leaf.grad is not None, "loss backward must produce d_logprobs"
        d_lp_parts.append(lp_leaf.grad.detach())
        results.append((orig_idx, float(value.item()), lp_detached, float(log_ratio.item())))

    d_logprobs = d_lp_parts[0] if len(d_lp_parts) == 1 else torch.cat(d_lp_parts, dim=0)
    if bool((d_logprobs == 0.0).all().item()):
        del hidden, hidden_detached
        return results

    targets_packed = (
        pack[0][1].targets if len(pack) == 1 else torch.cat([ex.targets for _, ex in pack], dim=0)
    )
    d_hidden = torch.zeros_like(hidden_detached) if need_body else None

    for start in range(0, total_tokens, chunk_size):
        end = min(start + chunk_size, total_tokens)
        d_lp_chunk = d_logprobs[start:end]
        if bool((d_lp_chunk == 0.0).all().item()):
            continue
        _route_slot(base, slot, end - start)
        h_slice = hidden_detached[start:end] if seq_first else hidden_detached[:, start:end]
        h_chunk = h_slice.detach().requires_grad_(need_body)
        logits_chunk = project_hidden(gpt, h_chunk, vocab_size)[0]
        lp_chunk = loss.gather_logprobs(logits_chunk, targets_packed[start:end])
        (lp_chunk * d_lp_chunk).sum().backward()
        if d_hidden is not None and h_chunk.grad is not None:
            if seq_first:
                d_hidden[start:end].copy_(h_chunk.grad)
            else:
                d_hidden[:, start:end].copy_(h_chunk.grad)
        del h_slice, h_chunk, logits_chunk, lp_chunk

    del hidden_detached

    if need_body and d_hidden is not None:
        # Restore full-pack slot routing before walking the backbone graph
        # so activation-checkpointed layers recompute with the right token count.
        _route_slot(base, slot, total_tokens)
        hidden.backward(d_hidden)

    del hidden, d_hidden
    return results


def _score_pack_hidden_chunked(
    base: LoadedBase,
    slot: int,
    hidden: torch.Tensor,
    pack: _Pack,
    spans: list[tuple[int, int]],
) -> list[torch.Tensor]:
    gpt = gpt_model(base.chunks)
    total_tokens = spans[-1][1]
    seq_first = hidden.ndim == 3 and hidden.shape[1] == 1
    per_ex_parts: list[list[torch.Tensor]] = [[] for _ in pack]
    for start in range(0, total_tokens, base.score_chunk_size):
        end = min(start + base.score_chunk_size, total_tokens)
        h_slice = hidden[start:end] if seq_first else hidden[:, start:end]
        _route_slot(base, slot, end - start)
        logits_chunk = project_hidden(gpt, h_slice, base.spec.vocab_size)[0]
        for k, ((_, ex), (lo, hi)) in enumerate(zip(pack, spans, strict=True)):
            ov_lo = max(start, lo)
            ov_hi = min(end, hi)
            if ov_lo >= ov_hi:
                continue
            per_ex_parts[k].append(
                loss.gather_logprobs(
                    logits_chunk[ov_lo - start : ov_hi - start],
                    ex.targets[ov_lo - lo : ov_hi - lo],
                )
            )
    return [parts[0] if len(parts) == 1 else torch.cat(parts, dim=0) for parts in per_ex_parts]


def _validate_adam_params(params: AdamParams) -> None:
    for field_name, val in (
        ("learning_rate", params.learning_rate),
        ("beta1", params.beta1),
        ("beta2", params.beta2),
        ("eps", params.eps),
        ("weight_decay", params.weight_decay),
        ("grad_clip_norm", params.grad_clip_norm),
    ):
        if not math.isfinite(val):
            raise ValueError(f"adam_params.{field_name} must be finite, got {val}")
    if params.learning_rate < 0.0:
        raise ValueError(f"adam_params.learning_rate must be >= 0, got {params.learning_rate}")
    if not (0.0 <= params.beta1 < 1.0):
        raise ValueError(f"adam_params.beta1 must be in [0, 1), got {params.beta1}")
    if not (0.0 <= params.beta2 < 1.0):
        raise ValueError(f"adam_params.beta2 must be in [0, 1), got {params.beta2}")
    if params.eps <= 0.0:
        raise ValueError(f"adam_params.eps must be > 0, got {params.eps}")
    if params.weight_decay < 0.0:
        raise ValueError(f"adam_params.weight_decay must be >= 0, got {params.weight_decay}")
    if params.grad_clip_norm < 0.0:
        raise ValueError(f"adam_params.grad_clip_norm must be >= 0, got {params.grad_clip_norm}")


def _adamw_step(
    weights: Weights,
    optimizer: _OptimizerState,
    pending: FlatGradBuffer,
    params: AdamParams,
) -> bool:
    """In-place fused FP32 CPU AdamW with decoupled weight decay, bias
    correction, and global L2 gradient norm clipping. Validates parameters and
    gradient finiteness before allocating step-1 moments or mutating state.
    Returns False when a non-finite gradient norm causes the step to be skipped."""
    _validate_adam_params(params)

    if not any(parts for parts in weights.values()):
        optimizer.step += 1
        return True

    grad_norm: float | None = None
    if params.grad_clip_norm > 0.0:
        grad_norm = grad_norm_fp64(pending.flat)
        if not math.isfinite(grad_norm):
            _LOG.warning("skipping optim_step due to non-finite gradient norm: %s", grad_norm)
            return False

    if not optimizer.m:
        m: Weights = {
            name: {part: torch.zeros_like(w) for part, w in parts.items()}
            for name, parts in weights.items()
        }
        v: Weights = {
            name: {part: torch.zeros_like(w) for part, w in parts.items()}
            for name, parts in weights.items()
        }
        optimizer.m = m
        optimizer.v = v

    weight_list: list[torch.Tensor] = []
    grad_list: list[torch.Tensor] = []
    m_list: list[torch.Tensor] = []
    v_list: list[torch.Tensor] = []
    for name, parts in weights.items():
        pending_parts = pending.views[name]
        m_parts = optimizer.m[name]
        v_parts = optimizer.v[name]
        for part, w in parts.items():
            weight_list.append(w)
            grad_list.append(pending_parts[part])
            m_list.append(m_parts[part])
            v_list.append(v_parts[part])

    grad_scale: torch.Tensor | None = None
    found_inf: torch.Tensor | None = None
    if grad_norm is not None and grad_norm > params.grad_clip_norm:
        scale = params.grad_clip_norm / (grad_norm + 1e-12)
        inv_scale = (1.0 / scale) if scale > 0.0 else math.inf
        f32_max = torch.finfo(torch.float32).max
        if math.isfinite(inv_scale) and inv_scale <= f32_max:
            grad_scale = torch.tensor(inv_scale, dtype=torch.float32)
            found_inf = torch.tensor(0.0, dtype=torch.float32)
        else:
            # Split extreme divisors (`inv_scale > f32::MAX`) into two normal
            # FP32 factors so `pending.flat` never multiplies by a subnormal or
            # underflowed-to-zero scalar.
            half_inv = math.sqrt(inv_scale)
            if math.isfinite(half_inv) and half_inv <= f32_max:
                pending.flat.div_(half_inv)
                grad_scale = torch.tensor(half_inv, dtype=torch.float32)
                found_inf = torch.tensor(0.0, dtype=torch.float32)
            else:
                pending.flat.mul_(scale)

    next_step = optimizer.step + 1
    step_tensor = torch.tensor(float(next_step), dtype=torch.float32)
    state_steps = [step_tensor] * len(weight_list)
    empty_max: list[torch.Tensor] = []
    torch._fused_adamw_(
        weight_list,
        grad_list,
        m_list,
        v_list,
        empty_max,
        state_steps,
        lr=params.learning_rate,
        beta1=params.beta1,
        beta2=params.beta2,
        weight_decay=params.weight_decay,
        eps=params.eps,
        amsgrad=False,
        maximize=False,
        grad_scale=grad_scale,
        found_inf=found_inf,
    )
    optimizer.step = next_step
    return True


def _to_tensor_data(tensor: torch.Tensor) -> TensorData:
    arr = tensor.detach().to(device="cpu", dtype=torch.float32).contiguous()
    return TensorData(arr.numpy().tobytes(), "float32", list(arr.shape))


def _from_tensor_data(tensor: TensorData, dtype: str, shape: list[int]) -> torch.Tensor:
    if (tensor.dtype, tensor.shape) != (dtype, shape):
        raise ValueError("the state does not fit this model's base and rank")
    if dtype == "int64":
        return torch.frombuffer(bytearray(tensor.view()), dtype=torch.int64).reshape(shape)
    return torch.frombuffer(bytearray(tensor.view()), dtype=torch.float32).reshape(shape)


def _load_optimizer_state(
    raw: Mapping[str, TensorData] | None,
    shapes: Mapping[str, Mapping[str, list[int]]],
) -> _OptimizerState:
    if raw is None:
        return _OptimizerState()
    moment_keys = {
        f"{name}.{part}.{moment}"
        for name, parts in shapes.items()
        for part in parts
        for moment in ("m", "v")
    }
    if raw.keys() not in ({"step"}, {"step"} | moment_keys):
        raise ValueError("the optimizer state does not fit this model's base and rank")
    step_tensor = _from_tensor_data(raw["step"], "int64", [])
    step = int(step_tensor.item())
    if step < 0:
        raise ValueError("optimizer step must be nonnegative")
    if len(raw) == 1:
        return _OptimizerState(step=step)
    m: Weights = {}
    v: Weights = {}
    for name, parts in shapes.items():
        m[name] = {}
        v[name] = {}
        for part, shape in parts.items():
            m[name][part] = _from_tensor_data(raw[f"{name}.{part}.m"], "float32", shape)
            v[name][part] = _from_tensor_data(raw[f"{name}.{part}.v"], "float32", shape)
    return _OptimizerState(step=step, m=m, v=v)
