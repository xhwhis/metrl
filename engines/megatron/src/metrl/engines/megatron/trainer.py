"""Multi-tenant Megatron-Bridge `MultiLoRA` trainer implementing Metrl's
`Trainer` Protocol.

Each tenant `model_id` owns isolated FP32 master weights, AdamW moments, and
accumulated gradients in host memory (swapped into an LRU GPU `MultiLoRA` slot
on demand). GPU work runs on the worker's single `ComputeThread`, latency-critical
CPU `optim_step` runs on a dedicated single-thread optimizer executor, and
multi-GiB CPU maintenance (`create_model` init, `save_weights_for_sampler`,
`save_state`, `load_state`, `load_adapter`) runs on a dedicated single-thread
I/O executor so neither optimizer updates nor checkpoint/adapter exports stall
another tenant's GPU pass. Long sequences above `score_chunk_size` run a single
backbone pass with chunked unembedding VJP so float32 logits never materialize
across the full sequence length.
"""

import asyncio
import concurrent.futures
import contextlib
import logging
import math
import struct
import threading
from collections import OrderedDict
from collections.abc import AsyncGenerator, Generator, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import cast

import torch
from metrl.engines.megatron import loss
from metrl.engines.megatron.model import (
    ALPHA,
    AdapterPair,
    LoadedBase,
    WrappedSlotModule,
    export_weights_to_peft,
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


@dataclass(slots=True)
class _ModelGate:
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    waiters: int = 0


@dataclass(slots=True)
class _ModelLock:
    lock: threading.Lock = field(default_factory=threading.Lock)
    refs: int = 0


class _SlotPool:
    """LRU pool mapping active `model_id`s onto a base's `gpu_slots` `MultiLoRA`
    slots, with background H2D weight prefetch on a dedicated CUDA stream when
    `gpu_slots >= 2` and single-active-slot routing isolates slot reads."""

    def __init__(
        self,
        base: LoadedBase,
        compute_staging: StagingPool,
        h2d_staging: StagingPool,
        state_lock: threading.Lock,
    ) -> None:
        self._base = base
        self._free: list[int] = list(range(base.gpu_slots - 1, -1, -1))
        self._lru: OrderedDict[str, tuple[int, _Model]] = OrderedDict()
        self._compute_staging = compute_staging
        self._h2d_staging = h2d_staging
        self._state_lock = state_lock
        # Background H2D writes to an inactive slot are safe only when
        # `single_slot` isolates active slot reads (never stacking all slots)
        # and at least two slots exist so `bind` always has a non-prefetching
        # eviction candidate.
        self._h2d_stream: torch.cuda.Stream | None = (
            torch.cuda.Stream(device=base.device)
            if base.device.type == "cuda" and base.gpu_slots >= 2 and base.single_slot is not None
            else None
        )
        self._prefetching: set[int] = set()
        self._h2d_done: dict[int, torch.cuda.Event] = {}
        self._compute_done: dict[int, torch.cuda.Event] = {}

    def record_compute_done(self, slot: int) -> None:
        """Records when `ComputeThread` finishes reading `slot` on the compute
        stream so background H2D never overwrites active weights."""
        if self._h2d_stream is None:
            return
        event = torch.cuda.Event()
        event.record(torch.cuda.current_stream(self._base.device))
        with self._state_lock:
            self._compute_done[slot] = event

    def prefetch(self, model_id: str, model: _Model) -> None:
        """Streams updated FP32 master weights into `model_id`'s already-bound
        GPU slot on `_h2d_stream` from `metrl-optim`, overlapping PCIe H2D with
        another tenant's GPU pass."""
        stream = self._h2d_stream
        if stream is None:
            return
        with self._state_lock:
            entry = self._lru.get(model_id)
            if entry is None or not model.dirty_slot:
                return
            slot, _ = entry
            self._prefetching.add(slot)
            compute_done = self._compute_done.get(slot)
        try:
            with torch.cuda.device(self._base.device):
                if compute_done is not None:
                    stream.wait_event(compute_done)
                with torch.cuda.stream(stream):
                    sync_model_to_slot(
                        model.base,
                        model.enabled,
                        model.weights,
                        model.rank,
                        slot,
                        self._h2d_staging,
                        full_clear=False,
                    )
                    h2d_event = torch.cuda.Event()
                    h2d_event.record(stream)
        except Exception:
            _LOG.warning(
                "background H2D prefetch for %s slot %d failed; falling back to ComputeThread",
                model_id,
                slot,
                exc_info=True,
            )
            fallback_event: torch.cuda.Event | None = None
            with contextlib.suppress(Exception), torch.cuda.device(self._base.device):
                fallback_event = torch.cuda.Event()
                fallback_event.record(stream)
            with self._state_lock:
                if fallback_event is not None:
                    self._h2d_done[slot] = fallback_event
                self._prefetching.discard(slot)
            return
        with self._state_lock:
            self._h2d_done[slot] = h2d_event
            model.dirty_slot = False
            self._prefetching.discard(slot)

    def bind(self, model_id: str, model: _Model) -> int:
        with self._state_lock:
            existing = self._lru.get(model_id)
            if existing is not None:
                slot, _ = existing
                self._lru.move_to_end(model_id)
                dirty = model.dirty_slot
                h2d_event = self._h2d_done.pop(slot, None)
            else:
                slot = -1
                dirty = True
                h2d_event = None
        if existing is not None:
            if h2d_event is not None:
                torch.cuda.current_stream(self._base.device).wait_event(h2d_event)
            if dirty:
                sync_model_to_slot(
                    model.base,
                    model.enabled,
                    model.weights,
                    model.rank,
                    slot,
                    self._compute_staging,
                    full_clear=False,
                )
                with self._state_lock:
                    model.dirty_slot = False
            return slot

        with self._state_lock:
            if self._free:
                slot = self._free.pop()
                h2d_event = self._h2d_done.pop(slot, None)
            else:
                victim_id = next(
                    (mid for mid, (s, _) in self._lru.items() if s not in self._prefetching),
                    None,
                )
                assert victim_id is not None, (
                    "single-threaded prefetch leaves an evictable slot when gpu_slots >= 2"
                )
                slot, evicted = self._lru.pop(victim_id)
                evicted.dirty_slot = True
                h2d_event = self._h2d_done.pop(slot, None)
        if h2d_event is not None:
            torch.cuda.current_stream(self._base.device).wait_event(h2d_event)
        try:
            sync_model_to_slot(
                model.base,
                model.enabled,
                model.weights,
                model.rank,
                slot,
                self._compute_staging,
                full_clear=True,
            )
        except Exception:
            with self._state_lock:
                self._free.append(slot)
            raise
        with self._state_lock:
            self._lru[model_id] = (slot, model)
            model.dirty_slot = False
        return slot

    def release(self, model_id: str) -> None:
        with self._state_lock:
            entry = self._lru.pop(model_id, None)
            if entry is None:
                return
            slot, model = entry
            assert slot not in self._prefetching, (
                "per-model lock prevents releasing a slot while prefetch runs"
            )
            h2d_event = self._h2d_done.pop(slot, None)
            self._compute_done.pop(slot, None)
        if h2d_event is not None:
            torch.cuda.current_stream(self._base.device).wait_event(h2d_event)
        try:
            _clear_slot(model.base, slot)
        finally:
            with self._state_lock:
                model.dirty_slot = True
                self._free.append(slot)


class MegatronTrainer:
    """Multi-tenant LoRA trainer over resident Megatron-Bridge bases."""

    def __init__(self, compute: ComputeThread, bases: dict[str, LoadedBase]) -> None:
        self._compute = compute
        # Dedicated single-thread executor for CPU-only `optim_step`. One thread
        # suffices because `torch._fused_adamw_` already spans the worker's CPU
        # OpenMP pool, while allowing another tenant's GPU work on `compute` to
        # overlap host AdamW updates.
        self._optim = ThreadPoolExecutor(max_workers=1, thread_name_prefix="metrl-optim")
        # Dedicated single-thread executor for multi-GiB CPU serialization,
        # deserialization, and fresh model initialization (`save_weights_for_sampler`,
        # `save_state`, `load_state`, `load_adapter`, `create_model`). Keeping
        # this separate from both `compute` and `_optim` prevents slow checkpoint
        # copies from stalling GPU steps or per-step AdamW, while bounding peak
        # transient serialization memory to one call at a time.
        self._io = ThreadPoolExecutor(max_workers=1, thread_name_prefix="metrl-io")
        # Dedicated single-thread executor pacing multi-GiB pinned gradient D2H
        # in 32 MiB `inflight = 1` slices on `_d2h_streams` so the GPU's single
        # DtoH Copy Engine drains between slices instead of head-of-line
        # blocking another tenant's small MoE/THD DtoH copies.
        self._d2h = ThreadPoolExecutor(max_workers=1, thread_name_prefix="metrl-d2h")
        # Leaf lock guarding short metadata updates shared across `compute`,
        # `_optim`, and `_io`: `_models`, `_model_locks`, `_grad_pool`, `_pin_cap`,
        # `model.pending`, and `model.dirty_slot`. Never held across CUDA ops,
        # tensor allocation, serialization, or `_adamw_step`.
        self._state_lock = threading.Lock()
        self._model_gates: dict[str, _ModelGate] = {}
        self._model_locks: dict[str, _ModelLock] = {}
        self._bases = bases
        self._compute_staging = {name: StagingPool(base.device) for name, base in bases.items()}
        self._h2d_staging = {name: StagingPool(base.device) for name, base in bases.items()}
        self._d2h_streams: dict[str, torch.cuda.Stream] = {
            name: torch.cuda.Stream(device=base.device)
            for name, base in bases.items()
            if base.device.type == "cuda"
        }
        self._last_d2h: dict[str, Future[None] | None] = dict.fromkeys(bases)
        self._slots = {
            name: _SlotPool(
                base,
                self._compute_staging[name],
                self._h2d_staging[name],
                self._state_lock,
            )
            for name, base in bases.items()
        }
        self._models: dict[str, _Model] = {}
        # At most one recycled host gradient buffer per base, eliminating
        # repeated multi-GiB Linux page-fault and CUDA host-pin stalls between steps.
        self._grad_pool: dict[str, tuple[_GradKey, FlatGradBuffer]] = {}
        # Effective pinned host-memory cap; shrinks on `pin_memory=True` OOM
        # (e.g. low `RLIMIT_MEMLOCK`) so pageable pooled buffers stay reused.
        self._pin_cap = MAX_PINNED_GRAD_BYTES

    @contextlib.asynccontextmanager
    async def _hold_model(self, model_id: str) -> AsyncGenerator[None, None]:
        """Serializes concurrent calls for the same `model_id` on the event
        loop so a second call waits without occupying `_compute`, `_optim`, or `_io`."""
        gate = self._model_gates.get(model_id)
        if gate is None:
            gate = _ModelGate()
            self._model_gates[model_id] = gate
        gate.waiters += 1
        try:
            async with gate.lock:
                yield
        finally:
            gate.waiters -= 1
            if gate.waiters == 0:
                del self._model_gates[model_id]

    @contextlib.contextmanager
    def _lock_model(self, model_id: str) -> Generator[None, None, None]:
        """Thread-level mutual exclusion for `model_id`, keeping same-model
        execution serialized even if a coroutine is cancelled while its work
        still runs on `_compute`, `_optim`, or `_io`."""
        with self._state_lock:
            entry = self._model_locks.get(model_id)
            if entry is None:
                entry = _ModelLock()
                self._model_locks[model_id] = entry
            entry.refs += 1
        try:
            entry.lock.acquire()
        except BaseException:
            with self._state_lock:
                entry.refs -= 1
                if entry.refs == 0:
                    del self._model_locks[model_id]
            raise
        try:
            yield
        finally:
            entry.lock.release()
            with self._state_lock:
                entry.refs -= 1
                if entry.refs == 0:
                    del self._model_locks[model_id]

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

        def allocate_and_install() -> _Model | None:
            with self._lock_model(model_id):
                # Validate layers and allocate fresh weights before touching any
                # existing state for `model_id` so errors leave it intact.
                enabled = selected_wrappers(base.wrappers, lora_layers)
                with torch.no_grad():
                    gen = torch.Generator(device="cpu")
                    gen.manual_seed(seed & ((1 << 63) - 1))
                    weights: Weights = {}
                    for name, info in enabled.items():
                        bound = 1.0 / math.sqrt(info.input_dims)
                        a = torch.empty(info.a_shape(rank), dtype=torch.float32)
                        a.uniform_(-bound, bound, generator=gen)
                        b = torch.zeros(info.b_shape(rank), dtype=torch.float32)
                        weights[name] = {"a": a, "b": b}
                new_model = _Model(
                    base=base,
                    rank=rank,
                    lora_layers=lora_layers,
                    enabled=enabled,
                    weights=weights,
                )
                with self._state_lock:
                    if model_id not in self._models:
                        self._models[model_id] = new_model
                        return None
                return new_model

        def replace_existing(new_model: _Model) -> None:
            with self._lock_model(model_id):
                with self._state_lock:
                    old = self._models.get(model_id)
                if old is not None:
                    self._slots[old.base.spec.base.name].release(model_id)
                with self._state_lock:
                    self._models[model_id] = new_model
                if old is not None:
                    self._discard_pending(old, retire=True)

        async with self._hold_model(model_id):
            with ctx.span("compute"):
                loop = asyncio.get_running_loop()
                pending_replace = await loop.run_in_executor(self._io, allocate_and_install)
                if pending_replace is not None:
                    await self._compute.run(lambda: replace_existing(pending_replace))

    async def forward(
        self,
        ctx: Context,
        model_id: str,
        data: list[Datum],
        loss_fn: str,
        loss_fn_config: Mapping[str, float | str],
    ) -> ForwardBackwardOutput:
        async with self._hold_model(model_id):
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
        async with self._hold_model(model_id):
            with ctx.span("compute"):
                return await self._compute.run(
                    lambda: self._run(model_id, data, loss_fn, loss_fn_config, backward=True)
                )

    async def optim_step(
        self, ctx: Context, model_id: str, adam_params: AdamParams
    ) -> dict[str, float]:
        def run() -> dict[str, float]:
            with self._lock_model(model_id):
                with self._state_lock:
                    model = self._require_model_locked(model_id)
                _validate_adam_params(adam_params)
                pending = model.pending
                if pending is None:
                    return {}
                pending.wait_ready()
                applied = _adamw_step(model.weights, model.optimizer, pending, adam_params)
                with self._state_lock:
                    model.pending = None
                    evicted = self._release_grad_buf_locked(model, pending)
                    if applied:
                        model.dirty_slot = True
                del evicted
                if applied:
                    self._slots[model.base.spec.base.name].prefetch(model_id, model)
                return {}

        async with self._hold_model(model_id):
            with ctx.span("compute"):
                return await asyncio.get_running_loop().run_in_executor(self._optim, run)

    async def save_weights_for_sampler(self, ctx: Context, model_id: str) -> AdapterWeights:
        def run() -> AdapterWeights:
            with self._lock_model(model_id):
                with self._state_lock:
                    model = self._require_model_locked(model_id)
                return export_weights_to_peft(
                    model.base, model.enabled, model.weights, model.rank, model.lora_layers
                )

        async with self._hold_model(model_id):
            with ctx.span("compute"):
                return await asyncio.get_running_loop().run_in_executor(self._io, run)

    async def save_state(self, ctx: Context, model_id: str) -> TrainingState:
        def run() -> TrainingState:
            with self._lock_model(model_id):
                with self._state_lock:
                    model = self._require_model_locked(model_id)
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

        async with self._hold_model(model_id):
            with ctx.span("compute"):
                return await asyncio.get_running_loop().run_in_executor(self._io, run)

    async def load_state(self, ctx: Context, model_id: str, state: TrainingState) -> None:
        def run() -> None:
            with self._lock_model(model_id):
                with self._state_lock:
                    model = self._require_model_locked(model_id)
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
                model.weights = weights
                model.optimizer = opt
                self._discard_pending(model, retire=False)
                with self._state_lock:
                    model.dirty_slot = True

        async with self._hold_model(model_id):
            with ctx.span("compute"):
                await asyncio.get_running_loop().run_in_executor(self._io, run)

    async def load_adapter(self, ctx: Context, model_id: str, weights: AdapterWeights) -> None:
        def run() -> None:
            with self._lock_model(model_id):
                with self._state_lock:
                    model = self._require_model_locked(model_id)
                loaded = import_peft_to_megatron(
                    model.base, model.enabled, model.rank, model.lora_layers, weights
                )
                model.weights = loaded
                model.optimizer = _OptimizerState()
                self._discard_pending(model, retire=False)
                with self._state_lock:
                    model.dirty_slot = True

        async with self._hold_model(model_id):
            with ctx.span("compute"):
                await asyncio.get_running_loop().run_in_executor(self._io, run)

    async def delete_model(self, ctx: Context, model_id: str) -> None:
        def run() -> None:
            with self._lock_model(model_id):
                with self._state_lock:
                    model = self._models.pop(model_id, None)
                if model is not None:
                    try:
                        self._slots[model.base.spec.base.name].release(model_id)
                    finally:
                        self._discard_pending(model, retire=True)

        async with self._hold_model(model_id):
            with ctx.span("compute"):
                await self._compute.run(run)

    def _grad_key(self, model: _Model) -> _GradKey:
        return (model.base.spec.base.name, model.rank, frozenset(model.enabled))

    def _pinned_live_bytes_locked(self) -> int:
        return sum(
            int(m.pending.flat.numel()) * 4
            for m in self._models.values()
            if m.pending is not None and m.pending.pinned
        )

    def _pinned_pooled_bytes_locked(self) -> int:
        return sum(
            int(entry[1].flat.numel()) * 4 for entry in self._grad_pool.values() if entry[1].pinned
        )

    def _allow_pinned_grad_locked(self, grad_bytes: int, evicted: list[FlatGradBuffer]) -> bool:
        cap = min(self._pin_cap, MAX_PINNED_GRAD_BYTES)
        live = self._pinned_live_bytes_locked()
        if grad_bytes <= 0 or live + grad_bytes > cap:
            return False
        pooled = self._pinned_pooled_bytes_locked()
        if live + pooled + grad_bytes <= cap:
            return True
        # Evict idle pooled pinned buffers so an active model can pin within the
        # process-wide pinned cap; drop them after `_state_lock` is released so
        # `cudaFreeHost` never runs under the leaf lock.
        for key in list(self._grad_pool):
            entry = self._grad_pool[key]
            if not entry[1].pinned:
                continue
            pooled -= int(entry[1].flat.numel()) * 4
            evicted.append(self._grad_pool.pop(key)[1])
            if live + pooled + grad_bytes <= cap:
                return True
        return live + pooled + grad_bytes <= cap

    def _take_grad_buf_locked(
        self, model: _Model, grad_bytes: int, evicted: list[FlatGradBuffer]
    ) -> FlatGradBuffer | None:
        base_name = model.base.spec.base.name
        entry = self._grad_pool.get(base_name)
        if entry is not None and entry[0] == self._grad_key(model):
            buf = self._grad_pool.pop(base_name)[1]
            # Upgrade back to pinned async D2H transfer once contention clears.
            if (
                not buf.pinned
                and model.base.device.type == "cuda"
                and self._allow_pinned_grad_locked(grad_bytes, evicted)
            ):
                evicted.append(buf)
                return None
            return buf
        return None

    def _release_grad_buf_locked(self, model: _Model, buf: FlatGradBuffer) -> FlatGradBuffer | None:
        base_name = model.base.spec.base.name
        key = self._grad_key(model)
        existing = self._grad_pool.get(base_name)
        if existing is not None and existing[0] == key and existing[1].pinned and not buf.pinned:
            return None
        if any(self._grad_key(m) == key for m in self._models.values()):
            self._grad_pool[base_name] = (key, buf)
            return existing[1] if existing is not None else None
        return None

    def _discard_pending(self, model: _Model, *, retire: bool) -> None:
        """Detaches `model.pending`, waits for any in-flight async D2H DMA
        outside `_state_lock`, and returns or retires the host buffer."""
        with self._state_lock:
            old_pending = model.pending
            model.pending = None
        if old_pending is not None:
            old_pending.wait_ready(check=False)
        with self._state_lock:
            if retire:
                evicted = self._retire_grad_buf_locked(model, old_pending)
            elif old_pending is not None:
                evicted = self._release_grad_buf_locked(model, old_pending)
            else:
                evicted = None
        del evicted, old_pending

    def _retire_grad_buf_locked(
        self, model: _Model, old_pending: FlatGradBuffer | None
    ) -> FlatGradBuffer | None:
        base_name = model.base.spec.base.name
        key = self._grad_key(model)
        existing = self._grad_pool.get(base_name)
        if old_pending is not None and any(self._grad_key(m) == key for m in self._models.values()):
            if not (
                existing is not None
                and existing[0] == key
                and existing[1].pinned
                and not old_pending.pinned
            ):
                self._grad_pool[base_name] = (key, old_pending)
                return existing[1] if existing is not None else None
            return None
        if existing is not None and not any(
            self._grad_key(m) == existing[0] for m in self._models.values()
        ):
            return self._grad_pool.pop(base_name)[1]
        return None

    def _wait_prev_d2h(self, base_name: str) -> None:
        """Ensures at most one async GPU gradient slab is in flight per base so
        short batches never stack multiple multi-GiB slabs in VRAM."""
        fut = self._last_d2h.get(base_name)
        if fut is not None:
            self._last_d2h[base_name] = None
            if not fut.done():
                concurrent.futures.wait((fut,))

    def _require_model_locked(self, model_id: str) -> _Model:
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
        with self._lock_model(model_id):
            spec = loss.parse(loss_fn, loss_fn_config)
            with self._state_lock:
                model = self._require_model_locked(model_id)
            base = model.base
            base_name = base.spec.base.name
            examples = [
                loss.check_example(base.spec.vocab_size, spec, loss_fn, datum, idx, base.device)
                for idx, datum in enumerate(data)
            ]
            slot = self._slots[base_name].bind(model_id, model)
            budget = base.pack_max_tokens if base.supports_packed_thd else 0
            packs = _pack_examples(examples, budget)
            raw_results: list[tuple[int, torch.Tensor, torch.Tensor, torch.Tensor]] = []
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
                        if gpu_grads is None:
                            self._wait_prev_d2h(base_name)
                        gpu_grads = accumulate_slot_grads_gpu(
                            model.enabled, model.rank, base.device, slot, gpu_grads
                        )
                    else:
                        results = _forward_pack(model, slot, pack, spec)
                    raw_results.extend(results)
            finally:
                if base.single_slot is not None:
                    base.single_slot.clear()
                if backward:
                    _set_slot_grad(model, slot, enabled=False)
                self._slots[base_name].record_compute_done(slot)

            # Read back small scalar/logprobs outputs before enqueueing the
            # multi-GiB async gradient D2H so the synchronous pageable copies
            # never queue behind the pinned gradient DMA on the Copy Engine.
            outputs: list[dict[str, TensorData] | None] = [None] * len(examples)
            total = 0.0
            gspo_log_ratio_sum = 0.0
            gspo_clipped = 0
            if raw_results:
                loss_t = torch.stack([item[1].to(dtype=torch.float64) for item in raw_results])
                if isinstance(spec, loss.Gspo):
                    ratio_t = torch.stack([item[3].to(dtype=torch.float64) for item in raw_results])
                    scalars: list[list[float]] = (
                        torch.stack([loss_t, ratio_t]).to(device="cpu").tolist()
                    )
                    total = sum(scalars[0])
                    for log_ratio in scalars[1]:
                        gspo_log_ratio_sum += log_ratio
                        seq_ratio = math.inf if log_ratio > 709.0 else math.exp(log_ratio)
                        if seq_ratio < spec.clip_low or seq_ratio > spec.clip_high:
                            gspo_clipped += 1
                else:
                    loss_cpu: list[float] = loss_t.to(device="cpu").tolist()
                    total = sum(loss_cpu)
                # Copy all examples' logprobs in one flat GPU→CPU transfer
                # instead of synchronizing once per example.
                lp_shapes = [list(item[2].shape) for item in raw_results]
                lp_sizes = [int(item[2].numel()) for item in raw_results]
                flat_lp = (
                    raw_results[0][2].detach().reshape(-1)
                    if len(raw_results) == 1
                    else torch.cat([item[2].detach().reshape(-1) for item in raw_results])
                )
                flat_lp_cpu = flat_lp.to(device="cpu", dtype=torch.float32).contiguous().numpy()
                cursor = 0
                for (orig_idx, _, _, _), shape, size in zip(
                    raw_results, lp_shapes, lp_sizes, strict=True
                ):
                    chunk = flat_lp_cpu[cursor : cursor + size].reshape(shape)
                    cursor += size
                    outputs[orig_idx] = {
                        "logprobs": TensorData.from_buffer(memoryview(chunk), "float32", shape)
                    }

            ordered_outputs = [item for item in outputs if item is not None]
            assert len(ordered_outputs) == len(examples), (
                "every example must produce a logprobs output"
            )

            # Enqueue async gradient D2H last so `_run` returns immediately and
            # the multi-GiB pinned PCIe DMA overlaps the next tenant's forward.
            if backward and gpu_grads is not None:
                staging = self._compute_staging[base_name]
                if model.pending is None:
                    grad_bytes = int(gpu_grads.flat.numel()) * 4
                    evicted: list[FlatGradBuffer] = []
                    with self._state_lock:
                        reuse = self._take_grad_buf_locked(model, grad_bytes, evicted)
                        allow_pin = (
                            True
                            if reuse is not None
                            else self._allow_pinned_grad_locked(grad_bytes, evicted)
                        )
                    evicted.clear()
                    new_pending = copy_grads_to_cpu(
                        model.enabled,
                        model.rank,
                        base,
                        gpu_grads,
                        reuse,
                        staging,
                        allow_pin=allow_pin,
                        d2h_stream=self._d2h_streams.get(base_name),
                        d2h_executor=self._d2h,
                    )
                    if new_pending.ready_future is not None:
                        self._last_d2h[base_name] = new_pending.ready_future
                    with self._state_lock:
                        model.pending = new_pending
                        if (
                            reuse is None
                            and allow_pin
                            and base.device.type == "cuda"
                            and not new_pending.pinned
                        ):
                            # `pin_memory=True` fell back to pageable (e.g. `RLIMIT_MEMLOCK`);
                            # cap future pinning at what is already pinned so pooled pageable
                            # buffers are reused instead of re-failing every step.
                            self._pin_cap = min(
                                self._pin_cap,
                                self._pinned_live_bytes_locked()
                                + self._pinned_pooled_bytes_locked(),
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
                        "gspo_sequence_log_ratio:mean": gspo_log_ratio_sum / count
                        if count
                        else 0.0,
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
        ex = pack[0][1]
        return forward_hidden(
            base.chunks,
            ex.tokens,
            use_mrope=base.use_mrope,
            ple_prefetch=base.ple_prefetch,
            tokens_cpu=ex.tokens_cpu,
        )
    return forward_hidden_packed(
        base.chunks,
        [ex.tokens for _, ex in pack],
        use_mrope=base.use_mrope,
        single_slot=base.single_slot,
        ple_prefetch=base.ple_prefetch,
        token_seqs_cpu=[ex.tokens_cpu for _, ex in pack],
    )


def _forward_logits_pack(base: LoadedBase, pack: _Pack) -> torch.Tensor:
    vocab_size = base.spec.vocab_size
    if len(pack) == 1:
        ex = pack[0][1]
        return forward_logits(
            base.chunks,
            ex.tokens,
            vocab_size,
            use_mrope=base.use_mrope,
            ple_prefetch=base.ple_prefetch,
            tokens_cpu=ex.tokens_cpu,
        )
    return forward_logits_packed(
        base.chunks,
        [ex.tokens for _, ex in pack],
        vocab_size,
        use_mrope=base.use_mrope,
        single_slot=base.single_slot,
        ple_prefetch=base.ple_prefetch,
        token_seqs_cpu=[ex.tokens_cpu for _, ex in pack],
    )


def _forward_pack(
    model: _Model, slot: int, pack: _Pack, spec: loss.Loss
) -> list[tuple[int, torch.Tensor, torch.Tensor, torch.Tensor]]:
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
        results: list[tuple[int, torch.Tensor, torch.Tensor, torch.Tensor]] = []
        for (orig_idx, ex), lp in zip(pack, per_ex_lps, strict=True):
            value, log_ratio = loss.evaluate(spec, lp, ex.inputs)
            results.append((orig_idx, value.detach(), lp.detach(), log_ratio.detach()))
    return results


def _backward_pack(
    model: _Model, slot: int, pack: _Pack, spec: loss.Loss
) -> list[tuple[int, torch.Tensor, torch.Tensor, torch.Tensor]]:
    base = model.base
    spans, total_tokens = _pack_spans(pack)
    if base.supports_chunked_head and total_tokens > base.score_chunk_size:
        return _backward_pack_chunked(model, slot, pack, spans, total_tokens, spec)
    logits = _forward_logits_pack(base, pack)
    losses: list[torch.Tensor] = []
    results: list[tuple[int, torch.Tensor, torch.Tensor, torch.Tensor]] = []
    for (orig_idx, ex), (lo, hi) in zip(pack, spans, strict=True):
        lp = loss.gather_logprobs(logits[lo:hi], ex.targets)
        value, log_ratio = loss.evaluate(spec, lp, ex.inputs)
        losses.append(value)
        results.append((orig_idx, value.detach(), lp.detach(), log_ratio.detach()))
    total_loss = losses[0] if len(losses) == 1 else torch.stack(losses).sum()
    if total_loss.requires_grad:
        total_loss.backward()
    return results


def _backward_pack_chunked(
    model: _Model,
    slot: int,
    pack: _Pack,
    spans: list[tuple[int, int]],
    total_tokens: int,
    spec: loss.Loss,
) -> list[tuple[int, torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Exact single-backbone chunked unembedding backward for one single or
    THD-packed microbatch.

    Token-additive losses (`cross_entropy`, `importance_sampling`, `ppo`,
    `cispo`, `dro`) run `output_layer` once per chunk across all overlapping
    packed examples, combining scoring and unembedding VJP in a single pass
    without any per-chunk GPU→CPU synchronization (chunk activity comes from
    CPU `Example.active_tokens`, and scalar losses accumulate on GPU in FP64).
    Sequence-coupled `gspo` scores detached chunks first to compute each
    example's own sequence log-ratio before running the chunked VJP with one
    batched chunk-activity transfer.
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
        loss_tensors: list[torch.Tensor | None] = [None] * len(pack)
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
                        bool(ex.active_tokens[ex_lo:ex_hi].any()),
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
                    sub_val = sub_loss.detach().to(dtype=torch.float64)
                    prev = loss_tensors[k]
                    loss_tensors[k] = sub_val if prev is None else prev + sub_val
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
                        sub_val = sub_loss.detach().to(dtype=torch.float64)
                        prev = loss_tensors[k]
                        loss_tensors[k] = sub_val if prev is None else prev + sub_val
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
        zero = torch.zeros((), dtype=torch.float64, device=base.device)
        return [
            (
                orig_idx,
                lt if (lt := loss_tensors[k]) is not None else zero,
                per_ex_lps[k],
                zero,
            )
            for k, (orig_idx, _) in enumerate(pack)
        ]

    with torch.no_grad():
        per_ex_lps = _score_pack_hidden_chunked(base, slot, hidden_detached, pack, spans)

    d_lp_parts: list[torch.Tensor] = []
    results: list[tuple[int, torch.Tensor, torch.Tensor, torch.Tensor]] = []
    for (orig_idx, ex), lp_detached in zip(pack, per_ex_lps, strict=True):
        lp_leaf = lp_detached.detach().requires_grad_(True)
        value, log_ratio = loss.evaluate(spec, lp_leaf, ex.inputs)
        value.backward()
        assert lp_leaf.grad is not None, "loss backward must produce d_logprobs"
        d_lp_parts.append(lp_leaf.grad.detach())
        results.append((orig_idx, value.detach(), lp_detached, log_ratio.detach()))

    d_logprobs = d_lp_parts[0] if len(d_lp_parts) == 1 else torch.cat(d_lp_parts, dim=0)
    chunk_spans = [
        (start, min(start + chunk_size, total_tokens))
        for start in range(0, total_tokens, chunk_size)
    ]
    chunk_active: list[bool] = (
        torch.stack([(d_logprobs[s:e] != 0.0).any() for s, e in chunk_spans])
        .to(device="cpu")
        .tolist()
    )
    if not any(chunk_active):
        del hidden, hidden_detached
        return results

    targets_packed = (
        pack[0][1].targets if len(pack) == 1 else torch.cat([ex.targets for _, ex in pack], dim=0)
    )
    d_hidden = torch.zeros_like(hidden_detached) if need_body else None

    for (start, end), active in zip(chunk_spans, chunk_active, strict=True):
        if not active:
            continue
        d_lp_chunk = d_logprobs[start:end]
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

    with torch.no_grad():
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
    return TensorData.from_buffer(memoryview(arr.numpy()), "float32", list(arr.shape))


def _from_tensor_data(tensor: TensorData, dtype: str, shape: list[int]) -> torch.Tensor:
    if (tensor.dtype, tensor.shape) != (dtype, shape):
        raise ValueError("the state does not fit this model's base and rank")
    torch_dtype = torch.int64 if dtype == "int64" else torch.float32
    out = torch.empty(shape, dtype=torch_dtype)
    tensor.copy_into(memoryview(out.numpy()))
    return out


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
