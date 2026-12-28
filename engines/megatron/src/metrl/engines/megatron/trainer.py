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
import threading
from collections import OrderedDict
from collections.abc import Generator, Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field

import torch
from metrl.engines.megatron import loss
from metrl.engines.megatron.model import (
    ALPHA,
    LoadedBase,
    WrappedSlotModule,
    export_weights_to_peft,
    import_peft_to_megatron,
    selected_wrappers,
)
from metrl.engines.megatron.packs import (
    ModelGate,
    Pack,
    RawPackResult,
    backward_pack,
    build_forward_backward_output,
    clear_slot,
    encode_training_state,
    forward_pack,
    hold_model,
    pack_examples,
    pack_raw_results_to_cpu,
    parse_training_state,
    prepare_grad_clip,
    route_slot,
    set_slot_grad,
    validate_adam_params,
)
from metrl.engines.megatron.transfer import (
    MAX_PINNED_GRAD_BYTES,
    FlatGradBuffer,
    StagingPool,
    Weights,
    accumulate_slot_grads_gpu,
    flush_gpu_grads_to_cpu,
    grad_norm_fp64,
    sync_model_to_slot,
)
from metrl.engines.megatron.transient import clear_transient_caches
from metrl.worker import (
    AdamParams,
    AdapterWeights,
    ComputeThread,
    Context,
    Datum,
    ForwardBackwardOutput,
    LoraLayers,
    TrainingState,
)

_LOG = logging.getLogger(__name__)
type _GradKey = tuple[str, int, frozenset[str]]


@dataclass(slots=True)
class _OptimizerState:
    step: int = 0
    m: Weights = field(default_factory=dict)
    v: Weights = field(default_factory=dict)


@dataclass(slots=True)
class _GpuPending:
    buf: FlatGradBuffer
    ready_event: torch.cuda.Event | None


@dataclass(slots=True)
class _Model:
    base: LoadedBase
    rank: int
    lora_layers: LoraLayers
    enabled: dict[str, WrappedSlotModule]
    weights: Weights
    grad_slab_bytes: int
    optimizer: _OptimizerState = field(default_factory=_OptimizerState)
    pending: FlatGradBuffer | None = None
    pending_future: Future[FlatGradBuffer] | None = None
    pending_pinned_bytes: int = 0
    pending_flush_id: int = 0
    gpu_pending: _GpuPending | None = None
    dirty_slot: bool = True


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
            clear_slot(model.base, slot)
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
        # `_optim`, `_io`, and `_d2h`: `_models`, `_model_locks`, `_grad_pool`,
        # `_pin_cap`, `_last_d2h`, `_gpu_grad_owner`, `model.pending*`,
        # `model.gpu_pending`, and `model.dirty_slot`. Never held across CUDA
        # ops, tensor allocation, serialization, waiting on futures, or
        # `_adamw_step`.
        self._state_lock = threading.Lock()
        self._model_gates: dict[str, ModelGate] = {}
        self._model_locks: dict[str, _ModelLock] = {}
        self._bases = bases
        self._compute_staging = {name: StagingPool(base.device) for name, base in bases.items()}
        self._h2d_staging = {name: StagingPool(base.device) for name, base in bases.items()}
        self._d2h_staging = {name: StagingPool(base.device) for name, base in bases.items()}
        self._d2h_streams: dict[str, torch.cuda.Stream] = {
            name: torch.cuda.Stream(device=base.device)
            for name, base in bases.items()
            if base.device.type == "cuda"
        }
        self._last_d2h: dict[str, Future[FlatGradBuffer] | None] = dict.fromkeys(bases)
        self._gpu_grad_owner: dict[str, str | None] = dict.fromkeys(bases)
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

    async def close(self) -> None:
        """Releases offload thread pools and pinned buffers on graceful shutdown."""

        def _close_pools() -> None:
            for base in self._bases.values():
                if base.recompute is not None and base.recompute.offload_pool is not None:
                    base.recompute.offload_pool.close()

        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(self._compute.run(_close_pools), timeout=2.0)
        self._optim.shutdown(wait=False)
        self._io.shutdown(wait=False)
        self._d2h.shutdown(wait=False)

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
                grad_slab_bytes = (
                    sum(
                        math.prod(info.a_shape(rank)) + math.prod(info.b_shape(rank))
                        for info in enabled.values()
                    )
                    * 4
                )
                new_model = _Model(
                    base=base,
                    rank=rank,
                    lora_layers=lora_layers,
                    enabled=enabled,
                    weights=weights,
                    grad_slab_bytes=grad_slab_bytes,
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
                    self._discard_pending(model_id, old, retire=True)

        async with hold_model(self._model_gates, model_id):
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
        async with hold_model(self._model_gates, model_id):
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
        async with hold_model(self._model_gates, model_id):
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
                validate_adam_params(adam_params)
                evicted: list[FlatGradBuffer] = []
                with self._state_lock:
                    if model.gpu_pending is not None:
                        self._schedule_flush_gpu_pending_locked(model_id, model, evicted)
                    fut = model.pending_future
                    pending = model.pending
                evicted.clear()
                if fut is not None:
                    try:
                        pending = fut.result()
                    except Exception:
                        with self._state_lock:
                            if model.pending_future is fut:
                                model.pending_future = None
                        raise
                if pending is None:
                    return {}
                applied = _adamw_step(model.weights, model.optimizer, pending, adam_params)
                with self._state_lock:
                    model.pending = None
                    evicted_rel = self._release_grad_buf_locked(model, pending)
                    if applied:
                        model.dirty_slot = True
                del evicted_rel
                if applied:
                    self._slots[model.base.spec.base.name].prefetch(model_id, model)
                return {}

        async with hold_model(self._model_gates, model_id):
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

        async with hold_model(self._model_gates, model_id):
            with ctx.span("compute"):
                return await asyncio.get_running_loop().run_in_executor(self._io, run)

    async def save_state(self, ctx: Context, model_id: str) -> TrainingState:
        def run() -> TrainingState:
            with self._lock_model(model_id):
                with self._state_lock:
                    model = self._require_model_locked(model_id)
                opt = model.optimizer
                return encode_training_state(
                    model.weights,
                    opt.step,
                    opt.m if opt.m else None,
                    opt.v if opt.m else None,
                )

        async with hold_model(self._model_gates, model_id):
            with ctx.span("compute"):
                return await asyncio.get_running_loop().run_in_executor(self._io, run)

    async def load_state(self, ctx: Context, model_id: str, state: TrainingState) -> None:
        def run() -> None:
            with self._lock_model(model_id):
                with self._state_lock:
                    model = self._require_model_locked(model_id)
                weights, step, m, v = parse_training_state(model.enabled, model.rank, state)
                model.weights = weights
                model.optimizer = _OptimizerState(step=step, m=m or {}, v=v or {})
                self._discard_pending(model_id, model, retire=False)
                with self._state_lock:
                    model.dirty_slot = True

        async with hold_model(self._model_gates, model_id):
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
                self._discard_pending(model_id, model, retire=False)
                with self._state_lock:
                    model.dirty_slot = True

        async with hold_model(self._model_gates, model_id):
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
                        self._discard_pending(model_id, model, retire=True)

        async with hold_model(self._model_gates, model_id):
            with ctx.span("compute"):
                await self._compute.run(run)

    def _grad_key(self, model: _Model) -> _GradKey:
        return (model.base.spec.base.name, model.rank, frozenset(model.enabled))

    def _pinned_live_bytes_locked(self) -> int:
        total = 0
        for m in self._models.values():
            if m.pending is not None and m.pending.pinned:
                total += int(m.pending.flat.numel()) * 4
            total += m.pending_pinned_bytes
        return total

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

    def _schedule_flush_gpu_pending_locked(
        self,
        model_id: str,
        model: _Model,
        evicted: list[FlatGradBuffer],
    ) -> Future[FlatGradBuffer] | None:
        """Detaches `model.gpu_pending` and submits its paced async D2H flush
        onto `self._d2h`, chaining after any already-in-flight flush for
        `model`. Caller must hold `self._state_lock` and drop `evicted` after
        releasing it."""
        gpu_pending = model.gpu_pending
        if gpu_pending is None:
            return None
        base = model.base
        base_name = base.spec.base.name
        model.gpu_pending = None
        if self._gpu_grad_owner.get(base_name) == model_id:
            self._gpu_grad_owner[base_name] = None

        prev_future = model.pending_future
        prev_pending = model.pending
        model.pending_future = None
        model.pending = None

        reuse: FlatGradBuffer | None = None
        allow_pin = False
        if prev_future is None and prev_pending is None:
            grad_bytes = int(gpu_pending.buf.flat.numel()) * 4
            reuse = self._take_grad_buf_locked(model, grad_bytes, evicted)
            allow_pin = (
                True if reuse is not None else self._allow_pinned_grad_locked(grad_bytes, evicted)
            )
            if reuse is not None:
                model.pending_pinned_bytes = grad_bytes if reuse.pinned else 0
            elif allow_pin and base.device.type == "cuda" and grad_bytes <= MAX_PINNED_GRAD_BYTES:
                model.pending_pinned_bytes = grad_bytes
            else:
                model.pending_pinned_bytes = 0
        elif prev_pending is not None:
            model.pending_pinned_bytes = (
                int(prev_pending.flat.numel()) * 4 if prev_pending.pinned else 0
            )

        model.pending_flush_id += 1
        flush_id = model.pending_flush_id
        gpu_holder = [gpu_pending.buf]
        ready_event = gpu_pending.ready_event
        fut = self._d2h.submit(
            self._finish_d2h_flush,
            model,
            flush_id,
            gpu_holder,
            ready_event,
            prev_future,
            prev_pending,
            reuse,
            allow_pin,
        )
        model.pending_future = fut
        self._last_d2h[base_name] = fut
        return fut

    def _finish_d2h_flush(
        self,
        model: _Model,
        flush_id: int,
        gpu_holder: list[FlatGradBuffer],
        ready_event: torch.cuda.Event | None,
        prev_future: Future[FlatGradBuffer] | None,
        prev_pending: FlatGradBuffer | None,
        reuse: FlatGradBuffer | None,
        allow_pin: bool,
    ) -> FlatGradBuffer:
        base = model.base
        base_name = base.spec.base.name
        try:
            prev_buf = prev_future.result() if prev_future is not None else prev_pending
            buf = flush_gpu_grads_to_cpu(
                model.enabled,
                model.rank,
                base,
                gpu_holder,
                ready_event,
                prev_buf,
                reuse,
                self._d2h_staging[base_name],
                allow_pin=allow_pin,
                d2h_stream=self._d2h_streams.get(base_name),
            )
        except BaseException:
            gpu_holder.clear()
            with self._state_lock:
                if model.pending_flush_id == flush_id:
                    model.pending_pinned_bytes = 0
            raise
        pin_fell_back = (
            prev_buf is None
            and reuse is None
            and allow_pin
            and base.device.type == "cuda"
            and not buf.pinned
        )
        with self._state_lock:
            if model.pending_flush_id == flush_id:
                model.pending = buf
                model.pending_future = None
                model.pending_pinned_bytes = 0
            elif pin_fell_back:
                model.pending_pinned_bytes = 0
            if pin_fell_back:
                # `pin_memory=True` fell back to pageable (e.g. `RLIMIT_MEMLOCK`);
                # cap future pinning at what is already pinned so pooled pageable
                # buffers are reused instead of re-failing every step.
                self._pin_cap = min(
                    self._pin_cap,
                    self._pinned_live_bytes_locked() + self._pinned_pooled_bytes_locked(),
                )
        return buf

    def _spill_gpu_grads_sync(
        self, model_id: str, model: _Model, gpu_grads: FlatGradBuffer
    ) -> None:
        """Flushes an in-progress GPU gradient slab to CPU and waits for the
        transfer to finish so VRAM is reclaimed before an OOM retry."""
        base = model.base
        ready_event: torch.cuda.Event | None = None
        if base.device.type == "cuda":
            with torch.cuda.device(base.device):
                ready_event = torch.cuda.Event()
                ready_event.record(torch.cuda.current_stream(base.device))
        evicted: list[FlatGradBuffer] = []
        with self._state_lock:
            model.gpu_pending = _GpuPending(buf=gpu_grads, ready_event=ready_event)
            fut = self._schedule_flush_gpu_pending_locked(model_id, model, evicted)
        evicted.clear()
        del gpu_grads
        if fut is not None:
            fut.result()

    def _discard_pending(self, model_id: str, model: _Model, *, retire: bool) -> None:
        """Detaches any GPU-resident or in-flight host gradients for `model`,
        waits for in-flight async D2H DMA outside `_state_lock`, and returns or
        retires the host buffer."""
        base = model.base
        base_name = base.spec.base.name
        with self._state_lock:
            old_gpu = model.gpu_pending
            model.gpu_pending = None
            if self._gpu_grad_owner.get(base_name) == model_id:
                self._gpu_grad_owner[base_name] = None
            old_future = model.pending_future
            model.pending_future = None
            old_pending = model.pending
            model.pending = None
            model.pending_pinned_bytes = 0
            model.pending_flush_id += 1
        if old_gpu is not None:
            if old_gpu.ready_event is not None and base.device.type == "cuda":
                with contextlib.suppress(Exception), torch.cuda.device(base.device):
                    old_gpu.ready_event.synchronize()
            del old_gpu
        if old_future is not None:
            try:
                old_pending = old_future.result()
            except Exception:
                old_pending = None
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
        with self._state_lock:
            fut = self._last_d2h.get(base_name)
        if fut is not None and not fut.done():
            concurrent.futures.wait((fut,))
        with self._state_lock:
            if self._last_d2h.get(base_name) is fut:
                self._last_d2h[base_name] = None

    def _has_in_flight_d2h(self, base_name: str) -> bool:
        with self._state_lock:
            fut = self._last_d2h.get(base_name)
        return fut is not None and not fut.done()

    def _require_model_locked(self, model_id: str) -> _Model:
        model = self._models.get(model_id)
        if model is None:
            raise KeyError(f"unknown model {model_id}")
        return model

    def _run_backward_pack(
        self,
        model_id: str,
        model: _Model,
        slot: int,
        pack: Pack,
        pack_tokens: int,
        spec: loss.Loss,
        grad_holder: list[FlatGradBuffer | None],
    ) -> list[RawPackResult]:
        """Runs one backward pack with per-pack adaptive activation
        checkpointing and a single OOM recovery pass that widens the activation
        estimate, forces full recomputation, and spills any resident GPU
        gradient slab to CPU before retrying.

        `grad_holder` is a 1-element box owned exclusively by this call so
        dropping its slot on spill actually releases VRAM before `attempt == 1`
        (passing a bare reference would keep it pinned in `_run`'s stack frame).
        """
        base = model.base
        base_name = base.spec.base.name
        recompute = base.recompute
        prev_chosen_k = 0
        for attempt in range(2):
            route_slot(base, slot, pack_tokens)
            if recompute is not None:
                grad_reserve = model.grad_slab_bytes if grad_holder[0] is None else 0
                min_offload = (
                    recompute.num_layers - 1
                    if attempt == 1
                    and prev_chosen_k >= recompute.num_layers
                    and recompute.offload_pool is not None
                    and recompute.offload_pool.can_offload_more
                    else 0
                )
                chosen_k = recompute.choose(
                    pack_tokens,
                    extra_reserved_bytes=grad_reserve,
                    force_full=(attempt == 1),
                    min_offload_layers=min_offload,
                )
            else:
                chosen_k = 0
            prev_chosen_k = chosen_k
            can_tighten = recompute is not None and (
                chosen_k < recompute.num_layers
                or (
                    recompute.offload_pool is not None
                    and recompute.boundary_bytes_per_token > 0
                    and recompute.offload_pool.can_offload_more
                )
            )
            oom_can_recover = False
            # Snapshot in-flight D2H before backward so a D2H finishing while
            # OOM unwinds still triggers the retry after its VRAM is reclaimed.
            had_in_flight_d2h = self._has_in_flight_d2h(base_name)
            try:
                results = backward_pack(base, model.enabled, slot, pack, spec)
            except torch.cuda.OutOfMemoryError:
                if attempt == 0:
                    can_free_grads = (
                        grad_holder[0] is not None
                        or had_in_flight_d2h
                        or self._has_in_flight_d2h(base_name)
                    )
                    if can_tighten or can_free_grads:
                        oom_can_recover = True
                    else:
                        raise
                else:
                    raise
            if not oom_can_recover:
                return results
            # Outside the `except` block so `backward_pack`'s traceback frame
            # and saved activations have already been released.
            clear_transient_caches(base.transient_caches)
            if recompute is not None:
                recompute.clear_offload()
            set_slot_grad(base, model.enabled, slot, enabled=True)
            if recompute is not None and can_tighten:
                recompute.on_oom(pack_tokens)
            spilled = grad_holder[0]
            if spilled is not None:
                grad_holder[0] = None
                self._spill_gpu_grads_sync(model_id, model, spilled)
                del spilled
            else:
                self._wait_prev_d2h(base_name)
            if base.device.type == "cuda":
                with torch.cuda.device(base.device):
                    torch.cuda.empty_cache()
        raise RuntimeError("unreachable backward pack retry exit")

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
            routing_shape = base.router_replay.shape if base.router_replay is not None else None
            examples = [
                loss.check_example(
                    base.spec.vocab_size,
                    spec,
                    loss_fn,
                    datum,
                    idx,
                    base.device,
                    routing_shape=routing_shape,
                )
                for idx, datum in enumerate(data)
            ]

            # Keep at most one GPU-resident gradient slab per base:
            # - `forward_backward` reuses `model`'s own GPU slab across RPCs.
            # - Any other tenant's slab (or `model`'s own slab on `forward()`)
            #   flushes asynchronously on `metrl-d2h` so it overlaps this pass.
            grad_holder: list[FlatGradBuffer | None] = [None]
            evicted: list[FlatGradBuffer] = []
            with self._state_lock:
                owner_id = self._gpu_grad_owner.get(base_name)
                if backward and owner_id == model_id and model.gpu_pending is not None:
                    grad_holder[0] = model.gpu_pending.buf
                    model.gpu_pending = None
                    self._gpu_grad_owner[base_name] = None
                elif owner_id is not None:
                    owner = self._models.get(owner_id)
                    if owner is not None and owner.gpu_pending is not None:
                        self._schedule_flush_gpu_pending_locked(owner_id, owner, evicted)
                    else:
                        self._gpu_grad_owner[base_name] = None
            evicted.clear()

            try:
                slot = self._slots[base_name].bind(model_id, model)
            except BaseException:
                grad_holder[0] = None
                raise

            budget = base.pack_max_tokens if base.supports_packed_thd else 0
            packs = pack_examples(examples, budget)
            raw_results: list[RawPackResult] = []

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
                    set_slot_grad(base, model.enabled, slot, enabled=True)
                for pack in packs:
                    try:
                        pack_tokens = sum(int(ex.tokens.shape[0]) for _, ex in pack)
                        if backward:
                            results = self._run_backward_pack(
                                model_id, model, slot, pack, pack_tokens, spec, grad_holder
                            )
                            # Free sequence-length MoE/QSA/PLE caches before
                            # allocating the multi-GiB FP32 gradient slab so
                            # caching-allocator segments are not pinned.
                            clear_transient_caches(base.transient_caches)
                            if grad_holder[0] is None:
                                self._wait_prev_d2h(base_name)
                            retry_alloc = False
                            try:
                                grad_holder[0] = accumulate_slot_grads_gpu(
                                    model.enabled, model.rank, base.device, slot, grad_holder[0]
                                )
                            except torch.cuda.OutOfMemoryError:
                                if grad_holder[0] is not None or base.device.type != "cuda":
                                    raise
                                retry_alloc = True
                            if retry_alloc:
                                with torch.cuda.device(base.device):
                                    torch.cuda.synchronize(base.device)
                                    torch.cuda.empty_cache()
                                grad_holder[0] = accumulate_slot_grads_gpu(
                                    model.enabled, model.rank, base.device, slot, None
                                )
                        else:
                            route_slot(base, slot, pack_tokens)
                            results = forward_pack(base, slot, pack, spec)
                        raw_results.extend(results)
                    finally:
                        clear_transient_caches(base.transient_caches)
            except BaseException:
                # The traceback keeps this frame alive, which would pin the gradient
                # buffer and per-pack tensors in VRAM after an OOM.
                grad_holder[0] = None
                raw_results.clear()
                raise
            finally:
                if backward and base.recompute is not None:
                    base.recompute.force_full()
                if base.single_slot is not None:
                    base.single_slot.clear()
                if backward:
                    set_slot_grad(base, model.enabled, slot, enabled=False)
                self._slots[base_name].record_compute_done(slot)

            # Read back small scalar/logprobs outputs before recording the GPU
            # gradient event so host output extraction stays off any Copy Engine
            # contention.
            output = build_forward_backward_output(
                spec, len(examples), pack_raw_results_to_cpu(raw_results)
            )

            # Keep accumulated gradients resident in VRAM across back-to-back
            # `forward_backward` RPCs for the same model; `optim_step`,
            # `forward()`, or another tenant's pass flushes them asynchronously
            # on `metrl-d2h`.
            gpu_grads = grad_holder[0]
            grad_holder[0] = None
            if backward and gpu_grads is not None:
                ready_event: torch.cuda.Event | None = None
                if base.device.type == "cuda":
                    with torch.cuda.device(base.device):
                        ready_event = torch.cuda.Event()
                        ready_event.record(torch.cuda.current_stream(base.device))
                with self._state_lock:
                    model.gpu_pending = _GpuPending(buf=gpu_grads, ready_event=ready_event)
                    self._gpu_grad_owner[base_name] = model_id
                del gpu_grads

            return output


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
    validate_adam_params(params)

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

        grad_scale, found_inf = prepare_grad_clip(
            pending.flat, grad_norm, params.grad_clip_norm, pending.flat.device
        )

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
