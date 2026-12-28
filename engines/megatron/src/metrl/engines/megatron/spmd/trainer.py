"""SPMD data-parallel Megatron `Trainer` across `WORLD_SIZE > 1` CUDA ranks.

Rank 0 owns `_core.serve` and drives follower ranks over `SpmdBus` through a
single `_rpc` / `_scatter_rpc` coordinator that enforces reply draining on
non-collective errors and fail-stop poisoning on mid-collective failures so
the worker never leaves followers wedged in NCCL or TCP frames out of phase.
"""

import asyncio
import contextlib
import logging
import os
import sys
import threading
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import TypeVar

import torch
from metrl.engines.megatron import loss
from metrl.engines.megatron.dist import DistContext
from metrl.engines.megatron.model import (
    ALPHA,
    LoadedBase,
    WrappedSlotModule,
    export_weights_to_peft,
    forward_hidden,
    import_peft_to_megatron,
    selected_wrappers,
)
from metrl.engines.megatron.packs import (
    ModelGate,
    Pack,
    PackedLogprobItem,
    backward_pack,
    build_forward_backward_output,
    clear_slot,
    encode_training_state,
    forward_pack,
    hold_model,
    pack_raw_results_to_cpu,
    parse_training_state,
    route_slot,
    set_slot_grad,
    validate_adam_params,
)
from metrl.engines.megatron.spmd.bus import (
    AdamConfig,
    CpShardTask,
    CreateModelCmd,
    DeleteModelCmd,
    GatherStateCmd,
    GatherWeightsCmd,
    LoadStateCmd,
    LoraLayersSpec,
    OptimStepCmd,
    RunWavesCmd,
    ShutdownCmd,
    SpmdBus,
    SpmdCommand,
)
from metrl.engines.megatron.spmd.cp import (
    SpmdCpController,
    merge_cp_replies,
    run_cp_shard,
    shard_cp_example,
)
from metrl.engines.megatron.spmd.gpu_optim import (
    FlatLayout,
    ShardedOptimizerState,
    gather_bf16_weights,
    gather_shard_to_cpu,
    init_sharded_weights,
    scatter_fp32_from_cpu,
    sharded_adamw_step,
    sync_bf16_flat_to_slot,
)
from metrl.engines.megatron.spmd.plan import plan_dp_waves, quad_cost_coeff
from metrl.engines.megatron.transfer import (
    FlatGradBuffer,
    accumulate_slot_grads_gpu,
    mask_gdn_grads_gpu,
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
_T = TypeVar("_T")


def _default_on_fatal() -> None:
    """Terminates the rank process immediately after an unrecoverable collective
    divergence so `torchrun` tears down all ranks instead of hanging until the
    NCCL watchdog timeout while `/ready` stays 200."""
    logging.shutdown()
    with contextlib.suppress(OSError):
        sys.stdout.flush()
        sys.stderr.flush()
    os._exit(1)


@dataclass(slots=True)
class _SpmdModel:
    base: LoadedBase
    rank: int
    lora_layers: LoraLayers
    enabled: dict[str, WrappedSlotModule]
    opt: ShardedOptimizerState
    gpu_pending: FlatGradBuffer | None = None
    cpu_pending_flat: torch.Tensor | None = None
    has_pending_grads: bool = False
    dirty_slot: bool = True


class _SpmdSlotPool:
    """Deterministic LRU GPU `MultiLoRA` slot pool mirrored identically across
    all DP ranks (all binds run in lockstep on `ComputeThread`)."""

    def __init__(self, base: LoadedBase, dp_group: torch.distributed.ProcessGroup) -> None:
        self._base = base
        self._dp_group = dp_group
        self._free: list[int] = list(range(base.gpu_slots - 1, -1, -1))
        self._lru: OrderedDict[str, tuple[int, _SpmdModel]] = OrderedDict()

    def slot_of(self, model_id: str) -> int | None:
        entry = self._lru.get(model_id)
        return entry[0] if entry is not None else None

    def bind(self, model_id: str, model: _SpmdModel) -> int:
        existing = self._lru.get(model_id)
        if existing is not None:
            slot, _ = existing
            self._lru.move_to_end(model_id)
            if model.dirty_slot:
                bf16_full = gather_bf16_weights(
                    model.opt, self._base.dtype, self._base.device, self._dp_group
                )
                sync_bf16_flat_to_slot(
                    self._base,
                    model.enabled,
                    bf16_full,
                    model.opt.layout,
                    model.rank,
                    slot,
                    full_clear=False,
                )
                del bf16_full
                model.dirty_slot = False
            return slot

        if self._free:
            slot = self._free.pop()
        else:
            _, (slot, evicted) = self._lru.popitem(last=False)
            evicted.dirty_slot = True

        try:
            bf16_full = gather_bf16_weights(
                model.opt, self._base.dtype, self._base.device, self._dp_group
            )
            sync_bf16_flat_to_slot(
                self._base,
                model.enabled,
                bf16_full,
                model.opt.layout,
                model.rank,
                slot,
                full_clear=True,
            )
            del bf16_full
        except BaseException:
            self._free.append(slot)
            raise
        model.dirty_slot = False
        self._lru[model_id] = (slot, model)
        return slot

    def release(self, model_id: str) -> None:
        entry = self._lru.pop(model_id, None)
        if entry is not None:
            slot, model = entry
            clear_slot(self._base, slot)
            model.dirty_slot = True
            self._free.append(slot)


def _run_dummy_wave(
    base: LoadedBase,
    enabled: Mapping[str, WrappedSlotModule],
    slot: int,
    *,
    backward: bool,
) -> None:
    """Runs a 2-token lockstep backbone pass so this rank participates in every
    sharded layer's forward and backward `all_gather_into_tensor` without
    contributing any gradient."""
    dummy_cpu = torch.tensor([0, min(1, base.spec.vocab_size - 1)], dtype=torch.long)
    dummy_gpu = dummy_cpu.to(device=base.device)
    route_slot(base, slot, 2)
    if backward and base.recompute is not None:
        base.recompute.checkpoint_layers = 0
    try:
        need_body = backward and any(info.group != "unembed" for info in enabled.values())
        if need_body:
            hidden = forward_hidden(
                base.chunks,
                dummy_gpu,
                use_mrope=base.use_mrope,
                ple_prefetch=base.ple_prefetch,
                tokens_cpu=dummy_cpu,
            )
            if hidden.requires_grad:
                hidden.backward(torch.zeros_like(hidden))
            del hidden
            set_slot_grad(base, enabled, slot, enabled=True)
        else:
            with torch.no_grad():
                forward_hidden(
                    base.chunks,
                    dummy_gpu,
                    use_mrope=base.use_mrope,
                    ple_prefetch=base.ple_prefetch,
                    tokens_cpu=dummy_cpu,
                )
    finally:
        if base.base_shard is not None:
            base.base_shard.reshard_all()
        clear_transient_caches(base.transient_caches)


class SpmdTrainer:
    """SPMD data-parallel `Trainer` across `world_size > 1` CUDA ranks."""

    def __init__(
        self,
        compute: ComputeThread,
        bases: dict[str, LoadedBase],
        dist_ctx: DistContext,
        bus: SpmdBus,
        *,
        on_fatal: Callable[[], None] = _default_on_fatal,
    ) -> None:
        assert dist_ctx.dp_group is not None, "SpmdTrainer requires an initialized dp_group"
        self._compute = compute
        self._io: ThreadPoolExecutor | None = (
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="metrl-io")
            if dist_ctx.rank == 0
            else None
        )
        self._bases = bases
        self._dist = dist_ctx
        self._dp_group = dist_ctx.dp_group
        self._bus = bus
        self._on_fatal = on_fatal
        self._quad_coeffs = {name: quad_cost_coeff(base) for name, base in bases.items()}
        self._slots = {name: _SpmdSlotPool(base, self._dp_group) for name, base in bases.items()}
        self._state_lock = threading.Lock()
        self._models: dict[str, _SpmdModel] = {}
        self._gpu_grad_owner: dict[str, str | None] = dict.fromkeys(bases)
        # Keep at most `max(gpu_slots, 2)` models' FP32 optimizer shards resident
        # on GPU per base; additional tenants spill their 1/W shard to host RAM.
        self._opt_lru: dict[str, OrderedDict[str, _SpmdModel]] = {
            name: OrderedDict() for name in bases
        }
        self._model_gates: dict[str, ModelGate] = {}

    def _require_model(self, model_id: str) -> _SpmdModel:
        with self._state_lock:
            model = self._models.get(model_id)
        if model is None:
            raise KeyError(f"unknown model {model_id}")
        return model

    def _evict_opt_for_capacity(self, base: LoadedBase, keep_model_id: str) -> None:
        """Offloads LRU optimizer shards before allocating a new GPU shard so
        VRAM never peaks at two resident tenants above `cap`."""
        lru = self._opt_lru[base.spec.base.name]
        cap = max(base.gpu_slots, 2)
        target = cap if keep_model_id in lru else cap - 1
        while len(lru) > target:
            victim_id, evicted = lru.popitem(last=False)
            if victim_id == keep_model_id:
                lru[victim_id] = evicted
                break
            evicted.opt.offload_cpu()

    def _ensure_opt_gpu(self, model_id: str, model: _SpmdModel) -> None:
        base_name = model.base.spec.base.name
        lru = self._opt_lru[base_name]
        if model_id in lru:
            lru.move_to_end(model_id)
            model.opt.ensure_gpu(model.base.device)
            return
        self._evict_opt_for_capacity(model.base, model_id)
        model.opt.ensure_gpu(model.base.device)
        lru[model_id] = model

    def _drop_pending_local(self, model_id: str, model: _SpmdModel) -> None:
        base_name = model.base.spec.base.name
        if self._gpu_grad_owner.get(base_name) == model_id:
            self._gpu_grad_owner[base_name] = None
        model.gpu_pending = None
        model.cpu_pending_flat = None
        model.has_pending_grads = False

    def _spill_other_gpu_grad(self, base_name: str, keep_model_id: str) -> None:
        owner_id = self._gpu_grad_owner.get(base_name)
        if owner_id is None or owner_id == keep_model_id:
            return
        with self._state_lock:
            owner = self._models.get(owner_id)
        if owner is not None and owner.gpu_pending is not None:
            owner.cpu_pending_flat = owner.gpu_pending.flat.to(device="cpu")
            owner.gpu_pending = None
        self._gpu_grad_owner[base_name] = None

    def _fail_stop(self, reason: str, exc: BaseException) -> None:
        _LOG.critical("fatal SPMD failure (%s): %s", reason, exc, exc_info=True)
        self._bus.poison(reason)
        self._on_fatal()

    def _rpc(
        self,
        cmd: SpmdCommand,
        local_fn: Callable[[], _T],
    ) -> tuple[_T, list[tuple[int, object]]]:
        """Broadcasts `cmd`, runs `local_fn` on rank 0, and collects replies.

        All user input validation happens on rank 0 before entering `SpmdBus`.
        Any post-bus send, execution, or reply failure can diverge per-rank
        model/slot/gradient state or wedge peers in NCCL, so rank 0 poisons the
        bus and fail-stops the worker group immediately.
        """
        label = type(cmd).__name__
        try:
            seq = self._bus.broadcast(cmd)
            local_res = local_fn()
            replies = self._bus.collect_replies(seq)
        except BaseException as exc:
            self._fail_stop(f"{label} failed", exc)
            raise
        return local_res, replies

    def _scatter_rpc(
        self,
        per_rank: Mapping[int, SpmdCommand],
        local_fn: Callable[[], _T],
        *,
        label: str,
    ) -> tuple[_T, list[tuple[int, object]]]:
        try:
            seq = self._bus.scatter(per_rank)
            local_res = local_fn()
            replies = self._bus.collect_replies(seq)
        except BaseException as exc:
            self._fail_stop(f"{label} failed", exc)
            raise
        return local_res, replies

    # ── Per-rank ComputeThread execution primitives (run on every rank) ──────

    def _exec_create_model(
        self,
        model_id: str,
        base_model: str,
        rank: int,
        seed: int,
        lora_layers: LoraLayers,
    ) -> None:
        base = self._bases[base_model]
        enabled = selected_wrappers(base.wrappers, lora_layers)
        layout = FlatLayout.build(enabled, rank, self._dist.world_size)
        with self._state_lock:
            old = self._models.pop(model_id, None)
        if old is not None:
            old_base = old.base.spec.base.name
            self._slots[old_base].release(model_id)
            self._opt_lru[old_base].pop(model_id, None)
            self._drop_pending_local(model_id, old)
            old.opt.release_gpu_buffers()
        # Evict LRU shards before allocating the new model's GPU master shard.
        self._evict_opt_for_capacity(base, model_id)
        master = init_sharded_weights(
            enabled,
            rank,
            seed,
            layout,
            dist_rank=self._dist.rank,
            device=base.device,
        )
        new_model = _SpmdModel(
            base=base,
            rank=rank,
            lora_layers=lora_layers,
            enabled=enabled,
            opt=ShardedOptimizerState(layout=layout, master=master),
        )
        with self._state_lock:
            self._models[model_id] = new_model
        self._opt_lru[base_model][model_id] = new_model

    def _exec_run_waves(
        self,
        model_id: str,
        loss_fn: str,
        loss_fn_config: Mapping[str, float | str],
        local_examples: Mapping[int, loss.CpuExample],
        waves: Sequence[Sequence[int]],
        *,
        backward: bool,
        cp_waves: Sequence[CpShardTask] = (),
    ) -> list[PackedLogprobItem]:
        spec = loss.parse(loss_fn, loss_fn_config)
        model = self._require_model(model_id)
        base = model.base
        base_name = base.spec.base.name

        # Always spill another tenant's GPU gradient slab (even on `forward()`)
        # so two tenants never hold activation + multi-GiB gradient buffers at once.
        self._spill_other_gpu_grad(base_name, model_id)
        gpu_grads: FlatGradBuffer | None = None
        raw_results: list[tuple[int, torch.Tensor, torch.Tensor, torch.Tensor]] = []
        shard_reserve = (
            base.base_shard.transient_unsharded_bytes if base.base_shard is not None else 0
        )
        slot: int | None = None
        layout = model.opt.layout

        try:
            if backward:
                if model.gpu_pending is not None:
                    gpu_grads = model.gpu_pending
                    model.gpu_pending = None
                    self._gpu_grad_owner[base_name] = None
                elif model.cpu_pending_flat is not None:
                    flat = model.cpu_pending_flat.to(device=base.device)
                    model.cpu_pending_flat = None
                    gpu_grads = FlatGradBuffer(flat=flat, views=layout.views(flat), pinned=False)

            slot = self._slots[base_name].bind(model_id, model)
            materialized = {
                orig_idx: loss.materialize_example(cpu_ex, base.device)
                for orig_idx, cpu_ex in local_examples.items()
            }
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

            for wave_indices in waves:
                if not wave_indices:
                    if base.base_shard is not None:
                        _run_dummy_wave(base, model.enabled, slot, backward=backward)
                    continue
                pack: Pack = [(idx, materialized[idx]) for idx in wave_indices]
                pack_tokens = sum(int(ex.tokens.shape[0]) for _, ex in pack)
                try:
                    route_slot(base, slot, pack_tokens)
                    if backward:
                        if base.recompute is not None:
                            if base.device.type == "cuda" and int(
                                torch.cuda.mem_get_info(base.device)[0]
                            ) < 2 * (1 << 30):
                                with torch.cuda.device(base.device):
                                    torch.cuda.empty_cache()
                            grad_reserve = layout.padded_elems * 4 if gpu_grads is None else 0
                            base.recompute.choose(
                                pack_tokens,
                                extra_reserved_bytes=shard_reserve + grad_reserve,
                            )
                        results = backward_pack(base, model.enabled, slot, pack, spec)
                        # Release sequence-length transient caches before allocating
                        # the multi-GiB FP32 gradient slab so caching-allocator
                        # segments can be returned to the driver on demand.
                        clear_transient_caches(base.transient_caches)
                        retry_alloc = False
                        try:
                            gpu_grads = accumulate_slot_grads_gpu(
                                model.enabled,
                                model.rank,
                                base.device,
                                slot,
                                gpu_grads,
                                allocator=lambda: layout.allocate_padded_gpu_grads(base.device),
                            )
                        except torch.cuda.OutOfMemoryError:
                            if gpu_grads is not None or base.device.type != "cuda":
                                raise
                            retry_alloc = True
                        if retry_alloc:
                            with torch.cuda.device(base.device):
                                torch.cuda.synchronize(base.device)
                                torch.cuda.empty_cache()
                            gpu_grads = accumulate_slot_grads_gpu(
                                model.enabled,
                                model.rank,
                                base.device,
                                slot,
                                None,
                                allocator=lambda: layout.allocate_padded_gpu_grads(base.device),
                            )
                    else:
                        results = forward_pack(base, slot, pack, spec)
                    raw_results.extend(results)
                finally:
                    clear_transient_caches(base.transient_caches)

            materialized.clear()
            if not cp_waves and base.cp is not None:
                base.cp.release_caches()

            for cp_task in cp_waves:
                assert isinstance(base.cp, SpmdCpController), (
                    "CP wave dispatched to a base without an installed SpmdCpController"
                )
                shard_ex = loss.materialize_example(cp_task.shard, base.device)
                ple_window_cpu = torch.from_numpy(
                    cp_task.ple_window_cpu
                    if cp_task.ple_window_cpu.flags["W"]
                    else cp_task.ple_window_cpu.copy()
                ).to(dtype=torch.long)
                local_len = int(shard_ex.tokens.shape[0])
                try:
                    if backward and base.recompute is not None:
                        if base.device.type == "cuda":
                            with torch.cuda.device(base.device):
                                torch.cuda.empty_cache()
                        grad_reserve = layout.padded_elems * 4 if gpu_grads is None else 0
                        base.recompute.choose(
                            local_len,
                            extra_reserved_bytes=shard_reserve + grad_reserve,
                        )
                    res = run_cp_shard(
                        base,
                        base.cp,
                        model.enabled,
                        slot,
                        cp_task.orig_idx,
                        shard_ex,
                        global_len=cp_task.global_len,
                        valid_local_len=cp_task.valid_local_len,
                        ple_window_cpu=ple_window_cpu,
                        ple_lead=cp_task.ple_lead,
                        spec=spec,
                        backward=backward,
                    )
                    raw_results.append(res)
                    del shard_ex, ple_window_cpu
                    if backward:
                        clear_transient_caches(base.transient_caches)
                        retry_alloc = False
                        try:
                            gpu_grads = accumulate_slot_grads_gpu(
                                model.enabled,
                                model.rank,
                                base.device,
                                slot,
                                gpu_grads,
                                allocator=lambda: layout.allocate_padded_gpu_grads(base.device),
                            )
                        except torch.cuda.OutOfMemoryError:
                            if gpu_grads is not None or base.device.type != "cuda":
                                raise
                            retry_alloc = True
                        if retry_alloc:
                            with torch.cuda.device(base.device):
                                torch.cuda.synchronize(base.device)
                                torch.cuda.empty_cache()
                            gpu_grads = accumulate_slot_grads_gpu(
                                model.enabled,
                                model.rank,
                                base.device,
                                slot,
                                None,
                                allocator=lambda: layout.allocate_padded_gpu_grads(base.device),
                            )
                finally:
                    clear_transient_caches(base.transient_caches)
        except BaseException:
            gpu_grads = None
            raw_results.clear()
            if backward:
                model.has_pending_grads = False
            raise
        finally:
            if backward and base.recompute is not None:
                base.recompute.force_full()
            if base.single_slot is not None:
                base.single_slot.clear()
            if backward and slot is not None:
                set_slot_grad(base, model.enabled, slot, enabled=False)

        if backward:
            model.has_pending_grads = True
            if gpu_grads is not None:
                model.gpu_pending = gpu_grads
                self._gpu_grad_owner[base_name] = model_id
                del gpu_grads

        return pack_raw_results_to_cpu(raw_results)

    def _exec_optim_step(self, model_id: str, params: AdamConfig) -> None:
        model = self._require_model(model_id)
        base = model.base
        base_name = base.spec.base.name
        layout = model.opt.layout
        self._spill_other_gpu_grad(base_name, model_id)
        self._ensure_opt_gpu(model_id, model)

        gpu_grads: FlatGradBuffer | None = model.gpu_pending
        model.gpu_pending = None
        if self._gpu_grad_owner.get(base_name) == model_id:
            self._gpu_grad_owner[base_name] = None
        if gpu_grads is None and model.cpu_pending_flat is not None:
            flat = model.cpu_pending_flat.to(device=base.device)
            model.cpu_pending_flat = None
            gpu_grads = FlatGradBuffer(flat=flat, views=layout.views(flat), pinned=False)
        else:
            model.cpu_pending_flat = None
        model.has_pending_grads = False

        grad_holder: list[torch.Tensor | None]
        if gpu_grads is not None:
            mask_gdn_grads_gpu(model.enabled, gpu_grads, base.gdn_qkvz_dim)
            grad_holder = [gpu_grads.flat]
            del gpu_grads
        else:
            grad_holder = [
                torch.zeros(layout.padded_elems, dtype=torch.float32, device=base.device)
            ]

        slot = self._slots[base_name].slot_of(model_id)
        applied, bf16_full = sharded_adamw_step(
            model.opt,
            grad_holder,
            params,
            base.dtype,
            base.device,
            self._dp_group,
            gather_bf16=slot is not None,
        )
        grad_holder[0] = None
        if not applied:
            return
        if slot is not None and bf16_full is not None:
            sync_bf16_flat_to_slot(
                base,
                model.enabled,
                bf16_full,
                layout,
                model.rank,
                slot,
                full_clear=False,
            )
            model.dirty_slot = False
        else:
            model.dirty_slot = True
        del bf16_full

    def _exec_gather_weights(self, model_id: str) -> torch.Tensor | None:
        model = self._require_model(model_id)
        export_dtype = torch.bfloat16 if model.base.dtype is torch.bfloat16 else torch.float32
        return gather_shard_to_cpu(
            model.opt.master,
            model.opt.layout,
            export_dtype,
            self._dp_group,
            rank=self._dist.rank,
            device=model.base.device,
        )

    def _exec_gather_state(
        self, model_id: str
    ) -> tuple[int, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        model = self._require_model(model_id)
        opt = model.opt
        w_cpu = gather_shard_to_cpu(
            opt.master,
            opt.layout,
            torch.float32,
            self._dp_group,
            rank=self._dist.rank,
            device=model.base.device,
        )
        m_cpu: torch.Tensor | None = None
        v_cpu: torch.Tensor | None = None
        if opt.m is not None and opt.v is not None:
            m_cpu = gather_shard_to_cpu(
                opt.m,
                opt.layout,
                torch.float32,
                self._dp_group,
                rank=self._dist.rank,
                device=model.base.device,
            )
            v_cpu = gather_shard_to_cpu(
                opt.v,
                opt.layout,
                torch.float32,
                self._dp_group,
                rank=self._dist.rank,
                device=model.base.device,
            )
        return opt.step, w_cpu, m_cpu, v_cpu

    def _exec_load_state(
        self,
        model_id: str,
        step: int,
        has_moments: bool,
        w_cpu: torch.Tensor | None,
        m_cpu: torch.Tensor | None,
        v_cpu: torch.Tensor | None,
    ) -> None:
        model = self._require_model(model_id)
        base = model.base
        base_name = base.spec.base.name
        layout = model.opt.layout
        # Free old shards, pending gradients, and LRU tenants before allocating
        # incoming GPU shards so peak VRAM never doubles during restore.
        self._spill_other_gpu_grad(base_name, model_id)
        self._drop_pending_local(model_id, model)
        self._evict_opt_for_capacity(base, model_id)
        model.opt.release_gpu_buffers()
        master = scatter_fp32_from_cpu(
            w_cpu, layout, self._dp_group, rank=self._dist.rank, device=base.device
        )
        m_shard: torch.Tensor | None = None
        v_shard: torch.Tensor | None = None
        if has_moments:
            m_shard = scatter_fp32_from_cpu(
                m_cpu, layout, self._dp_group, rank=self._dist.rank, device=base.device
            )
            v_shard = scatter_fp32_from_cpu(
                v_cpu, layout, self._dp_group, rank=self._dist.rank, device=base.device
            )
        model.opt.master = master
        model.opt.m = m_shard
        model.opt.v = v_shard
        model.opt.step = step
        model.opt.resident_gpu = True
        model.dirty_slot = True
        lru = self._opt_lru[base_name]
        lru[model_id] = model
        lru.move_to_end(model_id)

    def _exec_delete_model(self, model_id: str) -> None:
        with self._state_lock:
            model = self._models.pop(model_id, None)
        if model is None:
            return
        base_name = model.base.spec.base.name
        self._slots[base_name].release(model_id)
        self._opt_lru[base_name].pop(model_id, None)
        self._drop_pending_local(model_id, model)

    # ── Rank-0 Trainer Protocol implementation ───────────────────────────────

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
        # Validate layer selection before broadcasting to followers.
        selected_wrappers(base.wrappers, lora_layers)
        cmd = CreateModelCmd(
            model_id=model_id,
            base_model=base_model,
            rank=rank,
            seed=seed,
            lora_layers=LoraLayersSpec.from_lora_layers(lora_layers),
        )

        def run() -> None:
            self._rpc(
                cmd,
                lambda: self._exec_create_model(model_id, base_model, rank, seed, lora_layers),
            )

        async with hold_model(self._model_gates, model_id):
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
        async with hold_model(self._model_gates, model_id):
            with ctx.span("compute"):
                return await self._compute.run(
                    lambda: self._rank0_run(model_id, data, loss_fn, loss_fn_config, backward=False)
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
                    lambda: self._rank0_run(model_id, data, loss_fn, loss_fn_config, backward=True)
                )

    def _rank0_run(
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
        # Validate every datum on CPU before contacting followers so malformed
        # user input never triggers cross-rank collectives.
        routing_shape = base.router_replay.shape if base.router_replay is not None else None
        cpu_examples = [
            loss.check_example_cpu(
                base.spec.vocab_size,
                spec,
                loss_fn,
                datum,
                idx,
                routing_shape=routing_shape,
            )
            for idx, datum in enumerate(data)
        ]
        if not cpu_examples:
            return build_forward_backward_output(spec, 0, [])

        cp_ctrl = (
            base.cp
            if isinstance(base.cp, SpmdCpController)
            and base.cp_min_tokens > 0
            and base.supports_chunked_head
            else None
        )
        dp_indices: list[int] = []
        cp_indices: list[int] = []
        for idx, ex in enumerate(cpu_examples):
            if cp_ctrl is not None and int(ex.tokens.shape[0]) > base.cp_min_tokens:
                cp_indices.append(idx)
            else:
                dp_indices.append(idx)

        if dp_indices:
            dp_lengths = [int(cpu_examples[idx].tokens.shape[0]) for idx in dp_indices]
            dp_replay = [cpu_examples[idx].routed_experts is not None for idx in dp_indices]
            budget = base.pack_max_tokens if base.supports_packed_thd else 0
            quad = self._quad_coeffs[base.spec.base.name]
            raw_waves = plan_dp_waves(
                dp_lengths, self._dist.world_size, budget, quad, replay_flags=dp_replay
            )
            waves_per_rank = [
                [[dp_indices[i] for i in wave] for wave in rank_waves] for rank_waves in raw_waves
            ]
        else:
            waves_per_rank = [[] for _ in range(self._dist.world_size)]

        cp_waves_per_rank: list[list[CpShardTask]] = [[] for _ in range(self._dist.world_size)]
        if cp_ctrl is not None and cp_indices:
            for orig_idx in cp_indices:
                shards = shard_cp_example(
                    orig_idx,
                    cpu_examples[orig_idx],
                    world_size=self._dist.world_size,
                    pad_align=cp_ctrl.pad_align,
                    ple_lead_max=cp_ctrl.ple_lead_max,
                )
                for rank_idx, task in enumerate(shards):
                    cp_waves_per_rank[rank_idx].append(task)

        config_dict = dict(loss_fn_config)
        per_rank_cmds: dict[int, SpmdCommand] = {}
        for peer_rank in range(1, self._dist.world_size):
            peer_waves = waves_per_rank[peer_rank]
            peer_examples = {idx: cpu_examples[idx] for wave in peer_waves for idx in wave}
            per_rank_cmds[peer_rank] = RunWavesCmd(
                model_id=model_id,
                loss_fn=loss_fn,
                loss_fn_config=config_dict,
                local_examples=peer_examples,
                waves=peer_waves,
                backward=backward,
                cp_waves=cp_waves_per_rank[peer_rank],
            )

        local_waves = waves_per_rank[0]
        local_examples = {idx: cpu_examples[idx] for wave in local_waves for idx in wave}
        local_cp_waves = cp_waves_per_rank[0]
        local_items, replies = self._scatter_rpc(
            per_rank_cmds,
            lambda: self._exec_run_waves(
                model_id,
                loss_fn,
                config_dict,
                local_examples,
                local_waves,
                backward=backward,
                cp_waves=local_cp_waves,
            ),
            label="RunWavesCmd",
        )
        all_items = merge_cp_replies(
            spec, local_items, replies, frozenset(cp_indices), self._dist.world_size
        )
        return build_forward_backward_output(spec, len(cpu_examples), all_items)

    async def optim_step(
        self, ctx: Context, model_id: str, adam_params: AdamParams
    ) -> dict[str, float]:
        validate_adam_params(adam_params)
        cfg = AdamConfig(
            learning_rate=adam_params.learning_rate,
            beta1=adam_params.beta1,
            beta2=adam_params.beta2,
            eps=adam_params.eps,
            weight_decay=adam_params.weight_decay,
            grad_clip_norm=adam_params.grad_clip_norm,
        )

        def run() -> None:
            model = self._require_model(model_id)
            if not model.has_pending_grads:
                return
            self._rpc(
                OptimStepCmd(model_id=model_id, params=cfg),
                lambda: self._exec_optim_step(model_id, cfg),
            )

        async with hold_model(self._model_gates, model_id):
            with ctx.span("compute"):
                await self._compute.run(run)
        return {}

    async def save_weights_for_sampler(self, ctx: Context, model_id: str) -> AdapterWeights:
        assert self._io is not None, "rank 0 owns the I/O executor"

        def gather() -> tuple[
            LoadedBase, dict[str, WrappedSlotModule], int, LoraLayers, FlatLayout, torch.Tensor
        ]:
            model = self._require_model(model_id)
            flat_cpu, _ = self._rpc(
                GatherWeightsCmd(model_id=model_id),
                lambda: self._exec_gather_weights(model_id),
            )
            assert flat_cpu is not None, "rank 0 gathered flat weights"
            return (
                model.base,
                model.enabled,
                model.rank,
                model.lora_layers,
                model.opt.layout,
                flat_cpu,
            )

        def encode(
            base: LoadedBase,
            enabled: dict[str, WrappedSlotModule],
            rank: int,
            lora_layers: LoraLayers,
            layout: FlatLayout,
            flat_cpu: torch.Tensor,
        ) -> AdapterWeights:
            return export_weights_to_peft(base, enabled, layout.views(flat_cpu), rank, lora_layers)

        async with hold_model(self._model_gates, model_id):
            with ctx.span("compute"):
                base, enabled, rank, lora_layers, layout, flat_cpu = await self._compute.run(gather)
                return await asyncio.get_running_loop().run_in_executor(
                    self._io, lambda: encode(base, enabled, rank, lora_layers, layout, flat_cpu)
                )

    async def save_state(self, ctx: Context, model_id: str) -> TrainingState:
        assert self._io is not None, "rank 0 owns the I/O executor"

        def gather() -> tuple[
            FlatLayout, int, torch.Tensor, torch.Tensor | None, torch.Tensor | None
        ]:
            model = self._require_model(model_id)
            (step, w_cpu, m_cpu, v_cpu), _ = self._rpc(
                GatherStateCmd(model_id=model_id),
                lambda: self._exec_gather_state(model_id),
            )
            assert w_cpu is not None, "rank 0 gathered flat master weights"
            return model.opt.layout, step, w_cpu, m_cpu, v_cpu

        def encode(
            layout: FlatLayout,
            step: int,
            w_cpu: torch.Tensor,
            m_cpu: torch.Tensor | None,
            v_cpu: torch.Tensor | None,
        ) -> TrainingState:
            return encode_training_state(
                layout.views(w_cpu),
                step,
                layout.views(m_cpu) if m_cpu is not None else None,
                layout.views(v_cpu) if v_cpu is not None else None,
            )

        async with hold_model(self._model_gates, model_id):
            with ctx.span("compute"):
                layout, step, w_cpu, m_cpu, v_cpu = await self._compute.run(gather)
                return await asyncio.get_running_loop().run_in_executor(
                    self._io, lambda: encode(layout, step, w_cpu, m_cpu, v_cpu)
                )

    async def load_state(self, ctx: Context, model_id: str, state: TrainingState) -> None:
        assert self._io is not None, "rank 0 owns the I/O executor"
        async with hold_model(self._model_gates, model_id):
            with ctx.span("compute"):
                model = self._require_model(model_id)
                enabled = model.enabled
                rank = model.rank
                layout = model.opt.layout

                def parse_and_pack() -> tuple[
                    int, torch.Tensor, torch.Tensor | None, torch.Tensor | None
                ]:
                    weights, step, m, v = parse_training_state(enabled, rank, state)
                    w_cpu = layout.pack_weights_to_cpu(weights)
                    m_cpu = layout.pack_weights_to_cpu(m) if m is not None else None
                    v_cpu = layout.pack_weights_to_cpu(v) if v is not None else None
                    return step, w_cpu, m_cpu, v_cpu

                step, w_cpu, m_cpu, v_cpu = await asyncio.get_running_loop().run_in_executor(
                    self._io, parse_and_pack
                )

                def scatter() -> None:
                    # Re-check model identity on ComputeThread before broadcasting
                    # so a previously cancelled delete/recreate still queued on
                    # ComputeThread never causes rank 0 to broadcast mismatched state.
                    if self._require_model(model_id) is not model:
                        raise KeyError(f"model {model_id} was replaced before load_state")
                    has_moments = m_cpu is not None and v_cpu is not None
                    self._rpc(
                        LoadStateCmd(model_id=model_id, step=step, has_moments=has_moments),
                        lambda: self._exec_load_state(
                            model_id, step, has_moments, w_cpu, m_cpu, v_cpu
                        ),
                    )

                await self._compute.run(scatter)

    async def load_adapter(self, ctx: Context, model_id: str, weights: AdapterWeights) -> None:
        assert self._io is not None, "rank 0 owns the I/O executor"
        async with hold_model(self._model_gates, model_id):
            with ctx.span("compute"):
                model = self._require_model(model_id)
                base = model.base
                enabled = model.enabled
                rank = model.rank
                lora_layers = model.lora_layers
                layout = model.opt.layout

                def import_and_pack() -> torch.Tensor:
                    loaded = import_peft_to_megatron(base, enabled, rank, lora_layers, weights)
                    return layout.pack_weights_to_cpu(loaded)

                w_cpu = await asyncio.get_running_loop().run_in_executor(self._io, import_and_pack)

                def scatter() -> None:
                    if self._require_model(model_id) is not model:
                        raise KeyError(f"model {model_id} was replaced before load_adapter")
                    self._rpc(
                        LoadStateCmd(model_id=model_id, step=0, has_moments=False),
                        lambda: self._exec_load_state(model_id, 0, False, w_cpu, None, None),
                    )

                await self._compute.run(scatter)

    async def delete_model(self, ctx: Context, model_id: str) -> None:
        def run() -> None:
            self._rpc(
                DeleteModelCmd(model_id=model_id),
                lambda: self._exec_delete_model(model_id),
            )

        async with hold_model(self._model_gates, model_id):
            with ctx.span("compute"):
                await self._compute.run(run)

    async def close(self) -> None:
        """Broadcasts graceful shutdown to follower ranks once `_core.serve` drains.

        Bounds the wait on `ComputeThread` so a stalled collective that hit
        `DRAIN_TIMEOUT` cannot block shutdown forever; on timeout, closes peer
        sockets directly from the event loop.
        """

        def _shutdown_on_compute() -> None:
            self._bus.shutdown()
            for base in self._bases.values():
                if base.cp is not None:
                    base.cp.release_caches()
                if base.recompute is not None and base.recompute.offload_pool is not None:
                    base.recompute.offload_pool.close()

        try:
            await asyncio.wait_for(self._compute.run(_shutdown_on_compute), timeout=2.0)
        except TimeoutError:
            self._bus.poison("compute thread stalled during shutdown")
        if self._io is not None:
            self._io.shutdown(wait=False)

    # ── Follower loop (ranks `1..world_size - 1`) ────────────────────────────

    async def run_follower(self) -> None:
        stop_event = threading.Event()

        def run() -> None:
            self._follower_loop(stop_event)

        fut = asyncio.ensure_future(self._compute.run(run))
        try:
            await asyncio.shield(fut)
        except asyncio.CancelledError:
            stop_event.set()
            try:
                await asyncio.wait_for(asyncio.shield(fut), timeout=2.0)
            except TimeoutError:
                _LOG.warning(
                    "SPMD rank %d did not exit within 2s after drain grace; force-exiting",
                    self._dist.rank,
                )
                self._bus.poison("follower drain grace expired")
                self._on_fatal()
            except Exception:
                pass
            raise

    def _follower_loop(self, stop_event: threading.Event) -> None:
        if self._dist.device.type == "cuda":
            torch.cuda.set_device(self._dist.device)
        try:
            while not stop_event.is_set():
                frame = self._bus.recv_command(stop_event)
                if frame is None:
                    return
                cmd = frame.cmd
                if isinstance(cmd, ShutdownCmd):
                    return
                try:
                    reply = self._dispatch_follower_command(cmd)
                except BaseException as exc:
                    _LOG.exception(
                        "SPMD rank %d command %s failed", self._dist.rank, type(cmd).__name__
                    )
                    with contextlib.suppress(OSError):
                        self._bus.send_error(frame.seq, exc)
                    # Fail-stop on any post-bus command failure so `torchrun`
                    # immediately tears down the group instead of diverging state.
                    raise
                self._bus.send_reply(frame.seq, reply)
        finally:
            self._bus.shutdown()
            for base in self._bases.values():
                if base.cp is not None:
                    base.cp.release_caches()
                if base.recompute is not None and base.recompute.offload_pool is not None:
                    base.recompute.offload_pool.close()

    def _dispatch_follower_command(self, cmd: SpmdCommand) -> object:
        match cmd:
            case CreateModelCmd(
                model_id=model_id,
                base_model=base_model,
                rank=rank,
                seed=seed,
                lora_layers=layers_spec,
            ):
                self._exec_create_model(
                    model_id, base_model, rank, seed, layers_spec.to_lora_layers()
                )
                return None
            case RunWavesCmd(
                model_id=model_id,
                loss_fn=loss_fn,
                loss_fn_config=loss_fn_config,
                local_examples=local_examples,
                waves=waves,
                backward=backward,
                cp_waves=cp_waves,
            ):
                return self._exec_run_waves(
                    model_id,
                    loss_fn,
                    loss_fn_config,
                    local_examples,
                    waves,
                    backward=backward,
                    cp_waves=cp_waves,
                )
            case OptimStepCmd(model_id=model_id, params=params):
                self._exec_optim_step(model_id, params)
                return None
            case GatherWeightsCmd(model_id=model_id):
                self._exec_gather_weights(model_id)
                return None
            case GatherStateCmd(model_id=model_id):
                self._exec_gather_state(model_id)
                return None
            case LoadStateCmd(model_id=model_id, step=step, has_moments=has_moments):
                self._exec_load_state(model_id, step, has_moments, None, None, None)
                return None
            case DeleteModelCmd(model_id=model_id):
                self._exec_delete_model(model_id)
                return None
            case ShutdownCmd():
                return None
