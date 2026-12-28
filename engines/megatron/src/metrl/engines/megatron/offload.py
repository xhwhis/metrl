"""Async CPU activation-boundary offloading and token-chunked MoE MLP for
long-context Megatron training (`128k..1M` tokens).

At `L_local = 262,144` (1M tokens across 4 CP ranks), 40 layers of 4-stream
Hyper-Connection residual boundaries occupy ~160 GiB per GPU and a single
un-chunked MoE MLP backward pass peaks at ~44 GiB. Both mechanisms activate
only above explicit size thresholds so short/medium packs pay zero overhead:
- `BoundaryOffloadPool` streams leading decoder layers' checkpoint input
  boundaries into pageable host RAM via up to two reusable pinned staging
  buffers on dedicated CUDA copy streams, prefetching `layer_idx - 1` during
  backward so transfers hide behind layer compute.
- `install_chunked_moe_mlp` slices token-independent `MoELayer` passes along
  the sequence dimension (`chunk_tokens = 32768`), checkpointing each chunk
  under grad so peak MoE working memory stays bounded (~11 GiB) while staying
  compatible with `RouterReplay` (`replay_topk_idx`) and `SingleSlotRoute`.
"""

import concurrent.futures
import logging
import os
import types
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Protocol, cast

import torch
import torch.utils.checkpoint

_LOG = logging.getLogger(__name__)

# Reserve headroom for single-layer working activations + allocator slack when
# deciding how many trailing decoder layers can keep boundaries resident on GPU.
_MIN_GPU_RESERVE_BYTES = 4 * (1 << 30)
_GPU_RESERVE_FRACTION = 0.08
_CACHED_FREE_USABLE_FRACTION = 0.85
_MIN_HOST_RAM_RESERVE_BYTES = 24 * (1 << 30)
_HOST_RAM_RESERVE_FRACTION = 0.05
_PARALLEL_HOST_COPY_MIN_ELEMS = 16_777_216
DEFAULT_MOE_CHUNK_TOKENS = 32768
DEFAULT_MOE_CHUNK_TRIGGER = 65536


def _cgroup_reclaimable_file_bytes(stat_path: Path, *, hierarchical: bool) -> int:
    """Returns clean reclaimable disk page cache from a cgroup `memory.stat`
    file while excluding non-reclaimable `shmem`/`memfd` and dirty pages."""
    if not stat_path.is_file():
        return 0
    stats: dict[str, int] = {}
    try:
        for line in stat_path.read_text().splitlines():
            parts = line.split()
            if len(parts) == 2 and parts[1].isdigit():
                stats[parts[0]] = int(parts[1])
    except OSError:
        return 0
    if hierarchical:
        active = stats.get("total_active_file", stats.get("active_file", 0))
        inactive = stats.get("total_inactive_file", stats.get("inactive_file", 0))
        dirty = stats.get("total_dirty", stats.get("dirty", 0))
        writeback = stats.get("total_writeback", stats.get("writeback", 0))
        return max(0, active + inactive - dirty - writeback)
    active = stats.get("active_file", 0)
    inactive = stats.get("inactive_file", 0)
    file_lru = active + inactive
    if "file" in stats:
        file_lru = min(file_lru, max(0, stats["file"] - stats.get("shmem", 0)))
    dirty = stats.get("file_dirty", 0) + stats.get("file_writeback", 0)
    return max(0, file_lru - dirty)


def _available_host_ram_bytes() -> int | None:
    """Returns conservative available host RAM in bytes, honoring Linux
    `/proc/meminfo` `MemAvailable` and cgroup v2/v1 memory limits (including
    nested Slurm/systemd slices)."""
    candidates: list[int] = []
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        try:
            for line in meminfo.read_text().splitlines():
                if line.startswith("MemAvailable:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        candidates.append(int(parts[1]) * 1024)
                    break
        except OSError:
            pass

    v2_dirs: list[Path] = [Path("/sys/fs/cgroup")]
    v1_dirs: list[Path] = [Path("/sys/fs/cgroup/memory")]
    self_cg = Path("/proc/self/cgroup")
    if self_cg.is_file():
        try:
            for line in self_cg.read_text().splitlines():
                parts = line.split(":", 2)
                if len(parts) != 3:
                    continue
                _, controllers, raw_rel = parts
                rel = raw_rel.lstrip("/")
                if not rel:
                    continue
                if controllers == "":
                    cur_dir = Path("/sys/fs/cgroup") / rel
                    while cur_dir != Path("/sys/fs/cgroup") and cur_dir.parent != cur_dir:
                        v2_dirs.append(cur_dir)
                        cur_dir = cur_dir.parent
                elif "memory" in controllers.split(","):
                    cur_dir = Path("/sys/fs/cgroup/memory") / rel
                    while cur_dir != Path("/sys/fs/cgroup/memory") and cur_dir.parent != cur_dir:
                        v1_dirs.append(cur_dir)
                        cur_dir = cur_dir.parent
        except OSError:
            pass

    seen_v2 = False
    for cg_dir in v2_dirs:
        cg_max = cg_dir / "memory.max"
        cg_cur = cg_dir / "memory.current"
        if cg_max.is_file() and cg_cur.is_file():
            seen_v2 = True
            try:
                raw_max = cg_max.read_text().strip()
                if raw_max.isdigit():
                    cur = int(cg_cur.read_text().strip())
                    reclaimable = _cgroup_reclaimable_file_bytes(
                        cg_dir / "memory.stat", hierarchical=False
                    )
                    candidates.append(max(0, int(raw_max) - max(0, cur - reclaimable)))
            except (OSError, ValueError):
                pass
    if not seen_v2:
        for cg_dir in v1_dirs:
            cg1_max = cg_dir / "memory.limit_in_bytes"
            cg1_cur = cg_dir / "memory.usage_in_bytes"
            if cg1_max.is_file() and cg1_cur.is_file():
                try:
                    lim = int(cg1_max.read_text().strip())
                    cur = int(cg1_cur.read_text().strip())
                    if lim < (1 << 60):
                        reclaimable = _cgroup_reclaimable_file_bytes(
                            cg_dir / "memory.stat", hierarchical=True
                        )
                        candidates.append(max(0, lim - max(0, cur - reclaimable)))
                except (OSError, ValueError):
                    pass
    return min(candidates) if candidates else None


class _OffloadCtx(Protocol):
    run_fn: Callable[[torch.Tensor], torch.Tensor]
    attn_fn: Callable[[torch.Tensor], torch.Tensor] | None
    mlp_fn: Callable[[torch.Tensor, int, int], torch.Tensor] | None
    layer_idx: int
    pool: "BoundaryOffloadPool | None"
    use_offload: bool
    chunk_tokens: int
    needs_h_grad: bool
    needs_input_grad: Sequence[bool]
    saved_tensors: tuple[torch.Tensor, ...]

    def save_for_backward(self, *tensors: torch.Tensor) -> None: ...


class BoundaryOffloadPool:
    """Overlapped GPU<->CPU checkpoint boundary offloader using reusable
    pre-touched host slabs and double-buffered pinned staging."""

    def __init__(
        self,
        num_layers: int,
        device: torch.device,
        *,
        local_world_size: int | None = None,
    ) -> None:
        self._num_layers = num_layers
        self._device = device
        if local_world_size is not None:
            self._local_world_size = max(1, local_world_size)
        else:
            raw_local = os.environ.get("LOCAL_WORLD_SIZE", "1")
            self._local_world_size = max(1, int(raw_local)) if raw_local.isdigit() else 1
        self.offload_layers: int = 0
        self._staging_slots: int = 1
        self._last_per_layer: int = 0
        self._last_desired_offload: int = 0
        self._last_max_host_layers: int = max(0, num_layers - 1)
        self._d2h_stream: torch.cuda.Stream | None = (
            torch.cuda.Stream(device=device) if device.type == "cuda" else None
        )
        self._h2d_stream: torch.cuda.Stream | None = (
            torch.cuda.Stream(device=device) if device.type == "cuda" else None
        )
        self._executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="metrl-offload")
        # `torchrun` defaults `OMP_NUM_THREADS=1`, throttling 4 GiB host copies
        # to a single core (~6 GiB/s). Fan large flat host copies across a
        # bounded thread pool respecting container CPU affinity so copies stay
        # hidden behind layer compute.
        getaffinity = getattr(os, "sched_getaffinity", None)
        if callable(getaffinity):
            try:
                cpu_count = len(cast(set[int], getaffinity(0)))
            except OSError:
                cpu_count = os.cpu_count() or 1
        else:
            cpu_count = os.cpu_count() or 1
        self._copy_workers = min(8, max(1, cpu_count // (2 * self._local_world_size)))
        self._copy_pool: ThreadPoolExecutor | None = (
            ThreadPoolExecutor(
                max_workers=self._copy_workers, thread_name_prefix="metrl-offload-copy"
            )
            if self._copy_workers > 1
            else None
        )
        self._pinned_staging: list[torch.Tensor | None] = [None, None]
        self._d2h_inflight: list[Future[None] | None] = [None, None]
        self._last_h2d_events: list[torch.cuda.Event | None] = [None, None]
        # Reusable pageable host slabs indexed by `layer_idx` so repeated long
        # steps avoid re-faulting tens of millions of Linux zero-pages.
        self._host_pool: list[torch.Tensor] = []
        self._host_slots: dict[int, torch.Tensor] = {}
        self._h2d_prefetched: dict[int, Future[tuple[torch.Tensor, torch.cuda.Event]]] = {}

    @property
    def can_offload_more(self) -> bool:
        """True when host RAM allows offloading more leading boundary layers
        than currently active on CUDA."""
        return self._device.type == "cuda" and self.offload_layers < min(
            self._num_layers - 1, self._last_max_host_layers
        )

    def configure(
        self,
        pack_tokens: int,
        boundary_bytes_per_token: int,
        working_bytes: int,
        *,
        extra_reserved_bytes: int = 0,
        force_offload_layers: int | None = None,
        min_offload_layers: int = 0,
    ) -> int:
        """Selects how many leading layers `[0, offload_layers)` offload their
        checkpoint input boundary to host RAM for the upcoming pass."""
        self.clear()
        if (
            self._device.type != "cuda"
            or pack_tokens <= 0
            or boundary_bytes_per_token <= 0
            or self._num_layers <= 1
        ):
            self.offload_layers = 0
            self._staging_slots = 1
            self._last_per_layer = 0
            self._last_desired_offload = 0
            self._last_max_host_layers = max(0, self._num_layers - 1)
            self._release_host_buffers()
            return 0

        if force_offload_layers is not None:
            self.offload_layers = max(0, min(self._num_layers - 1, force_offload_layers))
            self._staging_slots = 1
            self._last_per_layer = boundary_bytes_per_token * pack_tokens
            self._last_desired_offload = self.offload_layers
            self._last_max_host_layers = self.offload_layers
            if self.offload_layers == 0:
                self._release_host_buffers()
            return self.offload_layers

        free_driver, total = torch.cuda.mem_get_info(self._device)
        cached_free = max(
            0,
            int(torch.cuda.memory_reserved(self._device))
            - int(torch.cuda.memory_allocated(self._device)),
        )
        headroom = int(free_driver) + int(cached_free * _CACHED_FREE_USABLE_FRACTION)
        reserve = max(_MIN_GPU_RESERVE_BYTES, int(int(total) * _GPU_RESERVE_FRACTION))
        per_layer = boundary_bytes_per_token * pack_tokens
        total_boundaries = self._num_layers * per_layer
        # Leave room for working activations plus in-flight boundary buffers
        # before deciding whether all boundaries fit on GPU.
        budget = headroom - reserve - extra_reserved_bytes - working_bytes
        self._last_per_layer = per_layer
        avail_host = _available_host_ram_bytes()
        own_host_bytes = sum(
            int(buf.numel()) * int(buf.element_size()) for buf in self._host_pool
        ) + sum(
            int(buf.numel()) * int(buf.element_size())
            for buf in self._pinned_staging
            if buf is not None
        )
        per_rank_host: int | None = None
        if avail_host is not None:
            host_reserve = max(
                _MIN_HOST_RAM_RESERVE_BYTES,
                int((avail_host + own_host_bytes) * _HOST_RAM_RESERVE_FRACTION),
            )
            # Keep the signed deficit when `avail_host < host_reserve` so
            # existing `_host_pool` slabs shrink under external host pressure.
            per_rank_host = max(
                0, own_host_bytes + (avail_host - host_reserve) // self._local_world_size
            )

        if total_boundaries <= budget and min_offload_layers <= 0:
            self.offload_layers = 0
            self._staging_slots = 1
            self._last_desired_offload = 0
            self._last_max_host_layers = (
                max(0, (per_rank_host - per_layer) // per_layer)
                if per_rank_host is not None
                else self._num_layers - 1
            )
            self._release_host_buffers()
            return 0

        keep_budget = max(0, budget - 3 * per_layer)
        keep_gpu = max(1, min(self._num_layers - 1, keep_budget // per_layer))
        desired_offload = max(
            self._num_layers - keep_gpu, min(self._num_layers - 1, min_offload_layers)
        )
        keep_gpu = self._num_layers - desired_offload
        self._last_desired_offload = desired_offload
        staging_slots = 1
        max_host_layers = self._num_layers - 1
        if per_rank_host is not None:
            staging_slots = 2 if per_rank_host >= (desired_offload + 2) * per_layer else 1
            max_host_layers = max(0, (per_rank_host - staging_slots * per_layer) // per_layer)
            self._last_max_host_layers = max_host_layers
            if desired_offload > max_host_layers:
                _LOG.warning(
                    "capping boundary offload from %d to %d layers to stay within "
                    "available host RAM (%.1f GiB across %d local rank(s))",
                    desired_offload,
                    max_host_layers,
                    (avail_host / (1 << 30)) if avail_host is not None else -1.0,
                    self._local_world_size,
                )
                desired_offload = max_host_layers
                keep_gpu = self._num_layers - desired_offload
        else:
            self._last_max_host_layers = max_host_layers
        self.offload_layers = desired_offload
        self._staging_slots = staging_slots
        if self.offload_layers == 0:
            self._release_host_buffers()
            return 0
        self._trim_host_buffers(per_layer, per_rank_host)
        _LOG.info(
            "boundary offload active for %d-token pass: offloading %d/%d layers "
            "(keep_gpu=%d, staging=%d, per_layer=%.2f GiB, working=%.2f GiB, "
            "headroom=%.2f GiB, host_avail=%.1f GiB)",
            pack_tokens,
            self.offload_layers,
            self._num_layers,
            keep_gpu,
            self._staging_slots,
            per_layer / (1 << 30),
            working_bytes / (1 << 30),
            headroom / (1 << 30),
            (avail_host / (1 << 30)) if avail_host is not None else -1.0,
        )
        return self.offload_layers

    def sync_group(self, group: torch.distributed.ProcessGroup) -> int:
        """Synchronizes `offload_layers` and staging slots across a CP group so
        every rank agrees on host-offload state and QSA cache placement."""
        if self._device.type != "cuda":
            return self.offload_layers
        self.clear()
        desired_t = torch.tensor(self._last_desired_offload, dtype=torch.int32, device=self._device)
        torch.distributed.all_reduce(desired_t, op=torch.distributed.ReduceOp.MAX, group=group)
        synced_desired = int(desired_t.item())
        if synced_desired <= 0:
            self.offload_layers = 0
            self._staging_slots = 1
            self._release_host_buffers()
            return 0

        avail_host = _available_host_ram_bytes()
        per_layer = self._last_per_layer
        has_avail = avail_host is not None and per_layer > 0
        same_host_local = group.size() == self._local_world_size
        # Agree uniformly on whether the group shares one host with readable
        # host-RAM stats before issuing the optional `own_host_bytes` sum.
        flags = torch.tensor(
            [1 if same_host_local else 0, 1 if has_avail else 0],
            dtype=torch.int32,
            device=self._device,
        )
        torch.distributed.all_reduce(flags, op=torch.distributed.ReduceOp.MIN, group=group)
        all_same_host = bool(int(flags[0].item()))
        all_have_avail = bool(int(flags[1].item()))

        staging_slots = 1
        max_host_layers = self._num_layers - 1
        per_rank_host: int | None = None
        own_host_bytes = sum(
            int(buf.numel()) * int(buf.element_size()) for buf in self._host_pool
        ) + sum(
            int(buf.numel()) * int(buf.element_size())
            for buf in self._pinned_staging
            if buf is not None
        )
        if all_same_host and all_have_avail:
            assert avail_host is not None and per_layer > 0, (
                "agreed readable host RAM and per_layer"
            )
            # All ranks in `group` share one host: sum existing slabs across
            # the group so asymmetric DP cache retention never skews budget.
            own_t = torch.tensor(own_host_bytes, dtype=torch.int64, device=self._device)
            torch.distributed.all_reduce(own_t, op=torch.distributed.ReduceOp.SUM, group=group)
            total_avail = avail_host + int(own_t.item())
            host_reserve = max(
                _MIN_HOST_RAM_RESERVE_BYTES, int(total_avail * _HOST_RAM_RESERVE_FRACTION)
            )
            per_rank_host = max(0, total_avail - host_reserve) // self._local_world_size
            staging_slots = 2 if per_rank_host >= (synced_desired + 2) * per_layer else 1
            max_host_layers = max(0, (per_rank_host - staging_slots * per_layer) // per_layer)
        elif has_avail:
            assert avail_host is not None and per_layer > 0, "readable host RAM and per_layer"
            # Multi-node: recompute this node's cap against `synced_desired`
            # locally even if this rank had `desired_offload == 0` in `configure`.
            host_reserve = max(
                _MIN_HOST_RAM_RESERVE_BYTES,
                int((avail_host + own_host_bytes) * _HOST_RAM_RESERVE_FRACTION),
            )
            per_rank_host = max(
                0, own_host_bytes + (avail_host - host_reserve) // self._local_world_size
            )
            staging_slots = 2 if per_rank_host >= (synced_desired + 2) * per_layer else 1
            max_host_layers = max(0, (per_rank_host - staging_slots * per_layer) // per_layer)

        limits = torch.tensor(
            [max_host_layers, staging_slots], dtype=torch.int32, device=self._device
        )
        torch.distributed.all_reduce(limits, op=torch.distributed.ReduceOp.MIN, group=group)
        agreed_cap = int(limits[0].item())
        agreed_slots = max(1, int(limits[1].item()))
        self._last_max_host_layers = agreed_cap
        self.offload_layers = max(0, min(self._num_layers - 1, synced_desired, agreed_cap))
        self._staging_slots = agreed_slots
        if self.offload_layers == 0:
            self._release_host_buffers()
            return 0
        self._trim_host_buffers(per_layer, per_rank_host)
        return self.offload_layers

    def _ensure_pinned(self, slot: int, numel: int, dtype: torch.dtype) -> torch.Tensor:
        buf = self._pinned_staging[slot]
        if buf is None or buf.dtype is not dtype or int(buf.numel()) < numel:
            if buf is not None:
                # Never drop a pinned staging buffer while any D2H or H2D copy
                # still references it on a copy stream.
                prev_d2h = self._d2h_inflight[slot]
                if prev_d2h is not None:
                    prev_d2h.result()
                    self._d2h_inflight[slot] = None
                stale_keys = [
                    key for key in self._h2d_prefetched if key % self._staging_slots == slot
                ]
                for key in stale_keys:
                    _, ev = self._h2d_prefetched.pop(key).result()
                    ev.synchronize()
                prev_ev = self._last_h2d_events[slot]
                if prev_ev is not None:
                    prev_ev.synchronize()
                    self._last_h2d_events[slot] = None
            with torch.cuda.device(self._device):
                buf = torch.empty(numel, dtype=dtype, pin_memory=True)
            self._pinned_staging[slot] = buf
        return buf

    def _ensure_host_slab(
        self, layer_idx: int, shape: tuple[int, ...], dtype: torch.dtype
    ) -> torch.Tensor:
        numel = 1
        for dim in shape:
            numel *= dim
        while len(self._host_pool) <= layer_idx:
            self._host_pool.append(torch.empty(0, dtype=dtype, device="cpu"))
        slab = self._host_pool[layer_idx]
        if slab.dtype is not dtype or int(slab.numel()) < numel:
            slab = torch.empty(numel, dtype=dtype, device="cpu")
            self._host_pool[layer_idx] = slab
        return slab[:numel].view(shape)

    def _release_host_buffers(self) -> None:
        self._pinned_staging = [None, None]
        self._host_pool.clear()

    def _trim_host_buffers(self, per_layer: int, per_rank_host: int | None) -> None:
        if len(self._host_pool) > self.offload_layers:
            del self._host_pool[self.offload_layers :]
        if self._staging_slots < 2:
            self._pinned_staging[1] = None
        if per_rank_host is None or per_layer <= 0:
            return
        retained_slabs = sum(
            max(per_layer, int(buf.numel()) * int(buf.element_size())) for buf in self._host_pool
        )
        new_slabs = max(0, self.offload_layers - len(self._host_pool)) * per_layer
        staging_bytes = sum(
            max(per_layer, int(buf.numel()) * int(buf.element_size()))
            if buf is not None
            else per_layer
            for buf in self._pinned_staging[: self._staging_slots]
        )
        if retained_slabs + new_slabs + staging_bytes <= per_rank_host:
            return
        # Drop oversized buffers retained from a previous longer pass so actual
        # host RAM stays within `per_rank_host` when layer count grows or host
        # memory tightens.
        for idx, buf in enumerate(self._host_pool):
            if int(buf.numel()) * int(buf.element_size()) > per_layer:
                self._host_pool[idx] = torch.empty(0, dtype=buf.dtype, device="cpu")
        for slot in range(self._staging_slots):
            buf = self._pinned_staging[slot]
            if buf is not None and int(buf.numel()) * int(buf.element_size()) > per_layer:
                self._pinned_staging[slot] = None

    def _copy_host_flat(self, dst: torch.Tensor, src: torch.Tensor) -> None:
        numel = int(dst.numel())
        workers = self._copy_workers // max(1, torch.get_num_threads())
        if self._copy_pool is None or workers <= 1 or numel < _PARALLEL_HOST_COPY_MIN_ELEMS:
            dst.copy_(src)
            return
        chunk = (numel + workers - 1) // workers
        futs = [
            self._copy_pool.submit(
                dst[lo : min(numel, lo + chunk)].copy_,
                src[lo : min(numel, lo + chunk)],
            )
            for lo in range(0, numel, chunk)
        ]
        concurrent.futures.wait(futs)
        for fut in futs:
            fut.result()

    def offload_async(self, layer_idx: int, tensor: torch.Tensor) -> None:
        """Starts an asynchronous GPU -> pinned -> pageable copy of `tensor`
        for `layer_idx` without blocking the compute stream."""
        assert self._d2h_stream is not None, "CUDA stream required for boundary offload"
        slot = layer_idx % self._staging_slots
        prev = self._d2h_inflight[slot]
        if prev is not None:
            prev.result()
            self._d2h_inflight[slot] = None

        contig = tensor.detach().contiguous()
        numel = int(contig.numel())
        pinned = self._ensure_pinned(slot, numel, contig.dtype)
        host_buf = self._ensure_host_slab(layer_idx, tuple(contig.shape), contig.dtype)

        with torch.cuda.device(self._device):
            cur = torch.cuda.current_stream(self._device)
            src_ready = torch.cuda.Event()
            src_ready.record(cur)
            with torch.cuda.stream(self._d2h_stream):
                self._d2h_stream.wait_event(src_ready)
                pinned[:numel].copy_(contig.reshape(-1), non_blocking=True)
                d2h_done = torch.cuda.Event()
                d2h_done.record(self._d2h_stream)
                contig.record_stream(self._d2h_stream)

        def finish_host_copy() -> None:
            d2h_done.synchronize()
            self._copy_host_flat(host_buf.reshape(-1), pinned[:numel])

        self._host_slots[layer_idx] = host_buf
        self._d2h_inflight[slot] = self._executor.submit(finish_host_copy)

    def _start_prefetch(self, layer_idx: int) -> None:
        if layer_idx in self._h2d_prefetched or layer_idx not in self._host_slots:
            return
        assert self._h2d_stream is not None, "CUDA stream required for boundary prefetch"
        for idx, d2h_wait in enumerate(self._d2h_inflight):
            if d2h_wait is not None:
                d2h_wait.result()
                self._d2h_inflight[idx] = None
        host_buf = self._host_slots[layer_idx]
        numel = int(host_buf.numel())
        slot = layer_idx % self._staging_slots
        stale_keys = [key for key in self._h2d_prefetched if key % self._staging_slots == slot]
        for key in stale_keys:
            _, stale_ev = self._h2d_prefetched.pop(key).result()
            stale_ev.synchronize()
        pinned = self._ensure_pinned(slot, numel, host_buf.dtype)
        prev_h2d_event = self._last_h2d_events[slot]
        stream = self._h2d_stream
        device = self._device
        # Allocate on the compute stream so the caching allocator reuses the
        # main segment pool instead of reserving a separate H2D-stream pool.
        with torch.cuda.device(device):
            cur = torch.cuda.current_stream(device)
            gpu_buf = torch.empty(host_buf.shape, dtype=host_buf.dtype, device=device)
            alloc_ready = torch.cuda.Event()
            alloc_ready.record(cur)

        def run_prefetch() -> tuple[torch.Tensor, torch.cuda.Event]:
            if prev_h2d_event is not None:
                prev_h2d_event.synchronize()
            self._copy_host_flat(pinned[:numel], host_buf.reshape(-1))
            with torch.cuda.device(device), torch.cuda.stream(stream):
                stream.wait_event(alloc_ready)
                gpu_buf.reshape(-1).copy_(pinned[:numel], non_blocking=True)
                gpu_buf.record_stream(stream)
                ev = torch.cuda.Event()
                ev.record(stream)
            return gpu_buf, ev

        self._h2d_prefetched[layer_idx] = self._executor.submit(run_prefetch)

    def fetch_and_prefetch_prev(self, layer_idx: int) -> torch.Tensor:
        """Returns the restored GPU boundary for `layer_idx` on the current
        stream and kicks off async H2D prefetch for `layer_idx - 1`."""
        fut = self._h2d_prefetched.pop(layer_idx, None)
        if fut is None:
            self._start_prefetch(layer_idx)
            fut = self._h2d_prefetched.pop(layer_idx)
        gpu_buf, ev = fut.result()
        self._last_h2d_events[layer_idx % self._staging_slots] = ev
        with torch.cuda.device(self._device):
            cur = torch.cuda.current_stream(self._device)
            cur.wait_event(ev)
            gpu_buf.record_stream(cur)
        self._host_slots.pop(layer_idx, None)
        if layer_idx - 1 in self._host_slots:
            self._start_prefetch(layer_idx - 1)
        return gpu_buf

    def clear(self) -> None:
        """Drains any in-flight D2H/H2D tasks and clears active slot references
        while retaining the reusable host slab pool across consecutive passes."""
        pending: list[Future[object]] = []
        for idx, d2h_wait in enumerate(self._d2h_inflight):
            if d2h_wait is not None:
                pending.append(cast(Future[object], d2h_wait))
                self._d2h_inflight[idx] = None
        pending.extend(cast(Future[object], fut) for fut in self._h2d_prefetched.values())
        self._h2d_prefetched.clear()
        if pending:
            concurrent.futures.wait(pending)
        if self._d2h_stream is not None:
            self._d2h_stream.synchronize()
        if self._h2d_stream is not None:
            self._h2d_stream.synchronize()
        self._last_h2d_events = [None, None]
        self._host_slots.clear()

    def close(self) -> None:
        self.clear()
        self._release_host_buffers()
        self._executor.shutdown(wait=False)
        if self._copy_pool is not None:
            self._copy_pool.shutdown(wait=False)


class _OffloadedCheckpointFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: object,
        run_fn: Callable[[torch.Tensor], torch.Tensor],
        attn_fn: Callable[[torch.Tensor], torch.Tensor] | None,
        mlp_fn: Callable[[torch.Tensor, int, int], torch.Tensor] | None,
        layer_idx: int,
        pool: BoundaryOffloadPool | None,
        use_offload: bool,
        chunk_tokens: int,
        hidden_states: torch.Tensor,
        anchor: torch.Tensor | None,
    ) -> torch.Tensor:
        _ = anchor
        o_ctx = cast(_OffloadCtx, ctx)
        o_ctx.run_fn = run_fn
        o_ctx.attn_fn = attn_fn
        o_ctx.mlp_fn = mlp_fn
        o_ctx.layer_idx = layer_idx
        o_ctx.pool = pool
        o_ctx.use_offload = use_offload
        o_ctx.chunk_tokens = chunk_tokens
        o_ctx.needs_h_grad = hidden_states.requires_grad
        if use_offload:
            assert pool is not None, "offload=True requires a BoundaryOffloadPool"
            pool.offload_async(layer_idx, hidden_states)
        else:
            o_ctx.save_for_backward(hidden_states.detach())
        with torch.no_grad():
            return run_fn(hidden_states)

    @staticmethod
    def backward(
        ctx: object,
        *grad_outputs: torch.Tensor,
    ) -> tuple[None, None, None, None, None, None, None, torch.Tensor | None, None]:
        o_ctx = cast(_OffloadCtx, ctx)
        if o_ctx.use_offload:
            assert o_ctx.pool is not None, "offload=True requires a BoundaryOffloadPool"
            h_gpu = o_ctx.pool.fetch_and_prefetch_prev(o_ctx.layer_idx)
        else:
            h_gpu = o_ctx.saved_tensors[0]
        h_in = h_gpu.detach().requires_grad_(o_ctx.needs_h_grad)
        del h_gpu
        grad_out = grad_outputs[0]

        if o_ctx.attn_fn is not None and o_ctx.mlp_fn is not None:
            with torch.enable_grad():
                mid = o_ctx.attn_fn(h_in)
            mid_det = mid.detach()
            need_mid_grad = mid.requires_grad
            grad_mid = torch.empty_like(mid_det) if need_mid_grad else None
            seq_len = int(mid_det.shape[0])
            step = o_ctx.chunk_tokens
            for lo in range(0, seq_len, step):
                hi = min(lo + step, seq_len)
                c_in = mid_det[lo:hi].detach().requires_grad_(need_mid_grad)
                with torch.enable_grad():
                    c_out = o_ctx.mlp_fn(c_in, lo, hi)
                if c_out.requires_grad:
                    torch.autograd.backward(c_out, grad_out[lo:hi])
                if grad_mid is not None:
                    if c_in.grad is not None:
                        grad_mid[lo:hi].copy_(c_in.grad)
                    else:
                        grad_mid[lo:hi].zero_()
                del c_in, c_out
            del mid_det
            if need_mid_grad and grad_mid is not None:
                torch.autograd.backward(mid, grad_mid)
            del mid, grad_mid
        else:
            with torch.enable_grad():
                out = o_ctx.run_fn(h_in)
            if out.requires_grad:
                torch.autograd.backward(out, grad_out)
        grad_h = h_in.grad if o_ctx.needs_h_grad else None
        return None, None, None, None, None, None, None, grad_h, None


def offloaded_checkpoint(
    run_fn: Callable[[torch.Tensor], torch.Tensor],
    layer_idx: int,
    pool: BoundaryOffloadPool | None,
    hidden_states: torch.Tensor,
    *,
    use_offload: bool = True,
    attn_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    mlp_fn: Callable[[torch.Tensor, int, int], torch.Tensor] | None = None,
    chunk_tokens: int = DEFAULT_MOE_CHUNK_TOKENS,
) -> torch.Tensor:
    """Runs `run_fn(hidden_states)` with optional host boundary offloading and
    single-pass chunked MLP backward recomputation."""
    anchor = (
        None if hidden_states.requires_grad else hidden_states.new_empty((), requires_grad=True)
    )
    return cast(
        torch.Tensor,
        _OffloadedCheckpointFn.apply(
            run_fn,
            attn_fn,
            mlp_fn,
            layer_idx,
            pool,
            use_offload,
            chunk_tokens,
            hidden_states,
            anchor,
        ),
    )


class _RouterReplayState(Protocol):
    router_replay_action: object | None
    target_topk_idx: torch.Tensor | None


def _active_replay_indices(moe: torch.nn.Module, seq_len: int) -> torch.Tensor | None:
    router = getattr(moe, "router", None)
    rr = cast(_RouterReplayState | None, getattr(router, "router_replay", None))
    if rr is None or rr.router_replay_action is None:
        return None
    target = getattr(rr, "target_topk_idx", None)
    if not isinstance(target, torch.Tensor) or int(target.shape[0]) != seq_len:
        return None
    return target


def install_chunked_moe_mlp(
    chunks: Sequence[torch.nn.Module],
    *,
    chunk_tokens: int = DEFAULT_MOE_CHUNK_TOKENS,
    trigger_tokens: int = DEFAULT_MOE_CHUNK_TRIGGER,
) -> dict[int, tuple[int, int]]:
    """Wraps `MoELayer.forward` to slice sequence lengths exceeding
    `trigger_tokens` into `chunk_tokens` slices along dim 0 so long-context
    backward peaks stay bounded without touching normal DP packs.
    Must only be installed when `single_slot` is active (`tp_size == ep_size == 1`).
    Returns a map from `id(moe_layer)` to `(chunk_tokens, trigger_tokens)`."""
    try:
        from megatron.core.transformer.moe.moe_layer import MoELayer
    except ImportError:
        return {}

    patched: dict[int, tuple[int, int]] = {}
    for chunk in chunks:
        for module in chunk.modules():
            if not isinstance(module, MoELayer):
                continue
            cfg = getattr(module, "config", None)
            if getattr(cfg, "moe_megakernel_backend", None) is not None:
                continue
            _wrap_moe_chunked(module, chunk_tokens, trigger_tokens)
            patched[id(module)] = (chunk_tokens, trigger_tokens)
    if patched:
        _LOG.info(
            "enabled token-chunked MoE MLP on %d layer(s) (trigger>%d, chunk_tokens=%d)",
            len(patched),
            trigger_tokens,
            chunk_tokens,
        )
    return patched


def _wrap_moe_chunked(moe: torch.nn.Module, chunk_tokens: int, trigger_tokens: int) -> None:
    orig_forward = moe.forward

    def forward(
        _self: torch.nn.Module,
        hidden_states: torch.Tensor,
        intermediate_tensors: object = None,
        padding_mask: torch.Tensor | None = None,
        input_ids: torch.Tensor | None = None,
        packed_seq_params: object = None,
        replay_topk_idx: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        seq_len = int(hidden_states.shape[0])
        if (
            seq_len <= trigger_tokens
            or hidden_states.ndim != 3
            or int(hidden_states.shape[1]) != 1
            or intermediate_tensors is not None
            or padding_mask is not None
            or packed_seq_params is not None
        ):
            return cast(
                tuple[torch.Tensor, torch.Tensor | None],
                orig_forward(
                    hidden_states,
                    intermediate_tensors=intermediate_tensors,
                    padding_mask=padding_mask,
                    input_ids=input_ids,
                    packed_seq_params=packed_seq_params,
                    replay_topk_idx=replay_topk_idx,
                ),
            )

        replay_all = (
            replay_topk_idx if replay_topk_idx is not None else _active_replay_indices(moe, seq_len)
        )
        grad_enabled = torch.is_grad_enabled()

        if not grad_enabled:
            out = torch.empty_like(hidden_states)
            for lo in range(0, seq_len, chunk_tokens):
                hi = min(lo + chunk_tokens, seq_len)
                sub_ids = input_ids[:, lo:hi] if input_ids is not None else None
                sub_rep = replay_all[lo:hi] if replay_all is not None else None
                sub_out, sub_bias = cast(
                    tuple[torch.Tensor, torch.Tensor | None],
                    orig_forward(
                        hidden_states[lo:hi],
                        input_ids=sub_ids,
                        replay_topk_idx=sub_rep,
                    ),
                )
                assert sub_bias is None, "chunked MoE MLP requires bias-free MoE experts"
                out[lo:hi].copy_(sub_out)
                del sub_out
            return out, None

        parts: list[torch.Tensor] = []
        for lo in range(0, seq_len, chunk_tokens):
            hi = min(lo + chunk_tokens, seq_len)
            h_chunk = hidden_states[lo:hi]
            sub_ids = input_ids[:, lo:hi] if input_ids is not None else None
            sub_rep = replay_all[lo:hi] if replay_all is not None else None

            def run_chunk(
                h_in: torch.Tensor,
                *_anchor: torch.Tensor,
                ids_slice: torch.Tensor | None = sub_ids,
                rep_slice: torch.Tensor | None = sub_rep,
            ) -> torch.Tensor:
                res, bias = cast(
                    tuple[torch.Tensor, torch.Tensor | None],
                    orig_forward(h_in, input_ids=ids_slice, replay_topk_idx=rep_slice),
                )
                assert bias is None, "chunked MoE MLP requires bias-free MoE experts"
                return res

            if h_chunk.requires_grad:
                part = torch.utils.checkpoint.checkpoint(
                    run_chunk, h_chunk, use_reentrant=True, preserve_rng_state=False
                )
            else:
                anchor = h_chunk.new_empty((), requires_grad=True)
                part = torch.utils.checkpoint.checkpoint(
                    run_chunk, h_chunk, anchor, use_reentrant=True, preserve_rng_state=False
                )
            parts.append(part)
        return torch.cat(parts, dim=0), None

    moe.forward = types.MethodType(forward, moe)
