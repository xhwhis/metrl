"""ZeRO-2-style GPU-sharded FP32 LoRA master weights and fused GPU AdamW for
SPMD data-parallel Megatron workers.

Each DP rank holds `1 / world_size` of a model's FP32 master weights and AdamW
moments in a single 1024-byte-aligned 1-D GPU slab (`~5.25 GiB/GPU` for
`r = 32` on 256-expert Qwen4), while active BF16 LoRA slots stay replicated
across ranks during `forward_backward`. Gradients accumulate locally on GPU
across packs and across `forward_backward` RPCs with zero communication;
`optim_step` runs one `reduce_scatter_tensor(SUM)`, global FP64 norm clipping,
single-tensor GPU `torch._fused_adamw_`, and (when bound to an active slot) one
BF16 `all_gather_into_tensor` copied directly into the GPU slot.
"""

import logging
import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import cast

import torch
from metrl.engines.megatron.model import ALPHA, AdapterPair, LoadedBase, WrappedSlotModule
from metrl.engines.megatron.packs import AdamLike, prepare_grad_clip
from metrl.engines.megatron.transfer import FlatGradBuffer, Weights

_LOG = logging.getLogger(__name__)

# 256 FP32 elements = 1024 B (FP32) / 512 B (BF16), satisfying NCCL NVLink's
# 16-byte vectorization alignment across both FP32 ReduceScatter and BF16 AllGather.
_SHARD_ALIGN_ELEMS = 256
# Chunk size for GPU FP64 norm reduction (`256 MiB/rank`).
_CHUNK_ELEMS = 64 * 1024 * 1024
# Chunk size for rank-0 checkpoint gather/scatter (`16M` floats = `64 MiB/rank`,
# `256 MiB` full slab on 4 GPUs) using the same `all_gather_into_tensor` and
# `reduce_scatter_tensor` collectives already initialized by training.
_XFER_CHUNK_ELEMS = 16 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class FlatEntry:
    name: str
    a_shape: tuple[int, ...]
    a_offset: int
    a_numel: int
    b_shape: tuple[int, ...]
    b_offset: int
    b_numel: int


@dataclass(frozen=True, slots=True)
class FlatLayout:
    """Deterministic contiguous layout of one model's enabled LoRA tensors,
    padded to `shard_elems * world_size` for aligned collective sharding."""

    entries: tuple[FlatEntry, ...]
    by_name: Mapping[str, FlatEntry]
    total_elems: int
    shard_elems: int
    padded_elems: int
    world_size: int

    @classmethod
    def build(
        cls,
        enabled: Mapping[str, WrappedSlotModule],
        rank: int,
        world_size: int,
    ) -> "FlatLayout":
        entries: list[FlatEntry] = []
        by_name: dict[str, FlatEntry] = {}
        cursor = 0
        for name in sorted(enabled):
            info = enabled[name]
            a_shape = tuple(info.a_shape(rank))
            b_shape = tuple(info.b_shape(rank))
            a_n = math.prod(a_shape)
            b_n = math.prod(b_shape)
            entry = FlatEntry(
                name=name,
                a_shape=a_shape,
                a_offset=cursor,
                a_numel=a_n,
                b_shape=b_shape,
                b_offset=cursor + a_n,
                b_numel=b_n,
            )
            entries.append(entry)
            by_name[name] = entry
            cursor += a_n + b_n
        if cursor == 0:
            shard_elems = 0
        else:
            raw = (cursor + world_size - 1) // world_size
            aligned = (raw + _SHARD_ALIGN_ELEMS - 1) // _SHARD_ALIGN_ELEMS
            shard_elems = aligned * _SHARD_ALIGN_ELEMS
        return cls(
            entries=tuple(entries),
            by_name=by_name,
            total_elems=cursor,
            shard_elems=shard_elems,
            padded_elems=shard_elems * world_size,
            world_size=world_size,
        )

    def views(self, flat: torch.Tensor) -> Weights:
        result: Weights = {}
        for entry in self.entries:
            a_v = flat[entry.a_offset : entry.a_offset + entry.a_numel].view(entry.a_shape)
            b_v = flat[entry.b_offset : entry.b_offset + entry.b_numel].view(entry.b_shape)
            result[entry.name] = {"a": a_v, "b": b_v}
        return result

    def allocate_padded_gpu_grads(self, device: torch.device) -> FlatGradBuffer:
        if self.padded_elems == 0:
            flat = torch.empty(0, dtype=torch.float32, device=device)
            return FlatGradBuffer(flat=flat, views={}, pinned=False)
        flat = torch.empty(self.padded_elems, dtype=torch.float32, device=device)
        if self.total_elems < self.padded_elems:
            flat[self.total_elems :].zero_()
        return FlatGradBuffer(flat=flat, views=self.views(flat), pinned=False)

    def pack_weights_to_cpu(
        self, weights: Mapping[str, Mapping[str, torch.Tensor]]
    ) -> torch.Tensor:
        full = torch.zeros(self.padded_elems, dtype=torch.float32)
        for entry in self.entries:
            pair = weights[entry.name]
            full[entry.a_offset : entry.a_offset + entry.a_numel].copy_(
                pair["a"].detach().to(device="cpu", dtype=torch.float32).reshape(-1)
            )
            full[entry.b_offset : entry.b_offset + entry.b_numel].copy_(
                pair["b"].detach().to(device="cpu", dtype=torch.float32).reshape(-1)
            )
        return full


@dataclass(slots=True)
class ShardedOptimizerState:
    """One model's `1 / world_size` FP32 master weight and AdamW moment shards."""

    layout: FlatLayout
    master: torch.Tensor
    m: torch.Tensor | None = None
    v: torch.Tensor | None = None
    step: int = 0
    resident_gpu: bool = True

    def ensure_gpu(self, device: torch.device) -> None:
        if self.resident_gpu and self.master.device == device:
            return
        # Move into locals first so a partial OOM on `m` or `v` never leaves
        # `master` stranded on GPU with `resident_gpu == False`.
        master_gpu = self.master.to(device=device)
        m_gpu = self.m.to(device=device) if self.m is not None else None
        v_gpu = self.v.to(device=device) if self.v is not None else None
        self.master = master_gpu
        self.m = m_gpu
        self.v = v_gpu
        self.resident_gpu = True

    def offload_cpu(self) -> None:
        if not self.resident_gpu:
            return
        # Move into locals first so a host allocation failure never leaves
        # `master` on CPU while `m`/`v` remain on GPU.
        master_cpu = self.master.to(device="cpu")
        m_cpu = self.m.to(device="cpu") if self.m is not None else None
        v_cpu = self.v.to(device="cpu") if self.v is not None else None
        self.master = master_cpu
        self.m = m_cpu
        self.v = v_cpu
        self.resident_gpu = False

    def release_gpu_buffers(self) -> None:
        """Drops GPU references before scattering a replacement state so old
        and new shards never coexist in VRAM."""
        empty = torch.empty(0, dtype=torch.float32)
        self.master = empty
        self.m = None
        self.v = None
        self.resident_gpu = False


def init_sharded_weights(
    enabled: Mapping[str, WrappedSlotModule],
    rank: int,
    seed: int,
    layout: FlatLayout,
    *,
    dist_rank: int,
    device: torch.device,
) -> torch.Tensor:
    """Generates this rank's `1 / world_size` initial FP32 LoRA weight shard
    using the exact same RNG draw order (`enabled.items()`) as single-GPU
    `create_model`, so single-GPU and SPMD models start bit-identically."""
    shard_cpu = torch.zeros(layout.shard_elems, dtype=torch.float32)
    if layout.total_elems == 0:
        return shard_cpu.to(device=device)
    shard_lo = dist_rank * layout.shard_elems
    shard_hi = shard_lo + layout.shard_elems
    with torch.no_grad():
        gen = torch.Generator(device="cpu")
        gen.manual_seed(seed & ((1 << 63) - 1))
        for name, info in enabled.items():
            bound = 1.0 / math.sqrt(info.input_dims)
            a = torch.empty(info.a_shape(rank), dtype=torch.float32)
            a.uniform_(-bound, bound, generator=gen)
            entry = layout.by_name[name]
            ov_lo = max(entry.a_offset, shard_lo)
            ov_hi = min(entry.a_offset + entry.a_numel, shard_hi)
            if ov_lo < ov_hi:
                flat_a = a.reshape(-1)
                shard_cpu[ov_lo - shard_lo : ov_hi - shard_lo].copy_(
                    flat_a[ov_lo - entry.a_offset : ov_hi - entry.a_offset]
                )
    return shard_cpu.to(device=device)


def gpu_grad_norm_fp64(
    grad_shard: torch.Tensor,
    group: torch.distributed.ProcessGroup,
    world_size: int,
) -> float:
    """Computes the exact overflow-safe global L2 norm across all DP ranks by
    combining chunked FP64 GPU norms via `all_gather_into_tensor` + `math.hypot`."""
    device = grad_shard.device
    total = int(grad_shard.numel())
    if total == 0:
        local_t = torch.zeros(1, dtype=torch.float64, device=device)
    elif total <= _CHUNK_ELEMS:
        local_t = torch.linalg.vector_norm(grad_shard, dtype=torch.float64).reshape(1)
    else:
        parts = [
            torch.linalg.vector_norm(grad_shard[lo : lo + _CHUNK_ELEMS], dtype=torch.float64)
            for lo in range(0, total, _CHUNK_ELEMS)
        ]
        local_t = torch.linalg.vector_norm(torch.stack(parts), dtype=torch.float64).reshape(1)
    gathered = torch.empty(world_size, dtype=torch.float64, device=device)
    torch.distributed.all_gather_into_tensor(gathered, local_t, group=group)
    vals: list[float] = gathered.to(device="cpu").tolist()
    if any(math.isnan(v) for v in vals):
        return math.nan
    return math.hypot(*vals)


def gather_bf16_weights(
    state: ShardedOptimizerState,
    dtype: torch.dtype,
    device: torch.device,
    group: torch.distributed.ProcessGroup,
) -> torch.Tensor:
    """AllGathers the sharded FP32 master weights as one flat `dtype` GPU buffer."""
    layout = state.layout
    if layout.padded_elems == 0:
        return torch.empty(0, dtype=dtype, device=device)
    shard_bf16 = state.master.to(device=device, dtype=dtype).contiguous()
    full_bf16 = torch.empty(layout.padded_elems, dtype=dtype, device=device)
    torch.distributed.all_gather_into_tensor(full_bf16, shard_bf16, group=group)
    return full_bf16


def sharded_adamw_step(
    state: ShardedOptimizerState,
    gpu_grads_holder: list[torch.Tensor | None],
    params: AdamLike,
    base_dtype: torch.dtype,
    device: torch.device,
    group: torch.distributed.ProcessGroup,
    *,
    gather_bf16: bool = True,
) -> tuple[bool, torch.Tensor | None]:
    """Reduces summed FP32 gradients across DP ranks, releases the caller's
    full unsharded gradient slab immediately after `reduce_scatter_tensor`
    (before allocating step-1 moments or gathering BF16 weights), applies
    global L2 norm clipping and single-tensor GPU `torch._fused_adamw_`, and
    (when `gather_bf16` is true) AllGathers updated BF16 weights. Returns
    `(False, None)` when a non-finite gradient norm causes all ranks to skip
    the step together."""
    layout = state.layout
    if layout.total_elems == 0:
        gpu_grads_holder[0] = None
        state.step += 1
        return True, None

    grad_full = gpu_grads_holder[0]
    assert grad_full is not None, "sharded_adamw_step requires a padded gradient slab"
    state.ensure_gpu(device)
    with torch.no_grad():
        grad_shard = torch.empty(layout.shard_elems, dtype=torch.float32, device=device)
        torch.distributed.reduce_scatter_tensor(
            grad_shard,
            grad_full,
            op=torch.distributed.ReduceOp.SUM,
            group=group,
        )
        # Drop the full `world_size * shard_elems` slab immediately so it does
        # not overlap step-1 `m`/`v` allocation or `gather_bf16_weights`.
        gpu_grads_holder[0] = None
        del grad_full

        grad_norm: float | None = None
        if params.grad_clip_norm > 0.0:
            grad_norm = gpu_grad_norm_fp64(grad_shard, group, layout.world_size)
            if not math.isfinite(grad_norm):
                _LOG.warning("skipping optim_step due to non-finite gradient norm: %s", grad_norm)
                return False, None

        if state.m is None or state.v is None:
            state.m = torch.zeros_like(state.master)
            state.v = torch.zeros_like(state.master)

        grad_scale, found_inf = prepare_grad_clip(
            grad_shard, grad_norm, params.grad_clip_norm, device
        )

        next_step = state.step + 1
        step_tensor = torch.tensor(float(next_step), dtype=torch.float32, device=device)
        empty_max: list[torch.Tensor] = []
        torch._fused_adamw_(
            [state.master],
            [grad_shard],
            [state.m],
            [state.v],
            empty_max,
            [step_tensor],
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
        state.step = next_step
        del grad_shard
        bf16_full = gather_bf16_weights(state, base_dtype, device, group) if gather_bf16 else None
    return True, bf16_full


def sync_bf16_flat_to_slot(
    base: LoadedBase,
    enabled: Mapping[str, WrappedSlotModule],
    bf16_full: torch.Tensor,
    layout: FlatLayout,
    rank: int,
    slot: int,
    *,
    full_clear: bool,
) -> None:
    """Copies gathered GPU BF16 LoRA weights directly into `MultiLoRA` slot
    `slot` with zero host round-trip."""
    views = layout.views(bf16_full)
    with torch.no_grad():
        if not full_clear:
            for name, info in enabled.items():
                adapter = cast(AdapterPair, info.module.adapters[slot])
                pair = views[name]
                cast(torch.Tensor, adapter.linear_in.weight)[..., :rank, :].copy_(pair["a"])
                cast(torch.Tensor, adapter.linear_out.weight)[..., :, :rank].copy_(pair["b"])
            return

        for name, info in base.wrappers.items():
            wrapper = info.module
            adapter = cast(AdapterPair, wrapper.adapters[slot])
            in_w = cast(torch.Tensor, adapter.linear_in.weight)
            out_w = cast(torch.Tensor, adapter.linear_out.weight)
            in_w.requires_grad_(False)
            out_w.requires_grad_(False)
            in_w.grad = None
            out_w.grad = None
            pair = views.get(name)
            if pair is None:
                in_w.zero_()
                out_w.zero_()
                wrapper.rank_values[slot] = float(wrapper.max_rank)
                wrapper.alpha_values[slot] = 0.0
                continue
            in_w.zero_()
            out_w.zero_()
            in_w[..., :rank, :].copy_(pair["a"])
            out_w[..., :, :rank].copy_(pair["b"])
            wrapper.rank_values[slot] = float(rank)
            wrapper.alpha_values[slot] = ALPHA


def _ensure_cuda_headroom(device: torch.device, needed_bytes: int) -> None:
    if device.type != "cuda" or needed_bytes <= 0:
        return
    free_driver, _ = torch.cuda.mem_get_info(device)
    if int(free_driver) < needed_bytes:
        with torch.cuda.device(device):
            torch.cuda.empty_cache()


def gather_shard_to_cpu(
    shard: torch.Tensor,
    layout: FlatLayout,
    dtype: torch.dtype,
    group: torch.distributed.ProcessGroup,
    *,
    rank: int,
    device: torch.device,
) -> torch.Tensor | None:
    """Chunk-gathers a sharded tensor from every DP rank onto rank 0 host RAM
    via `all_gather_into_tensor` (avoiding lazy NCCL P2P channel allocation)
    with bounded transient GPU scratch."""
    if layout.total_elems == 0:
        return torch.empty(0, dtype=dtype) if rank == 0 else None
    full_cpu = torch.empty(layout.padded_elems, dtype=dtype) if rank == 0 else None
    chunk = min(layout.shard_elems, _XFER_CHUNK_ELEMS)
    _ensure_cuda_headroom(device, 2 * layout.world_size * chunk * dtype.itemsize)
    with torch.no_grad():
        for lo in range(0, layout.shard_elems, chunk):
            hi = min(lo + chunk, layout.shard_elems)
            size = hi - lo
            send = shard[lo:hi].to(device=device, dtype=dtype).contiguous()
            full_gpu = torch.empty(layout.world_size * size, dtype=dtype, device=device)
            torch.distributed.all_gather_into_tensor(full_gpu, send, group=group)
            if rank == 0:
                assert full_cpu is not None, "rank 0 allocates destination slab"
                for r in range(layout.world_size):
                    dst_lo = r * layout.shard_elems + lo
                    full_cpu[dst_lo : dst_lo + size].copy_(
                        full_gpu[r * size : (r + 1) * size].to(device="cpu")
                    )
            del send, full_gpu
    if rank != 0:
        return None
    assert full_cpu is not None, "rank 0 produced gathered slab"
    return full_cpu[: layout.total_elems]


def scatter_fp32_from_cpu(
    full_cpu: torch.Tensor | None,
    layout: FlatLayout,
    group: torch.distributed.ProcessGroup,
    *,
    rank: int,
    device: torch.device,
) -> torch.Tensor:
    """Chunk-scatters a padded rank-0 CPU FP32 slab into each DP rank's GPU
    shard via `reduce_scatter_tensor(SUM)` (reusing the training collective,
    never allocating lazy NCCL P2P channels)."""
    out = torch.empty(layout.shard_elems, dtype=torch.float32, device=device)
    if layout.shard_elems == 0:
        return out
    chunk = min(layout.shard_elems, _XFER_CHUNK_ELEMS)
    _ensure_cuda_headroom(device, 2 * layout.world_size * chunk * 4)
    with torch.no_grad():
        for lo in range(0, layout.shard_elems, chunk):
            hi = min(lo + chunk, layout.shard_elems)
            size = hi - lo
            if rank == 0:
                assert full_cpu is not None, "rank 0 supplies source slab for scatter"
                full_gpu = torch.empty(layout.world_size * size, dtype=torch.float32, device=device)
                for r in range(layout.world_size):
                    full_gpu[r * size : (r + 1) * size].copy_(
                        full_cpu[r * layout.shard_elems + lo : r * layout.shard_elems + hi],
                        non_blocking=False,
                    )
            else:
                full_gpu = torch.zeros(layout.world_size * size, dtype=torch.float32, device=device)
            recv = torch.empty(size, dtype=torch.float32, device=device)
            torch.distributed.reduce_scatter_tensor(
                recv,
                full_gpu,
                op=torch.distributed.ReduceOp.SUM,
                group=group,
            )
            out[lo:hi].copy_(recv)
            del full_gpu, recv
    return out
