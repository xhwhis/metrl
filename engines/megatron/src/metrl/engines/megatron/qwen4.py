"""Qwen4-MoE (`qwen4_moe`) config/bridge aliases and host-RAM PLE offload for
Megatron-Bridge 0.8.

`transformers` 5.23 and `megatron-bridge` 0.8 ship the full `Qwen4ExpBridge` /
`Qwen4ExpVLModel` implementation under `model_type="qwen4_exp"`, while released
`Qwen/Qwen4-35B-A3B` checkpoints use `model_type="qwen4_moe"` and omit the
redundant `seed` field from `text_config`. Registering thin aliases here lets
`AutoBridge.from_hf_pretrained` load `qwen4_moe` directly without touching
installed packages, and stays a no-op once upstream registers `qwen4_moe`.
"""

import concurrent.futures
import contextlib
import gc
import logging
import math
import mmap
import os
import socket
import types
import warnings
from collections.abc import Callable, Generator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, Protocol, Self, cast

import torch
import torch.distributed
import torch.nn.functional as F
from metrl.kl0.qsa import kl0_mix_streams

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
    `model_config` is a `Qwen4ExpModelConfig`. That config rejects Megatron
    Core's built-in `recompute_granularity`, so Metrl checkpoints each layer
    after wrapping instead (`install_adaptive_recompute`)."""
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

    Keeping the frozen hashed n-gram lookup table in host RAM frees ~38 GiB of
    VRAM on a single GPU while adding under a millisecond per step for
    `F.embedding` gathers. The decoder layers are checkpointed by
    `install_adaptive_recompute` instead of Megatron Core's built-in recompute.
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


def share_frozen_ple_across_local_ranks(
    chunks: Sequence[torch.nn.Module],
    group: torch.distributed.ProcessGroup | None,
    *,
    rank: int,
    world_size: int,
) -> int:
    """Deduplicates host-RAM `_CpuNGramEmbedding` tables across SPMD ranks on
    the same host via Linux `memfd_create` + `MAP_SHARED`, saving
    `(local_world_size - 1) * 38 GiB` of host RAM on Qwen4 without relying on
    `/dev/shm` mount size limits or leaving files behind on crash."""
    if world_size <= 1 or group is None:
        return 0
    group_size = group.size()
    if group_size <= 1:
        return 0
    group_rank = torch.distributed.get_rank(group)
    memfd_create = getattr(os, "memfd_create", None)
    if not callable(memfd_create):
        return 0

    tables: list[_CpuNGramEmbedding] = [
        module
        for chunk in chunks
        for module in chunk.modules()
        if isinstance(module, _CpuNGramEmbedding) and module.weight.device.type == "cpu"
    ]
    if not tables:
        return 0

    boot_id = ""
    with contextlib.suppress(OSError):
        boot_id = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    pid_ns = ""
    with contextlib.suppress(OSError):
        pid_ns = str(Path("/proc/self/ns/pid").readlink())
    my_key = (socket.gethostname(), boot_id, pid_ns)
    host_keys: list[tuple[str, str, str] | None] = [None] * group_size
    torch.distributed.all_gather_object(host_keys, my_key, group=group)
    counts: dict[tuple[str, str, str], int] = {}
    for key in host_keys:
        if key is not None:
            counts[key] = counts.get(key, 0) + 1
    if max(counts.values(), default=0) <= 1:
        return 0
    same_host_ranks = [r for r, k in enumerate(host_keys) if k == my_key]
    can_share_locally = len(same_host_ranks) > 1
    local_leader = same_host_ranks[0]

    shared_count = 0
    for idx, table in enumerate(tables):
        weight = table.weight.detach().contiguous()
        nbytes = int(weight.numel()) * int(weight.element_size())
        shape = tuple(weight.shape)
        dtype = weight.dtype
        leader_fd: int | None = None
        leader_mm: mmap.mmap | None = None
        meta_local: tuple[int, int, int, int, int] | None = None
        if can_share_locally and group_rank == local_leader:
            mm: mmap.mmap | None = None
            shared_t: torch.Tensor | None = None
            try:
                leader_fd = int(cast(int, memfd_create(f"metrl-ple-{idx}")))
                os.ftruncate(leader_fd, nbytes)
                st = os.fstat(leader_fd)
                mm = mmap.mmap(leader_fd, nbytes, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
                shared_t = torch.frombuffer(mm, dtype=torch.uint8).view(dtype).view(shape)
                shared_t.copy_(weight)
                table.weight = torch.nn.Parameter(shared_t, requires_grad=False)
                table._shared_mmap = mm
                leader_mm = mm
                meta_local = (os.getpid(), leader_fd, st.st_dev, st.st_ino, st.st_size)
            except OSError as exc:
                _LOG.warning("skipping shared PLE memfd on leader rank %d: %s", group_rank, exc)
                shared_t = None
                if mm is not None:
                    with contextlib.suppress(OSError, BufferError):
                        mm.close()
                if leader_fd is not None:
                    with contextlib.suppress(OSError):
                        os.close(leader_fd)
                    leader_fd = None

        del weight
        gc.collect()
        all_meta: list[tuple[int, int, int, int, int] | None] = [None] * group_size
        torch.distributed.all_gather_object(all_meta, meta_local, group=group)
        leader_info = all_meta[local_leader] if can_share_locally else None
        if can_share_locally and group_rank != local_leader and leader_info is not None:
            leader_pid, remote_fd, exp_dev, exp_ino, exp_size = leader_info
            peer_fd: int | None = None
            peer_mm: mmap.mmap | None = None
            peer_t: torch.Tensor | None = None
            try:
                peer_fd = os.open(f"/proc/{leader_pid}/fd/{remote_fd}", os.O_RDONLY)
                peer_st = os.fstat(peer_fd)
                if (peer_st.st_dev, peer_st.st_ino, peer_st.st_size) != (
                    exp_dev,
                    exp_ino,
                    exp_size,
                ):
                    raise OSError("shared PLE memfd stat mismatch across peers")
                peer_mm = mmap.mmap(peer_fd, nbytes, mmap.MAP_SHARED, mmap.PROT_READ)
                with warnings.catch_warnings():
                    warnings.filterwarnings(
                        "ignore",
                        message="The given buffer is not writable",
                        category=UserWarning,
                    )
                    peer_t = torch.frombuffer(peer_mm, dtype=torch.uint8).view(dtype).view(shape)
                table.weight = torch.nn.Parameter(peer_t, requires_grad=False)
                table._shared_mmap = peer_mm
                shared_count += 1
            except OSError as exc:
                _LOG.warning(
                    "rank %d failed to attach shared PLE memfd from pid %d: %s",
                    group_rank,
                    leader_pid,
                    exc,
                )
                peer_t = None
                if peer_mm is not None:
                    with contextlib.suppress(OSError, BufferError):
                        peer_mm.close()
            finally:
                if peer_fd is not None:
                    with contextlib.suppress(OSError):
                        os.close(peer_fd)
        elif can_share_locally and group_rank == local_leader and leader_mm is not None:
            shared_count += 1

        gc.collect()
        torch.distributed.barrier(group=group)
        if leader_fd is not None:
            with contextlib.suppress(OSError):
                os.close(leader_fd)

    if shared_count and group_rank == local_leader:
        total_gib = sum(t.weight.numel() * t.weight.element_size() for t in tables) / (1 << 30)
        _LOG.info(
            "shared %d frozen PLE table(s) (%.2f GiB) across %d local rank(s) via memfd",
            shared_count,
            total_gib,
            len(same_host_ranks),
        )
    return shared_count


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
        self._pending_prefetch: Future[tuple[torch.Tensor, torch.cuda.Event | None]] | None = None
        self._shared_mmap: mmap.mmap | None = None

    def _apply(
        self,
        fn: Callable[[torch.Tensor], torch.Tensor],
        recurse: bool = True,
    ) -> Self:
        # Keep the frozen 38 GiB table pinned to host RAM when Megatron's
        # distributed setup calls `model.cuda()` or `Float16Module` casts.
        return self

    def forward(self, ngram_ids: torch.Tensor) -> torch.Tensor:
        fut = self._pending_prefetch
        self._pending_prefetch = None
        if fut is not None:
            out_gpu, ev = fut.result()
            if (
                tuple(out_gpu.shape[:3]) == tuple(ngram_ids.shape)
                and out_gpu.device == ngram_ids.device
            ):
                if ev is not None:
                    cur = torch.cuda.current_stream(out_gpu.device)
                    cur.wait_event(ev)
                    out_gpu.record_stream(cur)
                return out_gpu
        with torch.no_grad():
            cpu_ids = ngram_ids.to(device="cpu", dtype=torch.long)
            return F.embedding(cpu_ids, self.weight).to(device=ngram_ids.device)


@dataclass(slots=True)
class _PleEntry:
    table: _CpuNGramEmbedding
    layer_multipliers: torch.Tensor
    head_vocab_sizes: torch.Tensor
    head_offsets: torch.Tensor
    eos_token_id: int
    ngram_size: int
    heads_per_ngram: int
    head_dim: int
    pinned_buf: torch.Tensor | None = None
    pinned_event: torch.cuda.Event | None = None
    allow_pin: bool = True


def _ngram_segment_positions_cpu(
    token_ids: torch.Tensor,
    eos_token_id: int,
    cu_seqlens: torch.Tensor | None,
) -> torch.Tensor:
    batch_size = int(token_ids.shape[0])
    seq_len = int(token_ids.shape[1])
    positions = torch.arange(seq_len, dtype=torch.long)
    eos_positions = torch.where(token_ids == eos_token_id, positions, -1)
    previous_eos_inclusive = torch.cummax(eos_positions, dim=1).values
    previous_eos = torch.cat(
        [eos_positions.new_full((batch_size, 1), -1), previous_eos_inclusive[:, :-1]],
        dim=1,
    )
    segment_start = previous_eos + 1
    if cu_seqlens is not None:
        assert batch_size == 1, "packed sequences (THD) require a single flattened batch row"
        starts = cu_seqlens.to(dtype=torch.long)[:-1]
        doc_index = torch.searchsorted(starts, positions, right=True) - 1
        doc_start = starts[doc_index.clamp_min(0)].unsqueeze(0)
        segment_start = torch.maximum(segment_start, doc_start)
    return positions.unsqueeze(0) - segment_start


def _shift_tokens_in_segment_cpu(
    token_ids: torch.Tensor,
    position_in_segment: torch.Tensor,
    shift: int,
    eos_token_id: int,
) -> torch.Tensor:
    if shift == 0:
        return token_ids
    seq_len = int(token_ids.shape[1])
    positions = torch.arange(seq_len, dtype=torch.long)
    source = (positions - shift).clamp_min(0)
    shifted = token_ids.gather(1, source.unsqueeze(0).expand_as(token_ids))
    valid = position_in_segment >= shift
    return torch.where(valid, shifted, token_ids.new_full((), eos_token_id))


def _compute_ngram_ids_cpu(
    token_ids: torch.Tensor,
    cu_seqlens: torch.Tensor | None,
    entry: _PleEntry,
) -> torch.Tensor:
    ids = token_ids.to(dtype=torch.long)
    pos_in_seg = _ngram_segment_positions_cpu(ids, entry.eos_token_id, cu_seqlens)
    shifted = [
        _shift_tokens_in_segment_cpu(ids, pos_in_seg, shift, entry.eos_token_id)
        for shift in range(entry.ngram_size)
    ]
    blocks: list[torch.Tensor] = []
    for ngram in range(2, entry.ngram_size + 1):
        start_idx = (ngram - 2) * entry.heads_per_ngram
        end_idx = start_idx + entry.heads_per_ngram
        mixed_ids = shifted[0] * entry.layer_multipliers[0]
        for position in range(1, ngram):
            mixed_ids = torch.bitwise_xor(
                mixed_ids, shifted[position] * entry.layer_multipliers[position]
            )
        head_vocab_sizes = entry.head_vocab_sizes[start_idx:end_idx]
        head_offsets = entry.head_offsets[start_idx:end_idx]
        ngram_ids = torch.remainder(mixed_ids.unsqueeze(-1), head_vocab_sizes.view(1, 1, -1))
        blocks.append(ngram_ids + head_offsets.view(1, 1, -1))
    return torch.cat(blocks, dim=-1)


class PlePrefetcher:
    """Asynchronously computes host-RAM PLE n-gram gathers and streams them to
    GPU on a dedicated CUDA stream while Embedding + Layer 0 execute."""

    def __init__(self, entries: list[_PleEntry], device: torch.device) -> None:
        self._entries = entries
        self._device = device
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="metrl-ple")
        self._stream: torch.cuda.Stream | None = (
            torch.cuda.Stream(device=device) if device.type == "cuda" else None
        )

    def _run_entry(
        self,
        entry: _PleEntry,
        tokens_cpu: torch.Tensor,
        cu_seqlens_cpu: torch.Tensor | None,
        cp_slice: tuple[int, int] | None = None,
    ) -> tuple[torch.Tensor, torch.cuda.Event | None]:
        with torch.no_grad():
            ngram_ids = _compute_ngram_ids_cpu(tokens_cpu, cu_seqlens_cpu, entry)
            if cp_slice is not None:
                ngram_ids = ngram_ids[:, cp_slice[0] : cp_slice[1]].contiguous()
            rows = int(ngram_ids.numel())
            needed = rows * entry.head_dim
            if entry.pinned_event is not None:
                entry.pinned_event.synchronize()
                entry.pinned_event = None
            pinned_buf = entry.pinned_buf
            if pinned_buf is None or int(pinned_buf.numel()) < needed:
                pin = self._device.type == "cuda" and entry.allow_pin
                if pin:
                    try:
                        with torch.cuda.device(self._device):
                            pinned_buf = torch.empty(
                                needed, dtype=entry.table.weight.dtype, pin_memory=True
                            )
                    except RuntimeError:
                        entry.allow_pin = False
                        pinned_buf = torch.empty(needed, dtype=entry.table.weight.dtype)
                else:
                    pinned_buf = torch.empty(needed, dtype=entry.table.weight.dtype)
                entry.pinned_buf = pinned_buf
            dst_flat = pinned_buf[:needed].view(rows, entry.head_dim)
            torch.index_select(entry.table.weight, 0, ngram_ids.reshape(-1), out=dst_flat)
            pinned_view = dst_flat.view(*ngram_ids.shape, entry.head_dim)
            if self._device.type == "cuda" and self._stream is not None:
                with torch.cuda.device(self._device), torch.cuda.stream(self._stream):
                    out_gpu = torch.empty(
                        pinned_view.shape, dtype=pinned_view.dtype, device=self._device
                    )
                    out_gpu.copy_(pinned_view, non_blocking=entry.allow_pin)
                    ev = torch.cuda.Event()
                    ev.record(self._stream)
                entry.pinned_event = ev
                return out_gpu, ev
            return pinned_view.clone(), None

    @contextlib.contextmanager
    def prefetch(
        self,
        tokens_cpu: torch.Tensor,
        cu_seqlens_cpu: torch.Tensor | None = None,
        *,
        cp_slice: tuple[int, int] | None = None,
    ) -> Generator[None, None, None]:
        try:
            for entry in self._entries:
                entry.table._pending_prefetch = self._executor.submit(
                    self._run_entry, entry, tokens_cpu, cu_seqlens_cpu, cp_slice
                )
            yield
        finally:
            for entry in self._entries:
                fut = entry.table._pending_prefetch
                entry.table._pending_prefetch = None
                if fut is not None:
                    concurrent.futures.wait((fut,))


def _verify_ple_entry_parity(module: object, entry: _PleEntry, device: torch.device) -> bool:
    """Verifies `_compute_ngram_ids_cpu` against upstream
    `NGramEmbedding.compute_ngram_ids` on both unpacked and packed THD samples
    so upstream hash or segment-boundary changes never cause silent drift."""
    compute_ngram_ids = getattr(module, "compute_ngram_ids", None)
    if not callable(compute_ngram_ids):
        _LOG.warning("skipping async PLE prefetch: NGramEmbedding lacks compute_ngram_ids")
        return False
    eos = entry.eos_token_id
    probes: tuple[tuple[torch.Tensor, torch.Tensor | None], ...] = (
        (
            torch.tensor([[1, 2, eos, 3, 4, 5], [eos, 6, 7, 8, eos, 9]], dtype=torch.long),
            None,
        ),
        (
            torch.tensor([[1, 2, 3, eos, 4, 5, 6, 7]], dtype=torch.long),
            torch.tensor([0, 3, 5, 8], dtype=torch.int32),
        ),
    )
    try:
        ctx = torch.cuda.device(device) if device.type == "cuda" else contextlib.nullcontext()
        with torch.no_grad(), ctx:
            for tokens_cpu, cu_cpu in probes:
                expected = _compute_ngram_ids_cpu(tokens_cpu, cu_cpu, entry)
                ref = cast(
                    torch.Tensor,
                    compute_ngram_ids(
                        tokens_cpu.to(device=device),
                        cu_cpu.to(device=device) if cu_cpu is not None else None,
                    ),
                ).to(device="cpu")
                if not torch.equal(expected, ref):
                    _LOG.warning(
                        "disabling async PLE prefetch: host n-gram ids diverged from upstream"
                    )
                    return False
    except Exception:
        _LOG.warning(
            "disabling async PLE prefetch: startup parity probe failed",
            exc_info=True,
        )
        return False
    return True


def install_ple_prefetcher(
    chunks: Sequence[torch.nn.Module],
    device: torch.device,
) -> PlePrefetcher | None:
    """Creates a `PlePrefetcher` for any host-offloaded `_CpuNGramEmbedding`
    tables after HF weights and hash buffers have been loaded."""
    try:
        from megatron.bridge.models.qwen.modeling_qwen4_exp.per_layer_embedding import (
            NGramEmbedding,
        )
    except ImportError:
        return None

    entries: list[_PleEntry] = []
    for chunk in chunks:
        for module in chunk.modules():
            if not isinstance(module, NGramEmbedding) or bool(getattr(module, "ep_sharded", False)):
                continue
            table = getattr(module, "ngram_embedding", None)
            if not isinstance(table, _CpuNGramEmbedding):
                continue
            eos_token_id = getattr(module, "eos_token_id", None)
            ngram_size = getattr(module, "ngram_size", None)
            heads_per_ngram = getattr(module, "heads_per_ngram", None)
            head_dim = getattr(module, "head_dim", None)
            if (
                not isinstance(eos_token_id, int)
                or not isinstance(ngram_size, int)
                or not isinstance(heads_per_ngram, int)
                or not isinstance(head_dim, int)
            ):
                _LOG.warning(
                    "skipping async PLE prefetch: unsupported NGramEmbedding metadata "
                    "(eos_token_id=%r, ngram_size=%r, heads_per_ngram=%r, head_dim=%r)",
                    eos_token_id,
                    ngram_size,
                    heads_per_ngram,
                    head_dim,
                )
                continue
            entry = _PleEntry(
                table=table,
                layer_multipliers=cast(torch.Tensor, module.layer_multipliers)
                .detach()
                .to(device="cpu", dtype=torch.long)
                .contiguous(),
                head_vocab_sizes=cast(torch.Tensor, module.ngram_heads_vocab_sizes)
                .detach()
                .to(device="cpu", dtype=torch.long)
                .contiguous(),
                head_offsets=cast(torch.Tensor, module.ngram_heads_offsets)
                .detach()
                .to(device="cpu", dtype=torch.long)
                .contiguous(),
                eos_token_id=eos_token_id,
                ngram_size=ngram_size,
                heads_per_ngram=heads_per_ngram,
                head_dim=head_dim,
            )
            if not _verify_ple_entry_parity(module, entry, device):
                continue
            entries.append(entry)
    if not entries:
        return None
    _LOG.info("enabled async host PLE prefetch for %d n-gram table(s)", len(entries))
    return PlePrefetcher(entries, device)


def _bridge_registered(architecture: str) -> bool:
    from megatron.bridge.models.conversion.model_bridge import get_model_bridge

    try:
        get_model_bridge(architecture)
    except NotImplementedError:
        return False
    return True


_QWEN4_CHUNK_TOKENS = 32768
_QWEN4_NO_GRAD_CHUNK_TRIGGER = 65536


class _PleConfigLike(Protocol):
    sequence_parallel: bool


class _TpGroupLike(Protocol):
    def size(self) -> int: ...


class _PleConv1dLike(Protocol):
    weight: torch.Tensor


class _PleNormLike(Protocol):
    weight: torch.Tensor


class _PleModuleLike(Protocol):
    config: _PleConfigLike
    tp_group: _TpGroupLike
    halo: int
    conv_kernel_size: int
    conv_dilation: int
    conv1d: _PleConv1dLike
    n: int
    hidden_size: int
    norm_eps: float
    _ngram_ids: torch.Tensor | None
    ple_embedding: Callable[[torch.Tensor], torch.Tensor]
    key_proj: Callable[[torch.Tensor], torch.Tensor]
    value_proj: Callable[[torch.Tensor], torch.Tensor]
    norm_key: _PleNormLike
    norm_query: _PleNormLike
    norm_conv: _PleNormLike
    _causal_dilated_conv: Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
    forward: Callable[[torch.Tensor], torch.Tensor]

    def _local_positions(self, s_local: int) -> torch.Tensor: ...


class _GatedResidualLike(Protocol):
    _mix: Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor | None]]
    _inject: Callable[
        [torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, int], torch.Tensor
    ]


class _GatedResidualMathModule(Protocol):
    _mix_reference: Callable[[torch.Tensor, torch.Tensor, int], torch.Tensor]
    _mix_eager: Callable[[torch.Tensor, torch.Tensor, int], torch.Tensor]


class _AttnOutputGateLike(Protocol):
    _apply_output_gate: Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


class _Qwen4LayerLike(Protocol):
    per_layer_embedding: torch.nn.Module | None
    _forward_attention: Callable[..., tuple[torch.Tensor, torch.Tensor | None]]


class _ChunkedOpMarker(Protocol):
    _metrl_qwen4_chunked: bool


@dataclass(slots=True)
class Qwen4ChunkedOps:
    """Per-base controller for long-context chunked Qwen4 PLE/HC ops.

    In-place residual/stream updates are only enabled inside `inplace_no_grad()`
    (pure `forward_pack`). Activation-checkpointed passes run under
    `torch.no_grad()` outside `inplace_no_grad()` and therefore stay out-of-place
    so saved layer inputs and async D2H offload buffers are never mutated.
    """

    patched: int = 0
    allow_inplace: bool = False

    @contextlib.contextmanager
    def inplace_no_grad(self) -> Generator[None, None, None]:
        prev = self.allow_inplace
        self.allow_inplace = True
        try:
            yield
        finally:
            self.allow_inplace = prev


def _ple_conv_window(
    x_win: torch.Tensor,
    positions_chunk: torch.Tensor,
    weight: torch.Tensor,
    *,
    halo: int,
    kernel_size: int,
    dilation: int,
) -> torch.Tensor:
    c_len = int(positions_chunk.shape[0])
    acc = x_win.new_zeros((c_len, int(x_win.shape[1]), int(x_win.shape[2])), dtype=torch.float32)
    for tap in range(kernel_size):
        offset = (kernel_size - 1 - tap) * dilation
        src = x_win[halo - offset : halo - offset + c_len]
        valid = (positions_chunk >= offset).unsqueeze(-1)
        acc = acc + torch.where(valid, src.float(), 0.0) * weight[:, tap].float()
    return acc.to(x_win.dtype)


def install_chunked_qwen4_ops(
    chunks: Sequence[torch.nn.Module],
    *,
    kl0: bool = False,
    cp_active: Callable[[], bool] | None = None,
    chunk_tokens: int = _QWEN4_CHUNK_TOKENS,
    no_grad_trigger: int = _QWEN4_NO_GRAD_CHUNK_TRIGGER,
) -> Qwen4ChunkedOps:
    """Bounds peak activation memory of Qwen4 PLE dilated conv1d and no-grad
    long-context PLE / GatedResidual passes by slicing along the sequence axis
    while preserving bit-exact FP32/BF16 arithmetic.

    Skips chunked PLE whenever `cp_active()` is True so dynamic Context
    Parallelism's cross-rank halo exchange stays intact, and only mutates
    residual/hidden tensors in-place when `Qwen4ChunkedOps.inplace_no_grad()` is
    entered."""
    controller = Qwen4ChunkedOps()
    try:
        from megatron.bridge.models.qwen import modeling_qwen4_exp
    except ModuleNotFoundError:
        return controller
    _ = modeling_qwen4_exp
    from megatron.bridge.models.qwen.modeling_qwen4_exp import gated_residual_math
    from megatron.bridge.models.qwen.modeling_qwen4_exp.gated_residual import (
        GatedResidualHyperConnection,
        gated_residual_group_rmsnorm,
    )
    from megatron.bridge.models.qwen.modeling_qwen4_exp.model import Qwen4ExpTransformerLayer
    from megatron.bridge.models.qwen.modeling_qwen4_exp.per_layer_embedding import (
        PerLayerEmbedding,
    )
    from megatron.core.transformer.attention import Attention

    if kl0:
        # Avoid batch_invariant_ops non-last-dim `mean(-2)` transpose/scalar launch
        # while keeping a fixed FP32 stream sum matching SGLang KL0 bit for bit.
        math_mod = cast(_GatedResidualMathModule, gated_residual_math)
        math_mod._mix_reference = kl0_mix_streams
        math_mod._mix_eager = cast(
            Callable[[torch.Tensor, torch.Tensor, int], torch.Tensor],
            torch.compiler.disable(kl0_mix_streams),
        )

    def _is_cp() -> bool:
        return cp_active is not None and cp_active()

    def _run_chunked_ple(
        ple: _PleModuleLike,
        hidden_states: torch.Tensor,
        *,
        add_residual: bool,
        inplace: bool,
    ) -> torch.Tensor:
        if ple._ngram_ids is None:
            raise RuntimeError("PerLayerEmbedding.prepare() must be called before forward().")
        s_local, batch_size, hc_hidden_size = (
            int(hidden_states.shape[0]),
            int(hidden_states.shape[1]),
            int(hidden_states.shape[2]),
        )
        n, width = ple.n, ple.hidden_size
        dtype = hidden_states.dtype
        inv_sqrt_c = math.sqrt(width)
        embeddings = ple.ple_embedding(ple._ngram_ids).to(dtype)
        positions = ple._local_positions(s_local)
        weight = ple.conv1d.weight.squeeze(1).to(dtype)
        halo = ple.halo
        kernel_size = ple.conv_kernel_size
        dilation = ple.conv_dilation

        out = hidden_states if inplace else torch.empty_like(hidden_states)
        prev_normed = (
            hidden_states.new_zeros((halo, batch_size, hc_hidden_size)) if halo > 0 else None
        )
        for lo in range(0, s_local, chunk_tokens):
            hi = min(lo + chunk_tokens, s_local)
            c_len = hi - lo
            emb_c = embeddings[lo:hi]
            hs_c = hidden_states[lo:hi]
            key = gated_residual_group_rmsnorm(
                ple.key_proj(emb_c), ple.norm_key.weight, n, ple.norm_eps
            )
            value = ple.value_proj(emb_c)
            query = gated_residual_group_rmsnorm(hs_c, ple.norm_query.weight, n, ple.norm_eps)
            gate = (
                key.view(c_len, batch_size, n, width) * query.view(c_len, batch_size, n, width)
            ).sum(dim=-1, keepdim=True) / inv_sqrt_c
            gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
            gated_value = (
                (torch.sigmoid(gate) * value.unsqueeze(-2))
                .to(dtype)
                .view(c_len, batch_size, hc_hidden_size)
            )
            gated_normed = gated_residual_group_rmsnorm(
                gated_value, ple.norm_conv.weight, n, ple.norm_eps
            )
            x_win = (
                torch.cat([prev_normed, gated_normed], dim=0)
                if prev_normed is not None
                else gated_normed
            )
            conv_out = _ple_conv_window(
                x_win,
                positions[lo:hi],
                weight,
                halo=halo,
                kernel_size=kernel_size,
                dilation=dilation,
            )
            update = gated_value + F.silu(conv_out)
            if inplace:
                out[lo:hi].add_(update)
            elif add_residual:
                out[lo:hi].copy_(hs_c + update)
            else:
                out[lo:hi].copy_(update)
            if prev_normed is not None:
                prev_normed = x_win[-halo:].clone()
        return out

    patched = 0
    for chunk in chunks:
        for module in chunk.modules():
            if isinstance(module, PerLayerEmbedding):
                ple = cast(_PleModuleLike, module)
                if getattr(ple.forward, "_metrl_qwen4_chunked", False):
                    continue
                orig_conv = ple._causal_dilated_conv
                orig_fwd = ple.forward

                def _chunked_conv(
                    self: _PleModuleLike,
                    x: torch.Tensor,
                    positions: torch.Tensor,
                    *,
                    _orig: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] = orig_conv,
                ) -> torch.Tensor:
                    s_local = int(x.shape[0])
                    if (
                        s_local <= chunk_tokens
                        or _is_cp()
                        or (
                            self.halo > 0
                            and self.config.sequence_parallel
                            and self.tp_group.size() > 1
                        )
                    ):
                        return _orig(x, positions)
                    weight = self.conv1d.weight.squeeze(1).to(x.dtype)
                    halo = self.halo
                    kernel_size = self.conv_kernel_size
                    dilation = self.conv_dilation
                    grad_enabled = torch.is_grad_enabled()
                    out = None if grad_enabled else torch.empty_like(x)
                    parts: list[torch.Tensor] = []
                    for lo in range(0, s_local, chunk_tokens):
                        hi = min(lo + chunk_tokens, s_local)
                        need_start = lo - halo
                        x_win = (
                            F.pad(x[0:hi], (0, 0, 0, 0, -need_start, 0))
                            if need_start < 0
                            else x[need_start:hi]
                        )
                        conv_c = _ple_conv_window(
                            x_win,
                            positions[lo:hi],
                            weight,
                            halo=halo,
                            kernel_size=kernel_size,
                            dilation=dilation,
                        )
                        if out is not None:
                            out[lo:hi].copy_(conv_c)
                        else:
                            parts.append(conv_c)
                    return out if out is not None else torch.cat(parts, dim=0)

                def _chunked_ple_forward(
                    self: _PleModuleLike,
                    hidden_states: torch.Tensor,
                    *,
                    _orig: Callable[[torch.Tensor], torch.Tensor] = orig_fwd,
                ) -> torch.Tensor:
                    s_local = int(hidden_states.shape[0])
                    if (
                        torch.is_grad_enabled()
                        or s_local <= no_grad_trigger
                        or _is_cp()
                        or (self.config.sequence_parallel and self.tp_group.size() > 1)
                    ):
                        return _orig(hidden_states)
                    return _run_chunked_ple(self, hidden_states, add_residual=False, inplace=False)

                cast(_ChunkedOpMarker, _chunked_ple_forward)._metrl_qwen4_chunked = True
                ple._causal_dilated_conv = types.MethodType(_chunked_conv, ple)
                ple.forward = types.MethodType(_chunked_ple_forward, ple)
                patched += 1
            elif isinstance(module, Qwen4ExpTransformerLayer) and isinstance(
                module.per_layer_embedding, PerLayerEmbedding
            ):
                layer = cast(_Qwen4LayerLike, module)
                if getattr(layer._forward_attention, "_metrl_qwen4_chunked", False):
                    continue
                orig_fwd_attn = layer._forward_attention
                ple_mod = cast(_PleModuleLike, module.per_layer_embedding)

                def _chunked_layer_fwd_attn(
                    self: _Qwen4LayerLike,
                    hidden_states: torch.Tensor,
                    *args: object,
                    _orig: Callable[..., tuple[torch.Tensor, torch.Tensor | None]] = orig_fwd_attn,
                    _ple: _PleModuleLike = ple_mod,
                    **kwargs: object,
                ) -> tuple[torch.Tensor, torch.Tensor | None]:
                    s_local = int(hidden_states.shape[0])
                    if (
                        torch.is_grad_enabled()
                        or s_local <= no_grad_trigger
                        or _is_cp()
                        or (_ple.config.sequence_parallel and _ple.tp_group.size() > 1)
                    ):
                        return _orig(hidden_states, *args, **kwargs)
                    can_inplace = controller.allow_inplace and hidden_states.is_contiguous()
                    updated = _run_chunked_ple(
                        _ple, hidden_states, add_residual=True, inplace=can_inplace
                    )
                    super_fwd = cast(
                        Callable[..., tuple[torch.Tensor, torch.Tensor | None]],
                        super(
                            Qwen4ExpTransformerLayer, cast(Qwen4ExpTransformerLayer, self)
                        )._forward_attention,
                    )
                    return super_fwd(updated, *args, **kwargs)

                cast(_ChunkedOpMarker, _chunked_layer_fwd_attn)._metrl_qwen4_chunked = True
                layer._forward_attention = types.MethodType(_chunked_layer_fwd_attn, layer)
                patched += 1
            elif isinstance(module, GatedResidualHyperConnection):
                gr = cast(_GatedResidualLike, module)
                if getattr(gr._mix, "_metrl_qwen4_chunked", False):
                    continue
                orig_mix = gr._mix
                orig_inject = gr._inject

                def _chunked_mix(
                    _self: _GatedResidualLike,
                    hidden_states: torch.Tensor,
                    *,
                    _orig: Callable[
                        [torch.Tensor], tuple[torch.Tensor, torch.Tensor | None]
                    ] = orig_mix,
                ) -> tuple[torch.Tensor, torch.Tensor | None]:
                    seq_len = int(hidden_states.shape[0])
                    if torch.is_grad_enabled() or seq_len <= no_grad_trigger:
                        return _orig(hidden_states)
                    first_bi, first_inj = _orig(hidden_states[0:chunk_tokens])
                    block_input = torch.empty(
                        (seq_len, *first_bi.shape[1:]),
                        dtype=first_bi.dtype,
                        device=first_bi.device,
                    )
                    block_input[0 : int(first_bi.shape[0])].copy_(first_bi)
                    inject: torch.Tensor | None = None
                    if first_inj is not None:
                        inject = torch.empty(
                            (seq_len, *first_inj.shape[1:]),
                            dtype=first_inj.dtype,
                            device=first_inj.device,
                        )
                        inject[0 : int(first_inj.shape[0])].copy_(first_inj)
                    for lo in range(chunk_tokens, seq_len, chunk_tokens):
                        hi = min(lo + chunk_tokens, seq_len)
                        bi_c, inj_c = _orig(hidden_states[lo:hi])
                        block_input[lo:hi].copy_(bi_c)
                        if inject is not None and inj_c is not None:
                            inject[lo:hi].copy_(inj_c)
                    return block_input, inject

                def _chunked_inject(
                    residual: torch.Tensor,
                    inject: torch.Tensor,
                    x: torch.Tensor,
                    bias: torch.Tensor | None,
                    n: int,
                    *,
                    _orig: Callable[
                        [torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, int],
                        torch.Tensor,
                    ] = orig_inject,
                ) -> torch.Tensor:
                    seq_len = int(residual.shape[0])
                    # Megatron's `bias_dropout_add_exec_handler` enters `torch.enable_grad()`
                    # even inside `torch.no_grad()`, so inspect operand `requires_grad` rather
                    # than global grad mode alone.
                    needs_grad = torch.is_grad_enabled() and (
                        residual.requires_grad
                        or inject.requires_grad
                        or x.requires_grad
                        or (bias is not None and bias.requires_grad)
                    )
                    if needs_grad or seq_len <= no_grad_trigger:
                        return _orig(residual, inject, x, bias, n)
                    can_inplace = controller.allow_inplace and residual.is_contiguous()
                    out = residual if can_inplace else torch.empty_like(residual)
                    with torch.no_grad():
                        for lo in range(0, seq_len, chunk_tokens):
                            hi = min(lo + chunk_tokens, seq_len)
                            out[lo:hi].copy_(
                                _orig(residual[lo:hi], inject[lo:hi], x[lo:hi], bias, n)
                            )
                    return out

                cast(_ChunkedOpMarker, _chunked_mix)._metrl_qwen4_chunked = True
                gr._mix = types.MethodType(_chunked_mix, gr)
                gr._inject = _chunked_inject
                patched += 1
            elif isinstance(module, Attention) and getattr(
                module.config, "attention_output_gate", False
            ):
                attn = cast(_AttnOutputGateLike, module)
                if getattr(attn._apply_output_gate, "_metrl_qwen4_chunked", False):
                    continue
                orig_gate = attn._apply_output_gate

                def _chunked_output_gate(
                    _self: _AttnOutputGateLike,
                    x: torch.Tensor,
                    gate: torch.Tensor,
                    *,
                    _orig: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] = orig_gate,
                ) -> torch.Tensor:
                    seq_len = int(x.shape[0])
                    if (
                        torch.is_grad_enabled()
                        or seq_len <= no_grad_trigger
                        or int(gate.shape[0]) != seq_len
                        or not x.is_contiguous()
                    ):
                        return _orig(x, gate)
                    x_dtype = x.dtype
                    out = x if controller.allow_inplace else torch.empty_like(x)
                    for lo in range(0, seq_len, chunk_tokens):
                        hi = min(lo + chunk_tokens, seq_len)
                        x_c = x[lo:hi]
                        g_c = gate[lo:hi].contiguous().view(*x_c.shape)
                        out[lo:hi].copy_((x_c * torch.sigmoid(g_c.float())).to(x_dtype))
                    return out

                cast(_ChunkedOpMarker, _chunked_output_gate)._metrl_qwen4_chunked = True
                attn._apply_output_gate = types.MethodType(_chunked_output_gate, attn)
                patched += 1
    controller.patched = patched
    if patched:
        _LOG.info("enabled chunked long-context Qwen4 PLE/HC ops on %d module(s)", patched)
    return controller
