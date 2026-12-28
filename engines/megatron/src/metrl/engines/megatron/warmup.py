"""Startup synthetic training warmup for Triton, Inductor, grouped-MM, and NCCL
collectives before the worker advertises `/ready`."""

import contextlib
import logging
import time
from collections.abc import Sequence
from typing import cast

import torch
from metrl.engines.megatron.dist import DistContext
from metrl.engines.megatron.model import (
    ALPHA,
    AdapterPair,
    LoadedBase,
    forward_hidden,
    forward_hidden_packed,
    forward_logits,
    forward_logits_packed,
    gpt_model,
    project_hidden,
)
from metrl.engines.megatron.transient import clear_transient_caches

_LOG = logging.getLogger(__name__)


def _sparse_indexer_limit(chunks: Sequence[torch.nn.Module]) -> int | None:
    """Returns the smallest sequence length above which a sparse-attention
    indexer (such as Qwen4 QSA) activates, or `None` when none is present."""
    limit: int | None = None
    for chunk in chunks:
        for module in chunk.modules():
            indexer = getattr(module, "indexer", None)
            if indexer is None:
                continue
            block_topk = getattr(indexer, "block_topk", None)
            compress_ratio = getattr(indexer, "compress_ratio", None)
            if (
                isinstance(block_topk, int)
                and not isinstance(block_topk, bool)
                and isinstance(compress_ratio, int)
                and not isinstance(compress_ratio, bool)
                and block_topk > 0
                and compress_ratio > 0
            ):
                threshold = block_topk * compress_ratio + compress_ratio - 1
                limit = threshold if limit is None else min(limit, threshold)
    return limit


def _moe_grouped_mm_warmup_cap(base: LoadedBase) -> int:
    """Minimum packed token budget (`> 64` tokens/expert) so MoE grouped GEMM
    and Triton permute/unpermute kernels warm across realistic multi-expert
    occupancy during startup rather than on the first large training pack."""
    cfg = base.spec.text_config
    num_exp = cfg.get("num_experts") or cfg.get("num_local_experts") or cfg.get("n_routed_experts")
    top_k = cfg.get("num_experts_per_tok")
    if (
        isinstance(num_exp, int)
        and not isinstance(num_exp, bool)
        and isinstance(top_k, int)
        and not isinstance(top_k, bool)
        and num_exp > 1
        and top_k > 0
    ):
        threshold = (64 * num_exp) // top_k + 64
        # Pass 4 sums to 15/16 of `packed_cap`; scale up so pass 4 crosses threshold.
        return (((threshold * 16) // 15 + 64) // 8) * 8
    return 0


def _warmup_passes(base: LoadedBase) -> list[tuple[int, ...]]:
    """Builds 2 single-sequence, (when THD packing is enabled) 2 multi-sequence,
    and (when a sparse-attention indexer fits within `max_context_length`) 1-2
    long-sequence synthetic pack shapes so Dynamo lifts shape guards to dynamic
    and backward Triton/Inductor/grouped-MM kernels compile in parallel across
    all ranks before the worker advertises `/ready`."""
    max_ctx = base.spec.base.max_context_length
    passes: list[tuple[int, ...]] = []
    single_cap = min(1280 if base.supports_chunked_head else 256, max_ctx)
    t2 = 0
    if single_cap >= 16:
        t2 = (single_cap // 8) * 8
        t1 = max(8, ((single_cap * 4) // 5 // 8) * 8)
        if t1 == t2:
            t1 = max(4, t2 - 8)
        passes.append((t1,))
        passes.append((t2,))
    if base.supports_packed_thd:
        packed_limit = min(max_ctx, base.pack_max_tokens) if base.pack_max_tokens > 0 else max_ctx
        base_packed_cap = max(1344, _moe_grouped_mm_warmup_cap(base))
        packed_cap = min(base_packed_cap if base.supports_chunked_head else 256, packed_limit)
        if packed_cap >= 48:
            p3_a = max(8, ((packed_cap * 5) // 16 // 8) * 8)
            p3_b = max(8, ((packed_cap * 7) // 16 // 8) * 8)
            p4_a = max(8, ((packed_cap * 4) // 16 // 8) * 8)
            p4_b = max(8, ((packed_cap * 5) // 16 // 8) * 8)
            p4_c = max(8, ((packed_cap * 6) // 16 // 8) * 8)
            passes.append((p3_a, p3_b))
            passes.append((p4_a, p4_b, p4_c))
    if base.supports_chunked_head:
        indexer_limit = _sparse_indexer_limit(base.chunks)
        if indexer_limit is not None:
            sparse_len = ((indexer_limit + 8) // 8) * 8
            if t2 < sparse_len <= max_ctx:
                passes.append((sparse_len,))
                if sparse_len + 128 <= max_ctx:
                    passes.append((sparse_len + 128,))
    return passes


def _route_warmup_slot(base: LoadedBase, tokens: int) -> None:
    if base.single_slot is not None:
        return
    import megatron.bridge.peft.multi_lora_layers as mll

    mll.set_tokens_per_adapter_slot(
        base.chunks, torch.tensor([tokens, *([0] * (base.gpu_slots - 1))], device=base.device)
    )


def _sync_warmup_recompute(
    base: LoadedBase,
    total: int,
    dist_ctx: DistContext,
    *,
    grad_bytes: int,
    exercise_mlp_recompute: bool = False,
) -> None:
    if base.recompute is None:
        return
    if dist_ctx.world_size == 1 and exercise_mlp_recompute:
        # Exercise `"mlp"` checkpointing during startup warmup so Inductor
        # compiles MLP-only reentrant backward graphs before `/ready` rather
        # than stalling the first live RPC. Only downgrade `"none"` layers so
        # smaller GPUs never exceed the VRAM headroom chosen by `choose()`.
        base.recompute.choose(total, extra_reserved_bytes=grad_bytes)
        if "mlp" not in base.recompute.layer_modes and base.recompute.sparse_mlp_layers:
            target = base.recompute.sparse_mlp_layers
            half = base.recompute.num_layers // 2
            modes = base.recompute.layer_modes
            candidates = [i for i in target if i < half and modes[i] == "none"]
            if not candidates:
                candidates = [i for i in sorted(target) if modes[i] == "none"][:1]
            if candidates:
                chosen_set = set(candidates)
                base.recompute.layer_modes = [
                    "mlp" if i in chosen_set else m for i, m in enumerate(modes)
                ]
        return
    if total > 2048:
        base.recompute.force_full()
        chosen = base.recompute.num_layers
    else:
        shard_reserve = (
            base.base_shard.transient_unsharded_bytes if base.base_shard is not None else 0
        )
        safe_k = base.recompute.choose(total, extra_reserved_bytes=shard_reserve + grad_bytes)
        chosen = max(safe_k, base.recompute.num_layers // 2)
    # Agree on the most conservative recompute depth across all DP ranks before
    # entering a sharded warmup pass so no rank diverges mid-layer.
    if dist_ctx.world_size > 1 and dist_ctx.dp_group is not None:
        k_t = torch.tensor(chosen, dtype=torch.int32, device=base.device)
        torch.distributed.all_reduce(
            k_t, op=torch.distributed.ReduceOp.MAX, group=dist_ctx.dp_group
        )
        chosen = int(k_t.item())
    base.recompute.checkpoint_layers = chosen


def _run_warmup_pass(base: LoadedBase, seq_lens: tuple[int, ...]) -> None:
    total = sum(seq_lens)
    vocab_size = base.spec.vocab_size
    seqs_cpu = [torch.arange(length, dtype=torch.long) % max(1, vocab_size) for length in seq_lens]
    seqs_gpu = [seq.to(device=base.device) for seq in seqs_cpu]

    with contextlib.ExitStack() as thd_stack, torch.enable_grad():
        _route_warmup_slot(base, total)
        if base.supports_chunked_head:
            if len(seqs_gpu) == 1:
                hidden = forward_hidden(
                    base.chunks,
                    seqs_gpu[0],
                    use_mrope=base.use_mrope,
                    ple_prefetch=base.ple_prefetch,
                    tokens_cpu=seqs_cpu[0],
                )
            else:
                hidden = forward_hidden_packed(
                    base.chunks,
                    seqs_gpu,
                    use_mrope=base.use_mrope,
                    single_slot=base.single_slot,
                    ple_prefetch=base.ple_prefetch,
                    token_seqs_cpu=seqs_cpu,
                    thd_stack=thd_stack,
                )
            chunk_len = min(total, base.score_chunk_size)
            seq_first = hidden.ndim == 3 and hidden.shape[1] == 1
            h_slice = hidden.detach()[:chunk_len] if seq_first else hidden.detach()[:, :chunk_len]
            h_chunk = h_slice.detach().requires_grad_(True)
            _route_warmup_slot(base, chunk_len)
            logits_chunk = project_hidden(gpt_model(base.chunks), h_chunk, vocab_size)
            if logits_chunk.requires_grad:
                logits_chunk.backward(torch.zeros_like(logits_chunk))
            del logits_chunk, h_chunk, h_slice
            _route_warmup_slot(base, total)
            if hidden.requires_grad:
                hidden.backward(torch.zeros_like(hidden))
            del hidden
        else:
            if len(seqs_gpu) == 1:
                logits = forward_logits(
                    base.chunks,
                    seqs_gpu[0],
                    vocab_size,
                    use_mrope=base.use_mrope,
                    ple_prefetch=base.ple_prefetch,
                    tokens_cpu=seqs_cpu[0],
                )
            else:
                logits = forward_logits_packed(
                    base.chunks,
                    seqs_gpu,
                    vocab_size,
                    use_mrope=base.use_mrope,
                    single_slot=base.single_slot,
                    ple_prefetch=base.ple_prefetch,
                    token_seqs_cpu=seqs_cpu,
                    thd_stack=thd_stack,
                )
            if logits.requires_grad:
                logits.backward(torch.zeros_like(logits))
            del logits


def _clear_warmup_grads(base: LoadedBase) -> None:
    for info in base.wrappers.values():
        adapter = cast(AdapterPair, info.module.adapters[0])
        cast(torch.Tensor, adapter.linear_in.weight).grad = None
        cast(torch.Tensor, adapter.linear_out.weight).grad = None


def warmup_training(base: LoadedBase, dist_ctx: DistContext) -> None:
    """Runs synthetic forward+backward passes during base load so Triton
    autotuners, Dynamo/Inductor training graphs, and NCCL communicators warm up
    before the worker advertises `/ready`."""
    passes = _warmup_passes(base)
    if not passes:
        return
    t0 = time.monotonic()
    prev_recompute = base.recompute.checkpoint_layers if base.recompute is not None else None
    completed = 0
    sharded_multi_rank = dist_ctx.world_size > 1 and base.base_shard is not None
    with torch.cuda.device(base.device):
        if dist_ctx.world_size > 1 and dist_ctx.dp_group is not None:
            # Pre-initialize both NCCL collectives (`all_gather_into_tensor`
            # and `reduce_scatter_tensor`) while device memory is clean so
            # checkpoint gather/scatter never allocates NCCL channels lazily.
            probe_shard = torch.zeros(256, dtype=torch.float32, device=base.device)
            probe_full = torch.zeros(
                256 * dist_ctx.world_size, dtype=torch.float32, device=base.device
            )
            torch.distributed.all_gather_into_tensor(
                probe_full, probe_shard, group=dist_ctx.dp_group
            )
            torch.distributed.reduce_scatter_tensor(
                probe_shard,
                probe_full,
                op=torch.distributed.ReduceOp.SUM,
                group=dist_ctx.dp_group,
            )
            del probe_shard, probe_full
        warmup_grad_bytes = 0
        for info in base.wrappers.values():
            adapter = cast(AdapterPair, info.module.adapters[0])
            in_w = cast(torch.Tensor, adapter.linear_in.weight)
            out_w = cast(torch.Tensor, adapter.linear_out.weight)
            in_w.requires_grad_(True)
            out_w.requires_grad_(True)
            warmup_grad_bytes += (
                int(in_w.numel()) * in_w.element_size() + int(out_w.numel()) * out_w.element_size()
            )
        if base.single_slot is not None:
            base.single_slot.set_active(
                slot=0,
                rank=base.max_lora_rank,
                max_rank=base.max_lora_rank,
                alpha=ALPHA,
                enabled=frozenset(base.wrappers),
            )
        try:
            last_thd_idx = max((i for i, p in enumerate(passes) if len(p) > 1), default=-1)
            for pass_idx, seq_lens in enumerate(passes):
                _sync_warmup_recompute(
                    base,
                    sum(seq_lens),
                    dist_ctx,
                    grad_bytes=warmup_grad_bytes,
                    exercise_mlp_recompute=(pass_idx in (last_thd_idx, len(passes) - 1)),
                )
                oom = False
                try:
                    _run_warmup_pass(base, seq_lens)
                except torch.OutOfMemoryError:
                    # On sharded multi-rank passes, peers may still be entering
                    # per-layer `all_gather_into_tensor`; catching locally and
                    # running an `all_reduce` would deadlock NCCL.
                    if sharded_multi_rank:
                        raise
                    oom = True
                finally:
                    if base.recompute is not None:
                        base.recompute.clear_offload()
                    if base.base_shard is not None:
                        base.base_shard.reshard_all()
                _clear_warmup_grads(base)
                clear_transient_caches(base.transient_caches)
                if (
                    not sharded_multi_rank
                    and dist_ctx.world_size > 1
                    and dist_ctx.dp_group is not None
                ):
                    oom_t = torch.tensor(1 if oom else 0, dtype=torch.int32, device=base.device)
                    torch.distributed.all_reduce(
                        oom_t, op=torch.distributed.ReduceOp.MAX, group=dist_ctx.dp_group
                    )
                    oom = bool(oom_t.item())
                if oom:
                    torch.cuda.empty_cache()
                    _LOG.warning(
                        "stopping training kernel warmup for %s after OOM on pass %s",
                        base.spec.base.name,
                        seq_lens,
                    )
                    break
                completed += 1
        finally:
            if base.base_shard is not None:
                base.base_shard.reshard_all()
            if base.recompute is not None:
                base.recompute.force_full()
                if base.recompute.offload_pool is not None:
                    base.recompute.offload_pool.configure(0, 0, 0)
                if prev_recompute is not None:
                    base.recompute.checkpoint_layers = prev_recompute
            if base.single_slot is not None:
                base.single_slot.clear()
            for info in base.wrappers.values():
                adapter = cast(AdapterPair, info.module.adapters[0])
                in_w = cast(torch.Tensor, adapter.linear_in.weight)
                out_w = cast(torch.Tensor, adapter.linear_out.weight)
                in_w.requires_grad_(False)
                out_w.requires_grad_(False)
                in_w.grad = None
                out_w.grad = None
            clear_transient_caches(base.transient_caches)
            torch.cuda.synchronize(base.device)
            torch.cuda.empty_cache()
    _LOG.info(
        "warmed training kernels for %s (%d/%d passes in %.1fs)",
        base.spec.base.name,
        completed,
        len(passes),
        time.monotonic() - t0,
    )
