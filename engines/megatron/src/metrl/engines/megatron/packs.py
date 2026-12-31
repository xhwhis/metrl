"""Shared Megatron slot routing, microbatch packing/execution, output assembly,
AdamW clip scaling, and `TrainingState` codec used by both single-GPU
`MegatronTrainer` and multi-GPU `SpmdTrainer`."""

import asyncio
import contextlib
import math
import struct
from collections.abc import AsyncGenerator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Protocol, cast

import torch
from metrl.engines.megatron import loss
from metrl.engines.megatron.model import (
    AdapterPair,
    LoadedBase,
    WrappedSlotModule,
    forward_hidden,
    forward_hidden_packed,
    forward_logits,
    forward_logits_packed,
    gpt_model,
    project_hidden,
)
from metrl.engines.megatron.transfer import Weights
from metrl.worker import (
    ForwardBackwardOutput,
    TensorData,
    TrainingState,
)

type PackItem = tuple[int, loss.Example]
type Pack = list[PackItem]
type RawPackResult = tuple[int, torch.Tensor, torch.Tensor, torch.Tensor]
type PackedLogprobItem = tuple[int, float, float, list[int], bytes]


class AdamLike(Protocol):
    @property
    def learning_rate(self) -> float: ...
    @property
    def beta1(self) -> float: ...
    @property
    def beta2(self) -> float: ...
    @property
    def eps(self) -> float: ...
    @property
    def weight_decay(self) -> float: ...
    @property
    def grad_clip_norm(self) -> float: ...


@dataclass(slots=True)
class ModelGate:
    """Reference-counted per-model asyncio lock."""

    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    waiters: int = 0


@contextlib.asynccontextmanager
async def hold_model(gates: dict[str, ModelGate], model_id: str) -> AsyncGenerator[None, None]:
    """Serializes async calls targeting the same `model_id` and prunes idle gates."""
    gate = gates.get(model_id)
    if gate is None:
        gate = ModelGate()
        gates[model_id] = gate
    gate.waiters += 1
    try:
        async with gate.lock:
            yield
    finally:
        gate.waiters -= 1
        if gate.waiters == 0:
            del gates[model_id]


def clear_slot(base: LoadedBase, slot: int) -> None:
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


def route_slot(base: LoadedBase, slot: int, seq_len: int) -> None:
    if base.single_slot is not None:
        return
    import megatron.bridge.peft.multi_lora_layers as mll

    counts = torch.zeros(base.gpu_slots, dtype=torch.int64, device=base.device)
    counts[slot] = seq_len
    mll.set_tokens_per_adapter_slot(base.chunks, counts)


def set_slot_grad(
    base: LoadedBase,
    enabled_modules: Mapping[str, WrappedSlotModule],
    slot: int,
    *,
    enabled: bool,
) -> None:
    for name, info in base.wrappers.items():
        adapter = cast(AdapterPair, info.module.adapters[slot])
        in_w = cast(torch.Tensor, adapter.linear_in.weight)
        out_w = cast(torch.Tensor, adapter.linear_out.weight)
        in_w.grad = None
        out_w.grad = None
        active = enabled and name in enabled_modules
        in_w.requires_grad_(active)
        out_w.requires_grad_(active)


def pack_indices_ffd(items: Sequence[tuple[int, int]], budget: int) -> list[list[int]]:
    """First-fit decreasing bin packing of `(orig_idx, length)` items under
    `budget`. Items at or above `budget` run solo on the standard `B=1` path."""
    if budget <= 0 or len(items) <= 1:
        return [[idx] for idx, _ in items]
    sorted_items = sorted(items, key=lambda pair: (pair[1], -pair[0]), reverse=True)
    bins: list[list[int]] = []
    loads: list[int] = []
    for idx, length in sorted_items:
        placed = False
        if length < budget:
            for b_idx, load in enumerate(loads):
                if load + length <= budget:
                    bins[b_idx].append(idx)
                    loads[b_idx] = load + length
                    placed = True
                    break
        if not placed:
            bins.append([idx])
            loads.append(length)
    return bins


def pack_examples(examples: Sequence[loss.Example], budget: int) -> list[Pack]:
    replay_items = [
        (idx, int(ex.tokens.shape[0]))
        for idx, ex in enumerate(examples)
        if ex.routed_experts is not None
    ]
    plain_items = [
        (idx, int(ex.tokens.shape[0]))
        for idx, ex in enumerate(examples)
        if ex.routed_experts is None
    ]
    packs: list[Pack] = []
    for group in (replay_items, plain_items):
        if group:
            packs.extend(
                [(idx, examples[idx]) for idx in indices]
                for indices in pack_indices_ffd(group, budget)
            )
    return packs


def _enter_pack_replay(stack: contextlib.ExitStack, base: LoadedBase, pack: Pack) -> None:
    experts = [ex.routed_experts for _, ex in pack if ex.routed_experts is not None]
    if not experts:
        return
    assert len(experts) == len(pack), "routing replay packs must not mix replayed and plain datums"
    assert base.router_replay is not None, "routing replay requires an MoE router replay controller"
    packed = experts[0] if len(experts) == 1 else torch.cat(experts, dim=0)
    stack.enter_context(base.router_replay.replay(packed))


def _pack_spans(pack: Pack) -> tuple[list[tuple[int, int]], int]:
    spans: list[tuple[int, int]] = []
    cursor = 0
    for _, ex in pack:
        end = cursor + int(ex.tokens.shape[0])
        spans.append((cursor, end))
        cursor = end
    return spans, cursor


def _forward_hidden_pack(
    base: LoadedBase,
    pack: Pack,
    *,
    thd_stack: contextlib.ExitStack | None = None,
) -> torch.Tensor:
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
        thd_stack=thd_stack,
    )


def _forward_logits_pack(
    base: LoadedBase,
    pack: Pack,
    *,
    thd_stack: contextlib.ExitStack | None = None,
) -> torch.Tensor:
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
        thd_stack=thd_stack,
    )


def forward_pack(base: LoadedBase, slot: int, pack: Pack, spec: loss.Loss) -> list[RawPackResult]:
    spans, total_tokens = _pack_spans(pack)
    try:
        with torch.no_grad(), contextlib.ExitStack() as stack:
            _enter_pack_replay(stack, base, pack)
            if base.qwen4_ops is not None:
                stack.enter_context(base.qwen4_ops.inplace_no_grad())
            if base.supports_chunked_head and total_tokens > base.score_chunk_size:
                hidden = _forward_hidden_pack(base, pack)
                per_ex_lps = _score_pack_hidden_chunked(base, slot, hidden, pack, spans)
            else:
                logits = _forward_logits_pack(base, pack)
                per_ex_lps = [
                    loss.gather_logprobs(logits[lo:hi], ex.targets)
                    for (_, ex), (lo, hi) in zip(pack, spans, strict=True)
                ]
            results: list[RawPackResult] = []
            for (orig_idx, ex), lp in zip(pack, per_ex_lps, strict=True):
                value, log_ratio = loss.evaluate(spec, lp, ex.inputs)
                results.append((orig_idx, value.detach(), lp.detach(), log_ratio.detach()))
            return results
    finally:
        if base.recompute is not None:
            base.recompute.clear_offload()
        if base.base_shard is not None:
            base.base_shard.reshard_all()


def backward_pack(
    base: LoadedBase,
    enabled: Mapping[str, WrappedSlotModule],
    slot: int,
    pack: Pack,
    spec: loss.Loss,
) -> list[RawPackResult]:
    spans, total_tokens = _pack_spans(pack)
    try:
        if base.supports_chunked_head and total_tokens > base.score_chunk_size:
            return _backward_pack_chunked(base, enabled, slot, pack, spans, total_tokens, spec)
        with contextlib.ExitStack() as thd_stack:
            _enter_pack_replay(thd_stack, base, pack)
            logits = _forward_logits_pack(base, pack, thd_stack=thd_stack)
            losses: list[torch.Tensor] = []
            results: list[RawPackResult] = []
            for (orig_idx, ex), (lo, hi) in zip(pack, spans, strict=True):
                lp = loss.gather_logprobs(logits[lo:hi], ex.targets)
                value, log_ratio = loss.evaluate(spec, lp, ex.inputs)
                losses.append(value)
                results.append((orig_idx, value.detach(), lp.detach(), log_ratio.detach()))
            total_loss = losses[0] if len(losses) == 1 else torch.stack(losses).sum()
            if total_loss.requires_grad:
                total_loss.backward()
        return results
    finally:
        if base.recompute is not None:
            base.recompute.clear_offload()
        if base.base_shard is not None:
            base.base_shard.reshard_all()


def _backward_pack_chunked(
    base: LoadedBase,
    enabled: Mapping[str, WrappedSlotModule],
    slot: int,
    pack: Pack,
    spans: list[tuple[int, int]],
    total_tokens: int,
    spec: loss.Loss,
) -> list[RawPackResult]:
    """Exact single-backbone chunked unembedding backward for one single or
    THD-packed microbatch."""
    gpt = gpt_model(base.chunks)
    chunk_size = base.score_chunk_size
    vocab_size = base.spec.vocab_size
    need_body = any(info.group != "unembed" for info in enabled.values())

    with contextlib.ExitStack() as thd_stack:
        _enter_pack_replay(thd_stack, base, pack)
        if need_body:
            hidden = _forward_hidden_pack(base, pack, thd_stack=thd_stack)
        else:
            with torch.no_grad(), contextlib.ExitStack() as body_stack:
                if base.qwen4_ops is not None:
                    body_stack.enter_context(base.qwen4_ops.inplace_no_grad())
                hidden = _forward_hidden_pack(base, pack, thd_stack=thd_stack)

        hidden_detached = hidden.detach()
        seq_first = hidden_detached.ndim == 3 and hidden_detached.shape[1] == 1

        if not isinstance(spec, loss.Gspo):
            d_hidden = torch.zeros_like(hidden_detached) if need_body else None
            lp_parts: list[list[torch.Tensor]] = [[] for _ in pack]
            loss_tensors: list[torch.Tensor | None] = [None] * len(pack)
            has_grad = False
            for start in range(0, total_tokens, chunk_size):
                end = min(start + chunk_size, total_tokens)
                overlaps: list[
                    tuple[int, int, int, torch.Tensor, dict[str, torch.Tensor], bool]
                ] = []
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
                route_slot(base, slot, end - start)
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
            if (
                need_body
                and d_hidden is not None
                and (has_grad or (base.base_shard is not None and hidden.requires_grad))
            ):
                route_slot(base, slot, total_tokens)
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
        results: list[RawPackResult] = []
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
            if base.base_shard is not None and need_body and hidden.requires_grad:
                route_slot(base, slot, total_tokens)
                hidden.backward(torch.zeros_like(hidden_detached))
            del hidden, hidden_detached
            return results

        targets_packed = (
            pack[0][1].targets
            if len(pack) == 1
            else torch.cat([ex.targets for _, ex in pack], dim=0)
        )
        d_hidden = torch.zeros_like(hidden_detached) if need_body else None

        for (start, end), active in zip(chunk_spans, chunk_active, strict=True):
            if not active:
                continue
            d_lp_chunk = d_logprobs[start:end]
            route_slot(base, slot, end - start)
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
            route_slot(base, slot, total_tokens)
            hidden.backward(d_hidden)
        del hidden, d_hidden
        return results


def _score_pack_hidden_chunked(
    base: LoadedBase,
    slot: int,
    hidden: torch.Tensor,
    pack: Pack,
    spans: list[tuple[int, int]],
) -> list[torch.Tensor]:
    gpt = gpt_model(base.chunks)
    total_tokens = spans[-1][1]
    seq_first = hidden.ndim == 3 and hidden.shape[1] == 1
    per_ex_parts: list[list[torch.Tensor]] = [[] for _ in pack]
    for start in range(0, total_tokens, base.score_chunk_size):
        end = min(start + base.score_chunk_size, total_tokens)
        h_slice = hidden[start:end] if seq_first else hidden[:, start:end]
        route_slot(base, slot, end - start)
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


def pack_raw_results_to_cpu(raw_results: Sequence[RawPackResult]) -> list[PackedLogprobItem]:
    """Copies per-example losses, log-ratios, and logprobs from GPU to CPU in
    one flat transfer per rank."""
    if not raw_results:
        return []
    loss_t = torch.stack([item[1].to(dtype=torch.float64) for item in raw_results])
    ratio_t = torch.stack([item[3].to(dtype=torch.float64) for item in raw_results])
    scalars: list[list[float]] = torch.stack([loss_t, ratio_t]).to(device="cpu").tolist()
    lp_shapes = [list(item[2].shape) for item in raw_results]
    lp_sizes = [int(item[2].numel()) for item in raw_results]
    flat_lp = (
        raw_results[0][2].detach().reshape(-1)
        if len(raw_results) == 1
        else torch.cat([item[2].detach().reshape(-1) for item in raw_results])
    )
    flat_lp_cpu = flat_lp.to(device="cpu", dtype=torch.float32).contiguous().numpy()
    packed_out: list[PackedLogprobItem] = []
    cursor = 0
    for (orig_idx, _, _, _), loss_val, ratio_val, shape, size in zip(
        raw_results, scalars[0], scalars[1], lp_shapes, lp_sizes, strict=True
    ):
        chunk = flat_lp_cpu[cursor : cursor + size]
        cursor += size
        packed_out.append((orig_idx, loss_val, ratio_val, shape, chunk.tobytes()))
    return packed_out


def build_forward_backward_output(
    spec: loss.Loss,
    num_examples: int,
    items: Sequence[PackedLogprobItem],
) -> ForwardBackwardOutput:
    """Orders per-example logprobs and computes scalar / GSPO metrics identically
    for single-GPU and SPMD workers."""
    outputs: list[dict[str, TensorData] | None] = [None] * num_examples
    total = 0.0
    gspo_log_ratio_sum = 0.0
    gspo_clipped = 0
    for orig_idx, loss_val, ratio_val, shape, lp_bytes in items:
        total += loss_val
        if isinstance(spec, loss.Gspo):
            gspo_log_ratio_sum += ratio_val
            seq_ratio = math.inf if ratio_val > 709.0 else math.exp(ratio_val)
            if seq_ratio < spec.clip_low or seq_ratio > spec.clip_high:
                gspo_clipped += 1
        outputs[orig_idx] = {"logprobs": TensorData(lp_bytes, "float32", shape)}

    ordered = [item for item in outputs if item is not None]
    assert len(ordered) == num_examples, "every example must produce a logprobs output"
    if isinstance(spec, loss.Gspo):
        return ForwardBackwardOutput(
            ordered,
            {
                "loss:sum": total,
                "gspo_sequence_log_ratio:mean": (
                    gspo_log_ratio_sum / num_examples if num_examples else 0.0
                ),
                "gspo_clipped_fraction:mean": gspo_clipped / num_examples if num_examples else 0.0,
            },
        )
    return ForwardBackwardOutput(ordered, {"loss:sum": total})


def validate_adam_params(params: AdamLike) -> None:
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


def prepare_grad_clip(
    grad_flat: torch.Tensor,
    grad_norm: float | None,
    grad_clip_norm: float,
    device: torch.device,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Computes `(grad_scale, found_inf)` for `torch._fused_adamw_`, splitting
    extreme divisors (`inv_scale > f32::MAX`) into two normal FP32 factors so
    `grad_flat` never multiplies by a subnormal or underflowed-to-zero scalar."""
    if grad_norm is None or grad_norm <= grad_clip_norm:
        return None, None
    scale = grad_clip_norm / (grad_norm + 1e-12)
    inv_scale = (1.0 / scale) if scale > 0.0 else math.inf
    f32_max = torch.finfo(torch.float32).max
    if math.isfinite(inv_scale) and inv_scale <= f32_max:
        return (
            torch.tensor(inv_scale, dtype=torch.float32, device=device),
            torch.tensor(0.0, dtype=torch.float32, device=device),
        )
    half_inv = math.sqrt(inv_scale)
    if math.isfinite(half_inv) and half_inv <= f32_max:
        grad_flat.div_(half_inv)
        return (
            torch.tensor(half_inv, dtype=torch.float32, device=device),
            torch.tensor(0.0, dtype=torch.float32, device=device),
        )
    grad_flat.mul_(scale)
    return None, None


def to_tensor_data(tensor: torch.Tensor) -> TensorData:
    arr = tensor.detach().to(device="cpu", dtype=torch.float32).contiguous()
    return TensorData.from_buffer(memoryview(arr.numpy()), "float32", list(arr.shape))


def encode_training_state(
    weights: Mapping[str, Mapping[str, torch.Tensor]],
    step: int,
    m: Mapping[str, Mapping[str, torch.Tensor]] | None,
    v: Mapping[str, Mapping[str, torch.Tensor]] | None,
) -> TrainingState:
    """Encodes FP32 weights, step counter, and optional AdamW moments into the
    portable `TrainingState` schema shared by 1-GPU and N-GPU workers."""
    encoded_weights = {
        f"{name}.{part}": to_tensor_data(tensor)
        for name, parts in weights.items()
        for part, tensor in parts.items()
    }
    optimizer: dict[str, TensorData] = {
        "step": TensorData(struct.pack("<q", step), "int64", []),
    }
    if m is not None and v is not None:
        for name, parts in weights.items():
            for part in parts:
                optimizer[f"{name}.{part}.m"] = to_tensor_data(m[name][part])
                optimizer[f"{name}.{part}.v"] = to_tensor_data(v[name][part])
    return TrainingState(weights=encoded_weights, optimizer=optimizer)


def _from_tensor_data(tensor: TensorData, dtype: str, shape: list[int]) -> torch.Tensor:
    if (tensor.dtype, tensor.shape) != (dtype, shape):
        raise ValueError("the state does not fit this model's base and rank")
    torch_dtype = torch.int64 if dtype == "int64" else torch.float32
    out = torch.empty(shape, dtype=torch_dtype)
    tensor.copy_into(memoryview(out.numpy()))
    return out


def parse_training_state(
    enabled: Mapping[str, WrappedSlotModule],
    rank: int,
    state: TrainingState,
) -> tuple[Weights, int, Weights | None, Weights | None]:
    """Validates and unpacks a `TrainingState` into FP32 CPU weights, step,
    and optional AdamW moments `(m, v)`."""
    shapes = {
        name: {"a": info.a_shape(rank), "b": info.b_shape(rank)} for name, info in enabled.items()
    }
    expected_weights = {f"{name}.{part}" for name, parts in shapes.items() for part in parts}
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
    raw_opt = state.optimizer
    if raw_opt is None:
        return weights, 0, None, None
    moment_keys = {
        f"{name}.{part}.{moment}"
        for name, parts in shapes.items()
        for part in parts
        for moment in ("m", "v")
    }
    if raw_opt.keys() not in ({"step"}, {"step"} | moment_keys):
        raise ValueError("the optimizer state does not fit this model's base and rank")
    step_tensor = _from_tensor_data(raw_opt["step"], "int64", [])
    step = int(step_tensor.item())
    if step < 0:
        raise ValueError("optimizer step must be nonnegative")
    if len(raw_opt) == 1:
        return weights, step, None, None
    m: Weights = {}
    v: Weights = {}
    for name, parts in shapes.items():
        m[name] = {}
        v[name] = {}
        for part, shape in parts.items():
            m[name][part] = _from_tensor_data(raw_opt[f"{name}.{part}.m"], "float32", shape)
            v[name][part] = _from_tensor_data(raw_opt[f"{name}.{part}.v"], "float32", shape)
    return weights, step, m, v
