"""Async SGLang 1.0 sampler implementing Metrl's `Sampler` Protocol.

Requests run directly on the worker's asyncio event loop (never serialized on
`ComputeThread`) so SGLang's scheduler continuously batches concurrent requests
across orgs while Rust's worker `Gate` controls fair admission.
"""

import asyncio
import base64
import contextlib
import math
from dataclasses import dataclass

import numpy as np
import torch
from metrl.engines.sglang.adapter import SglangAdapterCache, SglangLoraBackend
from metrl.worker import (
    Adapter,
    Context,
    HFModelSpec,
    SampledSequence,
    SampleOptions,
    SampleResponse,
    SamplingParams,
    TensorData,
    TopkLogprobs,
    uuid7,
)

# Tinker's sentinel logprob for unscored or padded top-k entries.
_MASK_LOGPROB = -99999.0

# SGLang 1.0 has flat request-level `token_ids_logprob` (not per-row lists), so
# bound the unique target token set to keep per-position scoring fast.
_MAX_UNIQUE_TARGET_TOKENS = 256


@dataclass(frozen=True, slots=True)
class RoutingConfig:
    """MoE routing geometry recorded when `routing_replay = true`."""

    num_layers: int
    topk: int
    num_experts: int


@dataclass(frozen=True, slots=True)
class LoadedBase:
    """One loaded SGLang base engine and its LoRA adapter cache."""

    spec: HFModelSpec
    engine: SglangLoraBackend
    adapters: SglangAdapterCache
    dtype: torch.dtype
    routing_replay: RoutingConfig | None = None


class SglangSampler:
    """Serves Tinker 0.43 `sample` requests over live `sglang.Engine`
    instances, supporting multi-LoRA batching (including `lm_head`), prompt and
    sample logprobs, top-k logprobs, target prompt logprobs, and instant
    cooperative cancellation."""

    def __init__(self, bases: dict[str, LoadedBase]) -> None:
        self._bases = bases

    def has_adapter(self, key: str) -> bool:
        return any(base.adapters.has_adapter(key) for base in self._bases.values())

    async def sample(
        self,
        ctx: Context,
        model_id: str,
        base_model: str,
        adapter: Adapter | None,
        prompt: list[int],
        num_samples: int,
        sampling_params: SamplingParams,
        options: SampleOptions,
    ) -> SampleResponse:
        _ = model_id
        base = self._bases.get(base_model)
        if base is None:
            raise ValueError(f"this worker does not sample {base_model}")
        _validate_request(base.spec, prompt, options)
        if ctx.is_cancelled():
            return SampleResponse([], None)

        unique_targets = sorted(set(options.target_tokens))
        sgl_params = _build_sampling_params(sampling_params)
        prompt_start, logprob_start_len, prompt_top_k, sample_top_k = _build_logprob_args(
            len(prompt), base.spec.vocab_size, options
        )

        async with contextlib.AsyncExitStack() as stack:
            lora_name: str | None = None
            if adapter is not None:
                with ctx.span("load_adapter"):
                    lora_name = await stack.enter_async_context(base.adapters.acquire(adapter))

            if ctx.is_cancelled():
                return SampleResponse([], None)

            with ctx.span("compute"):
                outputs = await _run_generate(
                    ctx,
                    base.engine,
                    prompt=prompt,
                    num_samples=num_samples,
                    sgl_params=sgl_params,
                    lora_name=lora_name,
                    logprob_start_len=logprob_start_len,
                    prompt_top_k=prompt_top_k,
                    sample_top_k=sample_top_k,
                    token_ids_logprob=unique_targets or None,
                    return_routed_experts=base.routing_replay is not None,
                )

        if outputs is None or ctx.is_cancelled():
            return SampleResponse([], None)
        return _build_response(
            outputs,
            prompt_len=len(prompt),
            prompt_start=prompt_start,
            logprob_start_len=logprob_start_len,
            temperature=sampling_params.temperature,
            options=options,
            routing_replay=base.routing_replay,
        )


def _validate_request(spec: HFModelSpec, prompt: list[int], options: SampleOptions) -> None:
    vocab = spec.vocab_size
    if not prompt:
        raise ValueError("prompt is empty")
    if any(token < 0 or token >= vocab for token in prompt):
        raise ValueError(f"prompt tokens must be in [0, {vocab})")
    if options.target_tokens and any(
        token < 0 or token >= vocab for token in options.target_tokens
    ):
        raise ValueError(f"target_prompt_logprobs tokens must be in [0, {vocab})")
    if options.prompt_alt_tokens_k > 0:
        raise ValueError("prompt_alt_tokens is not supported by the sglang engine")
    if len(set(options.target_tokens)) > _MAX_UNIQUE_TARGET_TOKENS:
        raise ValueError(
            f"sglang 1.0 supports at most {_MAX_UNIQUE_TARGET_TOKENS} unique "
            "target_prompt_logprobs tokens per request"
        )


def _build_sampling_params(params: SamplingParams) -> dict[str, object]:
    sgl: dict[str, object] = {
        "max_new_tokens": params.max_tokens,
        "temperature": params.temperature,
        "top_p": params.top_p,
        "top_k": params.top_k if params.top_k > 0 else -1,
    }
    if params.seed is not None:
        # Tinker accepts unsigned 64-bit seeds; SGLang requires signed int64.
        seed = params.seed
        sgl["sampling_seed"] = seed - (1 << 64) if seed >= (1 << 63) else seed
    stop = params.stop
    if stop is None:
        sgl["ignore_eos"] = False
    elif not stop:
        sgl["ignore_eos"] = True
    else:
        stop_tokens = [token for token in stop if isinstance(token, int)]
        stop_strings = [text for text in stop if isinstance(text, str)]
        # SGLang 1.0's `ignore_eos` also disables `stop_token_ids`, so token
        # stops keep the model's end-of-sequence tokens as stops too.
        sgl["ignore_eos"] = not stop_tokens
        sgl["no_stop_trim"] = True
        if stop_tokens:
            sgl["stop_token_ids"] = stop_tokens
        if stop_strings:
            sgl["stop"] = stop_strings
    return sgl


def _build_logprob_args(
    prompt_len: int, vocab_size: int, options: SampleOptions
) -> tuple[int, int, int, int]:
    """Returns `(prompt_start, logprob_start_len, prompt_top_k, sample_top_k)`.

    SGLang returns `None` at `prompt[logprob_start_len]` and real logprobs from
    `prompt[logprob_start_len + 1]`, so scoring from `prompt_start` passes
    `logprob_start_len = prompt_start - 1`. When `target_prompt_logprobs` is
    requested, start at 0 because target rows are not clipped by
    `prompt_logprobs_last_n`.
    """
    prompt_start = (
        max(1, prompt_len - options.prompt_logprobs_last_n)
        if options.prompt_logprobs_last_n is not None
        else 1
    )
    need_prompt = (
        options.prompt_logprobs or options.topk_prompt_logprobs > 0 or bool(options.target_rows)
    )
    if options.target_rows:
        logprob_start_len = 0
    elif need_prompt:
        logprob_start_len = max(0, prompt_start - 1)
    else:
        logprob_start_len = -1
    prompt_top_k = min(max(options.topk_prompt_logprobs, options.topk_sample_logprobs), vocab_size)
    sample_top_k = min(options.topk_sample_logprobs, vocab_size)
    return prompt_start, logprob_start_len, prompt_top_k, sample_top_k


async def _run_generate(
    ctx: Context,
    engine: SglangLoraBackend,
    *,
    prompt: list[int],
    num_samples: int,
    sgl_params: dict[str, object],
    lora_name: str | None,
    logprob_start_len: int,
    prompt_top_k: int,
    sample_top_k: int,
    token_ids_logprob: list[int] | None,
    return_routed_experts: bool = False,
) -> list[dict[str, object]] | None:
    rid = uuid7()
    # SGLang's own `n > 1` gives each sample a random request id that no abort
    # can name, so the samples go in as a batch of `n = 1` requests with ids of
    # ours, after a prefill-only request that caches the prompt for them, as
    # SGLang's own `n > 1` does.
    prompt_rid = f"{rid}_prompt"
    rids = [f"{rid}_{i}" for i in range(num_samples)]
    all_rids = (prompt_rid, *rids)
    done = asyncio.Event()

    async def watch_cancel() -> None:
        await ctx.wait_cancelled()
        # SGLang ignores an abort that lands before `rid` enters `rid_to_state`,
        # so nudge until the request finishes.
        while not done.is_set():
            _abort_rids(engine, all_rids)
            try:
                await asyncio.wait_for(done.wait(), timeout=0.05)
            except TimeoutError:
                continue

    watcher = asyncio.create_task(watch_cancel())
    try:
        if num_samples > 1:
            await engine.async_generate(
                input_ids=prompt,
                sampling_params={"max_new_tokens": 0},
                lora_path=lora_name,
                rid=prompt_rid,
            )
        if ctx.is_cancelled():
            return None
        if num_samples == 1:
            raw = await engine.async_generate(
                input_ids=prompt,
                sampling_params=sgl_params,
                return_logprob=True,
                logprob_start_len=logprob_start_len,
                top_logprobs_num=prompt_top_k or None,
                token_ids_logprob=token_ids_logprob,
                return_routed_experts=return_routed_experts,
                lora_path=lora_name,
                rid=rids[0],
            )
        else:
            # Only request 0 supplies prompt-side logprobs; siblings skip
            # redundant prompt scoring while keeping sample top-k if requested.
            lp_starts: int | list[int] = (
                [logprob_start_len, *([-1] * (num_samples - 1))] if logprob_start_len != -1 else -1
            )
            top_ks: list[int] | None = (
                [prompt_top_k, *([sample_top_k] * (num_samples - 1))] if prompt_top_k > 0 else None
            )
            target_ids: list[list[int] | None] | None = (
                [token_ids_logprob, *([None] * (num_samples - 1))]
                if token_ids_logprob is not None
                else None
            )
            raw = await engine.async_generate(
                input_ids=[prompt] * num_samples,
                sampling_params=[_for_sample(sgl_params, i) for i in range(num_samples)],
                return_logprob=True,
                logprob_start_len=lp_starts,
                top_logprobs_num=top_ks,
                token_ids_logprob=target_ids,
                return_routed_experts=return_routed_experts,
                lora_path=lora_name,
                rid=rids,
            )
    except BaseException as exc:
        _abort_rids(engine, all_rids)
        if ctx.is_cancelled() and isinstance(exc, Exception):
            return None
        raise
    finally:
        done.set()
        watcher.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await watcher

    if ctx.is_cancelled():
        return None
    outputs = raw if isinstance(raw, list) else [raw]
    if len(outputs) != num_samples:
        raise RuntimeError(
            f"SGLang returned {len(outputs)} sequences for num_samples={num_samples}"
        )
    for entry in outputs:
        meta = entry.get("meta_info", {})
        finish = meta.get("finish_reason", {}) if isinstance(meta, dict) else {}
        if isinstance(finish, dict) and finish.get("type") == "abort":
            raise RuntimeError(f"SGLang aborted uncancelled sample request: {finish}")
    return outputs


def _abort_rids(engine: SglangLoraBackend, rids: tuple[str, ...]) -> None:
    for each in rids:
        with contextlib.suppress(Exception):
            engine.tokenizer_manager.abort_request(rid=each)


def _for_sample(params: dict[str, object], index: int) -> dict[str, object]:
    """`params` for sample `index`, with the seed SGLang's own `n > 1` gives it,
    so seeded samples differ from each other."""
    seed = params.get("sampling_seed")
    if not isinstance(seed, int):
        return params
    from sglang.srt.sampling.sampling_params import SamplingParams as SglangSamplingParams

    derived = SglangSamplingParams(sampling_seed=seed).for_sample(index).sampling_seed
    return params | {"sampling_seed": derived}


def _build_response(
    outputs: list[dict[str, object]],
    *,
    prompt_len: int,
    prompt_start: int,
    logprob_start_len: int,
    temperature: float,
    options: SampleOptions,
    routing_replay: RoutingConfig | None = None,
) -> SampleResponse:
    sequences: list[SampledSequence] = []
    for seq_idx, entry in enumerate(outputs):
        raw_ids = entry.get("output_ids")
        tokens = [int(tok) for tok in raw_ids] if isinstance(raw_ids, list) else []
        meta = entry.get("meta_info")
        meta_dict = meta if isinstance(meta, dict) else {}
        if temperature == 0.0:
            logprobs = [0.0] * len(tokens)
        else:
            raw_lps = meta_dict.get("output_token_logprobs")
            lp_list = raw_lps if isinstance(raw_lps, list) else []
            if len(lp_list) < len(tokens):
                raise RuntimeError(
                    f"SGLang returned {len(lp_list)} output logprobs for {len(tokens)} tokens "
                    f"in sequence {seq_idx}"
                )
            logprobs = [
                _first_logprob(lp_list[i], f"output_token_logprobs[{seq_idx}][{i}]")
                for i in range(len(tokens))
            ]
        finish = meta_dict.get("finish_reason")
        finish_type = finish.get("type") if isinstance(finish, dict) else "length"
        stop_reason = "stop" if finish_type in ("stop", "eos") else "length"

        seq_topk: TopkLogprobs | None = None
        if options.topk_sample_logprobs > 0:
            raw_top = meta_dict.get("output_top_logprobs")
            top_rows = raw_top if isinstance(raw_top, list) else []
            if len(top_rows) < len(tokens):
                raise RuntimeError(
                    f"SGLang returned {len(top_rows)} output top-k rows for {len(tokens)} tokens "
                    f"in sequence {seq_idx}"
                )
            for i in range(len(tokens)):
                row = top_rows[i]
                if not isinstance(row, list) or not row:
                    raise RuntimeError(f"SGLang omitted output_top_logprobs[{seq_idx}][{i}]")
            seq_topk = _pack_topk(
                top_rows[: len(tokens)], len(tokens), options.topk_sample_logprobs
            )
        routed_experts = (
            _extract_routed_experts(
                meta_dict, routing_replay, max(0, prompt_len + len(tokens) - 1), seq_idx
            )
            if routing_replay is not None
            else None
        )
        sequences.append(
            SampledSequence(
                tokens=tokens,
                logprobs=logprobs,
                stop_reason=stop_reason,
                topk_logprobs=seq_topk,
                routed_experts=routed_experts,
                num_experts=routing_replay.num_experts if routed_experts is not None else None,
            )
        )

    first_meta_obj = outputs[0].get("meta_info") if outputs else {}
    first_meta = first_meta_obj if isinstance(first_meta_obj, dict) else {}

    prompt_logprobs = (
        _extract_prompt_logprobs(first_meta, prompt_len, prompt_start, logprob_start_len)
        if options.prompt_logprobs
        else None
    )
    topk_prompt = (
        _extract_topk_prompt(
            first_meta,
            prompt_len,
            prompt_start,
            logprob_start_len,
            options.topk_prompt_logprobs,
        )
        if options.topk_prompt_logprobs > 0
        else None
    )
    target_values = (
        _extract_target_prompt(first_meta, options.target_rows, options.target_tokens)
        if options.target_rows
        else None
    )
    return SampleResponse(
        sequences,
        prompt_logprobs,
        topk_prompt_logprobs=topk_prompt,
        target_prompt_logprobs=target_values,
    )


def _extract_prompt_logprobs(
    meta: dict[str, object],
    prompt_len: int,
    prompt_start: int,
    logprob_start_len: int,
) -> list[float | None]:
    raw = meta.get("input_token_logprobs")
    rows = raw if isinstance(raw, list) else []
    result: list[float | None] = [None] * prompt_len
    for pos in range(prompt_start, prompt_len):
        idx = pos - logprob_start_len
        if idx < 0 or idx >= len(rows) or rows[idx] is None:
            raise RuntimeError(f"SGLang omitted input_token_logprobs at prompt position {pos}")
        result[pos] = _first_logprob(rows[idx], f"input_token_logprobs[{pos}]")
    return result


def _extract_topk_prompt(
    meta: dict[str, object],
    prompt_len: int,
    prompt_start: int,
    logprob_start_len: int,
    k: int,
) -> TopkLogprobs:
    raw = meta.get("input_top_logprobs")
    rows = raw if isinstance(raw, list) else []
    selected: list[object] = [None] * prompt_len
    for pos in range(prompt_start, prompt_len):
        idx = pos - logprob_start_len
        if idx < 0 or idx >= len(rows) or not isinstance(rows[idx], list) or not rows[idx]:
            raise RuntimeError(f"SGLang omitted input_top_logprobs at prompt position {pos}")
        selected[pos] = rows[idx]
    return _pack_topk(selected, prompt_len, k)


def _extract_target_prompt(
    meta: dict[str, object],
    target_rows: list[int],
    target_tokens: list[int],
) -> list[float]:
    raw = meta.get("input_token_ids_logprobs")
    rows = raw if isinstance(raw, list) else []
    cache: dict[int, dict[int, float]] = {}
    values: list[float] = []
    for row, token_id in zip(target_rows, target_tokens, strict=True):
        # Row `i` scores prompt position `i + 1` (with `logprob_start_len == 0`).
        pos = row + 1
        by_token = cache.get(pos)
        if by_token is None:
            if pos >= len(rows) or not isinstance(rows[pos], list):
                raise RuntimeError(f"SGLang omitted input_token_ids_logprobs for prompt row {row}")
            by_token = {}
            for entry in rows[pos]:
                tok, lp = _unpack_logprob_pair(entry, f"input_token_ids_logprobs[{row}]")
                by_token[tok] = lp
            cache[pos] = by_token
        if token_id not in by_token:
            raise RuntimeError(
                f"SGLang omitted target token {token_id} in input_token_ids_logprobs row {row}"
            )
        values.append(by_token[token_id])
    return values


def _pack_topk(rows: list[object], length: int, k: int) -> TopkLogprobs:
    token_ids: list[int] = []
    logprobs: list[float] = []
    for i in range(length):
        row = rows[i] if i < len(rows) else None
        if not isinstance(row, list) or not row:
            token_ids.extend([0] * k)
            logprobs.extend([_MASK_LOGPROB] * k)
            continue
        pairs = sorted(
            (_unpack_logprob_pair(entry, f"topk[{i}]") for entry in row),
            key=lambda item: (-item[1], item[0]),
        )[:k]
        for tok, lp in pairs:
            token_ids.append(tok)
            logprobs.append(lp)
        pad = k - len(pairs)
        if pad > 0:
            token_ids.extend([0] * pad)
            logprobs.extend([_MASK_LOGPROB] * pad)
    return TopkLogprobs(token_ids=token_ids, logprobs=logprobs, k=k, length=length)


def _extract_routed_experts(
    meta: dict[str, object],
    cfg: RoutingConfig,
    expected_rows: int,
    seq_idx: int,
) -> TensorData | None:
    if expected_rows == 0:
        return None
    raw = meta.get("routed_experts")
    if not isinstance(raw, str) or not raw:
        raise RuntimeError(
            f"SGLang omitted routed_experts for sequence {seq_idx} with routing_replay enabled"
        )
    try:
        decoded = np.frombuffer(base64.b64decode(raw.encode("ascii")), dtype=np.int32)
    except ValueError as exc:
        raise RuntimeError(
            f"SGLang returned corrupt routed_experts for sequence {seq_idx}: {exc}"
        ) from exc
    stride = cfg.num_layers * cfg.topk
    if decoded.size == 0 or decoded.size % stride != 0:
        raise RuntimeError(
            f"SGLang returned {decoded.size} routed_experts entries for sequence {seq_idx}, "
            f"not a positive multiple of {cfg.num_layers}x{cfg.topk}"
        )
    total_tokens = decoded.size // stride
    if total_tokens != expected_rows:
        raise RuntimeError(
            f"SGLang returned {total_tokens} routed_experts rows for sequence {seq_idx}, "
            f"expected {expected_rows}"
        )
    if int(decoded.min()) < 0 or int(decoded.max()) >= cfg.num_experts:
        raise RuntimeError(
            f"SGLang returned out-of-range routed_experts id in sequence {seq_idx} "
            f"(expected [0, {cfg.num_experts}))"
        )
    arr = np.ascontiguousarray(decoded.reshape(total_tokens, cfg.num_layers, cfg.topk), np.int16)
    return TensorData.from_buffer(memoryview(arr), "int16", list(arr.shape))


def _first_logprob(entry: object, context: str) -> float:
    if not isinstance(entry, (list, tuple)) or not entry:
        raise RuntimeError(f"SGLang returned malformed logprob entry for {context}: {entry!r}")
    return _require_logprob(entry[0], context)


def _unpack_logprob_pair(entry: object, context: str) -> tuple[int, float]:
    if not isinstance(entry, (list, tuple)) or len(entry) < 2:
        raise RuntimeError(f"SGLang returned malformed logprob pair for {context}: {entry!r}")
    raw_tok = entry[1]
    if isinstance(raw_tok, bool) or not isinstance(raw_tok, int):
        raise RuntimeError(f"SGLang returned non-integer token id for {context}: {raw_tok!r}")
    return raw_tok, _require_logprob(entry[0], context)


def _require_logprob(value: object, context: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RuntimeError(f"SGLang returned non-numeric logprob for {context}: {value!r}")
    parsed = float(value)
    if not math.isfinite(parsed):
        raise RuntimeError(f"SGLang returned non-finite logprob for {context}: {parsed!r}")
    return parsed
