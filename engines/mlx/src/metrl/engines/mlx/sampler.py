import secrets
from dataclasses import dataclass
from typing import cast

from metrl.engines.mlx import lora
from metrl.engines.mlx.model import Loaded
from metrl.worker import (
    Adapter,
    AdapterCache,
    ComputeThread,
    Context,
    PromptAltTokens,
    SampledSequence,
    SampleOptions,
    SampleResponse,
    SamplingParams,
    TopkLogprobs,
)
from mlx_lm.models.cache import KVCache

import mlx.core as mx

# Tinker's sentinel logprob for unscored or padded top-k entries.
_MASK_LOGPROB = -99999.0

# Prompt chunk size for KV-cache prefill so long prompts never materialize a
# full `(prompt_len, vocab)` float32 logits tensor or quadratic attention block.
_PREFILL_STEP_SIZE = 512

# Working memory cap for chunked `mx.random.categorical` draws in
# `prompt_alt_tokens_k` so large `(prompt_len - 1, k, vocab)` Gumbel buffers
# never OOM.
_ALT_BUDGET_BYTES = 64 << 20


@dataclass(frozen=True, slots=True)
class _Prefill:
    last_logits: mx.array
    prompt_logprobs: list[float | None] | None
    topk_prompt_logprobs: TopkLogprobs | None
    target_prompt_logprobs: list[float] | None
    prompt_alt_tokens: PromptAltTokens | None


class Sampler:
    """Decodes every sample of a request as one batch over the prompt's shared
    KV cache. Without `stop`, a sequence ends at the tokenizer's
    end-of-sequence tokens; stop strings end it once the decoded completion
    contains one. The stopping token is part of the completion."""

    def __init__(
        self, compute: ComputeThread, bases: dict[str, Loaded], cached_adapters: int
    ) -> None:
        self._compute = compute
        self._bases = bases
        self._adapters = AdapterCache[dict[str, lora.Delta]](cached_adapters)

    def has_adapter(self, key: str) -> bool:
        return key in self._adapters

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
        base = self._bases.get(base_model)
        if base is None:
            raise ValueError(f"this worker does not sample {base_model}")
        base.check(prompt, "prompt")
        if options.target_tokens:
            base.check(options.target_tokens, "target_prompt_logprobs")
        stop = sampling_params.stop
        stop_tokens = base.eos if stop is None else {t for t in stop if isinstance(t, int)}
        stop_strings = [] if stop is None else [s for s in stop if isinstance(s, str)]
        deltas: dict[str, lora.Delta] = {}
        if adapter is not None:
            with ctx.span("load_adapter"):
                deltas = await self._deltas(base, adapter)
        seed = secrets.randbits(64) if sampling_params.seed is None else sampling_params.seed

        def run() -> SampleResponse:
            lora.install(base.layers, deltas)
            return _sample(
                ctx,
                base,
                prompt,
                num_samples,
                sampling_params,
                frozenset(stop_tokens),
                stop_strings,
                seed,
                options,
            )

        with ctx.span("compute"):
            return await self._compute.run(run)

    async def _deltas(self, base: Loaded, adapter: Adapter) -> dict[str, lora.Delta]:
        async def load() -> dict[str, lora.Delta]:
            weights = await adapter.load()

            def convert() -> dict[str, lora.Delta]:
                deltas = lora.from_weights(
                    base.layers, weights.rank, weights.alpha, weights.tensors
                )
                mx.eval([(delta.a, delta.b) for delta in deltas.values()])
                return deltas

            return await self._compute.run(convert)

        return await self._adapters.get(adapter, load)


def _prefill(
    ctx: Context,
    base: Loaded,
    prompt: list[int],
    params: SamplingParams,
    seed: int,
    options: SampleOptions,
    cache: list[KVCache],
) -> _Prefill | None:
    prompt_len = len(prompt)
    before_len = prompt_len - 1
    prompt_start = (
        prompt_len - options.prompt_logprobs_last_n
        if options.prompt_logprobs_last_n is not None
        else 1
    )
    row_start = prompt_start - 1
    topk_k = options.topk_prompt_logprobs
    alt_k = options.prompt_alt_tokens_k

    prompt_logprobs: list[float | None] | None = (
        [None] * prompt_start if options.prompt_logprobs else None
    )
    topk_ids = [0] * (prompt_start * topk_k) if topk_k > 0 else []
    topk_lps = [_MASK_LOGPROB] * (prompt_start * topk_k) if topk_k > 0 else []
    target_values: list[float] | None = (
        [0.0] * len(options.target_rows) if options.target_rows else None
    )
    targets_by_chunk: dict[int, list[tuple[int, int, int]]] = {}
    for index, (row, tok) in enumerate(
        zip(options.target_rows, options.target_tokens, strict=True)
    ):
        targets_by_chunk.setdefault(row // _PREFILL_STEP_SIZE, []).append((index, row, tok))
    alt_tokens: list[int] = []
    alt_logprobs: list[float] = []
    alt_key = mx.random.key((seed ^ 0x9E3779B97F4A7C15) & ((1 << 64) - 1))

    for start in range(0, before_len, _PREFILL_STEP_SIZE):
        if ctx.is_cancelled():
            return None
        end = min(start + _PREFILL_STEP_SIZE, before_len)
        chunk_targets = targets_by_chunk.get(start // _PREFILL_STEP_SIZE)
        needs_score = (options.prompt_logprobs or topk_k > 0) and end > row_start
        needs_logits = needs_score or chunk_targets is not None or alt_k > 0
        chunk_input = mx.array([prompt[start:end]])
        if not needs_logits:
            # Discarding the logits lets MLX skip evaluating `lm_head` on this chunk.
            base.model(chunk_input, cache=cache)
            mx.eval([layer.state for layer in cache])
            if end < before_len:
                mx.clear_cache()
            continue

        raw_logits = base.model(chunk_input, cache=cache)[0]
        if needs_score:
            score_from = max(start, row_start)
            scored_before = raw_logits[score_from - start :].astype(mx.float32)
            scored_lse = mx.logsumexp(scored_before, axis=-1, keepdims=True)
            if prompt_logprobs is not None:
                picked = mx.take_along_axis(
                    scored_before,
                    mx.array(prompt[score_from + 1 : end + 1], dtype=mx.int32)[:, None],
                    axis=-1,
                )[:, 0]
                prompt_logprobs.extend(cast(list[float], (picked - scored_lse[:, 0]).tolist()))
            if topk_k > 0:
                row_ids, row_lps = _topk_rows(scored_before, scored_lse, topk_k)
                for r_ids, r_lps in zip(row_ids, row_lps, strict=True):
                    topk_ids.extend(r_ids)
                    topk_lps.extend(r_lps)

        if chunk_targets is not None and target_values is not None:
            min_row = min(row for _, row, _ in chunk_targets)
            max_row = max(row for _, row, _ in chunk_targets)
            slice_before = raw_logits[min_row - start : max_row - start + 1].astype(mx.float32)
            slice_lse = mx.logsumexp(slice_before, axis=-1)
            rel_rows = mx.array([row - min_row for _, row, _ in chunk_targets], dtype=mx.int32)
            toks = mx.array([tok for _, _, tok in chunk_targets], dtype=mx.int32)
            vals = cast(list[float], (slice_before[rel_rows, toks] - slice_lse[rel_rows]).tolist())
            for (index, _, _), value in zip(chunk_targets, vals, strict=True):
                target_values[index] = value

        if alt_k > 0:
            chunk_alt_toks, chunk_alt_lps, alt_key = _sample_prompt_alt_chunk(
                raw_logits, alt_k, params.temperature, alt_key
            )
            alt_tokens.extend(chunk_alt_toks)
            alt_logprobs.extend(chunk_alt_lps)

        mx.eval([layer.state for layer in cache])
        if end < before_len:
            mx.clear_cache()

    if ctx.is_cancelled():
        return None
    last_logits = base.model(mx.array([[prompt[-1]]]), cache=cache)[0].astype(mx.float32)
    return _Prefill(
        last_logits=last_logits,
        prompt_logprobs=prompt_logprobs,
        topk_prompt_logprobs=(
            TopkLogprobs(token_ids=topk_ids, logprobs=topk_lps, k=topk_k, length=prompt_len)
            if topk_k > 0
            else None
        ),
        target_prompt_logprobs=target_values,
        prompt_alt_tokens=(
            PromptAltTokens(tokens=alt_tokens, logprobs=alt_logprobs, rows=before_len, k=alt_k)
            if alt_k > 0
            else None
        ),
    )


def _sample(
    ctx: Context,
    base: Loaded,
    prompt: list[int],
    num_samples: int,
    params: SamplingParams,
    stop_tokens: frozenset[int],
    stop_strings: list[str],
    seed: int,
    options: SampleOptions,
) -> SampleResponse:
    if ctx.is_cancelled():
        return SampleResponse([], None)
    cache = [KVCache() for _ in base.model.layers]
    prefill = _prefill(ctx, base, prompt, params, seed, options, cache)
    if prefill is None:
        return SampleResponse([], None)
    key = mx.random.key(seed)

    # Every sample continues from the prompt's keys and values.
    for layer in cache:
        keys, values, offset = layer.state
        layer.state = (
            mx.repeat(keys[..., :offset, :], num_samples, axis=0),
            mx.repeat(values[..., :offset, :], num_samples, axis=0),
            offset,
        )
    next_logits = mx.repeat(prefill.last_logits, num_samples, axis=0)
    tokens: list[list[int]] = [[] for _ in range(num_samples)]
    logprobs: list[list[float]] = [[] for _ in range(num_samples)]
    topk_sample_k = options.topk_sample_logprobs
    seq_topk_ids: list[list[int]] = [[] for _ in range(num_samples)]
    seq_topk_lps: list[list[float]] = [[] for _ in range(num_samples)]
    stop_window = (
        max(32, max(len(text.encode("utf-8")) for text in stop_strings) * 2 + 16)
        if stop_strings
        else 0
    )
    stopped = [False] * num_samples
    for _ in range(params.max_tokens):
        if ctx.is_cancelled():
            break
        if topk_sample_k > 0:
            step_lse = mx.logsumexp(next_logits, axis=-1, keepdims=True)
            step_ids, step_lps = _topk_rows(next_logits, step_lse, topk_sample_k)
        else:
            step_ids, step_lps = [], []
        key, draw = mx.random.split(key)
        chosen, chosen_logprobs = _draw(next_logits, params, draw)
        for index, (token, logprob) in enumerate(
            zip(
                cast(list[int], chosen.tolist()),
                cast(list[float], chosen_logprobs.tolist()),
                strict=True,
            )
        ):
            if stopped[index]:
                continue
            tokens[index].append(token)
            logprobs[index].append(logprob)
            if topk_sample_k > 0:
                seq_topk_ids[index].extend(step_ids[index])
                seq_topk_lps[index].extend(step_lps[index])
            if token in stop_tokens:
                stopped[index] = True
            elif stop_strings:
                suffix = base.tokenizer.decode(tokens[index][-stop_window:])
                stopped[index] = any(text in suffix for text in stop_strings)
        if all(stopped):
            break
        next_logits = base.model(chosen[:, None], cache=cache)[:, -1].astype(mx.float32)
    sequences = [
        SampledSequence(
            tokens=tokens[index],
            logprobs=logprobs[index],
            stop_reason="stop" if stopped[index] else "length",
            topk_logprobs=(
                TopkLogprobs(
                    token_ids=seq_topk_ids[index],
                    logprobs=seq_topk_lps[index],
                    k=topk_sample_k,
                    length=len(tokens[index]),
                )
                if topk_sample_k > 0
                else None
            ),
        )
        for index in range(num_samples)
    ]
    return SampleResponse(
        sequences,
        prefill.prompt_logprobs,
        topk_prompt_logprobs=prefill.topk_prompt_logprobs,
        target_prompt_logprobs=prefill.target_prompt_logprobs,
        prompt_alt_tokens=prefill.prompt_alt_tokens,
    )


def _sample_prompt_alt_chunk(
    before: mx.array, alt_k: int, temperature: float, alt_key: mx.array
) -> tuple[list[int], list[float], mx.array]:
    """Draws `alt_k` alternative tokens per prompt position (`before`: `[N, V]`)
    under temperature-scaled logits and returns their unscaled log-probabilities
    plus the advanced PRNG key, chunking rows and draws within `_ALT_BUDGET_BYTES`."""
    rows, vocab = before.shape
    if rows == 0:
        return [], [], alt_key
    if temperature == 0:
        f32 = before.astype(mx.float32)
        row_lse = mx.logsumexp(f32, axis=-1, keepdims=True)
        top_tok = mx.argmax(f32, axis=-1, keepdims=True)
        top_lp = mx.take_along_axis(f32, top_tok, axis=-1) - row_lse
        draws = mx.repeat(top_tok, alt_k, axis=-1)
        draw_lps = mx.repeat(top_lp, alt_k, axis=-1)
        return (
            cast(list[int], draws.reshape(-1).tolist()),
            cast(list[float], draw_lps.reshape(-1).tolist()),
            alt_key,
        )
    k_chunk = max(1, min(alt_k, _ALT_BUDGET_BYTES // max(1, vocab * 4)))
    row_chunk = max(1, min(rows, _ALT_BUDGET_BYTES // max(1, k_chunk * vocab * 4)))
    alt_tokens: list[int] = []
    alt_logprobs: list[float] = []
    for row_start in range(0, rows, row_chunk):
        chunk = before[row_start : row_start + row_chunk].astype(mx.float32)
        row_lse = mx.logsumexp(chunk, axis=-1, keepdims=True)
        scaled = (chunk - mx.max(chunk, axis=-1, keepdims=True)) / temperature
        if k_chunk == alt_k:
            alt_key, subkey = mx.random.split(alt_key)
            draws = mx.random.categorical(scaled, num_samples=alt_k, key=subkey)
        else:
            parts: list[mx.array] = []
            for k_start in range(0, alt_k, k_chunk):
                alt_key, subkey = mx.random.split(alt_key)
                part = mx.random.categorical(
                    scaled, num_samples=min(k_chunk, alt_k - k_start), key=subkey
                )
                mx.eval(part)
                parts.append(part)
            draws = mx.concatenate(parts, axis=-1)
        draw_lps = mx.take_along_axis(chunk, draws, axis=-1) - row_lse
        mx.eval(draws, draw_lps)
        alt_tokens.extend(cast(list[int], draws.reshape(-1).tolist()))
        alt_logprobs.extend(cast(list[float], draw_lps.reshape(-1).tolist()))
    return alt_tokens, alt_logprobs, alt_key


def _topk_rows(
    logits: mx.array, lse: mx.array, k: int
) -> tuple[list[list[int]], list[list[float]]]:
    """Top `k` `(token_id, logprob)` pairs for each row of `logits` (`[N, V]`)
    with per-row `logsumexp` `lse` (`[N, 1]`), sorted descending by logprob
    with ties among the partitioned top `k` broken to the lower token id (exact
    ties at the `k`-th boundary follow `mx.argpartition`); padded with sentinel
    if `k > V`."""
    vocab = logits.shape[-1]
    take = min(k, vocab)
    if take < vocab:
        idx = mx.argpartition(-logits, kth=take - 1, axis=-1)[:, :take]
        vals = mx.take_along_axis(logits, idx, axis=-1) - lse
        raw_ids = cast(list[list[int]], idx.tolist())
        raw_vals = cast(list[list[float]], vals.tolist())
    else:
        raw_ids = [list(range(vocab)) for _ in range(logits.shape[0])]
        raw_vals = cast(list[list[float]], (logits - lse).tolist())
    pad = k - take
    out_ids: list[list[int]] = []
    out_vals: list[list[float]] = []
    for row_ids, row_vals in zip(raw_ids, raw_vals, strict=True):
        pairs = sorted(zip(row_ids, row_vals, strict=True), key=lambda item: (-item[1], item[0]))
        ids = [tok for tok, _ in pairs]
        vals_row = [lp for _, lp in pairs]
        if pad > 0:
            ids.extend([0] * pad)
            vals_row.extend([_MASK_LOGPROB] * pad)
        out_ids.append(ids)
        out_vals.append(vals_row)
    return out_ids, out_vals


def _draw(logits: mx.array, params: SamplingParams, key: mx.array) -> tuple[mx.array, mx.array]:
    """One token per row, and its logprob under the distribution it was drawn
    from: after temperature, then `top_k`, then `top_p`."""
    if params.temperature == 0:
        return mx.argmax(logits, axis=-1), mx.zeros(logits.shape[0])
    scaled = logits / params.temperature
    if 0 < params.top_k < scaled.shape[-1]:
        kth = mx.topk(scaled, params.top_k, axis=-1).min(axis=-1, keepdims=True)
        scaled = mx.where(scaled < kth, -mx.inf, scaled)
    distribution = scaled - mx.logsumexp(scaled, axis=-1, keepdims=True)
    if params.top_p < 1:
        # Keeps the most likely tokens until their mass reaches `top_p`.
        order = mx.argsort(-distribution, axis=-1)
        ordered = mx.take_along_axis(distribution, order, axis=-1)
        before = mx.cumsum(mx.exp(ordered), axis=-1) - mx.exp(ordered)
        kept = mx.put_along_axis(
            mx.zeros(distribution.shape, dtype=mx.bool_), order, before < params.top_p, axis=-1
        )
        distribution = mx.where(kept, distribution, -mx.inf)
        distribution = distribution - mx.logsumexp(distribution, axis=-1, keepdims=True)
    chosen = mx.random.categorical(distribution, key=key)
    return chosen, mx.take_along_axis(distribution, chosen[:, None], axis=-1)[:, 0]
