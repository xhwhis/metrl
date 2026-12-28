import math
import random
import secrets
import struct
from itertools import accumulate

from metrl.engines.mock import lm
from metrl.engines.mock.fault import Faults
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
    TensorData,
    TopkLogprobs,
)

# Tinker's sentinel logprob for unscored or padded top-k entries.
_MASK_LOGPROB = -99999.0
# Synthetic MoE geometry when `[engine.mock] routing_replay = true`.
_MOCK_ROUTING_LAYERS = 2
_MOCK_ROUTING_TOPK = 2
_MOCK_ROUTING_EXPERTS = 8


class Sampler:
    """Samples the fake language model in `lm`, so samples are reproducible
    for a seed and change with the adapter. There is no tokenizer and no
    end-of-sequence token: only token-id stops end a sequence early."""

    def __init__(
        self,
        compute: ComputeThread,
        faults: Faults,
        cached_adapters: int,
        *,
        routing_replay: bool = False,
    ) -> None:
        self._compute = compute
        self._faults = faults
        self._adapters = AdapterCache[bytes](cached_adapters)
        self._routing_replay = routing_replay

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
        await self._faults.before("sample")
        stop = sampling_params.stop or []
        if any(isinstance(token, str) for token in stop):
            raise ValueError("the mock engine has no tokenizer; stop must be token ids")
        stop_tokens = frozenset(token for token in stop if isinstance(token, int))
        if options.prompt_logprobs and max(prompt) >= lm.VOCAB:
            raise ValueError(f"the mock engine scores token ids below {lm.VOCAB} only")
        if any(token < 0 or token >= lm.VOCAB for token in options.target_tokens):
            raise ValueError(f"the mock engine scores token ids below {lm.VOCAB} only")
        # A digest of the weights the request samples.
        weights = lm.base(base_model)
        if adapter is not None:
            with ctx.span("load_adapter"):
                weights = await self._adapted(base_model, adapter)
        seed = secrets.randbits(64) if sampling_params.seed is None else sampling_params.seed
        with ctx.span("compute"):
            return await self._compute.run(
                lambda: _sample(
                    ctx,
                    weights,
                    prompt,
                    num_samples,
                    sampling_params,
                    stop_tokens,
                    seed,
                    options,
                    routing_replay=self._routing_replay,
                )
            )

    async def _adapted(self, base_model: str, adapter: Adapter) -> bytes:
        """A digest of `base_model`'s weights with `adapter` applied."""

        async def load() -> bytes:
            loaded = await adapter.load()
            return await self._compute.run(lambda: lm.adapted(base_model, loaded))

        return await self._adapters.get(adapter, load)


def _sample(
    ctx: Context,
    weights: bytes,
    prompt: list[int],
    num_samples: int,
    params: SamplingParams,
    stop_tokens: frozenset[int],
    seed: int,
    options: SampleOptions,
    *,
    routing_replay: bool = False,
) -> SampleResponse:
    if ctx.is_cancelled():
        return SampleResponse([], None)
    context = lm.context(weights)
    prompt_len = len(prompt)
    prompt_start = (
        prompt_len - options.prompt_logprobs_last_n
        if options.prompt_logprobs_last_n is not None
        else 1
    )
    prompt_logprobs: list[float | None] | None = [] if options.prompt_logprobs else None
    topk_prompt_k = options.topk_prompt_logprobs
    topk_prompt_ids: list[int] = []
    topk_prompt_lps: list[float] = []
    targets_by_row: dict[int, list[tuple[int, int]]] = {}
    for idx, (row, tok) in enumerate(zip(options.target_rows, options.target_tokens, strict=True)):
        targets_by_row.setdefault(row, []).append((idx, tok))
    target_values: list[float] | None = (
        [0.0] * len(options.target_rows) if options.target_rows else None
    )
    alt_k = options.prompt_alt_tokens_k
    alt_rng = random.Random(f"{seed}/alt") if alt_k > 0 else None
    alt_tokens: list[int] = []
    alt_logprobs: list[float] = []

    for position, token in enumerate(prompt):
        if position == 0:
            if prompt_logprobs is not None:
                prompt_logprobs.append(None)
            if topk_prompt_k > 0:
                topk_prompt_ids.extend([0] * topk_prompt_k)
                topk_prompt_lps.extend([_MASK_LOGPROB] * topk_prompt_k)
        else:
            row = position - 1
            in_suffix = position >= prompt_start
            need_logits = (
                (options.prompt_logprobs and in_suffix)
                or (topk_prompt_k > 0 and in_suffix)
                or (row in targets_by_row)
                or alt_k > 0
            )
            raw_logits = lm.logits(context) if need_logits else []
            raw_lp = lm.logprobs(raw_logits) if need_logits else []
            if prompt_logprobs is not None:
                prompt_logprobs.append(raw_lp[token] if in_suffix else None)
            if topk_prompt_k > 0:
                if in_suffix:
                    row_ids, row_lps = _topk_row(raw_lp, topk_prompt_k)
                    topk_prompt_ids.extend(row_ids)
                    topk_prompt_lps.extend(row_lps)
                else:
                    topk_prompt_ids.extend([0] * topk_prompt_k)
                    topk_prompt_lps.extend([_MASK_LOGPROB] * topk_prompt_k)
            if target_values is not None and row in targets_by_row:
                for out_idx, target_tok in targets_by_row[row]:
                    target_values[out_idx] = raw_lp[target_tok]
            if alt_k > 0 and alt_rng is not None:
                if params.temperature == 0:
                    best = max(range(lm.VOCAB), key=lambda t: (raw_logits[t], -t))
                    drawn = [best] * alt_k
                else:
                    top = max(raw_logits)
                    scaled = lm.logprobs([(v - top) / params.temperature for v in raw_logits])
                    probs = [math.exp(v) for v in scaled]
                    drawn = alt_rng.choices(range(lm.VOCAB), weights=probs, k=alt_k)
                alt_tokens.extend(drawn)
                alt_logprobs.extend(raw_lp[t] for t in drawn)
        lm.advance(context, token)

    topk_sample_k = options.topk_sample_logprobs
    sequences = []
    for index in range(num_samples):
        if ctx.is_cancelled():
            break
        rng = random.Random(f"{seed}/{index}")
        state = context.copy()
        tokens: list[int] = []
        logprobs: list[float] = []
        seq_topk_ids: list[int] = []
        seq_topk_lps: list[float] = []
        stop_reason = "length"
        for _ in range(params.max_tokens):
            if ctx.is_cancelled():
                break
            raw_logits = lm.logits(state)
            if topk_sample_k > 0:
                row_ids, row_lps = _topk_row(lm.logprobs(raw_logits), topk_sample_k)
                seq_topk_ids.extend(row_ids)
                seq_topk_lps.extend(row_lps)
            candidates = _distribution(raw_logits, params)
            ranked = list(candidates)
            token = rng.choices(ranked, [math.exp(candidates[t]) for t in ranked])[0]
            tokens.append(token)
            logprobs.append(candidates[token])
            lm.advance(state, token)
            if token in stop_tokens:
                stop_reason = "stop"
                break
        seq_topk = (
            TopkLogprobs(
                token_ids=seq_topk_ids,
                logprobs=seq_topk_lps,
                k=topk_sample_k,
                length=len(tokens),
            )
            if topk_sample_k > 0
            else None
        )
        routed_experts = _mock_routed_experts(weights, prompt, tokens) if routing_replay else None
        sequences.append(
            SampledSequence(
                tokens=tokens,
                logprobs=logprobs,
                stop_reason=stop_reason,
                topk_logprobs=seq_topk,
                routed_experts=routed_experts,
                num_experts=_MOCK_ROUTING_EXPERTS if routed_experts is not None else None,
            )
        )
    topk_prompt = (
        TopkLogprobs(
            token_ids=topk_prompt_ids,
            logprobs=topk_prompt_lps,
            k=topk_prompt_k,
            length=prompt_len,
        )
        if topk_prompt_k > 0
        else None
    )
    prompt_alt = (
        PromptAltTokens(
            tokens=alt_tokens,
            logprobs=alt_logprobs,
            rows=prompt_len - 1,
            k=alt_k,
        )
        if alt_k > 0
        else None
    )
    return SampleResponse(
        sequences,
        prompt_logprobs,
        topk_prompt_logprobs=topk_prompt,
        target_prompt_logprobs=target_values,
        prompt_alt_tokens=prompt_alt,
    )


def _mock_routed_experts(
    weights: bytes, prompt: list[int], sampled: list[int]
) -> TensorData | None:
    """Deterministic synthetic `[max(prompt_len + len(sampled) - 1, 0), 2, 2]`
    `int16` expert ids matching SGLang's `P + G - 1` forward-token layout."""
    forward_tokens = (prompt + sampled)[:-1]
    if not forward_tokens:
        return None
    base = weights[0]
    ids: list[int] = []
    for pos, tok in enumerate(forward_tokens):
        for layer in range(_MOCK_ROUTING_LAYERS):
            first = (base + pos + tok + layer) % _MOCK_ROUTING_EXPERTS
            second = (first + 1) % _MOCK_ROUTING_EXPERTS
            ids.extend((first, second))
    packed = struct.pack(f"<{len(ids)}h", *ids)
    return TensorData(
        packed, "int16", [len(forward_tokens), _MOCK_ROUTING_LAYERS, _MOCK_ROUTING_TOPK]
    )


def _topk_row(logprobs: list[float], k: int) -> tuple[list[int], list[float]]:
    """Top `k` `(token_id, logprob)` pairs, descending by logprob with ties to
    the lower token id; padded with sentinel if `k` exceeds the vocabulary."""
    ranked = sorted(range(len(logprobs)), key=lambda token: (-logprobs[token], token))[:k]
    ids = list(ranked)
    vals = [logprobs[token] for token in ranked]
    if len(ids) < k:
        pad = k - len(ids)
        ids.extend([0] * pad)
        vals.extend([_MASK_LOGPROB] * pad)
    return ids, vals


def _distribution(logits: list[float], params: SamplingParams) -> dict[int, float]:
    """The logprob of every token the next draw can pick, most likely first,
    ties to the lower id."""
    ranked = sorted(range(lm.VOCAB), key=lambda token: -logits[token])
    if params.temperature == 0:
        return {ranked[0]: 0.0}
    if params.top_k > 0:
        ranked = ranked[: params.top_k]
    top = logits[ranked[0]]
    scaled = lm.logprobs([(logits[token] - top) / params.temperature for token in ranked])
    if params.top_p < 1:
        mass = list(accumulate(math.exp(logprob) for logprob in scaled))
        kept = next(
            (count for count, total in enumerate(mass, 1) if total >= params.top_p), len(mass)
        )
        ranked = ranked[:kept]
        scaled = lm.logprobs(scaled[:kept])
    return dict(zip(ranked, scaled, strict=True))
