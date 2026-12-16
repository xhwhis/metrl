from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass

from metrl.engines.mlx.lora import Backbone, CheckpointedLayer, LanguageModel, Lora, project
from metrl.worker import Base
from mlx_lm.tokenizer_utils import TokenizerWrapper

import mlx.core as mx

# MLX 0.32 attends at most 8 queries with kernels that have no backward pass,
# so shorter inputs are padded; causal attention keeps the padding from
# changing earlier positions.
MIN_LENGTH = 9

# Sequence slice projected through the unembedding at once so long training
# sequences never materialize a full `(length, vocab)` float32 logits tensor.
SCORE_CHUNK_SIZE = 512


@dataclass(frozen=True, slots=True)
class Loaded:
    """A resident base that the trainer and sampler share. Calls on it run only
    on the compute thread, and each installs its own deltas first."""

    model: LanguageModel
    backbone: Backbone | None
    checkpointed: tuple[CheckpointedLayer, ...]
    tokenizer: TokenizerWrapper
    layers: dict[str, Lora]
    vocab: int
    eos: frozenset[int]
    # What the worker reports for it.
    described: Base

    def check(self, tokens: list[int], what: str) -> None:
        """Raises for token ids the base cannot embed."""
        if any(not 0 <= token < self.vocab for token in tokens):
            raise ValueError(f"{what} must be token ids below {self.vocab}")


@contextmanager
def checkpointing(layers: tuple[CheckpointedLayer, ...]) -> Generator[None]:
    """Enables layer activation checkpointing for the block and restores
    pass-through mode on exit."""
    for layer in layers:
        layer.checkpoint = True
    try:
        yield
    finally:
        for layer in layers:
            layer.checkpoint = False


def hidden_states(backbone: Backbone, tokens: mx.array) -> mx.array:
    """Backbone hidden states for `tokens` of shape `(N,)`, padded to
    `MIN_LENGTH` and sliced back to `(N, dim)`."""
    length = tokens.size
    padded = mx.pad(tokens, (0, max(0, MIN_LENGTH - length)))
    return backbone(padded[None])[0, :length]


def chunk_logprobs(unembed: Lora, hidden: mx.array, targets: mx.array) -> mx.array:
    """Projects `hidden` (`(C, dim)`) to float32 logits and returns each
    target's logprob, matching `targets` shape `(C,)` or `(C, K)`."""
    return _logprobs(project(unembed, hidden).astype(mx.float32), targets)


def score_hidden(unembed: Lora, hidden: mx.array, targets: mx.array) -> mx.array:
    """Scores `hidden` (`(N, dim)`) against `targets` in `SCORE_CHUNK_SIZE`
    slices, evaluating each slice so only one chunk of float32 logits is alive
    at a time."""
    length = hidden.shape[0]
    chunks: list[mx.array] = []
    for start in range(0, length, SCORE_CHUNK_SIZE):
        end = min(start + SCORE_CHUNK_SIZE, length)
        chunk = chunk_logprobs(unembed, hidden[start:end], targets[start:end])
        mx.eval(chunk)
        chunks.append(chunk)
    return chunks[0] if len(chunks) == 1 else mx.concatenate(chunks, axis=0)


def score(model: LanguageModel, tokens: mx.array, targets: mx.array) -> mx.array:
    """Each target's logprob given the tokens up to and including its position,
    in float32. `targets` has shape `(N,)` or `(N, K)`, and the result matches
    its shape."""
    length = tokens.size
    padded = mx.pad(tokens, (0, max(0, MIN_LENGTH - length)))
    logits = model(padded[None])[0, :length].astype(mx.float32)
    return _logprobs(logits, targets)


def _logprobs(logits: mx.array, targets: mx.array) -> mx.array:
    lse = mx.logsumexp(logits, axis=-1)
    if targets.ndim == 2:
        picked = mx.take_along_axis(logits, targets, axis=-1)
        return picked - lse[:, None]
    picked = mx.take_along_axis(logits, targets[:, None], axis=-1)[:, 0]
    return picked - lse
