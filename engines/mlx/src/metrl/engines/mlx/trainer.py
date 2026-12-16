import math
import struct
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import cast

import numpy as np
from metrl.engines.mlx import lora, loss
from metrl.engines.mlx.model import (
    SCORE_CHUNK_SIZE,
    Loaded,
    checkpointing,
    chunk_logprobs,
    hidden_states,
    score,
    score_hidden,
)
from metrl.worker import (
    AdamParams,
    AdapterWeights,
    ComputeThread,
    Context,
    Datum,
    ForwardBackwardOutput,
    LoraLayers,
    TensorData,
    TrainingState,
)

import mlx.core as mx
import mlx.optimizers as optim
from mlx.utils import tree_map

# `a` and `b` of every adapted layer of a model, by its path.
type Weights = dict[str, dict[str, mx.array]]


@dataclass(slots=True)
class _Model:
    base: Loaded
    rank: int
    layers: dict[str, lora.Lora]
    weights: Weights
    optimizer: optim.AdamW
    # Gradients summed since the last optimizer step.
    pending: Weights | None = None


class Trainer:
    """LoRA on the selected attention, MLP, and unembedding modules, trained
    with AdamW. Supports `cross_entropy` (1-D and 2-D top-K),
    `importance_sampling`, `ppo`, `cispo`, `dro`, and `gspo`; each loss is a
    sum over tokens, and gradients add up over `forward_backward` calls until
    `optim_step`."""

    def __init__(self, compute: ComputeThread, bases: dict[str, Loaded]) -> None:
        self._compute = compute
        self._bases = bases
        self._models: dict[str, _Model] = {}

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

        def run() -> None:
            selected = lora.selected_layers(base.layers, lora_layers)
            # As PEFT initializes: `a` uniform in ±1/√in and `b` zero, so a new
            # model scores exactly as its base.
            keys = mx.random.split(mx.random.key(seed), len(selected))
            weights = {
                path: {
                    "a": mx.random.uniform(
                        -1 / math.sqrt(layer.input_dims),
                        1 / math.sqrt(layer.input_dims),
                        (layer.input_dims, rank),
                        key=key,
                    ),
                    "b": mx.zeros((rank, layer.output_dims)),
                }
                for key, (path, layer) in zip(keys, selected.items(), strict=True)
            }
            mx.eval(weights)
            self._models[model_id] = _Model(base, rank, selected, weights, _optimizer())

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
        with ctx.span("compute"):
            return await self._compute.run(
                lambda: self._run(model_id, data, loss_fn, loss_fn_config, backward=False)
            )

    async def forward_backward(
        self,
        ctx: Context,
        model_id: str,
        data: list[Datum],
        loss_fn: str,
        loss_fn_config: Mapping[str, float | str],
    ) -> ForwardBackwardOutput:
        with ctx.span("compute"):
            return await self._compute.run(
                lambda: self._run(model_id, data, loss_fn, loss_fn_config, backward=True)
            )

    async def optim_step(
        self, ctx: Context, model_id: str, adam_params: AdamParams
    ) -> dict[str, float]:
        def run() -> dict[str, float]:
            model = self._models[model_id]
            if model.pending is None:
                return {}
            gradients = model.pending
            if adam_params.grad_clip_norm > 0:
                gradients, _ = optim.clip_grad_norm(gradients, adam_params.grad_clip_norm)
            optimizer = model.optimizer
            optimizer.learning_rate = adam_params.learning_rate
            optimizer.betas = [adam_params.beta1, adam_params.beta2]
            optimizer.eps = adam_params.eps
            optimizer.weight_decay = adam_params.weight_decay
            saved_state = _snapshot(optimizer.state)
            try:
                weights = optimizer.apply_gradients(gradients, model.weights)
                mx.eval(weights, optimizer.state)
            except Exception:
                optimizer.state = saved_state
                raise
            model.weights = weights
            model.pending = None
            return {}

        with ctx.span("compute"):
            return await self._compute.run(run)

    async def save_weights_for_sampler(self, ctx: Context, model_id: str) -> AdapterWeights:
        def run() -> AdapterWeights:
            model = self._models[model_id]
            return lora.to_weights(_deltas(model, model.weights), model.rank)

        with ctx.span("compute"):
            return await self._compute.run(run)

    async def save_state(self, ctx: Context, model_id: str) -> TrainingState:
        """Weights as `{path}.a` and `{path}.b`; the optimizer as `step` and,
        once a step has run, `{path}.{a|b}.m` and `.v`."""

        def run() -> TrainingState:
            model = self._models[model_id]
            state = model.optimizer.state
            step = struct.pack("<q", state["step"].item())
            optimizer = {"step": TensorData(step, "int64", [])}
            for path, arrays in model.weights.items():
                if path not in state:
                    break
                for name in arrays:
                    for moment in ("m", "v"):
                        optimizer[f"{path}.{name}.{moment}"] = _tensor(state[path][name][moment])
            weights = {
                f"{path}.{name}": _tensor(array)
                for path, arrays in model.weights.items()
                for name, array in arrays.items()
            }
            return TrainingState(weights=weights, optimizer=optimizer)

        with ctx.span("compute"):
            return await self._compute.run(run)

    async def load_state(self, ctx: Context, model_id: str, state: TrainingState) -> None:
        def run() -> None:
            model = self._models[model_id]
            shapes = {
                path: {
                    "a": [layer.input_dims, model.rank],
                    "b": [model.rank, layer.output_dims],
                }
                for path, layer in model.layers.items()
            }
            names = {f"{path}.{name}" for path, arrays in shapes.items() for name in arrays}
            # The binding builds a new dict on every read.
            tensors = state.weights
            if tensors.keys() != names:
                raise ValueError("the state does not fit this model's base, rank, and layers")
            weights = {
                path: {
                    name: _array(tensors[f"{path}.{name}"], "float32", shape)
                    for name, shape in arrays.items()
                }
                for path, arrays in shapes.items()
            }
            optimizer = _optimizer()
            if (moments := state.optimizer) is not None:
                optimizer.state = _optimizer_state(moments, shapes)
            mx.eval(weights, optimizer.state)
            model.weights, model.optimizer, model.pending = weights, optimizer, None

        with ctx.span("compute"):
            await self._compute.run(run)

    async def load_adapter(self, ctx: Context, model_id: str, weights: AdapterWeights) -> None:
        def run() -> None:
            model = self._models[model_id]
            if weights.rank != model.rank:
                raise ValueError(f"the adapter has rank {weights.rank}, not {model.rank}")
            # The binding builds the tensors anew on every read.
            tensors = weights.tensors
            deltas = lora.from_weights(model.layers, weights.rank, weights.alpha, tensors)
            if deltas.keys() != model.layers.keys() or len(tensors) != 2 * len(deltas):
                raise ValueError("the adapter must adapt exactly the layers this trainer trains")
            # The trainer scales by ALPHA / rank and the adapter by alpha /
            # rank, at the same rank.
            rescale = weights.alpha / lora.ALPHA
            loaded = {
                path: {"a": delta.a, "b": delta.b * rescale} for path, delta in deltas.items()
            }
            mx.eval(loaded)
            model.weights, model.optimizer, model.pending = loaded, _optimizer(), None

        with ctx.span("compute"):
            await self._compute.run(run)

    async def delete_model(self, ctx: Context, model_id: str) -> None:
        def run() -> None:
            # Its arrays are freed on the compute thread once nothing holds
            # them: the popped model goes when this returns, and the base's
            # layers drop the deltas the last call installed, which may be
            # this model's; every call installs its own first. MLX keeps the
            # buffers in its cache, where the next model's arrays of the same
            # shapes reuse them.
            model = self._models.pop(model_id, None)
            if model is not None:
                lora.install(model.base.layers, {})

        with ctx.span("compute"):
            await self._compute.run(run)

    def _run(
        self,
        model_id: str,
        data: list[Datum],
        loss_fn: str,
        loss_fn_config: Mapping[str, float | str],
        *,
        backward: bool,
    ) -> ForwardBackwardOutput:
        spec = loss.parse(loss_fn, loss_fn_config)
        model = self._models[model_id]
        examples = [loss.check_example(model.base, spec, loss_fn, d, i) for i, d in enumerate(data)]
        pending = model.pending
        outputs: list[dict[str, TensorData]] = []
        total = 0.0
        gspo_log_ratio_sum = 0.0
        gspo_clipped = 0
        step = mx.value_and_grad(_objective)
        for example in examples:
            if backward:
                value, logprobs, log_ratio, gradients = _backward_example(
                    model, example, spec, step
                )
                pending = gradients if pending is None else tree_map(mx.add, pending, gradients)
                mx.eval(value, logprobs, log_ratio, pending)
            else:
                value, logprobs, log_ratio = _forward_example(model, example, spec)
                mx.eval(value, logprobs, log_ratio)
            if example.tokens.size > SCORE_CHUNK_SIZE:
                mx.clear_cache()
            total += float(value)
            if isinstance(spec, loss.Gspo):
                lr = float(log_ratio)
                gspo_log_ratio_sum += lr
                seq_ratio = math.inf if lr > 709.0 else math.exp(lr)
                if seq_ratio < spec.clip_low or seq_ratio > spec.clip_high:
                    gspo_clipped += 1
            outputs.append(
                {
                    "logprobs": TensorData(
                        bytes(memoryview(logprobs)), "float32", list(logprobs.shape)
                    )
                }
            )
        if backward:
            model.pending = pending
        if isinstance(spec, loss.Gspo):
            count = len(examples)
            return ForwardBackwardOutput(
                outputs,
                {
                    "loss:sum": total,
                    "gspo_sequence_log_ratio:mean": gspo_log_ratio_sum / count if count else 0.0,
                    "gspo_clipped_fraction:mean": gspo_clipped / count if count else 0.0,
                },
            )
        return ForwardBackwardOutput(outputs, {"loss:sum": total})


def _optimizer() -> optim.AdamW:
    return optim.AdamW(learning_rate=0.0, bias_correction=True)


def _snapshot(tree: dict[str, object]) -> dict[str, object]:
    """Shallow container copy of an optimizer state tree, sharing immutable
    arrays so a failed `mx.eval` can restore the pre-step state."""
    return {
        key: _snapshot(value) if isinstance(value, dict) else value for key, value in tree.items()
    }


def _optimizer_state(
    tensors: dict[str, TensorData], shapes: dict[str, dict[str, list[int]]]
) -> dict[str, object]:
    """The AdamW state `save_state` saved: the step alone before any step
    has run, and every moment after."""
    moments = {
        f"{path}.{name}.{moment}"
        for path, arrays in shapes.items()
        for name in arrays
        for moment in ("m", "v")
    }
    if tensors.keys() not in ({"step"}, {"step"} | moments):
        raise ValueError("the optimizer state does not fit this model's base and rank")
    step = _array(tensors["step"], "int64", [])
    state: dict[str, object] = {"step": step.astype(mx.uint64)}
    if len(tensors) > 1:
        for path, arrays in shapes.items():
            state[path] = {
                name: {
                    moment: _array(tensors[f"{path}.{name}.{moment}"], "float32", shape)
                    for moment in ("m", "v")
                }
                for name, shape in arrays.items()
            }
    return state


def _tensor(array: mx.array) -> TensorData:
    data = array.astype(mx.float32)
    return TensorData(bytes(memoryview(data)), "float32", list(data.shape))


def _array(tensor: TensorData, dtype: str, shape: list[int]) -> mx.array:
    """A saved tensor, checked against the model it loads into."""
    if (tensor.dtype, tensor.shape) != (dtype, shape):
        raise ValueError("the state does not fit this model's base and rank")
    return mx.array(np.frombuffer(tensor.view(), dtype=dtype).reshape(shape))


def _deltas(model: _Model, weights: Weights) -> dict[str, lora.Delta]:
    scale = lora.ALPHA / model.rank
    return {path: lora.Delta(w["a"], w["b"], scale) for path, w in weights.items()}


def _objective(
    weights: Weights, model: _Model, example: loss.Example, spec: loss.Loss
) -> tuple[mx.array, mx.array, mx.array]:
    """The loss under `weights`, the target logprobs it came from, and the
    GSPO sequence log-ratio (0.0 for other losses)."""
    lora.install(model.base.layers, _deltas(model, weights))
    logprobs = score(model.base.model, example.tokens, example.targets)
    value, log_ratio = loss.evaluate(spec, logprobs, example.inputs)
    return value, logprobs, log_ratio


def _forward_example(
    model: _Model, example: loss.Example, spec: loss.Loss
) -> tuple[mx.array, mx.array, mx.array]:
    """Evaluates loss and target logprobs without retaining activations; uses
    chunked unembedding when `example` exceeds `SCORE_CHUNK_SIZE`."""
    base = model.base
    if base.backbone is None or example.tokens.size <= SCORE_CHUNK_SIZE:
        return _objective(model.weights, model, example, spec)
    lora.install(base.layers, _deltas(model, model.weights))
    hidden = hidden_states(base.backbone, example.tokens)
    mx.eval(hidden)
    logprobs = score_hidden(base.layers[lora.UNEMBEDDING], hidden, example.targets)
    value, log_ratio = loss.evaluate(spec, logprobs, example.inputs)
    return value, logprobs, log_ratio


def _backward_example(
    model: _Model,
    example: loss.Example,
    spec: loss.Loss,
    step: Callable[
        [Weights, _Model, loss.Example, loss.Loss],
        tuple[tuple[mx.array, mx.array, mx.array], Weights],
    ],
) -> tuple[mx.array, mx.array, mx.array, Weights]:
    """Computes loss, target logprobs, GSPO log-ratio, and exact LoRA gradients
    with layer activation checkpointing; sequences longer than
    `SCORE_CHUNK_SIZE` run chunked head VJP so only one chunk of float32 logits
    is materialized at once."""
    base = model.base
    backbone = base.backbone
    if backbone is None or example.tokens.size <= SCORE_CHUNK_SIZE:
        with checkpointing(base.checkpointed):
            (value, logprobs, log_ratio), gradients = step(model.weights, model, example, spec)
            return value, logprobs, log_ratio, gradients
    return _backward_chunked(model, backbone, example, spec)


def _backward_chunked(
    model: _Model,
    backbone: lora.Backbone,
    example: loss.Example,
    spec: loss.Loss,
) -> tuple[mx.array, mx.array, mx.array, Weights]:
    """Exact two-phase backward for long sequences: evaluates hidden states
    without autograd, differentiates the loss over chunked unembedding slices
    (skipping chunks whose cotangent is identically zero), then propagates
    `d_hidden` through the checkpointed transformer layers."""
    base = model.base
    unembed = base.layers[lora.UNEMBEDDING]
    lora.install(base.layers, _deltas(model, model.weights))
    hidden = hidden_states(backbone, example.tokens)
    mx.eval(hidden)
    logprobs = score_hidden(unembed, hidden, example.targets)

    def loss_only(lp: mx.array) -> tuple[mx.array, mx.array]:
        return loss.evaluate(spec, lp, example.inputs)

    (value, log_ratio), d_logprobs = cast(
        tuple[tuple[mx.array, mx.array], mx.array],
        mx.value_and_grad(loss_only)(logprobs),
    )
    mx.eval(value, log_ratio, logprobs, d_logprobs)
    if bool(mx.all(d_logprobs == 0.0).item()):
        return value, logprobs, log_ratio, cast(Weights, tree_map(mx.zeros_like, model.weights))

    head_w = model.weights.get(lora.UNEMBEDDING)
    body_w = {path: arrs for path, arrs in model.weights.items() if path != lora.UNEMBEDDING}
    need_body = bool(body_w)
    scale = lora.ALPHA / model.rank
    d_hidden_chunks: list[mx.array] = []
    d_head_a: mx.array | None = None
    d_head_b: mx.array | None = None

    for start in range(0, example.tokens.size, SCORE_CHUNK_SIZE):
        end = min(start + SCORE_CHUNK_SIZE, example.tokens.size)
        d_lp_chunk = d_logprobs[start:end]
        h_chunk = hidden[start:end]
        if bool(mx.all(d_lp_chunk == 0.0).item()):
            if need_body:
                d_hidden_chunks.append(mx.zeros_like(h_chunk))
            continue
        d_h_chunk, d_a_chunk, d_b_chunk = _head_vjp_chunk(
            unembed,
            h_chunk,
            example.targets[start:end],
            d_lp_chunk,
            head_w,
            scale,
            need_body=need_body,
        )
        to_eval: list[mx.array] = []
        if d_h_chunk is not None:
            d_hidden_chunks.append(d_h_chunk)
            to_eval.append(d_h_chunk)
        if d_a_chunk is not None and d_b_chunk is not None:
            d_head_a = d_a_chunk if d_head_a is None else d_head_a + d_a_chunk
            d_head_b = d_b_chunk if d_head_b is None else d_head_b + d_b_chunk
            to_eval.extend((d_head_a, d_head_b))
        mx.eval(*to_eval)

    del hidden
    mx.clear_cache()

    gradients: Weights = {}
    if head_w is not None:
        gradients[lora.UNEMBEDDING] = {
            "a": mx.zeros_like(head_w["a"]) if d_head_a is None else d_head_a,
            "b": mx.zeros_like(head_w["b"]) if d_head_b is None else d_head_b,
        }
    if need_body:
        d_hidden = (
            d_hidden_chunks[0]
            if len(d_hidden_chunks) == 1
            else mx.concatenate(d_hidden_chunks, axis=0)
        )
        mx.eval(d_hidden)
        del d_hidden_chunks

        def body_surrogate(body_weights: Weights) -> mx.array:
            lora.install(base.layers, _deltas(model, body_weights))
            recomputed = hidden_states(backbone, example.tokens)
            return (recomputed.astype(mx.float32) * d_hidden.astype(mx.float32)).sum()

        with checkpointing(base.checkpointed):
            d_body = cast(Weights, mx.grad(body_surrogate)(body_w))
            mx.eval(d_body)
        gradients.update(d_body)
    return value, logprobs, log_ratio, gradients


def _head_vjp_chunk(
    unembed: lora.Lora,
    h_chunk: mx.array,
    t_chunk: mx.array,
    d_lp_chunk: mx.array,
    head_w: dict[str, mx.array] | None,
    scale: float,
    *,
    need_body: bool,
) -> tuple[mx.array | None, mx.array | None, mx.array | None]:
    """One chunk of unembedding VJP, returning `(d_hidden, d_head_a, d_head_b)`
    for whichever sides are being trained."""
    try:
        if head_w is not None and need_body:

            def head_both(hc: mx.array, ha: mx.array, hb: mx.array) -> mx.array:
                unembed.delta = lora.Delta(ha, hb, scale)
                return chunk_logprobs(unembed, hc, t_chunk)

            _, cotangents = mx.vjp(head_both, [h_chunk, head_w["a"], head_w["b"]], [d_lp_chunk])
            return cotangents[0], cotangents[1], cotangents[2]
        if head_w is not None:

            def head_only(ha: mx.array, hb: mx.array) -> mx.array:
                unembed.delta = lora.Delta(ha, hb, scale)
                return chunk_logprobs(unembed, h_chunk, t_chunk)

            _, cotangents = mx.vjp(head_only, [head_w["a"], head_w["b"]], [d_lp_chunk])
            return None, cotangents[0], cotangents[1]

        def body_only(hc: mx.array) -> mx.array:
            unembed.delta = None
            return chunk_logprobs(unembed, hc, t_chunk)

        _, cotangents = mx.vjp(body_only, [h_chunk], [d_lp_chunk])
        return cotangents[0], None, None
    finally:
        unembed.delta = None
