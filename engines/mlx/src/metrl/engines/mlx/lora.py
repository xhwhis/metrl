"""LoRA over a shared base. Every attention and MLP linear of the base and its
unembedding are wrapped once at load; each call installs the low-rank update
of the model or adapter it serves, so one resident base serves every model in
the process."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol, cast

import numpy as np
from metrl.worker import AdapterWeights, LoraLayers, TensorData
from mlx_lm.models.cache import KVCache

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_unflatten

# Tinker scales LoRA by 32 / rank, so its learning rate guidance applies here.
ALPHA = 32.0
ATTN_MODULES = ("q_proj", "k_proj", "v_proj", "o_proj")
MLP_MODULES = ("gate_proj", "up_proj", "down_proj")
# Tinker's `train_unembed`, which defaults to true, adapts the output projection.
UNEMBEDDING = "lm_head"


class LanguageModel(Protocol):
    """An `mlx_lm` model: token ids of shape (batch, length) to logits of
    shape (batch, length, vocab)."""

    layers: list[nn.Module]

    def __call__(self, inputs: mx.array, cache: list[KVCache] | None = None) -> mx.array: ...


@dataclass(frozen=True, slots=True)
class Delta:
    """`scale · x @ a @ b`, with `a` of shape (in, rank) and `b` of shape (rank, out)."""

    a: mx.array
    b: mx.array
    scale: float


class Lora(nn.Module):
    """A base linear plus the installed `Delta`, if any. The base stays the
    only parameter, so gradients are taken with respect to the deltas alone."""

    def __init__(self, base: nn.Module, input_dims: int, output_dims: int, group: str) -> None:
        super().__init__()
        self.base = base
        self.input_dims = input_dims
        self.output_dims = output_dims
        self.group = group
        self.delta: Delta | None = None

    def __call__(self, x: mx.array) -> mx.array:
        return self.adapted(x, self.base(x))

    def adapted(self, x: mx.array, y: mx.array) -> mx.array:
        """`y`, the base's output for `x`, plus the delta's."""
        if self.delta is None:
            return y
        z = (x @ self.delta.a.astype(x.dtype)) @ self.delta.b.astype(x.dtype)
        return y + (self.delta.scale * z).astype(y.dtype)


class TiedUnembedding(Lora):
    """An embedding the base also uses as its output projection: lookups are
    the base's, and the projection, through `as_linear`, adds the delta."""

    def __call__(self, x: mx.array) -> mx.array:
        return self.base(x)

    def as_linear(self, x: mx.array) -> mx.array:
        return self.adapted(x, self.base.as_linear(x))


def wrap(model: nn.Module) -> dict[str, Lora]:
    """Wraps every target linear of `model` and its unembedding, and returns
    the wrappers by path, such as `model.layers.0.self_attn.q_proj`, the path
    PEFT names it by."""
    wrapped: dict[str, Lora] = {}
    layers = cast(list[nn.Module], model.layers)
    if not layers:
        raise ValueError("cannot apply LoRA to a model without layers")
    for index, layer in enumerate(layers):
        replaced = []
        for name, module in layer.named_modules():
            leaf = name.rsplit(".", 1)[-1]
            if leaf in ATTN_MODULES:
                group = "attn"
            elif leaf in MLP_MODULES:
                group = "mlp"
            else:
                continue
            if not isinstance(module, nn.Linear | nn.QuantizedLinear):
                raise ValueError(f"cannot apply LoRA to {name}, a {type(module).__name__}")
            lora = Lora(module, *_dims(module), group)
            replaced.append((name, lora))
            wrapped[f"model.layers.{index}.{name}"] = lora
        if not replaced:
            raise ValueError(f"cannot apply LoRA to layer {index}: no target modules found")
        layer.update_modules(tree_unflatten(replaced))
    # `mlx_lm` models without an `lm_head` project with their tied embedding.
    head = getattr(model, UNEMBEDDING, None)
    if isinstance(head, nn.Linear | nn.QuantizedLinear):
        wrapped[UNEMBEDDING] = Lora(head, *_dims(head), "unembed")
        model.update_modules({UNEMBEDDING: wrapped[UNEMBEDDING]})
    else:
        inner = getattr(model, "model", None)
        embedding = getattr(inner, "embed_tokens", None)
        if head is not None or not isinstance(embedding, nn.Embedding | nn.QuantizedEmbedding):
            raise ValueError("cannot apply LoRA to the unembedding of this model")
        wrapped[UNEMBEDDING] = TiedUnembedding(embedding, *_dims(embedding), "unembed")
        cast(nn.Module, inner).update_modules({"embed_tokens": wrapped[UNEMBEDDING]})
    return wrapped


def selected_layers(layers: Mapping[str, Lora], lora_layers: LoraLayers) -> dict[str, Lora]:
    """Subset of `layers` enabled by `lora_layers`."""
    selected = {
        path: layer
        for path, layer in layers.items()
        if (layer.group == "attn" and lora_layers.attn)
        or (layer.group == "mlp" and lora_layers.mlp)
        or (layer.group == "unembed" and lora_layers.unembed)
    }
    if not selected:
        raise ValueError("lora_layers selects no modules on this base")
    return selected


def _dims(module: nn.Module) -> tuple[int, int]:
    """The input and output sizes of a linear, or of an embedding used as one."""
    output_dims, input_dims = cast(mx.array, module.weight).shape
    if isinstance(module, nn.QuantizedLinear | nn.QuantizedEmbedding):
        input_dims = input_dims * 32 // module.bits
    return input_dims, output_dims


def install(layers: Mapping[str, Lora], deltas: Mapping[str, Delta]) -> None:
    """Applies `deltas` and removes every other layer's, so no earlier call's
    update stays on the shared base."""
    for path, layer in layers.items():
        layer.delta = deltas.get(path)


def to_weights(deltas: Mapping[str, Delta], rank: int) -> AdapterWeights:
    """`deltas` in PEFT layout: `lora_A` of shape (rank, in), `lora_B` of shape
    (out, rank), and `lora_alpha / r` as the scale."""
    tensors = {}
    for path, delta in deltas.items():
        for name, array in (("lora_A", delta.a.T), ("lora_B", delta.b.T)):
            data = array.astype(mx.float32)
            tensors[f"base_model.model.{path}.{name}.weight"] = TensorData(
                bytes(memoryview(data)), "float32", list(data.shape)
            )
    present = {path.rsplit(".", 1)[-1] for path in deltas}
    ordered = (*ATTN_MODULES, *MLP_MODULES, UNEMBEDDING)
    target_modules = [name for name in ordered if name in present]
    return AdapterWeights(rank=rank, alpha=ALPHA, target_modules=target_modules, tensors=tensors)


def from_weights(
    layers: Mapping[str, Lora], rank: int, alpha: float, tensors: Mapping[str, TensorData]
) -> dict[str, Delta]:
    """The deltas of a PEFT adapter of `rank` and `alpha` with `tensors`, as
    `to_weights` saves them for the same base. Layers without tensors get
    none."""
    scale = alpha / rank
    deltas = {}
    for path, layer in layers.items():
        a = tensors.get(f"base_model.model.{path}.lora_A.weight")
        b = tensors.get(f"base_model.model.{path}.lora_B.weight")
        if a is None or b is None:
            continue
        expected = ([rank, layer.input_dims], [layer.output_dims, rank])
        if (a.shape, b.shape) != expected:
            raise ValueError(f"adapter tensors for {path} do not fit the base")
        deltas[path] = Delta(_array(a).T, _array(b).T, scale)
    if not deltas:
        raise ValueError("the adapter has no LoRA tensors for this base")
    return deltas


def _array(tensor: TensorData) -> mx.array:
    if tensor.dtype != "float32":
        raise ValueError(f"adapter tensors must be float32, not {tensor.dtype}")
    return mx.array(np.frombuffer(tensor.view(), dtype=np.float32).reshape(tensor.shape))
