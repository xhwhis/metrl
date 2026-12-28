"""Transient per-forward buffers that Megatron modules keep on themselves.

A forward or backward leaves sequence-length tensors on these modules until the
next forward overwrites them. `clear_transient_caches` drops them once a pack
has finished.
"""

import logging
from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import torch

_LOG = logging.getLogger(__name__)

# Keyed by Megatron class name, so this module loads without Megatron installed.
_TRANSIENT_ATTRS: dict[str, tuple[str, ...]] = {
    "QSACoreAttention": ("_selection",),
    "MoEAlltoAllTokenDispatcher": (
        "reversed_local_input_permutation_mapping",
        "batch_invariant_inverse_permutation_mapping",
        "routing_map",
        "probs",
        "tokens_per_expert",
    ),
    "PerLayerEmbedding": ("_ngram_ids", "_position_in_sequence"),
    "SharedExpertMLP": (
        "cached_fc1_input",
        "cached_fc2_input",
        "cached_fc2_output",
        "gate_score",
        "cached_output",
    ),
    "MoELayer": ("_latent_shared_expert_output",),
}


@dataclass(frozen=True, slots=True)
class TransientCaches:
    """Objects, found once at load time, with the attributes to clear on each."""

    entries: tuple[tuple[object, tuple[str, ...]], ...] = ()


def _is_read_only_property(cls: type, attr: str) -> bool:
    descriptor = getattr(cls, attr, None)
    return isinstance(descriptor, property) and descriptor.fset is None


def _transient_attrs(cls: type) -> tuple[str, ...]:
    """Attributes from every matching class in the MRO, so subclasses match too."""
    attrs: list[str] = []
    for base in cls.__mro__:
        for attr in _TRANSIENT_ATTRS.get(base.__name__, ()):
            if attr not in attrs and not _is_read_only_property(cls, attr):
                attrs.append(attr)
    return tuple(attrs)


def _transient_objects(chunks: Sequence[torch.nn.Module]) -> Iterator[object]:
    """Each module and MoE token dispatcher once. Dispatchers are not `nn.Module`s."""
    seen: set[int] = set()
    for chunk in chunks:
        for module in chunk.modules():
            for obj in (module, getattr(module, "token_dispatcher", None)):
                if obj is not None and id(obj) not in seen:
                    seen.add(id(obj))
                    yield obj


def collect_transient_caches(chunks: Sequence[torch.nn.Module]) -> TransientCaches:
    entries = tuple(
        (obj, attrs) for obj in _transient_objects(chunks) if (attrs := _transient_attrs(type(obj)))
    )
    found = Counter(type(obj).__name__ for obj, _ in entries)
    _LOG.info("collected transient cache objects: %s", dict(found))
    return TransientCaches(entries)


def clear_transient_caches(caches: TransientCaches) -> None:
    for obj, attrs in caches.entries:
        for attr in attrs:
            if hasattr(obj, attr):
                setattr(obj, attr, None)
