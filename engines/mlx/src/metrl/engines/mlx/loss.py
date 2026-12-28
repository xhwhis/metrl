"""Tinker built-in loss specifications, validation, and MLX objectives."""

import math
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from metrl.engines.mlx.model import Loaded
from metrl.worker import Datum, TensorData

import mlx.core as mx

_PPO_LOW = 0.8
_PPO_HIGH = 1.2
_CISPO_LOW = 0.0
_CISPO_HIGH = 4.0
_DRO_BETA = 0.05
_GSPO_LOW = 1.0 - 3e-4
_GSPO_HIGH = 1.0 + 4e-4


@dataclass(frozen=True, slots=True)
class CrossEntropy:
    pass


@dataclass(frozen=True, slots=True)
class ImportanceSampling:
    pass


@dataclass(frozen=True, slots=True)
class Ppo:
    clip_low: float
    clip_high: float


@dataclass(frozen=True, slots=True)
class Cispo:
    clip_low: float
    clip_high: float


@dataclass(frozen=True, slots=True)
class Dro:
    beta: float


@dataclass(frozen=True, slots=True)
class Gspo:
    clip_low: float
    clip_high: float


type Loss = CrossEntropy | ImportanceSampling | Ppo | Cispo | Dro | Gspo


@dataclass(frozen=True, slots=True)
class Example:
    """One datum, checked and on the device."""

    tokens: mx.array
    targets: mx.array
    inputs: dict[str, mx.array]


def parse(loss_fn: str, config: Mapping[str, float | str]) -> Loss:
    """Parses `loss_fn` and validates `loss_fn_config` against its allowed
    parameters and Tinker's defaults."""
    match loss_fn:
        case "cross_entropy":
            _reject_unknown(loss_fn, config, frozenset())
            return CrossEntropy()
        case "importance_sampling":
            _reject_unknown(loss_fn, config, frozenset())
            return ImportanceSampling()
        case "ppo":
            low, high = _clip(loss_fn, config, _PPO_LOW, _PPO_HIGH)
            return Ppo(low, high)
        case "cispo":
            low, high = _clip(loss_fn, config, _CISPO_LOW, _CISPO_HIGH)
            return Cispo(low, high)
        case "dro":
            return Dro(_beta(loss_fn, config, _DRO_BETA))
        case "gspo":
            low, high = _clip(loss_fn, config, _GSPO_LOW, _GSPO_HIGH)
            return Gspo(low, high)
        case _:
            raise ValueError(f"loss_fn {loss_fn} is not supported")


def check_example(base: Loaded, spec: Loss, loss_fn: str, datum: Datum, index: int) -> Example:
    """Validates one datum against `base` and `spec`, returning device arrays."""
    tokens = datum.tokens
    if not tokens:
        raise ValueError(f"data[{index}]: model_input is empty")
    if datum.routed_experts is not None:
        raise ValueError(f"data[{index}]: routing replay is not supported by the mlx engine")
    base.check(tokens, f"data[{index}].model_input")
    length = len(tokens)
    # The binding builds a new dict on every read.
    raw = datum.loss_fn_inputs
    required = _required_float_inputs(spec)
    allowed = {"target_tokens", *required}
    if extra := set(raw) - allowed:
        keys = ", ".join(sorted(extra))
        raise ValueError(f"data[{index}]: {loss_fn} does not accept loss_fn_inputs keys: {keys}")

    target_tensor = _target_tokens(
        raw, index, loss_fn, length, allow_2d=isinstance(spec, CrossEntropy)
    )
    shape = target_tensor.shape
    targets = np.frombuffer(target_tensor.view(), np.int64).reshape(shape)
    if targets.size > 0 and (int(targets.min()) < 0 or int(targets.max()) >= base.vocab):
        raise ValueError(f"data[{index}].target_tokens must be token ids below {base.vocab}")

    inputs: dict[str, mx.array] = {}
    for name in required:
        tensor = _float_input(raw, index, loss_fn, name, shape)
        array = np.frombuffer(tensor.view(), np.float32).reshape(shape)
        if name == "sequence_ratio_mask":
            if not bool(np.all(np.isfinite(array))):
                raise ValueError(f"data[{index}]: gspo sequence_ratio_mask must be finite")
            if not bool(np.any(array != 0.0)):
                raise ValueError(
                    f"data[{index}]: gspo sequence_ratio_mask must mark at least one token"
                )
        inputs[name] = mx.array(array)

    return Example(mx.array(tokens), mx.array(targets, dtype=mx.int32), inputs)


def evaluate(
    spec: Loss, logprobs: mx.array, inputs: dict[str, mx.array]
) -> tuple[mx.array, mx.array]:
    """Scalar loss and sequence log-ratio (0.0 for non-GSPO losses)."""
    zero = mx.array(0.0, dtype=mx.float32)
    match spec:
        case CrossEntropy():
            return -(inputs["weights"] * logprobs).sum(), zero
        case ImportanceSampling():
            advantages = inputs["advantages"]
            active = advantages != 0.0
            safe_ratio = mx.exp(mx.where(active, logprobs - inputs["logprobs"], 0.0))
            return -mx.where(active, safe_ratio * advantages, 0.0).sum(), zero
        case Ppo(low, high):
            return (
                _clipped_surrogate(logprobs - inputs["logprobs"], inputs["advantages"], low, high),
                zero,
            )
        case Cispo(low, high):
            ratio = mx.exp(logprobs - inputs["logprobs"])
            clipped = mx.stop_gradient(mx.clip(ratio, low, high))
            return -(clipped * logprobs * inputs["advantages"]).sum(), zero
        case Dro(beta):
            diff = logprobs - inputs["logprobs"]
            objective = logprobs * inputs["advantages"] - 0.5 * beta * (diff * diff)
            return -objective.sum(), zero
        case Gspo(low, high):
            sg_logprobs = mx.stop_gradient(logprobs)
            in_ratio = inputs["sequence_ratio_mask"] != 0
            log_ratio = (
                mx.where(in_ratio, sg_logprobs - inputs["logprobs"], 0.0).sum()
                / in_ratio.astype(mx.float32).sum()
            )
            log_r = log_ratio + (logprobs - sg_logprobs)
            return _clipped_surrogate(log_r, inputs["advantages"], low, high), log_ratio


def _clipped_surrogate(log_r: mx.array, advantages: mx.array, low: float, high: float) -> mx.array:
    """Evaluates the PPO/GSPO clipped surrogate in log-space so large clipped
    ratios and zero advantages never pass overflowed values through `mx.exp`
    into VJP, while still propagating NaN `log_r`."""
    log_low = -math.inf if low == 0.0 else math.log(low)
    log_high = -math.inf if high == 0.0 else math.log(high)
    pos = advantages > 0.0
    neg = advantages < 0.0
    clipped = (pos & (log_r >= log_high)) | (neg & (log_r <= log_low))
    active = (pos | neg) & ~clipped
    safe_ratio = mx.exp(mx.where(active, log_r, 0.0))
    clipped_ratio = mx.where(pos, high, mx.where(neg, low, 0.0))
    return -(mx.where(active, safe_ratio, clipped_ratio) * advantages).sum()


def _required_float_inputs(spec: Loss) -> tuple[str, ...]:
    match spec:
        case CrossEntropy():
            return ("weights",)
        case ImportanceSampling() | Ppo() | Cispo() | Dro():
            return ("logprobs", "advantages")
        case Gspo():
            return ("logprobs", "advantages", "sequence_ratio_mask")


def _target_tokens(
    raw: dict[str, TensorData], index: int, loss_fn: str, length: int, *, allow_2d: bool
) -> TensorData:
    tensor = raw.get("target_tokens")
    if tensor is None or tensor.dtype != "int64":
        expected = f"({length},) or ({length}, K)" if allow_2d else f"({length},)"
        raise ValueError(
            f"data[{index}]: {loss_fn} needs target_tokens as int64 of shape {expected}"
        )
    shape = tensor.shape
    valid_1d = shape == [length]
    valid_2d = allow_2d and len(shape) == 2 and shape[0] == length and shape[1] >= 1
    if not (valid_1d or valid_2d):
        expected = f"({length},) or ({length}, K) with K >= 1" if allow_2d else f"({length},)"
        raise ValueError(
            f"data[{index}]: {loss_fn} needs target_tokens as int64 of shape {expected}"
        )
    return tensor


def _float_input(
    raw: dict[str, TensorData], index: int, loss_fn: str, name: str, shape: list[int]
) -> TensorData:
    tensor = raw.get(name)
    if tensor is None or tensor.dtype != "float32" or tensor.shape != shape:
        raise ValueError(
            f"data[{index}]: {loss_fn} needs {name} as float32 of shape {tuple(shape)}"
        )
    return tensor


def _reject_unknown(
    loss_fn: str, config: Mapping[str, float | str], allowed: frozenset[str]
) -> None:
    if extra := set(config) - allowed:
        keys = ", ".join(sorted(extra))
        raise ValueError(f"loss_fn {loss_fn} does not accept loss_fn_config keys: {keys}")


def _number(config: Mapping[str, float | str], name: str, default: float) -> float:
    if name not in config:
        return default
    value = config[name]
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"loss_fn_config[{name!r}] must be a finite number")
    return float(value)


def _clip(
    loss_fn: str, config: Mapping[str, float | str], default_low: float, default_high: float
) -> tuple[float, float]:
    _reject_unknown(loss_fn, config, frozenset({"clip_low_threshold", "clip_high_threshold"}))
    low = _number(config, "clip_low_threshold", default_low)
    high = _number(config, "clip_high_threshold", default_high)
    if low < 0.0 or high < low:
        raise ValueError(
            f"{loss_fn}: clip thresholds must satisfy 0 <= clip_low_threshold"
            " <= clip_high_threshold"
        )
    return low, high


def _beta(loss_fn: str, config: Mapping[str, float | str], default: float) -> float:
    _reject_unknown(loss_fn, config, frozenset({"beta"}))
    beta = _number(config, "beta", default)
    if beta < 0.0:
        raise ValueError(f"{loss_fn}: beta must be nonnegative")
    return beta
