"""Tinker built-in loss specifications, validation, and evaluation for the mock
engine."""

import math
import struct
from collections.abc import Mapping
from dataclasses import dataclass

from metrl.engines.mock import lm
from metrl.worker import Datum, TensorData

_PPO_LOW = 0.8
_PPO_HIGH = 1.2
_CISPO_LOW = 0.0
_CISPO_HIGH = 4.0
_DRO_BETA = 0.05
_GSPO_LOW = 1.0 - 3e-4
_GSPO_HIGH = 1.0 + 4e-4
# Match float32 `mx.exp` overflow threshold (`log(FLT_MAX) ~= 88.722839`).
_FLOAT32_MAX_EXP = math.log((2.0 - 2.0**-23) * 2.0**127)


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
class CheckedDatum:
    tokens: list[int]
    target_ids: list[int]
    shape: list[int]
    inputs: tuple[TensorData, ...]
    float_views: dict[str, tuple[float, ...]]
    routed_experts: TensorData | None = None


@dataclass(frozen=True, slots=True)
class Evaluated:
    loss: float
    log_ratio: float | None
    clipped: bool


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


def config_bytes(spec: Loss) -> bytes:
    """Canonical bytes of `spec`'s resolved hyperparameters for state digests."""
    match spec:
        case CrossEntropy() | ImportanceSampling():
            return b""
        case Ppo(low, high) | Cispo(low, high) | Gspo(low, high):
            return struct.pack("<2d", low, high)
        case Dro(beta):
            return struct.pack("<d", beta)


def check_datum(
    spec: Loss,
    loss_fn: str,
    datum: Datum,
    index: int,
    *,
    routing_replay: bool = False,
) -> CheckedDatum:
    """Validates one datum's token input and loss_fn_inputs for `spec`."""
    tokens = datum.tokens
    if not tokens:
        raise ValueError(f"data[{index}]: model_input is empty")
    length = len(tokens)
    routed_experts = datum.routed_experts
    if routed_experts is not None:
        if not routing_replay:
            raise ValueError(f"data[{index}]: routing replay is not enabled on this mock engine")
        if routed_experts.dtype != "int16" or routed_experts.shape != [length, 2, 2]:
            raise ValueError(
                f"data[{index}].routed_experts must be int16 ({length}, 2, 2), "
                f"got {routed_experts.dtype} {tuple(routed_experts.shape)}"
            )
    # The binding builds a new dict on every read.
    raw = datum.loss_fn_inputs
    required = _required_float_inputs(spec)
    allowed = {"target_tokens", *required}
    if extra := set(raw) - allowed:
        keys = ", ".join(sorted(extra))
        raise ValueError(f"data[{index}]: {loss_fn} does not accept loss_fn_inputs keys: {keys}")

    targets = _target_tokens(raw, index, loss_fn, length, allow_2d=isinstance(spec, CrossEntropy))
    target_ids = targets.view().cast("q").tolist()
    if any(not 0 <= target < lm.VOCAB for target in target_ids):
        raise ValueError(f"data[{index}]: target_tokens must be below {lm.VOCAB}")

    shape = targets.shape
    ordered: list[TensorData] = [targets]
    float_views: dict[str, tuple[float, ...]] = {}
    for name in required:
        tensor = _float_input(raw, index, loss_fn, name, shape)
        values = tuple(tensor.view().cast("f"))
        if name == "sequence_ratio_mask":
            if not all(math.isfinite(m) for m in values):
                raise ValueError(f"data[{index}]: gspo sequence_ratio_mask must be finite")
            if not any(m != 0.0 for m in values):
                raise ValueError(
                    f"data[{index}]: gspo sequence_ratio_mask must mark at least one token"
                )
        ordered.append(tensor)
        float_views[name] = values

    return CheckedDatum(
        tokens=tokens,
        target_ids=target_ids,
        shape=shape,
        inputs=tuple(ordered),
        float_views=float_views,
        routed_experts=routed_experts,
    )


def evaluate(spec: Loss, logprobs: list[float], datum: CheckedDatum) -> Evaluated:
    """Computes one datum's scalar loss and optional GSPO diagnostics."""
    views = datum.float_views
    match spec:
        case CrossEntropy():
            terms = [-w * lp for w, lp in zip(views["weights"], logprobs, strict=True)]
            return Evaluated(_sum(terms), None, False)
        case ImportanceSampling():
            terms = [
                0.0 if a == 0.0 else -_exp(lp - q) * a
                for lp, q, a in zip(logprobs, views["logprobs"], views["advantages"], strict=True)
            ]
            return Evaluated(_sum(terms), None, False)
        case Ppo(low, high):
            terms = [
                _clipped_term(lp - q, a, low, high)
                for lp, q, a in zip(logprobs, views["logprobs"], views["advantages"], strict=True)
            ]
            return Evaluated(_sum(terms), None, False)
        case Cispo(low, high):
            terms = []
            for lp, q, a in zip(logprobs, views["logprobs"], views["advantages"], strict=True):
                ratio = _exp(lp - q)
                clipped = min(max(ratio, low), high)
                terms.append(-(clipped * lp * a))
            return Evaluated(_sum(terms), None, False)
        case Dro(beta):
            terms = [
                -(lp * a - 0.5 * beta * (lp - q) * (lp - q))
                for lp, q, a in zip(logprobs, views["logprobs"], views["advantages"], strict=True)
            ]
            return Evaluated(_sum(terms), None, False)
        case Gspo(low, high):
            masked = [
                lp - q
                for lp, q, m in zip(
                    logprobs, views["logprobs"], views["sequence_ratio_mask"], strict=True
                )
                if m != 0.0
            ]
            log_ratio = _sum(masked) / len(masked)
            seq_ratio = _exp(log_ratio)
            terms = [_clipped_term(log_ratio, a, low, high) for a in views["advantages"]]
            return Evaluated(_sum(terms), log_ratio, seq_ratio < low or seq_ratio > high)


def _clipped_term(log_r: float, advantage: float, low: float, high: float) -> float:
    if advantage == 0.0:
        return 0.0
    log_low = -math.inf if low == 0.0 else math.log(low)
    log_high = -math.inf if high == 0.0 else math.log(high)
    if advantage > 0.0:
        ratio = high if log_r >= log_high else _exp(log_r)
    else:
        ratio = low if log_r <= log_low else _exp(log_r)
    return -(ratio * advantage)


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


def _exp(value: float) -> float:
    return math.inf if value > _FLOAT32_MAX_EXP else math.exp(value)


def _sum(terms: list[float]) -> float:
    return math.fsum(terms) if all(math.isfinite(term) for term in terms) else sum(terms)
