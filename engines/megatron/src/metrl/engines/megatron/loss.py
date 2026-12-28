"""Tinker 0.43 built-in loss specifications, validation, and PyTorch objectives."""

import math
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from metrl.worker import Datum, TensorData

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
class CpuExample:
    """One validated datum held as plain NumPy arrays so rank 0 can validate
    every datum and scatter only each rank's assigned examples across SPMD
    processes without allocating GPU tensors or pickling PyO3 handles."""

    tokens: np.ndarray
    targets: np.ndarray
    inputs: dict[str, np.ndarray]
    active_tokens: np.ndarray
    routed_experts: np.ndarray | None = None


@dataclass(frozen=True, slots=True)
class Example:
    """One validated datum materialized on the training device."""

    tokens: torch.Tensor
    # Host copy of `tokens` (`(length,)`, `int64`) so host-RAM PLE lookups can
    # compute n-gram indices and prefetch asynchronously without a GPU→CPU copy.
    tokens_cpu: torch.Tensor
    targets: torch.Tensor
    inputs: dict[str, torch.Tensor]
    # Per-token host boolean mask (`(length,)`) marking positions that can emit
    # a non-zero loss gradient, avoiding per-chunk GPU `.item()` syncs during
    # chunked unembedding backward.
    active_tokens: np.ndarray
    # Optional host `int16` `[length, num_layers, topk]` expert ids for MoE
    # Rollout Routing Replay (R3).
    routed_experts: torch.Tensor | None = None


def parse(loss_fn: str, config: Mapping[str, float | str]) -> Loss:
    """Parses `loss_fn` and validates `loss_fn_config` against Tinker's schema."""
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


def check_example_cpu(
    vocab_size: int,
    spec: Loss,
    loss_fn: str,
    datum: Datum,
    index: int,
    *,
    routing_shape: tuple[int, int, int] | None = None,
) -> CpuExample:
    """Validates one datum against `vocab_size` and `spec` on CPU, returning
    plain NumPy arrays."""
    tokens = datum.tokens
    if not tokens:
        raise ValueError(f"data[{index}]: model_input is empty")
    if any(token < 0 or token >= vocab_size for token in tokens):
        raise ValueError(f"data[{index}].model_input must be token ids below {vocab_size}")
    length = len(tokens)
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
    targets_np = np.frombuffer(target_tensor.view(), np.int64).reshape(shape).copy()
    if targets_np.size > 0 and (int(targets_np.min()) < 0 or int(targets_np.max()) >= vocab_size):
        raise ValueError(f"data[{index}].target_tokens must be token ids below {vocab_size}")

    raw_arrays: dict[str, np.ndarray] = {}
    for name in required:
        tensor = _float_input(raw, index, loss_fn, name, shape)
        array = np.frombuffer(tensor.view(), np.float32).reshape(shape).copy()
        if name == "sequence_ratio_mask":
            if not bool(np.all(np.isfinite(array))):
                raise ValueError(f"data[{index}]: gspo sequence_ratio_mask must be finite")
            if not bool(np.any(array != 0.0)):
                raise ValueError(
                    f"data[{index}]: gspo sequence_ratio_mask must mark at least one token"
                )
        raw_arrays[name] = array

    match spec:
        case CrossEntropy():
            weights = raw_arrays["weights"]
            active_tokens = (weights != 0.0).any(axis=1) if weights.ndim == 2 else (weights != 0.0)
        case ImportanceSampling() | Ppo() | Cispo():
            active_tokens = raw_arrays["advantages"] != 0.0
        case Dro(beta):
            active_tokens = (
                np.ones(length, dtype=np.bool_) if beta > 0.0 else (raw_arrays["advantages"] != 0.0)
            )
        case Gspo():
            active_tokens = np.ones(length, dtype=np.bool_)

    routed_np: np.ndarray | None = None
    routed_tensor = datum.routed_experts
    if routed_tensor is not None:
        if routing_shape is None:
            raise ValueError(f"data[{index}]: routing replay is not supported on non-MoE bases")
        num_layers, topk, num_experts = routing_shape
        expected_shape = (length, num_layers, topk)
        if routed_tensor.dtype != "int16" or tuple(routed_tensor.shape) != expected_shape:
            raise ValueError(
                f"data[{index}].routed_experts must be int16 {expected_shape}, "
                f"got {routed_tensor.dtype} {tuple(routed_tensor.shape)}"
            )
        routed_np = np.frombuffer(routed_tensor.view(), np.int16).reshape(expected_shape).copy()
        if routed_np.size > 0 and (int(routed_np.min()) < 0 or int(routed_np.max()) >= num_experts):
            raise ValueError(f"data[{index}].routed_experts ids must be in [0, {num_experts})")

    return CpuExample(
        tokens=np.asarray(tokens, dtype=np.int64),
        targets=targets_np,
        inputs=raw_arrays,
        active_tokens=np.asarray(active_tokens, dtype=np.bool_),
        routed_experts=routed_np,
    )


def _writable(arr: np.ndarray) -> np.ndarray:
    return arr if arr.flags["W"] else arr.copy()


def materialize_example(cpu_ex: CpuExample, device: torch.device) -> Example:
    """Moves a validated `CpuExample` onto `device`."""
    tokens_cpu = torch.from_numpy(_writable(cpu_ex.tokens)).to(dtype=torch.long)
    tokens_t = tokens_cpu.to(device=device)
    targets_t = torch.from_numpy(_writable(cpu_ex.targets)).to(device=device, dtype=torch.long)
    inputs = {
        name: torch.from_numpy(_writable(arr)).to(device=device, dtype=torch.float32)
        for name, arr in cpu_ex.inputs.items()
    }
    routed_t = (
        torch.from_numpy(_writable(cpu_ex.routed_experts))
        if cpu_ex.routed_experts is not None
        else None
    )
    return Example(
        tokens=tokens_t,
        tokens_cpu=tokens_cpu,
        targets=targets_t,
        inputs=inputs,
        active_tokens=cpu_ex.active_tokens,
        routed_experts=routed_t,
    )


def check_example(
    vocab_size: int,
    spec: Loss,
    loss_fn: str,
    datum: Datum,
    index: int,
    device: torch.device,
    *,
    routing_shape: tuple[int, int, int] | None = None,
) -> Example:
    """Validates one datum against `vocab_size` and `spec`, returning tensors on
    `device`."""
    return materialize_example(
        check_example_cpu(vocab_size, spec, loss_fn, datum, index, routing_shape=routing_shape),
        device,
    )


def evaluate(
    spec: Loss, logprobs: torch.Tensor, inputs: Mapping[str, torch.Tensor]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Scalar loss and sequence log-ratio (0.0 for non-GSPO losses)."""
    zero = torch.zeros((), dtype=torch.float32, device=logprobs.device)
    match spec:
        case CrossEntropy():
            return -(inputs["weights"] * logprobs).sum(), zero
        case ImportanceSampling():
            advantages = inputs["advantages"]
            active = advantages != 0.0
            safe_ratio = torch.exp(torch.where(active, logprobs - inputs["logprobs"], 0.0))
            return -torch.where(active, safe_ratio * advantages, 0.0).sum(), zero
        case Ppo(low, high):
            return (
                clipped_surrogate(logprobs - inputs["logprobs"], inputs["advantages"], low, high),
                zero,
            )
        case Cispo(low, high):
            ratio = torch.exp(logprobs - inputs["logprobs"])
            clipped = torch.clamp(ratio, min=low, max=high).detach()
            return -(clipped * logprobs * inputs["advantages"]).sum(), zero
        case Dro(beta):
            diff = logprobs - inputs["logprobs"]
            objective = logprobs * inputs["advantages"] - 0.5 * beta * (diff * diff)
            return -objective.sum(), zero
        case Gspo(low, high):
            sg_logprobs = logprobs.detach()
            in_ratio = inputs["sequence_ratio_mask"] != 0
            log_ratio = (
                torch.where(in_ratio, sg_logprobs - inputs["logprobs"], 0.0).sum()
                / in_ratio.to(torch.float32).sum()
            )
            log_r = log_ratio + (logprobs - sg_logprobs)
            return clipped_surrogate(log_r, inputs["advantages"], low, high), log_ratio


def gather_logprobs(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Computes `log_softmax(logits)` gathered at 1-D `(S,)` or 2-D `(S, K)`
    `targets`, in float32."""
    f32 = logits.to(torch.float32)
    if targets.ndim == 1:
        return -F.cross_entropy(f32, targets, reduction="none")
    lse = torch.logsumexp(f32, dim=-1, keepdim=True)
    picked = torch.gather(f32, dim=-1, index=targets)
    return picked - lse


def clipped_surrogate(
    log_r: torch.Tensor, advantages: torch.Tensor, low: float, high: float
) -> torch.Tensor:
    """Evaluates the PPO/GSPO clipped surrogate in log-space so large clipped
    ratios and zero advantages never pass overflowed values through `exp` into
    autograd, while still propagating NaN `log_r`."""
    log_low = -math.inf if low == 0.0 else math.log(low)
    log_high = -math.inf if high == 0.0 else math.log(high)
    pos = advantages > 0.0
    neg = advantages < 0.0
    clipped = (pos & (log_r >= log_high)) | (neg & (log_r <= log_low))
    active = (pos | neg) & ~clipped
    safe_ratio = torch.exp(torch.where(active, log_r, 0.0))
    clipped_ratio = torch.where(
        pos,
        torch.full_like(log_r, high),
        torch.where(neg, torch.full_like(log_r, low), torch.zeros_like(log_r)),
    )
    return -(torch.where(active, safe_ratio, clipped_ratio) * advantages).sum()


def _required_float_inputs(spec: Loss) -> tuple[str, ...]:
    match spec:
        case CrossEntropy():
            return ("weights",)
        case ImportanceSampling() | Ppo() | Cispo() | Dro():
            return ("logprobs", "advantages")
        case Gspo():
            return ("logprobs", "advantages", "sequence_ratio_mask")


def _target_tokens(
    raw: Mapping[str, TensorData], index: int, loss_fn: str, length: int, *, allow_2d: bool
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
    raw: Mapping[str, TensorData], index: int, loss_fn: str, name: str, shape: list[int]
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
            f"{loss_fn}: clip thresholds must satisfy 0 <= clip_low_threshold "
            "<= clip_high_threshold"
        )
    return low, high


def _beta(loss_fn: str, config: Mapping[str, float | str], default: float) -> float:
    _reject_unknown(loss_fn, config, frozenset({"beta"}))
    beta = _number(config, "beta", default)
    if beta < 0.0:
        raise ValueError(f"{loss_fn}: beta must be nonnegative")
    return beta
