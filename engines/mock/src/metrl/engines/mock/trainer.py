import hashlib
import struct
from collections.abc import Buffer, Mapping
from dataclasses import dataclass

from metrl.engines.mock import lm, loss
from metrl.engines.mock.fault import Faults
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

# The optimizer state of a new model, and of one loaded without it.
_FRESH_MOMENT = hashlib.blake2b(b"moment", digest_size=16).digest()
# Tinker's LoRA alpha, which the mock's adapters carry like the MLX engine's.
_ALPHA = 32.0
# One module per Tinker LoRA group, in stable order.
_MODULES: tuple[tuple[str, str], ...] = (
    ("attn", "mock_attn"),
    ("mlp", "mock_mlp"),
    ("unembed", "mock_unembed"),
)


def _selected_modules(lora_layers: LoraLayers) -> tuple[str, ...]:
    modules = tuple(
        name
        for group, name in _MODULES
        if (group == "attn" and lora_layers.attn)
        or (group == "mlp" and lora_layers.mlp)
        or (group == "unembed" and lora_layers.unembed)
    )
    if not modules:
        raise ValueError("at least one of train_mlp, train_attn, or train_unembed must be true")
    return modules


@dataclass(slots=True)
class _Model:
    """Trainer state reduced to digests, so tests can tell whether every step
    applied exactly once."""

    base_model: str
    rank: int
    modules: tuple[str, ...]
    state: bytes
    # The optimizer state, which every step folds into `state`, so a model
    # loaded without it steps differently.
    moment: bytes = _FRESH_MOMENT
    # Gradients accumulated since the last optimizer step.
    pending: bytes = b""


class Trainer:
    """Supports `cross_entropy` (1-D and 2-D top-K), `importance_sampling`,
    `ppo`, `cispo`, `dro`, and `gspo`. Saved weights follow from the seed and
    every applied step alone, and logprobs are the fake language model's under
    those weights, so they match what the sampler gives for a save of the same
    state. State lives only on the compute thread."""

    def __init__(
        self, compute: ComputeThread, faults: Faults, *, routing_replay: bool = False
    ) -> None:
        self._compute = compute
        self._faults = faults
        self._routing_replay = routing_replay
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
        await self._faults.before("create_model")

        def run() -> None:
            modules = _selected_modules(lora_layers)
            state = _digest(
                base_model.encode(),
                struct.pack(
                    "<IQ3?", rank, seed, lora_layers.attn, lora_layers.mlp, lora_layers.unembed
                ),
            )
            self._models[model_id] = _Model(
                base_model=base_model, rank=rank, modules=modules, state=state
            )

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
        await self._faults.before("forward")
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
        await self._faults.before("forward_backward")
        with ctx.span("compute"):
            return await self._compute.run(
                lambda: self._run(model_id, data, loss_fn, loss_fn_config, backward=True)
            )

    async def optim_step(
        self, ctx: Context, model_id: str, adam_params: AdamParams
    ) -> dict[str, float]:
        await self._faults.before("optim_step")

        def run() -> dict[str, float]:
            model = self._models[model_id]
            hyperparameters = struct.pack(
                "<6d",
                adam_params.learning_rate,
                adam_params.beta1,
                adam_params.beta2,
                adam_params.eps,
                adam_params.weight_decay,
                adam_params.grad_clip_norm,
            )
            model.moment = _digest(model.moment, model.pending, hyperparameters)
            model.state = _digest(model.state, model.moment)
            model.pending = b""
            # 48 bits, so the hash is exact as a float.
            return {"state_hash:unique": float(int.from_bytes(model.state[:6], "little"))}

        with ctx.span("compute"):
            return await self._compute.run(run)

    async def save_weights_for_sampler(self, ctx: Context, model_id: str) -> AdapterWeights:
        await self._faults.before("save_weights_for_sampler")

        with ctx.span("compute"):
            return await self._compute.run(lambda: _adapter(self._models[model_id]))

    async def save_state(self, ctx: Context, model_id: str) -> TrainingState:
        await self._faults.before("save_state")

        def run() -> TrainingState:
            model = self._models[model_id]
            return TrainingState(
                weights={f"{mod}.state": _tensor(model.state) for mod in model.modules},
                optimizer={"moment": _tensor(model.moment)},
            )

        with ctx.span("compute"):
            return await self._compute.run(run)

    async def load_state(self, ctx: Context, model_id: str, state: TrainingState) -> None:
        await self._faults.before("load_state")

        def run() -> None:
            model = self._models[model_id]
            weights = _weights_digest_of(state.weights, model.modules)
            optimizer = state.optimizer
            moment = _FRESH_MOMENT if optimizer is None else _digest_of(optimizer, "moment")
            model.state, model.moment, model.pending = weights, moment, b""

        with ctx.span("compute"):
            await self._compute.run(run)

    async def load_adapter(self, ctx: Context, model_id: str, weights: AdapterWeights) -> None:
        await self._faults.before("load_adapter")

        def run() -> None:
            model = self._models[model_id]
            model.state, model.moment, model.pending = (
                _state_of(weights, model.rank, model.modules),
                _FRESH_MOMENT,
                b"",
            )

        with ctx.span("compute"):
            await self._compute.run(run)

    async def delete_model(self, ctx: Context, model_id: str) -> None:
        await self._faults.before("delete_model")

        def run() -> None:
            self._models.pop(model_id, None)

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
        checked = [
            loss.check_datum(spec, loss_fn, datum, i, routing_replay=self._routing_replay)
            for i, datum in enumerate(data)
        ]
        model = self._models[model_id]
        weights = lm.adapted(model.base_model, _adapter(model))
        outputs: list[dict[str, TensorData]] = []
        total_loss = 0.0
        gspo_log_ratio_sum = 0.0
        gspo_clipped = 0
        pending = model.pending
        cfg = loss.config_bytes(spec)
        for item in checked:
            logprobs = _score(weights, item.tokens, item.target_ids, item.shape)
            evaluated = loss.evaluate(spec, logprobs, item)
            total_loss += evaluated.loss
            if evaluated.log_ratio is not None:
                gspo_log_ratio_sum += evaluated.log_ratio
                if evaluated.clipped:
                    gspo_clipped += 1
            packed = struct.pack(f"<{len(logprobs)}f", *logprobs)
            outputs.append({"logprobs": TensorData(packed, "float32", list(item.shape))})
            if backward:
                tokens = struct.pack(f"<{len(item.tokens)}i", *item.tokens)
                parts: list[Buffer] = [
                    pending,
                    loss_fn.encode(),
                    tokens,
                    *(tensor.view() for tensor in item.inputs),
                ]
                if cfg:
                    parts.append(cfg)
                if item.routed_experts is not None:
                    parts.append(item.routed_experts.view())
                if len(item.shape) == 2:
                    parts.append(struct.pack("<2Q", *item.shape))
                pending = _digest(*parts)
        if backward:
            model.pending = pending
        if isinstance(spec, loss.Gspo):
            count = len(checked)
            return ForwardBackwardOutput(
                outputs,
                {
                    "loss:sum": total_loss,
                    "gspo_sequence_log_ratio:mean": gspo_log_ratio_sum / count if count else 0.0,
                    "gspo_clipped_fraction:mean": gspo_clipped / count if count else 0.0,
                },
            )
        return ForwardBackwardOutput(outputs, {"loss:sum": total_loss})


def _adapter(model: _Model) -> AdapterWeights:
    # Every row and column holds the state's bytes, exact in float32.
    width, rank = len(model.state), model.rank
    lora_a = struct.pack(f"<{width}f", *model.state) * rank
    columns = [byte for byte in model.state for _ in range(rank)]
    lora_b = struct.pack(f"<{width * rank}f", *columns)
    tensors: dict[str, TensorData] = {}
    for mod in model.modules:
        tensors[f"base_model.model.{mod}.lora_A.weight"] = TensorData(
            lora_a, "float32", [rank, width]
        )
        tensors[f"base_model.model.{mod}.lora_B.weight"] = TensorData(
            lora_b, "float32", [width, rank]
        )
    return AdapterWeights(
        rank=rank,
        alpha=_ALPHA,
        target_modules=list(model.modules),
        tensors=tensors,
    )


def _state_of(weights: AdapterWeights, rank: int, modules: tuple[str, ...]) -> bytes:
    """The state of a model of `rank` and `modules` from a PEFT adapter
    `weights`.

    Adapters saved by `_adapter` round-trip their exact 16-byte state; any
    other valid float32 or bfloat16 PEFT adapter of the right shapes derives a
    deterministic state from its tensors and alpha.
    """
    # The binding builds a new dict on every read.
    tensors = weights.tensors
    expected: dict[str, list[int]] = {}
    for mod in modules:
        expected[f"base_model.model.{mod}.lora_A.weight"] = [rank, 16]
        expected[f"base_model.model.{mod}.lora_B.weight"] = [16, rank]
    if weights.rank != rank or tensors.keys() != expected.keys():
        raise ValueError("the adapter does not match the mock base, rank, and target layers")
    for name, shape in expected.items():
        tensor = tensors[name]
        if tensor.dtype not in ("float32", "bfloat16") or tensor.shape != shape:
            raise ValueError("the adapter does not match the mock base, rank, and target layers")
    state: bytes | None = None
    if all(tensors[name].dtype == "float32" for name in expected):
        first = tensors[f"base_model.model.{modules[0]}.lora_A.weight"]
        values = first.view().cast("f").tolist()[:16]
        if all(v.is_integer() and 0 <= v < 256 for v in values):
            candidate = bytes(int(v) for v in values)
            saved = _adapter(
                _Model(base_model="", rank=rank, modules=modules, state=candidate)
            ).tensors
            if all(bytes(tensors[name].view()) == bytes(saved[name].view()) for name in expected):
                state = candidate
    if state is None:
        state = _digest(
            *(
                f"{name}:{tensors[name].dtype}".encode() + bytes(tensors[name].view())
                for name in sorted(expected)
            )
        )
    # A real engine scales the update by alpha / rank, so the same tensors
    # under another alpha are other weights.
    if weights.alpha != _ALPHA:
        state = _digest(state, struct.pack("<d", weights.alpha))
    return state


def _tensor(digest: bytes) -> TensorData:
    """A digest as one int64 per byte."""
    return TensorData(struct.pack(f"<{len(digest)}q", *digest), "int64", [len(digest)])


def _weights_digest_of(tensors: dict[str, TensorData], modules: tuple[str, ...]) -> bytes:
    """The state digest saved for `modules`."""
    expected = {f"{mod}.state" for mod in modules}
    if tensors.keys() != expected:
        raise ValueError("the state does not match this model's target layers")
    digests = {_parse_digest(tensors[name]) for name in expected}
    if len(digests) != 1:
        raise ValueError("the state was not saved by the mock engine")
    return next(iter(digests))


def _digest_of(tensors: dict[str, TensorData], name: str) -> bytes:
    """The digest `_tensor` stored as `name`, the only tensor in `tensors`."""
    tensor = tensors.get(name)
    if tensors.keys() != {name} or tensor is None:
        raise ValueError("the state was not saved by the mock engine")
    return _parse_digest(tensor)


def _parse_digest(tensor: TensorData) -> bytes:
    if (tensor.dtype, tensor.shape) != ("int64", [16]):
        raise ValueError("the state was not saved by the mock engine")
    values = tensor.view().cast("q").tolist()
    if any(not 0 <= value < 256 for value in values):
        raise ValueError("the state was not saved by the mock engine")
    return bytes(values)


def _score(weights: bytes, tokens: list[int], targets: list[int], shape: list[int]) -> list[float]:
    """Each target's logprob given the model input up to and including its
    position, flattened in row-major order for 2-D `(N, K)` targets."""
    state = lm.context(weights)
    scored: list[float] = []
    if len(shape) == 2:
        k = shape[1]
        for pos, token in enumerate(tokens):
            lm.advance(state, token)
            dist = lm.logprobs(lm.logits(state))
            offset = pos * k
            scored.extend(dist[targets[offset + j]] for j in range(k))
        return scored
    for token, target in zip(tokens, targets, strict=True):
        lm.advance(state, token)
        scored.append(lm.logprobs(lm.logits(state))[target])
    return scored


def _digest(*parts: Buffer) -> bytes:
    digest = hashlib.blake2b(digest_size=16)
    for part in parts:
        view = memoryview(part)
        digest.update(struct.pack("<Q", view.nbytes))
        digest.update(view)
    return digest.digest()
