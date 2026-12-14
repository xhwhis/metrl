from collections.abc import Mapping
from typing import Protocol

from metrl._core import (
    AdamParams,
    AdapterWeights,
    Context,
    Datum,
    ForwardBackwardOutput,
    LoraLayers,
    TrainingState,
)


class Trainer(Protocol):
    """Holds each model's trainer state. Calls for one model never overlap.
    Methods follow the Tinker `TrainingClient`.

    Raise `ValueError` for a request that cannot run as given; its message is
    shown to the user. Any other exception is reported as a server error.
    A call that raises leaves the model's state as it was, because recovery
    skips failed tasks when it replays the log.

    Each call is a span of its own; mark phases worth telling apart within it
    with `with ctx.span(name):`.
    """

    async def create_model(
        self,
        ctx: Context,
        model_id: str,
        base_model: str,
        rank: int,
        seed: int,
        lora_layers: LoraLayers,
    ) -> None:
        """Creates the model's fresh LoRA state on `base_model`, replacing any it
        holds."""
        ...

    async def forward(
        self,
        ctx: Context,
        model_id: str,
        data: list[Datum],
        loss_fn: str,
        loss_fn_config: Mapping[str, float | str],
    ) -> ForwardBackwardOutput: ...

    async def forward_backward(
        self,
        ctx: Context,
        model_id: str,
        data: list[Datum],
        loss_fn: str,
        loss_fn_config: Mapping[str, float | str],
    ) -> ForwardBackwardOutput:
        """Like `forward`, and accumulates gradients for the next step."""
        ...

    async def optim_step(
        self, ctx: Context, model_id: str, adam_params: AdamParams
    ) -> dict[str, float]:
        """Applies the gradients accumulated since the last step."""
        ...

    async def save_weights_for_sampler(self, ctx: Context, model_id: str) -> AdapterWeights:
        """The model's current weights, without gradients pending a step."""
        ...

    async def save_state(self, ctx: Context, model_id: str) -> TrainingState:
        """The model's weights and optimizer state, without gradients pending a
        step, in tensors only this engine reads back. `optimizer` is always set."""
        ...

    async def load_state(self, ctx: Context, model_id: str, state: TrainingState) -> None:
        """Replaces the model's state with one `save_state` returned for the
        same base and drops gradients pending a step. With `optimizer` unset
        the optimizer starts fresh. Raises `ValueError` for a state that does
        not fit the model."""
        ...

    async def load_adapter(self, ctx: Context, model_id: str, weights: AdapterWeights) -> None:
        """Replaces the model's weights with an adapter that
        `save_weights_for_sampler` returned for the same base and rank, or one
        uploaded in that layout, which scales by `alpha / rank`. The optimizer
        starts fresh and gradients pending a step are dropped. Raises
        `ValueError` for an adapter that does not fit the model."""
        ...

    async def delete_model(self, ctx: Context, model_id: str) -> None:
        """Drops the model's state and frees what it holds, as its session
        ended. Does nothing for a model it holds no state for."""
        ...
