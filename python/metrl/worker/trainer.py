from typing import Protocol

from metrl._core import AdamParams, AdapterWeights, Datum, ForwardBackwardOutput, TrainingState


class Trainer(Protocol):
    """Holds each model's trainer state. Calls for one model never overlap.
    Methods follow the Tinker `TrainingClient`.

    Raise `ValueError` for a request that cannot run as given; its message is
    shown to the user. Any other exception is reported as a server error.
    A call that raises leaves the model's state as it was, because recovery
    skips failed tasks when it replays the log.
    """

    async def create_model(self, model_id: str, base_model: str, rank: int, seed: int) -> None:
        """Creates the model's fresh LoRA state on `base_model`, replacing any it
        holds."""
        ...

    async def forward(
        self, model_id: str, data: list[Datum], loss_fn: str
    ) -> ForwardBackwardOutput: ...

    async def forward_backward(
        self, model_id: str, data: list[Datum], loss_fn: str
    ) -> ForwardBackwardOutput:
        """Like `forward`, and accumulates gradients for the next step."""
        ...

    async def optim_step(self, model_id: str, adam_params: AdamParams) -> dict[str, float]:
        """Applies the gradients accumulated since the last step."""
        ...

    async def save_weights_for_sampler(self, model_id: str) -> AdapterWeights:
        """The model's current weights, without gradients pending a step."""
        ...

    async def save_state(self, model_id: str) -> TrainingState:
        """The model's weights and optimizer state, without gradients pending a
        step, in tensors only this engine reads back. `optimizer` is always set."""
        ...

    async def load_state(self, model_id: str, state: TrainingState) -> None:
        """Replaces the model's state with one `save_state` returned for the
        same base and drops gradients pending a step. With `optimizer` unset
        the optimizer starts fresh. Raises `ValueError` for a state that does
        not fit the model."""
        ...
