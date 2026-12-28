from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

from metrl._core import Base, BaseConfig
from metrl.worker.compute import ComputeThread
from metrl.worker.sampler import Sampler
from metrl.worker.trainer import Trainer


@dataclass(frozen=True, slots=True)
class Engine:
    """A loaded engine. `bases` has one entry per configured base, in order.

    SPMD engines set `follower` on non-zero ranks (skipping `_core.serve` so
    only rank 0 binds gRPC/health ports and registers with servers) and
    optionally set `close` on rank 0 to shut down follower ranks when draining.
    """

    bases: Sequence[Base]
    trainer: Trainer
    sampler: Sampler
    follower: Callable[[], Awaitable[None]] | None = None
    close: Callable[[], Awaitable[None]] | None = None


class Load(Protocol):
    """`metrl.engines.<name>.load`: builds the engine from its `[engine.<name>]`
    settings and loads every configured base, running blocking work on
    `compute`. Its sampler keeps at most `cached_adapters` adapters loaded in
    its `AdapterCache`. Raise `ValueError` for settings the engine does not
    accept."""

    async def __call__(
        self,
        settings: Mapping[str, object],
        bases: Sequence[BaseConfig],
        compute: ComputeThread,
        cached_adapters: int,
    ) -> Engine: ...
