import asyncio
import os
from collections import Counter
from dataclasses import dataclass
from typing import Self


@dataclass(frozen=True, slots=True)
class Delay:
    """Holds the `call`-th call to `method`, counted from 1, or every call when
    `call` is `None`, for `seconds`."""

    method: str
    call: int | None
    seconds: float


@dataclass(frozen=True, slots=True)
class Error:
    """Fails the `call`-th call to `method`, counted from 1, or every call when
    `call` is `None`, by raising `RuntimeError(message)`."""

    method: str
    call: int | None
    message: str


class Faults:
    """Faults from `METRL_MOCK_FAULT`: comma-separated specs, each either
    `delay:<method>:<call>:<seconds>` or `error:<method>:<call>:<message>`,
    such as `delay:forward_backward:1:35` or `error:optim_step:1:oom`; a `call`
    of `*` targets every call."""

    def __init__(self, spec: str) -> None:
        self._faults: tuple[Delay | Error, ...] = tuple(
            _parse(fault) for fault in spec.split(",") if fault
        )
        self._calls: Counter[str] = Counter()

    @classmethod
    def from_env(cls) -> Self:
        return cls(os.environ.get("METRL_MOCK_FAULT", ""))

    async def before(self, method: str) -> None:
        """Counts a call to `method` and runs every fault targeting it."""
        self._calls[method] += 1
        for fault in self._faults:
            if fault.method == method and fault.call in (None, self._calls[method]):
                match fault:
                    case Delay(seconds=seconds):
                        await asyncio.sleep(seconds)
                    case Error(message=message):
                        raise RuntimeError(message)


def _parse(fault: str) -> Delay | Error:
    match fault.split(":", 3):
        case ["delay", method, call, seconds]:
            return Delay(method, _call(call), float(seconds))
        case ["error", method, call, message]:
            return Error(method, _call(call), message)
        case _:
            raise ValueError(f"METRL_MOCK_FAULT: cannot parse {fault!r}")


def _call(raw: str) -> int | None:
    return None if raw == "*" else int(raw)
