import argparse
import asyncio
import contextlib
import importlib
import os
import signal
import sys
from collections.abc import Awaitable
from typing import cast

import uvloop
from metrl import _core
from metrl.worker import ComputeThread, Load
from metrl.worker.logs import forward_logs

# Matches `crates/worker/src/runtime.rs`: in-flight `register` + `unregister`
# (each bounded by `CALL_TIMEOUT = 10s` per server), plus `UNREGISTER_GRACE`
# (1s), `DRAIN_TIMEOUT` (30s), and telemetry flush headroom.
_SERVER_CALL_BUDGET_S = 20.0
_DRAIN_OVERHEAD_S = 45.0


def _follower_drain_grace(config: _core.Config) -> float:
    return _SERVER_CALL_BUDGET_S * max(1, len(config.servers)) + _DRAIN_OVERHEAD_S


async def _await(awaitable: Awaitable[None]) -> None:
    await awaitable


async def run(config: _core.Config) -> None:
    worker_id = _core.uuid7()
    # Before the engine loads, so its logs and its libraries' go to Rust too.
    forward_logs(_core.init_telemetry(worker_id, config))
    load = cast(Load, importlib.import_module(f"metrl.engines.{config.engine}").load)
    engine = await load(
        config.engine_settings(), config.bases, ComputeThread(), config.cached_adapters
    )
    is_follower = engine.follower is not None
    if engine.follower is not None:
        task = asyncio.create_task(_await(engine.follower()))
    else:
        task = asyncio.create_task(
            _core.serve(worker_id, config, engine.bases, engine.sampler, engine.trainer)
        )
    loop = asyncio.get_running_loop()
    grace_s = _follower_drain_grace(config)
    drain_timer: asyncio.TimerHandle | None = None
    shutting_down = False

    # Keep `SIGTERM` caught and idempotent once shutdown begins: a process-group
    # `SIGTERM` hits every rank immediately and `torchrun` forwards a second
    # `SIGTERM` milliseconds later; restoring `SIG_DFL` on the first signal
    # would kill every rank before Rank 0 unregisters, drains, and sends
    # `ShutdownCmd`. Remove `SIGINT` so a second Ctrl-C exits at once.
    def stop() -> None:
        nonlocal drain_timer, shutting_down
        if shutting_down:
            return
        shutting_down = True
        loop.remove_signal_handler(signal.SIGINT)
        if is_follower:
            drain_timer = loop.call_later(grace_s, task.cancel)
        else:
            task.cancel()

    for signum in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(signum, stop)
    try:
        with contextlib.suppress(asyncio.CancelledError):
            await task
    finally:
        if drain_timer is not None:
            drain_timer.cancel()
        if engine.close is not None:
            await engine.close()


def main() -> None:
    parser = argparse.ArgumentParser(prog="metrl-worker", description="Metrl worker")
    parser.add_argument("--config", default=os.environ.get("METRL_CONFIG", "config/worker.toml"))
    parser.add_argument(
        "command",
        nargs="?",
        choices=("serve", "health"),
        default="serve",
        help="serve (default), or health: exit nonzero unless this worker answers /live "
        "on its system port, the image's health check",
    )
    args = parser.parse_args()
    config = _core.Config.load(args.config)
    if args.command == "health":
        try:
            _core.check_health(config)
        except RuntimeError as error:
            sys.exit(str(error))
    else:
        uvloop.run(run(config))
