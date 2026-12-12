import argparse
import asyncio
import contextlib
import importlib
import os
import signal
import sys
import uuid
from typing import cast

import uvloop
from metrl import _core
from metrl.worker import ComputeThread, Load
from metrl.worker.logs import forward_logs


async def run(config: _core.Config) -> None:
    worker_id = str(uuid.uuid7())
    # Before the engine loads, so its logs and its libraries' go to Rust too.
    forward_logs(_core.init_telemetry(worker_id, config))
    load = cast(Load, importlib.import_module(f"metrl.engines.{config.engine}").load)
    engine = await load(
        config.engine_settings(), config.bases, ComputeThread(), config.cached_adapters
    )
    task = asyncio.create_task(
        _core.serve(worker_id, config, engine.bases, engine.sampler, engine.trainer)
    )
    loop = asyncio.get_running_loop()
    signals = (signal.SIGINT, signal.SIGTERM)

    # Cancelling the task makes the Rust runtime unregister and drain. A second
    # signal gets the default action and ends the process at once.
    def stop() -> None:
        for signum in signals:
            loop.remove_signal_handler(signum)
        task.cancel()

    for signum in signals:
        loop.add_signal_handler(signum, stop)
    with contextlib.suppress(asyncio.CancelledError):
        await task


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
