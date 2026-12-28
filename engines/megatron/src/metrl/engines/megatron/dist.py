"""`torch.distributed` and Megatron-Core parallel-state bootstrap for single-GPU
and SPMD data-parallel (`tp_size == pp_size == ep_size == 1`) workers."""

import atexit
import contextlib
import os
import socket
from dataclasses import dataclass
from pathlib import Path

import torch


@dataclass(frozen=True, slots=True)
class DistContext:
    """Process-group coordinates and bound CUDA device for this worker rank."""

    rank: int
    local_rank: int
    world_size: int
    device: torch.device
    dp_group: torch.distributed.ProcessGroup | None
    local_world_size: int = 1


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw:
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"environment variable {name} must be an integer, got {raw!r}") from exc


def ensure_initialized(
    *,
    device_index: int,
    tp_size: int,
    pp_size: int,
    ep_size: int,
) -> DistContext:
    """Initializes NCCL and Megatron parallel state for single-rank or SPMD
    data-parallel (`tp_size == pp_size == ep_size == 1`) execution."""
    if tp_size != 1 or pp_size != 1 or ep_size != 1:
        raise ValueError(
            "multi-GPU tp_size/pp_size/ep_size > 1 is not yet implemented; "
            "run a single-GPU worker or launch SPMD data parallelism via torchrun "
            "with tp_size=pp_size=ep_size=1"
        )
    if not torch.cuda.is_available():
        raise RuntimeError("megatron engine requires a CUDA GPU")

    world_size = _env_int("WORLD_SIZE", 1)
    if world_size <= 0:
        raise ValueError(f"WORLD_SIZE must be positive, got {world_size}")
    if world_size > 1:
        rank = _env_int("RANK", -1)
        local_rank = _env_int("LOCAL_RANK", -1)
        if rank < 0 or rank >= world_size:
            raise ValueError(f"RANK ({rank}) must be in [0, {world_size})")
        if local_rank < 0 or local_rank >= torch.cuda.device_count():
            raise ValueError(
                f"LOCAL_RANK ({local_rank}) out of range for "
                f"{torch.cuda.device_count()} visible GPU(s)"
            )
        bound_index = local_rank
    else:
        rank = 0
        local_rank = 0
        if device_index < 0 or device_index >= torch.cuda.device_count():
            raise ValueError(
                f"megatron device index {device_index} out of range for "
                f"{torch.cuda.device_count()} visible GPU(s)"
            )
        bound_index = device_index

    device = torch.device("cuda", bound_index)
    torch.cuda.set_device(bound_index)

    if not torch.distributed.is_initialized():
        if world_size == 1:
            os.environ.setdefault("RANK", "0")
            os.environ.setdefault("WORLD_SIZE", "1")
            os.environ.setdefault("LOCAL_RANK", "0")
            # In-process HashStore avoids a free-port TOCTOU window for world_size=1.
            torch.distributed.init_process_group(
                backend="nccl",
                store=torch.distributed.HashStore(),
                rank=0,
                world_size=1,
            )
        else:
            torch.distributed.init_process_group(
                backend="nccl",
                device_id=device,
            )
        atexit.register(_destroy_group)

    from megatron.core import parallel_state
    from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed

    if not parallel_state.is_initialized():
        parallel_state.initialize_model_parallel(
            tensor_model_parallel_size=tp_size,
            pipeline_model_parallel_size=pp_size,
        )
        model_parallel_cuda_manual_seed(0)

    dp_group = parallel_state.get_data_parallel_group() if world_size > 1 else None
    local_world_size = 1
    if world_size > 1 and dp_group is not None:
        env_local = _env_int("LOCAL_WORLD_SIZE", 0)
        has_env = torch.tensor(1 if env_local > 0 else 0, dtype=torch.int32, device=device)
        torch.distributed.all_reduce(has_env, op=torch.distributed.ReduceOp.MIN, group=dp_group)
        if int(has_env.item()) == 1:
            local_world_size = env_local
        else:
            boot_id = ""
            with contextlib.suppress(OSError):
                boot_id = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
            my_key = (socket.gethostname(), boot_id)
            host_keys: list[tuple[str, str] | None] = [None] * dp_group.size()
            torch.distributed.all_gather_object(host_keys, my_key, group=dp_group)
            local_world_size = max(1, sum(1 for k in host_keys if k == my_key))
    return DistContext(
        rank=rank,
        local_rank=local_rank,
        world_size=world_size,
        device=device,
        dp_group=dp_group,
        local_world_size=local_world_size,
    )


def _destroy_group() -> None:
    if torch.distributed.is_initialized():
        with contextlib.suppress(Exception):
            torch.distributed.destroy_process_group()
