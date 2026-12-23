"""Single-rank `torch.distributed` and Megatron-Core model-parallel bootstrap."""

import atexit
import contextlib
import os

import torch


def ensure_initialized(
    *,
    device_index: int,
    tp_size: int,
    pp_size: int,
    ep_size: int,
) -> torch.device:
    """Initializes single-rank NCCL and Megatron parallel state for Phase 1
    (`tp_size == pp_size == ep_size == 1`), returning the bound CUDA device."""
    if tp_size != 1 or pp_size != 1 or ep_size != 1:
        raise ValueError(
            "multi-GPU tp_size/pp_size/ep_size > 1 is not yet implemented in Phase 1; "
            "run one single-GPU trainer worker per GPU or wait for Phase 2 SPMD support"
        )
    if not torch.cuda.is_available():
        raise RuntimeError("megatron engine requires a CUDA GPU")
    if device_index < 0 or device_index >= torch.cuda.device_count():
        raise ValueError(
            f"megatron device index {device_index} out of range for "
            f"{torch.cuda.device_count()} visible GPU(s)"
        )

    torch.cuda.set_device(device_index)
    if not torch.distributed.is_initialized():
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
        atexit.register(_destroy_group)

    from megatron.core import parallel_state
    from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed

    if not parallel_state.is_initialized():
        parallel_state.initialize_model_parallel(
            tensor_model_parallel_size=tp_size,
            pipeline_model_parallel_size=pp_size,
        )
        model_parallel_cuda_manual_seed(0)

    return torch.device("cuda", device_index)


def _destroy_group() -> None:
    if torch.distributed.is_initialized():
        with contextlib.suppress(Exception):
            torch.distributed.destroy_process_group()
