"""SPMD multi-GPU data-parallel Megatron trainer E2E tests: real `metrl-server`
+ `torchrun --standalone --nproc_per_node=N -m metrl.worker` with frozen-base
layer sharding and ZeRO-2 GPU-sharded LoRA AdamW, driven through the Tinker SDK.

Verifies 1-GPU vs N-GPU numerical parity, bidirectional checkpoint portability
(1-GPU `save_state` -> N-GPU `load_state` + Step 3 optimizer-state parity,
N-GPU `save_weights_for_sampler`, and reverse N-GPU `save_state`/`save_weights_for_sampler`
-> 1-GPU restore), multi-RPC gradient accumulation with dummy lockstep waves,
zero-active-token chunked backward lockstep (`len > score_chunk_size`), partial
`lora_layers` (`mlp`-only and `unembed`-only), `gspo` zero active chunks,
invalid-input recovery, graceful `SIGTERM` follower drain, and concurrent
multi-tenant LRU slot + optimizer + CPU gradient spill/reload offload.
"""

import asyncio
import json
import math
import os
import signal
import subprocess
import time
import uuid
from collections.abc import Sequence
from contextlib import ExitStack, suppress
from pathlib import Path
from typing import BinaryIO

import httpx
import numpy as np
import pytest
import tinker
from conftest import (
    ADMIN_DATABASE,
    SERVER,
    create_key,
    database_url,
    free_ports,
    psql,
    spawn,
    wait_for,
)
from tinker import types

BASE = os.environ.get("METRL_GPU_BASE", "Qwen/Qwen3-0.6B")
BASE_PATH = os.environ.get("METRL_GPU_BASE_PATH")
MEGATRON_VENV = Path(os.environ.get("METRL_MEGATRON_VENV", ".venv-megatron"))
PACK_MAX_TOKENS = int(os.environ.get("METRL_PACK_MAX_TOKENS", "4096"))
STARTUP_TIMEOUT = float(os.environ.get("METRL_GPU_STARTUP", "360"))

PROMPT = [16, 22, 11, 220, 19, 17, 11, 220, 23, 18, 11, 220]


def _detect_is_moe() -> bool:
    source = BASE_PATH or BASE
    cfg_dir = Path(source)
    if (cfg_dir / "config.json").is_file():
        raw = json.loads((cfg_dir / "config.json").read_text())
    else:
        from huggingface_hub import hf_hub_download

        raw = json.loads(Path(hf_hub_download(source, "config.json")).read_text())
    text = raw.get("text_config")
    sources = (text, raw) if isinstance(text, dict) else (raw,)
    for cfg in sources:
        for key in ("num_experts", "num_local_experts", "n_routed_experts"):
            val = cfg.get(key)
            if isinstance(val, int) and not isinstance(val, bool) and val > 1:
                return True
    return False


def _detect_spmd_gpus() -> list[str]:
    override = os.environ.get("METRL_SPMD_GPUS")
    if override:
        return [gpu.strip() for gpu in override.split(",") if gpu.strip()]
    proc = subprocess.run(
        ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return []
    gpus = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    return gpus[:4]


def _spawn_group(
    stack: ExitStack, command: Sequence[str | Path], env: dict[str, str], log: BinaryIO
) -> subprocess.Popen[bytes]:
    process = subprocess.Popen(
        command,
        env=env,
        stdout=log,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )

    def stop() -> None:
        if process.poll() is not None:
            return
        with suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGTERM)
        deadline = time.monotonic() + 20.0
        while time.monotonic() < deadline:
            if process.poll() is None:
                with suppress(subprocess.TimeoutExpired):
                    process.wait(timeout=0.1)
            try:
                os.killpg(process.pid, 0)
            except ProcessLookupError:
                break
            if process.poll() is not None:
                time.sleep(0.1)
        else:
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            kill_deadline = time.monotonic() + 5.0
            while time.monotonic() < kill_deadline:
                if process.poll() is None:
                    with suppress(subprocess.TimeoutExpired):
                        process.wait(timeout=0.05)
                try:
                    os.killpg(process.pid, 0)
                except ProcessLookupError:
                    break
                if process.poll() is not None:
                    time.sleep(0.05)
        if process.poll() is None:
            process.wait()

    stack.callback(stop)
    return process


def _stop_group_gracefully(
    process: subprocess.Popen[bytes],
    *,
    url: str,
    probe_key: str,
    timeout: float = 15.0,
) -> None:
    """Sends a process-group `SIGTERM` (just like Ctrl-C / Slurm, triggering
    `torchrun`'s forwarded second `SIGTERM`) and asserts the group exits cleanly
    before `timeout` AND immediately unregistered from `metrl-server` (proving
    Rank 0 did not get killed by `SIG_DFL` before unregistering and draining)."""
    with suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGTERM)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is None:
            with suppress(subprocess.TimeoutExpired):
                process.wait(timeout=0.1)
        try:
            os.killpg(process.pid, 0)
        except ProcessLookupError:
            break
        if process.poll() is not None:
            time.sleep(0.1)
    else:
        pytest.fail(f"worker group pid={process.pid} did not exit within {timeout:.1f}s of SIGTERM")
    # If Rank 0 had been killed by `SIG_DFL` on `torchrun`'s second `SIGTERM`,
    # the worker row would remain live in Postgres until its 30s lease expired.
    caps = httpx.get(
        f"{url}/api/v1/get_server_capabilities",
        headers={"x-api-key": probe_key},
        timeout=5,
    )
    assert caps.status_code == 200, caps.text
    assert not any(
        m["model_name"] == BASE and m["trainable"] for m in caps.json()["supported_models"]
    ), "Rank 0 did not unregister before exiting on process-group SIGTERM"


def _write_trainer_config(
    path: Path,
    *,
    server_grpc: int,
    trainer_grpc: int,
    trainer_system: int,
    object_url: str,
    gpu_slots: int,
    shard_base: bool,
) -> None:
    base_path_line = f'path = "{BASE_PATH}"\n' if BASE_PATH else ""
    path.write_text(
        f"""\
grpc_addr = "127.0.0.1:{trainer_grpc}"
system_addr = "127.0.0.1:{trainer_system}"
servers = ["http://127.0.0.1:{server_grpc}"]
max_engine_calls = 4

[engine]
name = "megatron"

[engine.megatron]
device = 0
dtype = "bfloat16"
max_lora_rank = 32
gpu_slots = {gpu_slots}
unembed_lora = true
recompute_activations = true
score_chunk_size = 256
pack_max_tokens = {PACK_MAX_TOKENS}
shard_base = {"true" if shard_base else "false"}
tp_size = 1
pp_size = 1
ep_size = 1

[object]
url = "{object_url}"
access_key_id = "metrl"

[[bases]]
name = "{BASE}"
{base_path_line}roles = ["trainer"]
max_context_length = 4096
"""
    )


def _datum(tokens: list[int], targets: list[int], weights: list[float]) -> types.Datum:
    return types.Datum(
        model_input=types.ModelInput.from_ints(tokens),
        loss_fn_inputs={
            "target_tokens": types.TensorData(data=targets, dtype="int64", shape=[len(targets)]),
            "weights": types.TensorData(data=weights, dtype="float32", shape=[len(weights)]),
        },
    )


def _gspo_datum(
    tokens: list[int],
    targets: list[int],
    old_logprobs: list[float],
    advantages: list[float],
    mask: list[float],
) -> types.Datum:
    n = len(targets)
    return types.Datum(
        model_input=types.ModelInput.from_ints(tokens),
        loss_fn_inputs={
            "target_tokens": types.TensorData(data=targets, dtype="int64", shape=[n]),
            "logprobs": types.TensorData(data=old_logprobs, dtype="float32", shape=[n]),
            "advantages": types.TensorData(data=advantages, dtype="float32", shape=[n]),
            "sequence_ratio_mask": types.TensorData(data=mask, dtype="float32", shape=[n]),
        },
    )


def _wait_trainer_ready(
    *,
    url: str,
    probe_key: str,
    trainer_system: int,
    processes: list[tuple[subprocess.Popen[bytes], Path]],
) -> None:
    def ready() -> bool:
        for proc, log in processes:
            assert proc.poll() is None, f"{log.name} exited:\n{log.read_text()}"
        try:
            caps = httpx.get(
                f"{url}/api/v1/get_server_capabilities",
                headers={"x-api-key": probe_key},
                timeout=5,
            )
            health = httpx.get(f"http://127.0.0.1:{trainer_system}/ready", timeout=2)
        except httpx.TransportError:
            return False
        if caps.status_code != 200 or health.status_code != 200:
            return False
        return any(
            m["model_name"] == BASE and m["trainable"] for m in caps.json()["supported_models"]
        )

    wait_for(ready, "Megatron trainer did not register", STARTUP_TIMEOUT)


def _assert_logprobs_close(
    actual: Sequence[float],
    expected: Sequence[float],
    *,
    is_moe: bool,
    label: str,
    same_pack: bool = False,
) -> None:
    a = np.asarray(actual, dtype=np.float64)
    b = np.asarray(expected, dtype=np.float64)
    assert a.shape == b.shape, f"{label}: shape mismatch {a.shape} != {b.shape}"
    diffs = np.abs(a - b)
    assert np.all(np.isfinite(diffs)), f"{label}: non-finite logprobs diff"
    max_diff = float(diffs.max()) if diffs.size else 0.0
    mean_diff = float(diffs.mean()) if diffs.size else 0.0
    if same_pack:
        max_tol = 0.05 if is_moe else 1e-3
        mean_tol = 5e-3 if is_moe else 1e-4
        assert max_diff <= max_tol and mean_diff <= mean_tol, (
            f"{label}: logprobs diverged (max={max_diff:.5f}, mean={mean_diff:.5f}, "
            f"limits=({max_tol}, {mean_tol}))"
        )
    elif is_moe:
        # Different THD pack sizes on deep 256-expert MoE models can flip a
        # top-k router tie on isolated tokens (even 2-3 tokens in a 48-token
        # sequence move p95) while the median and sequence mean stay tight.
        p50_diff = float(np.median(diffs)) if diffs.size else 0.0
        assert p50_diff <= 0.10 and mean_diff <= 0.15, (
            f"{label}: MoE logprobs diverged (p50={p50_diff:.5f}, mean={mean_diff:.5f}, "
            f"max={max_diff:.5f}, limits=(0.10, 0.15))"
        )
    else:
        assert max_diff <= 0.35 and mean_diff <= 0.05, (
            f"{label}: logprobs diverged (max={max_diff:.5f}, mean={mean_diff:.5f}, "
            "limits=(0.35, 0.05))"
        )


def _build_mixed_batch() -> list[types.Datum]:
    # Multiples of 8 keep 1-GPU packed and N-GPU split batches on the same
    # 8-aligned cuBLAS BF16 GEMM kernels while exercising variable lengths.
    # Datum 3 (`280 > score_chunk_size = 256`) has all-zero weights so chunked
    # unembedding zero-active-token lockstep backward is genuinely exercised.
    lengths = [320, 48, 288, 280, 24, 272]
    datums: list[types.Datum] = []
    for idx, length in enumerate(lengths):
        seq = (PROMPT * ((length // len(PROMPT)) + 2))[:length]
        targets = [*seq[1:], PROMPT[idx % len(PROMPT)]]
        weights = [0.0] * length if idx == 3 else ([0.0] * 8 + [1.0] * (length - 8))
        datums.append(_datum(seq, targets, weights))
    return datums


def test_gpu_spmd_bus_planner_and_sharder_invariants() -> None:
    """Runs unit regressions for `SpmdBus` (16 MiB reply under leader lag,
    `_recv_exact` timeout propagation, seq-mismatch/send-error poisoning),
    `plan_dp_waves`, and a 2-GPU CUDA `FrozenBaseSharder` backpressure check."""
    venv_bin = MEGATRON_VENV.resolve() / "bin"
    megatron_python = venv_bin / "python"
    torchrun_bin = venv_bin / "torchrun"
    if not megatron_python.exists() or not torchrun_bin.exists():
        pytest.skip(f"Megatron venv missing ({megatron_python}, {torchrun_bin})")
    spmd_gpus = _detect_spmd_gpus()
    if len(spmd_gpus) < 2:
        pytest.skip(f"SPMD test requires >= 2 CUDA GPUs, found {spmd_gpus}")

    repo_root = Path(__file__).resolve().parents[2]
    unit_script = repo_root / "engines" / "megatron" / "tests" / "test_spmd.py"
    subprocess.run(
        [megatron_python, "-m", "unittest", "discover", "-s", str(unit_script.parent), "-v"],
        check=True,
    )
    (rdzv_port,) = free_ports(1)
    env = os.environ | {"CUDA_VISIBLE_DEVICES": f"{spmd_gpus[0]},{spmd_gpus[1]}"}
    subprocess.run(
        [
            torchrun_bin,
            "--standalone",
            f"--master_port={rdzv_port}",
            "--nproc_per_node=2",
            str(unit_script),
        ],
        env=env,
        check=True,
    )


def test_gpu_spmd_data_parallel_parity_and_portability(
    request: pytest.FixtureRequest, tmp_path: Path
) -> None:
    """Runs a 1-GPU reference worker and then an N-GPU `torchrun` SPMD worker
    against the same `metrl-server`, asserting numerical parity, bidirectional
    checkpoint portability, dummy-wave accumulation, partial `lora_layers`, and
    multi-tenant LRU slot/optimizer offload."""
    venv_bin = MEGATRON_VENV.resolve() / "bin"
    megatron_bin = venv_bin / "metrl-worker"
    torchrun_bin = venv_bin / "torchrun"
    if not megatron_bin.exists() or not torchrun_bin.exists():
        pytest.skip(f"Megatron venv missing ({megatron_bin}, {torchrun_bin})")
    spmd_gpus = _detect_spmd_gpus()
    if len(spmd_gpus) < 2:
        pytest.skip(f"SPMD test requires >= 2 CUDA GPUs, found {spmd_gpus}")

    template: str = request.getfixturevalue("template")
    is_moe = _detect_is_moe()
    object_dir = tmp_path / "objects"
    object_dir.mkdir()
    db_name = f"metrl_spmd_{uuid.uuid4().hex[:12]}"
    server_http, server_grpc, server_system = free_ports(3)
    server_env = os.environ | {
        "METRL_DATABASE_URL": database_url(db_name),
        "METRL_HTTP_ADDR": f"127.0.0.1:{server_http}",
        "METRL_GRPC_ADDR": f"127.0.0.1:{server_grpc}",
        "METRL_SYSTEM_ADDR": f"127.0.0.1:{server_system}",
        "METRL_OBJECT__URL": object_dir.as_uri(),
        "METRL_OBJECT__SECRET_ACCESS_KEY": "metrl-dev-secret",
        "METRL_WORKER_RPC_TIMEOUT": "120",
    }
    url = f"http://127.0.0.1:{server_http}"
    batch = _build_mixed_batch()
    adam = types.AdamParams(learning_rate=1e-4, grad_clip_norm=1.0)

    psql("clone_database", ADMIN_DATABASE, name=db_name, template=template)
    with ExitStack() as server_stack:
        server_stack.callback(psql, "drop_database", ADMIN_DATABASE, name=db_name)
        server_stack.callback(psql, "terminate_walsender", db_name)

        probe_key = create_key(server_env, "spmd-probe")
        alpha_key = create_key(server_env, "spmd-alpha")
        beta_key = create_key(server_env, "spmd-beta")
        server_log = tmp_path / "server.log"
        server_proc = spawn(
            server_stack, [SERVER], server_env, server_stack.enter_context(server_log.open("wb"))
        )

        # Phase 1: 1-GPU reference run (saves reference logprobs + checkpoint + adapter).
        ref_t_grpc, ref_t_sys = free_ports(2)
        ref_cfg = tmp_path / "worker-1gpu.toml"
        _write_trainer_config(
            ref_cfg,
            server_grpc=server_grpc,
            trainer_grpc=ref_t_grpc,
            trainer_system=ref_t_sys,
            object_url=object_dir.as_uri(),
            gpu_slots=2,
            shard_base=False,
        )
        ref_env = os.environ | {
            "CUDA_VISIBLE_DEVICES": spmd_gpus[0],
            "METRL_CONFIG": str(ref_cfg),
            "METRL_OBJECT__SECRET_ACCESS_KEY": "metrl-dev-secret",
        }
        ref_log = tmp_path / "trainer-1gpu.log"
        with ExitStack() as ref_stack:
            ref_proc = _spawn_group(
                ref_stack,
                [megatron_bin],
                ref_env,
                ref_stack.enter_context(ref_log.open("wb")),
            )
            _wait_trainer_ready(
                url=url,
                probe_key=probe_key,
                trainer_system=ref_t_sys,
                processes=[(server_proc, server_log), (ref_proc, ref_log)],
            )

            async def run_ref() -> tuple[
                float,
                list[float],
                float,
                list[list[float]],
                float,
                list[list[float]],
                float,
                list[list[float]],
                float,
                list[list[float]],
                str,
                str,
            ]:
                with tinker.ServiceClient(base_url=url, api_key=alpha_key) as client:
                    tr = await client.create_lora_training_client(base_model=BASE, rank=8, seed=42)
                    s0 = await tr.forward(batch[:1], "cross_entropy")
                    f0 = await tr.forward(batch, "cross_entropy")
                    await tr.forward_backward(batch, "cross_entropy")
                    await tr.optim_step(adam)
                    f1 = await tr.forward(batch, "cross_entropy")
                    await tr.forward_backward(batch, "cross_entropy")
                    await tr.optim_step(adam)
                    f2 = await tr.forward(batch, "cross_entropy")
                    ckpt = await tr.save_state("ref-1gpu")
                    adapter = await tr.save_weights_for_sampler("ref-1gpu-adapter")
                    await tr.forward_backward(batch, "cross_entropy")
                    await tr.optim_step(adam)
                    f3 = await tr.forward(batch, "cross_entropy")
                    return (
                        s0.metrics["loss:sum"],
                        list(s0.loss_fn_outputs[0]["logprobs"].data),
                        f0.metrics["loss:sum"],
                        [list(o["logprobs"].data) for o in f0.loss_fn_outputs],
                        f1.metrics["loss:sum"],
                        [list(o["logprobs"].data) for o in f1.loss_fn_outputs],
                        f2.metrics["loss:sum"],
                        [list(o["logprobs"].data) for o in f2.loss_fn_outputs],
                        f3.metrics["loss:sum"],
                        [list(o["logprobs"].data) for o in f3.loss_fn_outputs],
                        ckpt.path,
                        adapter.path,
                    )

            (
                ref_single_loss0,
                ref_single_lp0,
                ref_loss0,
                ref_lp0,
                ref_loss1,
                ref_lp1,
                ref_loss2,
                ref_lp2,
                ref_loss3,
                ref_lp3,
                ref_ckpt_path,
                ref_adapter_path,
            ) = asyncio.run(run_ref())
        assert ref_loss3 < ref_loss2 < ref_loss1 < ref_loss0, (
            f"1-GPU reference did not learn: "
            f"{ref_loss0} -> {ref_loss1} -> {ref_loss2} -> {ref_loss3}"
        )

        # Phase 2: N-GPU SPMD worker with frozen-base sharding + GPU-sharded AdamW.
        spmd_t_grpc, spmd_t_sys, rdzv_port = free_ports(3)
        spmd_cfg = tmp_path / "worker-spmd.toml"
        _write_trainer_config(
            spmd_cfg,
            server_grpc=server_grpc,
            trainer_grpc=spmd_t_grpc,
            trainer_system=spmd_t_sys,
            object_url=object_dir.as_uri(),
            gpu_slots=1,
            shard_base=True,
        )
        spmd_env = os.environ | {
            "CUDA_VISIBLE_DEVICES": ",".join(spmd_gpus),
            "METRL_CONFIG": str(spmd_cfg),
            "METRL_OBJECT__SECRET_ACCESS_KEY": "metrl-dev-secret",
        }
        spmd_log = tmp_path / "trainer-spmd.log"
        spmd_cmd: list[str | Path] = [
            torchrun_bin,
            "--standalone",
            f"--master_port={rdzv_port}",
            f"--nproc_per_node={len(spmd_gpus)}",
            "-m",
            "metrl.worker",
            "--config",
            str(spmd_cfg),
        ]
        with ExitStack() as spmd_stack:
            spmd_proc = _spawn_group(
                spmd_stack,
                spmd_cmd,
                spmd_env,
                spmd_stack.enter_context(spmd_log.open("wb")),
            )
            _wait_trainer_ready(
                url=url,
                probe_key=probe_key,
                trainer_system=spmd_t_sys,
                processes=[(server_proc, server_log), (spmd_proc, spmd_log)],
            )

            async def run_spmd() -> tuple[
                str, str, float, list[list[float]], float, list[list[float]]
            ]:
                loss_rel = 5e-2 if is_moe else 1.5e-2
                loss_abs = 0.5
                with (
                    tinker.ServiceClient(base_url=url, api_key=alpha_key) as alpha,
                    tinker.ServiceClient(base_url=url, api_key=beta_key) as beta,
                ):
                    # A) 1-GPU vs N-GPU numerical parity: exact same-pack single-datum
                    # check (verifies zero sharding/SPMD drift) + 2 full mixed-batch steps.
                    tr = await alpha.create_lora_training_client(base_model=BASE, rank=8, seed=42)
                    s0 = await tr.forward(batch[:1], "cross_entropy")
                    assert math.isclose(
                        s0.metrics["loss:sum"],
                        ref_single_loss0,
                        rel_tol=1e-3 if is_moe else 1e-4,
                        abs_tol=1e-2 if is_moe else 1e-4,
                    )
                    _assert_logprobs_close(
                        s0.loss_fn_outputs[0]["logprobs"].data,
                        ref_single_lp0,
                        is_moe=is_moe,
                        label="same_pack_step0[0]",
                        same_pack=True,
                    )
                    f0 = await tr.forward(batch, "cross_entropy")
                    assert math.isclose(
                        f0.metrics["loss:sum"], ref_loss0, rel_tol=loss_rel, abs_tol=loss_abs
                    )
                    for idx, (out, exp) in enumerate(zip(f0.loss_fn_outputs, ref_lp0, strict=True)):
                        _assert_logprobs_close(
                            out["logprobs"].data, exp, is_moe=is_moe, label=f"step0[{idx}]"
                        )

                    await tr.forward_backward(batch, "cross_entropy")
                    await tr.optim_step(adam)
                    f1 = await tr.forward(batch, "cross_entropy")
                    assert math.isclose(
                        f1.metrics["loss:sum"], ref_loss1, rel_tol=loss_rel, abs_tol=loss_abs
                    )
                    for idx, (out, exp) in enumerate(zip(f1.loss_fn_outputs, ref_lp1, strict=True)):
                        _assert_logprobs_close(
                            out["logprobs"].data, exp, is_moe=is_moe, label=f"step1[{idx}]"
                        )

                    await tr.forward_backward(batch, "cross_entropy")
                    await tr.optim_step(adam)
                    f2 = await tr.forward(batch, "cross_entropy")
                    assert math.isclose(
                        f2.metrics["loss:sum"], ref_loss2, rel_tol=loss_rel, abs_tol=loss_abs
                    )
                    for idx, (out, exp) in enumerate(zip(f2.loss_fn_outputs, ref_lp2, strict=True)):
                        _assert_logprobs_close(
                            out["logprobs"].data, exp, is_moe=is_moe, label=f"step2[{idx}]"
                        )

                    # Export PEFT adapter directly from SPMD (exercises GatherWeightsCmd).
                    spmd_adapter = await tr.save_weights_for_sampler("spmd-step2-adapter")

                    # B) Multi-RPC accumulation + dummy waves (len < world_size)
                    # + mid-step forward() preserving pending gradients.
                    accum = await alpha.create_lora_training_client(
                        base_model=BASE, rank=8, seed=42
                    )
                    await accum.forward_backward(batch[:1], "cross_entropy")
                    mid_fwd = await accum.forward(batch[:1], "cross_entropy")
                    assert math.isfinite(mid_fwd.metrics["loss:sum"])
                    await accum.forward_backward(batch[1:], "cross_entropy")
                    await accum.optim_step(adam)
                    accum_f1 = await accum.forward(batch, "cross_entropy")
                    assert math.isclose(
                        accum_f1.metrics["loss:sum"],
                        f1.metrics["loss:sum"],
                        rel_tol=loss_rel,
                        abs_tol=loss_abs,
                    )
                    for idx, (out_a, out_s) in enumerate(
                        zip(accum_f1.loss_fn_outputs, f1.loss_fn_outputs, strict=True)
                    ):
                        _assert_logprobs_close(
                            out_a["logprobs"].data,
                            out_s["logprobs"].data,
                            is_moe=is_moe,
                            label=f"multi_rpc_step1[{idx}]",
                        )

                    # C) Bidirectional checkpoint portability + Step 3 optimizer
                    # moment parity + `save_weights_for_sampler` / `load_adapter`.
                    ported = await alpha.create_training_client_from_state_with_optimizer(
                        ref_ckpt_path
                    )
                    ported_f2 = await ported.forward(batch, "cross_entropy")
                    assert math.isclose(
                        ported_f2.metrics["loss:sum"],
                        ref_loss2,
                        rel_tol=loss_rel,
                        abs_tol=loss_abs,
                    )
                    for idx, (out, exp) in enumerate(
                        zip(ported_f2.loss_fn_outputs, ref_lp2, strict=True)
                    ):
                        _assert_logprobs_close(
                            out["logprobs"].data, exp, is_moe=is_moe, label=f"ported_ckpt[{idx}]"
                        )
                    await ported.forward_backward(batch, "cross_entropy")
                    await ported.optim_step(adam)
                    f3 = await ported.forward(batch, "cross_entropy")
                    assert math.isclose(
                        f3.metrics["loss:sum"],
                        ref_loss3,
                        rel_tol=loss_rel,
                        abs_tol=loss_abs,
                    )
                    for idx, (out, exp) in enumerate(zip(f3.loss_fn_outputs, ref_lp3, strict=True)):
                        _assert_logprobs_close(
                            out["logprobs"].data, exp, is_moe=is_moe, label=f"ported_step3[{idx}]"
                        )
                    spmd_ckpt = await ported.save_state("spmd-step3")
                    reloaded = await alpha.create_training_client_from_state_with_optimizer(
                        spmd_ckpt.path
                    )
                    reloaded_f3 = await reloaded.forward(batch, "cross_entropy")
                    assert math.isclose(
                        reloaded_f3.metrics["loss:sum"],
                        f3.metrics["loss:sum"],
                        rel_tol=1e-4,
                        abs_tol=1e-4,
                    )
                    # Step 4 on `reloaded` gives an N-GPU post-checkpoint step
                    # target so Phase 3 verifies reverse N-GPU -> 1-GPU AdamW
                    # moments (`m`, `v`, `step`), not just weight restoration.
                    await reloaded.forward_backward(batch, "cross_entropy")
                    await reloaded.optim_step(adam)
                    reloaded_f4 = await reloaded.forward(batch, "cross_entropy")
                    for label, adapter_path in (
                        ("ref_adapter", ref_adapter_path),
                        ("spmd_adapter", spmd_adapter.path),
                    ):
                        loaded_adapter = await alpha.create_training_client_from_state(adapter_path)
                        adapter_f2 = await loaded_adapter.forward(batch, "cross_entropy")
                        assert math.isclose(
                            adapter_f2.metrics["loss:sum"],
                            ref_loss2,
                            rel_tol=loss_rel,
                            abs_tol=loss_abs,
                        ), f"{label} forward loss mismatch"

                    # D) Concurrent multi-tenant offload (`gpu_slots=1` forces
                    # slot eviction, optimizer shard CPU offload, and CPU grad
                    # spill/reload across interleaved tenants) + partial
                    # `lora_layers` + invalid-input recovery + GSPO lockstep.
                    mlp_only = await beta.create_lora_training_client(
                        base_model=BASE,
                        rank=8,
                        seed=7,
                        train_mlp=True,
                        train_attn=False,
                        train_unembed=False,
                    )
                    unembed_only = await beta.create_lora_training_client(
                        base_model=BASE,
                        rank=8,
                        seed=11,
                        train_mlp=False,
                        train_attn=False,
                        train_unembed=True,
                    )
                    m0_out, u0_out = await asyncio.gather(
                        mlp_only.forward(batch[:2], "cross_entropy"),
                        unembed_only.forward(batch[:2], "cross_entropy"),
                    )
                    m0 = m0_out.metrics["loss:sum"]
                    u0 = u0_out.metrics["loss:sum"]
                    # Interleave backward RPCs across tenants so `mlp_only`'s GPU
                    # gradient slab spills to CPU when `unembed_only` runs and
                    # reloads from CPU on `mlp_only`'s second backward RPC.
                    await mlp_only.forward_backward(batch[:1], "cross_entropy")
                    await unembed_only.forward_backward(batch[:2], "cross_entropy")
                    await mlp_only.forward_backward(batch[1:2], "cross_entropy")
                    await asyncio.gather(mlp_only.optim_step(adam), unembed_only.optim_step(adam))
                    m1_out, u1_out = await asyncio.gather(
                        mlp_only.forward(batch[:2], "cross_entropy"),
                        unembed_only.forward(batch[:2], "cross_entropy"),
                    )
                    m1 = m1_out.metrics["loss:sum"]
                    u1 = u1_out.metrics["loss:sum"]
                    assert math.isfinite(m1) and m1 < m0
                    assert math.isfinite(u1) and u1 < u0

                    # Invalid input must fail cleanly on rank 0 without poisoning
                    # or desynchronizing followers.
                    bad_datum = _datum([10**9, 10**9], [1, 2], [1.0, 1.0])
                    with pytest.raises(tinker.RequestFailedError):
                        await tr.forward([bad_datum], "cross_entropy")
                    recovered = await tr.forward(batch[:1], "cross_entropy")
                    assert math.isfinite(recovered.metrics["loss:sum"])

                    # Dedicated 2-datum CE batch where one rank receives ONLY a
                    # 280-token (> score_chunk_size=256) all-zero-weight datum,
                    # exercising zero-active-chunk CE lockstep backward.
                    seq_a = (PROMPT * 30)[:300]
                    seq_b = (PROMPT * 30)[:280]
                    zero_ce_batch = [
                        _datum(seq_b, [*seq_b[1:], 17], [0.0] * len(seq_b)),
                        _datum(seq_a, [*seq_a[1:], 19], [0.0] * 8 + [1.0] * (len(seq_a) - 8)),
                    ]
                    zero_ce_out = await tr.forward_backward(zero_ce_batch, "cross_entropy")
                    assert math.isfinite(zero_ce_out.metrics["loss:sum"])
                    await tr.optim_step(adam)
                    # Consecutive `optim_step` with no pending grads must be a no-op.
                    before_noop = (await tr.forward(batch[:1], "cross_entropy")).metrics["loss:sum"]
                    await tr.optim_step(adam)
                    after_noop = (await tr.forward(batch[:1], "cross_entropy")).metrics["loss:sum"]
                    assert math.isclose(before_noop, after_noop, rel_tol=0.0, abs_tol=1e-6)

                    # GSPO with zero-advantage datum alongside active datum tests
                    # chunked GSPO lockstep backward across ranks.
                    gspo_batch = [
                        _gspo_datum(
                            seq_a,
                            [*seq_a[1:], 17],
                            [-2.0] * len(seq_a),
                            [0.0] * len(seq_a),
                            [1.0] * len(seq_a),
                        ),
                        _gspo_datum(
                            seq_b,
                            [*seq_b[1:], 19],
                            [-2.0] * len(seq_b),
                            [0.0] * 4 + [0.5] * (len(seq_b) - 4),
                            [0.0] * 4 + [1.0] * (len(seq_b) - 4),
                        ),
                    ]
                    gspo_out = await tr.forward_backward(gspo_batch, "gspo")
                    assert math.isfinite(gspo_out.metrics["loss:sum"])
                    assert math.isfinite(gspo_out.metrics["gspo_sequence_log_ratio:mean"])
                    await tr.optim_step(adam)
                    return (
                        spmd_ckpt.path,
                        spmd_adapter.path,
                        f3.metrics["loss:sum"],
                        [list(o["logprobs"].data) for o in f3.loss_fn_outputs],
                        reloaded_f4.metrics["loss:sum"],
                        [list(o["logprobs"].data) for o in reloaded_f4.loss_fn_outputs],
                    )

            (
                spmd_ckpt_path,
                spmd_adapter_path,
                spmd_loss3,
                spmd_lp3,
                spmd_loss4,
                spmd_lp4,
            ) = asyncio.run(run_spmd())
            _stop_group_gracefully(spmd_proc, url=url, probe_key=probe_key)

        # Phase 3: Reverse portability (N-GPU `save_state` and
        # `save_weights_for_sampler` restored onto a 1-GPU worker).
        rev_t_grpc, rev_t_sys = free_ports(2)
        rev_cfg = tmp_path / "worker-1gpu-reverse.toml"
        _write_trainer_config(
            rev_cfg,
            server_grpc=server_grpc,
            trainer_grpc=rev_t_grpc,
            trainer_system=rev_t_sys,
            object_url=object_dir.as_uri(),
            gpu_slots=2,
            shard_base=False,
        )
        rev_env = os.environ | {
            "CUDA_VISIBLE_DEVICES": spmd_gpus[0],
            "METRL_CONFIG": str(rev_cfg),
            "METRL_OBJECT__SECRET_ACCESS_KEY": "metrl-dev-secret",
        }
        rev_log = tmp_path / "trainer-1gpu-reverse.log"
        with ExitStack() as rev_stack:
            rev_proc = _spawn_group(
                rev_stack,
                [megatron_bin],
                rev_env,
                rev_stack.enter_context(rev_log.open("wb")),
            )
            _wait_trainer_ready(
                url=url,
                probe_key=probe_key,
                trainer_system=rev_t_sys,
                processes=[(server_proc, server_log), (rev_proc, rev_log)],
            )

            async def run_reverse() -> None:
                loss_rel = 5e-2 if is_moe else 1.5e-2
                loss_abs = 0.5
                with tinker.ServiceClient(base_url=url, api_key=alpha_key) as client:
                    rev_state = await client.create_training_client_from_state_with_optimizer(
                        spmd_ckpt_path
                    )
                    rev_f3 = await rev_state.forward(batch, "cross_entropy")
                    assert math.isclose(
                        rev_f3.metrics["loss:sum"],
                        spmd_loss3,
                        rel_tol=loss_rel,
                        abs_tol=loss_abs,
                    )
                    for idx, (out, exp) in enumerate(
                        zip(rev_f3.loss_fn_outputs, spmd_lp3, strict=True)
                    ):
                        _assert_logprobs_close(
                            out["logprobs"].data, exp, is_moe=is_moe, label=f"reverse_state[{idx}]"
                        )
                    await rev_state.forward_backward(batch, "cross_entropy")
                    await rev_state.optim_step(adam)
                    rev_f4 = await rev_state.forward(batch, "cross_entropy")
                    assert math.isclose(
                        rev_f4.metrics["loss:sum"],
                        spmd_loss4,
                        rel_tol=loss_rel,
                        abs_tol=loss_abs,
                    )
                    for idx, (out, exp) in enumerate(
                        zip(rev_f4.loss_fn_outputs, spmd_lp4, strict=True)
                    ):
                        _assert_logprobs_close(
                            out["logprobs"].data, exp, is_moe=is_moe, label=f"reverse_step4[{idx}]"
                        )
                    rev_adapter = await client.create_training_client_from_state(spmd_adapter_path)
                    rev_f2 = await rev_adapter.forward(batch, "cross_entropy")
                    assert math.isclose(
                        rev_f2.metrics["loss:sum"],
                        ref_loss2,
                        rel_tol=loss_rel,
                        abs_tol=loss_abs,
                    )

            asyncio.run(run_reverse())
