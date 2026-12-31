import asyncio
import json
import math
import os
import signal
import subprocess
import time
import uuid
from collections.abc import Generator, Iterator, Sequence
from contextlib import ExitStack, contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import httpx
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
from kl0_checkpoints import (
    build_synthetic_qwen3_5_moe_checkpoint,
    build_synthetic_qwen3_moe_checkpoint,
    build_synthetic_qwen4_checkpoint,
)
from metrl.worker import Base, HFModelSpec, LoraModule, validate_kl0_base
from tinker import types

BASE = os.environ.get("METRL_GPU_BASE", "Qwen/Qwen3-0.6B")
BASE_PATH = os.environ.get("METRL_GPU_BASE_PATH")
MOE_BASE = os.environ.get("METRL_GPU_MOE_BASE", "Qwen/Qwen3-MoE-KL0-Test")
MOE_BASE_PATH = os.environ.get("METRL_GPU_MOE_BASE_PATH")
QWEN35_MOE_BASE = os.environ.get("METRL_GPU_QWEN35_MOE_BASE", "Qwen/Qwen3.5-MoE-KL0-Test")
QWEN35_MOE_BASE_PATH = os.environ.get("METRL_GPU_QWEN35_MOE_BASE_PATH")
QWEN4_BASE = os.environ.get("METRL_GPU_QWEN4_BASE", "Qwen/Qwen4-KL0-Test")
QWEN4_BASE_PATH = os.environ.get("METRL_GPU_QWEN4_BASE_PATH")
MEGATRON_VENV = Path(os.environ.get("METRL_MEGATRON_VENV", ".venv-megatron"))
SGLANG_VENV = Path(os.environ.get("METRL_SGLANG_VENV", ".venv-sglang"))
TRAINER_GPU = os.environ.get("METRL_TRAINER_GPU", "0")
SAMPLER_GPU = os.environ.get("METRL_SAMPLER_GPU", "1")
SPMD_GPUS = os.environ.get("METRL_SPMD_GPUS")
SGLANG_TRUST_REMOTE_CODE = os.environ.get("METRL_SGLANG_TRUST_REMOTE_CODE", "").strip().lower() in (
    "1",
    "true",
    "yes",
)
PACK_MAX_TOKENS = int(os.environ.get("METRL_PACK_MAX_TOKENS", "4096"))
STARTUP_TIMEOUT = float(os.environ.get("METRL_GPU_STARTUP", "300"))

PROMPT = [16, 22, 11, 220, 19, 17, 11, 220, 23, 18, 11, 220]
TARGETS = [*PROMPT[1:], 17]
WEIGHTS = [0.0] * 6 + [1.0] * (len(TARGETS) - 6)


@dataclass(frozen=True, slots=True)
class Kl0Cluster:
    url: str
    database: str
    server_env: dict[str, str]
    object_dir: Path

    def key(self, org: str) -> str:
        key = create_key(self.server_env, org)
        wait_for(
            lambda: (
                httpx.get(
                    f"{self.url}/api/v1/get_server_capabilities",
                    headers={"x-api-key": key},
                    timeout=5,
                ).status_code
                == 200
            ),
            f"the key for {org} never reached the server",
        )
        return key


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
        # Signal the entire process group unconditionally so SGLang's child
        # scheduler and detokenizer processes still exit if the parent died first.
        with suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGTERM)
        deadline = time.monotonic() + 15.0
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
                        process.wait(timeout=0.1)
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


def _kl0_unsupported_reason(base_name: str, base_path: str | None) -> str | None:
    source = base_path or base_name
    cfg_dir = Path(source)
    if cfg_dir.is_dir():
        cfg_file = cfg_dir / "config.json"
    else:
        from huggingface_hub import hf_hub_download

        cfg_file = Path(hf_hub_download(source, "config.json"))
    raw_cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
    if not isinstance(raw_cfg, dict):
        return None
    raw_text = raw_cfg.get("text_config")
    text_cfg = raw_text if isinstance(raw_text, dict) else raw_cfg
    arch = str(raw_cfg.get("model_type", ""))
    spec = HFModelSpec(
        base=Base(
            name=base_name,
            revision="probe",
            arch=arch,
            tokenizer_id=base_name,
            max_context_length=4096,
            max_lora_rank=32,
            lora_modules={"model.layers.0.self_attn.q_proj": LoraModule(1, 1, "attn")},
        ),
        path=cfg_file.parent,
        vocab_size=int(text_cfg.get("vocab_size", 1) or 1),
        hidden_size=int(text_cfg.get("hidden_size", 1) or 1),
        num_layers=int(text_cfg.get("num_hidden_layers", 1) or 1),
        tie_word_embeddings=True,
        layer_prefix="model.layers",
        config=raw_cfg,
        text_config=text_cfg,
    )
    try:
        validate_kl0_base(spec)
    except ValueError as err:
        return str(err)
    return None


def _write_worker_configs(
    directory: Path,
    *,
    base_name: str,
    base_path: str | None,
    server_grpc: int,
    trainer_grpc: int,
    trainer_system: int,
    sampler_grpc: int,
    sampler_system: int,
    object_url: str,
) -> tuple[Path, Path]:
    base_path_line = f'path = "{base_path}"\n' if base_path else ""
    trainer_cfg = directory / "worker-megatron-kl0.toml"
    trainer_cfg.write_text(
        f"""\
grpc_addr = "127.0.0.1:{trainer_grpc}"
system_addr = "127.0.0.1:{trainer_system}"
servers = ["http://127.0.0.1:{server_grpc}"]
max_engine_calls = 4

[engine]
name = "megatron"

[engine.megatron]
device = 0
kl0 = true
dtype = "bfloat16"
max_lora_rank = 32
gpu_slots = 2
unembed_lora = true
recompute_activations = true
score_chunk_size = 256
pack_max_tokens = {PACK_MAX_TOKENS}
tp_size = 1
pp_size = 1
ep_size = 1

[object]
url = "{object_url}"
endpoint = "http://127.0.0.1:9000"
access_key_id = "metrl"

[[bases]]
name = "{base_name}"
{base_path_line}roles = ["trainer"]
max_context_length = 4096
"""
    )

    sampler_cfg = directory / "worker-sglang-kl0.toml"
    sampler_cfg.write_text(
        f"""\
grpc_addr = "127.0.0.1:{sampler_grpc}"
system_addr = "127.0.0.1:{sampler_system}"
servers = ["http://127.0.0.1:{server_grpc}"]
max_engine_calls = 16
cached_adapters = 6

[engine]
name = "sglang"

[engine.sglang]
kl0 = true
dtype = "bfloat16"
max_lora_rank = 32
unembed_lora = true
tp_size = 1
dp_size = 1
max_device_loras = 4
disable_cuda_graph = false
trust_remote_code = {"true" if SGLANG_TRUST_REMOTE_CODE else "false"}
mem_fraction_static = 0.70

[object]
url = "{object_url}"
endpoint = "http://127.0.0.1:9000"
access_key_id = "metrl"

[[bases]]
name = "{base_name}"
{base_path_line}roles = ["sampler"]
max_context_length = 4096
"""
    )
    return trainer_cfg, sampler_cfg


def _datum(
    tokens: list[int] = PROMPT,
    targets: list[int] = TARGETS,
    weights: list[float] = WEIGHTS,
) -> types.Datum:
    return types.Datum(
        model_input=types.ModelInput.from_ints(tokens),
        loss_fn_inputs={
            "target_tokens": types.TensorData(data=targets, dtype="int64", shape=[len(targets)]),
            "weights": types.TensorData(data=weights, dtype="float32", shape=[len(weights)]),
        },
    )


def _assert_exact_logprobs(
    megatron_lps: Sequence[float],
    sglang_lps: Sequence[float | None],
    *,
    label: str,
) -> None:
    assert len(megatron_lps) == len(sglang_lps) > 0, (
        f"{label}: length mismatch ({len(megatron_lps)} vs {len(sglang_lps)})"
    )
    mismatches: list[tuple[int, float, float, float]] = []
    for idx, (m_raw, s_raw) in enumerate(zip(megatron_lps, sglang_lps, strict=True)):
        assert s_raw is not None, f"{label}[{idx}]: expected finite logprob, got None"
        m = float(m_raw)
        s = float(s_raw)
        assert math.isfinite(m) and math.isfinite(s), (
            f"{label}[{idx}]: non-finite logprob (megatron={m!r}, sglang={s!r})"
        )
        if m != s:
            mismatches.append((idx, m, s, abs(m - s)))
    if mismatches:
        first_idx, first_m, first_s, _ = mismatches[0]
        max_idx, max_m, max_s, max_diff = max(mismatches, key=lambda item: item[3])
        raise AssertionError(
            f"{label}: {len(mismatches)}/{len(megatron_lps)} logprobs differ "
            f"(first at idx={first_idx}: megatron={first_m!r}, sglang={first_s!r}; "
            f"max_diff={max_diff!r} at idx={max_idx}: megatron={max_m!r}, sglang={max_s!r})"
        )


async def _score_sequence_on_megatron(
    trainer: tinker.TrainingClient,
    prompt_tokens: list[int],
    gen_tokens: list[int],
) -> tuple[list[float], list[float]]:
    full_tokens = [*prompt_tokens, *gen_tokens]
    targets = [*full_tokens[1:], prompt_tokens[0]]
    fwd = await trainer.forward(
        [_datum(full_tokens, targets, [1.0] * len(full_tokens))],
        "cross_entropy",
    )
    meg_lps = [float(x) for x in fwd.loss_fn_outputs[0]["logprobs"].data]
    prompt_end = len(prompt_tokens) - 1
    return meg_lps[:prompt_end], meg_lps[prompt_end:-1]


@contextmanager
def _running_kl0_cluster(
    request: pytest.FixtureRequest,
    tmp_path_factory: pytest.TempPathFactory,
    *,
    prefix: str,
    base_name: str,
    base_path: str | None,
) -> Generator[Kl0Cluster]:
    megatron_bin = (MEGATRON_VENV / "bin" / "metrl-worker").resolve()
    sglang_bin = (SGLANG_VENV / "bin" / "metrl-worker").resolve()
    if not megatron_bin.exists() or not sglang_bin.exists():
        pytest.skip(
            f"GPU worker venvs missing ({megatron_bin}, {sglang_bin}); "
            "run scripts/install_megatron.sh and scripts/install_sglang.sh first"
        )
    sampler_gpus = [gpu.strip() for gpu in SAMPLER_GPU.split(",") if gpu.strip()]
    if len(sampler_gpus) != 1:
        pytest.skip(
            f"KL0 requires 1 sampler GPU (tp_size=1), got METRL_SAMPLER_GPU={SAMPLER_GPU!r}"
        )
    unsupported_reason = _kl0_unsupported_reason(base_name, base_path)
    if unsupported_reason is not None:
        pytest.skip(f"base {base_name!r} is outside KL0 scope: {unsupported_reason}")

    template: str = request.getfixturevalue("template")

    tmp_path = tmp_path_factory.mktemp(prefix)
    object_dir = tmp_path / "objects"
    object_dir.mkdir()
    db_name = f"metrl_kl0_{uuid.uuid4().hex[:12]}"
    (
        server_http,
        server_grpc,
        server_system,
        trainer_grpc,
        trainer_system,
        sampler_grpc,
        sampler_system,
    ) = free_ports(7)

    trainer_cfg, sampler_cfg = _write_worker_configs(
        tmp_path,
        base_name=base_name,
        base_path=base_path,
        server_grpc=server_grpc,
        trainer_grpc=trainer_grpc,
        trainer_system=trainer_system,
        sampler_grpc=sampler_grpc,
        sampler_system=sampler_system,
        object_url=object_dir.as_uri(),
    )

    server_env = os.environ | {
        "METRL_DATABASE_URL": database_url(db_name),
        "METRL_HTTP_ADDR": f"127.0.0.1:{server_http}",
        "METRL_GRPC_ADDR": f"127.0.0.1:{server_grpc}",
        "METRL_SYSTEM_ADDR": f"127.0.0.1:{server_system}",
        "METRL_OBJECT__URL": object_dir.as_uri(),
        "METRL_OBJECT__SECRET_ACCESS_KEY": "metrl-dev-secret",
    }
    trainer_env = os.environ | {
        "CUDA_VISIBLE_DEVICES": TRAINER_GPU,
        "METRL_CONFIG": str(trainer_cfg),
        "METRL_OBJECT__SECRET_ACCESS_KEY": "metrl-dev-secret",
    }
    sampler_env = os.environ | {
        "CUDA_VISIBLE_DEVICES": sampler_gpus[0],
        "METRL_CONFIG": str(sampler_cfg),
        "METRL_OBJECT__SECRET_ACCESS_KEY": "metrl-dev-secret",
    }

    psql("clone_database", ADMIN_DATABASE, name=db_name, template=template)
    with ExitStack() as stack:
        stack.callback(psql, "drop_database", ADMIN_DATABASE, name=db_name)
        stack.callback(psql, "terminate_walsender", db_name)

        probe = create_key(server_env, "probe")
        server_log = tmp_path / "server.log"
        trainer_log = tmp_path / "trainer.log"
        sampler_log = tmp_path / "sampler.log"

        processes: list[tuple[subprocess.Popen[bytes], Path]] = [
            (
                spawn(stack, [SERVER], server_env, stack.enter_context(server_log.open("wb"))),
                server_log,
            ),
            (
                _spawn_group(
                    stack,
                    [megatron_bin],
                    trainer_env,
                    stack.enter_context(trainer_log.open("wb")),
                ),
                trainer_log,
            ),
            (
                _spawn_group(
                    stack,
                    [sglang_bin],
                    sampler_env,
                    stack.enter_context(sampler_log.open("wb")),
                ),
                sampler_log,
            ),
        ]

        url = f"http://127.0.0.1:{server_http}"

        def both_ready() -> bool:
            for proc, log in processes:
                assert proc.poll() is None, f"{log.name} exited:\n{log.read_text()}"
            try:
                caps = httpx.get(
                    f"{url}/api/v1/get_server_capabilities",
                    headers={"x-api-key": probe},
                    timeout=5,
                )
                t_health = httpx.get(f"http://127.0.0.1:{trainer_system}/ready", timeout=2)
                s_health = httpx.get(f"http://127.0.0.1:{sampler_system}/ready", timeout=2)
            except httpx.TransportError:
                return False
            if any(resp.status_code != 200 for resp in (caps, t_health, s_health)):
                return False
            return any(
                m["model_name"] == base_name and m["trainable"] and m["sampleable"]
                for m in caps.json()["supported_models"]
            )

        wait_for(
            both_ready,
            f"KL0 Megatron trainer and SGLang sampler did not both register for {base_name}",
            STARTUP_TIMEOUT,
        )
        yield Kl0Cluster(
            url=url,
            database=db_name,
            server_env=server_env,
            object_dir=object_dir,
        )


@pytest.fixture
def kl0_cluster(
    request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory
) -> Iterator[Kl0Cluster]:
    with _running_kl0_cluster(
        request,
        tmp_path_factory,
        prefix="metrl-gpu-kl0",
        base_name=BASE,
        base_path=BASE_PATH,
    ) as cluster:
        yield cluster


@pytest.fixture
def kl0_moe_cluster(
    request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory
) -> Iterator[Kl0Cluster]:
    megatron_bin = (MEGATRON_VENV / "bin" / "metrl-worker").resolve()
    sglang_bin = (SGLANG_VENV / "bin" / "metrl-worker").resolve()
    if not megatron_bin.exists() or not sglang_bin.exists():
        pytest.skip(
            f"GPU worker venvs missing ({megatron_bin}, {sglang_bin}); "
            "run scripts/install_megatron.sh and scripts/install_sglang.sh first"
        )
    moe_path = MOE_BASE_PATH
    if moe_path is None:
        ckpt_dir = tmp_path_factory.mktemp("metrl-gpu-kl0-moe-ckpt")
        moe_path = str(
            build_synthetic_qwen3_moe_checkpoint(
                ckpt_dir, tokenizer_base=BASE, tokenizer_path=BASE_PATH
            )
        )
    with _running_kl0_cluster(
        request,
        tmp_path_factory,
        prefix="metrl-gpu-kl0-moe",
        base_name=MOE_BASE,
        base_path=moe_path,
    ) as cluster:
        yield cluster


@pytest.fixture
def kl0_qwen35_moe_cluster(
    request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory
) -> Iterator[Kl0Cluster]:
    megatron_bin = (MEGATRON_VENV / "bin" / "metrl-worker").resolve()
    sglang_bin = (SGLANG_VENV / "bin" / "metrl-worker").resolve()
    if not megatron_bin.exists() or not sglang_bin.exists():
        pytest.skip(
            f"GPU worker venvs missing ({megatron_bin}, {sglang_bin}); "
            "run scripts/install_megatron.sh and scripts/install_sglang.sh first"
        )
    q35_path = QWEN35_MOE_BASE_PATH
    if q35_path is None:
        ckpt_dir = tmp_path_factory.mktemp("metrl-gpu-kl0-q35-moe-ckpt")
        q35_path = str(
            build_synthetic_qwen3_5_moe_checkpoint(
                ckpt_dir, tokenizer_base=BASE, tokenizer_path=BASE_PATH
            )
        )
    with _running_kl0_cluster(
        request,
        tmp_path_factory,
        prefix="metrl-gpu-kl0-q35-moe",
        base_name=QWEN35_MOE_BASE,
        base_path=q35_path,
    ) as cluster:
        yield cluster


@pytest.fixture
def kl0_qwen4_cluster(
    request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory
) -> Iterator[Kl0Cluster]:
    megatron_bin = (MEGATRON_VENV / "bin" / "metrl-worker").resolve()
    sglang_bin = (SGLANG_VENV / "bin" / "metrl-worker").resolve()
    if not megatron_bin.exists() or not sglang_bin.exists():
        pytest.skip(
            f"GPU worker venvs missing ({megatron_bin}, {sglang_bin}); "
            "run scripts/install_megatron.sh and scripts/install_sglang.sh first"
        )
    q4_path = QWEN4_BASE_PATH
    if q4_path is None:
        ckpt_dir = tmp_path_factory.mktemp("metrl-gpu-kl0-qwen4-ckpt")
        q4_path = str(
            build_synthetic_qwen4_checkpoint(
                ckpt_dir, tokenizer_base=BASE, tokenizer_path=BASE_PATH
            )
        )
    with _running_kl0_cluster(
        request,
        tmp_path_factory,
        prefix="metrl-gpu-kl0-qwen4",
        base_name=QWEN4_BASE,
        base_path=q4_path,
    ) as cluster:
        yield cluster


def _detect_cuda_gpus() -> list[str]:
    override = SPMD_GPUS or os.environ.get("CUDA_VISIBLE_DEVICES")
    if override:
        return [tok.strip() for tok in override.split(",") if tok.strip()]
    proc = subprocess.run(
        ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return []
    return [line.strip() for line in proc.stdout.splitlines() if line.strip()]


@pytest.fixture
def kl0_spmd_cluster(
    request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory
) -> Iterator[Kl0Cluster]:
    torchrun_bin = (MEGATRON_VENV / "bin" / "torchrun").resolve()
    sglang_bin = (SGLANG_VENV / "bin" / "metrl-worker").resolve()
    if not torchrun_bin.exists() or not sglang_bin.exists():
        pytest.skip(
            f"GPU worker venvs missing ({torchrun_bin}, {sglang_bin}); "
            "run scripts/install_megatron.sh and scripts/install_sglang.sh first"
        )
    gpus = _detect_cuda_gpus()
    if len(gpus) < 3:
        pytest.skip(f"KL0 SPMD DP test requires >= 3 GPUs (2 trainer + 1 sampler), found {gpus}")
    unsupported_reason = _kl0_unsupported_reason(BASE, BASE_PATH)
    if unsupported_reason is not None:
        pytest.skip(f"base {BASE!r} is outside KL0 scope: {unsupported_reason}")

    template: str = request.getfixturevalue("template")
    tmp_path = tmp_path_factory.mktemp("metrl-gpu-kl0-spmd")
    object_dir = tmp_path / "objects"
    object_dir.mkdir()
    db_name = f"metrl_kl0_spmd_{uuid.uuid4().hex[:12]}"
    (
        server_http,
        server_grpc,
        server_system,
        trainer_grpc,
        trainer_system,
        sampler_grpc,
        sampler_system,
        rdzv_port,
    ) = free_ports(8)

    trainer_cfg, sampler_cfg = _write_worker_configs(
        tmp_path,
        base_name=BASE,
        base_path=BASE_PATH,
        server_grpc=server_grpc,
        trainer_grpc=trainer_grpc,
        trainer_system=trainer_system,
        sampler_grpc=sampler_grpc,
        sampler_system=sampler_system,
        object_url=object_dir.as_uri(),
    )

    server_env = os.environ | {
        "METRL_DATABASE_URL": database_url(db_name),
        "METRL_HTTP_ADDR": f"127.0.0.1:{server_http}",
        "METRL_GRPC_ADDR": f"127.0.0.1:{server_grpc}",
        "METRL_SYSTEM_ADDR": f"127.0.0.1:{server_system}",
        "METRL_OBJECT__URL": object_dir.as_uri(),
        "METRL_OBJECT__SECRET_ACCESS_KEY": "metrl-dev-secret",
    }
    trainer_env = os.environ | {
        "CUDA_VISIBLE_DEVICES": f"{gpus[0]},{gpus[1]}",
        "METRL_CONFIG": str(trainer_cfg),
        "METRL_OBJECT__SECRET_ACCESS_KEY": "metrl-dev-secret",
    }
    sampler_env = os.environ | {
        "CUDA_VISIBLE_DEVICES": gpus[2],
        "METRL_CONFIG": str(sampler_cfg),
        "METRL_OBJECT__SECRET_ACCESS_KEY": "metrl-dev-secret",
    }

    psql("clone_database", ADMIN_DATABASE, name=db_name, template=template)
    with ExitStack() as stack:
        stack.callback(psql, "drop_database", ADMIN_DATABASE, name=db_name)
        stack.callback(psql, "terminate_walsender", db_name)

        probe = create_key(server_env, "probe")
        server_log = tmp_path / "server.log"
        trainer_log = tmp_path / "trainer-spmd.log"
        sampler_log = tmp_path / "sampler.log"

        processes: list[tuple[subprocess.Popen[bytes], Path]] = [
            (
                spawn(stack, [SERVER], server_env, stack.enter_context(server_log.open("wb"))),
                server_log,
            ),
            (
                _spawn_group(
                    stack,
                    [
                        torchrun_bin,
                        "--standalone",
                        f"--master_port={rdzv_port}",
                        "--nproc_per_node=2",
                        "-m",
                        "metrl.worker",
                    ],
                    trainer_env,
                    stack.enter_context(trainer_log.open("wb")),
                ),
                trainer_log,
            ),
            (
                _spawn_group(
                    stack,
                    [sglang_bin],
                    sampler_env,
                    stack.enter_context(sampler_log.open("wb")),
                ),
                sampler_log,
            ),
        ]

        url = f"http://127.0.0.1:{server_http}"

        def both_ready() -> bool:
            for proc, log in processes:
                assert proc.poll() is None, f"{log.name} exited:\n{log.read_text()}"
            try:
                caps = httpx.get(
                    f"{url}/api/v1/get_server_capabilities",
                    headers={"x-api-key": probe},
                    timeout=5,
                )
                t_health = httpx.get(f"http://127.0.0.1:{trainer_system}/ready", timeout=2)
                s_health = httpx.get(f"http://127.0.0.1:{sampler_system}/ready", timeout=2)
            except httpx.TransportError:
                return False
            if any(resp.status_code != 200 for resp in (caps, t_health, s_health)):
                return False
            return any(
                m["model_name"] == BASE and m["trainable"] and m["sampleable"]
                for m in caps.json()["supported_models"]
            )

        wait_for(
            both_ready,
            f"KL0 2-GPU SPMD Megatron trainer and SGLang sampler did not both register for {BASE}",
            STARTUP_TIMEOUT,
        )
        yield Kl0Cluster(
            url=url,
            database=db_name,
            server_env=server_env,
            object_dir=object_dir,
        )


def _run_kl0_parity_suite(
    cluster: Kl0Cluster,
    *,
    org: str,
    base_model: str,
    variant_specs: Sequence[tuple[str, int, int, bool, bool, bool]],
    min_shift: float = 0.05,
    long_eos_positions: Sequence[int] = (),
    eos_token_id: int = 151645,
) -> None:
    client = tinker.ServiceClient(base_url=cluster.url, api_key=cluster.key(org))
    prompt = types.ModelInput.from_ints(PROMPT)
    adam = types.AdamParams(learning_rate=5e-4, beta1=0.9, beta2=0.999, grad_clip_norm=1.0)

    async def run() -> None:
        base_sampler = await client.create_sampling_client(base_model=base_model)
        base_trainer = await client.create_lora_training_client(
            base_model=base_model, rank=16, seed=42
        )

        base_sglang_lps = await base_sampler.compute_logprobs(prompt)
        assert base_sglang_lps[0] is None
        base_fwd = await base_trainer.forward([_datum()], "cross_entropy")
        base_megatron_lps = base_fwd.loss_fn_outputs[0]["logprobs"].data
        _assert_exact_logprobs(base_megatron_lps[:-1], base_sglang_lps[1:], label="base prompt")

        base_sample = await base_sampler.sample(
            prompt,
            2,
            types.SamplingParams(
                max_tokens=32, temperature=1.0, top_p=1.0, top_k=-1, seed=123, stop=[]
            ),
        )
        assert len(base_sample.sequences) == 2
        for seq_idx, seq in enumerate(base_sample.sequences):
            assert len(seq.tokens) == 32, f"base sample[{seq_idx}] stopped early: {len(seq.tokens)}"
            assert seq.logprobs is not None
            _, meg_gen_lps = await _score_sequence_on_megatron(base_trainer, PROMPT, seq.tokens)
            _assert_exact_logprobs(meg_gen_lps, seq.logprobs, label=f"base decode[{seq_idx}]")

        trainer_r16 = await client.create_lora_training_client(
            base_model=base_model, rank=16, seed=42
        )
        loss_before = (await trainer_r16.forward([_datum()], "cross_entropy")).metrics["loss:sum"]
        for _ in range(3):
            await trainer_r16.forward_backward([_datum()], "cross_entropy")
            await trainer_r16.optim_step(adam)
        trained_fwd = await trainer_r16.forward([_datum()], "cross_entropy")
        assert trained_fwd.metrics["loss:sum"] < loss_before, "AdamW steps must reduce loss"

        saved_r16 = await trainer_r16.save_weights_for_sampler("kl0-r16")
        sampler_r16 = await client.create_sampling_client(model_path=saved_r16.path)
        trained_sglang_lps = await sampler_r16.compute_logprobs(prompt)
        assert trained_sglang_lps[0] is None
        trained_megatron_lps = trained_fwd.loss_fn_outputs[0]["logprobs"].data
        _assert_exact_logprobs(
            trained_megatron_lps[:-1],
            trained_sglang_lps[1:],
            label="r16 trained prompt",
        )
        shift_from_base = [
            abs(float(t) - float(b))
            for t, b in zip(trained_sglang_lps[1:], base_sglang_lps[1:], strict=True)
            if t is not None and b is not None
        ]
        assert len(shift_from_base) == len(PROMPT) - 1
        assert max(shift_from_base) > min_shift, (
            "trained adapter must visibly shift SGLang logprobs"
        )

        r16_sample = await sampler_r16.sample(
            prompt,
            2,
            types.SamplingParams(
                max_tokens=32, temperature=1.0, top_p=1.0, top_k=-1, seed=456, stop=[]
            ),
        )
        assert len(r16_sample.sequences) == 2
        for seq_idx, seq in enumerate(r16_sample.sequences):
            assert len(seq.tokens) == 32, f"r16 sample[{seq_idx}] stopped early: {len(seq.tokens)}"
            assert seq.logprobs is not None
            _, meg_gen_lps = await _score_sequence_on_megatron(trainer_r16, PROMPT, seq.tokens)
            _assert_exact_logprobs(meg_gen_lps, seq.logprobs, label=f"r16 decode[{seq_idx}]")

        top2_targets = [[tok, (tok + 1) % 1000] for tok in TARGETS]
        top2_weights = [[0.7, 0.3] if w > 0 else [0.0, 0.0] for w in WEIGHTS]
        datum_2d = types.Datum(
            model_input=prompt,
            loss_fn_inputs={
                "target_tokens": types.TensorData(
                    data=[v for row in top2_targets for v in row],
                    dtype="int64",
                    shape=[len(TARGETS), 2],
                ),
                "weights": types.TensorData(
                    data=[v for row in top2_weights for v in row],
                    dtype="float32",
                    shape=[len(TARGETS), 2],
                ),
            },
        )
        fwd_2d = await trainer_r16.forward([datum_2d], "cross_entropy")
        assert fwd_2d.loss_fn_outputs[0]["logprobs"].shape == [len(TARGETS), 2]
        meg_2d_lps = fwd_2d.loss_fn_outputs[0]["logprobs"].data
        _assert_exact_logprobs(
            meg_2d_lps[0::2],
            trained_megatron_lps,
            label="r16 2D CE col0 vs 1D forward",
        )

        target_prompt = types.TensorData(
            data=[v for row in top2_targets[:-1] for v in row],
            dtype="int64",
            shape=[len(PROMPT) - 1, 2],
        )
        target_resp = await sampler_r16.sample(
            prompt,
            1,
            types.SamplingParams(
                max_tokens=1, temperature=1.0, top_p=1.0, top_k=-1, seed=789, stop=[]
            ),
            target_prompt_logprobs=target_prompt,
        )
        assert target_resp.target_prompt_logprobs is not None
        assert target_resp.target_prompt_logprobs.shape == [len(PROMPT) - 1, 2]
        _assert_exact_logprobs(
            meg_2d_lps[: 2 * (len(PROMPT) - 1)],
            target_resp.target_prompt_logprobs.data,
            label="r16 2D CE vs SGLang target_prompt_logprobs",
        )

        restored_r16 = await client.create_training_client_from_state(saved_r16.path)
        restored_fwd = await restored_r16.forward([_datum()], "cross_entropy")
        _assert_exact_logprobs(
            restored_fwd.loss_fn_outputs[0]["logprobs"].data,
            trained_megatron_lps,
            label="r16 create_training_client_from_state roundtrip",
        )
        assert restored_fwd.metrics["loss:sum"] == trained_fwd.metrics["loss:sum"]

        variant_pairs: list[tuple[str, tinker.TrainingClient, tinker.SamplingClient]] = []
        for name, rank, seed, train_attn, train_mlp, train_unembed in variant_specs:
            tr = await client.create_lora_training_client(
                base_model=base_model,
                rank=rank,
                seed=seed,
                train_attn=train_attn,
                train_mlp=train_mlp,
                train_unembed=train_unembed,
            )
            before = (await tr.forward([_datum()], "cross_entropy")).metrics["loss:sum"]
            for _ in range(2):
                await tr.forward_backward([_datum()], "cross_entropy")
                await tr.optim_step(adam)
            after_fwd = await tr.forward([_datum()], "cross_entropy")
            assert after_fwd.metrics["loss:sum"] < before, f"{name} did not reduce loss"

            saved = await tr.save_weights_for_sampler(name)
            sc = await client.create_sampling_client(model_path=saved.path)
            sgl_lps = await sc.compute_logprobs(prompt)
            assert sgl_lps[0] is None
            meg_lps = after_fwd.loss_fn_outputs[0]["logprobs"].data
            _assert_exact_logprobs(meg_lps[:-1], sgl_lps[1:], label=f"{name} prompt")

            sample_resp = await sc.sample(
                prompt,
                1,
                types.SamplingParams(
                    max_tokens=16,
                    temperature=1.0,
                    top_p=1.0,
                    top_k=-1,
                    seed=seed + 100,
                    stop=[],
                ),
            )
            assert len(sample_resp.sequences) == 1
            seq = sample_resp.sequences[0]
            assert len(seq.tokens) == 16, f"{name} decode stopped early: {len(seq.tokens)}"
            assert seq.logprobs is not None
            _, meg_gen_lps = await _score_sequence_on_megatron(tr, PROMPT, seq.tokens)
            _assert_exact_logprobs(meg_gen_lps, seq.logprobs, label=f"{name} decode")
            variant_pairs.append((name, tr, sc))

        partial_prefix_tokens = [*PROMPT, *reversed(PROMPT)]
        partial_prefix_prompt = types.ModelInput.from_ints(partial_prefix_tokens)
        mixed_clients: list[tuple[str, tinker.TrainingClient, tinker.SamplingClient]] = [
            ("base", base_trainer, base_sampler),
            ("kl0-r16", trainer_r16, sampler_r16),
            *variant_pairs,
        ]
        conc_responses = await asyncio.gather(
            *(
                sc.sample(
                    partial_prefix_prompt,
                    1,
                    types.SamplingParams(
                        max_tokens=16,
                        temperature=1.0,
                        top_p=1.0,
                        top_k=-1,
                        seed=1000 + idx,
                        stop=[],
                    ),
                    include_prompt_logprobs=True,
                )
                for idx, (_, _, sc) in enumerate(mixed_clients)
            )
        )
        for (name, tr, _), resp in zip(mixed_clients, conc_responses, strict=True):
            assert resp.prompt_logprobs is not None
            assert resp.prompt_logprobs[0] is None
            assert len(resp.sequences) == 1
            seq = resp.sequences[0]
            assert len(seq.tokens) == 16, f"concurrent {name} stopped early: {len(seq.tokens)}"
            assert seq.logprobs is not None
            meg_prompt_lps, meg_gen_lps = await _score_sequence_on_megatron(
                tr, partial_prefix_tokens, seq.tokens
            )
            _assert_exact_logprobs(
                meg_prompt_lps,
                resp.prompt_logprobs[1:],
                label=f"concurrent {name} prompt",
            )
            _assert_exact_logprobs(
                meg_gen_lps,
                seq.logprobs,
                label=f"concurrent {name} decode",
            )

        if PACK_MAX_TOKENS > 0:
            pack_lens = (300, 20, 280)
            pack_seqs = [(PROMPT * ((n // len(PROMPT)) + 1))[:n] for n in pack_lens]
            short_targets = [*pack_seqs[1][1:], 17]
            mixed_datums = [
                _datum(pack_seqs[0], [*pack_seqs[0][1:], 17], [0.0] * 10 + [1.0] * 290),
                types.Datum(
                    model_input=types.ModelInput.from_ints(pack_seqs[1]),
                    loss_fn_inputs={
                        "target_tokens": types.TensorData(
                            data=[v for tok in short_targets for v in (tok, (tok + 1) % 1000)],
                            dtype="int64",
                            shape=[20, 2],
                        ),
                        "weights": types.TensorData(
                            data=[0.7, 0.3] * 20,
                            dtype="float32",
                            shape=[20, 2],
                        ),
                    },
                ),
                _datum(pack_seqs[2], [*pack_seqs[2][1:], 19], [0.0] * 260 + [1.0] * 20),
            ]
            unpacked_refs = [await trainer_r16.forward([d], "cross_entropy") for d in mixed_datums]
            packed_out = await trainer_r16.forward(mixed_datums, "cross_entropy")
            assert [o["logprobs"].shape for o in packed_out.loss_fn_outputs] == [
                [300],
                [20, 2],
                [280],
            ]
            for idx, (out_p, ref) in enumerate(
                zip(packed_out.loss_fn_outputs, unpacked_refs, strict=True)
            ):
                _assert_exact_logprobs(
                    out_p["logprobs"].data,
                    ref.loss_fn_outputs[0]["logprobs"].data,
                    label=f"thd pack[{idx}] vs unpacked forward",
                )

        long_tokens = (PROMPT * 185)[:2200]
        for eos_pos in long_eos_positions:
            long_tokens[eos_pos] = eos_token_id
        long_targets = [*long_tokens[1:], PROMPT[0]]
        long_weights = [0.0] * 10 + [1.0] * 20 + [0.0] * 2150 + [1.0] * 20
        long_prompt = types.ModelInput.from_ints(long_tokens)

        long_meg_fwd = await trainer_r16.forward(
            [_datum(long_tokens, long_targets, long_weights)],
            "cross_entropy",
        )
        long_meg_lps = long_meg_fwd.loss_fn_outputs[0]["logprobs"].data
        long_sgl_lps = await sampler_r16.compute_logprobs(long_prompt)
        assert long_sgl_lps[0] is None
        _assert_exact_logprobs(
            long_meg_lps[:-1],
            long_sgl_lps[1:],
            label="r16 long-context (2200) prompt",
        )

        # Exercise >64-token RadixCache prefix reuse across GDN/PLE/QSA states:
        # `len(radix_cont_tokens) = 257 + len(PROMPT)` with `prompt_logprobs_last_n=len(PROMPT)`
        # sets SGLang `logprob_start_len = 256` (aligned to 64-token GDN and 4-token QSA blocks).
        radix_prefix_len = 257
        radix_cont_tokens = [*long_tokens[:radix_prefix_len], *reversed(PROMPT)]
        radix_cont_targets = [*radix_cont_tokens[1:], PROMPT[0]]
        radix_cont_weights = [0.0] * radix_prefix_len + [1.0] * len(PROMPT)
        radix_meg_fwd = await trainer_r16.forward(
            [_datum(radix_cont_tokens, radix_cont_targets, radix_cont_weights)],
            "cross_entropy",
        )
        radix_sgl_lps = await sampler_r16.compute_logprobs(
            types.ModelInput.from_ints(radix_cont_tokens),
            prompt_logprobs_last_n=len(PROMPT),
        )
        assert all(lp is None for lp in radix_sgl_lps[:radix_prefix_len]), (
            "RadixCache prefix tokens before prompt_logprobs_last_n must return None"
        )
        _assert_exact_logprobs(
            radix_meg_fwd.loss_fn_outputs[0]["logprobs"].data[radix_prefix_len - 1 : -1],
            radix_sgl_lps[radix_prefix_len:],
            label="r16 RadixCache 256-prefix continuation",
        )

        long_sample = await sampler_r16.sample(
            long_prompt,
            1,
            types.SamplingParams(
                max_tokens=8, temperature=1.0, top_p=1.0, top_k=-1, seed=2025, stop=[]
            ),
        )
        assert len(long_sample.sequences) == 1
        long_seq = long_sample.sequences[0]
        assert len(long_seq.tokens) == 8, (
            f"long-context decode stopped early: {len(long_seq.tokens)}"
        )
        assert long_seq.logprobs is not None
        _, long_meg_gen_lps = await _score_sequence_on_megatron(
            trainer_r16, long_tokens, long_seq.tokens
        )
        _assert_exact_logprobs(
            long_meg_gen_lps,
            long_seq.logprobs,
            label="r16 long-context (2200) decode",
        )

    with client:
        asyncio.run(run())


def test_gpu_kl0_bitwise_parity_across_base_lora_decode_packing_and_long_context(
    kl0_cluster: Kl0Cluster,
) -> None:
    _run_kl0_parity_suite(
        kl0_cluster,
        org="kl0-e2e",
        base_model=BASE,
        variant_specs=(
            ("kl0-r32-full", 32, 70, True, True, True),
            ("kl0-r7", 7, 71, True, True, True),
            ("kl0-r8-no-unembed", 8, 72, True, True, False),
            ("kl0-r8-unembed-only", 8, 73, False, False, True),
        ),
    )


def test_gpu_kl0_moe_bitwise_parity_across_base_lora_decode_packing_and_long_context(
    kl0_moe_cluster: Kl0Cluster,
) -> None:
    _run_kl0_parity_suite(
        kl0_moe_cluster,
        org="kl0-moe-e2e",
        base_model=MOE_BASE,
        variant_specs=(
            ("kl0-moe-r7", 7, 81, True, True, True),
            ("kl0-moe-only", 8, 82, False, True, False),
            ("kl0-moe-no-mlp", 8, 83, True, False, True),
            ("kl0-moe-unembed-only", 8, 84, False, False, True),
        ),
        min_shift=1e-4,
    )


def test_gpu_kl0_qwen35_moe_bitwise_parity_across_base_lora_decode_packing_and_long_context(
    kl0_qwen35_moe_cluster: Kl0Cluster,
) -> None:
    _run_kl0_parity_suite(
        kl0_qwen35_moe_cluster,
        org="kl0-q35-moe-e2e",
        base_model=QWEN35_MOE_BASE,
        variant_specs=(
            ("kl0-q35-r7", 7, 91, True, True, True),
            ("kl0-q35-attn-gdn-only", 8, 92, True, False, False),
            ("kl0-q35-mlp-only", 8, 93, False, True, False),
            ("kl0-q35-unembed-only", 8, 94, False, False, True),
        ),
        min_shift=1e-4,
    )


def test_gpu_kl0_qwen4_bitwise_parity_across_base_lora_decode_packing_and_long_context(
    kl0_qwen4_cluster: Kl0Cluster,
) -> None:
    _run_kl0_parity_suite(
        kl0_qwen4_cluster,
        org="kl0-qwen4-e2e",
        base_model=QWEN4_BASE,
        variant_specs=(
            ("kl0-q4-r7", 7, 101, True, True, True),
            ("kl0-q4-attn-gdn-only", 8, 102, True, False, False),
            ("kl0-q4-mlp-only", 8, 103, False, True, False),
            ("kl0-q4-unembed-only", 8, 104, False, False, True),
        ),
        min_shift=1e-4,
        long_eos_positions=(17, 1050),
    )


def test_gpu_kl0_spmd_dp_bitwise_parity(kl0_spmd_cluster: Kl0Cluster) -> None:
    _run_kl0_parity_suite(
        kl0_spmd_cluster,
        org="kl0-spmd-dp-e2e",
        base_model=BASE,
        variant_specs=(
            ("kl0-spmd-r7", 7, 111, True, True, True),
            ("kl0-spmd-no-unembed", 8, 112, True, True, False),
        ),
    )

    client = tinker.ServiceClient(
        base_url=kl0_spmd_cluster.url,
        api_key=kl0_spmd_cluster.key("kl0-spmd-dp-wave"),
    )
    adam = types.AdamParams(learning_rate=5e-4, beta1=0.9, beta2=0.999, grad_clip_norm=1.0)

    async def run_multi_datum_dp() -> None:
        tr = await client.create_lora_training_client(base_model=BASE, rank=16, seed=113)
        batch = [
            _datum(
                (PROMPT * 3)[: 16 + i * 4],
                [*(PROMPT * 3)[1 : 16 + i * 4], 17],
                [0.0] * 4 + [1.0] * (12 + i * 4),
            )
            for i in range(4)
        ]
        before = (await tr.forward(batch, "cross_entropy")).metrics["loss:sum"]
        for _ in range(2):
            await tr.forward_backward(batch, "cross_entropy")
            await tr.optim_step(adam)
        after = await tr.forward(batch, "cross_entropy")
        assert after.metrics["loss:sum"] < before, "multi-datum SPMD DP steps must reduce loss"

        saved = await tr.save_weights_for_sampler("kl0-spmd-dp4")
        sc = await client.create_sampling_client(model_path=saved.path)
        for idx, datum in enumerate(batch):
            toks = datum.model_input.to_ints()
            sgl_lps = await sc.compute_logprobs(datum.model_input)
            assert sgl_lps[0] is None
            _assert_exact_logprobs(
                after.loss_fn_outputs[idx]["logprobs"].data[:-1],
                sgl_lps[1:],
                label=f"spmd dp4 prompt[{idx}]",
            )
            sample = await sc.sample(
                datum.model_input,
                1,
                types.SamplingParams(
                    max_tokens=16, temperature=1.0, top_p=1.0, top_k=-1, seed=1100 + idx, stop=[]
                ),
            )
            seq = sample.sequences[0]
            assert len(seq.tokens) == 16
            assert seq.logprobs is not None
            _, meg_gen_lps = await _score_sequence_on_megatron(tr, toks, seq.tokens)
            _assert_exact_logprobs(meg_gen_lps, seq.logprobs, label=f"spmd dp4 decode[{idx}]")

    with client:
        asyncio.run(run_multi_datum_dp())
