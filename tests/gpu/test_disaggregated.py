"""Disaggregated GPU end-to-end tests: real `metrl-server` + Megatron trainer
worker (GPU 0) + SGLang sampler worker (GPU 1) driven through the Tinker SDK.

Run on a Linux host with at least 2 CUDA GPUs and prebuilt `.venv-megatron` /
`.venv-sglang` environments (created by `scripts/install_megatron.sh` and
`scripts/install_sglang.sh`):

    just test-gpu
"""

import asyncio
import json
import math
import os
import signal
import subprocess
import time
import uuid
from collections.abc import Iterator, Sequence
from contextlib import ExitStack, suppress
from dataclasses import dataclass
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
SGLANG_VENV = Path(os.environ.get("METRL_SGLANG_VENV", ".venv-sglang"))
TRAINER_GPU = os.environ.get("METRL_TRAINER_GPU", "0")
SAMPLER_GPU = os.environ.get("METRL_SAMPLER_GPU", "1")
LORA_BACKEND = os.environ.get("METRL_SGLANG_LORA_BACKEND", "csgmv")
MOE_RUNNER_BACKEND = os.environ.get("METRL_SGLANG_MOE_RUNNER_BACKEND")
TRUST_REMOTE_CODE = os.environ.get("METRL_SGLANG_TRUST_REMOTE_CODE", "").lower() in (
    "1",
    "true",
    "yes",
)
PACK_MAX_TOKENS = int(os.environ.get("METRL_PACK_MAX_TOKENS", "4096"))
STARTUP_TIMEOUT = float(os.environ.get("METRL_GPU_STARTUP", "300"))

# Single-byte ASCII digit and punctuation tokens ("17, 42, 83, "), identical
# across Qwen3, Qwen3.8, and Qwen4 tokenizers so no model sees OOD BPE fragments.
PROMPT = [16, 22, 11, 220, 19, 17, 11, 220, 23, 18, 11, 220]
TARGETS = [*PROMPT[1:], 17]
WEIGHTS = [0.0] * 6 + [1.0] * (len(TARGETS) - 6)


@dataclass(frozen=True, slots=True)
class GpuCluster:
    url: str
    database: str
    server_env: dict[str, str]
    trainer_metrics_url: str
    sampler_metrics_url: str
    object_dir: Path
    is_moe: bool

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

    def metrics(self, url: str) -> dict[str, float]:
        samples: dict[str, float] = {}
        response = httpx.get(url, timeout=5)
        response.raise_for_status()
        for line in response.text.splitlines():
            if line and not line.startswith("#"):
                series, value = line.rsplit(" ", 1)
                samples[series] = float(value)
        return samples


def _spawn_group(
    stack: ExitStack, command: Sequence[str | Path], env: dict[str, str], log: BinaryIO
) -> subprocess.Popen[bytes]:
    """Starts a GPU worker in its own process group so teardown stops SGLang's
    child scheduler/detokenizer processes even on forced SIGKILL."""
    process = subprocess.Popen(
        command,
        env=env,
        stdout=log,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )

    def stop() -> None:
        # Signal the entire process group unconditionally so SGLang's child
        # scheduler/detokenizer processes still exit if the parent died first.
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


def _write_worker_configs(
    directory: Path,
    *,
    server_grpc: int,
    trainer_grpc: int,
    trainer_system: int,
    sampler_grpc: int,
    sampler_system: int,
    object_url: str,
) -> tuple[Path, Path]:
    base_path_line = f'path = "{BASE_PATH}"\n' if BASE_PATH else ""
    moe_runner_line = f'moe_runner_backend = "{MOE_RUNNER_BACKEND}"\n' if MOE_RUNNER_BACKEND else ""
    trust_remote_line = "trust_remote_code = true\n" if TRUST_REMOTE_CODE else ""
    trainer_cfg = directory / "worker-megatron.toml"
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
name = "{BASE}"
{base_path_line}roles = ["trainer"]
max_context_length = 4096
"""
    )

    sampler_tp = len([gpu for gpu in SAMPLER_GPU.split(",") if gpu.strip()])
    if sampler_tp < 1:
        raise ValueError("METRL_SAMPLER_GPU must list at least one GPU index")
    sampler_cfg = directory / "worker-sglang.toml"
    sampler_cfg.write_text(
        f"""\
grpc_addr = "127.0.0.1:{sampler_grpc}"
system_addr = "127.0.0.1:{sampler_system}"
servers = ["http://127.0.0.1:{server_grpc}"]
max_engine_calls = 16
cached_adapters = 2

[engine]
name = "sglang"

[engine.sglang]
dtype = "bfloat16"
max_lora_rank = 32
unembed_lora = true
tp_size = {sampler_tp}
dp_size = 1
max_device_loras = 4
lora_backend = "{LORA_BACKEND}"
{moe_runner_line}{trust_remote_line}mem_fraction_static = 0.70

[object]
url = "{object_url}"
endpoint = "http://127.0.0.1:9000"
access_key_id = "metrl"

[[bases]]
name = "{BASE}"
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


def _rl_datum(
    old_logprobs: list[float],
    advantages: list[float],
    *,
    tokens: list[int] = PROMPT,
    targets: list[int] = TARGETS,
    ratio_mask: list[float] | None = None,
) -> types.Datum:
    inputs: dict[str, types.TensorData] = {
        "target_tokens": types.TensorData(data=targets, dtype="int64", shape=[len(targets)]),
        "logprobs": types.TensorData(data=old_logprobs, dtype="float32", shape=[len(old_logprobs)]),
        "advantages": types.TensorData(data=advantages, dtype="float32", shape=[len(advantages)]),
    }
    if ratio_mask is not None:
        inputs["sequence_ratio_mask"] = types.TensorData(
            data=ratio_mask, dtype="float32", shape=[len(ratio_mask)]
        )
    return types.Datum(model_input=types.ModelInput.from_ints(tokens), loss_fn_inputs=inputs)


def _logprob_diffs(
    megatron_lps: Sequence[float], sglang_lps: Sequence[float | None]
) -> list[float]:
    assert len(megatron_lps) == len(sglang_lps)
    diffs: list[float] = []
    for m, s in zip(megatron_lps, sglang_lps, strict=True):
        assert s is not None, "scored prompt logprob must not be None"
        diffs.append(abs(float(m) - float(s)))
    return diffs


def _assert_parity(
    diffs: list[float],
    *,
    is_moe: bool,
    label: str,
    dense_max: float,
    dense_mean: float,
    moe_max: float,
    moe_non_outlier_max: float,
    moe_mean: float,
) -> None:
    """Checks Megatron vs SGLang logprob parity. Dense models enforce a tight
    uniform bound (`dense_max`, `dense_mean`). On 40-layer x 256-expert MoE
    models, a single token can cross a top-k router boundary between BF16
    backends (~0.40-0.50 jump), so MoE bounds mean (`moe_mean`), every
    non-outlier position (`moe_non_outlier_max`), and the outlier (`moe_max`)."""
    mean_diff = sum(diffs) / len(diffs)
    max_diff = max(diffs)
    if is_moe:
        allowed_outliers = max(1, len(diffs) // 20)
        ordered = sorted(diffs)
        non_outlier_max = (
            ordered[-(allowed_outliers + 1)] if len(ordered) > allowed_outliers else 0.0
        )
        assert max_diff < moe_max, f"{label} max diff {max_diff} (diffs={diffs})"
        assert non_outlier_max < moe_non_outlier_max, (
            f"{label} non-outlier max diff {non_outlier_max} "
            f"(allowed_outliers={allowed_outliers}, diffs={diffs})"
        )
        assert mean_diff < moe_mean, f"{label} mean diff {mean_diff} (diffs={diffs})"
    else:
        assert max_diff < dense_max, f"{label} max diff {max_diff} (diffs={diffs})"
        assert mean_diff < dense_mean, f"{label} mean diff {mean_diff} (diffs={diffs})"


def _assert_trained_parity(
    diffs: list[float],
    *,
    is_moe: bool,
    label: str,
) -> None:
    """Checks Megatron vs SGLang trained logprob parity."""
    _assert_parity(
        diffs,
        is_moe=is_moe,
        label=label,
        dense_max=0.20,
        dense_mean=0.06,
        moe_max=0.65,
        moe_non_outlier_max=0.35,
        moe_mean=0.10,
    )


def _assert_pack_parity(
    packed_lps: Sequence[float],
    unpacked_lps: Sequence[float],
    *,
    is_moe: bool,
    label: str,
) -> None:
    """Checks packed THD vs unpacked B=1 Megatron logprob parity, using tighter
    bounds for dense models and MoE-aware bounds for 40-layer routed MoE."""
    assert len(packed_lps) == len(unpacked_lps) > 0, (
        f"{label} length mismatch: {len(packed_lps)} vs {len(unpacked_lps)}"
    )
    diffs = np.abs(
        np.asarray(packed_lps, dtype=np.float64) - np.asarray(unpacked_lps, dtype=np.float64)
    )
    assert np.all(np.isfinite(diffs)), f"{label} produced non-finite logprob diff"
    mean_bound = 0.15 if is_moe else 0.05
    max_bound = 0.65 if is_moe else 0.20
    mean_diff = float(diffs.mean())
    max_diff = float(diffs.max())
    assert mean_diff < mean_bound, f"{label} mean diff {mean_diff} >= {mean_bound}"
    assert max_diff < max_bound, f"{label} max diff {max_diff} >= {max_bound}"


def _detect_is_moe() -> bool:
    """Returns True when the configured checkpoint configures routed MoE experts."""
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


@pytest.fixture(scope="module")
def gpu_cluster(
    request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory
) -> Iterator[GpuCluster]:
    megatron_bin = (MEGATRON_VENV / "bin" / "metrl-worker").resolve()
    sglang_bin = (SGLANG_VENV / "bin" / "metrl-worker").resolve()
    if not megatron_bin.exists() or not sglang_bin.exists():
        pytest.skip(
            f"GPU worker venvs missing ({megatron_bin}, {sglang_bin}); "
            "run scripts/install_megatron.sh and scripts/install_sglang.sh first"
        )
    # Resolve `template` only after confirming GPU venvs exist so non-GPU hosts
    # skip cleanly without needing Postgres.
    template: str = request.getfixturevalue("template")
    is_moe = _detect_is_moe()

    tmp_path = tmp_path_factory.mktemp("metrl-gpu")
    object_dir = tmp_path / "objects"
    object_dir.mkdir()
    db_name = f"metrl_gpu_{uuid.uuid4().hex[:12]}"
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
        "CUDA_VISIBLE_DEVICES": SAMPLER_GPU,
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
        trainer_metrics_url = f"http://127.0.0.1:{trainer_system}/metrics"
        sampler_metrics_url = f"http://127.0.0.1:{sampler_system}/metrics"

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
            "disaggregated Megatron trainer and SGLang sampler did not both register",
            STARTUP_TIMEOUT,
        )
        yield GpuCluster(
            url=url,
            database=db_name,
            server_env=server_env,
            trainer_metrics_url=trainer_metrics_url,
            sampler_metrics_url=sampler_metrics_url,
            object_dir=object_dir,
            is_moe=is_moe,
        )


def test_gpu_disaggregated_rl_losses_and_lm_head_parity(gpu_cluster: GpuCluster) -> None:
    """End-to-end RL loop across Megatron trainer and SGLang sampler: base and
    trained `lm_head` LoRA logprob parity, all 6 Tinker 0.43 losses + 2D CE
    (both forward and forward_backward), and lossless GQA `load_weights`
    roundtrip."""
    client = tinker.ServiceClient(base_url=gpu_cluster.url, api_key=gpu_cluster.key("rl-main"))
    prompt = types.ModelInput.from_ints(PROMPT)

    async def run() -> None:
        base_sampler = await client.create_sampling_client(base_model=BASE)
        base_sglang_lps = await base_sampler.compute_logprobs(prompt)
        assert base_sglang_lps[0] is None
        assert all(lp is not None and math.isfinite(lp) for lp in base_sglang_lps[1:])

        trainer = await client.create_lora_training_client(base_model=BASE, rank=16, seed=42)
        base_fwd = await trainer.forward([_datum()], "cross_entropy")
        base_megatron_lps = base_fwd.loss_fn_outputs[0]["logprobs"].data
        # Position i of forward predicts PROMPT[i + 1], matching SGLang prompt_logprobs[i + 1].
        # Deep top-k MoE checkpoints (e.g. 40x256 experts) can flip one top-k router
        # boundary between BF16 backends (even under Megatron's built-in SwiGLU fusion),
        # so base MoE uses the same single-outlier structure as `_assert_trained_parity`
        # with tighter thresholds.
        base_diffs = _logprob_diffs(base_megatron_lps[:-1], base_sglang_lps[1:])
        _assert_parity(
            base_diffs,
            is_moe=gpu_cluster.is_moe,
            label="base Megatron vs SGLang",
            dense_max=0.15,
            dense_mean=0.05,
            moe_max=0.55,
            moe_non_outlier_max=0.25,
            moe_mean=0.08,
        )

        # Exercise forward_backward on 2-D top-K CE and all 5 RL losses using a
        # dedicated probe trainer so main SFT weights stay untouched.
        probe_tr = await client.create_lora_training_client(base_model=BASE, rank=8, seed=13)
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
        out_2d = await probe_tr.forward_backward([datum_2d], "cross_entropy")
        assert out_2d.loss_fn_outputs[0]["logprobs"].shape == [len(TARGETS), 2]
        assert out_2d.metrics["loss:sum"] > 0.0

        old_lps = [float(x) - 0.05 for x in base_megatron_lps]
        advs = [0.0] * 6 + [0.5] * (len(TARGETS) - 6)
        mask = [0.0] * 6 + [1.0] * (len(TARGETS) - 6)
        for name, cfg, d in (
            ("importance_sampling", {}, _rl_datum(old_lps, advs)),
            (
                "ppo",
                {"clip_low_threshold": 0.8, "clip_high_threshold": 1.2},
                _rl_datum(old_lps, advs),
            ),
            (
                "cispo",
                {"clip_low_threshold": 0.0, "clip_high_threshold": 4.0},
                _rl_datum(old_lps, advs),
            ),
            ("dro", {"beta": 0.05}, _rl_datum(old_lps, advs)),
            (
                "gspo",
                {"clip_low_threshold": 0.9997, "clip_high_threshold": 1.0004},
                _rl_datum(old_lps, advs, ratio_mask=mask),
            ),
        ):
            res = await probe_tr.forward_backward([d], name, cfg)
            assert math.isfinite(res.metrics["loss:sum"]), f"{name} returned non-finite loss"
            if name == "gspo":
                assert "gspo_sequence_log_ratio:mean" in res.metrics
                assert "gspo_clipped_fraction:mean" in res.metrics
        await probe_tr.optim_step(types.AdamParams(learning_rate=1e-4, grad_clip_norm=1.0))

        # Run 3 gradient steps with cross_entropy (including unembed / lm_head LoRA).
        loss_before = base_fwd.metrics["loss:sum"]
        adam = types.AdamParams(learning_rate=5e-4, beta1=0.9, beta2=0.999, grad_clip_norm=1.0)
        for _ in range(3):
            await trainer.forward_backward([_datum()], "cross_entropy")
            await trainer.optim_step(adam)
        trained_fwd = await trainer.forward([_datum()], "cross_entropy")
        assert trained_fwd.metrics["loss:sum"] < loss_before, "AdamW steps must reduce loss"

        # Save adapter for SGLang and verify BF16 export + trained lm_head LoRA logprob parity.
        saved = await trainer.save_weights_for_sampler("step-3")
        adapter_files = list(
            gpu_cluster.object_dir.glob(
                f"orgs/*/models/{trainer.model_id}/sampler_weights/*/*/adapter_model.safetensors"
            )
        )
        assert len(adapter_files) == 1, f"expected 1 saved adapter file, got {adapter_files}"
        with adapter_files[0].open("rb") as fh:
            hdr_len = int.from_bytes(fh.read(8), "little")
            hdr = json.loads(fh.read(hdr_len))
        dtypes = {info["dtype"] for k, info in hdr.items() if k != "__metadata__"}
        assert dtypes == {"BF16"}, f"expected BF16 adapter_model.safetensors, got {dtypes}"
        trained_sampler = await client.create_sampling_client(model_path=saved.path)
        trained_sglang_lps = await trained_sampler.compute_logprobs(prompt)
        trained_megatron_lps = trained_fwd.loss_fn_outputs[0]["logprobs"].data
        trained_diffs = _logprob_diffs(trained_megatron_lps[:-1], trained_sglang_lps[1:])
        _assert_trained_parity(
            trained_diffs,
            is_moe=gpu_cluster.is_moe,
            label="trained Megatron vs SGLang (with lm_head LoRA)",
        )
        shift_from_base = [
            abs(float(t) - float(b))
            for t, b in zip(trained_sglang_lps[1:], base_sglang_lps[1:], strict=True)
            if t is not None and b is not None
        ]
        assert len(shift_from_base) == len(PROMPT) - 1
        assert max(shift_from_base) > 0.05, "trained adapter must visibly shift SGLang logprobs"
        # Base sampler remains completely unaffected by loaded LoRA adapters.
        base_after = await base_sampler.compute_logprobs(prompt)
        assert base_after == pytest.approx(base_sglang_lps, abs=1e-4)

        # GQA fused-QKV / MLP PEFT import roundtrip via load_weights.
        restored = await client.create_training_client_from_state(saved.path)
        restored_fwd = await restored.forward([_datum()], "cross_entropy")
        assert restored_fwd.metrics["loss:sum"] == pytest.approx(
            trained_fwd.metrics["loss:sum"], abs=1e-3
        )
        assert restored_fwd.loss_fn_outputs[0]["logprobs"].data == pytest.approx(
            trained_megatron_lps, abs=1e-3
        )

    with client:
        asyncio.run(run())


def test_gpu_dynamic_rank_and_layer_toggles(gpu_cluster: GpuCluster) -> None:
    """Verifies dynamic rank (`rank < max_lora_rank`), `train_unembed=False`,
    and `unembed`-only LoRA across Megatron export and SGLang inference."""
    client = tinker.ServiceClient(base_url=gpu_cluster.url, api_key=gpu_cluster.key("toggles"))
    prompt = types.ModelInput.from_ints(PROMPT)

    async def run() -> None:
        # Rank 8 (< max_lora_rank 32) with attn + mlp only (no unembed).
        no_unembed = await client.create_lora_training_client(
            base_model=BASE,
            rank=8,
            seed=7,
            train_attn=True,
            train_mlp=True,
            train_unembed=False,
        )
        before = (await no_unembed.forward([_datum()], "cross_entropy")).metrics["loss:sum"]
        adam = types.AdamParams(learning_rate=5e-4)
        for _ in range(2):
            await no_unembed.forward_backward([_datum()], "cross_entropy")
            await no_unembed.optim_step(adam)
        after_fwd = await no_unembed.forward([_datum()], "cross_entropy")
        assert after_fwd.metrics["loss:sum"] < before

        saved = await no_unembed.save_weights_for_sampler("rank8-no-unembed")
        sampler = await client.create_sampling_client(model_path=saved.path)
        sgl_lps = await sampler.compute_logprobs(prompt)
        meg_lps = after_fwd.loss_fn_outputs[0]["logprobs"].data
        diffs = _logprob_diffs(meg_lps[:-1], sgl_lps[1:])
        _assert_trained_parity(diffs, is_moe=gpu_cluster.is_moe, label="rank-8 Megatron vs SGLang")

        # Unembed-only LoRA (`lm_head` only).
        unembed_only = await client.create_lora_training_client(
            base_model=BASE,
            rank=8,
            seed=11,
            train_attn=False,
            train_mlp=False,
            train_unembed=True,
        )
        u_before = (await unembed_only.forward([_datum()], "cross_entropy")).metrics["loss:sum"]
        for _ in range(2):
            await unembed_only.forward_backward([_datum()], "cross_entropy")
            await unembed_only.optim_step(adam)
        u_after = await unembed_only.forward([_datum()], "cross_entropy")
        assert u_after.metrics["loss:sum"] < u_before
        u_saved = await unembed_only.save_weights_for_sampler("rank8-unembed-only")
        u_sampler = await client.create_sampling_client(model_path=u_saved.path)
        u_sgl = await u_sampler.compute_logprobs(prompt)
        u_meg = u_after.loss_fn_outputs[0]["logprobs"].data
        u_diffs = _logprob_diffs(u_meg[:-1], u_sgl[1:])
        _assert_trained_parity(
            u_diffs, is_moe=gpu_cluster.is_moe, label="unembed-only Megatron vs SGLang"
        )

        # The rank-8 attn + mlp sampler checkpoint imports back into a trainer
        # with the same layers, since restored clients take them from the checkpoint.
        restored = await client.create_training_client_from_state(saved.path)
        restored_fwd = await restored.forward([_datum()], "cross_entropy")
        assert restored_fwd.loss_fn_outputs[0]["logprobs"].data == pytest.approx(meg_lps, abs=1e-3)

    with client:
        asyncio.run(run())


def test_gpu_multitenant_slot_eviction_and_state_recovery(gpu_cluster: GpuCluster) -> None:
    """Interleaves 3 models across 2 orgs on a trainer with `gpu_slots = 2` to
    exercise LRU slot swapping without cross-tenant leakage, checks exact
    agreement with isolated single-tenant runs, and verifies exact `save_state`
    / `load_state_with_optimizer` continuation."""
    alpha = tinker.ServiceClient(base_url=gpu_cluster.url, api_key=gpu_cluster.key("org-alpha"))
    beta = tinker.ServiceClient(base_url=gpu_cluster.url, api_key=gpu_cluster.key("org-beta"))

    async def run() -> None:
        adam = types.AdamParams(learning_rate=4e-4)

        # Isolated reference runs for seeds 1 and 2 (2 steps each).
        ref1 = await alpha.create_lora_training_client(base_model=BASE, rank=8, seed=1)
        for _ in range(2):
            await ref1.forward_backward([_datum()], "cross_entropy")
            await ref1.optim_step(adam)
        ref1_out = await ref1.forward([_datum()], "cross_entropy")

        ref2 = await beta.create_lora_training_client(base_model=BASE, rank=8, seed=2)
        for _ in range(2):
            await ref2.forward_backward([_datum()], "cross_entropy")
            await ref2.optim_step(adam)
        ref2_out = await ref2.forward([_datum()], "cross_entropy")

        # Interleave 3 live models across 2 orgs (> gpu_slots=2) to force LRU eviction.
        m1 = await alpha.create_lora_training_client(base_model=BASE, rank=8, seed=1)
        m2 = await beta.create_lora_training_client(base_model=BASE, rank=8, seed=2)
        m3 = await alpha.create_lora_training_client(base_model=BASE, rank=16, seed=3)

        for model in (m1, m2, m3, m1, m2):
            await model.forward_backward([_datum()], "cross_entropy")
            await model.optim_step(adam)

        m1_out = await m1.forward([_datum()], "cross_entropy")
        m2_out = await m2.forward([_datum()], "cross_entropy")
        assert m1_out.metrics["loss:sum"] == pytest.approx(ref1_out.metrics["loss:sum"], abs=1e-4)
        assert m1_out.loss_fn_outputs[0]["logprobs"].data == pytest.approx(
            ref1_out.loss_fn_outputs[0]["logprobs"].data, abs=1e-4
        )
        assert m2_out.metrics["loss:sum"] == pytest.approx(ref2_out.metrics["loss:sum"], abs=1e-4)
        assert m2_out.loss_fn_outputs[0]["logprobs"].data == pytest.approx(
            ref2_out.loss_fn_outputs[0]["logprobs"].data, abs=1e-4
        )

        # Save full state (weights + AdamW moments) of m1, restore into a fresh
        # model, and confirm one further step matches m1 identically.
        ckpt = await m1.save_state("m1-opt")
        m1_clone = await alpha.create_training_client_from_state_with_optimizer(ckpt.path)

        await m1.forward_backward([_datum()], "cross_entropy")
        await m1.optim_step(adam)
        await m1_clone.forward_backward([_datum()], "cross_entropy")
        await m1_clone.optim_step(adam)

        orig = await m1.forward([_datum()], "cross_entropy")
        cloned = await m1_clone.forward([_datum()], "cross_entropy")
        assert cloned.metrics["loss:sum"] == pytest.approx(orig.metrics["loss:sum"], abs=1e-4)
        assert cloned.loss_fn_outputs[0]["logprobs"].data == pytest.approx(
            orig.loss_fn_outputs[0]["logprobs"].data, abs=1e-4
        )

    with alpha, beta:
        asyncio.run(run())


def test_gpu_sampling_options_concurrency_cancel_and_long_context(
    gpu_cluster: GpuCluster,
) -> None:
    """Exercises SGLang `SampleOptions`, high-bit `u64` seeds with multi-sample
    batching, concurrent multi-org sampling with ref-counted adapter LRU
    eviction, verified worker-side `CancelSample`, and >2048-token sequences
    crossing both SGLang chunked prefill and Megatron chunked unembedding VJP."""
    alpha = tinker.ServiceClient(base_url=gpu_cluster.url, api_key=gpu_cluster.key("samp-a"))
    beta = tinker.ServiceClient(base_url=gpu_cluster.url, api_key=gpu_cluster.key("samp-b"))
    prompt = types.ModelInput.from_ints(PROMPT)

    async def run() -> None:
        sampler = await alpha.create_sampling_client(base_model=BASE)

        # Greedy + stop token.
        greedy = (
            (await sampler.sample(prompt, 1, types.SamplingParams(max_tokens=8, temperature=0)))
            .sequences[0]
            .tokens
        )
        assert len(greedy) == 8
        stop_token = greedy[3]
        stop_idx = greedy.index(stop_token)
        stopped = (
            await sampler.sample(
                prompt, 1, types.SamplingParams(max_tokens=8, temperature=0, stop=[stop_token])
            )
        ).sequences[0]
        assert stopped.stop_reason == "stop"
        assert stopped.tokens == greedy[: stop_idx + 1]

        # Full SampleOptions via SDK + high-bit u64 seed (`>= 2**63`) with num_samples=2.
        resp = await sampler.sample(
            prompt,
            1,
            types.SamplingParams(max_tokens=4, temperature=0),
            include_prompt_logprobs=True,
            topk_prompt_logprobs=3,
        )
        assert resp.prompt_logprobs is not None and len(resp.prompt_logprobs) == len(PROMPT)
        assert resp.prompt_logprobs[0] is None
        assert resp.topk_prompt_logprobs is not None
        assert len(resp.topk_prompt_logprobs) == len(PROMPT)
        assert resp.topk_prompt_logprobs[1] is not None and len(resp.topk_prompt_logprobs[1]) == 3

        rows = [0, 2, 5, len(PROMPT) - 2]
        crow = [0]
        cols: list[int] = []
        vals: list[int] = []
        for r in range(len(PROMPT) - 1):
            if r in rows:
                cols.append(0)
                vals.append(PROMPT[r + 1])
            crow.append(len(vals))
        sparse_target = types.TensorData(
            data=vals,
            dtype="int64",
            shape=[len(PROMPT) - 1, 1],
            sparse_crow_indices=crow,
            sparse_col_indices=cols,
        )
        high_seed = (1 << 63) + 42
        # At temperature 1, models often open replies to a short prompt with the
        # same few tokens, so differently seeded samples need room to diverge.
        opts_resp = await sampler.sample(
            prompt,
            2,
            types.SamplingParams(max_tokens=32, temperature=1.0, seed=high_seed),
            include_prompt_logprobs=True,
            prompt_logprobs_last_n=4,
            topk_prompt_logprobs=2,
            topk_sample_logprobs=2,
            target_prompt_logprobs=sparse_target,
        )
        opts_repeat = await sampler.sample(
            prompt,
            2,
            types.SamplingParams(max_tokens=32, temperature=1.0, seed=high_seed),
        )
        assert len(opts_resp.sequences) == 2
        assert [s.tokens for s in opts_resp.sequences] == [s.tokens for s in opts_repeat.sequences]
        assert opts_resp.sequences[0].tokens != opts_resp.sequences[1].tokens
        assert opts_resp.prompt_logprobs is not None
        assert opts_resp.prompt_logprobs[: len(PROMPT) - 4] == [None] * (len(PROMPT) - 4)
        assert all(v is not None for v in opts_resp.prompt_logprobs[-4:])
        for seq in opts_resp.sequences:
            assert seq.topk_logprobs is not None
            assert len(seq.topk_logprobs) == len(seq.tokens)
        assert opts_resp.target_prompt_logprobs is not None
        # Same-pass target logprob matches `prompt_logprobs` exactly; across a
        # different batch size (`num_samples=2` vs `1`), BF16 TP GEMMs drift slightly.
        assert opts_resp.target_prompt_logprobs.data[-1] == pytest.approx(
            opts_resp.prompt_logprobs[rows[-1] + 1], abs=1e-5
        )
        expected_targets = [resp.prompt_logprobs[r + 1] for r in rows]
        assert opts_resp.target_prompt_logprobs.data == pytest.approx(expected_targets, abs=0.1)

        # prompt_alt_tokens_k > 0 is rejected as a user error.
        with pytest.raises(tinker.RequestFailedError) as alt_err:
            await sampler.sample(
                prompt,
                1,
                types.SamplingParams(max_tokens=1, temperature=0),
                prompt_alt_tokens_k=2,
            )
        assert alt_err.value.category == types.RequestErrorCategory.User

        # CancelSample waits until the request is actually running on SGLang
        # (`metrl_engine_calls_inflight{kind="sample"} == 1`) and verifies the
        # worker aborts on GPU and returns to idle promptly.
        rest_headers = {"x-api-key": gpu_cluster.key("samp-raw")}
        async with httpx.AsyncClient(
            base_url=gpu_cluster.url, headers=rest_headers, timeout=60
        ) as http:
            sess = (
                (await http.post("/api/v1/create_session")).raise_for_status().json()["session_id"]
            )
            sc = (
                (
                    await http.post(
                        "/api/v1/create_sampling_session",
                        json={"session_id": sess, "sampling_session_seq_id": 0, "base_model": BASE},
                    )
                )
                .raise_for_status()
                .json()["sampling_session_id"]
            )
            long_fut = (
                (
                    await http.post(
                        "/api/v1/asample",
                        json={
                            "sampling_session_id": sc,
                            "seq_id": 0,
                            "num_samples": 4,
                            "prompt": {"chunks": [{"tokens": PROMPT, "type": "encoded_text"}]},
                            "sampling_params": {
                                "max_tokens": 2048,
                                "temperature": 1.0,
                                "stop": [],
                            },
                        },
                    )
                )
                .raise_for_status()
                .json()["request_id"]
            )
            wait_for(
                lambda: (
                    gpu_cluster.metrics(gpu_cluster.sampler_metrics_url).get(
                        'metrl_engine_calls_inflight{kind="sample"}', 0.0
                    )
                    >= 1.0
                ),
                "long sample never entered the SGLang worker",
                timeout=10.0,
            )
            t0 = time.monotonic()
            (
                await http.post("/api/v1/cancel_future", json={"request_id": long_fut})
            ).raise_for_status()
            canceled = await _poll_future(http, long_fut, allow_error=True)
            elapsed = time.monotonic() - t0
            assert canceled == {"error": "sample cancelled", "category": "user"}
            assert elapsed < 5.0, f"cancellation took {elapsed:.2f}s"
            wait_for(
                lambda: (
                    gpu_cluster.metrics(gpu_cluster.sampler_metrics_url).get(
                        'metrl_engine_calls_inflight{kind="sample"}', 0.0
                    )
                    == 0.0
                ),
                "SGLang worker did not release the cancelled n=4 generation on GPU",
                timeout=2.0,
            )

        # Concurrent multi-org sampling across 3 distinct adapters (> cached_adapters=2):
        # train each adapter across the full 8-token continuation (`PROMPT + target*7`)
        # so every greedy decode step stays well clear of BF16 ties under batched MoE
        # execution, and verify zero cross-adapter leakage while triggering LRU evictions.
        adapters = []
        expected_greedy: list[list[int]] = []
        distinct_targets = (16, 17, 18)
        for idx, (svc, target_tok) in enumerate(
            zip((alpha, beta, alpha), distinct_targets, strict=True)
        ):
            tr = await svc.create_lora_training_client(base_model=BASE, rank=8, seed=100 + idx)
            d = _datum(
                [*PROMPT, *([target_tok] * 7)],
                [*PROMPT[1:], *([target_tok] * 8)],
                [0.0] * (len(PROMPT) - 1) + [1.0] * 8,
            )
            for _ in range(5):
                await tr.forward_backward([d], "cross_entropy")
                await tr.optim_step(types.AdamParams(learning_rate=5e-4))
            saved = await tr.save_weights_for_sampler(f"conc-{idx}")
            sc_client = await svc.create_sampling_client(model_path=saved.path)
            adapters.append(sc_client)
            seq = (
                await sc_client.sample(prompt, 1, types.SamplingParams(max_tokens=8, temperature=0))
            ).sequences[0]
            expected_greedy.append(seq.tokens)
        assert len({tuple(seq) for seq in expected_greedy}) == 3, (
            f"distinct adapters must produce distinct greedy outputs, got {expected_greedy}"
        )

        loads_before = gpu_cluster.metrics(gpu_cluster.sampler_metrics_url).get(
            'metrl_adapter_loads_total{status="ok"}', 0.0
        )
        concurrent_results = await asyncio.gather(
            *(
                s.sample(prompt, 1, types.SamplingParams(max_tokens=8, temperature=0))
                for s in (*adapters, *adapters)
            )
        )
        assert [r.sequences[0].tokens for r in concurrent_results] == expected_greedy * 2
        loads_after = gpu_cluster.metrics(gpu_cluster.sampler_metrics_url).get(
            'metrl_adapter_loads_total{status="ok"}', 0.0
        )
        assert loads_after > loads_before, "3 adapters on cached_adapters=2 must reload/evict"

        # Multi-datum training (and THD variable-length packing when enabled):
        # a 2-datum forward_backward must match two sequential 1-datum calls
        # after optim_step, duplicated docs in one packed call must isolate
        # identically, and variable-length packs crossing `score_chunk_size`
        # must preserve original datum order for mixed 1-D/2-D CE and GSPO.
        alt_tokens = list(reversed(PROMPT))
        datum_a = _datum(PROMPT, TARGETS, WEIGHTS)
        datum_b = _datum(alt_tokens, [*alt_tokens[1:], 19], WEIGHTS)
        batched_tr = await alpha.create_lora_training_client(base_model=BASE, rank=8, seed=88)
        accum_tr = await alpha.create_lora_training_client(base_model=BASE, rank=8, seed=88)
        await batched_tr.forward_backward([datum_a, datum_b], "cross_entropy")
        await batched_tr.optim_step(types.AdamParams(learning_rate=5e-4))
        await accum_tr.forward_backward([datum_a], "cross_entropy")
        await accum_tr.forward_backward([datum_b], "cross_entropy")
        await accum_tr.optim_step(types.AdamParams(learning_rate=5e-4))
        batched_eval = await batched_tr.forward([datum_a, datum_b], "cross_entropy")
        accum_eval = await accum_tr.forward([datum_a, datum_b], "cross_entropy")
        if PACK_MAX_TOKENS > 0:
            # Packed THD runs T=24 vs two B=1 T=12 passes; BF16 GEMM reduction
            # rounding drifts slightly across deep hybrid/MoE stacks after AdamW.
            loss_rel = 0.05 if gpu_cluster.is_moe else 0.01
            loss_abs = 0.5 if gpu_cluster.is_moe else 0.1
            assert math.isclose(
                batched_eval.metrics["loss:sum"],
                accum_eval.metrics["loss:sum"],
                rel_tol=loss_rel,
                abs_tol=loss_abs,
            )
            for idx, (out_b, out_a) in enumerate(
                zip(batched_eval.loss_fn_outputs, accum_eval.loss_fn_outputs, strict=True)
            ):
                _assert_pack_parity(
                    out_b["logprobs"].data,
                    out_a["logprobs"].data,
                    is_moe=gpu_cluster.is_moe,
                    label=f"batched_eval[{idx}]",
                )

            # Duplicate-doc isolation catches missing position/causal/PLE resets
            # as well as shared packing corruption against an unpacked single pass.
            single_a_eval = await batched_tr.forward([datum_a], "cross_entropy")
            dup_eval = await batched_tr.forward([datum_a, datum_a], "cross_entropy")
            assert np.allclose(
                dup_eval.loss_fn_outputs[0]["logprobs"].data,
                dup_eval.loss_fn_outputs[1]["logprobs"].data,
                atol=1e-2,
                rtol=1e-2,
            )
            _assert_pack_parity(
                dup_eval.loss_fn_outputs[0]["logprobs"].data,
                single_a_eval.loss_fn_outputs[0]["logprobs"].data,
                is_moe=gpu_cluster.is_moe,
                label="dup_eval[0] vs single_a",
            )

            # Variable-length pack [300, 20, 280] (total=600 > score_chunk_size=256):
            # FFD reorders to [300, 280, 20]; outputs must keep [300, 20, 280] order
            # and match individual unpacked forward passes for both mixed 1-D/2-D CE
            # and per-sequence GSPO.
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
            mixed_refs = [await batched_tr.forward([d], "cross_entropy") for d in mixed_datums]
            mixed_out = await batched_tr.forward_backward(mixed_datums, "cross_entropy")
            assert [o["logprobs"].shape for o in mixed_out.loss_fn_outputs] == [
                [300],
                [20, 2],
                [280],
            ]
            assert math.isfinite(mixed_out.metrics["loss:sum"])
            expected_mixed_loss = sum(r.metrics["loss:sum"] for r in mixed_refs)
            assert math.isclose(
                mixed_out.metrics["loss:sum"],
                expected_mixed_loss,
                rel_tol=loss_rel,
                abs_tol=1.0 if gpu_cluster.is_moe else 0.2,
            )
            for idx, (out_p, ref) in enumerate(
                zip(mixed_out.loss_fn_outputs, mixed_refs, strict=True)
            ):
                _assert_pack_parity(
                    out_p["logprobs"].data,
                    ref.loss_fn_outputs[0]["logprobs"].data,
                    is_moe=gpu_cluster.is_moe,
                    label=f"mixed_datums[{idx}]",
                )

            gspo_datums = [
                _rl_datum(
                    [-2.0] * n,
                    [0.0] * 4 + [0.5] * (n - 4),
                    ratio_mask=[0.0] * 4 + [1.0] * (n - 4),
                    tokens=seq,
                    targets=[*seq[1:], 17],
                )
                for n, seq in zip(pack_lens, pack_seqs, strict=True)
            ]
            gspo_refs = [await batched_tr.forward([d], "gspo") for d in gspo_datums]
            gspo_out = await batched_tr.forward_backward(gspo_datums, "gspo")
            assert [o["logprobs"].shape for o in gspo_out.loss_fn_outputs] == [[300], [20], [280]]
            assert math.isfinite(gspo_out.metrics["loss:sum"])
            assert math.isfinite(gspo_out.metrics["gspo_sequence_log_ratio:mean"])
            expected_gspo_loss = sum(r.metrics["loss:sum"] for r in gspo_refs)
            expected_gspo_ratio = sum(
                r.metrics["gspo_sequence_log_ratio:mean"] for r in gspo_refs
            ) / len(gspo_refs)
            assert math.isclose(
                gspo_out.metrics["loss:sum"],
                expected_gspo_loss,
                rel_tol=loss_rel,
                abs_tol=1.0 if gpu_cluster.is_moe else 0.2,
            )
            assert math.isclose(
                gspo_out.metrics["gspo_sequence_log_ratio:mean"],
                expected_gspo_ratio,
                rel_tol=loss_rel,
                abs_tol=0.15 if gpu_cluster.is_moe else 0.05,
            )
            for idx, (out_p, ref) in enumerate(
                zip(gspo_out.loss_fn_outputs, gspo_refs, strict=True)
            ):
                _assert_pack_parity(
                    out_p["logprobs"].data,
                    ref.loss_fn_outputs[0]["logprobs"].data,
                    is_moe=gpu_cluster.is_moe,
                    label=f"gspo_datums[{idx}]",
                )
            await batched_tr.optim_step(types.AdamParams(learning_rate=1e-4, grad_clip_norm=1.0))
        else:
            assert math.isclose(
                batched_eval.metrics["loss:sum"],
                accum_eval.metrics["loss:sum"],
                rel_tol=1e-4,
                abs_tol=1e-4,
            )
            for out_b, out_a in zip(
                batched_eval.loss_fn_outputs, accum_eval.loss_fn_outputs, strict=True
            ):
                assert np.allclose(
                    out_b["logprobs"].data, out_a["logprobs"].data, atol=1e-3, rtol=1e-3
                )

        # Long sequence (> 2048 tokens): crosses BOTH Megatron chunked unembedding
        # VJP (score_chunk_size=256, active in both early and tail chunks) and
        # SGLang chunked prefill boundary (2048).
        long_tokens = (PROMPT * 185)[:2200]
        long_targets = [*long_tokens[1:], PROMPT[0]]
        long_weights = [0.0] * 10 + [1.0] * 20 + [0.0] * 2150 + [1.0] * 20
        long_tr = await alpha.create_lora_training_client(base_model=BASE, rank=8, seed=77)
        long_datum = _datum(long_tokens, long_targets, long_weights)
        l_before = (await long_tr.forward([long_datum], "cross_entropy")).metrics["loss:sum"]
        await long_tr.forward_backward([long_datum], "cross_entropy")
        await long_tr.optim_step(types.AdamParams(learning_rate=5e-4))
        l_after_fwd = await long_tr.forward([long_datum], "cross_entropy")
        assert math.isfinite(l_after_fwd.metrics["loss:sum"])
        assert l_after_fwd.metrics["loss:sum"] < l_before

        long_saved = await long_tr.save_weights_for_sampler("long-seq")
        long_sampler = await alpha.create_sampling_client(model_path=long_saved.path)
        long_sgl = await long_sampler.compute_logprobs(types.ModelInput.from_ints(long_tokens))
        long_meg = l_after_fwd.loss_fn_outputs[0]["logprobs"].data
        # Check tail logprobs right past the 2048 chunk boundary!
        tail_diffs = _logprob_diffs(long_meg[2040:-1], long_sgl[2041:])
        assert np.all(np.isfinite(tail_diffs))
        _assert_trained_parity(
            tail_diffs,
            is_moe=gpu_cluster.is_moe,
            label="long-context >2048 tail",
        )

    with alpha, beta:
        asyncio.run(run())


async def _poll_future(
    http: httpx.AsyncClient, request_id: str, *, allow_error: bool = False
) -> dict[str, object]:
    async with asyncio.timeout(60.0):
        while True:
            resp = await http.post("/api/v1/retrieve_future", json={"request_id": request_id})
            if resp.status_code == 200:
                return resp.json()
            if resp.status_code == 408:
                continue
            if allow_error and 400 <= resp.status_code < 500:
                return resp.json()
            resp.raise_for_status()
