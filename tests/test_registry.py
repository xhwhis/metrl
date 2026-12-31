import hashlib
import json
import os
import struct
import subprocess
import tomllib
import uuid
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

import grpc
import httpx
import pytest
from conftest import (
    ADMIN_DATABASE,
    SERVER,
    WORKER,
    Cluster,
    database_url,
    free_ports,
    psql,
    spawn,
    wait_for,
)
from metrl._core import Base, BaseConfig, Config, LoraModule
from metrl.worker import HFModelSpec, index_safetensors_shards, inspect_hf_base, validate_kl0_base
from training import create, outcome, run, submit


def _grpc_health(addr: str, service: str) -> int:
    """Calls `grpc.health.v1.Health/Check` and returns its ServingStatus enum value."""
    encoded = service.encode()
    request = b"" if not encoded else bytes([0x0A, len(encoded)]) + encoded
    with grpc.insecure_channel(addr) as channel:
        check = channel.unary_unary(
            "/grpc.health.v1.Health/Check",
            request_serializer=lambda data: data,
            response_deserializer=lambda data: data,
        )
        response = check(request, timeout=3)
    # HealthCheckResponse { ServingStatus status = 1; } -> tag 0x08 + varint.
    assert len(response) >= 2 and response[0] == 0x08, response
    return response[1]


def test_keys_and_workers_follow_postgres(cluster: Cluster, tmp_path: Path) -> None:
    # Both gRPC ports serve grpc.health.v1.Health for overall health and each service.
    server_grpc = cluster.env["METRL_GRPC_ADDR"]
    worker_grpc = cluster.worker_env["METRL_GRPC_ADDR"]
    for service in ("", "metrl.server.ServerService", "metrl.peer.PeerService"):
        assert _grpc_health(server_grpc, service) == 1
    for service in ("", "metrl.worker.WorkerService"):
        assert _grpc_health(worker_grpc, service) == 1
    with pytest.raises(grpc.RpcError) as unknown:
        _grpc_health(server_grpc, "metrl.unknown.Service")
    assert isinstance(unknown.value, grpc.Call)
    assert unknown.value.code() == grpc.StatusCode.NOT_FOUND

    # The server is already running; the new key reaches it only through CDC.
    key = cluster.key("late")
    assert cluster.capabilities("tml-unknown").status_code == 401
    mock = {"model_name": "mock", "max_context_length": 4096, "trainable": True, "sampleable": True}
    assert cluster.capabilities(key).json()["supported_models"] == [mock]

    # Changing a primary key in place must revoke the old value too.
    rotated = f"{key}-rotated"
    cluster.psql("rotate_api_key", old=key, new=rotated)
    wait_for(
        lambda: cluster.capabilities(rotated).status_code == 200,
        "a rotated key was never accepted",
    )
    assert cluster.capabilities(key).status_code == 401
    key = rotated

    # `key list` names keys by hash, and `key revoke` deletes the one named;
    # the org's other key keeps working.
    spare = cluster.key("late")
    cluster.key("other")

    def server(*args: str) -> str:
        return subprocess.run(
            [SERVER, *args], env=cluster.env, check=True, stdout=subprocess.PIPE, text=True
        ).stdout

    listed = [line.split("\t") for line in server("key", "list", "--org", "late").splitlines()]
    spare_hash = hashlib.sha256(spare.encode()).hexdigest()
    assert sorted(hash for _, hash, _ in listed) == sorted(
        [hashlib.sha256(key.encode()).hexdigest(), spare_hash]
    ), listed
    assert {org for org, _, _ in listed} == {"late"}, listed
    server("key", "revoke", "--hash", spare_hash)
    wait_for(
        lambda: all(
            cluster.capabilities(spare, url).status_code == 401 for url in cluster.server_urls
        ),
        "a revoked key was still accepted",
    )
    assert cluster.capabilities(key).status_code == 200
    unknown = subprocess.run(
        [SERVER, "key", "revoke", "--hash", spare_hash], env=cluster.env, capture_output=True
    )
    assert unknown.returncode != 0, "revoking a key twice succeeded"

    # Among registered workers a base name has one revision and one
    # max_context_length: a worker that differs in either stays out while
    # another serves the base, and joins once that one leaves.
    config = Path(cluster.worker_env["METRL_CONFIG"]).read_text()
    bases = '[[bases]]\nname = "mock"\n'
    assert bases in config, "the worker config must list the mock base"

    def worker(
        stack: ExitStack, name: str, base: str, port: int
    ) -> tuple[subprocess.Popen[bytes], str]:
        """Starts a worker on `port` whose mock base entry adds `base`; returns
        it and the URL of its system port."""
        path = tmp_path / f"{name}.toml"
        path.write_text(config.replace(bases, bases + base))
        (system_port,) = free_ports(1)
        env = cluster.worker_env | {
            "METRL_CONFIG": str(path),
            "METRL_GRPC_ADDR": f"127.0.0.1:{port}",
            "METRL_SYSTEM_ADDR": f"127.0.0.1:{system_port}",
        }
        log = tmp_path / f"{name}.log"
        process = spawn(stack, [WORKER], env, stack.enter_context(log.open("wb")))
        return process, f"http://127.0.0.1:{system_port}"

    def refused(system_url: str) -> bool:
        try:
            metrics = cluster.metrics(f"{system_url}/metrics")
        except httpx.TransportError:
            return False
        return metrics.get('metrl_worker_registrations_total{status="rejected"}', 0) >= 1

    dead_port, context_port = free_ports(2)
    dead_addr = f"127.0.0.1:{dead_port}"
    with ExitStack() as stack:
        dead, _ = worker(stack, "dead", "", dead_port)
        wait_for(
            lambda: dead_addr in cluster.psql("worker_addrs").splitlines(),
            "a worker serving the same revision was never admitted",
        )
        # Killed, so its row stays until another process registers its address.
        dead.kill()
        dead.wait()
        revision, revision_system = worker(stack, "revision", 'path = "variant"\n', dead_port)
        wait_for(lambda: refused(revision_system), "a worker serving another revision was admitted")
        # Live, but not ready while no server accepts it; the admitted worker
        # and the server are ready.
        assert httpx.get(f"{revision_system}/live", timeout=2).status_code == 200
        assert httpx.get(f"{revision_system}/ready", timeout=2).status_code == 503, (
            "a worker no server accepted answered ready"
        )
        for metrics in (cluster.worker_metrics_url, *cluster.server_metrics_urls):
            ready = httpx.get(metrics.removesuffix("/metrics") + "/ready", timeout=2)
            assert ready.status_code == 200, metrics
        # The address answers as another process, so the dead worker's models
        # must be free to move even though the new one stays out.
        assert dead_addr not in cluster.psql("worker_addrs").splitlines(), (
            "a refused registration kept the row of the dead worker on its address"
        )
        _, context_system = worker(stack, "context", "max_context_length = 64\n", context_port)
        wait_for(
            lambda: refused(context_system),
            "a worker serving another max_context_length was admitted",
        )
        assert cluster.capabilities(key).json()["supported_models"] == [mock]
        revision.terminate()
        assert revision.wait(timeout=10) == 0, "a refused worker must shut down cleanly"
        cluster.worker.terminate()
        assert cluster.worker.wait(timeout=10) == 0, "the worker must shut down cleanly"
        wait_for(
            lambda: (
                cluster.capabilities(key).json()["supported_models"]
                == [mock | {"max_context_length": 64}]
            ),
            "the other max_context_length never registered once the first left",
        )
    # Unregistering on shutdown removes the base without waiting for a timeout.
    wait_for(
        lambda: not cluster.capabilities(key).json()["supported_models"],
        "a stopped worker stayed registered",
    )
    session = httpx.post(
        f"{cluster.url}/api/v1/create_session", headers={"x-api-key": key}, timeout=2
    ).json()["session_id"]
    response = httpx.post(
        f"{cluster.url}/api/v1/create_sampling_session",
        headers={"x-api-key": key},
        json={"session_id": session, "sampling_session_seq_id": 0, "base_model": "mock"},
        timeout=2,
    )
    assert response.status_code == 400


def test_view_survives_a_lost_stream(cluster: Cluster) -> None:
    # The worker registered while the server was streaming, so after the stream
    # is lost only the resync scan keeps it in the view.
    assert cluster.psql("terminate_walsender") == "t", "the server must stream from one slot"
    key = cluster.key("after-resync")
    assert cluster.capabilities(key).json()["supported_models"], "the resync scan lost the worker"


def test_slot_releases_wal_of_unpublished_writes(cluster: Cluster) -> None:
    # Writes to unpublished tables reach the server only as keepalives; if those
    # are not acked, the slot pins WAL until the disk fills.
    cluster.psql("insert_org", org="unpublished")
    lsn = cluster.psql("wal_insert_lsn")
    # The server sends acks every second.
    wait_for(
        lambda: cluster.psql("slot_confirmed", lsn=lsn) == "t", f"the slot never confirmed {lsn}"
    )


@pytest.mark.parametrize("server_env", [{"METRL_SWEEP__INTERVAL": "1"}])
def test_dead_worker_expires_and_sweeps(cluster: Cluster, tmp_path: Path) -> None:
    """A worker killed without unregistering blocks conflicting bases only until
    its liveness TTL passes, then disappears from capabilities and lets other
    revisions or limits register on any address; sweeps later delete its row."""
    key = cluster.key("expiry")
    dead_addr = cluster.worker_env["METRL_GRPC_ADDR"]
    config = Path(cluster.worker_env["METRL_CONFIG"]).read_text()
    bases = '[[bases]]\nname = "mock"\n'
    assert bases in config, "the worker config must list the mock base"
    other_config = tmp_path / "other.toml"
    other_config.write_text(config.replace(bases, bases + "max_context_length = 64\n"))
    other_port, other_system = free_ports(2)
    other_env = cluster.worker_env | {
        "METRL_CONFIG": str(other_config),
        "METRL_GRPC_ADDR": f"127.0.0.1:{other_port}",
        "METRL_SYSTEM_ADDR": f"127.0.0.1:{other_system}",
    }
    other_log = tmp_path / "other.log"

    def other_refused() -> bool:
        try:
            metrics = cluster.metrics(f"http://127.0.0.1:{other_system}/metrics")
        except httpx.TransportError:
            return False
        return metrics.get('metrl_worker_registrations_total{status="rejected"}', 0) >= 1

    # Kill without unregistering, leaving its row live until `alive_until`.
    cluster.worker.kill()
    cluster.worker.wait()
    with ExitStack() as stack:
        spawn(stack, [WORKER], other_env, stack.enter_context(other_log.open("wb")))
        wait_for(
            other_refused,
            "a conflicting worker was admitted before the dead worker expired",
        )
        # Backdate past the 30s TTL; the dead row stops blocking `other` and
        # disappears from capabilities without restarting on `dead_addr`.
        cluster.psql("backdate_worker", addr=dead_addr, age="29")
        expected = [
            {
                "model_name": "mock",
                "max_context_length": 64,
                "trainable": True,
                "sampleable": True,
            }
        ]
        wait_for(
            lambda: cluster.capabilities(key).json()["supported_models"] == expected,
            "the conflicting worker never joined after the dead worker expired",
            timeout=15,
        )
        assert dead_addr in cluster.psql("worker_addrs").splitlines(), (
            "the dead worker row was swept before its 10-minute grace"
        )
        # A CDC resync scan while the expired row still sits in Postgres must
        # keep it hidden and keep the replacement worker live.
        (metrics_url,) = cluster.server_metrics_urls
        resyncs = cluster.metrics(metrics_url)["metrl_cdc_resyncs_total"]
        assert cluster.psql("terminate_walsender") == "t"
        wait_for(
            lambda: cluster.metrics(metrics_url)["metrl_cdc_resyncs_total"] > resyncs,
            "the view never resynced after its walsender terminated",
            timeout=15,
        )
        assert cluster.capabilities(key).json()["supported_models"] == expected, (
            "resync scan revived the expired worker or lost the live one"
        )
        # Once past the 10-minute grace, sweeps delete the dead row.
        cluster.psql("backdate_worker", addr=dead_addr, age="610")
        wait_for(
            lambda: dead_addr not in cluster.psql("worker_addrs").splitlines(),
            "sweeps never deleted the expired worker row",
            timeout=15,
        )


def test_trainer_placement_balances_concurrent_models_and_reuses_ended_slots(
    cluster: Cluster, tmp_path: Path
) -> None:
    """Four concurrent training models across four trainers land one per
    trainer instead of colliding on rendezvous hashes; ending one session frees
    its trainer for the next model; a second wave of four fills 2 per trainer;
    killing one trainer fails its two models over onto two distinct survivors."""
    extra_workers: list[tuple[str, subprocess.Popen[bytes]]] = []
    with ExitStack() as stack:
        for idx in range(3):
            grpc_port, system_port = free_ports(2)
            addr = f"127.0.0.1:{grpc_port}"
            env = cluster.worker_env | {
                "METRL_GRPC_ADDR": addr,
                "METRL_SYSTEM_ADDR": f"127.0.0.1:{system_port}",
            }
            log = stack.enter_context((tmp_path / f"worker-{idx + 2}.log").open("wb"))
            proc = spawn(stack, [WORKER], env, log)
            extra_workers.append((addr, proc))

        expected_addrs = {
            cluster.worker_env["METRL_GRPC_ADDR"],
            *(addr for addr, _ in extra_workers),
        }
        wait_for(
            lambda: expected_addrs.issubset(set(cluster.psql("worker_addrs").splitlines())),
            "all four trainer workers never registered",
            timeout=15,
        )
        # Create org keys after all four workers registered; `cluster.key` waits
        # for CDC to deliver the key, so the server's view holds all four workers.
        alpha = {"X-API-Key": cluster.key("alpha")}
        beta = {"X-API-Key": cluster.key("beta")}

        client = stack.enter_context(httpx.Client(base_url=cluster.url, timeout=30))
        sessions = [
            (
                alpha,
                client.post("/api/v1/create_session", headers=alpha).json()["session_id"],
            ),
            (
                alpha,
                client.post("/api/v1/create_session", headers=alpha).json()["session_id"],
            ),
            (
                beta,
                client.post("/api/v1/create_session", headers=beta).json()["session_id"],
            ),
            (
                beta,
                client.post("/api/v1/create_session", headers=beta).json()["session_id"],
            ),
        ]

        # Phase 1: create four models across two orgs and dispatch their first
        # forward_backward concurrently so all four pick trainers simultaneously.
        wave1 = [create(client, headers, sid, 0) for headers, sid in sessions]
        wave1_reqs = [
            (headers, submit(client, headers, model, 1))
            for (headers, _), model in zip(sessions, wave1, strict=True)
        ]
        for headers, req_id in wave1_reqs:
            outcome(client, headers, req_id)

        wave1_workers = [cluster.psql("model_worker", model=m) for m in wave1]
        assert all(wave1_workers), f"expected all models to record a trainer, got {wave1_workers}"
        assert sorted(Counter(wave1_workers).values()) == [1, 1, 1, 1], (
            f"expected 4 concurrent models to spread [1, 1, 1, 1], got {wave1_workers}"
        )

        # Phase 2: end the first session, wait until its model releases its
        # trainer, then start a new model; it must refill that vacated trainer.
        ended_headers, ended_session = sessions[0]
        vacated_worker = wave1_workers[0]
        resp = client.post(f"/api/v1/sessions/{ended_session}/finish", headers=ended_headers)
        assert resp.status_code == 200
        wait_for(
            lambda: cluster.psql("model_worker", model=wave1[0]) == "",
            "ended model never released its trainer",
            timeout=15,
        )

        refill_session = client.post("/api/v1/create_session", headers=alpha).json()["session_id"]
        refill_model = create(client, alpha, refill_session, 0)
        outcome(client, alpha, submit(client, alpha, refill_model, 1))
        refill_worker = cluster.psql("model_worker", model=refill_model)
        assert refill_worker == vacated_worker, (
            f"expected replacement model to fill vacated trainer {vacated_worker}, "
            f"got {refill_worker}"
        )

        # Phase 3: four more concurrent models bring the cluster to 8 active
        # models, spreading evenly [2, 2, 2, 2] across all four trainers.
        wave2_sessions = [
            (alpha, refill_session, 1),
            (alpha, sessions[1][1], 1),
            (beta, sessions[2][1], 1),
            (beta, sessions[3][1], 1),
        ]
        wave2 = [create(client, headers, sid, seq) for headers, sid, seq in wave2_sessions]
        wave2_reqs = [
            (headers, submit(client, headers, model, 1))
            for (headers, _, _), model in zip(wave2_sessions, wave2, strict=True)
        ]
        for headers, req_id in wave2_reqs:
            outcome(client, headers, req_id)

        active_entries = [
            (alpha, refill_model),
            (alpha, wave1[1]),
            (beta, wave1[2]),
            (beta, wave1[3]),
            *(
                (headers, model)
                for (headers, _, _), model in zip(wave2_sessions, wave2, strict=True)
            ),
        ]
        active_workers = [cluster.psql("model_worker", model=m) for _, m in active_entries]
        assert sorted(Counter(active_workers).values()) == [2, 2, 2, 2], (
            f"expected 8 active models to spread [2, 2, 2, 2], got {active_workers}"
        )

        # Phase 4: stop one trainer cleanly and dispatch seq 2 across all 8
        # models concurrently; the 6 models on live survivors stay put while
        # the 2 models from the stopped trainer fail over onto two distinct
        # survivors ([2, 3, 3], never [2, 2, 4]).
        stopped_addr, stopped_proc = extra_workers[0]
        stopped_proc.terminate()
        stopped_proc.wait(timeout=10)
        wait_for(
            lambda: stopped_addr not in cluster.psql("worker_addrs").splitlines(),
            "stopped trainer never unregistered",
            timeout=15,
        )
        # Advance CDC past the worker removal before dispatching seq 2.
        cluster.key("failover-sync")

        failover_reqs = [
            (headers, submit(client, headers, model, 2)) for headers, model in active_entries
        ]
        for headers, req_id in failover_reqs:
            outcome(client, headers, req_id)

        failover_workers = [cluster.psql("model_worker", model=m) for _, m in active_entries]
        stayed = sum(
            before == after for before, after in zip(active_workers, failover_workers, strict=True)
        )
        assert stayed == 6, (
            f"expected the 6 models on surviving trainers to stay put, got {stayed} "
            f"(before={active_workers}, after={failover_workers})"
        )
        assert sorted(Counter(failover_workers).values()) == [2, 3, 3], (
            f"expected the 2 failing-over models to spread onto two distinct survivors "
            f"[2, 3, 3], got {failover_workers}"
        )


def _write_safetensors(path: Path, shapes: dict[str, list[int]]) -> None:
    """Writes a header-only `.safetensors` fixture whose header declares `shapes`."""
    header: dict[str, object] = {}
    offset = 0
    for name, shape in shapes.items():
        header[name] = {
            "dtype": "BF16",
            "shape": shape,
            "data_offsets": [offset, offset],
        }
    raw_header = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(raw_header)) + raw_header)


def _hf_base_config(
    tmp_path: Path,
    ckpt_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    name: str = "test/moe",
) -> BaseConfig:
    for key in list(os.environ):
        if key.startswith("METRL_"):
            monkeypatch.delenv(key, raising=False)
    toml_path = tmp_path / "worker.toml"
    toml_path.write_text(
        "\n".join(
            [
                'grpc_addr = "127.0.0.1:7590"',
                'system_addr = "127.0.0.1:7591"',
                'servers = ["http://127.0.0.1:7581"]',
                "max_engine_calls = 1",
                "[engine]",
                'name = "mock"',
                "[object]",
                f'url = "file://{tmp_path.as_posix()}"',
                "[[bases]]",
                f'name = "{name}"',
                f'path = "{ckpt_dir.as_posix()}"',
                'roles = ["trainer"]',
            ]
        ),
        encoding="utf-8",
    )
    return Config.load(str(toml_path)).bases[0]


def _make_hf_checkpoint(
    tmp_path: Path,
    *,
    config: dict[str, object],
    shards: dict[str, dict[str, list[int]]],
    index: dict[str, str] | None = None,
) -> Path:
    ckpt_dir = tmp_path / "ckpt"
    ckpt_dir.mkdir(exist_ok=True)
    (ckpt_dir / "config.json").write_text(json.dumps(config), encoding="utf-8")
    for shard_name, shapes in shards.items():
        _write_safetensors(ckpt_dir / shard_name, shapes)
    if index is not None:
        (ckpt_dir / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": index}),
            encoding="utf-8",
        )
    return ckpt_dir


def _moe_config(
    *,
    hidden_size: int = 32,
    num_experts: int | None = 4,
    num_layers: int = 1,
    vlm: bool = False,
) -> dict[str, object]:
    text: dict[str, object] = {
        "vocab_size": 128,
        "hidden_size": hidden_size,
        "num_hidden_layers": num_layers,
        "max_position_embeddings": 2048,
    }
    if num_experts is not None:
        text["num_experts"] = num_experts
    if vlm:
        return {
            "model_type": "qwen4_moe",
            "tie_word_embeddings": True,
            "text_config": text,
        }
    return {"model_type": "qwen3_moe", "tie_word_embeddings": False, **text}


def _valid_moe_tensors(
    *,
    prefix: str = "model.layers.0",
    experts: int = 4,
    hidden_size: int = 32,
    inter: int = 12,
    tied_head: bool = False,
) -> dict[str, list[int]]:
    tensors: dict[str, list[int]] = {
        f"{prefix}.self_attn.q_proj.weight": [48, hidden_size],
        f"{prefix}.mlp.shared_expert.down_proj.weight": [hidden_size, inter],
        f"{prefix}.mlp.experts.gate_up_proj": [experts, 2 * inter, hidden_size],
        f"{prefix}.mlp.experts.down_proj": [experts, hidden_size, inter],
    }
    if tied_head:
        embed_prefix = "model.language_model" if ".language_model." in prefix else "model"
        tensors[f"{embed_prefix}.embed_tokens.weight"] = [128, hidden_size]
    else:
        tensors["lm_head.weight"] = [128, hidden_size]
    return tensors


def _valid_unpacked_moe_tensors(
    *,
    prefix: str = "model.layers.0",
    experts: int = 4,
    hidden_size: int = 32,
    inter: int = 12,
    shared_expert: bool = False,
) -> dict[str, list[int]]:
    tensors: dict[str, list[int]] = {
        f"{prefix}.self_attn.q_proj.weight": [48, hidden_size],
        f"{prefix}.mlp.gate.weight": [experts, hidden_size],
        "lm_head.weight": [128, hidden_size],
    }
    for expert_id in range(experts):
        tensors[f"{prefix}.mlp.experts.{expert_id}.gate_proj.weight"] = [inter, hidden_size]
        tensors[f"{prefix}.mlp.experts.{expert_id}.up_proj.weight"] = [inter, hidden_size]
        tensors[f"{prefix}.mlp.experts.{expert_id}.down_proj.weight"] = [hidden_size, inter]
    if shared_expert:
        tensors[f"{prefix}.mlp.shared_expert.gate_proj.weight"] = [inter, hidden_size]
        tensors[f"{prefix}.mlp.shared_expert.up_proj.weight"] = [inter, hidden_size]
        tensors[f"{prefix}.mlp.shared_expert.down_proj.weight"] = [hidden_size, inter]
        tensors[f"{prefix}.mlp.shared_expert_gate.weight"] = [1, hidden_size]
    return tensors


# Catches 3-D packed MoE discovery regressions: VLM layer prefixes, asymmetric
# `[E, out, in]` dimension mapping, shared_expert, and tied embed_tokens unembed.
def test_inspect_packed_3d_moe_vlm_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ckpt = _make_hf_checkpoint(
        tmp_path,
        config=_moe_config(hidden_size=32, num_experts=4, vlm=True),
        shards={
            "model.safetensors": _valid_moe_tensors(
                prefix="model.language_model.layers.0",
                experts=4,
                hidden_size=32,
                inter=12,
                tied_head=True,
            )
        },
    )
    base_cfg = _hf_base_config(tmp_path, ckpt, monkeypatch)
    spec = inspect_hf_base(base_cfg, ckpt, max_lora_rank=16, unembed_lora=True)

    assert spec.layer_prefix == "model.language_model.layers"
    modules = spec.base.lora_modules
    assert set(modules) == {
        "model.language_model.layers.0.self_attn.q_proj",
        "model.language_model.layers.0.mlp.shared_expert.down_proj",
        "model.language_model.layers.0.mlp.experts.gate_up_proj",
        "model.language_model.layers.0.mlp.experts.down_proj",
        "lm_head",
    }
    gate_up = modules["model.language_model.layers.0.mlp.experts.gate_up_proj"]
    assert (gate_up.input_dims, gate_up.output_dims, gate_up.group, gate_up.num_experts) == (
        32,
        24,
        "mlp",
        4,
    )
    down = modules["model.language_model.layers.0.mlp.experts.down_proj"]
    assert (down.input_dims, down.output_dims, down.group, down.num_experts) == (
        12,
        32,
        "mlp",
        4,
    )
    shared = modules["model.language_model.layers.0.mlp.shared_expert.down_proj"]
    assert (shared.input_dims, shared.output_dims, shared.group, shared.num_experts) == (
        12,
        32,
        "mlp",
        0,
    )
    q_proj = modules["model.language_model.layers.0.self_attn.q_proj"]
    assert (q_proj.input_dims, q_proj.output_dims, q_proj.group, q_proj.num_experts) == (
        32,
        48,
        "attn",
        0,
    )
    head = modules["lm_head"]
    assert (head.input_dims, head.output_dims, head.group, head.num_experts) == (
        32,
        128,
        "unembed",
        0,
    )


@pytest.mark.parametrize("shared_expert", [False, True])
def test_inspect_unpacked_per_expert_moe_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, shared_expert: bool
) -> None:
    tensors = {
        **_valid_unpacked_moe_tensors(
            prefix="model.layers.0",
            experts=4,
            hidden_size=32,
            inter=12,
            shared_expert=shared_expert,
        ),
        **_valid_unpacked_moe_tensors(
            prefix="model.layers.1",
            experts=4,
            hidden_size=32,
            inter=12,
            shared_expert=shared_expert,
        ),
    }
    ckpt = _make_hf_checkpoint(
        tmp_path,
        config=_moe_config(hidden_size=32, num_experts=4, num_layers=2),
        shards={"model.safetensors": tensors},
    )
    base_cfg = _hf_base_config(tmp_path, ckpt, monkeypatch)
    spec = inspect_hf_base(base_cfg, ckpt, max_lora_rank=16, unembed_lora=True)

    assert spec.layer_prefix == "model.layers"
    modules = spec.base.lora_modules
    expected_keys = {"lm_head"}
    for layer in (0, 1):
        expected_keys.update(
            {
                f"model.layers.{layer}.self_attn.q_proj",
                f"model.layers.{layer}.mlp.experts.gate_up_proj",
                f"model.layers.{layer}.mlp.experts.down_proj",
            }
        )
        if shared_expert:
            expected_keys.update(
                {
                    f"model.layers.{layer}.mlp.shared_expert.gate_proj",
                    f"model.layers.{layer}.mlp.shared_expert.up_proj",
                    f"model.layers.{layer}.mlp.shared_expert.down_proj",
                }
            )
    assert set(modules) == expected_keys
    for layer in (0, 1):
        gate_up = modules[f"model.layers.{layer}.mlp.experts.gate_up_proj"]
        assert (gate_up.input_dims, gate_up.output_dims, gate_up.group, gate_up.num_experts) == (
            32,
            24,
            "mlp",
            4,
        )
        down = modules[f"model.layers.{layer}.mlp.experts.down_proj"]
        assert (down.input_dims, down.output_dims, down.group, down.num_experts) == (
            12,
            32,
            "mlp",
            4,
        )
        if shared_expert:
            shared_down = modules[f"model.layers.{layer}.mlp.shared_expert.down_proj"]
            assert (
                shared_down.input_dims,
                shared_down.output_dims,
                shared_down.group,
                shared_down.num_experts,
            ) == (12, 32, "mlp", 0)


@pytest.mark.parametrize(
    ("config", "tensors", "match"),
    [
        (
            _moe_config(num_experts=4),
            {
                key: value
                for key, value in _valid_unpacked_moe_tensors(experts=4).items()
                if key != "model.layers.0.mlp.experts.2.up_proj.weight"
            },
            r"expert 2 is missing projection\(s\): up_proj",
        ),
        (
            _moe_config(num_experts=None),
            {
                "model.layers.0.self_attn.q_proj.weight": [48, 32],
                "model.layers.0.mlp.experts.0.gate_proj.weight": [12, 32],
                "model.layers.0.mlp.experts.0.up_proj.weight": [12, 32],
                "model.layers.0.mlp.experts.0.down_proj.weight": [32, 12],
                "model.layers.0.mlp.experts.2.gate_proj.weight": [12, 32],
                "model.layers.0.mlp.experts.2.up_proj.weight": [12, 32],
                "model.layers.0.mlp.experts.2.down_proj.weight": [32, 12],
                "lm_head.weight": [128, 32],
            },
            "non-contiguous expert IDs",
        ),
        (
            _moe_config(num_experts=None),
            _valid_unpacked_moe_tensors(experts=1),
            "expected >= 2",
        ),
        (
            _moe_config(num_experts=8),
            _valid_unpacked_moe_tensors(experts=4),
            "has 4 experts, expected 8",
        ),
        (
            _moe_config(num_experts=4),
            {
                **_valid_unpacked_moe_tensors(experts=4, inter=12),
                "model.layers.0.mlp.experts.1.up_proj.weight": [16, 32],
            },
            "mismatched expert intermediate dims",
        ),
        (
            _moe_config(num_experts=4),
            {
                **_valid_unpacked_moe_tensors(experts=4, hidden_size=32, inter=12),
                "model.layers.0.mlp.experts.0.gate_proj.weight": [32, 12],
            },
            r"expected \[inter, hidden_size=32\]",
        ),
        (
            _moe_config(num_experts=4),
            {
                **_valid_unpacked_moe_tensors(experts=4, hidden_size=32, inter=12),
                "model.layers.0.mlp.experts.0.down_proj.weight": [12, 32],
            },
            r"expected \[hidden_size=32, inter\]",
        ),
        (
            _moe_config(num_experts=4),
            {
                **_valid_unpacked_moe_tensors(experts=4),
                "model.layers.0.mlp.experts.0.gate_proj": [12, 32],
            },
            "unsupported unpacked MoE tensor",
        ),
        (
            _moe_config(num_experts=4),
            {
                **_valid_unpacked_moe_tensors(experts=4),
                "model.layers.0.mlp.experts.0.gate_proj.weight": [1, 12, 32],
            },
            "expected 2-D",
        ),
        (
            _moe_config(num_experts=4),
            {
                **_valid_unpacked_moe_tensors(experts=4),
                "model.layers.0.mlp.experts.0.w1.weight": [12, 32],
            },
            "unsupported unpacked MoE tensor",
        ),
        (
            _moe_config(num_experts=4),
            {
                **_valid_unpacked_moe_tensors(experts=4),
                "model.layers.0.mlp.experts.0.gate_proj.bias": [12],
            },
            "unsupported unpacked MoE tensor",
        ),
        (
            _moe_config(num_experts=4),
            {
                **_valid_unpacked_moe_tensors(experts=4),
                "model.layers.0.mlp.experts.00.gate_proj.weight": [12, 32],
            },
            "invalid unpacked MoE expert id",
        ),
        (
            _moe_config(num_experts=4),
            {
                **_valid_moe_tensors(experts=4),
                **_valid_unpacked_moe_tensors(experts=4),
            },
            "mixes packed 3-D and unpacked per-expert tensors",
        ),
        (
            _moe_config(num_experts=None, num_layers=2),
            {
                **_valid_moe_tensors(prefix="model.layers.0", experts=4),
                **_valid_unpacked_moe_tensors(prefix="model.layers.1", experts=8),
            },
            "mixes MoE expert counts across layers",
        ),
        (
            _moe_config(num_experts=4),
            {
                "model.layers.0.self_attn.q_proj.weight": [48, 32],
                "model.layers.0.mlp.experts.gate_proj": [4, 12, 32],
                "model.layers.0.mlp.experts.down_proj": [4, 32, 12],
                "lm_head.weight": [128, 32],
            },
            "unfused 3-D MoE",
        ),
        (
            _moe_config(num_experts=4),
            {
                "model.layers.0.self_attn.q_proj.weight": [48, 32],
                "model.layers.0.mlp.experts.up_proj.weight": [4, 12, 32],
                "lm_head.weight": [128, 32],
            },
            "unfused 3-D MoE",
        ),
        (
            _moe_config(num_experts=4),
            {
                "model.layers.0.self_attn.q_proj.weight": [48, 32],
                "model.layers.0.mlp.experts.gate_up_proj.weight": [24, 32],
                "lm_head.weight": [128, 32],
            },
            "expected 3-D",
        ),
        (
            _moe_config(num_experts=None),
            {
                "model.layers.0.self_attn.q_proj.weight": [48, 32],
                "model.layers.0.mlp.experts.gate_up_proj": [1, 24, 32],
                "model.layers.0.mlp.experts.down_proj": [1, 32, 12],
                "lm_head.weight": [128, 32],
            },
            "expected >= 2",
        ),
        (
            _moe_config(num_experts=4),
            {
                **_valid_moe_tensors(experts=4),
                "model.layers.0.mlp.shared_experts.down_proj.weight": [32, 12],
            },
            "plural mlp.shared_experts",
        ),
        (
            _moe_config(num_experts=8),
            _valid_moe_tensors(experts=4),
            "has 4 experts, expected 8",
        ),
        (
            _moe_config(num_experts=4),
            {
                "model.layers.0.self_attn.q_proj.weight": [48, 32],
                "lm_head.weight": [128, 32],
            },
            "configures 4 experts",
        ),
        (
            _moe_config(num_experts=4),
            {
                "model.layers.0.self_attn.q_proj.weight": [48, 32],
                "model.layers.0.mlp.experts.gate_up_proj": [4, 24, 32],
                "lm_head.weight": [128, 32],
            },
            "missing packed expert tensor",
        ),
        (
            _moe_config(num_experts=None),
            {
                "model.layers.0.self_attn.q_proj.weight": [48, 32],
                "model.layers.0.mlp.experts.gate_up_proj": [4, 24, 32],
                "model.layers.0.mlp.experts.down_proj": [6, 32, 12],
                "lm_head.weight": [128, 32],
            },
            "mixes expert counts",
        ),
        (
            _moe_config(num_experts=4),
            {
                "model.layers.0.self_attn.q_proj.weight": [48, 32],
                "model.layers.0.mlp.experts.gate_up_proj": [4, 25, 32],
                "model.layers.0.mlp.experts.down_proj": [4, 32, 12],
                "lm_head.weight": [128, 32],
            },
            "mismatched expert intermediate dims",
        ),
        (
            _moe_config(num_experts=None),
            {
                **_valid_moe_tensors(prefix="model.layers.0", experts=4),
                **_valid_moe_tensors(prefix="model.layers.1", experts=8),
            },
            "mixes MoE expert counts across layers",
        ),
    ],
)
def test_inspect_rejects_invalid_moe_layouts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    config: dict[str, object],
    tensors: dict[str, list[int]],
    match: str,
) -> None:
    ckpt = _make_hf_checkpoint(tmp_path, config=config, shards={"model.safetensors": tensors})
    base_cfg = _hf_base_config(tmp_path, ckpt, monkeypatch)
    with pytest.raises(ValueError, match=match):
        inspect_hf_base(base_cfg, ckpt, max_lora_rank=16, unembed_lora=True)


# Catches transposed `[E, in, out]` 3-D MoE checkpoints, including the case
# where `2 * inter == hidden_size` makes `gate_up_proj` square on axes 1 and 2.
@pytest.mark.parametrize(
    ("hidden_size", "gate_up_shape", "down_shape"),
    [
        # gate_up_proj transposed `[E, hidden_size, 2*inter]`.
        (32, [4, 32, 24], [4, 32, 12]),
        # `2 * inter == hidden_size == 16` so gate_up_proj is `[4, 16, 16]`;
        # down_proj `[4, 8, 16]` catches `[E, in, out]` transposition.
        (16, [4, 16, 16], [4, 8, 16]),
    ],
)
def test_inspect_rejects_transposed_3d_moe_axes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    hidden_size: int,
    gate_up_shape: list[int],
    down_shape: list[int],
) -> None:
    ckpt = _make_hf_checkpoint(
        tmp_path,
        config=_moe_config(hidden_size=hidden_size, num_experts=4),
        shards={
            "model.safetensors": {
                "model.layers.0.self_attn.q_proj.weight": [hidden_size, hidden_size],
                "model.layers.0.mlp.experts.gate_up_proj": gate_up_shape,
                "model.layers.0.mlp.experts.down_proj": down_shape,
                "lm_head.weight": [128, hidden_size],
            }
        },
    )
    base_cfg = _hf_base_config(tmp_path, ckpt, monkeypatch)
    with pytest.raises(ValueError, match=r"expected \[E,"):
        inspect_hf_base(base_cfg, ckpt, max_lora_rank=16, unembed_lora=True)


# Catches silent overwrites from colliding `foo` / `foo.weight` module paths or
# duplicate tensor names across safetensors shards.
def test_inspect_rejects_duplicate_modules_and_tensors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    same_shard_dir = tmp_path / "same"
    same_shard_dir.mkdir()
    tensors = _valid_moe_tensors()
    tensors["model.layers.0.mlp.experts.gate_up_proj.weight"] = [4, 24, 32]
    ckpt_same = _make_hf_checkpoint(
        same_shard_dir,
        config=_moe_config(num_experts=4),
        shards={"model.safetensors": tensors},
    )
    same_cfg = _hf_base_config(same_shard_dir, ckpt_same, monkeypatch)
    with pytest.raises(ValueError, match="duplicate LoRA module"):
        inspect_hf_base(same_cfg, ckpt_same, max_lora_rank=16, unembed_lora=True)

    multi_shard_dir = tmp_path / "multi"
    multi_shard_dir.mkdir()
    shard_a = _valid_moe_tensors()
    shard_b = {
        "model.layers.0.self_attn.q_proj.weight": [48, 32],
        "model.layers.0.self_attn.k_proj.weight": [48, 32],
    }
    ckpt_multi = _make_hf_checkpoint(
        multi_shard_dir,
        config=_moe_config(num_experts=4),
        shards={"a.safetensors": shard_a, "b.safetensors": shard_b},
        index={
            **dict.fromkeys(shard_a, "a.safetensors"),
            "model.layers.0.self_attn.k_proj.weight": "b.safetensors",
        },
    )
    multi_cfg = _hf_base_config(multi_shard_dir, ckpt_multi, monkeypatch)
    with pytest.raises(ValueError, match="duplicate tensor"):
        inspect_hf_base(multi_cfg, ckpt_multi, max_lora_rank=16, unembed_lora=True)


def _kl0_spec(
    *,
    arch: str = "qwen3",
    lora_modules: dict[str, LoraModule] | None = None,
    text_config: dict[str, object] | None = None,
    raw_config: dict[str, object] | None = None,
) -> HFModelSpec:
    modules = (
        lora_modules
        if lora_modules is not None
        else {
            "model.layers.0.self_attn.q_proj": LoraModule(1024, 1024, "attn"),
            "model.layers.0.mlp.gate_proj": LoraModule(1024, 3072, "mlp"),
            "lm_head": LoraModule(1024, 151936, "unembed"),
        }
    )
    text: dict[str, object] = (
        text_config
        if text_config is not None
        else {
            "model_type": arch,
            "vocab_size": 151936,
            "hidden_size": 1024,
            "num_hidden_layers": 28,
            "use_sliding_window": False,
            "sliding_window": 4096,
            "hidden_act": "silu",
        }
    )
    raw = raw_config if raw_config is not None else text
    base = Base(
        name="Qwen/Test",
        revision="rev",
        arch=arch,
        tokenizer_id="Qwen/Test",
        max_context_length=4096,
        max_lora_rank=64,
        lora_modules=modules,
    )
    return HFModelSpec(
        base=base,
        path=Path("/tmp/test"),
        vocab_size=151936,
        hidden_size=1024,
        num_layers=28,
        tie_word_embeddings=True,
        layer_prefix="model.layers",
        config=raw,
        text_config=text,
    )


def test_validate_kl0_base_accepts_supported_families() -> None:
    validate_kl0_base(_kl0_spec())
    validate_kl0_base(_kl0_spec(text_config={"use_sliding_window": True, "sliding_window": None}))
    validate_kl0_base(
        _kl0_spec(
            arch="qwen3_moe",
            lora_modules={
                "model.layers.0.mlp.experts.gate_up_proj": LoraModule(
                    1024, 2048, "mlp", num_experts=8
                ),
            },
            text_config={
                "n_group": 1,
                "topk_group": 1,
                "scoring_func": "SoftMax",
                "hidden_act": "SiLU",
            },
        )
    )
    validate_kl0_base(
        _kl0_spec(
            arch="qwen4_moe_text",
            lora_modules={
                "model.layers.0.linear_attn.in_proj_qkv": LoraModule(1024, 2048, "attn"),
                "model.layers.0.mlp.experts.gate_up_proj": LoraModule(
                    1024, 2048, "mlp", num_experts=8
                ),
            },
            text_config={
                "linear_conv_kernel_dim": 4,
                "linear_conv_bias": False,
                "indexer_kv_heads": 1,
                "layer_types": ["linear_attention", "indexed_attention"],
            },
        )
    )


@pytest.mark.parametrize(
    ("spec", "pattern"),
    [
        (_kl0_spec(raw_config={"quantization_config": {"quant_method": "fp8"}}), "quantized"),
        (
            _kl0_spec(
                raw_config={"quantization_config": {"quant_method": "fp8"}},
                text_config={"quantization_config": {}},
            ),
            "quantized",
        ),
        (_kl0_spec(text_config={"qk_nope_head_dim": 128}), "MLA"),
        (_kl0_spec(text_config={"attn_logit_softcapping": 50.0}), "attn_logit_softcapping"),
        (_kl0_spec(text_config={"final_logit_softcapping": 30.0}), "final_logit_softcapping"),
        (_kl0_spec(arch="mistral", text_config={"sliding_window": 4096}), "sliding-window"),
        (
            _kl0_spec(
                arch="gemma3",
                text_config={"layer_types": ["sliding_attention", "full_attention"]},
            ),
            "sliding-window",
        ),
        (
            _kl0_spec(arch="gemma2", text_config={"hidden_activation": "gelu_pytorch_tanh"}),
            "SiLU",
        ),
        (_kl0_spec(text_config={"hidden_act": "gelu"}), "SiLU"),
        (
            _kl0_spec(
                arch="qwen3_moe",
                lora_modules={
                    "model.layers.0.mlp.experts.gate_up_proj": LoraModule(
                        1024, 2048, "mlp", num_experts=8
                    ),
                },
                text_config={"n_group": 4},
            ),
            "grouped MoE routing",
        ),
        (
            _kl0_spec(
                arch="qwen3_moe",
                lora_modules={
                    "model.layers.0.mlp.experts.gate_up_proj": LoraModule(
                        1024, 2048, "mlp", num_experts=8
                    ),
                },
                text_config={"scoring_func": "sigmoid"},
            ),
            "scoring_func",
        ),
        (
            _kl0_spec(
                arch="qwen3_moe",
                lora_modules={
                    "model.layers.0.mlp.experts.gate_up_proj": LoraModule(
                        1024, 2048, "mlp", num_experts=8
                    ),
                },
                text_config={"use_expert_bias": True},
            ),
            "bias",
        ),
        (
            _kl0_spec(
                arch="qwen3_5_moe_text",
                lora_modules={
                    "model.layers.0.linear_attn.in_proj_qkv": LoraModule(1024, 2048, "attn"),
                },
                text_config={"linear_conv_kernel_dim": 3},
            ),
            "linear_conv_kernel_dim=4",
        ),
        (
            _kl0_spec(
                arch="qwen3_5_moe_text",
                lora_modules={
                    "model.layers.0.linear_attn.in_proj_qkv": LoraModule(1024, 2048, "attn"),
                },
                text_config={"linear_conv_bias": True},
            ),
            "conv bias",
        ),
        (
            _kl0_spec(
                arch="qwen3_5_moe_text",
                lora_modules={"model.layers.0.self_attn.q_proj": LoraModule(1024, 1024, "attn")},
                text_config={"linear_conv_kernel_dim": 3},
            ),
            "linear_conv_kernel_dim=4",
        ),
        (_kl0_spec(arch="qwen4_moe", text_config={"indexer_kv_heads": 2}), "indexer_kv_heads=1"),
        (_kl0_spec(arch="qwen4_moe", text_config={"index_n_kv_heads": 2}), "index_n_kv_heads=1"),
    ],
)
def test_validate_kl0_base_rejects_unsupported_configs(spec: HFModelSpec, pattern: str) -> None:
    with pytest.raises(ValueError, match=pattern):
        validate_kl0_base(spec)


def test_index_safetensors_shards_supports_unindexed_and_indexed_layouts(tmp_path: Path) -> None:
    unindexed = tmp_path / "unindexed"
    unindexed.mkdir()
    _write_safetensors(unindexed / "weights-a.safetensors", {"a.weight": [4, 4]})
    _write_safetensors(unindexed / "weights-b.safetensors", {"b.weight": [4, 4]})
    assert index_safetensors_shards(unindexed) == {
        "a.weight": unindexed / "weights-a.safetensors",
        "b.weight": unindexed / "weights-b.safetensors",
    }

    indexed = tmp_path / "indexed"
    indexed.mkdir()
    _write_safetensors(indexed / "shard-00001.safetensors", {"w.weight": [4, 4]})
    (indexed / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"w.weight": "shard-00001.safetensors"}}),
        encoding="utf-8",
    )
    assert index_safetensors_shards(indexed) == {"w.weight": indexed / "shard-00001.safetensors"}

    # HF Hub snapshot layout: leaf symlink pointing to `../../blobs/<sha256>` is allowed.
    blobs = tmp_path / "blobs"
    blobs.mkdir()
    blob_file = blobs / "deadbeef"
    _write_safetensors(blob_file, {"hub.weight": [4, 4]})
    hub_snap = tmp_path / "snapshots" / "rev1"
    hub_snap.mkdir(parents=True)
    hub_link = hub_snap / "model-00001-of-00001.safetensors"
    hub_link.symlink_to(blob_file)
    (hub_snap / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"hub.weight": "model-00001-of-00001.safetensors"}}),
        encoding="utf-8",
    )
    assert index_safetensors_shards(hub_snap) == {"hub.weight": hub_link}

    # Path traversal via `..`, absolute paths, or symlinked parent directory must fail.
    outside = tmp_path / "outside.safetensors"
    _write_safetensors(outside, {"x.weight": [4, 4]})
    for name, bad_rel in (
        ("dotdot", "../outside.safetensors"),
        ("abs", str(outside)),
    ):
        bad_dir = tmp_path / f"bad_{name}"
        bad_dir.mkdir()
        (bad_dir / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {"x.weight": bad_rel}}),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="outside"):
            index_safetensors_shards(bad_dir)

    escape_target = tmp_path / "escape_dir"
    escape_target.mkdir()
    _write_safetensors(escape_target / "s.safetensors", {"e.weight": [4, 4]})
    bad_sym = tmp_path / "bad_symdir"
    bad_sym.mkdir()
    (bad_sym / "sub").symlink_to(escape_target)
    (bad_sym / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"e.weight": "sub/s.safetensors"}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="escapes"):
        index_safetensors_shards(bad_sym)


def test_shipped_gpu_worker_configs_do_not_pin_kl0_incompatible_defaults() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    megatron_cfg = tomllib.loads((repo_root / "config/worker-megatron.toml").read_text())
    sglang_cfg = tomllib.loads((repo_root / "config/worker-sglang.toml").read_text())
    assert "cp_min_tokens" not in megatron_cfg["engine"]["megatron"]
    assert "lora_backend" not in sglang_cfg["engine"]["sglang"]


def _org_files(root: Path) -> set[Path]:
    orgs = root / "orgs"
    if not orgs.exists():
        return set()
    return {path.relative_to(root) for path in orgs.rglob("*") if path.is_file()}


@pytest.mark.parametrize("local_objects", [True])
def test_second_database_refuses_shared_object_store_and_preserves_files(
    cluster: Cluster, template: str, tmp_path: Path
) -> None:
    """A second database pointed at an object store owned by another cluster
    (or any database pointed at an unmarked store holding `orgs/` files) refuses
    to start and leaves every object untouched; removing the marker also blocks
    live sweeps until the marker is restored."""
    objects = cluster.object_dir
    assert objects is not None, "the cluster keeps objects in a local directory"
    marker = objects / "cluster"
    assert marker.is_file(), "cluster startup must stamp its cluster marker"
    cluster_id = marker.read_text().strip()

    alpha = {"x-api-key": cluster.key("alpha")}
    with httpx.Client(base_url=cluster.url, timeout=30) as http:
        session = http.post("/api/v1/create_session", headers=alpha).json()["session_id"]
        model = create(http, alpha, session, 0)
        run(http, alpha, model, range(1, 3))
        response = http.post(
            "/api/v1/save_weights",
            headers=alpha,
            json={"model_id": model, "seq_id": 3, "path": "keep"},
        )
        assert response.status_code == 200, response.text
        outcome(http, alpha, response.json()["request_id"])
    before = _org_files(objects)
    assert before, "cluster must have written objects under orgs/"

    other_db = f"metrl_test_{uuid.uuid4().hex[:12]}"
    psql("clone_database", ADMIN_DATABASE, name=other_db, template=template)
    with ExitStack() as stack:
        stack.callback(psql, "drop_database", ADMIN_DATABASE, name=other_db)
        stack.callback(psql, "terminate_walsender", other_db)

        def run_server_once(database: str) -> subprocess.CompletedProcess[str]:
            http_port, grpc_port, system_port = free_ports(3)
            env = os.environ | {
                "METRL_DATABASE_URL": database_url(database),
                "METRL_OBJECT__URL": objects.as_uri(),
                "METRL_OBJECT__SECRET_ACCESS_KEY": "metrl-dev-secret",
                "METRL_HTTP_ADDR": f"127.0.0.1:{http_port}",
                "METRL_GRPC_ADDR": f"127.0.0.1:{grpc_port}",
                "METRL_SYSTEM_ADDR": f"127.0.0.1:{system_port}",
                "METRL_SWEEP__INTERVAL": "1",
            }
            return subprocess.run(
                [SERVER],
                env=env,
                capture_output=True,
                text=True,
                timeout=15,
            )

        marked_err = run_server_once(other_db)
        assert marked_err.returncode != 0, "second database must refuse an owned object store"
        assert "belongs to cluster" in marked_err.stderr, marked_err.stderr
        assert _org_files(objects) == before, "refused server must leave every object intact"

        # Simulate a pre-marker bucket from an older cluster: both a fresh
        # database and a non-empty database must refuse automatic claiming.
        marker.unlink()
        for db_name in (other_db, cluster.database):
            unmarked_err = run_server_once(db_name)
            assert unmarked_err.returncode != 0, (
                "server must refuse an unmarked object store holding orgs/ files"
            )
            assert "without a cluster marker" in unmarked_err.stderr, unmarked_err.stderr
            assert not marker.exists(), "refused server must not write a cluster marker"
            assert _org_files(objects) == before, (
                "refused server must leave unmarked objects intact"
            )

        # Explicitly restoring the marker lets the owning database start and
        # sweep; removing the marker at runtime makes sweeps refuse and keep
        # unreferenced objects intact.
        marker.write_text(cluster_id)
        http_port, grpc_port, system_port = free_ports(3)
        owner_env = os.environ | {
            "METRL_DATABASE_URL": database_url(cluster.database),
            "METRL_OBJECT__URL": objects.as_uri(),
            "METRL_OBJECT__SECRET_ACCESS_KEY": "metrl-dev-secret",
            "METRL_HTTP_ADDR": f"127.0.0.1:{http_port}",
            "METRL_GRPC_ADDR": f"127.0.0.1:{grpc_port}",
            "METRL_SYSTEM_ADDR": f"127.0.0.1:{system_port}",
            "METRL_SWEEP__INTERVAL": "1",
        }
        owner_log = tmp_path / "owner-sweep.log"
        owner_proc = spawn(
            stack,
            [SERVER],
            owner_env,
            stack.enter_context(owner_log.open("wb")),
        )

        def owner_ready() -> bool:
            assert owner_proc.poll() is None, owner_log.read_text()
            try:
                resp = httpx.get(f"http://127.0.0.1:{system_port}/ready", timeout=1)
                return resp.status_code == 200
            except httpx.HTTPError:
                return False

        wait_for(owner_ready, "owning server never became ready after restoring marker")
        orphan_id = str(uuid.uuid4())
        orphan = objects.joinpath(
            "orgs", "alpha", "uploads", orphan_id, "adapter_model.safetensors"
        )
        orphan.parent.mkdir(parents=True)
        orphan.write_bytes(b"orphan")
        marker.unlink()
        cluster.age_objects()
        before_rejects = owner_log.read_text().count("object store ownership check failed")
        wait_for(
            lambda: (
                owner_log.read_text().count("object store ownership check failed") > before_rejects
            ),
            "runtime sweep did not reject missing cluster marker after aging",
        )
        assert orphan.is_file(), "refused runtime sweep must preserve unreferenced objects"
        assert before.issubset(_org_files(objects)), (
            "refused runtime sweep must preserve cluster files"
        )
        marker.write_text(cluster_id)
        wait_for(
            lambda: not orphan.exists(),
            "sweep did not resume deleting unreferenced objects after restoring marker",
        )


def test_second_database_refuses_shared_s3_object_store(cluster: Cluster, template: str) -> None:
    """Against S3/RustFS, a second database pointed at another cluster's owned
    prefix refuses to start."""
    other_db = f"metrl_test_{uuid.uuid4().hex[:12]}"
    psql("clone_database", ADMIN_DATABASE, name=other_db, template=template)
    with ExitStack() as stack:
        stack.callback(psql, "drop_database", ADMIN_DATABASE, name=other_db)
        stack.callback(psql, "terminate_walsender", other_db)
        http_port, grpc_port, system_port = free_ports(3)
        env = os.environ | {
            "METRL_DATABASE_URL": database_url(other_db),
            "METRL_OBJECT__URL": f"s3://metrl/tests/{cluster.database}",
            "METRL_OBJECT__SECRET_ACCESS_KEY": "metrl-dev-secret",
            "METRL_HTTP_ADDR": f"127.0.0.1:{http_port}",
            "METRL_GRPC_ADDR": f"127.0.0.1:{grpc_port}",
            "METRL_SYSTEM_ADDR": f"127.0.0.1:{system_port}",
        }
        result = subprocess.run(
            [SERVER],
            env=env,
            capture_output=True,
            text=True,
            timeout=15,
        )
        assert result.returncode != 0, "second database must refuse an owned S3 prefix"
        assert "belongs to cluster" in result.stderr, result.stderr
