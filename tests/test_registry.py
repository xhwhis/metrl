import hashlib
import subprocess
from contextlib import ExitStack
from pathlib import Path

import grpc
import httpx
import pytest
from conftest import SERVER, WORKER, Cluster, free_ports, spawn, wait_for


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
