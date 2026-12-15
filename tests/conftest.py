"""Shared E2E fixtures: real `metrl-server` and `metrl-worker` processes on a
fresh Postgres database per test."""

import itertools
import os
import random
import socket
import subprocess
import sys
import time
import uuid
from collections.abc import Callable, Iterator, Sequence
from contextlib import ExitStack, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import httpx
import pytest
from tinker import types
from tinker.types import external_weights_upload as upload_types

# `just bench` runs a release build instead.
SERVER = Path(os.environ.get("METRL_TEST_SERVER", "target/debug/metrl-server"))
WORKER = Path(sys.executable).with_name("metrl-worker")
BALANCER = Path(__file__).with_name("balancer.py")
SQL = Path(__file__).with_name("sql")
ADMIN_DATABASE = "postgres"


def psql_command(database: str, **variables: str) -> list[str]:
    options = ["-X", "-q", "-At", "-v", "ON_ERROR_STOP=1"]
    return [
        "psql",
        database_url(database),
        *options,
        *(f"--set={name}={value}" for name, value in variables.items()),
    ]


def psql(script: str, database: str, **variables: str) -> str:
    """Runs `tests/sql/<script>.sql` in the test Postgres and returns its output."""
    return subprocess.run(
        psql_command(database, **variables),
        input=(SQL / f"{script}.sql").read_text(),
        check=True,
        stdout=subprocess.PIPE,
        text=True,
    ).stdout.strip()


def create_key(env: dict[str, str], org: str) -> str:
    """Creates an API key for `org` through the server CLI."""
    return subprocess.run(
        [SERVER, "key", "create", "--org", org],
        env=env,
        check=True,
        stdout=subprocess.PIPE,
        text=True,
    ).stdout.strip()


@dataclass(frozen=True, slots=True)
class Cluster:
    # The balancer in front of the servers, or the only server.
    url: str
    database: str
    # The first of `servers`.
    server: subprocess.Popen[bytes]
    servers: list[subprocess.Popen[bytes]]
    # Each server's own URL, in the order of `servers`.
    server_urls: list[str]
    # Each server's `/metrics` URL, in the order of `servers`.
    server_metrics_urls: list[str]
    # The worker's `/metrics` URL.
    worker_metrics_url: str
    # Each server's environment, in the order of `servers`; a process started
    # with one listens where that server did.
    server_envs: list[dict[str, str]]
    worker: subprocess.Popen[bytes]
    # The first server's environment.
    env: dict[str, str]
    worker_env: dict[str, str]
    # The object store's root, when it is a local directory.
    object_dir: Path | None

    def metrics(self, url: str) -> dict[str, float]:
        """Scrapes a `/metrics` endpoint into a map from each sample's full
        series (name plus labels) to its value."""
        samples: dict[str, float] = {}
        response = httpx.get(url, timeout=5)
        response.raise_for_status()
        for line in response.text.splitlines():
            if line and not line.startswith("#"):
                series, value = line.rsplit(" ", 1)
                samples[series] = float(value)
        return samples

    def psql(self, script: str, **variables: str) -> str:
        return psql(script, self.database, **variables)

    def age_objects(self, *, age: float = 3600) -> float:
        """Backdates every file in the local object store by `age` seconds after
        waiting for any in-flight sweep to finish, so no sweep using an earlier
        Postgres snapshot sees artificially aged files."""
        assert self.object_dir is not None, "the cluster keeps objects in a local directory"
        self.psql("wait_sweep_idle")
        aged = time.time() - age
        for path in self.object_dir.rglob("*"):
            with suppress(FileNotFoundError):
                if path.is_file():
                    os.utime(path, (aged, aged))
        return aged

    def psql_background(self, stack: ExitStack, script: str, **variables: str) -> None:
        """Starts `tests/sql/<script>.sql` without waiting for it; `stack` stops
        the client, and the test database's drop ends its backend."""
        process = subprocess.Popen(
            psql_command(self.database, **variables),
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        stack.callback(process.wait)
        stack.callback(process.kill)
        assert process.stdin is not None, "stdin is a pipe"
        process.stdin.write((SQL / f"{script}.sql").read_text())
        process.stdin.close()

    def capabilities(self, key: str, url: str | None = None) -> httpx.Response:
        return httpx.get(
            f"{url or self.url}/api/v1/get_server_capabilities",
            headers={"x-api-key": key},
            timeout=2,
        )

    def key(self, org: str) -> str:
        """Creates an API key for `org` and waits until CDC brings it to every
        server; the SDK does not retry a 401."""
        key = create_key(self.env, org)
        wait_for(
            lambda: all(self.capabilities(key, url).status_code == 200 for url in self.server_urls),
            f"the key for {org} never reached every server",
        )
        return key


def free_ports(count: int) -> list[int]:
    with ExitStack() as stack:
        sockets = [stack.enter_context(socket.socket()) for _ in range(count)]
        for connection in sockets:
            connection.bind(("127.0.0.1", 0))
        return [connection.getsockname()[1] for connection in sockets]


def database_url(name: str) -> str:
    return f"postgres://metrl@127.0.0.1:5432/{name}"


def spawn(
    stack: ExitStack, command: Sequence[str | Path], env: dict[str, str], log: BinaryIO
) -> subprocess.Popen[bytes]:
    """Starts a process that is stopped when `stack` closes, even on failure."""
    process = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT)

    def stop() -> None:
        if process.poll() is None:
            process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()

    stack.callback(stop)
    return process


def wait_for(condition: Callable[[], bool], message: str, timeout: float = 10) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        if time.monotonic() > deadline:
            pytest.fail(message)
        time.sleep(0.05)


@pytest.fixture(scope="session")
def template() -> Iterator[str]:
    """A database with the schema applied, cloned for each test."""
    name = f"metrl_template_{uuid.uuid4().hex[:12]}"
    psql("create_database", ADMIN_DATABASE, name=name)
    try:
        subprocess.run(
            [SERVER, "migrate"],
            env=os.environ | {"METRL_DATABASE_URL": database_url(name)},
            check=True,
        )
        yield name
    finally:
        psql("drop_database", ADMIN_DATABASE, name=name)


@pytest.fixture
def mock_fault() -> str:
    """`METRL_MOCK_FAULT` for the worker; override with `pytest.mark.parametrize`."""
    return ""


@pytest.fixture
def worker_config() -> Path:
    """The worker's config file; a module overrides it to run another engine."""
    return Path("config/worker.toml")


@pytest.fixture
def local_objects() -> bool:
    """Whether the cluster keeps objects in a local directory a test can inspect,
    instead of the local RustFS; override with `pytest.mark.parametrize`."""
    return False


@pytest.fixture
def servers() -> int:
    """How many servers the cluster runs; with more than one, `Cluster.url` is a
    balancer that sends each request to the next. Override with
    `pytest.mark.parametrize`."""
    return 1


@pytest.fixture
def server_env() -> dict[str, str]:
    """Extra environment for the server; override with `pytest.mark.parametrize`."""
    return {}


@pytest.fixture
def worker_extra_env() -> dict[str, str]:
    """Extra environment for the worker; override with `pytest.mark.parametrize`."""
    return {}


@pytest.fixture
def seed(request: pytest.FixtureRequest) -> int:
    """A random seed, or `METRL_TEST_SEED` to repeat a run; a failure's report
    shows it."""
    seed = int(os.environ.get("METRL_TEST_SEED") or random.randrange(2**32))
    request.node.add_report_section("setup", "seed", f"METRL_TEST_SEED={seed}")
    return seed


@pytest.fixture
def startup() -> float:
    """Seconds the worker may take to load its engine and register."""
    return 10


@pytest.fixture
def cluster(
    template: str,
    tmp_path: Path,
    mock_fault: str,
    worker_config: Path,
    startup: float,
    local_objects: bool,
    servers: int,
    server_env: dict[str, str],
    worker_extra_env: dict[str, str],
) -> Iterator[Cluster]:
    name = f"metrl_test_{uuid.uuid4().hex[:12]}"
    balancer, worker_grpc, worker_system, *server_ports = free_ports(3 + 3 * servers)
    # Each server's HTTP, gRPC, and system ports.
    ports = list(itertools.batched(server_ports, 3, strict=True))
    object_dir = tmp_path / "objects" if local_objects else None
    if object_dir is not None:
        object_dir.mkdir()
    # The local object store, under a prefix of the test's own.
    objects = {
        "METRL_OBJECT__URL": f"s3://metrl/tests/{name}"
        if object_dir is None
        else object_dir.as_uri(),
        "METRL_OBJECT__SECRET_ACCESS_KEY": "metrl-dev-secret",
    }
    envs = [
        os.environ
        | objects
        | {
            "METRL_DATABASE_URL": database_url(name),
            "METRL_HTTP_ADDR": f"127.0.0.1:{http}",
            "METRL_GRPC_ADDR": f"127.0.0.1:{grpc}",
            "METRL_SYSTEM_ADDR": f"127.0.0.1:{system}",
        }
        | server_env
        for http, grpc, system in ports
    ]
    urls = [f"http://127.0.0.1:{http}" for http, _, _ in ports]
    worker_env = (
        os.environ
        | objects
        | {
            "METRL_CONFIG": str(worker_config),
            "METRL_GRPC_ADDR": f"127.0.0.1:{worker_grpc}",
            "METRL_SYSTEM_ADDR": f"127.0.0.1:{worker_system}",
            "METRL_SERVERS": ",".join(f"http://127.0.0.1:{grpc}" for _, grpc, _ in ports),
            "METRL_MOCK_FAULT": mock_fault,
        }
        | worker_extra_env
    )
    worker_log = tmp_path / "worker.log"
    psql("clone_database", ADMIN_DATABASE, name=name, template=template)
    with ExitStack() as stack:
        stack.callback(psql, "drop_database", ADMIN_DATABASE, name=name)
        # A stopped server's walsender exits on its own time, and its active slot
        # makes the drop fail even with FORCE; runs after the server stops.
        stack.callback(psql, "terminate_walsender", name)
        # Created before the servers start, so only their startup scans can load it.
        probe = create_key(envs[0], "probe")
        logs = [tmp_path / f"server{index}.log" for index in range(servers)]
        processes = [
            spawn(stack, [SERVER], env, stack.enter_context(log.open("wb")))
            for env, log in zip(envs, logs, strict=True)
        ]
        worker = spawn(stack, [WORKER], worker_env, stack.enter_context(worker_log.open("wb")))
        logs.append(worker_log)
        processes.append(worker)
        url = urls[0]
        if servers > 1:
            url = f"http://127.0.0.1:{balancer}"
            command = [sys.executable, BALANCER, str(balancer), *urls]
            log = tmp_path / "balancer.log"
            processes.append(spawn(stack, command, envs[0], stack.enter_context(log.open("wb"))))
            logs.append(log)
        cluster = Cluster(
            url=url,
            database=name,
            server=processes[0],
            servers=processes[:servers],
            server_urls=urls,
            server_metrics_urls=[f"http://127.0.0.1:{system}/metrics" for _, _, system in ports],
            worker_metrics_url=f"http://127.0.0.1:{worker_system}/metrics",
            server_envs=envs,
            worker=worker,
            env=envs[0],
            worker_env=worker_env,
            object_dir=object_dir,
        )

        def registered() -> bool:
            for process, log in zip(processes, logs, strict=True):
                assert process.poll() is None, log.read_text()
            try:
                responses = [cluster.capabilities(probe, url) for url in {*urls, url}]
            except httpx.TransportError:
                return False
            return all(
                response.status_code == 200 and bool(response.json()["supported_models"])
                for response in responses
            )

        wait_for(registered, "the worker never appeared in get_server_capabilities", startup)
        yield cluster


def start_upload(
    client: httpx.Client,
    headers: dict[str, str],
    base: str = "mock",
    rank: int = 8,
    *,
    train_mlp: bool = True,
    train_attn: bool = True,
    train_unembed: bool = True,
) -> upload_types.ExternalWeightsUploadStartResponse:
    """Starts an upload as the SDK's experimental upload method does, with its
    wire types."""
    request = upload_types.ExternalWeightsUploadStartRequest(
        base_model=base,
        lora_config=types.LoraConfig(
            rank=rank,
            train_mlp=train_mlp,
            train_attn=train_attn,
            train_unembed=train_unembed,
        ),
    )
    body = request.model_dump(mode="json", exclude_none=True)
    response = client.post("/api/v1/external_weights_upload_start", headers=headers, json=body)
    return upload_types.ExternalWeightsUploadStartResponse.model_validate(
        response.raise_for_status().json()
    )


def put_upload(
    started: upload_types.ExternalWeightsUploadStartResponse, file: bytes, directory: Path
) -> None:
    """Puts `file` to the upload's signed URL with the SDK's own `UploadURL`."""
    assert set(started.urls_v2) == {"adapter_model.safetensors"}
    signed = started.urls_v2["adapter_model.safetensors"]
    path = directory / "adapter_model.safetensors"
    path.write_bytes(file)
    types.UploadURL(signed.url, signed.headers).upload(path)


def finish_upload(client: httpx.Client, headers: dict[str, str], upload: str) -> httpx.Response:
    body = {"upload_id": upload}
    return client.post("/api/v1/external_weights_upload_finish", headers=headers, json=body)
