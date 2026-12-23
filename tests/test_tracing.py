"""Traces that cross processes, exported over OTLP to a receiver in the test,
and the worker's logs."""

import asyncio
import json
import os
import subprocess
import sys
import threading
import uuid
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import grpc
import pytest
import tinker
from conftest import Cluster, wait_for
from opentelemetry.proto.collector.trace.v1 import trace_service_pb2, trace_service_pb2_grpc
from opentelemetry.proto.common.v1 import common_pb2
from opentelemetry.proto.trace.v1 import trace_pb2


@dataclass(frozen=True, slots=True)
class Span:
    service: str
    instance: str
    name: str
    trace: bytes
    id: bytes
    # Empty for a trace's root.
    parent: bytes
    kind: int
    status: int
    attributes: dict[str, str | int]


def _attr_value(attribute: common_pb2.KeyValue) -> str | int | None:
    which = attribute.value.WhichOneof("value")
    if which == "string_value":
        return attribute.value.string_value
    if which == "int_value":
        return attribute.value.int_value
    return None


class Collector(trace_service_pb2_grpc.TraceServiceServicer):
    """An OTLP trace receiver that keeps every span exported to it."""

    def __init__(self, endpoint: str) -> None:
        self.endpoint = endpoint
        self._lock = threading.Lock()
        self._spans: list[Span] = []

    def Export(
        self, request: trace_service_pb2.ExportTraceServiceRequest, context: grpc.ServicerContext
    ) -> trace_service_pb2.ExportTraceServiceResponse:
        spans = [
            Span(
                service=next(
                    (
                        attribute.value.string_value
                        for attribute in resource.resource.attributes
                        if attribute.key == "service.name"
                    ),
                    "",
                ),
                instance=next(
                    (
                        attribute.value.string_value
                        for attribute in resource.resource.attributes
                        if attribute.key == "service.instance.id"
                    ),
                    "",
                ),
                name=span.name,
                trace=span.trace_id,
                id=span.span_id,
                parent=span.parent_span_id,
                kind=span.kind,
                status=span.status.code,
                attributes={
                    attribute.key: parsed
                    for attribute in span.attributes
                    if (parsed := _attr_value(attribute)) is not None
                },
            )
            for resource in request.resource_spans
            for scope in resource.scope_spans
            for span in scope.spans
        ]
        with self._lock:
            self._spans += spans
        return trace_service_pb2.ExportTraceServiceResponse()

    def spans(self) -> list[Span]:
        with self._lock:
            return list(self._spans)


def lineage(spans: list[Span], span: Span) -> list[Span] | None:
    """`span` and each of its ancestors up to its trace's root; `None` while
    one of them is not among `spans`."""
    by_id = {(s.trace, s.id): s for s in spans}
    line = [span]
    while line[-1].parent:
        parent = by_id.get((line[-1].trace, line[-1].parent))
        if parent is None:
            return None
        line.append(parent)
    return line


@pytest.fixture
def collector() -> Iterator[Collector]:
    server = grpc.server(ThreadPoolExecutor(max_workers=4))
    port = server.add_insecure_port("127.0.0.1:0")
    collector = Collector(f"http://127.0.0.1:{port}")
    trace_service_pb2_grpc.add_TraceServiceServicer_to_server(collector, server)
    server.start()
    yield collector
    server.stop(grace=None)


@pytest.fixture
def server_env(collector: Collector) -> dict[str, str]:
    """Exports spans to the collector a tenth of a second after they end. Logs
    only warnings, since quieting logs must not quiet spans."""
    return {
        "METRL_TELEMETRY__OTLP_ENDPOINT": collector.endpoint,
        "OTEL_BSP_SCHEDULE_DELAY": "100",
        "METRL_LOG": "warn",
    }


@pytest.fixture
def worker_extra_env(server_env: dict[str, str]) -> dict[str, str]:
    return server_env


# Behind the balancer, the server a request reaches is often not the model's
# owner, so the task log carries the trace from one to the other.
@pytest.mark.parametrize("servers", [3])
def test_a_request_is_traced_through_owner_worker_and_engine(
    cluster: Cluster, collector: Collector
) -> None:
    client = tinker.ServiceClient(base_url=cluster.url, api_key=cluster.key("alpha"))

    async def run() -> None:
        training = await client.create_lora_training_client(base_model="mock", rank=8)
        datum = tinker.Datum(
            model_input=tinker.ModelInput.from_ints([2, 7, 11, 4]),
            loss_fn_inputs={
                "target_tokens": tinker.TensorData(data=[7, 11, 4, 9], dtype="int64"),
                "weights": tinker.TensorData(data=[1.0] * 4, dtype="float32"),
            },
        )
        # The mock scores no target id above its vocabulary, so it rejects
        # the pass in its compute phase, which is the user's error.
        rejected_targets = tinker.TensorData(data=[7, 11, 4, 300], dtype="int64")
        loss_fn_inputs = datum.loss_fn_inputs | {"target_tokens": rejected_targets}
        with pytest.raises(tinker.RequestFailedError):
            await training.forward_backward(
                [tinker.Datum(model_input=datum.model_input, loss_fn_inputs=loss_fn_inputs)],
                "cross_entropy",
            )
        await training.forward_backward([datum], "cross_entropy")
        sampler = await training.save_weights_and_get_sampling_client()
        await sampler.sample(tinker.ModelInput.from_ints([2, 7]), 1, tinker.SamplingParams())
        # The mock scores no token id above its vocabulary, so the engine
        # rejects the call, which is the user's error and not the engine's.
        with pytest.raises(tinker.RequestFailedError):
            await sampler.compute_logprobs(tinker.ModelInput.from_ints([2, 10_000]))

    asyncio.run(run())
    server, worker = "metrl-server", "metrl-worker"
    # Each leaf span, and the spans its trace must pass through on the way up
    # to the request that started it, in order.
    expected = [
        # Phases the engines mark with `ctx.span`.
        (
            (worker, "compute"),
            [
                (worker, "Trainer.forward_backward"),
                (worker, "/metrl.worker.WorkerService/Execute"),
                (server, "task"),
                (server, "POST /api/v1/forward_backward"),
            ],
        ),
        (
            (worker, "load_adapter"),
            [
                (worker, "Sampler.sample"),
                (worker, "/metrl.worker.WorkerService/Sample"),
                (server, "POST /api/v1/asample"),
            ],
        ),
        ((worker, "compute"), [(worker, "Sampler.sample"), (server, "POST /api/v1/asample")]),
        # The first sample of a new adapter downloads it before taking a gate
        # place, so `download_adapter` follows the worker gRPC call directly.
        (
            (worker, "download_adapter"),
            [
                (worker, "/metrl.worker.WorkerService/Sample"),
                (server, "POST /api/v1/asample"),
            ],
        ),
    ]

    def rejected(spans: list[Span]) -> list[Span]:
        """The engine call the mock rejected: the only sample with no phase."""
        phased = {s.parent for s in spans if s.name in ("load_adapter", "compute")}
        return [s for s in spans if s.name == "Sampler.sample" and s.id not in phased]

    def traced(spans: list[Span], leaf: tuple[str, str], ancestors: list[tuple[str, str]]) -> bool:
        """Whether a `leaf` span arrived whose whole trace passes through
        `ancestors` in order and starts at the last of them."""
        for span in spans:
            line = lineage(spans, span) if (span.service, span.name) == leaf else None
            names = [(s.service, s.name) for s in line or []]
            steps = iter(names)
            if names and names[-1] == ancestors[-1] and all(step in steps for step in ancestors):
                return True
        return False

    def trained(spans: list[Span]) -> list[Span]:
        """The compute phases of forward-backward passes, the rejected one's too."""
        passes = {s.id for s in spans if s.name == "Trainer.forward_backward"}
        return [s for s in spans if s.name == "compute" and s.parent in passes]

    def complete() -> bool:
        """Whether each leaf's trace, both passes' compute phases, and the
        rejected call with its ancestors have arrived."""
        spans = collector.spans()
        return (
            all(traced(spans, leaf, ancestors) for leaf, ancestors in expected)
            and len(trained(spans)) == 2
            and bool(rejected(spans))
            and all(lineage(spans, s) is not None for s in rejected(spans))
        )

    wait_for(complete, "a leaf's trace never arrived whole through its expected steps")
    spans = collector.spans()
    assert all(span.instance for span in spans), "every span must carry service.instance.id"
    fb_root = next(
        span
        for span in spans
        if (span.service, span.name) == (server, "POST /api/v1/forward_backward")
    )
    assert fb_root.attributes.get("http.request.method") == "POST", fb_root.attributes
    assert fb_root.attributes.get("http.route") == "/api/v1/forward_backward", fb_root.attributes
    assert fb_root.attributes.get("http.response.status_code") == 200, fb_root.attributes
    assert fb_root.attributes.get("metrl.org_id") == "alpha", fb_root.attributes
    # Nothing failed on the engine's side; the rejected call was the user's
    # error, as its 4xx was.
    error = trace_pb2.Status.STATUS_CODE_ERROR
    assert len(rejected(spans)) == 1, rejected(spans)
    failed = [(s.service, s.name) for s in spans if s.status == error]
    assert not failed, failed

    # Stopping ends the loops that last as long as a process, and each process
    # exports what it holds before it exits, so a loop that started a trace
    # shows up as a root here.
    for process in [cluster.worker, *cluster.servers]:
        process.terminate()
        assert process.wait(timeout=30) == 0, "a process failed to stop cleanly"
    # A gRPC call that carries no trace, such as a worker registration, would
    # show up as a root named after its path.
    stray = {
        (s.service, s.name)
        for s in collector.spans()
        if not s.parent
        and not (
            s.service == server
            and s.kind == trace_pb2.Span.SPAN_KIND_SERVER
            and s.name.startswith(("GET /api/v1/", "POST /api/v1/"))
        )
    }
    assert not stray, f"only a request entering the cluster starts a trace: {stray}"


# Run in a process of its own, since a process installs one log subscriber.
LOGGING = """
import logging
import sys

from metrl import _core
from metrl.worker.logs import forward_logs

forward_logs(_core.init_telemetry(sys.argv[2], _core.Config.load(sys.argv[1])))
engine = logging.getLogger("engine")
engine.warning("cannot read %s", "f\\udcff")
engine.debug("left out")
"""


def test_python_logs_join_the_worker_log_as_json_lines() -> None:
    """A worker routes Python's logging into its log subscriber, which keeps
    `METRL_LOG`'s level and `METRL_LOG_FORMAT`'s lines, even for a message that
    is not valid UTF-8, such as a file name `os.fsdecode` gave."""
    env = os.environ | {"METRL_LOG": "info", "METRL_LOG_FORMAT": "jsonl"}
    command = [sys.executable, "-I", "-c", LOGGING, "config/worker.toml", str(uuid.uuid4())]
    logged = subprocess.run(command, env=env, check=True, capture_output=True, text=True)
    records = [json.loads(line) for line in logged.stdout.splitlines()]
    python = [record for record in records if record["target"] == "python"]
    assert [(record["level"], record["fields"]["logger"]) for record in python] == [
        ("WARN", "engine")
    ], logged.stdout
    message = python[0]["fields"]["message"]
    assert message.startswith("cannot read f") and "\ufffd" in message, message
