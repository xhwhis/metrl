"""Traces that cross processes, exported over OTLP to a receiver in the test."""

import asyncio
import threading
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import grpc
import pytest
import tinker
from conftest import Cluster, wait_for
from opentelemetry.proto.collector.trace.v1 import trace_service_pb2, trace_service_pb2_grpc
from opentelemetry.proto.trace.v1 import trace_pb2


@dataclass(frozen=True, slots=True)
class Span:
    service: str
    name: str
    trace: bytes
    id: bytes
    # Empty for a trace's root.
    parent: bytes
    kind: int
    status: int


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
                name=span.name,
                trace=span.trace_id,
                id=span.span_id,
                parent=span.parent_span_id,
                kind=span.kind,
                status=span.status.code,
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
        "RUST_LOG": "warn",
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
    expected = {
        (worker, "Trainer.forward_backward"): [
            (worker, "/metrl.worker.WorkerService/Execute"),
            (server, "task"),
            (server, "POST /api/v1/forward_backward"),
        ],
        # Phases the engine marks with `ctx.span`.
        (worker, "load_adapter"): [
            (worker, "Sampler.sample"),
            (worker, "/metrl.worker.WorkerService/Sample"),
            (server, "POST /api/v1/asample"),
        ],
        (worker, "compute"): [(worker, "Sampler.sample"), (server, "POST /api/v1/asample")],
        # The first sample of a new adapter downloads it.
        (worker, "download_adapter"): [
            (worker, "Sampler.sample"),
            (worker, "/metrl.worker.WorkerService/Sample"),
            (server, "POST /api/v1/asample"),
        ],
    }

    def rejected(spans: list[Span]) -> list[Span]:
        """The engine call the mock rejected: the only sample with no phase."""
        phased = {s.parent for s in spans if s.name in ("load_adapter", "compute")}
        return [s for s in spans if s.name == "Sampler.sample" and s.id not in phased]

    def complete() -> bool:
        """Whether each leaf, the rejected call, and all their ancestors have
        arrived."""
        spans = collector.spans()
        leaves = [span for span in spans if (span.service, span.name) in expected]
        arrived = {(span.service, span.name) for span in leaves}
        leaves += rejected(spans)
        return (
            arrived == expected.keys()
            and bool(rejected(spans))
            and all(lineage(spans, s) is not None for s in leaves)
        )

    wait_for(complete, "a leaf's trace never arrived whole")
    spans = collector.spans()
    for leaf, ancestors in expected.items():
        span = next(span for span in spans if (span.service, span.name) == leaf)
        line = [(s.service, s.name) for s in lineage(spans, span) or []]
        assert line[-1] == ancestors[-1], f"{leaf}'s trace starts elsewhere: {line}"
        steps = iter(line)
        assert all(step in steps for step in ancestors), f"{leaf} misses a step: {line}"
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
