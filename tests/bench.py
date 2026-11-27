"""Scenario benchmarks on real processes and the mock engine (ADR 0018), which
`just bench` runs through `scripts/bench.py`; plain `pytest` does not collect
this file. Each scenario is sized to take about 300ms on release builds on an
Apple silicon laptop, runs once to warm up and then `RUNS` times, and records
its median in integer milliseconds."""

import asyncio
import statistics
import time
from collections.abc import Awaitable, Callable

import pytest
import tinker
from conftest import Cluster, wait_for

RUNS = 5

DATUM = tinker.Datum(
    model_input=tinker.ModelInput.from_ints([2, 7, 11, 4]),
    loss_fn_inputs={
        "target_tokens": tinker.TensorData(data=[7, 11, 4, 9], dtype="int64"),
        "weights": tinker.TensorData(data=[1.0] * 4, dtype="float32"),
    },
)
ADAM = tinker.AdamParams(learning_rate=1e-4)


async def median(run: Callable[[], Awaitable[float]]) -> int:
    """The median of `RUNS` runs of `run`, each returning seconds, after one
    run to warm up, in integer milliseconds."""
    await run()
    return round(statistics.median([await run() for _ in range(RUNS)]) * 1000)


def timed(run: Callable[[], Awaitable[None]]) -> Callable[[], Awaitable[float]]:
    """`run`, returning the seconds it took."""

    async def seconds() -> float:
        started = time.perf_counter()
        await run()
        return time.perf_counter() - started

    return seconds


def server_sum(cluster: Cluster, series: str) -> float:
    """`series`, a sample's full name and labels, summed over the servers."""
    return sum(cluster.metrics(url).get(series, 0.0) for url in cluster.server_metrics_urls)


ROUNDS = 15


def bench_train_round_trip(
    cluster: Cluster, record_property: Callable[[str, object], None]
) -> None:
    """One model's forward_backward and optim_step, one after the other, as an
    RL loop sends them: `ROUNDS` rounds through one server."""
    client = tinker.ServiceClient(base_url=cluster.url, api_key=cluster.key("alpha"))

    async def run() -> int:
        training = await client.create_lora_training_client(base_model="mock", rank=8)

        async def rounds() -> None:
            for _ in range(ROUNDS):
                await training.forward_backward([DATUM], "cross_entropy")
                await training.optim_step(ADAM)

        return await median(timed(rounds))

    record_property("train_round_trip", asyncio.run(run()))


TASKS = 200


@pytest.mark.parametrize("servers", [3])
def bench_task_delivery(cluster: Cluster, record_property: Callable[[str, object], None]) -> None:
    """How long `TASKS` tasks, sent one after the other through three servers,
    waited from entering the log to their owner dispatching them: mostly
    the change stream delivering each to the owner. Timed by the owner."""
    client = tinker.ServiceClient(base_url=cluster.url, api_key=cluster.key("alpha"))
    queued = 'metrl_task_queue_seconds_sum{kind="forward_backward"}'
    count = 'metrl_task_queue_seconds_count{kind="forward_backward"}'

    async def run() -> int:
        training = await client.create_lora_training_client(base_model="mock", rank=8)

        async def delivery() -> float:
            before, counted = server_sum(cluster, queued), server_sum(cluster, count)
            for _ in range(TASKS):
                await training.forward_backward([DATUM], "cross_entropy")
            # The owner times a task once it records the outcome, which the
            # SDK may read first.
            wait_for(
                lambda: server_sum(cluster, count) >= counted + TASKS,
                "the owner did not time every task",
            )
            return server_sum(cluster, queued) - before

        return await median(delivery)

    record_property("task_delivery", asyncio.run(run()))


SAMPLES = 76


@pytest.mark.parametrize("servers", [3])
def bench_cross_server_sample(
    cluster: Cluster, record_property: Callable[[str, object], None]
) -> None:
    """`SAMPLES` samples one after the other through three servers. Each request
    goes to the next server, so a sample is taken by one and read from another,
    which asks the first."""
    client = tinker.ServiceClient(base_url=cluster.url, api_key=cluster.key("alpha"))
    prompt = tinker.ModelInput.from_ints([2, 7, 11])
    params = tinker.SamplingParams(max_tokens=8)
    peer_reads = 'metrl_peer_reads_total{status="ok"}'

    async def run() -> int:
        sampler = await client.create_sampling_client(base_model="mock")

        async def samples() -> None:
            before = server_sum(cluster, peer_reads)
            for _ in range(SAMPLES):
                await sampler.sample(prompt, 1, params)
            # The SDK's heartbeats can put two reads of a sample on its own
            # server; most must still cross.
            assert server_sum(cluster, peer_reads) - before >= SAMPLES / 2, (
                "samples were not read from another server"
            )

        return await median(timed(samples))

    record_property("cross_server_sample", asyncio.run(run()))


MODELS = 13_000


def bench_lease_renewal(cluster: Cluster, record_property: Callable[[str, object], None]) -> None:
    """One lease-renewal round of a server that owns `MODELS` models: one
    statement that extends every lease, which the server runs every 3s and
    must finish within its 2s renewal timeout. Timed by the server."""
    client = tinker.ServiceClient(base_url=cluster.url, api_key=cluster.key("alpha"))
    metrics = cluster.server_metrics_urls[0]
    duration = 'metrl_lease_renew_duration_seconds_sum{status="ok"}'
    rounds = 'metrl_lease_renew_duration_seconds_count{status="ok"}'

    async def create() -> None:
        limit = asyncio.Semaphore(64)

        async def model() -> None:
            async with limit:
                await client.create_lora_training_client(base_model="mock", rank=8)

        await asyncio.gather(*(model() for _ in range(MODELS)))

    async def round_() -> float:
        before = cluster.metrics(metrics)
        after = before

        def renewed() -> bool:
            nonlocal after
            after = cluster.metrics(metrics)
            return after.get(rounds, 0) > before.get(rounds, 0)

        wait_for(renewed, "no lease renewal round")
        # Per round, in case more than one ended between the two scrapes.
        return (after[duration] - before.get(duration, 0)) / (after[rounds] - before.get(rounds, 0))

    asyncio.run(create())
    wait_for(
        lambda: cluster.metrics(metrics).get("metrl_models_owned") == MODELS,
        "the server did not take every model",
        timeout=30,
    )
    record_property("lease_renewal", asyncio.run(median(round_)))


ORGS = 4
ORG_MODELS = 2
ORG_ROUNDS = 9


@pytest.mark.parametrize("worker_extra_env", [{"METRL_MAX_ENGINE_CALLS": "1"}])
def bench_gate_orgs(cluster: Cluster, record_property: Callable[[str, object], None]) -> None:
    """`ORGS` orgs train `ORG_MODELS` models each at once, `ORG_ROUNDS` rounds per
    model, on one worker that runs one engine call at a time, so their calls
    queue at the worker's gate."""
    keys = [cluster.key(f"org{index}") for index in range(ORGS)]

    async def run() -> int:
        clients = [tinker.ServiceClient(base_url=cluster.url, api_key=key) for key in keys]
        models = [
            await client.create_lora_training_client(base_model="mock", rank=8)
            for client in clients
            for _ in range(ORG_MODELS)
        ]

        async def rounds(training: tinker.TrainingClient) -> None:
            for _ in range(ORG_ROUNDS):
                await training.forward_backward([DATUM], "cross_entropy")
                await training.optim_step(ADAM)

        async def all_orgs() -> None:
            await asyncio.gather(*(rounds(training) for training in models))

        return await median(timed(all_orgs))

    record_property("gate_orgs", asyncio.run(run()))
