import asyncio
import contextlib
import itertools
import json
import math
import os
import random
import re
import signal
import string
import subprocess
import sys
import time
import uuid
from collections.abc import Awaitable
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import pytest
import tinker
from conftest import SERVER, WORKER, Cluster, free_ports, spawn, wait_for
from tinker import types
from tinker.proto.request_conv import forward_backward_request_to_proto
from tinker.proto.response_conv import deserialize_forward_backward_output

ADAM = tinker.AdamParams(learning_rate=1e-4)


def datum(targets: list[int]) -> tinker.Datum:
    return tinker.Datum(
        model_input=tinker.ModelInput.from_ints([2, 7, 11, 4]),
        loss_fn_inputs={
            "target_tokens": tinker.TensorData(data=targets, dtype="int64"),
            "weights": tinker.TensorData(data=[1.0, 1.0, 0.5, 0.0], dtype="float32"),
        },
    )


async def train(client: tinker.ServiceClient, targets: list[int]) -> list[Any]:
    """Two pipelined steps, then a forward pass; returns every observable result."""
    training = await client.create_lora_training_client(base_model="mock", rank=8, seed=5)
    trace: list[Any] = []
    for _ in range(2):
        backward = training.forward_backward([datum(targets)], "cross_entropy")
        step = training.optim_step(ADAM)
        output, applied = await backward, await step
        trace += [output.loss_fn_outputs[0]["logprobs"].tolist(), output.metrics, applied.metrics]
    forward = await training.forward([datum(targets)], "cross_entropy")
    return [*trace, forward.loss_fn_outputs[0]["logprobs"].tolist()]


# Behind a balancer, each call reaches the next of three servers, so a session
# or model one server kept to itself would not be found.
@pytest.mark.parametrize("servers", [3])
def test_training_sdk_and_isolation(cluster: Cluster) -> None:
    alpha_key, beta_key = cluster.key("alpha"), cluster.key("beta")
    alpha = tinker.ServiceClient(base_url=cluster.url, api_key=alpha_key)
    beta = tinker.ServiceClient(base_url=cluster.url, api_key=beta_key)

    async def run() -> None:
        interleaved = await asyncio.gather(train(alpha, [7, 11, 4, 9]), train(beta, [3, 3, 8, 1]))
        alone = [await train(alpha, [7, 11, 4, 9]), await train(beta, [3, 3, 8, 1])]
        assert interleaved == alone, "one org's tasks changed another org's model"
        trace = interleaved[0]
        assert trace != interleaved[1], "the orgs' different data must give different results"
        assert trace[0] != trace[3], "the first optimizer step did not change the model"
        assert trace[2] != trace[5], "both steps must change the model state"

    asyncio.run(run())
    training = alpha.create_lora_training_client(base_model="mock", rank=4).result()
    info = training.get_info()
    assert (info.model_data.model_name, info.model_data.tokenizer_id) == ("mock", "Qwen/Qwen3-0.6B")
    assert info.lora_rank == 4

    # The metrics pipeline works end to end: both the server and worker system
    # ports serve `/metrics`, the HTTP middleware counts routes, tasks are
    # counted by kind, and engine calls are timed on the worker. Series are
    # summed over the three servers, since a task runs on whichever owns it.
    def server_sum(*fragments: str) -> float:
        return sum(
            value
            for url in cluster.server_metrics_urls
            for series, value in cluster.metrics(url).items()
            if all(fragment in series for fragment in fragments)
        )

    for kind in ("forward_backward", "optim_step"):
        counted = server_sum("metrl_tasks_submitted_total{", f'kind="{kind}"')
        assert counted > 0, f"no {kind} tasks were counted"
    # Failed-task histograms start at 0 on every server so Prometheus counts the
    # first failure.
    for url in cluster.server_metrics_urls:
        failed = [
            value
            for name, value in cluster.metrics(url).items()
            if "metrl_task_duration_seconds_count{" in name
            and 'kind="optim_step"' in name
            and 'status="failed"' in name
        ]
        assert failed == [0], "failed-task duration series was not exported as 0 at startup"
    routed = server_sum("metrl_http_requests_total{", 'kind="/api/v1/forward_backward"')
    assert routed > 0, "the HTTP middleware did not count the forward_backward route"

    def train_calls() -> float:
        return sum(
            value
            for series, value in cluster.metrics(cluster.worker_metrics_url).items()
            if "metrl_engine_call_duration_seconds_count{" in series
            and 'kind="train"' in series
            and 'status="ok"' in series
        )

    trained = train_calls()
    assert trained > 0, "the worker counted no train engine calls"

    # On Linux the server allocates with jemalloc, whose profiling only the
    # options it reads at startup turn on, and serves a gzipped pprof heap profile.
    if sys.platform == "linux":
        heap_url = cluster.server_metrics_urls[0].removesuffix("/metrics") + "/debug/pprof/heap"
        heap = httpx.get(heap_url, timeout=10)
        assert heap.status_code == 200, f"no heap profile: {heap.status_code} {heap.text}"
        assert heap.content.startswith(b"\x1f\x8b"), "the heap profile is not gzipped"

    # Closing a client finishes its session, which raises if the server
    # refuses the SDK's finish request.
    alpha.close("success").result()
    # That ends the session's three models: their owners stop running them,
    # and the trainer drops the state of the two that trained. Beta's two
    # stay.
    wait_for(
        lambda: server_sum("metrl_models_owned") == 2,
        "the closed session's models are still owned",
        timeout=20,
    )
    wait_for(
        lambda: cluster.metrics(cluster.worker_metrics_url).get("metrl_trainer_models") == 2,
        "the trainer kept the closed session's models",
    )
    # Each release is one engine call that drops the model's state; the model
    # that never trained has none to drop.
    assert train_calls() - trained == 2, "the trainer did not drop the models' engine state"

    # A server holding a session in memory answers its heartbeats as live for
    # a while after another server finished it, but checks Postgres before it
    # creates a model or a sampling session on it.
    holder, finisher = (
        httpx.Client(base_url=url, headers={"x-api-key": alpha_key}, timeout=30)
        for url in cluster.server_urls[:2]
    )
    with holder, finisher:
        session = holder.post("/api/v1/create_session").json()["session_id"]
        heartbeat = holder.post("/api/v1/session_heartbeat", json={"session_id": session})
        assert heartbeat.status_code == 200, heartbeat.text
        existing = {"session_id": session, "sampling_session_seq_id": 0, "base_model": "mock"}
        first_sampler = holder.post("/api/v1/create_sampling_session", json=existing)
        assert first_sampler.status_code == 200, first_sampler.text
        finished = finisher.post(
            f"/api/v1/sessions/{session}/finish",
            json={"reason": {"type": "success"}, "detail": None},
        )
        assert finished.status_code == 200, finished.text
        # A retry of a sampling session created before the finish still returns
        # it, as a model retry does.
        retried = finisher.post("/api/v1/create_sampling_session", json=existing)
        assert retried.status_code == 200 and retried.json() == first_sampler.json(), (
            f"a sampling session retry failed after finish: {retried.status_code} {retried.text}"
        )
        model = {
            "session_id": session,
            "model_seq_id": 0,
            "base_model": "mock",
            "lora_config": {"rank": 8},
        }
        created = holder.post("/api/v1/create_model", json=model)
        assert created.status_code == 410, (
            f"a model was created on a finished session: {created.text}"
        )
        sampler = {"session_id": session, "sampling_session_seq_id": 1, "base_model": "mock"}
        created = holder.post("/api/v1/create_sampling_session", json=sampler)
        assert created.status_code == 410, (
            f"a sampling session was created on a finished session: {created.text}"
        )


@dataclass(frozen=True, slots=True)
class Owner:
    server: str
    # The gRPC address in that server's environment.
    addr: str


def owners(cluster: Cluster) -> dict[str, Owner]:
    """Each model whose lease runs, and the server that holds it."""
    rows = (row.split("|") for row in cluster.psql("model_owners").splitlines())
    return {model: Owner(server, addr) for model, server, addr in rows}


def addrs(owned: dict[str, Owner]) -> set[str]:
    return {owner.addr for owner in owned.values()}


# Every server ranks a model's live servers alike, so models spread over them.
# A stopping server releases its models instead of letting their leases lapse,
# and owners hand a joining server the models that rank it first; either way
# the models keep their trainer state.
@pytest.mark.parametrize("servers", [3])
def test_models_spread_over_servers_and_follow_them(cluster: Cluster, tmp_path: Path) -> None:
    client = tinker.ServiceClient(base_url=cluster.url, api_key=cluster.key("alpha"))
    stopped = cluster.env["METRL_GRPC_ADDR"]

    async def step(models: list[tinker.TrainingClient]) -> list[Any]:
        async def one(training: tinker.TrainingClient) -> list[Any]:
            backward = training.forward_backward([datum([7, 11, 4, 9])], "cross_entropy")
            applied = training.optim_step(ADAM)
            output = await backward
            return [output.loss_fn_outputs[0]["logprobs"].tolist(), (await applied).metrics]

        traces = await asyncio.gather(*(one(training) for training in models))
        assert all(trace == traces[0] for trace in traces), "a model that moved lost its state"
        return traces[0]

    async def run() -> None:
        # A server ranks first for none of 30 models with chance 3·(2/3)^30.
        models = await asyncio.gather(
            *(
                client.create_lora_training_client(base_model="mock", rank=8, seed=5)
                for _ in range(30)
            )
        )
        first = await step(models)
        wait_for(
            lambda: len(owned := owners(cluster)) == 30 and len(addrs(owned)) == 3,
            "the models did not spread over the servers",
        )

        stopping = time.monotonic()
        cluster.server.send_signal(signal.SIGTERM)
        wait_for(
            lambda: len(owned := owners(cluster)) == 30 and stopped not in addrs(owned),
            "the stopped server's models found no other owner",
        )
        # A lease runs 10s past its last renewal, which came at most 3s before
        # the signal.
        assert time.monotonic() - stopping < 6, "the stopped server's models waited for its leases"
        assert cluster.server.wait(timeout=10) == 0
        second = await step(models)
        assert second != first, "the second step must see the first step's update"

        with ExitStack() as stack, (tmp_path / "joined.log").open("wb") as log:
            spawn(stack, [SERVER], cluster.env, log)
            wait_for(
                lambda: stopped in addrs(owners(cluster)),
                "no model moved to the joining server",
                timeout=20,
            )
            third = await step(models)
            assert third != second, "the third step must see the second step's update"

    asyncio.run(run())


def forward_backward(model: str, seq: int, loss_fn: types.LossFnType = "cross_entropy") -> bytes:
    """A forward-backward request body as the SDK encodes it."""
    request = types.ForwardBackwardRequest(
        forward_backward_input=types.ForwardBackwardInput(
            data=[datum([7, 11, 4, 9])], loss_fn=loss_fn
        ),
        model_id=model,
        seq_id=seq,
    )
    return forward_backward_request_to_proto(request).SerializeToString()


def result(
    client: httpx.Client, headers: dict[str, str], request: str, timeout: float = 15
) -> httpx.Response:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        response = client.post(
            "/api/v1/retrieve_future", headers=headers, json={"request_id": request}
        )
        if response.status_code != 408:
            return response
        assert response.json() == {
            "type": "try_again",
            "request_id": request,
            "queue_state": "active",
        }
        time.sleep(0.05)
    pytest.fail(f"request {request} never finished")


def test_training_routes(cluster: Cluster) -> None:
    alpha = {"x-api-key": cluster.key("alpha")}
    beta = {"x-api-key": cluster.key("beta")}
    with httpx.Client(base_url=cluster.url, timeout=30) as client:
        session = client.post("/api/v1/create_session", headers=alpha).json()["session_id"]
        body = {
            "session_id": session,
            "model_seq_id": 0,
            "base_model": "mock",
            "lora_config": {"rank": 8, "seed": 5},
            "optimizer_config": {"type": "adamw"},
        }
        created = client.post("/api/v1/create_model", headers=alpha, json=body).json()
        model = created["model_id"]
        assert client.post("/api/v1/create_model", headers=alpha, json=body).json() == created
        assert client.post("/api/v1/create_model", headers=beta, json=body).status_code == 404
        changed_retry = body | {"lora_config": {"rank": 4, "seed": 5}}
        response = client.post("/api/v1/create_model", headers=alpha, json=changed_retry)
        assert response.status_code == 400
        for invalid in (
            {"base_model": "missing"},
            {"lora_config": {"rank": 65}},
            {"lora_config": {"rank": 0}},
            {"lora_config": {"rank": 8, "train_mlp": False}},
            {"optimizer_config": {"type": "dimuon"}},
        ):
            request = body | {"model_seq_id": 1} | invalid
            response = client.post("/api/v1/create_model", headers=alpha, json=request)
            assert response.status_code == 400, invalid
        assert result(client, alpha, created["request_id"]).json() == {
            "model_id": model,
            "type": "create_model",
        }
        assert (
            client.post(
                "/api/v1/retrieve_future", headers=beta, json={"request_id": created["request_id"]}
            ).status_code
            == 404
        )
        info = client.post("/api/v1/get_info", headers=beta, json={"model_id": model})
        assert info.status_code == 404

        def submit(headers: dict[str, str], seq: int, **adam: float) -> httpx.Response:
            params = ADAM.model_dump() | adam
            step = {"model_id": model, "seq_id": seq, "adam_params": params}
            return client.post("/api/v1/optim_step", headers=headers, json=step)

        backward = client.post(
            "/api/v1/forward_backward", headers=alpha, content=forward_backward(model, 1)
        ).json()
        retried = client.post(
            "/api/v1/forward_backward", headers=alpha, content=forward_backward(model, 1)
        )
        assert retried.json() == backward, "a retried seq must return the request that took it"
        changed = client.post(
            "/api/v1/forward_backward", headers=alpha, content=forward_backward(model, 1, "ppo")
        )
        assert changed.status_code == 400
        assert (
            client.post(
                "/api/v1/forward_backward", headers=beta, content=forward_backward(model, 2)
            ).status_code
            == 404
        )
        step = submit(alpha, 2).json()
        assert submit(alpha, 2).json() == step
        assert submit(alpha, 2, learning_rate=1.0).status_code == 400
        assert submit(beta, 2).status_code == 404
        no_seq = {"model_id": model, "adam_params": ADAM.model_dump()}
        assert client.post("/api/v1/optim_step", headers=alpha, json=no_seq).status_code == 400
        # Beyond bigint; a 5xx here would make the SDK retry for minutes.
        assert submit(alpha, 2**63).status_code == 400

        stolen = {"request_id": backward["request_id"]}
        assert client.post("/api/v1/retrieve_future", headers=beta, json=stolen).status_code == 404
        output = result(client, alpha, backward["request_id"])
        assert output.headers["content-type"] == "application/x-protobuf"
        logprobs = deserialize_forward_backward_output(output.content).loss_fn_outputs[0]
        assert len(logprobs["logprobs"].tolist()) == 4
        assert "state_hash:unique" in result(client, alpha, step["request_id"]).json()["metrics"]
        unsupported = client.post(
            "/api/v1/forward_backward", headers=alpha, content=forward_backward(model, 3, "ppo")
        ).json()
        assert result(client, alpha, unsupported["request_id"]).json() == {
            "error": "loss_fn ppo is not supported",
            "category": "user",
        }

        # Seq 4 is missing, so every later task waits for it.
        waiting = [submit(alpha, seq) for seq in range(10, 74)]
        # Fails if finished tasks still count as pending.
        assert all(response.status_code == 200 for response in waiting)
        # The view may still lag behind some of them.
        seqs = itertools.count(74)
        wait_for(
            lambda: submit(alpha, next(seqs)).status_code == 429,
            "a model with 64 waiting tasks kept accepting more",
        )
        assert submit(alpha, next(seqs)).headers["retry-after"] == "1"
        assert submit(alpha, 10).json() == waiting[0].json(), (
            "a retry must not count against the limit"
        )
        # The seq the model runs next is still accepted, or the model would stall.
        unblocked = submit(alpha, 4)
        assert unblocked.status_code == 200
        assert "metrics" in result(client, alpha, unblocked.json()["request_id"]).json()

        # Above axum's 2 MiB default, so only the route's own limit lets it reach decoding.
        large = client.post("/api/v1/forward_backward", headers=alpha, content=bytes(3 << 20))
        assert large.status_code == 400
        oversized = client.post(
            "/api/v1/forward_backward", headers=alpha, content=bytes((256 << 20) + 1)
        )
        assert oversized.status_code == 413


def test_restart_keeps_models_and_ends_long_polls(cluster: Cluster, tmp_path: Path) -> None:
    alpha = {"x-api-key": cluster.key("alpha")}
    with httpx.Client(base_url=cluster.url, timeout=60) as client:
        session = client.post("/api/v1/create_session", headers=alpha).json()["session_id"]
        body = {
            "session_id": session,
            "model_seq_id": 0,
            "base_model": "mock",
            "lora_config": {"rank": 8},
        }
        created = client.post("/api/v1/create_model", headers=alpha, json=body).json()
        # Seq 2 waits for seq 1, so its future stays pending.
        pending = client.post(
            "/api/v1/forward_backward",
            headers=alpha,
            content=forward_backward(created["model_id"], 2),
        ).json()["request_id"]
        # With a trainer the model waits for its seqs as `active`, which every
        # 408 that `result` reads checks; without one it waits for capacity.
        cluster.worker.terminate()
        assert cluster.worker.wait(timeout=30) == 0, "the trainer must unregister and stop"
        held = client.post("/api/v1/retrieve_future", headers=alpha, json={"request_id": pending})
        assert held.json() == {
            "type": "try_again",
            "request_id": pending,
            "queue_state": "paused_capacity",
            "queue_state_reason": "no registered worker trains this revision of the model's base",
        }
        with ThreadPoolExecutor(1) as pool:
            held = pool.submit(
                client.post,
                "/api/v1/retrieve_future",
                headers=alpha,
                json={"request_id": pending},
            )
            # Long enough for the request to reach the server and start waiting.
            time.sleep(1)
            stopping = time.monotonic()
            cluster.server.send_signal(signal.SIGTERM)
            assert held.result().status_code == 408
            assert cluster.server.wait(timeout=10) == 0
        assert time.monotonic() - stopping < 5, "shutdown waited for a held retrieve_future"

        # The restarted server holds nothing in memory; Postgres answers for the
        # session and the model.
        with ExitStack() as stack, (tmp_path / "restarted.log").open("wb") as log:
            spawn(stack, [SERVER], cluster.env, log)

            def retried() -> bool:
                try:
                    response = client.post("/api/v1/create_model", headers=alpha, json=body)
                except httpx.TransportError:
                    return False
                assert response.json() == created, response.text
                return True

            wait_for(retried, "the restarted server never answered create_model")


def create(
    client: httpx.Client, headers: dict[str, str], session: str, model_seq_id: int, seed: int = 5
) -> str:
    """A rank-8 mock model, so models created alike train alike."""
    body = {
        "session_id": session,
        "model_seq_id": model_seq_id,
        "base_model": "mock",
        "lora_config": {"rank": 8, "seed": seed},
    }
    return client.post("/api/v1/create_model", headers=headers, json=body).json()["model_id"]


def submit(client: httpx.Client, headers: dict[str, str], model: str, seq: int) -> str:
    """Odd seqs are forward-backward passes and even seqs optimizer steps."""
    if seq % 2:
        response = client.post(
            "/api/v1/forward_backward", headers=headers, content=forward_backward(model, seq)
        )
    else:
        step = {"model_id": model, "seq_id": seq, "adam_params": ADAM.model_dump()}
        response = client.post("/api/v1/optim_step", headers=headers, json=step)
    assert response.status_code == 200, response.text
    return response.json()["request_id"]


def outcome(
    client: httpx.Client, headers: dict[str, str], request: str, timeout: float = 15
) -> object:
    """A finished task's observable result: logprobs and metrics, or the JSON body."""
    response = result(client, headers, request, timeout)
    assert response.status_code == 200, response.text
    if response.headers["content-type"] == "application/x-protobuf":
        output = deserialize_forward_backward_output(response.content)
        return [output.loss_fn_outputs[0]["logprobs"].tolist(), output.metrics]
    return response.json()


def test_takeover_returns_the_kept_result_instead_of_repeating_a_step(
    cluster: Cluster, tmp_path: Path
) -> None:
    """The owner dies after the trainer ran a task but before the outcome is
    committed. The next owner dispatches the same seq; a step must apply once, and
    a load whose checkpoint was deleted meanwhile still succeeds, as it did on the
    trainer."""
    alpha = {"x-api-key": cluster.key("alpha")}
    with httpx.Client(base_url=cluster.url, timeout=30) as client:
        session = client.post("/api/v1/create_session", headers=alpha).json()["session_id"]
        reference, model, loader = (create(client, alpha, session, n) for n in range(3))
        expected = [
            outcome(client, alpha, submit(client, alpha, reference, seq)) for seq in range(1, 5)
        ]
        assert expected[1] != expected[3], "the second step must change the model"
        saved = {"model_id": reference, "seq_id": 5, "path": "source"}
        response = client.post("/api/v1/save_weights", headers=alpha, json=saved)
        path = f"tinker://{reference}/weights/source"
        assert outcome(client, alpha, response.json()["request_id"]) == {
            "path": path,
            "type": "save_weights",
        }
        # The step after the save, which the loader's step after the load matches.
        after_load = outcome(client, alpha, submit(client, alpha, reference, 6))
        for trained in (model, loader):
            ran = [outcome(client, alpha, submit(client, alpha, trained, seq)) for seq in (1, 2)]
            assert ran == expected[:2], "models with the same seed and inputs must agree"

        with ExitStack() as stack:
            cluster.psql_background(stack, "hold_model_lock", models=f"{model},{loader}")
            wait_for(
                lambda: cluster.psql("model_lock_held") == "t", "the model locks were never held"
            )
            backward = submit(client, alpha, model, 3)
            load = {"model_id": loader, "seq_id": 3, "path": path, "optimizer": True}
            loaded = client.post("/api/v1/load_weights", headers=alpha, json=load).json()
            wait_for(
                lambda: cluster.psql("outcome_blocked") == "2",
                "the owner never ran both seq 3s and waited to commit them",
            )
            name = f"/api/v1/training_runs/{reference}/checkpoints/weights/source"
            assert client.delete(name, headers=alpha).status_code == 204
            cluster.server.kill()
            cluster.server.wait()
            # The dead owner's commit still waits on the lock; it must not land.
            cluster.psql("terminate_lock_waiters")
            cluster.psql("release_model_lock")

    with (
        ExitStack() as stack,
        (tmp_path / "takeover.log").open("wb") as log,
        httpx.Client(base_url=cluster.url, timeout=30) as client,
    ):
        spawn(stack, [SERVER], cluster.env, log)

        def serving() -> bool:
            try:
                return cluster.capabilities(alpha["x-api-key"]).status_code == 200
            except httpx.TransportError:
                return False

        wait_for(serving, "the new server never answered")
        # The lease lapses up to 10s after the dead owner's last renewal.
        assert outcome(client, alpha, backward, timeout=30) == expected[2]
        assert outcome(client, alpha, submit(client, alpha, model, 4)) == expected[3], (
            "the step that ran before the takeover applied twice or not at all"
        )
        assert outcome(client, alpha, loaded["request_id"]) == {
            "path": path,
            "model_id": loader,
            "type": "load_weights",
        }, "the next owner failed a load the trainer ran, so the log and the state split"
        assert outcome(client, alpha, submit(client, alpha, loader, 4)) == after_load


def run(client: httpx.Client, headers: dict[str, str], model: str, seqs: range) -> list[object]:
    """Runs `seqs` in batches the pending limit admits; returns their outcomes in order."""
    outcomes = []
    for batch in itertools.batched(seqs, 50, strict=False):
        requests = [submit(client, headers, model, seq) for seq in batch]
        outcomes += [outcome(client, headers, request, timeout=60) for request in requests]
    return outcomes


def test_random_trainer_kills_leave_every_result_as_without_them(
    cluster: Cluster, tmp_path: Path, seed: int
) -> None:
    """While two orgs train, the trainer dies at a random seq in each of three
    stretches, the first before any auto checkpoint, with tasks in flight. Every
    result, losses and state hashes included, matches runs without kills bit for bit."""
    rng = random.Random(seed)
    orgs = {org: {"x-api-key": cluster.key(org)} for org in ("alpha", "beta")}
    # Each stretch fits the pending limit; auto checkpoints follow seqs 40, 80, and 120.
    stretches = (range(1, 41), range(41, 81), range(81, 131))
    with httpx.Client(base_url=cluster.url, timeout=30) as client, ExitStack() as stack:
        models: dict[str, str] = {}
        expected: dict[str, list[object]] = {}
        # Different seeds, so a task applied to the other org's model would show.
        for seed_of, (org, headers) in enumerate(orgs.items(), start=5):
            session = client.post("/api/v1/create_session", headers=headers).json()["session_id"]
            reference = create(client, headers, session, 0, seed_of)
            models[org] = create(client, headers, session, 1, seed_of)
            expected[org] = run(client, headers, reference, range(1, 131))
            # Every 20 optimizer steps, that is 40 seqs; only the newest two stay.
            wait_for(
                lambda model=reference: cluster.psql("auto_checkpoints", model=model) == "80,120",
                "auto checkpoints were not taken every 20 steps or not trimmed to two",
            )
        assert expected["alpha"] != expected["beta"], "the orgs' models must train apart"

        worker = cluster.worker
        outcomes: dict[str, list[object]] = {org: [] for org in orgs}
        for number, stretch in enumerate(stretches):
            # In the first stretch, before any auto checkpoint, keep at least
            # one task before the kill applied on the old trainer so the new
            # one replays it; later stretches allow a kill at the first seq
            # after a checkpoint and with tasks in flight.
            kill = rng.choice(stretch[1:-1] if number == 0 else stretch[:-1])
            requests: dict[str, list[str]] = {org: [] for org in orgs}
            for seq in stretch:
                for org, headers in orgs.items():
                    requests[org].append(submit(client, headers, models[org], seq))
                if seq == kill:
                    if number == 0:
                        for org, headers in orgs.items():
                            outcome(client, headers, requests[org][-2], timeout=60)
                    worker.kill()
                    worker.wait()
                    log = stack.enter_context((tmp_path / f"restarted-{number}.log").open("wb"))
                    # On the same address, so its registration replaces the dead one.
                    worker = spawn(stack, [WORKER], cluster.worker_env, log)
            for org, headers in orgs.items():
                outcomes[org] += [outcome(client, headers, r, timeout=60) for r in requests[org]]
            for org in orgs:
                assert outcomes[org] == expected[org][: stretch.stop - 1], (
                    f"{org}'s results diverged after the trainer died at seq {kill}"
                )

        # Rebuilding the first killed trainer's state replayed applied tasks,
        # which the owner counts.
        (metrics_url,) = cluster.server_metrics_urls
        assert cluster.metrics(metrics_url).get("metrl_task_replays_total", 0) > 0, (
            "no task replays were counted after the trainer was killed"
        )


# How long the trainer holds every sample and forward-backward pass, so a kill
# lands while some are in flight.
HOLD = 0.5


@pytest.mark.parametrize("mock_fault", [f"delay:sample:*:{HOLD},delay:forward_backward:*:{HOLD}"])
@pytest.mark.parametrize("servers", [3])
def test_random_owner_kills_leave_every_result_as_without_them(
    cluster: Cluster, tmp_path: Path, seed: int
) -> None:
    """While two orgs train and sample through three servers, the server that
    owns one org's model is killed at a random moment of three random rounds, and
    another process starts at its address. The next owner gets the trainer's kept
    results instead of running a pass twice, the SDK samples again for the samples
    the killed server held, and every result, samples included, matches runs
    without kills bit for bit."""
    rng = random.Random(seed)
    rounds = 5
    # Different seeds and data, so a task applied to the other org's model would show.
    orgs = {"alpha": (5, [7, 11, 4, 9]), "beta": (6, [3, 3, 8, 1])}
    clients = {
        org: tinker.ServiceClient(base_url=cluster.url, api_key=cluster.key(org)) for org in orgs
    }
    chosen = rng.sample([(org, number) for org in orgs for number in range(rounds)], 3)
    # How long after its round's calls each kill comes.
    kills = {kill: rng.uniform(0, 2 * HOLD) for kill in chosen}
    grpc_addrs = [env["METRL_GRPC_ADDR"] for env in cluster.server_envs]
    servers = list(cluster.servers)
    replacements = itertools.count()
    # A killed server's leases run for up to 10s more, and its replacement
    # listens at its address, so the owner is found by server id. A model can
    # wait one more lease period when it ranks first for a server killed
    # earlier, whose row still reads as live.
    killed: set[str] = set()
    # Each address's count of models taken over, read before the latest kill's
    # owner was found, so a handoff between the two is counted after; the
    # killed server's replacement counts from none.
    taken_before: list[float] = []

    def takeovers(url: str) -> float:
        """The models the server at `url` took over; none while it does not listen yet."""
        try:
            return cluster.metrics(url).get('metrl_leases_acquired_total{kind="takeover"}', 0)
        except httpx.TransportError:
            return 0

    def replace_owner(stack: ExitStack, model: str) -> None:
        """Kills the server that owns `model` and starts another at its address."""
        owned: dict[str, Owner] = {}
        taken_before[:] = [takeovers(url) for url in cluster.server_metrics_urls]

        def found() -> bool:
            owned.update(owners(cluster))
            return model in owned and owned[model].server not in killed

        wait_for(found, f"model {model} has no live owner", timeout=30)
        killed.add(owned[model].server)
        index = grpc_addrs.index(owned[model].addr)
        taken_before[index] = 0
        servers[index].kill()
        assert servers[index].wait() == -signal.SIGKILL, "the owner exited before the kill"
        log = tmp_path / f"replacement-{next(replacements)}.log"
        servers[index] = spawn(
            stack, [SERVER], cluster.server_envs[index], stack.enter_context(log.open("wb"))
        )

    async def clocked[T](awaitable: Awaitable[T]) -> tuple[T, float]:
        """The awaitable's value, and when it arrived."""
        return await awaitable, time.monotonic()

    async def run(org: str, stack: ExitStack | None, killing: asyncio.Lock) -> list[Any]:
        """Rounds of save, sample, and train; with `stack`, kills owners as chosen."""
        model_seed, targets = orgs[org]
        training = await clients[org].create_lora_training_client(
            base_model="mock", rank=8, seed=model_seed
        )
        prompt = tinker.ModelInput.from_ints(PROMPT)
        trace: list[Any] = []
        for number in range(rounds):
            sampler = await training.save_weights_and_get_sampling_client()
            begun = time.monotonic()
            samples = asyncio.gather(
                *(
                    sampler.sample(prompt, 1, tinker.SamplingParams(max_tokens=6, seed=n))
                    for n in range(4)
                )
            )
            backward = training.forward_backward([datum(targets)], "cross_entropy")
            step = training.optim_step(ADAM)
            if stack is not None and (after := kills.get((org, number))) is not None:
                await asyncio.sleep(after)
                async with killing:
                    await asyncio.to_thread(replace_owner, stack, training.model_id)
            (sampled, sampled_at), (output, passed_at) = await asyncio.gather(
                clocked(samples), clocked(backward)
            )
            assert min(sampled_at, passed_at) - begun >= HOLD, "the trainer held no call"
            trace += [
                [result.sequences[0].tokens for result in sampled],
                output.loss_fn_outputs[0]["logprobs"].tolist(),
                output.metrics,
                (await step).metrics,
            ]
        return trace

    async def main() -> None:
        killing = asyncio.Lock()
        expected = {org: await run(org, None, killing) for org in orgs}
        assert expected["alpha"] != expected["beta"], "the orgs' models must train apart"
        with ExitStack() as stack:
            traces = await asyncio.gather(*(run(org, stack, killing) for org in orgs))
            # The last killed owner's model ran on another server since, which
            # counted taking it over.
            taken = sum(takeovers(url) for url in cluster.server_metrics_urls)
            assert taken > sum(taken_before), "no takeover was counted after the last kill"
        for org, trace in zip(orgs, traces, strict=True):
            assert trace == expected[org], f"{org}'s results diverged with owner kills at {kills}"

    asyncio.run(main())


def stored(root: Path) -> set[tuple[str, str, str]]:
    """What a local object store holds: (model, `input` or `output`, seq) for task
    files, (model, `auto`, seq) for auto checkpoints, and (model, kind, request) for
    saves."""
    held: set[tuple[str, str, str]] = set()
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        match path.relative_to(root).parts:
            case ("orgs", _, "tasks", model, seq, _, "input.pb"):
                held.add((model, "input", str(int(seq))))
            case ("orgs", _, "tasks", model, seq, _, _, "output.pb"):
                held.add((model, "output", str(int(seq))))
            case ("orgs", _, "models", model, "checkpoints", "auto", seq, _, _):
                held.add((model, "auto", str(int(seq))))
            case ("orgs", _, "models", model, kind, request, _, _):
                held.add((model, kind, request))
            case parts:
                pytest.fail(f"unexpected object {'/'.join(parts)}")
    return held


@pytest.mark.parametrize(
    ("local_objects", "server_env"),
    [
        (
            True,
            {
                "METRL_SWEEP__INTERVAL": "1",
                "METRL_SWEEP__RESULT_TTL": "15",
                # The test ages objects by hand, so only the ones it plants are young,
                # and stay young while it waits.
                "METRL_SWEEP__GRACE": "300",
            },
        )
    ],
)
def test_sweeps_delete_what_no_result_or_recovery_needs(cluster: Cluster, tmp_path: Path) -> None:
    """Results expire after their ttl. Sweeps delete expired tasks that an auto
    checkpoint covers, expired checkpoints, and objects no row names once they are
    older than the grace period, but keep every object a lost trainer needs to
    rebuild a model's state."""
    alpha, beta = ({"x-api-key": cluster.key(org)} for org in ("alpha", "beta"))
    objects = cluster.object_dir
    assert objects is not None, "the cluster keeps objects in a local directory"
    with httpx.Client(base_url=cluster.url, timeout=30) as client:
        session = client.post("/api/v1/create_session", headers=alpha).json()["session_id"]
        reference, swept, saver = (create(client, alpha, session, n) for n in range(3))
        expected = run(client, alpha, reference, range(1, 91))
        # Submitted first, so their request ids are known; seq 85 waits for the rest.
        first, last = submit(client, alpha, swept, 1), submit(client, alpha, swept, 85)
        # Auto checkpoints after seqs 40 and 80; sweeps delete the tasks before the
        # newest, so recovery must start from it. The model stops after a
        # forward-backward pass, so a replay needs the inputs after the checkpoint.
        assert run(client, alpha, swept, range(1, 86)) == expected[:85]
        their_session = client.post("/api/v1/create_session", headers=beta).json()["session_id"]
        theirs = create(client, beta, their_session, 0)
        assert run(client, beta, theirs, range(1, 4)) == expected[:3]

        def save(seq: int, **fields: object) -> str:
            body = {"model_id": saver, "seq_id": seq} | fields
            response = client.post("/api/v1/save_weights", headers=alpha, json=body)
            assert response.status_code == 200, response.text
            request = response.json()["request_id"]
            outcome(client, alpha, request)
            return request

        source = save(1, path="source")
        load = {
            "session_id": session,
            "model_seq_id": 3,
            "path": f"tinker://{saver}/weights/source",
            "optimizer": True,
        }
        loaded = client.post("/api/v1/load_weights", headers=alpha, json=load).json()["model_id"]
        # Once the name holds other files, only the loaded model names these.
        replacement = save(2, path="source", overwrite=True)
        save(3, path="expiring", ttl_seconds=3600)
        cluster.psql("expire_checkpoint", model=saver, name="expiring")
        finished = client.post("/api/v1/create_session", headers=alpha).json()["session_id"]
        finish_body = {"reason": {"type": "success"}, "detail": None}
        assert (
            client.post(
                f"/api/v1/sessions/{finished}/finish", headers=alpha, json=finish_body
            ).status_code
            == 200
        )
        stale = client.post("/api/v1/create_session", headers=alpha).json()["session_id"]
        cluster.psql("backdate_session", session=stale)

        # From here every object is older than the grace period, so only rows keep them.
        hour_ago = time.time() - 3600
        for path in objects.rglob("*"):
            with contextlib.suppress(FileNotFoundError):
                if path.is_file():
                    os.utime(path, (hour_ago, hour_ago))
        # Like the input of an insert that lost to a retry, but young.
        orphan = objects.joinpath(
            "orgs", "alpha", "tasks", swept, f"{1:020}", str(uuid.uuid4()), "input.pb"
        )
        orphan.parent.mkdir(parents=True)
        orphan.write_bytes(b"")
        kept = {
            *((reference, "input", str(seq)) for seq in range(81, 90, 2)),
            *((swept, "input", str(seq)) for seq in (1, 81, 83, 85)),
            *((theirs, "input", str(seq)) for seq in (1, 3)),
            *((model, "auto", str(seq)) for model in (reference, swept) for seq in (40, 80)),
            (saver, "weights", source),
            (saver, "weights", replacement),
        }
        wait_for(
            lambda: stored(objects) == kept,
            "sweeps kept an object no row names, or deleted one a result or recovery needs",
            timeout=60,
        )
        seqs = ",".join(str(seq) for seq in range(81, 86))
        assert cluster.psql("task_seqs", model=swept) == seqs
        retried = client.post(
            "/api/v1/forward_backward", headers=alpha, content=forward_backward(swept, 1)
        )
        assert retried.status_code == 400, retried.text
        assert cluster.psql("task_seqs", model=swept) == seqs, "a deleted task was appended again"
        # Deleted or not, an expired task answers alike.
        assert result(client, alpha, first).status_code == 400
        assert result(client, alpha, last).status_code == 400
        expired = {"tinker_path": f"tinker://{saver}/weights/expiring"}
        assert client.post("/api/v1/weights_info", headers=alpha, json=expired).status_code == 404
        # Sweeps keep recently ended sessions for a while so a retried finish
        # still succeeds, and delete them after that.
        assert (
            client.post(
                f"/api/v1/sessions/{finished}/finish", headers=alpha, json=finish_body
            ).status_code
            == 200
        )
        # The round that deleted the objects deletes sessions only after them.
        wait_for(
            lambda: (
                client.post(
                    f"/api/v1/sessions/{stale}/finish", headers=alpha, json=finish_body
                ).status_code
                == 404
            ),
            "sweeps kept a session that ended over 10 minutes ago",
        )

        cluster.worker.kill()
        cluster.worker.wait()
        with ExitStack() as stack, (tmp_path / "restarted.log").open("wb") as log:
            # On the same address, so its registration replaces the dead one.
            spawn(stack, [WORKER], cluster.worker_env, log)
            assert run(client, alpha, swept, range(86, 91)) == expected[85:90], (
                "the trainer could not resume from the newest auto checkpoint and the tasks "
                "after it"
            )
            assert run(client, beta, theirs, range(4, 7)) == expected[3:6], (
                "the trainer could not rebuild the state from the seed"
            )
            assert run(client, alpha, loaded, range(1, 3)) == expected[:2], (
                "the trainer could not load the files the model was created from"
            )


@pytest.mark.parametrize(
    "server_env", [{"METRL_SWEEP__INTERVAL": "1", "METRL_SWEEP__RESULT_TTL": "15"}]
)
def test_model_back_on_a_trainer_that_lost_it_starts_from_the_log(
    cluster: Cluster, tmp_path: Path
) -> None:
    """A model moves to another trainer while its first one is unreachable, then
    idles at an auto checkpoint until sweeps delete the tasks it covers. Back on the
    first trainer, it starts from that checkpoint instead of the state that trainer
    kept, and the seq it runs next is admitted behind 64 later ones."""
    alpha = {"x-api-key": cluster.key("alpha")}
    first = cluster.worker
    with httpx.Client(base_url=cluster.url, timeout=30) as client, ExitStack() as stack:
        session = client.post("/api/v1/create_session", headers=alpha).json()["session_id"]
        reference, model = create(client, alpha, session, 0), create(client, alpha, session, 1)
        expected = run(client, alpha, reference, range(1, 106))
        assert run(client, alpha, model, range(1, 3)) == expected[:2]

        grpc_port, system_port = free_ports(2)
        env = cluster.worker_env | {
            "METRL_GRPC_ADDR": f"127.0.0.1:{grpc_port}",
            # Its own, so it does not clash with the first worker's, which keeps
            # its port while stopped.
            "METRL_SYSTEM_ADDR": f"127.0.0.1:{system_port}",
        }
        second = spawn(
            stack, [WORKER], env, stack.enter_context((tmp_path / "second.log").open("wb"))
        )
        # Stopped, so it cannot register again while the model moves.
        first.send_signal(signal.SIGSTOP)
        stack.callback(first.send_signal, signal.SIGCONT)
        cluster.psql("delete_worker", addr=cluster.worker_env["METRL_GRPC_ADDR"])
        # Only the second trainer answers; an auto checkpoint follows seq 40.
        assert run(client, alpha, model, range(3, 41)) == expected[2:40]
        wait_for(
            lambda: cluster.psql("task_seqs", model=model) == "",
            "sweeps never deleted the tasks the auto checkpoint covers",
            timeout=60,
        )
        first.send_signal(signal.SIGCONT)
        second.terminate()
        assert second.wait(timeout=30) == 0, "the second trainer must unregister and stop"

        # Seq 41 is missing, so these wait and fill the pending limit.
        later = [submit(client, alpha, model, seq) for seq in range(42, 106)]
        lsn = cluster.psql("wal_insert_lsn")
        wait_for(
            lambda: cluster.psql("slot_confirmed", lsn=lsn) == "t",
            "the server never applied the waiting tasks",
        )
        step = {"model_id": model, "seq_id": 106, "adam_params": ADAM.model_dump()}
        assert client.post("/api/v1/optim_step", headers=alpha, json=step).status_code == 429
        resumed = client.post(
            "/api/v1/forward_backward", headers=alpha, content=forward_backward(model, 41)
        )
        assert resumed.status_code == 200, (
            "a model whose last applied task was swept refused the seq it runs next"
        )
        requests = [resumed.json()["request_id"], *later]
        assert [outcome(client, alpha, r, timeout=60) for r in requests] == expected[40:105], (
            "the first trainer resumed from the state it kept instead of the log"
        )


# Before the fix, the worker gave up on an engine call after 25s and reported the
# step failed while the engine still applied it; the server also gives up on a
# call after 30s and repeats it.
@pytest.mark.parametrize("mock_fault", ["delay:forward_backward:1:35"])
def test_engine_call_slower_than_the_rpc_timeouts_applies_once(cluster: Cluster) -> None:
    alpha = {"x-api-key": cluster.key("alpha")}
    with httpx.Client(base_url=cluster.url, timeout=30) as client:
        session = client.post("/api/v1/create_session", headers=alpha).json()["session_id"]
        slow, reference = create(client, alpha, session, 0), create(client, alpha, session, 1)
        # The slow model's forward-backward is the engine's first, so it is the
        # one held for 35s.
        requests = [submit(client, alpha, slow, seq) for seq in (1, 2)]
        ran = [outcome(client, alpha, request, timeout=60) for request in requests]
        expected = [outcome(client, alpha, submit(client, alpha, reference, seq)) for seq in (1, 2)]
        assert ran == expected, "a slow step must apply exactly once and report its result"


# The engine's second to fourth calls to create a model take 35s each. The
# server gives up on a Bind after 30s and repeats it, while the first one runs
# to the end; a repeat that rebuilt the model again would only time out again.
@pytest.mark.parametrize(
    "mock_fault", [",".join(f"delay:create_model:{call}:35" for call in (2, 3, 4))]
)
def test_bind_slower_than_the_rpc_timeout_completes(cluster: Cluster) -> None:
    alpha = {"x-api-key": cluster.key("alpha")}
    with httpx.Client(base_url=cluster.url, timeout=30) as client:
        session = client.post("/api/v1/create_session", headers=alpha).json()["session_id"]
        reference = create(client, alpha, session, 0)
        # Binds on its first task, so it creates the engine's first model.
        expected = outcome(client, alpha, submit(client, alpha, reference, 1))
        slow = create(client, alpha, session, 1)
        started = time.monotonic()
        assert outcome(client, alpha, submit(client, alpha, slow, 1), timeout=60) == expected, (
            "a Bind slower than the RPC timeout never completed"
        )
        assert time.monotonic() - started >= 30, "the delay fault did not hold the Bind"

        # Finishing a session while its model's first Bind is still in flight
        # waits for the Bind (or records the trainer after its RPC timeout) and
        # still releases its trainer state instead of leaking it.
        ending_session = client.post("/api/v1/create_session", headers=alpha).json()["session_id"]
        ending = create(client, alpha, ending_session, 0)
        pending = submit(client, alpha, ending, 1)
        wait_for(
            lambda: cluster.metrics(cluster.worker_metrics_url).get("metrl_trainer_models") == 3,
            "the ending model's Bind never reached the trainer",
        )
        finish = client.post(
            f"/api/v1/sessions/{ending_session}/finish",
            headers=alpha,
            json={"reason": {"type": "success"}, "detail": None},
        )
        assert finish.status_code == 200, finish.text
        assert result(client, alpha, pending, timeout=60).json() == {
            "error": "the model's session ended",
            "category": "user",
        }
        wait_for(
            lambda: cluster.metrics(cluster.worker_metrics_url).get("metrl_trainer_models") == 2,
            "the trainer kept a model whose session ended during its first Bind",
            timeout=60,
        )


@pytest.mark.parametrize("worker_extra_env", [{"FAILPOINTS": "worker_reject_output=1*return"}])
def test_forward_backward_whose_output_is_lost_still_trains(
    cluster: Cluster, tmp_path: Path
) -> None:
    """The object store refuses a forward-backward pass's output. Its result
    reads as failed, but its gradients are pending all the same, so a trainer
    that rebuilds the model from the log must apply them too."""
    alpha = {"x-api-key": cluster.key("alpha")}
    with httpx.Client(base_url=cluster.url, timeout=30) as client, ExitStack() as stack:
        session = client.post("/api/v1/create_session", headers=alpha).json()["session_id"]
        model, reference = create(client, alpha, session, 0), create(client, alpha, session, 1)
        # The model's output is the worker's first, so it is the one refused.
        lost = outcome(client, alpha, submit(client, alpha, model, 1))
        assert isinstance(lost, dict) and lost["category"] == "server", (
            f"the output was stored; build metrl-py with --features failpoints: {lost}"
        )
        expected = run(client, alpha, reference, range(1, 5))
        assert outcome(client, alpha, submit(client, alpha, model, 2)) == expected[1]

        cluster.worker.kill()
        cluster.worker.wait()
        env = {name: value for name, value in cluster.worker_env.items() if name != "FAILPOINTS"}
        # On the same address, so its registration replaces the dead one.
        spawn(stack, [WORKER], env, stack.enter_context((tmp_path / "restarted.log").open("wb")))
        assert run(client, alpha, model, range(3, 5)) == expected[2:4], (
            "a rebuilt trainer dropped the gradients of the pass whose output was lost"
        )


def sample(client: httpx.Client, headers: dict[str, str], sampling_session: str) -> httpx.Response:
    """Submits one seeded sample of `[2, 7, 11]` as the session's seq 0."""
    body = {
        "sampling_session_id": sampling_session,
        "seq_id": 0,
        "num_samples": 1,
        "prompt": {"chunks": [{"type": "encoded_text", "tokens": [2, 7, 11]}]},
        "sampling_params": {
            "max_tokens": 4,
            "seed": 3,
            "temperature": 1.0,
            "top_k": -1,
            "top_p": 1.0,
        },
    }
    return client.post("/api/v1/asample", headers=headers, json=body)


def sampled(client: httpx.Client, headers: dict[str, str], sampling_session: str) -> bytes:
    """The encoded result of `sample` on `sampling_session`."""
    future = sample(client, headers, sampling_session)
    assert future.status_code == 200, future.text
    response = result(client, headers, future.json()["request_id"])
    assert response.status_code == 200, response.text
    return response.content


async def trained(client: tinker.ServiceClient) -> tinker.TrainingClient:
    training = await client.create_lora_training_client(base_model="mock", rank=8, seed=5)
    backward = training.forward_backward([datum([7, 11, 4, 9])], "cross_entropy")
    step = training.optim_step(ADAM)
    await backward
    await step
    return training


def test_sampler_saves_sdk_and_isolation(cluster: Cluster) -> None:
    alpha = tinker.ServiceClient(base_url=cluster.url, api_key=cluster.key("alpha"))
    beta = tinker.ServiceClient(base_url=cluster.url, api_key=cluster.key("beta"))

    async def run() -> None:
        ours, theirs = await asyncio.gather(trained(alpha), trained(beta))
        # Names are per model, so another org's model may reuse one.
        saved, other = await asyncio.gather(
            ours.save_weights_for_sampler("step-1"),
            theirs.save_weights_for_sampler("step-1"),
        )
        assert saved.path == f"tinker://{ours.model_id}/sampler_weights/step-1"
        assert other.path == f"tinker://{theirs.model_id}/sampler_weights/step-1"
        # Errors are checked over HTTP: the SDK waits 30s to report each one
        # to a telemetry route Metrl does not serve.
        prompt = tinker.ModelInput.from_ints([2, 7, 11])
        params = tinker.SamplingParams(max_tokens=8, seed=3)

        async def tokens(sampler: tinker.SamplingClient) -> list[int]:
            return (await sampler.sample(prompt, 1, params)).sequences[0].tokens

        step_1, their_step_1, base = await asyncio.gather(
            tokens(await alpha.create_sampling_client(model_path=saved.path)),
            tokens(await beta.create_sampling_client(model_path=other.path)),
            tokens(await alpha.create_sampling_client(base_model="mock")),
        )
        assert step_1 != base, "sampling a checkpoint must apply its weights"
        assert their_step_1 == step_1, "models trained alike must sample alike in any org"
        unnamed = await ours.save_weights_and_get_sampling_client()
        assert await tokens(unnamed) == step_1, "the same weights must sample the same"
        await ours.forward_backward([datum([7, 11, 4, 9])], "cross_entropy")
        await ours.optim_step(ADAM)
        step_2 = await ours.save_weights_and_get_sampling_client()
        assert await tokens(step_2) != step_1, "a later checkpoint must sample its own weights"

        # Inflight sessions of one model move to its newest inflight save;
        # other models' saves and snapshots stay as they were.
        first = await ours.save_weights_and_get_sampling_client(kind="inflight")
        their_first = await theirs.save_weights_and_get_sampling_client(kind="inflight")
        assert await tokens(first) == await tokens(step_2), "an inflight save samples its weights"
        await step(ours)
        step_3 = await tokens(await ours.save_weights_and_get_sampling_client(kind="inflight"))
        await step(ours)
        newest = await tokens(await ours.save_weights_and_get_sampling_client(kind="inflight"))
        assert newest != step_3, "each step must change what the model samples"
        deadline = time.monotonic() + 30
        while await tokens(first) != newest:
            if time.monotonic() > deadline:
                pytest.fail("an inflight session never moved to its model's newest save")
            await asyncio.sleep(0.05)
        assert await tokens(step_2) != newest, "a snapshot session moved with inflight saves"
        assert await tokens(unnamed) == step_1, "a snapshot session moved with inflight saves"
        assert await tokens(their_first) == step_1, "another model's inflight saves moved it"

    asyncio.run(run())


def test_sampler_save_routes(cluster: Cluster) -> None:
    alpha = {"x-api-key": cluster.key("alpha")}
    beta = {"x-api-key": cluster.key("beta")}
    with httpx.Client(base_url=cluster.url, timeout=30) as client:
        session = client.post("/api/v1/create_session", headers=alpha).json()["session_id"]
        model = create(client, alpha, session, 0)
        for seq in (1, 2):
            outcome(client, alpha, submit(client, alpha, model, seq))

        def save(headers: dict[str, str], seq: int, **fields: object) -> httpx.Response:
            body = {"model_id": model, "seq_id": seq} | fields
            return client.post("/api/v1/save_weights_for_sampler", headers=headers, json=body)

        for invalid in (
            {"path": "a", "sampling_session_seq_id": 0},
            {},
            # The name ends a tinker:// path.
            {"path": "a/b"},
            # Below the table's check, which would fail the commit forever.
            {"path": "a", "ttl_seconds": 60},
            {"path": "a", "kind": "inflight"},
            {"sampling_session_seq_id": 0, "kind": "streaming"},
        ):
            assert save(alpha, 3, **invalid).status_code == 400, invalid
        named = {"path": "step-2", "ttl_seconds": 3600, "user_metadata": {"step": "2"}}
        request = save(alpha, 3, **named).json()
        assert save(alpha, 3, **named).json() == request
        assert save(alpha, 3, path="other").status_code == 400
        assert save(beta, 3, **named).status_code == 404
        path = f"tinker://{model}/sampler_weights/step-2"
        assert outcome(client, alpha, request["request_id"]) == {
            "path": path,
            "type": "save_weights_for_sampler",
        }
        taken = outcome(client, alpha, save(alpha, 4, path="step-2").json()["request_id"])
        assert isinstance(taken, dict) and taken["category"] == "user", taken
        # The failed save must not stall the model's later tasks.
        unnamed = save(alpha, 5, sampling_session_seq_id=0).json()["request_id"]
        assert outcome(client, alpha, unnamed) == {
            "sampling_session_id": unnamed,
            "type": "save_weights_for_sampler",
        }
        # A sample's retry gets its request even once its inflight session has
        # moved to a later save.
        inflight = save(alpha, 6, sampling_session_seq_id=1, kind="inflight").json()["request_id"]
        outcome(client, alpha, inflight)
        retried = sample(client, alpha, inflight).json()
        later = save(alpha, 7, sampling_session_seq_id=2, kind="inflight").json()["request_id"]
        outcome(client, alpha, later)
        lsn = cluster.psql("wal_insert_lsn")
        wait_for(
            lambda: cluster.psql("slot_confirmed", lsn=lsn) == "t",
            "the server never applied the later inflight save",
        )
        assert sample(client, alpha, inflight).json() == retried, (
            "a sample retried after its session moved must return its request"
        )

        def sampler(headers: dict[str, str], seq: int, model_path: str) -> httpx.Response:
            sampler_session = sessions[headers["x-api-key"]]
            body = {
                "session_id": sampler_session,
                "sampling_session_seq_id": seq,
                "model_path": model_path,
            }
            return client.post("/api/v1/create_sampling_session", headers=headers, json=body)

        sessions = {
            headers["x-api-key"]: client.post("/api/v1/create_session", headers=headers).json()[
                "session_id"
            ]
            for headers in (alpha, beta)
        }
        named_sampler = sampler(alpha, 0, path).json()
        assert sampler(alpha, 0, path).json() == named_sampler
        assert sampler(beta, 0, path).status_code == 404
        assert sampler(alpha, 1, f"tinker://{model}/weights/step-2").status_code == 400
        assert sampler(alpha, 2, f"tinker://{model}/sampler_weights/missing").status_code == 404

        assert sample(client, beta, unnamed).status_code == 404

        def sampler_record(headers: dict[str, str], sampler: str) -> httpx.Response:
            return client.get(f"/api/v1/samplers/{sampler}", headers=headers)

        named_session = named_sampler["sampling_session_id"]
        assert sampler_record(alpha, named_session).json() == {
            "sampler_id": named_session,
            "base_model": "mock",
            "model_path": path,
        }
        assert sampler_record(alpha, unnamed).json() == {
            "sampler_id": unnamed,
            "base_model": "mock",
            "model_path": None,
        }
        assert sampler_record(beta, named_session).status_code == 404
        assert sampler_record(beta, unnamed).status_code == 404
        # Both saves hold the weights after seq 2, the last step before them.
        samples = [
            sampled(client, alpha, session)
            for session in (named_sampler["sampling_session_id"], unnamed)
        ]
        assert samples[0] == samples[1]

        # A sampling session keeps the checkpoint it was created on, so its
        # retry gets it once the checkpoint's name no longer resolves.
        deleted = client.delete(
            f"/api/v1/training_runs/{model}/checkpoints/sampler_weights/step-2", headers=alpha
        )
        assert deleted.status_code == 204, deleted.text
        wait_for(
            lambda: (
                client.post(
                    "/api/v1/weights_info", headers=alpha, json={"tinker_path": path}
                ).status_code
                == 404
            ),
            "the deleted checkpoint is still found",
        )
        assert sampler(alpha, 0, path).json() == named_sampler


async def step(training: tinker.TrainingClient) -> float:
    """One forward-backward and optimizer step; returns the mock's state hash."""
    backward = training.forward_backward([datum([7, 11, 4, 9])], "cross_entropy")
    applied = training.optim_step(ADAM)
    await backward
    return (await applied).metrics["state_hash:unique"]


async def resumed(client: tinker.ServiceClient, seed: int) -> list[float]:
    """Saves a model's state, keeps training it, and resumes the save in fresh
    models; returns every state hash."""
    ours = await client.create_lora_training_client(base_model="mock", rank=8, seed=seed)
    await step(ours)
    saved = await ours.save_state("step-1")
    assert saved.path == f"tinker://{ours.model_id}/weights/step-1"
    after = await step(ours)

    restored = await client.create_training_client_from_state_with_optimizer(saved.path)
    weights_only = await client.create_training_client_from_state(saved.path)
    assert re.fullmatch(r"[0-9a-f-]{36}:train:\d+", restored.model_id), restored.model_id
    assert restored.get_info().lora_rank == 8
    # A model loads the files its path named when it was created, even once a
    # later save replaces them.
    await ours.save_state("step-1", overwrite=True)
    later = await step(ours)
    # Another seed, so only the load can make it match; the load must drop
    # the gradients this pass leaves pending.
    existing = await client.create_lora_training_client(base_model="mock", rank=8, seed=seed + 1)
    await existing.forward_backward([datum([3, 3, 8, 1])], "cross_entropy")
    with pytest.warns(FutureWarning):
        loading = existing.load_state_with_optimizer(saved.path)
    response = await loading
    assert (response.path, response.model_id) == (saved.path, existing.model_id)

    async def logprobs(training: tinker.TrainingClient) -> list[float]:
        output = await training.forward([datum([7, 11, 4, 9])], "cross_entropy")
        return output.loss_fn_outputs[0]["logprobs"].tolist()

    assert await logprobs(weights_only) == await logprobs(restored), (
        "a model created without the optimizer must still load the saved weights"
    )
    hashes = [after, later]
    hashes += [await step(restored), await step(weights_only), await step(existing)]
    assert hashes[2] == after, "a model created from a save must train as the original"
    assert hashes[3] != after, "a model created without the optimizer must start a fresh one"
    assert hashes[4] == later, (
        "a load must read the save that holds the name then, without pending gradients"
    )
    return hashes


@pytest.mark.parametrize("servers", [3])
def test_training_saves_sdk_and_isolation(cluster: Cluster) -> None:
    alpha = tinker.ServiceClient(base_url=cluster.url, api_key=cluster.key("alpha"))
    beta = tinker.ServiceClient(base_url=cluster.url, api_key=cluster.key("beta"))

    async def run() -> None:
        # Names are per model, so both orgs save as "step-1"; different seeds,
        # so a load of the other org's save would show.
        interleaved = await asyncio.gather(resumed(alpha, 5), resumed(beta, 7))
        alone = [await resumed(alpha, 5), await resumed(beta, 7)]
        assert interleaved == alone, "one org's saves and loads changed another org's"
        ours, theirs = interleaved
        assert ours != theirs, "the orgs' models must train apart"

    asyncio.run(run())


def test_training_save_routes(cluster: Cluster) -> None:
    alpha = {"x-api-key": cluster.key("alpha")}
    beta = {"x-api-key": cluster.key("beta")}
    with httpx.Client(base_url=cluster.url, timeout=30) as client:
        session = client.post("/api/v1/create_session", headers=alpha).json()["session_id"]
        model = create(client, alpha, session, 0)
        outcome(client, alpha, submit(client, alpha, model, 1))

        def post(route: str, headers: dict[str, str], **body: object) -> httpx.Response:
            return client.post(f"/api/v1/{route}", headers=headers, json=body)

        rng = random.Random(0)

        def text(length: int) -> str:
            # Incompressible, so Postgres cannot keep a longer row inline.
            return "".join(rng.choices(string.ascii_letters + string.digits, k=length))

        name = text(128)
        metadata = {"k": text(504)}
        assert len(json.dumps(metadata, separators=(",", ":"))) == 512
        for invalid in (
            {},
            {"path": "a/b"},
            {"path": "a", "ttl_seconds": 60},
            {"path": name + "a"},
            {"path": "a", "user_metadata": {"k": text(505)}},
        ):
            for route in ("save_weights", "save_weights_for_sampler"):
                response = post(route, alpha, model_id=model, seq_id=2, **invalid)
                assert response.status_code == 400, (route, invalid)

        # Saves as large as the API takes must not make the view resync; a row
        # Postgres moves out of line streams its unchanged columns without values.
        largest = create(client, alpha, session, 9)
        outcome(client, alpha, submit(client, alpha, largest, 1))
        slot = cluster.psql("slot_name")
        for seq, (route, extra) in enumerate(
            (
                ("save_weights", {}),
                ("save_weights", {"overwrite": True}),
                ("save_weights_for_sampler", {}),
            ),
            start=2,
        ):
            body = {"model_id": largest, "seq_id": seq, "path": name, "user_metadata": metadata}
            response = post(route, alpha, **body | extra)
            assert response.status_code == 200, response.text
            saved = outcome(client, alpha, response.json()["request_id"])
            assert isinstance(saved, dict) and "path" in saved, saved
        lsn = cluster.psql("wal_insert_lsn")
        wait_for(
            lambda: cluster.psql("slot_confirmed", lsn=lsn) == "t",
            "the server never applied the saves",
        )
        assert cluster.psql("slot_name") == slot, (
            "a save as large as the API takes resynced the view"
        )
        named = {"path": "ckpt", "ttl_seconds": 3600, "user_metadata": {"step": "1"}}
        request = post("save_weights", alpha, model_id=model, seq_id=2, **named).json()
        assert post("save_weights", alpha, model_id=model, seq_id=2, **named).json() == request
        assert post("save_weights", alpha, model_id=model, seq_id=2, path="b").status_code == 400
        assert post("save_weights", beta, model_id=model, seq_id=2, **named).status_code == 404
        path = f"tinker://{model}/weights/ckpt"
        assert outcome(client, alpha, request["request_id"]) == {
            "path": path,
            "type": "save_weights",
        }
        taken = post("save_weights", alpha, model_id=model, seq_id=3, path="ckpt").json()
        failed = outcome(client, alpha, taken["request_id"])
        assert isinstance(failed, dict) and failed["category"] == "user", failed
        # Training and sampler checkpoints are named apart.
        sampler = post("save_weights_for_sampler", alpha, model_id=model, seq_id=4, path="ckpt")
        assert outcome(client, alpha, sampler.json()["request_id"]) == {
            "path": f"tinker://{model}/sampler_weights/ckpt",
            "type": "save_weights_for_sampler",
        }

        target = create(client, alpha, session, 1)
        for invalid in (
            {"path": f"tinker://{model}/sampler_weights/ckpt"},
            {"path": "ckpt"},
            {"path": path, "weights_access_token": "token"},
            {"path": path, "optimizer_config": {"type": "dimuon"}},
            {"path": path, "session_id": session, "model_seq_id": 3},
            {"path": path, "seq_id": None},
            {"path": f"tinker://{model}/weights/{name}a"},
        ):
            body = {"model_id": target, "seq_id": 1, "optimizer": True} | invalid
            assert post("load_weights", alpha, **body).status_code == 400, invalid

        # The SDK sends a model's next seqs even after one was refused, so a
        # load that cannot run still takes its seq and fails as a user error.
        def load_fails(headers: dict[str, str], body: dict[str, object]) -> None:
            response = post("load_weights", headers, **body)
            assert response.status_code == 200, (body, response.text)
            failed = outcome(client, headers, response.json()["request_id"])
            assert isinstance(failed, dict) and failed["category"] == "user", (body, failed)

        missing = f"tinker://{model}/weights/missing"
        load = {"model_id": target, "seq_id": 1, "optimizer": True}
        load_fails(alpha, load | {"path": missing})
        theirs = client.post("/api/v1/create_session", headers=beta).json()["session_id"]
        their_model = create(client, beta, theirs, 0)
        load_fails(beta, load | {"model_id": their_model, "path": path})
        other_rank = {
            "session_id": session,
            "model_seq_id": 2,
            "base_model": "mock",
            "lora_config": {"rank": 4},
        }
        narrow = post("create_model", alpha, **other_rank).json()["model_id"]
        load_fails(alpha, load | {"model_id": narrow, "path": path})
        # The failed load still let the model's next seq run.
        load = load | {"seq_id": 2}
        loaded = post("load_weights", alpha, **load, path=path).json()
        assert outcome(client, alpha, loaded["request_id"]) == {
            "path": path,
            "model_id": target,
            "type": "load_weights",
        }

        # Addressed by session, a load creates the model on the checkpoint's
        # base and rank.
        by_session = {"session_id": session, "model_seq_id": 3, "path": path, "optimizer": False}
        created = post("load_weights", alpha, **by_session).json()
        assert created["model_id"] == f"{session}:train:3"
        assert post("load_weights", alpha, **by_session).json() == created
        assert outcome(client, alpha, created["request_id"]) == {
            "path": path,
            "model_id": created["model_id"],
            "type": "load_weights",
        }
        info = post("get_info", alpha, model_id=created["model_id"]).json()
        assert (info["model_name"], info["lora_rank"]) == ("mock", 8)
        for changed in ({"optimizer": True}, {"path": missing}, {"base_model": "other"}):
            assert post("load_weights", alpha, **by_session | changed).status_code == 400, changed
        taken = {"session_id": session, "model_seq_id": 3, "base_model": "mock"}
        assert post("create_model", alpha, **taken, lora_config={"rank": 8}).status_code == 400
        new_seq = by_session | {"model_seq_id": 4}
        assert post("load_weights", alpha, **new_seq | {"path": missing}).status_code == 404
        assert post("load_weights", alpha, **new_seq, base_model="other").status_code == 400
        assert post("load_weights", beta, **new_seq).status_code == 404
        assert post("load_weights", beta, **new_seq | {"session_id": theirs}).status_code == 404

        info = {
            "base_model": "mock",
            "optimizer_config": {"type": "adamw"},
            "is_lora": True,
            "lora_rank": 8,
            "train_unembed": True,
            "train_mlp": True,
            "train_attn": True,
        }
        assert post("weights_info", alpha, tinker_path=path).json() == info
        sampler_path = f"tinker://{model}/sampler_weights/ckpt"
        assert post("weights_info", alpha, tinker_path=sampler_path).json() == info
        assert post("weights_info", beta, tinker_path=path).status_code == 404
        assert post("weights_info", alpha, tinker_path=missing).status_code == 404
        assert post("weights_info", alpha, tinker_path="ckpt").status_code == 400


@pytest.mark.parametrize("mock_fault", ["delay:sample:*:1"])
def test_org_quotas_answer_429_until_usage_drops(cluster: Cluster) -> None:
    """An org's quotas bound its models with a live session, each model's
    pending tasks, and its samples in flight. Past one a request answers 429,
    which the SDK retries, until the usage drops; another org is held only to
    its own."""
    quotas = ["--max-models", "2", "--max-pending-per-model", "3", "--max-sampling-inflight", "2"]
    subprocess.run(
        [SERVER, "org", "set-quotas", "--org", "alpha", *quotas], env=cluster.env, check=True
    )
    # Created after the quotas, so a server that has the key has them too.
    alpha = {"x-api-key": cluster.key("alpha")}
    beta = {"x-api-key": cluster.key("beta")}
    with httpx.Client(base_url=cluster.url, timeout=30) as client:

        def session(headers: dict[str, str]) -> str:
            return client.post("/api/v1/create_session", headers=headers).json()["session_id"]

        def model(headers: dict[str, str], session: str, index: int) -> httpx.Response:
            body = {
                "session_id": session,
                "model_seq_id": index,
                "base_model": "mock",
                "lora_config": {"rank": 8},
            }
            return client.post("/api/v1/create_model", headers=headers, json=body)

        def step(headers: dict[str, str], model: str, seq: int) -> httpx.Response:
            body = {"model_id": model, "seq_id": seq, "adam_params": ADAM.model_dump()}
            return client.post("/api/v1/optim_step", headers=headers, json=body)

        def finish(headers: dict[str, str], session: str) -> int:
            body = {"reason": {"type": "success"}, "detail": None}
            url = f"/api/v1/sessions/{session}/finish"
            return client.post(url, headers=headers, json=body).status_code

        def sampler(headers: dict[str, str], session: str) -> str:
            body = {"session_id": session, "sampling_session_seq_id": 0, "base_model": "mock"}
            created = client.post("/api/v1/create_sampling_session", headers=headers, json=body)
            return created.json()["sampling_session_id"]

        def sample(headers: dict[str, str], sampler: str, seq: int) -> httpx.Response:
            body = {
                "sampling_session_id": sampler,
                "seq_id": seq,
                "num_samples": 1,
                "prompt": {"chunks": [{"type": "encoded_text", "tokens": [2, 7, 11]}]},
                "sampling_params": {
                    "max_tokens": 4,
                    "seed": 3,
                    "temperature": 1,
                    "top_k": -1,
                    "top_p": 1,
                },
            }
            return client.post("/api/v1/asample", headers=headers, json=body)

        first, theirs = session(alpha), session(beta)
        ours = [model(alpha, first, index) for index in range(2)]
        assert [response.status_code for response in ours] == [200, 200]
        # Another org cannot finish the session, which the limit still counts.
        assert finish(beta, first) == 404
        over = model(alpha, first, 2)
        assert over.status_code == 429, over.text
        assert over.headers["retry-after"] == "1"
        assert model(alpha, first, 0).json() == ours[0].json(), (
            "a retry must not count against max_models"
        )
        others = [model(beta, theirs, index) for index in range(3)]
        assert all(response.status_code == 200 for response in others), (
            "another org's models counted against its limit"
        )
        assert [finish(alpha, first), finish(alpha, first)] == [200, 200], (
            "a finish the SDK retries must succeed"
        )
        # Answered from Postgres, though creating a model put the session in
        # the server's memory; the SDK stops heartbeating once it reads 410.
        heartbeat = {"session_id": first}
        assert (
            client.post("/api/v1/session_heartbeat", headers=alpha, json=heartbeat).status_code
            == 410
        )
        live = session(alpha)
        created = model(alpha, live, 0)
        assert created.status_code == 200, (
            "models whose session finished still counted against max_models"
        )
        ended = step(alpha, ours[0].json()["model_id"], 1)
        assert ended.status_code == 410, f"a finished session's model took a task: {ended.text}"

        # Seq 1 is missing, so every later task waits for it.
        waiting = created.json()["model_id"]
        pending = [step(alpha, waiting, seq) for seq in (2, 3, 4)]
        assert [response.status_code for response in pending] == [200] * 3
        # The limit counts the pending tasks in the server's view.
        lsn = cluster.psql("wal_insert_lsn")
        wait_for(
            lambda: cluster.psql("slot_confirmed", lsn=lsn) == "t",
            "the server never applied the pending tasks",
        )
        assert step(alpha, waiting, 5).status_code == 429
        their_waiting = others[0].json()["model_id"]
        theirs_pending = [step(beta, their_waiting, seq) for seq in (2, 3, 4, 5)]
        assert [response.status_code for response in theirs_pending] == [200] * 4, (
            "another org's model is held to the default of 64 pending tasks"
        )
        # Its model's owner fails the tasks still pending once the session ends.
        assert finish(alpha, live) == 200
        for response in pending:
            failed = result(client, alpha, response.json()["request_id"]).json()
            assert failed == {"error": "the model's session ended", "category": "user"}

        # Each sample holds the trainer for a second. The other org's sample
        # runs first, so counting every org's samples would refuse ours.
        assert sample(beta, sampler(beta, theirs), 0).status_code == 200
        ours_sampler = sampler(alpha, session(alpha))
        running = [sample(alpha, ours_sampler, seq) for seq in range(2)]
        assert [response.status_code for response in running] == [200, 200], running[1].text
        assert sample(alpha, ours_sampler, 2).status_code == 429
        for response in running:
            assert result(client, alpha, response.json()["request_id"]).status_code == 200
        assert sample(alpha, ours_sampler, 2).status_code == 200, (
            "finished samples still counted against max_sampling_inflight"
        )


def test_storage_limit_fails_saves_until_checkpoints_are_deleted(cluster: Cluster) -> None:
    """Named checkpoints count against their org's storage limit; once they hold
    it, named saves fail as user errors until a deleted checkpoint frees room."""
    keys = {org: cluster.key(org) for org in ("alpha", "beta")}
    admin = {
        org: tinker.AdminClient(base_url=cluster.url, api_key=key) for org, key in keys.items()
    }
    rest = tinker.RestClient(base_url=cluster.url, api_key=keys["alpha"])
    headers = {org: {"x-api-key": key} for org, key in keys.items()}

    def usage(org: str) -> tuple[int, int]:
        [item] = admin[org].get_current_checkpoint_storage_usage().result().data
        return item.checkpoint_count, item.size_bytes

    def limit(org: str, *max_bytes: str) -> None:
        subprocess.run(
            [SERVER, "org", "set-storage-limit", "--org", org, *max_bytes],
            env=cluster.env,
            check=True,
        )

    with httpx.Client(base_url=cluster.url, timeout=30) as client:
        models = {}
        for org, org_headers in headers.items():
            session = client.post("/api/v1/create_session", headers=org_headers).json()
            models[org] = create(client, org_headers, session["session_id"], 0)

        def save(org: str, seq: int, route: str = "save_weights", **fields: object) -> object:
            body = {"model_id": models[org], "seq_id": seq} | fields
            response = client.post(f"/api/v1/{route}", headers=headers[org], json=body)
            assert response.status_code == 200, response.text
            return outcome(client, headers[org], response.json()["request_id"])

        assert usage("alpha") == (0, 0)
        save("alpha", 1, path="first")
        count, size = usage("alpha")
        assert (count, size > 0) == (1, True)
        # Full once the checkpoints hold the limit, so the next named save fails.
        limit("alpha", "--max-bytes", str(size))
        for seq, route, name in (
            (2, "save_weights", "second"),
            (3, "save_weights_for_sampler", "s"),
        ):
            failed = save("alpha", seq, route, path=name)
            assert isinstance(failed, dict) and failed["category"] == "user", failed
        # An unnamed sampler save backs one sampling client and does not count.
        unnamed = save("alpha", 4, "save_weights_for_sampler", sampling_session_seq_id=0)
        assert isinstance(unnamed, dict) and "sampling_session_id" in unnamed, unnamed
        assert usage("alpha") == (1, size)
        # The limit is the org's own.
        save("beta", 1, path="first")
        save("beta", 2, path="second")
        assert usage("beta") == (2, 2 * size)

        their_path = f"tinker://{models['beta']}/weights/first"
        with pytest.raises(tinker.NotFoundError):
            rest.delete_checkpoint_from_tinker_path(their_path).result()
        path = f"tinker://{models['alpha']}/weights/first"
        rest.delete_checkpoint_from_tinker_path(path).result()
        assert usage("alpha") == (0, 0)
        assert usage("beta") == (2, 2 * size)
        wait_for(
            lambda: (
                client.post(
                    "/api/v1/weights_info", headers=headers["alpha"], json={"tinker_path": path}
                ).status_code
                == 404
            ),
            "the deleted checkpoint is still found",
        )
        assert save("alpha", 5, path="second") == {
            "path": f"tinker://{models['alpha']}/weights/second",
            "type": "save_weights",
        }
        # An expired checkpoint frees its room before any sweep runs, and its
        # name with it.
        cluster.psql("expire_checkpoint", model=models["alpha"], name="second")
        assert usage("alpha") == (0, 0)
        second = {"tinker_path": f"tinker://{models['alpha']}/weights/second"}
        # The view applies the expiry through CDC; the first sweep runs only
        # after 600s, so this is not a sweep's doing.
        wait_for(
            lambda: (
                client.post(
                    "/api/v1/weights_info", headers=headers["alpha"], json=second
                ).status_code
                == 404
            ),
            "the expired checkpoint is still found",
        )
        with pytest.raises(tinker.NotFoundError):
            rest.delete_checkpoint_from_tinker_path(second["tinker_path"]).result()
        assert save("alpha", 6, path="second") == {
            "path": f"tinker://{models['alpha']}/weights/second",
            "type": "save_weights",
        }
        # Without --max-bytes the org has no limit.
        limit("alpha")
        save("alpha", 7, path="third")
        assert usage("alpha") == (2, 2 * size)


PROMPT = [2, 7, 11]


def rl_datum(completion: list[int], logprobs: list[float], advantage: float) -> tinker.Datum:
    """An `importance_sampling` datum that trains on the completion only."""
    tokens = [*PROMPT, *completion]
    prompt = len(PROMPT) - 1
    return tinker.Datum(
        model_input=tinker.ModelInput.from_ints(tokens[:-1]),
        loss_fn_inputs={
            "target_tokens": tinker.TensorData(data=tokens[1:], dtype="int64"),
            "logprobs": tinker.TensorData(data=[0.0] * prompt + logprobs, dtype="float32"),
            "advantages": tinker.TensorData(
                data=[0.0] * prompt + [advantage] * len(completion), dtype="float32"
            ),
        },
    )


async def rl(client: tinker.ServiceClient, wanted: int) -> list[Any]:
    """Three rounds of sample, reward, and train with `importance_sampling`,
    rewarding tokens of parity `wanted`; returns every observable result."""
    training = await client.create_lora_training_client(base_model="mock", rank=8, seed=5)
    trace: list[Any] = []
    for _ in range(3):
        sampler = await training.save_weights_and_get_sampling_client()
        sampled = await sampler.sample(
            tinker.ModelInput.from_ints(PROMPT), 4, tinker.SamplingParams(max_tokens=6, seed=1)
        )
        completions = [(s.tokens, s.logprobs or []) for s in sampled.sequences]
        rewards = [
            sum(token % 2 == wanted for token in tokens) / len(tokens) for tokens, _ in completions
        ]
        data = [rl_datum(*c, r) for c, r in zip(completions, rewards, strict=True)]
        backward = training.forward_backward(data, "importance_sampling")
        step = training.optim_step(ADAM)
        output, applied = await backward, await step
        for (_, sampled_logprobs), out in zip(completions, output.loss_fn_outputs, strict=True):
            learner = out["logprobs"].tolist()[len(PROMPT) - 1 :]
            assert learner == pytest.approx(sampled_logprobs, abs=1e-6), (
                "the trainer must score sampled tokens as the sampler drew them"
            )
        # On-policy the ratio is 1, so the loss is minus the summed advantages.
        expected = -sum(r * len(t) for (t, _), r in zip(completions, rewards, strict=True))
        assert output.metrics["loss:sum"] == pytest.approx(expected, rel=1e-5)
        trace += [[tokens for tokens, _ in completions], output.metrics, applied.metrics]
    # Halving the sampler's probabilities doubles every ratio; `forward`
    # scores both at the same weights and leaves them as they were.
    halved = [
        rl_datum(tokens, [lp - math.log(2) for lp in logprobs], r)
        for (tokens, logprobs), r in zip(completions, rewards, strict=True)
    ]
    same = await training.forward(data, "importance_sampling")
    off_policy = await training.forward(halved, "importance_sampling")
    assert off_policy.metrics["loss:sum"] == pytest.approx(2 * same.metrics["loss:sum"], rel=1e-5)
    return trace


def test_importance_sampling_loop(cluster: Cluster) -> None:
    alpha = tinker.ServiceClient(base_url=cluster.url, api_key=cluster.key("alpha"))
    beta = tinker.ServiceClient(base_url=cluster.url, api_key=cluster.key("beta"))

    async def run() -> None:
        interleaved = await asyncio.gather(rl(alpha, 1), rl(beta, 0))
        alone = [await rl(alpha, 1), await rl(beta, 0)]
        assert interleaved == alone, "one org's RL loop changed another org's"
        ours, theirs = interleaved
        assert ours[0] == theirs[0], "both orgs start from the same weights"
        assert ours[2] != theirs[2], "different advantages must train different weights"
        assert ours[3] != ours[0], "each round must sample the weights the last one trained"

    asyncio.run(run())


def test_server_whose_view_lags_answers_from_postgres(cluster: Cluster, tmp_path: Path) -> None:
    """A second server applies no commit after its startup scan, standing for one
    whose CDC lags. It answers a save from Postgres once the model's owner ran
    it, and sampling that checkpoint there right away must not return 404, which
    the SDK does not retry; nor may the retry of a load whose checkpoint was
    deleted since."""
    alpha = {"x-api-key": cluster.key("alpha")}
    http, grpc, system = free_ports(3)
    lagging_env = cluster.env | {
        "METRL_HTTP_ADDR": f"127.0.0.1:{http}",
        "METRL_GRPC_ADDR": f"127.0.0.1:{grpc}",
        "METRL_SYSTEM_ADDR": f"127.0.0.1:{system}",
        # It takes no lease, so the model stays with the first server even when
        # it ranks the lagging one first.
        "FAILPOINTS": "cdc_skip_commits=return;lease_skip_renewals=return",
    }
    with ExitStack() as stack:
        owner = stack.enter_context(httpx.Client(base_url=cluster.url, timeout=30))
        session = owner.post("/api/v1/create_session", headers=alpha).json()["session_id"]
        model = create(owner, alpha, session, 0)
        outcome(owner, alpha, submit(owner, alpha, model, 1))
        spawn(stack, [SERVER], lagging_env, stack.enter_context((tmp_path / "lag.log").open("wb")))
        lagging = stack.enter_context(httpx.Client(base_url=f"http://127.0.0.1:{http}", timeout=30))

        def session_on(client: httpx.Client, headers: dict[str, str]) -> httpx.Response:
            return client.post("/api/v1/create_session", headers=headers)

        def serving() -> bool:
            try:
                return session_on(lagging, alpha).status_code == 200
            except httpx.TransportError:
                return False

        wait_for(serving, "the lagging server never answered")
        late = {"x-api-key": cluster.key("late")}
        assert session_on(lagging, late).status_code == 401, (
            "the lagging server applied a commit; build it with --features failpoints"
        )

        def save(seq: int, **fields: object) -> str:
            body = {"model_id": model, "seq_id": seq} | fields
            response = lagging.post("/api/v1/save_weights_for_sampler", headers=alpha, json=body)
            assert response.status_code == 200, response.text
            return response.json()["request_id"]

        path = f"tinker://{model}/sampler_weights/fresh"
        named = save(2, path="fresh")
        assert outcome(lagging, alpha, named, timeout=30) == {
            "path": path,
            "type": "save_weights_for_sampler",
        }
        unnamed = save(3, sampling_session_seq_id=0)
        assert outcome(lagging, alpha, unnamed, timeout=30) == {
            "sampling_session_id": unnamed,
            "type": "save_weights_for_sampler",
        }

        def samples(client: httpx.Client) -> list[bytes]:
            body = {
                "session_id": session_on(client, alpha).json()["session_id"],
                "sampling_session_seq_id": 0,
                "model_path": path,
            }
            created = client.post("/api/v1/create_sampling_session", headers=alpha, json=body)
            assert created.status_code == 200, created.text
            session = created.json()["sampling_session_id"]
            return [sampled(client, alpha, session), sampled(client, alpha, unnamed)]

        assert samples(lagging) == samples(owner), "the lagging server sampled other weights"

        def post(client: httpx.Client, route: str, **body: object) -> httpx.Response:
            response = client.post(f"/api/v1/{route}", headers=alpha, json=body)
            assert response.status_code == 200, response.text
            return response

        saved = post(owner, "save_weights", model_id=model, seq_id=4, path="state")
        outcome(owner, alpha, saved.json()["request_id"])
        load = {"model_id": model, "seq_id": 5, "path": f"tinker://{model}/weights/state"}
        loaded = post(owner, "load_weights", **load, optimizer=True).json()
        outcome(owner, alpha, loaded["request_id"])
        rest = f"/api/v1/training_runs/{model}/checkpoints/weights/state"
        assert owner.delete(rest, headers=alpha).status_code == 204
        assert post(lagging, "load_weights", **load, optimizer=True).json() == loaded, (
            "a load's retry missed the task once its checkpoint was deleted"
        )
