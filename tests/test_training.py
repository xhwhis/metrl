import asyncio
import itertools
import math
import random
import signal
import subprocess
import sys
import time
from collections.abc import Awaitable
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import pytest
import tinker
from conftest import (
    SERVER,
    WORKER,
    Cluster,
    free_ports,
    spawn,
    wait_for,
)
from tcp_proxy import TcpProxy
from tinker import types
from tinker.proto import tinker_public_pb2
from tinker.proto.response_conv import deserialize_forward_backward_output
from training import ADAM, create, datum, forward_backward, outcome, result, run, submit

# How long the trainer holds every sample and forward-backward pass, so a kill
# lands while some are in flight.
HOLD = 0.5
PROMPT = [2, 7, 11]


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
    tokenizer = training.get_tokenizer()
    encoded = tokenizer.encode("Hello world")
    assert encoded and tokenizer.decode(encoded) == "Hello world"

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
        assert heartbeat.json() == {"type": "session_heartbeat"}, heartbeat.text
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


def test_training_routes(cluster: Cluster, monkeypatch: pytest.MonkeyPatch) -> None:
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
        # Routes Metrl lacks answer 400 saying so, which the SDK's clients do
        # not retry, while they retry any 5xx for 5 minutes. Its error report
        # would wait 30s on the telemetry route, which stays unknown.
        monkeypatch.setenv("TINKER_TELEMETRY", "0")
        rest = tinker.RestClient(base_url=cluster.url, api_key=alpha["x-api-key"])
        started = time.monotonic()
        with pytest.raises(tinker.BadRequestError, match="does not implement"):
            rest.assign_session_project(session, "proj-1").result()
        assert time.monotonic() - started < 10, "the SDK retried a route Metrl lacks"
        assert client.post("/api/v1/create_custom_loss", headers=alpha).status_code == 400
        assert client.post("/api/v1/telemetry", headers=alpha).status_code == 404
        changed_retry = body | {"lora_config": {"rank": 4, "seed": 5}}
        response = client.post("/api/v1/create_model", headers=alpha, json=changed_retry)
        assert response.status_code == 400
        for invalid in (
            {"base_model": "missing"},
            {"lora_config": {"rank": 65}},
            {"lora_config": {"rank": 0}},
            {
                "lora_config": {
                    "rank": 8,
                    "train_mlp": False,
                    "train_attn": False,
                    "train_unembed": False,
                }
            },
            {"optimizer_config": {"type": "dimuon"}},
        ):
            request = body | {"model_seq_id": 1} | invalid
            response = client.post("/api/v1/create_model", headers=alpha, json=request)
            assert response.status_code == 400, invalid
        changed_layers = body | {"lora_config": {"rank": 8, "seed": 5, "train_mlp": False}}
        assert (
            client.post("/api/v1/create_model", headers=alpha, json=changed_layers).status_code
            == 400
        )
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
            "/api/v1/forward_backward",
            headers=alpha,
            content=forward_backward(model, 3, "stable_reinforce"),
        ).json()
        assert result(client, alpha, unsupported["request_id"]).json() == {
            "error": "loss_fn stable_reinforce is not supported",
            "category": "user",
        }
        # Longer than the base's max_context_length, or with provenance no
        # engine reads, a datum fails its task as a user error at run time, and
        # so does a request with head losses, so the seq still lets later ones
        # run. Prost drops fields the server's tinker.proto lacks, so a missed
        # SDK upgrade would run the head-loss request as if it had none.
        tokens = [7] * 4097
        long = tinker.Datum(
            model_input=tinker.ModelInput.from_ints(tokens),
            loss_fn_inputs={
                "target_tokens": tinker.TensorData(data=tokens, dtype="int64"),
                "weights": tinker.TensorData(data=[1.0] * len(tokens), dtype="float32"),
            },
        )
        span: types.ProvenanceSpans = [types.PromptProvenanceSpan(sequence_id="sample-0", length=4)]
        traced = datum([7, 11, 4, 9]).with_provenance(model_input=span, loss_fn_inputs=span)
        # The SDK's types cannot express head losses yet, only its wire format.
        headed = tinker_public_pb2.ForwardBackwardRequest.FromString(forward_backward(model, 6))
        headed.head_losses["value"].loss_fn = "mse"
        for content, error in (
            (
                forward_backward(model, 4, data=[long]),
                "data[0].model_input holds 4097 tokens, above the base's max_context_length 4096",
            ),
            (
                forward_backward(model, 5, data=[traced]),
                "data[0]: routing replay data for sequence sample-0 not found",
            ),
            (headed.SerializeToString(), "head_losses are not supported"),
        ):
            failed = client.post("/api/v1/forward_backward", headers=alpha, content=content)
            assert result(client, alpha, failed.json()["request_id"]).json() == {
                "error": error,
                "category": "user",
            }

        # Seq 7 is missing, so every later task waits for it.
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
        unblocked = submit(alpha, 7)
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


def test_takeover_returns_the_kept_result_instead_of_repeating_a_step(
    cluster: Cluster, tmp_path: Path
) -> None:
    """The owner dies after the trainer ran a task but before the outcome is
    committed. The next owner dispatches the same seq; a step must apply once."""
    alpha = {"x-api-key": cluster.key("alpha")}
    with httpx.Client(base_url=cluster.url, timeout=30) as client:
        session = client.post("/api/v1/create_session", headers=alpha).json()["session_id"]
        reference, model = (create(client, alpha, session, n) for n in range(2))
        expected = [
            outcome(client, alpha, submit(client, alpha, reference, seq)) for seq in range(1, 5)
        ]
        assert expected[1] != expected[3], "the second step must change the model"
        ran = [outcome(client, alpha, submit(client, alpha, model, seq)) for seq in (1, 2)]
        assert ran == expected[:2], "models with the same seed and inputs must agree"

        with ExitStack() as stack:
            cluster.psql_background(stack, "hold_model_lock", models=model)
            wait_for(
                lambda: cluster.psql("model_lock_held") == "t", "the model lock was never held"
            )
            backward = submit(client, alpha, model, 3)
            wait_for(
                lambda: cluster.psql("outcome_blocked") == "1",
                "the owner never ran seq 3 and waited to commit it",
            )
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
        # The task's history shows both owners sending seq 3 to the one
        # trainer; calls that failed and were retried are left out.
        attempts = [
            line.split("\t")
            for line in subprocess.run(
                [SERVER, "task", "attempts", "--model", model, "--seq", "3"],
                env=cluster.env,
                check=True,
                stdout=subprocess.PIPE,
                text=True,
            ).stdout.splitlines()
        ]
        answered = [(generation, answer) for _, generation, _, _, _, answer, *_ in attempts]
        assert [entry for entry in answered if entry[1] != "error"] == [
            ("1", "done"),
            ("2", "done"),
        ], attempts
        assert len({worker for _, _, worker, *_ in attempts}) == 1, attempts


def test_owner_that_cannot_renew_stops_its_models_until_it_can(cluster: Cluster) -> None:
    """Lease renewals stall behind a row lock on a model while its owner ran seq
    3 and waits to commit it. Before the lease lapses the owner stops its models
    instead of running them on a lease it may have lost; once renewals go through
    again it runs them again, and the step that ran before it stopped applies
    once."""
    alpha = {"x-api-key": cluster.key("alpha")}

    def metric(series: str) -> float:
        return cluster.metrics(cluster.server_metrics_urls[0])[series]

    with httpx.Client(base_url=cluster.url, timeout=30) as client:
        session = client.post("/api/v1/create_session", headers=alpha).json()["session_id"]
        reference, model = (create(client, alpha, session, n) for n in range(2))
        expected = [
            outcome(client, alpha, submit(client, alpha, reference, seq)) for seq in range(1, 5)
        ]
        ran = [outcome(client, alpha, submit(client, alpha, model, seq)) for seq in (1, 2)]
        assert ran == expected[:2], "models with the same seed and inputs must agree"
        assert metric("metrl_models_owned") == 2
        assert metric("metrl_lease_fenced_total") == 0
        before_generation = int(cluster.psql("model_generation", model=model))

        with ExitStack() as stack:
            cluster.psql_background(stack, "hold_model_lock", models=model)
            wait_for(
                lambda: cluster.psql("model_lock_held") == "t", "the model lock was never held"
            )
            backward = submit(client, alpha, model, 3)
            # A commit that timed out and was sent again waits too.
            wait_for(
                lambda: int(cluster.psql("outcome_blocked")) >= 1,
                "the owner never ran seq 3 and waited to commit it",
            )
            # 7s after the last renewal that went through, at most 3s before
            # the lock.
            wait_for(
                lambda: metric("metrl_lease_fenced_total") == 1,
                "the owner kept its models though it could not renew",
                timeout=15,
            )
            # Its last renewal went through up to 7s before, and the lease runs
            # for 10s after it.
            assert model in owners(cluster), "the owner stopped only after its lease lapsed"
            assert metric("metrl_models_owned") == 0, "the owner still runs a model"
            # The renewals and the commit it gave up on still wait on the
            # lock; they must not land.
            cluster.psql("terminate_lock_waiters")
            cluster.psql("release_model_lock")

        assert outcome(client, alpha, backward, timeout=30) == expected[2]
        assert outcome(client, alpha, submit(client, alpha, model, 4)) == expected[3], (
            "the step that ran before the owner stopped applied twice or not at all"
        )
        assert metric("metrl_models_owned") == 2, "the owner did not take its models back"
        assert int(cluster.psql("model_generation", model=model)) > before_generation, (
            "re-acquiring a model after self-fencing must advance generation"
        )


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
            expected[org] = []
            # Wait for each async auto checkpoint between 40-seq stretches so
            # fast mock tasks do not overtake an in-flight background flush.
            for stretch, want in zip(stretches, ("40", "40,80", "80,120"), strict=True):
                expected[org].extend(run(client, headers, reference, stretch))
                wait_for(
                    lambda model=reference, want=want: (
                        cluster.psql("auto_checkpoints", model=model) == want
                    ),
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


@pytest.mark.parametrize(
    "worker_extra_env",
    [{"FAILPOINTS": "checkpoint_delay_ms=return(32000)"}],
)
def test_auto_checkpoint_past_call_timeout_still_records(cluster: Cluster, tmp_path: Path) -> None:
    """An auto checkpoint whose FlushCheckpoint upload outlasts the 30s worker
    call timeout does not block subsequent tasks; the owner's retry joins the
    in-flight upload without re-snapshotting the engine, records seq 40 once
    uploaded, and a replacement trainer resumes from seq 40 and replays only
    the tasks that ran while it uploaded."""
    alpha = {"x-api-key": cluster.key("alpha")}
    (metrics_url,) = cluster.server_metrics_urls
    with httpx.Client(base_url=cluster.url, timeout=60) as client, ExitStack() as stack:
        session = client.post("/api/v1/create_session", headers=alpha).json()["session_id"]
        model = create(client, alpha, session, 0)
        outcomes = run(client, alpha, model, range(1, 40))

        # Seq 40 is the 20th optimizer step, which stages an auto checkpoint
        # synchronously and uploads it in the background. Because the failpoint
        # delays the first upload past the 30s worker call timeout, seqs 41 and
        # 42 must finish promptly while the upload retries in the background.
        started = time.monotonic()
        step_40 = submit(client, alpha, model, 40)
        outcomes.append(outcome(client, alpha, step_40, timeout=60))
        after_41 = submit(client, alpha, model, 41)
        after_42 = submit(client, alpha, model, 42)
        outcomes.append(outcome(client, alpha, after_41, timeout=30))
        outcomes.append(outcome(client, alpha, after_42, timeout=30))
        assert time.monotonic() - started < 15.0, (
            "slow auto-checkpoint upload blocked subsequent training tasks"
        )

        wait_for(
            lambda: cluster.psql("auto_checkpoints", model=model) == "40",
            "auto checkpoint 40 did not finish recording after call timeout",
            timeout=60,
        )
        assert time.monotonic() - started >= 31.0, (
            "checkpoint_delay_ms did not outlast the 30s worker call timeout"
        )

        metrics = cluster.metrics(metrics_url)
        assert metrics['metrl_auto_checkpoints_total{status="saved"}'] == 1
        assert metrics['metrl_auto_checkpoints_total{status="failed"}'] == 0

        # Replace the trainer without the failpoint so recovery loads auto
        # checkpoint 40 (the exact state before seqs 41 and 42 ran) and replays
        # only seqs 41 and 42.
        cluster.worker.kill()
        cluster.worker.wait()
        clean_env = {k: v for k, v in cluster.worker_env.items() if k != "FAILPOINTS"}
        log = stack.enter_context((tmp_path / "replacement-worker.log").open("wb"))
        spawn(stack, [WORKER], clean_env, log)

        outcomes += run(client, alpha, model, range(43, 45))
        reference = create(client, alpha, session, 1)
        expected = run(client, alpha, reference, range(1, 45))
        assert outcomes == expected, "results diverged after recovering from the slow checkpoint"
        assert cluster.metrics(metrics_url)["metrl_task_replays_total"] == 2, (
            "recovery did not resume from auto checkpoint 40"
        )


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
        # Same generation moved `model` from `first` to `second`: resuming `first`
        # must drop its orphaned state for `model` on re-registration while keeping
        # `reference` (still recorded on `first`) and leaving `model` live on `second`.
        second_metrics_url = f"http://127.0.0.1:{system_port}/metrics"
        assert cluster.psql("model_generation", model=model) == "1"
        assert cluster.metrics(second_metrics_url).get("metrl_trainer_models") == 1
        first.send_signal(signal.SIGCONT)
        wait_for(
            lambda: cluster.metrics(cluster.worker_metrics_url).get("metrl_trainer_models") == 1,
            "the first trainer kept orphaned state for `model` after same-generation switch",
            timeout=25,
        )
        assert cluster.metrics(second_metrics_url).get("metrl_trainer_models") == 1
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


@pytest.mark.parametrize("servers", [2])
@pytest.mark.parametrize("mock_fault", ["delay:create_model:1:6"])
def test_orphaned_bind_after_owner_crash_is_released(cluster: Cluster) -> None:
    """When an owner crashes while its first Bind is still in flight on a
    trainer (so `models.worker_id` is never recorded) and a surviving server
    ends the model, the trainer's periodic registration drops the orphaned
    state once the Bind finishes without disturbing live bound models."""
    alpha = {"x-api-key": cluster.key("alpha")}
    grpc_addrs = [env["METRL_GRPC_ADDR"] for env in cluster.server_envs]
    with httpx.Client(base_url=cluster.url, timeout=30) as client:
        orphan_session = client.post("/api/v1/create_session", headers=alpha).json()["session_id"]
        orphan = create(client, alpha, orphan_session, 0)
        pending = submit(client, alpha, orphan, 1)
        wait_for(
            lambda: cluster.metrics(cluster.worker_metrics_url).get("metrl_trainer_models") == 1,
            "the in-flight Bind never reached the trainer",
        )
        assert cluster.psql("model_worker", model=orphan) == "", (
            "trainer was already recorded before the delayed Bind finished"
        )
        owned = owners(cluster)
        assert orphan in owned, f"orphan {orphan} has no owner in {owned}"
        owner_index = grpc_addrs.index(owned[orphan].addr)
        survivor_index = 1 - owner_index
        cluster.servers[owner_index].kill()
        assert cluster.servers[owner_index].wait() == -signal.SIGKILL

    survivor_url = f"http://{cluster.server_envs[survivor_index]['METRL_HTTP_ADDR']}"
    survivor_metrics = cluster.server_metrics_urls[survivor_index]
    with httpx.Client(base_url=survivor_url, timeout=30) as survivor:
        finish = survivor.post(
            f"/api/v1/sessions/{orphan_session}/finish",
            headers=alpha,
            json={"reason": {"type": "success"}, "detail": None},
        )
        assert finish.status_code == 200, finish.text
        assert result(survivor, alpha, pending, timeout=30).json() == {
            "error": "the model's session ended",
            "category": "user",
        }
        assert cluster.psql("model_worker", model=orphan) == "", (
            "the dead owner recorded worker_id despite being killed mid-Bind"
        )

        # Wait for the delayed Bind to finish building state on the worker and
        # then be dropped by periodic registration reconciliation (`create_model`
        # plus `delete_model` = 2 train engine calls).
        def dropped() -> bool:
            worker_metrics = cluster.metrics(cluster.worker_metrics_url)
            train_ok = sum(
                value
                for series, value in worker_metrics.items()
                if "metrl_engine_call_duration_seconds_count{" in series
                and 'kind="train"' in series
                and 'status="ok"' in series
            )
            return train_ok >= 2 and worker_metrics.get("metrl_trainer_models") == 0

        wait_for(
            dropped,
            "the trainer leaked orphaned state after the owner crashed mid-Bind",
            timeout=30,
        )

        # A live bound model must survive across a full 10s registration round
        # without being released or replayed.
        live_session = survivor.post("/api/v1/create_session", headers=alpha).json()["session_id"]
        kept = create(survivor, alpha, live_session, 0)
        assert isinstance(outcome(survivor, alpha, submit(survivor, alpha, kept, 1)), list)
        assert cluster.metrics(cluster.worker_metrics_url).get("metrl_trainer_models") == 1
        time.sleep(11)
        assert cluster.metrics(cluster.worker_metrics_url).get("metrl_trainer_models") == 1, (
            "registration reconciliation dropped a live bound model"
        )
        assert isinstance(outcome(survivor, alpha, submit(survivor, alpha, kept, 2)), dict)
        assert cluster.metrics(survivor_metrics).get("metrl_task_replays_total", 0) == 0, (
            "a live bound model had to replay after registration"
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


@pytest.mark.parametrize("worker_extra_env", [{"FAILPOINTS": "worker_non_finite_metric=1*return"}])
def test_worker_check_failure_after_engine_drops_dirty_state(cluster: Cluster) -> None:
    """When a worker check rejects a task after the engine already mutated the
    model's state (such as a non-finite metric on optim_step), the worker drops
    its state so the next task rebuilds from the log instead of diverging from
    a replay that skips the failed task."""
    alpha = {"x-api-key": cluster.key("alpha")}
    (metrics_url,) = cluster.server_metrics_urls
    with httpx.Client(base_url=cluster.url, timeout=30) as client:
        session = client.post("/api/v1/create_session", headers=alpha).json()["session_id"]
        model, reference = create(client, alpha, session, 0), create(client, alpha, session, 1)

        # Seq 1 accumulates gradients; seq 2 steps in the engine and then fails
        # the worker's non-finite metric check, dropping the diverged state.
        assert isinstance(outcome(client, alpha, submit(client, alpha, model, 1)), list)
        failed = outcome(client, alpha, submit(client, alpha, model, 2))
        assert isinstance(failed, dict) and failed["category"] == "server", (
            f"worker_non_finite_metric did not fire; build metrl-py with failpoints: {failed}"
        )

        # Seq 3 triggers a rebuild that replays seq 1 (skipping failed seq 2),
        # then runs seq 3 and seq 4 on the clean state.
        assert isinstance(outcome(client, alpha, submit(client, alpha, model, 3)), list)
        final = outcome(client, alpha, submit(client, alpha, model, 4))

        # Reference runs the same two forward-backward passes followed by one
        # optim_step with no failed step in between.
        for seq in (1, 2):
            resp = client.post(
                "/api/v1/forward_backward", headers=alpha, content=forward_backward(reference, seq)
            )
            assert resp.status_code == 200, resp.text
            assert isinstance(outcome(client, alpha, resp.json()["request_id"]), list)
        step = client.post(
            "/api/v1/optim_step",
            headers=alpha,
            json={"model_id": reference, "seq_id": 3, "adam_params": ADAM.model_dump()},
        )
        assert step.status_code == 200, step.text
        expected = outcome(client, alpha, step.json()["request_id"])

        assert final == expected, (
            "trainer kept diverged state after a post-engine worker check failed"
        )
        assert cluster.metrics(metrics_url)["metrl_task_replays_total"] >= 1, (
            "the next task did not rebuild and replay from the task log"
        )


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
        # Concurrent model creations for the same org must serialize against
        # `max_models = 2` instead of bypassing it together.
        with ThreadPoolExecutor(max_workers=8) as pool:
            burst = list(
                pool.map(
                    lambda seq: httpx.post(
                        f"{cluster.url}/api/v1/create_model",
                        headers=alpha,
                        json={
                            "session_id": live,
                            "model_seq_id": seq,
                            "base_model": "mock",
                            "lora_config": {"rank": 8},
                        },
                        timeout=30,
                    ),
                    range(8),
                )
            )
        admitted = [response for response in burst if response.status_code == 200]
        rejected = [response for response in burst if response.status_code == 429]
        assert len(admitted) == 2 and len(rejected) == 6, (
            f"concurrent create_model bypassed max_models=2: "
            f"{[response.status_code for response in burst]}"
        )
        created = admitted[0]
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


def test_gap_timeout_fails_missing_seqs_and_unblocks_the_model(
    cluster: Cluster, tmp_path: Path
) -> None:
    """Missing seqs, whether rejected at submission or never sent, time out
    after 10 minutes, fail as placeholders that advance `applied`, and let later
    tasks run. Late submissions of skipped seqs answer 400 to their org and 404
    to another, and replaying on a fresh trainer skips them."""
    alpha = {"x-api-key": cluster.key("alpha")}
    beta = {"x-api-key": cluster.key("beta")}
    with httpx.Client(base_url=cluster.url, timeout=30) as client, ExitStack() as stack:
        session = client.post("/api/v1/create_session", headers=alpha).json()["session_id"]
        reference, model = create(client, alpha, session, 0), create(client, alpha, session, 1)
        expected = [
            outcome(client, alpha, submit(client, alpha, reference, seq)) for seq in range(1, 5)
        ]
        assert outcome(client, alpha, submit(client, alpha, model, 1)) == expected[0]

        # Seq 2 is rejected at submission and seq 3 is never sent, leaving a
        # two-seq gap ahead of seqs 4 and 5.
        rejected = client.post(
            "/api/v1/save_weights",
            headers=alpha,
            json={"model_id": model, "seq_id": 2, "path": "bad/name"},
        )
        assert rejected.status_code == 400, rejected.text
        req4 = submit(client, alpha, model, 4)
        req5 = submit(client, alpha, model, 5)

        # Seq 4 stays pending behind the gap until the server shuts down, then
        # backdating seq 4 lets the restarted owner time out both missing seqs.
        with ThreadPoolExecutor(1) as pool:
            held = pool.submit(
                client.post, "/api/v1/retrieve_future", headers=alpha, json={"request_id": req4}
            )
            time.sleep(1)
            cluster.server.send_signal(signal.SIGTERM)
            assert held.result().status_code == 408
            assert cluster.server.wait(timeout=10) == 0

        cluster.psql("backdate_task", model=model, seq="4", age="598")
        spawn(
            stack,
            [SERVER],
            cluster.env,
            stack.enter_context((tmp_path / "restarted.log").open("wb")),
        )

        def serving() -> bool:
            try:
                return client.post("/api/v1/create_session", headers=alpha).status_code == 200
            except httpx.TransportError:
                return False

        wait_for(serving, "the restarted server never answered")

        assert outcome(client, alpha, req4, timeout=30) == expected[1]
        assert outcome(client, alpha, req5, timeout=30) == expected[2]
        assert cluster.psql("task_seqs", model=model) == "1,2,3,4,5"

        # Late submissions of the skipped seqs answer 400 to their org and 404
        # to another org.
        late2 = client.post(
            "/api/v1/forward_backward", headers=alpha, content=forward_backward(model, 2)
        )
        assert late2.status_code == 400, late2.text
        assert "skipped" in late2.text
        late3 = client.post(
            "/api/v1/optim_step",
            headers=alpha,
            json={"model_id": model, "seq_id": 3, "adam_params": ADAM.model_dump()},
        )
        assert late3.status_code == 400, late3.text
        assert "skipped" in late3.text
        cross_org = client.post(
            "/api/v1/forward_backward", headers=beta, content=forward_backward(model, 2)
        )
        assert cross_org.status_code == 404, cross_org.text

        # Replacing the trainer forces a full replay from seq 1 across the
        # skipped seqs 2 and 3; seq 6 must match the reference model bit for bit.
        cluster.worker.terminate()
        assert cluster.worker.wait(timeout=30) == 0, "the trainer must unregister and stop"
        spawn(
            stack,
            [WORKER],
            cluster.worker_env,
            stack.enter_context((tmp_path / "replacement.log").open("wb")),
        )
        addr = cluster.worker_env["METRL_GRPC_ADDR"]
        wait_for(
            lambda: cluster.psql("worker_addrs") == addr,
            "the replacement trainer never registered",
            timeout=30,
        )
        lsn = cluster.psql("wal_insert_lsn")
        wait_for(
            lambda: cluster.psql("slot_confirmed", lsn=lsn) == "t",
            "the server never saw the replacement trainer",
        )
        assert outcome(client, alpha, submit(client, alpha, model, 6), timeout=30) == expected[3]


def test_models_recover_and_end_when_their_trainer_dies_without_unregistering(
    cluster: Cluster, tmp_path: Path
) -> None:
    """When a trainer dies without unregistering, once its liveness TTL passes
    its live models recover on another trainer at a different address and ended
    models stop retrying Release and clear their recorded trainer."""
    alpha = {"x-api-key": cluster.key("alpha")}
    dead_addr = cluster.worker_env["METRL_GRPC_ADDR"]
    with httpx.Client(base_url=cluster.url, timeout=30) as client, ExitStack() as stack:
        session = client.post("/api/v1/create_session", headers=alpha).json()["session_id"]
        ending_session = client.post("/api/v1/create_session", headers=alpha).json()["session_id"]
        reference, live = create(client, alpha, session, 0), create(client, alpha, session, 1)
        ending = create(client, alpha, ending_session, 0)
        expected = [
            outcome(client, alpha, submit(client, alpha, reference, seq)) for seq in range(1, 5)
        ]
        assert [outcome(client, alpha, submit(client, alpha, live, seq)) for seq in (1, 2)] == (
            expected[:2]
        )
        assert outcome(client, alpha, submit(client, alpha, ending, 1)) == expected[0]
        dead_worker_id = cluster.psql("model_worker", model=live)
        assert dead_worker_id and cluster.psql("model_worker", model=ending) == dead_worker_id

        # Start a second trainer on a different address and wait for it to join.
        grpc_port, system_port = free_ports(2)
        second_addr = f"127.0.0.1:{grpc_port}"
        second_env = cluster.worker_env | {
            "METRL_GRPC_ADDR": second_addr,
            "METRL_SYSTEM_ADDR": f"127.0.0.1:{system_port}",
        }
        spawn(
            stack,
            [WORKER],
            second_env,
            stack.enter_context((tmp_path / "second.log").open("wb")),
        )
        wait_for(
            lambda: second_addr in cluster.psql("worker_addrs").splitlines(),
            "the second trainer never registered",
            timeout=30,
        )
        lsn = cluster.psql("wal_insert_lsn")
        wait_for(
            lambda: cluster.psql("slot_confirmed", lsn=lsn) == "t",
            "the server never saw the second trainer",
        )

        # Kill the first trainer without unregistering. Nothing restarts on its
        # address.
        cluster.worker.kill()
        cluster.worker.wait()
        finish = client.post(
            f"/api/v1/sessions/{ending_session}/finish",
            headers=alpha,
            json={"reason": {"type": "success"}, "detail": None},
        )
        assert finish.status_code == 200, finish.text
        req3 = submit(client, alpha, live, 3)
        req4 = submit(client, alpha, live, 4)

        # Expire the dead trainer's liveness TTL; the live model moves to the
        # second trainer and replays from the log, and the ended model finishes
        # releasing without reaching the dead address.
        cluster.psql("backdate_worker", addr=dead_addr, age="29")
        assert outcome(client, alpha, req3, timeout=30) == expected[2]
        assert outcome(client, alpha, req4, timeout=30) == expected[3]
        new_worker_id = cluster.psql("model_worker", model=live)
        assert new_worker_id and new_worker_id != dead_worker_id, (
            "the live model did not move to the surviving trainer"
        )
        wait_for(
            lambda: cluster.psql("model_worker", model=ending) == "",
            "the ended model kept trying to release its dead trainer",
            timeout=15,
        )


@pytest.mark.parametrize(
    "mock_fault",
    ["error:optim_step:1:cuda-oom-secret,error:load_state:1:corrupt-state-secret"],
)
def test_trainer_engine_runtime_error_drops_dirty_state_and_cleans_failed_bind(
    cluster: Cluster,
) -> None:
    """A Python engine RuntimeError on optim_step fails as a redacted server
    error, drops the model's dirty state, and rebuilds from the log on the next
    task, while a ValueError keeps state without replaying. A RuntimeError in
    load_state during Bind cleans up the partially created model via
    delete_model and lets the next task rebind and succeed."""
    alpha = {"x-api-key": cluster.key("alpha")}
    (metrics_url,) = cluster.server_metrics_urls

    def train_calls(status: str) -> float:
        return cluster.metrics(cluster.worker_metrics_url)[
            f'metrl_engine_call_duration_seconds_count{{kind="train",status="{status}"}}'
        ]

    with httpx.Client(base_url=cluster.url, timeout=30) as client:
        session = client.post("/api/v1/create_session", headers=alpha).json()["session_id"]
        model, reference = create(client, alpha, session, 0), create(client, alpha, session, 1)

        # Seq 1 accumulates gradients; seq 2 raises ValueError (user error),
        # which must keep the model's state on the trainer without replaying.
        assert isinstance(outcome(client, alpha, submit(client, alpha, model, 1)), list)
        user_req = client.post(
            "/api/v1/forward_backward",
            headers=alpha,
            content=forward_backward(model, 2, "stable_reinforce"),
        )
        assert user_req.status_code == 200, user_req.text
        assert outcome(client, alpha, user_req.json()["request_id"]) == {
            "error": "loss_fn stable_reinforce is not supported",
            "category": "user",
        }
        assert cluster.metrics(cluster.worker_metrics_url).get("metrl_trainer_models") == 1
        assert cluster.metrics(metrics_url)["metrl_task_replays_total"] == 0

        # Seq 3 triggers RuntimeError("cuda-oom-secret") in optim_step; the
        # worker reports a redacted server error and calls delete_model to drop
        # the dirty state.
        ok_before, err_before = train_calls("ok"), train_calls("error")
        step_fail = client.post(
            "/api/v1/optim_step",
            headers=alpha,
            json={"model_id": model, "seq_id": 3, "adam_params": ADAM.model_dump()},
        )
        assert step_fail.status_code == 200, step_fail.text
        failed = outcome(client, alpha, step_fail.json()["request_id"])
        assert isinstance(failed, dict) and failed["category"] == "server", failed
        assert "cuda-oom-secret" not in str(failed)
        assert cluster.metrics(cluster.worker_metrics_url).get("metrl_trainer_models") == 0, (
            "trainer kept dirty model state after engine RuntimeError"
        )
        assert train_calls("error") - err_before == 1, "optim_step RuntimeError was not counted"
        assert train_calls("ok") - ok_before == 1, (
            "worker did not call delete_model on the engine after dirty RuntimeError"
        )

        # Seq 4 rebinds and replays seq 1 (skipping failed seq 2 and seq 3);
        # seq 5 runs optim_step call #2 and succeeds.
        fb4 = client.post(
            "/api/v1/forward_backward", headers=alpha, content=forward_backward(model, 4)
        )
        assert fb4.status_code == 200, fb4.text
        assert isinstance(outcome(client, alpha, fb4.json()["request_id"]), list)
        step5 = client.post(
            "/api/v1/optim_step",
            headers=alpha,
            json={"model_id": model, "seq_id": 5, "adam_params": ADAM.model_dump()},
        )
        assert step5.status_code == 200, step5.text
        applied = outcome(client, alpha, step5.json()["request_id"])
        assert cluster.metrics(metrics_url)["metrl_task_replays_total"] >= 1, (
            "next task after engine RuntimeError did not rebuild and replay"
        )

        # Clean reference with two forward-backward passes and one optim_step.
        for seq in (1, 2):
            resp = client.post(
                "/api/v1/forward_backward",
                headers=alpha,
                content=forward_backward(reference, seq),
            )
            assert resp.status_code == 200, resp.text
            assert isinstance(outcome(client, alpha, resp.json()["request_id"]), list)
        ref_step = client.post(
            "/api/v1/optim_step",
            headers=alpha,
            json={"model_id": reference, "seq_id": 3, "adam_params": ADAM.model_dump()},
        )
        assert ref_step.status_code == 200, ref_step.text
        assert applied == outcome(client, alpha, ref_step.json()["request_id"]), (
            "state diverged after engine RuntimeError and replay"
        )

        # Save model's state, then restore into a new model whose first Bind
        # fails inside load_state after create_model succeeded.
        saved_req = client.post(
            "/api/v1/save_weights",
            headers=alpha,
            json={"model_id": model, "seq_id": 6, "path": "saved"},
        )
        assert saved_req.status_code == 200, saved_req.text
        saved = outcome(client, alpha, saved_req.json()["request_id"])
        assert isinstance(saved, dict) and "path" in saved, saved

        loaded = client.post(
            "/api/v1/load_weights",
            headers=alpha,
            json={
                "session_id": session,
                "model_seq_id": 2,
                "path": saved["path"],
                "optimizer": True,
            },
        )
        assert loaded.status_code == 200, loaded.text
        restored = loaded.json()["model_id"]
        assert outcome(client, alpha, loaded.json()["request_id"]) == {
            "model_id": restored,
            "path": saved["path"],
            "type": "load_weights",
        }

        assert cluster.metrics(cluster.worker_metrics_url).get("metrl_trainer_models") == 2
        ok_before, err_before = train_calls("ok"), train_calls("error")
        bind_fail = outcome(client, alpha, submit(client, alpha, restored, 1))
        assert isinstance(bind_fail, dict) and bind_fail["category"] == "server", bind_fail
        assert "corrupt-state-secret" not in str(bind_fail)
        assert cluster.metrics(cluster.worker_metrics_url).get("metrl_trainer_models") == 2, (
            "failed load_state during Bind leaked a partially created model on the trainer"
        )
        # create_model + delete_model = 2 ok calls; load_state = 1 error call.
        assert train_calls("error") - err_before == 1, "load_state RuntimeError was not counted"
        assert train_calls("ok") - ok_before == 2, (
            "failed Bind did not call delete_model after create_model succeeded"
        )

        # Next task rebinds with load_state call #2, skips failed seq 1, and
        # trains identically to `model` continuing from seq 6.
        r_fb = client.post(
            "/api/v1/forward_backward", headers=alpha, content=forward_backward(restored, 2)
        )
        r_step = client.post(
            "/api/v1/optim_step",
            headers=alpha,
            json={"model_id": restored, "seq_id": 3, "adam_params": ADAM.model_dump()},
        )
        m_fb = submit(client, alpha, model, 7)
        m_step = submit(client, alpha, model, 8)
        assert outcome(client, alpha, r_fb.json()["request_id"]) == outcome(client, alpha, m_fb)
        assert outcome(client, alpha, r_step.json()["request_id"]) == outcome(client, alpha, m_step)
        assert cluster.metrics(cluster.worker_metrics_url).get("metrl_trainer_models") == 3


def test_frozen_postgres_link_fences_marks_stale_and_recovers(
    cluster: Cluster, tmp_path: Path
) -> None:
    """When one server's TCP link to Postgres freezes without FIN or RST, it
    self-fences before its lease lapses so the healthy server takes over its
    model, marks its view stale (returning 503 on /healthz, /ready, and
    authenticated requests) after STALE_AFTER, and resyncs over a fresh
    replication slot once the link unfreezes."""
    alpha_key = cluster.key("alpha")
    alpha = {"x-api-key": alpha_key}
    healthy_grpc = cluster.env["METRL_GRPC_ADDR"]
    http, grpc, system = free_ports(3)
    partitioned_http = f"http://127.0.0.1:{http}"
    partitioned_grpc = f"127.0.0.1:{grpc}"
    partitioned_system = f"http://127.0.0.1:{system}"
    partitioned_metrics = f"{partitioned_system}/metrics"

    with ExitStack() as stack:
        proxy = stack.enter_context(TcpProxy("127.0.0.1", 5432))
        partitioned_env = cluster.env | {
            "METRL_DATABASE_URL": f"postgres://metrl@127.0.0.1:{proxy.port}/{cluster.database}",
            "METRL_HTTP_ADDR": f"127.0.0.1:{http}",
            "METRL_GRPC_ADDR": partitioned_grpc,
            "METRL_PEER_ADDR": partitioned_grpc,
            "METRL_SYSTEM_ADDR": f"127.0.0.1:{system}",
        }
        log = stack.enter_context((tmp_path / "partitioned.log").open("wb"))
        partitioned = spawn(stack, [SERVER], partitioned_env, log)
        # Unfreeze before terminating `partitioned` so teardown never stalls.
        stack.callback(proxy.unfreeze)

        def partitioned_ready() -> bool:
            assert partitioned.poll() is None, (tmp_path / "partitioned.log").read_text()
            try:
                caps = cluster.capabilities(alpha_key, partitioned_http)
                healthz = httpx.get(f"{partitioned_http}/api/v1/healthz", timeout=2)
                ready = httpx.get(f"{partitioned_system}/ready", timeout=2)
            except httpx.TransportError:
                return False
            return (
                caps.status_code == 200
                and bool(caps.json()["supported_models"])
                and healthz.status_code == 200
                and ready.status_code == 200
            )

        wait_for(partitioned_ready, "the proxied server never became ready", timeout=20)

        client = stack.enter_context(httpx.Client(base_url=cluster.url, timeout=30))
        session = client.post("/api/v1/create_session", headers=alpha).json()["session_id"]
        reference = create(client, alpha, session, 0)
        expected = [
            outcome(client, alpha, submit(client, alpha, reference, seq)) for seq in range(1, 7)
        ]

        # Create models until rendezvous hashing places one on `partitioned`.
        model: str | None = None
        for seq_id in range(1, 32):
            candidate = create(client, alpha, session, seq_id)
            wait_for(
                lambda m=candidate: m in owners(cluster),
                f"model {candidate} was never leased",
            )
            if owners(cluster)[candidate].addr == partitioned_grpc:
                model = candidate
                break
        assert model is not None, "no model was assigned to the proxied server"

        assert outcome(client, alpha, submit(client, alpha, model, 1)) == expected[0]
        assert outcome(client, alpha, submit(client, alpha, model, 2)) == expected[1]
        assert owners(cluster)[model].addr == partitioned_grpc
        before_metrics = cluster.metrics(partitioned_metrics)
        assert before_metrics["metrl_models_owned"] >= 1
        assert before_metrics["metrl_lease_fenced_total"] == 0
        assert before_metrics["metrl_view_stale"] == 0
        resyncs_before = before_metrics["metrl_cdc_resyncs_total"]

        # Silently blackhole all Postgres TCP traffic for `partitioned`.
        proxy.freeze()

        wait_for(
            lambda: (
                cluster.metrics(partitioned_metrics)["metrl_lease_fenced_total"] >= 1
                and cluster.metrics(partitioned_metrics)["metrl_models_owned"] == 0
            ),
            "the partitioned server did not self-fence its models",
            timeout=15,
        )

        # The healthy server takes over once the lease expires and runs seq 3-4.
        assert outcome(client, alpha, submit(client, alpha, model, 3), timeout=30) == expected[2]
        assert outcome(client, alpha, submit(client, alpha, model, 4), timeout=30) == expected[3]
        assert owners(cluster)[model].addr == healthy_grpc, (
            "the healthy server did not take over the partitioned server's model"
        )

        # Past heartbeat::TIMEOUT (15s) and STALE_AFTER (30s), the view turns
        # stale and every endpoint fails closed with 503.
        wait_for(
            lambda: cluster.metrics(partitioned_metrics)["metrl_view_stale"] == 1,
            "the partitioned server's view never became stale",
            timeout=35,
        )
        assert httpx.get(f"{partitioned_http}/api/v1/healthz", timeout=5).status_code == 503
        assert httpx.get(f"{partitioned_system}/ready", timeout=5).status_code == 503
        assert cluster.capabilities(alpha_key, partitioned_http).status_code == 503

        # Healing the link drops frozen sockets; pool recycling and a fresh CDC
        # slot bring the server back to 200 and live change streaming.
        proxy.unfreeze()

        def healed() -> bool:
            metrics = cluster.metrics(partitioned_metrics)
            if (
                metrics["metrl_cdc_resyncs_total"] <= resyncs_before
                or metrics["metrl_view_stale"] != 0
            ):
                return False
            return (
                httpx.get(f"{partitioned_http}/api/v1/healthz", timeout=5).status_code == 200
                and httpx.get(f"{partitioned_system}/ready", timeout=5).status_code == 200
            )

        wait_for(healed, "the server never resynced and recovered after unfreezing", timeout=25)

        after_key = cluster.key("after-freeze")
        wait_for(
            lambda: cluster.capabilities(after_key, partitioned_http).status_code == 200,
            "the recovered CDC stream did not receive a newly created key",
            timeout=10,
        )
        assert outcome(client, alpha, submit(client, alpha, model, 5)) == expected[4]
        assert outcome(client, alpha, submit(client, alpha, model, 6)) == expected[5]


def test_retrieve_future_allow_metadata_only(cluster: Cluster) -> None:
    """`retrieve_future` with `allow_metadata_only=True` returns inline for small
    or failed training outputs, and returns `complete_metadata` with the exact
    protobuf byte size for payloads over 64 KiB before serving the payload on
    `allow_metadata_only=False`."""
    alpha_key = cluster.key("alpha")
    headers = {"x-api-key": alpha_key}
    # 10 datums x 2000 tokens -> 20,000 float32 logprobs (~80 KiB > 64 KiB).
    big_tokens = [i % 200 + 1 for i in range(2000)]
    big_datum = tinker.Datum(
        model_input=tinker.ModelInput.from_ints(big_tokens),
        loss_fn_inputs={
            "target_tokens": tinker.TensorData(data=big_tokens, dtype="int64"),
            "weights": tinker.TensorData(data=[1.0] * len(big_tokens), dtype="float32"),
        },
    )
    large_batch = [big_datum] * 10

    def poll_raw(
        client: httpx.Client, request_id: str, *, allow_metadata_only: bool
    ) -> httpx.Response:
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            resp = client.post(
                "/api/v1/retrieve_future",
                headers=headers,
                json={"request_id": request_id, "allow_metadata_only": allow_metadata_only},
            )
            if resp.status_code != 408:
                return resp
            time.sleep(0.05)
        pytest.fail(f"request {request_id} never finished")

    with httpx.Client(base_url=cluster.url, timeout=30) as client:
        session = client.post("/api/v1/create_session", headers=headers).json()["session_id"]
        model = create(client, headers, session, 0)

        # Small forward_backward (<= 64 KiB) returns protobuf inline even with allow_metadata_only.
        small_req = client.post(
            "/api/v1/forward_backward",
            headers=headers,
            content=forward_backward(model, 1),
        ).json()["request_id"]
        small_resp = poll_raw(client, small_req, allow_metadata_only=True)
        assert small_resp.status_code == 200
        assert small_resp.headers["content-type"] == "application/x-protobuf"

        # Large forward_backward (> 64 KiB) returns complete_metadata first, then exact bytes.
        big_req = client.post(
            "/api/v1/forward_backward",
            headers=headers,
            content=forward_backward(model, 2, data=large_batch),
        ).json()["request_id"]
        meta_resp = poll_raw(client, big_req, allow_metadata_only=True)
        assert meta_resp.status_code == 200
        meta = meta_resp.json()
        assert meta["status"] == "complete_metadata"
        assert meta["response_payload_size"] > 64 * 1024

        full_resp = poll_raw(client, big_req, allow_metadata_only=False)
        assert full_resp.status_code == 200
        assert full_resp.headers["content-type"] == "application/x-protobuf"
        assert len(full_resp.content) == meta["response_payload_size"]
        decoded = deserialize_forward_backward_output(full_resp.content)
        assert len(decoded.loss_fn_outputs) == 10
        assert len(decoded.loss_fn_outputs[0]["logprobs"].tolist()) == 2000

        # Failed task never returns complete_metadata.
        bad_datum = tinker.Datum(
            model_input=tinker.ModelInput.from_ints([2, 7]),
            loss_fn_inputs={
                "target_tokens": tinker.TensorData(data=[300, 301], dtype="int64"),
                "weights": tinker.TensorData(data=[1.0, 1.0], dtype="float32"),
            },
        )
        fail_req = client.post(
            "/api/v1/forward_backward",
            headers=headers,
            content=forward_backward(model, 3, data=[bad_datum]),
        ).json()["request_id"]
        fail_resp = poll_raw(client, fail_req, allow_metadata_only=True)
        assert fail_resp.status_code == 200
        fail_body = fail_resp.json()
        assert "error" in fail_body and fail_body.get("status") != "complete_metadata"

    # Real Tinker SDK drives the two-phase complete_metadata -> semaphore -> payload fetch.
    async def sdk_run() -> None:
        sdk = tinker.ServiceClient(base_url=cluster.url, api_key=alpha_key)
        training = await sdk.create_lora_training_client(base_model="mock", rank=8, seed=5)
        out = await training.forward_backward(large_batch, "cross_entropy")
        assert len(out.loss_fn_outputs) == 10
        assert len(out.loss_fn_outputs[0]["logprobs"].tolist()) == 2000

    asyncio.run(sdk_run())
