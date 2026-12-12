import asyncio
import signal
import subprocess
import time
from contextlib import ExitStack
from pathlib import Path

import httpx
import pytest
import tinker
from conftest import SERVER, Cluster, spawn, wait_for


def test_sampling_sdk_and_isolation(cluster: Cluster) -> None:
    alpha_key, beta_key = cluster.key("alpha"), cluster.key("beta")

    async def run() -> None:
        alpha = tinker.ServiceClient(base_url=cluster.url, api_key=alpha_key)
        beta = tinker.ServiceClient(base_url=cluster.url, api_key=beta_key)
        a = await alpha.create_sampling_client(base_model="mock")
        b = await beta.create_sampling_client(base_model="mock")
        prompt = tinker.ModelInput.from_ints([2, 7, 11])
        params = tinker.SamplingParams(max_tokens=8, seed=3)
        first, other = await asyncio.gather(
            a.sample(prompt, 2, params),
            b.sample(prompt, 2, params),
        )
        repeated = await a.sample(prompt, 2, params)
        reseeded = await a.sample(prompt, 2, tinker.SamplingParams(max_tokens=8, seed=4))
        tokens = [s.tokens for s in first.sequences]
        assert [s.tokens for s in repeated.sequences] == tokens, "a seed must reproduce samples"
        assert [s.tokens for s in other.sequences] == tokens, "an interleaved org changed them"
        assert [s.tokens for s in reseeded.sequences] != tokens
        assert tokens[0] != tokens[1], "each sample must draw its own tokens"
        for sequence in first.sequences:
            assert sequence.logprobs is not None
            assert len(sequence.tokens) == len(sequence.logprobs) == 8
            assert all(logprob < 0 for logprob in sequence.logprobs)
            assert sequence.stop_reason == "length"
        assert len({s.sequence_id for s in (*first.sequences, *repeated.sequences)}) == 4

        greedy, top1, nucleus = await asyncio.gather(
            a.sample(prompt, 1, tinker.SamplingParams(max_tokens=8, temperature=0)),
            a.sample(prompt, 1, tinker.SamplingParams(max_tokens=8, seed=5, top_k=1)),
            a.sample(prompt, 1, tinker.SamplingParams(max_tokens=8, seed=6, top_p=0.01)),
        )
        best = greedy.sequences[0].tokens
        assert top1.sequences[0].tokens == best, "top_k=1 must pick the most likely token"
        assert nucleus.sequences[0].tokens == best, "a tiny top_p must keep only the top token"
        assert greedy.sequences[0].logprobs == [0.0] * 8, "a greedy draw is certain"
        stop = best[3]
        stopped = await a.sample(
            prompt, 1, tinker.SamplingParams(max_tokens=8, temperature=0, stop=[stop])
        )
        assert stopped.sequences[0].tokens == best[: best.index(stop) + 1]
        assert stopped.sequences[0].stop_reason == "stop"

        # The sampled tokens' logprobs under the default distribution are what
        # scoring the same tokens gives.
        drawn = (await a.sample(prompt, 1, tinker.SamplingParams(max_tokens=8))).sequences[0]
        scored = await a.compute_logprobs(tinker.ModelInput.from_ints([2, 7, 11, *drawn.tokens]))
        assert scored[0] is None
        assert scored[3:] == pytest.approx(drawn.logprobs, abs=1e-5)

    asyncio.run(run())
    with httpx.Client(base_url=cluster.url) as client:
        alpha = {"x-api-key": alpha_key}
        beta = {"x-api-key": beta_key}
        assert client.post("/api/v1/create_session").status_code == 401
        session = client.post("/api/v1/create_session", headers=alpha).json()["session_id"]
        body = {"session_id": session, "sampling_session_seq_id": 0, "base_model": "mock"}
        assert (
            client.post("/api/v1/create_sampling_session", headers=beta, json=body).status_code
            == 404
        )
        model = client.post("/api/v1/create_sampling_session", headers=alpha, json=body).json()
        assert (
            client.post("/api/v1/create_sampling_session", headers=alpha, json=body).json() == model
        )
        assert (
            client.post(
                "/api/v1/create_sampling_session",
                headers=alpha,
                json=body | {"base_model": "missing"},
            ).status_code
            == 400
        )
        sample = {
            "sampling_session_id": model["sampling_session_id"],
            "seq_id": 3,
            "num_samples": 2,
            "prompt": {"chunks": [{"type": "encoded_text", "tokens": [2, 7, 11]}]},
            "sampling_params": {
                "max_tokens": 4,
                "seed": 3,
                "temperature": 1,
                "top_k": -1,
                "top_p": 1,
            },
        }

        def outcome(future: dict[str, str]) -> object:
            request = {"request_id": future["request_id"]}
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline:
                response = client.post("/api/v1/retrieve_future", headers=alpha, json=request)
                if response.status_code != 408:
                    return response.json()
                time.sleep(0.05)
            pytest.fail("the request stayed pending")

        # Checked over HTTP: the SDK waits 30s to report a failed future to a
        # telemetry route Metrl does not serve.
        params = sample["sampling_params"] | {"stop": "\n"}
        unsupported = sample | {"seq_id": 5, "sampling_params": params}
        failed = client.post("/api/v1/asample", headers=alpha, json=unsupported).json()
        assert outcome(failed) == {
            "error": "the mock engine has no tokenizer; stop must be token ids",
            "category": "user",
        }
        # Fields left out or null take Tinker's defaults, as its server does.
        defaults = sample | {
            "seq_id": 8,
            "num_samples": None,
            "prompt_logprobs": None,
            "record_stability_info": None,
            "sampling_params": {"max_tokens": 4, "seed": 3},
        }
        response = client.post("/api/v1/asample", headers=alpha, json=defaults)
        assert response.json()["sample_sequence_ids"] == [f"{response.json()['request_id']}-0"]
        # The prompt and max_tokens together fit the base's 4096 tokens.
        for seq, length, status in ((6, 4092, 200), (7, 4093, 400)):
            prompt = {"chunks": [{"type": "encoded_text", "tokens": [2] * length}]}
            request = sample | {"seq_id": seq, "prompt": prompt}
            response = client.post("/api/v1/asample", headers=alpha, json=request)
            assert response.status_code == status, (length, response.text)
        cluster.worker.terminate()
        cluster.worker.wait(timeout=5)
        assert (
            client.post("/api/v1/create_sampling_session", headers=alpha, json=body).json() == model
        )
        assert client.post("/api/v1/asample", headers=beta, json=sample).status_code == 404
        future = client.post("/api/v1/asample", headers=alpha, json=sample).json()
        assert client.post("/api/v1/asample", headers=alpha, json=sample).json() == future
        assert (
            client.post(
                "/api/v1/asample", headers=alpha, json=sample | {"num_samples": 1}
            ).status_code
            == 400
        )
        assert (
            client.post(
                "/api/v1/retrieve_future", headers=beta, json={"request_id": future["request_id"]}
            ).status_code
            == 404
        )
        assert (
            client.post(
                "/api/v1/asample", headers=alpha, json=sample | {"num_samples": 0}
            ).status_code
            == 400
        )
        assert (
            client.post(
                "/api/v1/asample", headers=alpha, json=sample | {"num_samples": -1}
            ).status_code
            == 400
        )
        assert (
            client.post(
                "/api/v1/asample", headers=alpha, json=sample | {"sampling_session_id": "invalid"}
            ).status_code
            == 400
        )
        failed = client.post("/api/v1/asample", headers=alpha, json=sample | {"seq_id": 4}).json()
        assert outcome(failed) == {"error": "worker sampling failed", "category": "server"}


@pytest.mark.parametrize("servers", [3])
def test_samples_are_read_from_the_server_that_holds_them(cluster: Cluster, tmp_path: Path) -> None:
    """Each request reaches the next of three servers, so a sample is read from
    another server than the one that ran it. Another org gets 404 for it; once
    its server stops or is killed, 410, and the SDK samples again."""
    alpha_key, beta_key = cluster.key("alpha"), cluster.key("beta")
    alpha, beta = {"x-api-key": alpha_key}, {"x-api-key": beta_key}
    prompt = tinker.ModelInput.from_ints([2, 7, 11])
    params = tinker.SamplingParams(max_tokens=8, seed=3)

    async def sdk() -> list[list[int]]:
        client = tinker.ServiceClient(base_url=cluster.url, api_key=alpha_key)
        sampler = await client.create_sampling_client(base_model="mock")
        results = await asyncio.gather(*(sampler.sample(prompt, 1, params) for _ in range(6)))
        return [result.sequences[0].tokens for result in results]

    tokens = asyncio.run(sdk())
    assert all(sampled == tokens[0] for sampled in tokens), "a seed must reproduce samples"

    def sample(client: httpx.Client, seq: int) -> str:
        response = client.post(
            "/api/v1/asample",
            headers=alpha,
            json={
                "sampling_session_id": sampler,
                "seq_id": seq,
                "num_samples": 1,
                "prompt": {"chunks": [{"type": "encoded_text", "tokens": [2, 7, 11]}]},
                "sampling_params": {
                    "max_tokens": 8,
                    "seed": 3,
                    "temperature": 1,
                    "top_k": -1,
                    "top_p": 1,
                },
            },
        )
        assert response.status_code == 200, response.text
        return response.json()["request_id"]

    def retrieve(client: httpx.Client, headers: dict[str, str], request: str) -> httpx.Response:
        return client.post("/api/v1/retrieve_future", headers=headers, json={"request_id": request})

    first, *others = (httpx.Client(base_url=url, timeout=30) for url in cluster.server_urls)
    with first, others[0], others[1]:
        session = first.post("/api/v1/create_session", headers=alpha).json()["session_id"]
        body = {"session_id": session, "sampling_session_seq_id": 0, "base_model": "mock"}
        created = first.post("/api/v1/create_sampling_session", headers=alpha, json=body)
        sampler = created.json()["sampling_session_id"]
        held = sample(first, 0)
        for other in others:
            # A held poll waits on the holder until the sample finishes.
            response = retrieve(other, alpha, held)
            assert response.status_code == 200, response.text
            assert response.headers["content-type"] == "application/x-protobuf"
            assert retrieve(other, beta, held).status_code == 404, "another org's sample leaked"
        assert retrieve(first, beta, held).status_code == 404

        lost = sample(first, 1)
        cluster.server.send_signal(signal.SIGTERM)
        assert cluster.server.wait(timeout=10) == 0
        assert retrieve(others[0], alpha, lost).status_code == 410, (
            "a sample whose server stopped must be gone, so the SDK samples again"
        )

        # A killed server's row stays live for up to 30s, while nothing or a
        # new process listens at its address.
        crashed = sample(others[0], 2)
        cluster.servers[1].kill()
        cluster.servers[1].wait()
        assert retrieve(others[1], alpha, crashed).status_code == 410, (
            "a sample whose server's address refuses must be gone at once"
        )
        with ExitStack() as stack, (tmp_path / "replacement.log").open("wb") as log:
            spawn(stack, [SERVER], cluster.server_envs[1], log)

            def serving() -> bool:
                try:
                    return cluster.capabilities(alpha_key, cluster.server_urls[1]).is_success
                except httpx.TransportError:
                    return False

            wait_for(serving, "the replacement never answered")
            assert retrieve(others[1], alpha, crashed).status_code == 410, (
                "a new process at the killed server's address must not answer 404 for its samples"
            )


# How long the engine's first sample call holds it.
HOLD = 6


@pytest.mark.parametrize("worker_extra_env", [{"METRL_MAX_ENGINE_CALLS": "1"}])
@pytest.mark.parametrize("mock_fault", [f"delay:sample:1:{HOLD},delay:sample:*:0.1"])
def test_waiting_samples_are_shared_by_org_weight(cluster: Cluster) -> None:
    """The worker runs one engine call at a time. While a third org's sample
    holds it, an org of weight 3 queues 16 samples and then one of weight 1
    does; while both wait, the worker serves them three to one, not in the
    order they came."""
    subprocess.run(
        [SERVER, "org", "set-quotas", "--org", "alpha", "--weight", "3"],
        env=cluster.env,
        check=True,
    )
    # Created after the weight, so a server that has the key has it too.
    headers = {org: {"x-api-key": cluster.key(org)} for org in ("alpha", "beta", "gamma")}
    body = {
        "num_samples": 1,
        "prompt": {"chunks": [{"type": "encoded_text", "tokens": [2, 7, 11]}]},
        "sampling_params": {"max_tokens": 4, "seed": 3, "temperature": 1, "top_k": -1, "top_p": 1},
    }

    async def run() -> list[str]:
        async with httpx.AsyncClient(base_url=cluster.url, timeout=60) as client:

            async def sampler(org: str) -> str:
                created = await client.post("/api/v1/create_session", headers=headers[org])
                session = created.json()["session_id"]
                request = {
                    "session_id": session,
                    "sampling_session_seq_id": 0,
                    "base_model": "mock",
                }
                created = await client.post(
                    "/api/v1/create_sampling_session", headers=headers[org], json=request
                )
                return created.json()["sampling_session_id"]

            async def sample(org: str, sampler: str, seq: int) -> str:
                request = body | {"sampling_session_id": sampler, "seq_id": seq}
                response = await client.post("/api/v1/asample", headers=headers[org], json=request)
                assert response.status_code == 200, response.text
                return response.json()["request_id"]

            async def finished(org: str, request: str) -> tuple[float, str]:
                while True:
                    response = await client.post(
                        "/api/v1/retrieve_future",
                        headers=headers[org],
                        json={"request_id": request},
                    )
                    if response.status_code != 408:
                        assert response.status_code == 200, response.text
                        return time.monotonic(), org

            samplers = {org: await sampler(org) for org in headers}
            # The engine's first sample call holds it, so every later sample
            # waits for it.
            held = time.monotonic()
            await sample("gamma", samplers["gamma"], 0)
            await asyncio.sleep(0.5)
            waiting = [
                (org, await sample(org, samplers[org], seq))
                for org in ("alpha", "beta")
                for seq in range(16)
            ]
            # Otherwise the first samples ran before the last ones came.
            assert time.monotonic() - held < HOLD, "the samples did not all wait for the engine"
            done = await asyncio.gather(*(finished(org, request) for org, request in waiting))
            return [org for _, org in sorted(done)]

    order = asyncio.run(run())
    # Arrival order would give beta none of the first 16, equal shares 8.
    assert 3 <= order[:16].count("beta") <= 5, f"samples were served in the order {order}"


@pytest.mark.parametrize("servers", [2])
@pytest.mark.parametrize("worker_extra_env", [{"METRL_MAX_ENGINE_CALLS": "1"}])
@pytest.mark.parametrize("mock_fault", [f"delay:sample:1:{HOLD}"])
def test_a_sample_its_server_gave_up_on_keeps_its_engine_place(cluster: Cluster) -> None:
    """The worker runs one engine call at a time, and the engine runs a call to
    the end even when the server that sent it is gone. So a sample sent after
    the first one's server was killed mid-call waits for that call instead of
    running beside it."""
    headers = {"x-api-key": cluster.key("alpha")}
    first, second = (httpx.Client(base_url=url, timeout=30) for url in cluster.server_urls)
    with first, second:
        session = first.post("/api/v1/create_session", headers=headers).json()["session_id"]
        body = {"session_id": session, "sampling_session_seq_id": 0, "base_model": "mock"}
        created = first.post("/api/v1/create_sampling_session", headers=headers, json=body)
        sampler = created.json()["sampling_session_id"]

        def sample(client: httpx.Client, seq: int) -> str:
            request = {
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
            response = client.post("/api/v1/asample", headers=headers, json=request)
            assert response.status_code == 200, response.text
            return response.json()["request_id"]

        held = time.monotonic()
        sample(first, 0)
        # Long enough for the first sample to reach the engine.
        time.sleep(1)
        cluster.server.kill()
        cluster.server.wait()
        later = sample(second, 1)
        while True:
            response = second.post(
                "/api/v1/retrieve_future", headers=headers, json={"request_id": later}
            )
            if response.status_code != 408:
                break
        assert response.status_code == 200, response.text
        assert time.monotonic() - held >= HOLD, (
            "a sample ran beside one whose server was killed, past max_engine_calls"
        )


@pytest.mark.parametrize(
    "worker_extra_env",
    [{"METRL_MAX_ENGINE_CALLS": "1", "FAILPOINTS": "adapter_download_delay_ms=return(4000)"}],
)
def test_adapter_download_does_not_hold_a_worker_gate_place(cluster: Cluster) -> None:
    """Uncached adapter downloads run before taking a worker gate place and
    share one download across concurrent misses, so another org's sample is not
    stalled while an adapter downloads and subsequent cache hits skip it."""
    alpha_key, beta_key = cluster.key("alpha"), cluster.key("beta")

    async def run() -> None:
        alpha = tinker.ServiceClient(base_url=cluster.url, api_key=alpha_key)
        beta = tinker.ServiceClient(base_url=cluster.url, api_key=beta_key)
        training = await alpha.create_lora_training_client(base_model="mock")
        adapted = await training.save_weights_and_get_sampling_client()
        bare = await beta.create_sampling_client(base_model="mock")
        prompt = tinker.ModelInput.from_ints([2, 7, 11])
        params = tinker.SamplingParams(max_tokens=4, seed=3)

        miss_start = time.monotonic()
        misses = [adapted.sample(prompt, 1, params) for _ in range(3)]
        # Wait until all three misses are in flight on the server and inside the
        # worker's pre-gate download, then confirm the worker gate stays empty.
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            server_metrics = await asyncio.to_thread(
                cluster.metrics, cluster.server_metrics_urls[0]
            )
            if (
                server_metrics.get('metrl_http_requests_total{kind="/api/v1/asample",status="200"}')
                == 3
            ):
                break
            await asyncio.sleep(0.05)
        else:
            pytest.fail("all three adapter misses did not reach the server")
        await asyncio.sleep(0.2)
        worker_metrics = await asyncio.to_thread(cluster.metrics, cluster.worker_metrics_url)
        assert worker_metrics.get('metrl_engine_calls_inflight{kind="sample"}', 0) == 0, (
            "adapter download held an engine place"
        )
        assert worker_metrics.get('metrl_gate_waiting{kind="sample"}', 0) == 0, (
            "concurrent adapter misses queued in the worker gate while downloading"
        )
        beta_start = time.monotonic()
        beta_result = await bare.sample(prompt, 1, params)
        beta_elapsed = time.monotonic() - beta_start
        assert beta_elapsed < 1.5, (
            f"beta sample waited {beta_elapsed:.2f}s behind alpha's adapter download"
        )

        alpha_results = await asyncio.gather(*misses)
        miss_elapsed = time.monotonic() - miss_start
        assert miss_elapsed >= 4.0, (
            f"adapter_download_delay_ms failpoint did not take effect ({miss_elapsed:.2f}s)"
        )
        expected = alpha_results[0].sequences[0].tokens
        assert all(result.sequences[0].tokens == expected for result in alpha_results)
        assert beta_result.sequences[0].tokens != expected

        loads = cluster.metrics(cluster.worker_metrics_url)[
            'metrl_adapter_loads_total{status="ok"}'
        ]
        assert loads == 1, f"three concurrent misses triggered {loads} downloads instead of 1"

        hit_start = time.monotonic()
        hit = await adapted.sample(prompt, 1, params)
        hit_elapsed = time.monotonic() - hit_start
        assert hit_elapsed < 1.5, f"cached adapter sample took {hit_elapsed:.2f}s"
        assert hit.sequences[0].tokens == expected
        loads_after = cluster.metrics(cluster.worker_metrics_url)[
            'metrl_adapter_loads_total{status="ok"}'
        ]
        assert loads_after == 1, f"cache hit triggered another download ({loads_after})"

    asyncio.run(run())


@pytest.mark.parametrize("mock_fault", ["error:sample:1:sampler-oom-secret"])
def test_sampler_engine_runtime_error_is_redacted(cluster: Cluster) -> None:
    """A non-ValueError raised by a Python sampler engine is reported as a
    server error without leaking the internal exception text, and later calls
    continue cleanly."""
    client = tinker.ServiceClient(base_url=cluster.url, api_key=cluster.key("alpha"))
    prompt = tinker.ModelInput.from_ints([2, 7, 11])
    params = tinker.SamplingParams(max_tokens=4, seed=1)

    async def run() -> None:
        sampler = await client.create_sampling_client(base_model="mock")
        with pytest.raises(tinker.RequestFailedError) as exc_info:
            await sampler.sample(prompt, 1, params)
        assert exc_info.value.category == tinker.types.RequestErrorCategory.Server
        assert "worker sampling failed" in str(exc_info.value)
        assert "sampler-oom-secret" not in str(exc_info.value)

        recovered = await sampler.sample(prompt, 1, params)
        assert len(recovered.sequences) == 1 and len(recovered.sequences[0].tokens) == 4

    asyncio.run(run())
