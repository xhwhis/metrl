import asyncio
import signal
import subprocess
import time
from contextlib import ExitStack
from pathlib import Path

import httpx
import numpy as np
import pytest
import tinker
from conftest import SERVER, WORKER, Cluster, free_ports, spawn, wait_for
from tinker import types
from tinker.proto.response_conv import deserialize_sample_response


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
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            resp = client.post(
                "/api/v1/retrieve_future", headers=alpha, json={"request_id": failed["request_id"]}
            )
            if resp.status_code != 408:
                assert resp.status_code == 410, (resp.status_code, resp.text)
                break
            time.sleep(0.05)
        else:
            pytest.fail("unavailable worker left the sample pending")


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


def test_sampling_logprob_extensions_and_long_generations(cluster: Cluster) -> None:
    """Covers top-k prompt/sample logprobs, prompt_logprobs_last_n, dense and
    sparse CSR target_prompt_logprobs, prompt_alt_tokens_k, max_tokens > 256,
    and input validation rejections."""
    alpha_key = cluster.key("alpha")
    prompt_tokens = [2, 7, 11, 19, 23]
    prompt = tinker.ModelInput.from_ints(prompt_tokens)

    async def run() -> None:
        client = tinker.ServiceClient(base_url=cluster.url, api_key=alpha_key)
        sampler = await client.create_sampling_client(base_model="mock")

        # max_tokens > 256 now succeeds while still bounded by max_context_length.
        long_gen = await sampler.sample(
            prompt, 1, tinker.SamplingParams(max_tokens=300, temperature=0)
        )
        assert len(long_gen.sequences[0].tokens) == 300
        assert long_gen.sequences[0].stop_reason == "length"

        # Full prompt logprobs + top-k prompt/sample logprobs under greedy decoding.
        full = await sampler.sample(
            prompt,
            1,
            tinker.SamplingParams(max_tokens=4, temperature=0),
            include_prompt_logprobs=True,
            topk_prompt_logprobs=5,
            topk_sample_logprobs=4,
        )
        assert full.prompt_logprobs is not None
        assert len(full.prompt_logprobs) == len(prompt_tokens)
        assert full.prompt_logprobs[0] is None
        assert full.topk_prompt_logprobs is not None
        assert full.topk_prompt_logprobs[0] is None
        for pos in range(1, len(prompt_tokens)):
            entries = full.topk_prompt_logprobs[pos]
            assert entries is not None and len(entries) == 5
            lps = [lp for _, lp in entries]
            assert lps == sorted(lps, reverse=True)
            assert all(lp <= 0.0 for lp in lps)

        # Greedy sequence logprobs stay 0.0, while topk_sample_logprobs carries
        # raw model logprobs whose top-1 matches the greedily picked token and
        # matches compute_logprobs over prompt + generated tokens.
        seq = full.sequences[0]
        assert seq.logprobs == [0.0] * 4
        assert seq.topk_logprobs is not None and len(seq.topk_logprobs) == 4
        scored_full = await sampler.compute_logprobs(
            tinker.ModelInput.from_ints([*prompt_tokens, *seq.tokens])
        )
        for step, (tok, topk_step) in enumerate(zip(seq.tokens, seq.topk_logprobs, strict=True)):
            assert topk_step is not None and len(topk_step) == 4
            assert topk_step[0][0] == tok
            assert topk_step[0][1] == pytest.approx(
                scored_full[len(prompt_tokens) + step], abs=1e-5
            )

        # k > vocab (256 on mock) pads with sentinel (-99999.0) and trims to 256.
        wide_topk = await sampler.sample(
            prompt,
            1,
            tinker.SamplingParams(max_tokens=1, temperature=0),
            topk_prompt_logprobs=260,
        )
        assert wide_topk.topk_prompt_logprobs_np is not None
        assert wide_topk.topk_prompt_logprobs_np.token_ids.shape == (len(prompt_tokens), 260)
        assert wide_topk.topk_prompt_logprobs is not None
        assert wide_topk.topk_prompt_logprobs[0] is None
        assert wide_topk.topk_prompt_logprobs[1] is not None
        assert len(wide_topk.topk_prompt_logprobs[1]) == 256

        # Dense and sparse CSR target_prompt_logprobs score candidate tokens at
        # prompt position row + 1 and preserve shape and layout.
        dense_ids = np.full((len(prompt_tokens) - 1, 3), -1, dtype=np.int64)
        dense_ids[0, 1] = 5
        dense_ids[2, 0] = 17
        dense_ids[2, 2] = 42
        dense_ids[3, 0] = prompt_tokens[4]
        dense_target = tinker.TensorData.from_numpy(dense_ids)
        sparse_target = tinker.TensorData(
            data=[5, 17, 42, prompt_tokens[4]],
            dtype="int64",
            shape=[len(prompt_tokens) - 1, 3],
            sparse_crow_indices=[0, 1, 1, 3, 4],
            sparse_col_indices=[1, 0, 2, 0],
        )

        # prompt_logprobs_last_n limits prompt_logprobs and topk_prompt_logprobs
        # but must NOT exclude row 0 of target_prompt_logprobs or prompt_alt_tokens_k.
        suffix_dense = await sampler.sample(
            prompt,
            1,
            tinker.SamplingParams(max_tokens=1, temperature=0),
            include_prompt_logprobs=True,
            topk_prompt_logprobs=3,
            prompt_logprobs_last_n=2,
            target_prompt_logprobs=dense_target,
            prompt_alt_tokens_k=4,
        )
        suffix_sparse = await sampler.sample(
            prompt,
            1,
            tinker.SamplingParams(max_tokens=1, temperature=1.0, seed=9),
            target_prompt_logprobs=sparse_target,
            prompt_alt_tokens_k=4,
        )
        suffix_sparse_repeat = await sampler.sample(
            prompt,
            1,
            tinker.SamplingParams(max_tokens=1, temperature=1.0, seed=9),
            prompt_alt_tokens_k=4,
        )

        # Verify prompt_logprobs_last_n through compute_logprobs too.
        last_n_direct = await sampler.compute_logprobs(prompt, prompt_logprobs_last_n=2)
        assert suffix_dense.prompt_logprobs is not None
        assert suffix_dense.prompt_logprobs[:3] == [None, None, None]
        assert last_n_direct[:3] == [None, None, None]
        assert suffix_dense.prompt_logprobs[3:] == pytest.approx(full.prompt_logprobs[3:], abs=1e-5)
        assert last_n_direct[3:] == pytest.approx(full.prompt_logprobs[3:], abs=1e-5)
        assert suffix_dense.topk_prompt_logprobs is not None
        assert suffix_dense.topk_prompt_logprobs[:3] == [None, None, None]
        for pos in (3, 4):
            assert suffix_dense.topk_prompt_logprobs[pos] is not None
            assert full.topk_prompt_logprobs[pos] is not None
            assert [t for t, _ in suffix_dense.topk_prompt_logprobs[pos]] == [
                t for t, _ in full.topk_prompt_logprobs[pos][:3]
            ]

        # Verify dense & sparse target_prompt_logprobs values against compute_logprobs.
        assert suffix_dense.target_prompt_logprobs is not None
        assert suffix_dense.target_prompt_logprobs.sparse_crow_indices is None
        assert suffix_dense.target_prompt_logprobs.shape == [len(prompt_tokens) - 1, 3]
        dense_vals = np.asarray(suffix_dense.target_prompt_logprobs.data, dtype=np.float32).reshape(
            len(prompt_tokens) - 1, 3
        )
        assert dense_vals[0, 0] == 0.0 and dense_vals[1, 0] == 0.0 and dense_vals[2, 1] == 0.0
        cand_row0 = await sampler.compute_logprobs(tinker.ModelInput.from_ints([2, 5]))
        cand_row2_a = await sampler.compute_logprobs(tinker.ModelInput.from_ints([2, 7, 11, 17]))
        cand_row2_b = await sampler.compute_logprobs(tinker.ModelInput.from_ints([2, 7, 11, 42]))
        assert dense_vals[0, 1] == pytest.approx(cand_row0[1], abs=1e-5)
        assert dense_vals[2, 0] == pytest.approx(cand_row2_a[3], abs=1e-5)
        assert dense_vals[2, 2] == pytest.approx(cand_row2_b[3], abs=1e-5)
        assert dense_vals[3, 0] == pytest.approx(full.prompt_logprobs[4], abs=1e-5)

        assert suffix_sparse.target_prompt_logprobs is not None
        assert suffix_sparse.target_prompt_logprobs.shape == [len(prompt_tokens) - 1, 3]
        assert suffix_sparse.target_prompt_logprobs.sparse_crow_indices == [0, 1, 1, 3, 4]
        assert suffix_sparse.target_prompt_logprobs.sparse_col_indices == [1, 0, 2, 0]
        assert suffix_sparse.target_prompt_logprobs.data == pytest.approx(
            [dense_vals[0, 1], dense_vals[2, 0], dense_vals[2, 2], dense_vals[3, 0]], abs=1e-5
        )

        # Verify prompt_alt_tokens_k for both greedy and seeded sampling.
        assert suffix_dense.prompt_alt_tokens is not None
        greedy_toks = np.asarray(
            suffix_dense.prompt_alt_tokens.tokens.data, dtype=np.int64
        ).reshape(len(prompt_tokens) - 1, 4)
        greedy_lps = np.asarray(
            suffix_dense.prompt_alt_tokens.logprobs.data, dtype=np.float32
        ).reshape(len(prompt_tokens) - 1, 4)
        for row in range(len(prompt_tokens) - 1):
            row_topk = full.topk_prompt_logprobs[row + 1]
            assert row_topk is not None
            top_tok, top_lp = row_topk[0]
            assert greedy_toks[row].tolist() == [top_tok] * 4
            assert greedy_lps[row].tolist() == pytest.approx([top_lp] * 4, abs=1e-5)

        assert suffix_sparse.prompt_alt_tokens is not None
        assert suffix_sparse_repeat.prompt_alt_tokens is not None
        assert (
            suffix_sparse.prompt_alt_tokens.tokens.data
            == suffix_sparse_repeat.prompt_alt_tokens.tokens.data
        )
        assert suffix_sparse.prompt_alt_tokens.logprobs.data == pytest.approx(
            suffix_sparse_repeat.prompt_alt_tokens.logprobs.data, abs=1e-6
        )
        sampled_toks = np.asarray(
            suffix_sparse.prompt_alt_tokens.tokens.data, dtype=np.int64
        ).reshape(len(prompt_tokens) - 1, 4)
        sampled_lps = np.asarray(
            suffix_sparse.prompt_alt_tokens.logprobs.data, dtype=np.float32
        ).reshape(len(prompt_tokens) - 1, 4)
        check_tok = int(sampled_toks[1, 0])
        check_lp = await sampler.compute_logprobs(
            tinker.ModelInput.from_ints([*prompt_tokens[:2], check_tok])
        )
        assert float(sampled_lps[1, 0]) == pytest.approx(check_lp[2], abs=1e-5)

        # prompt_alt_tokens_k at temperature != 1.0 returns raw model logprobs
        # and does not perturb seeded completion tokens.
        temp_params = tinker.SamplingParams(max_tokens=6, temperature=0.5, seed=13)
        plain_temp = await sampler.sample(prompt, 1, temp_params)
        alt_temp = await sampler.sample(prompt, 1, temp_params, prompt_alt_tokens_k=4)
        assert alt_temp.sequences[0].tokens == plain_temp.sequences[0].tokens
        assert alt_temp.prompt_alt_tokens is not None
        alt_temp_tok = int(alt_temp.prompt_alt_tokens.tokens.data[0])
        alt_temp_scored = await sampler.compute_logprobs(
            tinker.ModelInput.from_ints([prompt_tokens[0], alt_temp_tok])
        )
        assert float(alt_temp.prompt_alt_tokens.logprobs.data[0]) == pytest.approx(
            alt_temp_scored[1], abs=1e-5
        )

        # Single-token prompt with prompt_alt_tokens_k returns an empty [0, k]
        # tensor without error.
        one_tok_alt = await sampler.sample(
            tinker.ModelInput.from_ints([2]),
            1,
            tinker.SamplingParams(max_tokens=2, temperature=0),
            prompt_alt_tokens_k=2,
        )
        assert one_tok_alt.prompt_alt_tokens is not None
        assert one_tok_alt.prompt_alt_tokens.tokens.shape == [0, 2]
        assert one_tok_alt.prompt_alt_tokens.tokens.data == []
        assert one_tok_alt.prompt_alt_tokens.logprobs.shape == [0, 2]
        assert one_tok_alt.prompt_alt_tokens.logprobs.data == []

        # Dense target_prompt_logprobs exceeding Axum's 2 MiB default body limit
        # (~3 MiB JSON payload) succeeds under `/asample`'s 32 MiB body cap.
        wide_prompt = [2 + (i % 200) for i in range(1001)]
        wide_cells = [-1] * (1000 * 1000)
        wide_cells[0] = wide_prompt[1]
        wide_cells[999 * 1000 + 5] = wide_prompt[1000]
        wide_res = await sampler.sample(
            tinker.ModelInput.from_ints(wide_prompt),
            1,
            tinker.SamplingParams(max_tokens=1, temperature=0),
            include_prompt_logprobs=True,
            target_prompt_logprobs=tinker.TensorData(
                data=wide_cells, dtype="int64", shape=[1000, 1000]
            ),
        )
        assert wide_res.prompt_logprobs is not None
        assert wide_res.target_prompt_logprobs is not None
        assert wide_res.target_prompt_logprobs.shape == [1000, 1000]
        assert wide_res.target_prompt_logprobs.data[0] == pytest.approx(
            wide_res.prompt_logprobs[1], abs=1e-5
        )
        assert wide_res.target_prompt_logprobs.data[999 * 1000 + 5] == pytest.approx(
            wide_res.prompt_logprobs[1000], abs=1e-5
        )
        assert wide_res.target_prompt_logprobs.data[1] == 0.0

        # Large (> 4 MiB) topk_prompt_logprobs response exceeds Tonic's default
        # 4 MiB gRPC message limit and must traverse worker and peer channels.
        big_prompt = tinker.ModelInput.from_ints([2 + (i % 200) for i in range(600)])
        big_res = await sampler.sample(
            big_prompt,
            1,
            tinker.SamplingParams(max_tokens=1, temperature=0),
            topk_prompt_logprobs=1000,
        )
        assert big_res.topk_prompt_logprobs_np is not None
        assert big_res.topk_prompt_logprobs_np.token_ids.shape == (600, 1000)

    asyncio.run(run())

    # Server-side HTTP validation rejects malformed sampling options with 400.
    headers = {"x-api-key": alpha_key}
    with httpx.Client(base_url=cluster.url, timeout=15) as http:
        session = http.post("/api/v1/create_session", headers=headers).json()["session_id"]
        sampler_id = http.post(
            "/api/v1/create_sampling_session",
            headers=headers,
            json={"session_id": session, "sampling_session_seq_id": 0, "base_model": "mock"},
        ).json()["sampling_session_id"]
        base_body: dict[str, object] = {
            "sampling_session_id": sampler_id,
            "num_samples": 1,
            "prompt": {"chunks": [{"type": "encoded_text", "tokens": [2, 7, 11]}]},
            "sampling_params": {"max_tokens": 2, "seed": 1},
        }
        invalid_cases: list[dict[str, object]] = [
            {"seq_id": 1, "prompt_logprobs_last_n": 1},
            {"seq_id": 2, "prompt_logprobs": True, "prompt_logprobs_last_n": 3},
            {
                "seq_id": 4,
                "target_prompt_logprobs": {"data": [-1, -1], "dtype": "int64", "shape": [2, 1]},
            },
            {
                "seq_id": 5,
                "target_prompt_logprobs": {
                    "data": [5],
                    "dtype": "int64",
                    "shape": [2, 1],
                    "sparse_crow_indices": [0, 1],
                    "sparse_col_indices": [0],
                },
            },
            {
                "seq_id": 6,
                "target_prompt_logprobs": {
                    "data": [5, 6],
                    "dtype": "int64",
                    "shape": [2, 3],
                    "sparse_crow_indices": [0, 2, 2],
                    "sparse_col_indices": [2, 1],
                },
            },
            {
                "seq_id": 7,
                "num_samples": 16,
                "sampling_params": {"max_tokens": 100, "seed": 1},
                "topk_sample_logprobs": 1000,
            },
            {"seq_id": 8, "record_stability_info": True},
        ]
        for extra in invalid_cases:
            resp = http.post("/api/v1/asample", headers=headers, json=base_body | extra)
            assert resp.status_code == 400, (extra, resp.text)

        bad_cursor = http.post(
            "/api/v1/retrieve_futures",
            headers=headers,
            json={
                "target": {
                    "type": "sampling_session",
                    "sampling_session_id": sampler_id,
                    "cloned_sampler_id": 0,
                },
                "prev_cursor": (1 << 63),
                "timeout": 0,
            },
        )
        assert bad_cursor.status_code == 400, bad_cursor.text


@pytest.mark.parametrize("servers", [2])
@pytest.mark.parametrize("worker_extra_env", [{"METRL_MAX_ENGINE_CALLS": "1"}])
@pytest.mark.parametrize("mock_fault", ["delay:sample:1:4,delay:sample:2:1,delay:sample:3:15"])
def test_cancel_future_frees_queue_and_enforces_isolation(cluster: Cluster) -> None:
    """Cancelling a queued sample across servers removes its worker gate wait
    so the engine never runs it and later samples proceed once the running
    sample finishes; cross-org cancel returns 404, non-sample ids return 400,
    and repeating cancel is idempotent."""
    alpha_key, beta_key = cluster.key("alpha"), cluster.key("beta")
    alpha, beta = {"x-api-key": alpha_key}, {"x-api-key": beta_key}
    s0, s1 = (httpx.Client(base_url=url, timeout=30) for url in cluster.server_urls)
    with s0, s1:
        session = s0.post("/api/v1/create_session", headers=alpha).json()["session_id"]
        sampler_id = s0.post(
            "/api/v1/create_sampling_session",
            headers=alpha,
            json={"session_id": session, "sampling_session_seq_id": 0, "base_model": "mock"},
        ).json()["sampling_session_id"]
        model_id = s0.post(
            "/api/v1/create_model",
            headers=alpha,
            json={
                "session_id": session,
                "model_seq_id": 0,
                "base_model": "mock",
                "lora_config": {"rank": 8},
            },
        ).json()["request_id"]
        # Non-sample ids cannot be cancelled.
        assert (
            s0.post(
                "/api/v1/cancel_future", headers=alpha, json={"request_id": model_id}
            ).status_code
            == 400
        )

        def submit(client: httpx.Client, seq: int) -> str:
            resp = client.post(
                "/api/v1/asample",
                headers=alpha,
                json={
                    "sampling_session_id": sampler_id,
                    "seq_id": seq,
                    "num_samples": 1,
                    "prompt": {"chunks": [{"type": "encoded_text", "tokens": [2, 7, 11]}]},
                    "sampling_params": {"max_tokens": 4, "seed": 3},
                },
            )
            assert resp.status_code == 200, resp.text
            return resp.json()["request_id"]

        blocker = submit(s0, 0)
        wait_for(
            lambda: (
                cluster.metrics(cluster.worker_metrics_url).get(
                    'metrl_engine_calls_inflight{kind="sample"}', 0
                )
                == 1
            ),
            "blocker sample never entered the engine",
        )
        victim = submit(s0, 1)
        wait_for(
            lambda: (
                cluster.metrics(cluster.worker_metrics_url).get(
                    'metrl_gate_waiting{kind="sample"}', 0
                )
                == 1
            ),
            "victim sample never queued at the worker gate",
        )
        after = submit(s1, 2)
        wait_for(
            lambda: (
                cluster.metrics(cluster.worker_metrics_url).get(
                    'metrl_gate_waiting{kind="sample"}', 0
                )
                == 2
            ),
            "third sample never queued behind victim",
        )

        # Cross-org cancel must fail with 404 and leave blocker intact.
        assert (
            s1.post("/api/v1/cancel_future", headers=beta, json={"request_id": blocker}).status_code
            == 404
        )
        # Cancel victim from the OTHER server (peer CancelSample).
        cancelled = s1.post("/api/v1/cancel_future", headers=alpha, json={"request_id": victim})
        assert cancelled.status_code == 200, cancelled.text

        # Victim fails immediately as cancelled; repeating cancel is idempotent.
        victim_result = s0.post(
            "/api/v1/retrieve_future", headers=alpha, json={"request_id": victim}
        )
        assert victim_result.status_code == 200
        assert victim_result.json() == {"error": "sample cancelled", "category": "user"}
        assert (
            s0.post("/api/v1/cancel_future", headers=alpha, json={"request_id": victim}).status_code
            == 200
        )

        # Wait for both blocker and after to complete; victim never enters the
        # engine, so the 3rd-call 15s fault never triggers and only 2 engine
        # calls run.
        deadline = time.monotonic() + 20.0
        for req_id in (blocker, after):
            while True:
                resp = s1.post(
                    "/api/v1/retrieve_future", headers=alpha, json={"request_id": req_id}
                )
                if resp.status_code != 408:
                    assert resp.status_code == 200, resp.text
                    break
                assert time.monotonic() < deadline, f"timed out waiting for {req_id}"
        calls = cluster.metrics(cluster.worker_metrics_url)[
            'metrl_engine_call_duration_seconds_count{kind="sample",status="ok"}'
        ]
        assert calls == 2, f"cancelled queued sample still ran on the engine ({calls} calls)"


@pytest.mark.parametrize("worker_extra_env", [{"METRL_MAX_ENGINE_CALLS": "1"}])
def test_cancel_future_stops_active_generation_cooperatively(cluster: Cluster) -> None:
    """Cancelling a sample that is already generating tokens inside the engine
    (both directly via HTTP and by cancelling a Tinker SDK future) delivers
    cooperative `CancelSample`, exits the decode loop early, and frees the
    single worker engine slot for subsequent samples."""
    alpha_key = cluster.key("alpha")
    headers = {"x-api-key": alpha_key}
    with httpx.Client(base_url=cluster.url, timeout=30) as http:
        session = http.post("/api/v1/create_session", headers=headers).json()["session_id"]
        sampler_id = http.post(
            "/api/v1/create_sampling_session",
            headers=headers,
            json={"session_id": session, "sampling_session_seq_id": 0, "base_model": "mock"},
        ).json()["sampling_session_id"]

        # 16 sequences * 4093 tokens with topk_sample_logprobs=15 and top_p=0.999
        # takes ~8.5s on one compute thread if not cooperatively cancelled mid-decode.
        long_req = http.post(
            "/api/v1/asample",
            headers=headers,
            json={
                "sampling_session_id": sampler_id,
                "seq_id": 0,
                "num_samples": 16,
                "prompt": {"chunks": [{"type": "encoded_text", "tokens": [2, 7, 11]}]},
                "sampling_params": {"max_tokens": 4093, "seed": 5, "top_p": 0.999},
                "topk_sample_logprobs": 15,
            },
        )
        assert long_req.status_code == 200, long_req.text
        long_id = long_req.json()["request_id"]

        wait_for(
            lambda: (
                cluster.metrics(cluster.worker_metrics_url).get(
                    'metrl_engine_calls_inflight{kind="sample"}', 0
                )
                == 1
            ),
            "long generation never entered the engine",
        )
        started_cancel = time.monotonic()
        cancelled = http.post(
            "/api/v1/cancel_future", headers=headers, json={"request_id": long_id}
        )
        assert cancelled.status_code == 200, cancelled.text

        # The engine exits early, reports the sample cancelled, and frees the
        # single slot well below the ~8.5s uncancelled runtime.
        wait_for(
            lambda: (
                cluster.metrics(cluster.worker_metrics_url).get(
                    'metrl_engine_calls_inflight{kind="sample"}', 0
                )
                == 0
            ),
            "active generation did not stop cooperatively after CancelSample",
            timeout=2.0,
        )
        assert time.monotonic() - started_cancel < 2.0
        long_result = http.post(
            "/api/v1/retrieve_future", headers=headers, json={"request_id": long_id}
        )
        assert long_result.status_code == 200, long_result.text
        assert long_result.json() == {"error": "sample cancelled", "category": "user"}

        quick_req = http.post(
            "/api/v1/asample",
            headers=headers,
            json={
                "sampling_session_id": sampler_id,
                "seq_id": 1,
                "num_samples": 1,
                "prompt": {"chunks": [{"type": "encoded_text", "tokens": [2, 7, 11]}]},
                "sampling_params": {"max_tokens": 4, "seed": 5},
            },
        )
        assert quick_req.status_code == 200, quick_req.text
        quick_id = quick_req.json()["request_id"]
        deadline = time.monotonic() + 20.0
        while True:
            resp = http.post(
                "/api/v1/retrieve_future", headers=headers, json={"request_id": quick_id}
            )
            if resp.status_code != 408:
                assert resp.status_code == 200, resp.text
                assert resp.headers["content-type"].startswith("application/x-protobuf")
                assert len(resp.content) > 0
                break
            assert time.monotonic() < deadline, "timed out waiting for quick follow-up sample"

    # Also verify the Tinker SDK cancels in-flight sampling futures through
    # `POST /api/v1/cancel_future` when the awaiting coroutine is cancelled.
    cancels_before = cluster.metrics(cluster.server_metrics_urls[0]).get(
        'metrl_http_requests_total{kind="/api/v1/cancel_future",status="200"}', 0
    )

    async def sdk_cancel() -> None:
        client = tinker.ServiceClient(base_url=cluster.url, api_key=alpha_key)
        sampler = await client.create_sampling_client(base_model="mock")
        prompt = tinker.ModelInput.from_ints([2, 7, 11])
        long_task = asyncio.create_task(
            sampler.sample(
                prompt,
                16,
                tinker.SamplingParams(max_tokens=4093, seed=9, top_p=0.999),
                topk_sample_logprobs=15,
            ).result_async()
        )
        deadline = time.monotonic() + 15.0
        while (
            cluster.metrics(cluster.worker_metrics_url).get(
                'metrl_engine_calls_inflight{kind="sample"}', 0
            )
            != 1
        ):
            assert time.monotonic() < deadline, "SDK sample never entered the engine"
            await asyncio.sleep(0.05)
        started_cancel = time.monotonic()
        long_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await long_task
        deadline = started_cancel + 2.0
        while (
            cluster.metrics(cluster.worker_metrics_url).get(
                'metrl_engine_calls_inflight{kind="sample"}', 0
            )
            != 0
            or cluster.metrics(cluster.server_metrics_urls[0]).get(
                'metrl_http_requests_total{kind="/api/v1/cancel_future",status="200"}', 0
            )
            <= cancels_before
        ):
            assert time.monotonic() < deadline, (
                "SDK task cancel did not deliver /api/v1/cancel_future and free the engine"
            )
            await asyncio.sleep(0.05)
        assert time.monotonic() - started_cancel < 2.0
        follow_up = await sampler.sample(prompt, 1, tinker.SamplingParams(max_tokens=4, seed=9))
        assert len(follow_up.sequences[0].tokens) == 4

    asyncio.run(sdk_cancel())


@pytest.mark.parametrize("servers", [2])
def test_sample_retrieve_future_allow_metadata_only(cluster: Cluster) -> None:
    """Across two servers behind a balancer, `retrieve_future` with
    `allow_metadata_only=True` returns `complete_metadata` for large samples
    (> 64 KiB) without consuming them, serves the full protobuf on
    `allow_metadata_only=False`, and returns small samples inline."""
    headers = {"x-api-key": cluster.key("alpha")}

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
        pytest.fail(f"sample {request_id} never finished")

    with httpx.Client(base_url=cluster.url, timeout=30) as client:
        session = client.post("/api/v1/create_session", headers=headers).json()["session_id"]
        sampler = client.post(
            "/api/v1/create_sampling_session",
            headers=headers,
            json={"session_id": session, "sampling_session_seq_id": 0, "base_model": "mock"},
        ).json()["sampling_session_id"]

        # Small sample returns protobuf inline even when allow_metadata_only=True.
        small_id = client.post(
            "/api/v1/asample",
            headers=headers,
            json={
                "sampling_session_id": sampler,
                "seq_id": 0,
                "num_samples": 1,
                "prompt": {"chunks": [{"type": "encoded_text", "tokens": [2, 7, 11]}]},
                "sampling_params": {"max_tokens": 4, "seed": 1},
            },
        ).json()["request_id"]
        small_resp = poll_raw(client, small_id, allow_metadata_only=True)
        assert small_resp.status_code == 200
        assert small_resp.headers["content-type"] == "application/x-protobuf"
        assert len(deserialize_sample_response(small_resp.content).sequences[0].tokens) == 4

        # Large sample: 512 prompt tokens x 64 topk_prompt_logprobs (~262 KiB > 64 KiB).
        big_prompt = [i % 200 + 1 for i in range(512)]
        big_id = client.post(
            "/api/v1/asample",
            headers=headers,
            json={
                "sampling_session_id": sampler,
                "seq_id": 1,
                "num_samples": 1,
                "prompt": {"chunks": [{"type": "encoded_text", "tokens": big_prompt}]},
                "sampling_params": {"max_tokens": 2, "seed": 2},
                "topk_prompt_logprobs": 64,
            },
        ).json()["request_id"]
        # Two consecutive metadata-only peeks hit both servers through the balancer
        # (local and remote peer) and return identical metadata without dropping the sample.
        meta_first = poll_raw(client, big_id, allow_metadata_only=True)
        assert meta_first.status_code == 200
        meta_first_body = meta_first.json()
        assert meta_first_body["status"] == "complete_metadata"
        assert meta_first_body["response_payload_size"] > 64 * 1024

        meta_second = poll_raw(client, big_id, allow_metadata_only=True)
        assert meta_second.status_code == 200
        assert meta_second.json() == meta_first_body

        full_resp = poll_raw(client, big_id, allow_metadata_only=False)
        assert full_resp.status_code == 200
        assert full_resp.headers["content-type"] == "application/x-protobuf"
        parsed = deserialize_sample_response(full_resp.content)
        assert parsed.topk_prompt_logprobs is not None
        assert len(parsed.topk_prompt_logprobs) == 512


def test_sampling_max_tokens_none(cluster: Cluster) -> None:
    """Omitting `max_tokens` (or passing null) generates up to the base's
    remaining `max_context_length - len(prompt)`, still stops early on `stop`,
    enforces the resolved top-k sample cell cap, rejects zero remaining room or
    explicit `max_tokens=0`, and preserves retry digest stability."""
    key = cluster.key("max-tokens-none")
    headers = {"x-api-key": key}

    async def flow() -> None:
        service = tinker.ServiceClient(base_url=cluster.url, api_key=key)
        rest = tinker.RestClient(base_url=cluster.url, api_key=key)
        caps = await rest.get_server_capabilities()
        mock_base = next(m for m in caps.supported_models if m.model_name == "mock")
        max_ctx = mock_base.max_context_length
        assert max_ctx is not None and max_ctx > 16

        sampler = await service.create_sampling_client(base_model="mock")

        # Near context boundary: max_tokens=None fills the exact remaining 6 tokens
        # and matches explicit max_tokens=6 under the same seed.
        near_full = tinker.ModelInput.from_ints([i % 200 + 1 for i in range(max_ctx - 6)])
        auto_out = await sampler.sample(
            near_full, 1, tinker.SamplingParams(max_tokens=None, seed=11)
        )
        explicit_out = await sampler.sample(
            near_full, 1, tinker.SamplingParams(max_tokens=6, seed=11)
        )
        assert auto_out.sequences[0].tokens == explicit_out.sequences[0].tokens
        assert len(auto_out.sequences[0].tokens) == 6
        assert auto_out.sequences[0].stop_reason == "length"

        # With a stop token on a short prompt, max_tokens=None stops early.
        short = tinker.ModelInput.from_ints([2, 7, 11])
        greedy = await sampler.sample(short, 1, tinker.SamplingParams(max_tokens=8, temperature=0))
        stop_tok = greedy.sequences[0].tokens[2]
        stopped = await sampler.sample(
            short, 1, tinker.SamplingParams(max_tokens=None, temperature=0, stop=[stop_tok])
        )
        assert stopped.sequences[0].tokens == greedy.sequences[0].tokens[:3]
        assert stopped.sequences[0].stop_reason == "stop"

        # Full-context prompt leaves zero room for max_tokens=None -> 400.
        full_prompt = tinker.ModelInput.from_ints([1] * max_ctx)
        with pytest.raises(tinker.BadRequestError):
            await sampler.sample(full_prompt, 1, tinker.SamplingParams(max_tokens=None, seed=1))

        # Resolved max_tokens (= max_ctx - 3) * num_samples * topk_sample_logprobs
        # exceeds the 1,000,000 cell cap -> 400.
        with pytest.raises(tinker.BadRequestError):
            await sampler.sample(
                short,
                num_samples=2,
                sampling_params=tinker.SamplingParams(max_tokens=None, seed=1),
                topk_sample_logprobs=200,
            )

    asyncio.run(flow())

    with httpx.Client(base_url=cluster.url, timeout=30) as api:
        session = api.post("/api/v1/create_session", headers=headers).json()["session_id"]
        sampler_id = api.post(
            "/api/v1/create_sampling_session",
            headers=headers,
            json={"session_id": session, "sampling_session_seq_id": 0, "base_model": "mock"},
        ).json()["sampling_session_id"]

        # Explicit max_tokens=0 is rejected (400).
        zero_resp = api.post(
            "/api/v1/asample",
            headers=headers,
            json={
                "sampling_session_id": sampler_id,
                "seq_id": 0,
                "num_samples": 1,
                "prompt": {"chunks": [{"type": "encoded_text", "tokens": [2, 7, 11]}]},
                "sampling_params": {"max_tokens": 0},
            },
        )
        assert zero_resp.status_code == 400

        # Retry digest: repeating max_tokens=None on the same seq_id deduplicates;
        # switching to an explicit max_tokens on the same seq_id answers 400.
        near_full_tokens = [i % 200 + 1 for i in range(4090)]
        base_body = {
            "sampling_session_id": sampler_id,
            "seq_id": 1,
            "num_samples": 1,
            "prompt": {"chunks": [{"type": "encoded_text", "tokens": near_full_tokens}]},
            "sampling_params": {"max_tokens": None, "seed": 5},
        }
        first = api.post("/api/v1/asample", headers=headers, json=base_body)
        assert first.status_code == 200, first.text
        retry = api.post("/api/v1/asample", headers=headers, json=base_body)
        assert retry.status_code == 200, retry.text
        assert retry.json()["request_id"] == first.json()["request_id"]
        changed = api.post(
            "/api/v1/asample",
            headers=headers,
            json=base_body | {"sampling_params": {"max_tokens": 6, "seed": 5}},
        )
        assert changed.status_code == 400


@pytest.mark.parametrize("server_env", [{"FAILPOINTS": "worker_rpc_timeout_ms=return(1500)"}])
@pytest.mark.parametrize("mock_fault", ["delay:sample:1:4"])
def test_slow_sample_timeout_fails_terminally_without_retrying(cluster: Cluster) -> None:
    """A sample exceeding the worker gRPC call timeout fails terminally as a
    server error instead of answering 410 Gone and trapping the Tinker SDK in
    a retry loop, and subsequent fast samples continue succeeding."""
    alpha_key = cluster.key("alpha")
    prompt = tinker.ModelInput.from_ints([2, 7, 11])
    params = tinker.SamplingParams(max_tokens=4, seed=31)

    async def run() -> float:
        client = tinker.ServiceClient(base_url=cluster.url, api_key=alpha_key)
        sampler = await client.create_sampling_client(base_model="mock")
        started = time.monotonic()
        with pytest.raises(tinker.RequestFailedError) as exc_info:
            await sampler.sample(prompt, 1, params)
        elapsed = time.monotonic() - started
        assert exc_info.value.category == tinker.types.RequestErrorCategory.Server
        assert "worker sampling failed" in str(exc_info.value)

        # No retries should have been submitted for the timed-out sample.
        admitted = int(
            cluster.metrics(cluster.server_metrics_urls[0]).get(
                'metrl_http_requests_total{kind="/api/v1/asample",status="200"}', 0
            )
        )
        assert admitted == 1, f"expected 1 asample (no SDK retry on timeout), got {admitted}"

        # A subsequent fast sample completes normally.
        recovered = await sampler.sample(prompt, 1, params)
        assert len(recovered.sequences) == 1 and len(recovered.sequences[0].tokens) == 4
        return elapsed

    elapsed = asyncio.run(run())
    assert 1.4 <= elapsed < 3.5, (
        f"expected worker_rpc_timeout_ms=1500 to fail terminally near 1.5s, got {elapsed:.2f}s"
    )


@pytest.mark.parametrize("worker_extra_env", [{"METRL_MAX_ENGINE_CALLS": "2"}])
@pytest.mark.parametrize("mock_fault", ["delay:sample:*:1.0"])
def test_hot_lora_spills_across_sampler_replicas(cluster: Cluster, tmp_path: Path) -> None:
    """Small bursts on one LoRA stay pinned to its rank-1 sampler (preserving
    adapter cache locality), while a hot burst beyond the primary worker's
    capacity spills across replicas and splits load evenly."""
    worker2_grpc, worker2_system = free_ports(2)
    worker2_addr = f"127.0.0.1:{worker2_grpc}"
    worker2_metrics_url = f"http://127.0.0.1:{worker2_system}/metrics"
    worker2_env = cluster.worker_env | {
        "METRL_GRPC_ADDR": worker2_addr,
        "METRL_SYSTEM_ADDR": f"127.0.0.1:{worker2_system}",
    }

    with (
        ExitStack() as stack,
        (tmp_path / "worker2.log").open("wb") as log2,
    ):
        spawn(stack, [WORKER], worker2_env, log2)
        wait_for(
            lambda: worker2_addr in cluster.psql("worker_addrs").splitlines(),
            "second sampler worker never registered",
            timeout=15,
        )
        # Create a key after registration and wait for CDC to apply it so the
        # server's view is guaranteed to contain both live workers.
        alpha_key = cluster.key("alpha")
        wait_for(
            lambda: cluster.capabilities(alpha_key).status_code == 200,
            "CDC view never caught up past second worker registration",
        )

        def sample_counts() -> tuple[int, int]:
            return (
                int(
                    cluster.metrics(cluster.worker_metrics_url).get(
                        'metrl_engine_call_duration_seconds_count{kind="sample",status="ok"}',
                        0,
                    )
                ),
                int(
                    cluster.metrics(worker2_metrics_url).get(
                        'metrl_engine_call_duration_seconds_count{kind="sample",status="ok"}',
                        0,
                    )
                ),
            )

        def adapter_loads() -> tuple[int, int]:
            return (
                int(
                    cluster.metrics(cluster.worker_metrics_url).get(
                        'metrl_adapter_loads_total{status="ok"}', 0
                    )
                ),
                int(
                    cluster.metrics(worker2_metrics_url).get(
                        'metrl_adapter_loads_total{status="ok"}', 0
                    )
                ),
            )

        prompt = tinker.ModelInput.from_ints([2, 7, 11, 13])
        params = tinker.SamplingParams(max_tokens=4, seed=42)

        async def run() -> None:
            client = tinker.ServiceClient(base_url=cluster.url, api_key=alpha_key)
            training = await client.create_lora_training_client(base_model="mock")
            sampler = await training.save_weights_and_get_sampling_client()

            # Phase 1: 2 concurrent samples fit within rank-1's max_engine_calls=2,
            # so both stay on the primary worker and only that worker loads the adapter.
            small = await asyncio.gather(*[sampler.sample(prompt, 1, params) for _ in range(2)])
            assert [r.sequences[0].tokens for r in small] == [small[0].sequences[0].tokens] * 2
            after_small = sample_counts()
            loads_after_small = adapter_loads()
            assert sorted(zip(after_small, loads_after_small, strict=True)) == [
                (0, 0),
                (2, 1),
            ], (
                "expected small burst and adapter load to stay on the same rank-1 worker, "
                f"got counts {after_small} and loads {loads_after_small}"
            )

            # Phase 2: 4 concurrent samples exceed rank-1's capacity of 2, so the
            # excess spills to rank-2 and splits 2/2 across both replicas.
            hot = await asyncio.gather(*[sampler.sample(prompt, 1, params) for _ in range(4)])
            assert [r.sequences[0].tokens for r in hot] == [small[0].sequences[0].tokens] * 4
            after_hot = sample_counts()
            deltas = (after_hot[0] - after_small[0], after_hot[1] - after_small[1])
            assert deltas == (2, 2), (
                f"expected hot burst to split 2/2 across both replicas, got deltas {deltas}"
            )
            loads_after_hot = adapter_loads()
            assert loads_after_hot == (1, 1), (
                f"expected both replicas to load the hot adapter once, got {loads_after_hot}"
            )

        asyncio.run(run())


@pytest.mark.parametrize("local_objects", [True])
@pytest.mark.parametrize("worker_extra_env", [{"METRL_ENGINE__MOCK__ROUTING_REPLAY": "true"}])
def test_routing_replay_provenance_spans_and_tenant_isolation(
    cluster: Cluster, tmp_path: Path
) -> None:
    """Sampler records MoE routing keyed by tenant and sequence_id; trainer
    resolves PromptProvenanceSpan + SampledProvenanceSpan (including zero-length
    runs, stitched multi-sequence and mixed batches), persists task-retained
    routing snapshots so crash replay survives `orgs/*/routing/` expiration,
    rejects out-of-bounds spans, and blocks cross-org sequence_id reads."""
    assert cluster.object_dir is not None, "test uses local object store"
    object_dir = cluster.object_dir
    alpha_key = cluster.key("alpha")
    beta_key = cluster.key("beta")

    async def run() -> None:
        alpha = tinker.ServiceClient(base_url=cluster.url, api_key=alpha_key)
        beta = tinker.ServiceClient(base_url=cluster.url, api_key=beta_key)

        sampler = await alpha.create_sampling_client(base_model="mock")
        prompt = [3, 7, 11]
        sampled = await sampler.sample(
            prompt=types.ModelInput.from_ints(prompt),
            num_samples=2,
            sampling_params=types.SamplingParams(max_tokens=4, seed=19, temperature=1.0),
        )
        seq0, seq1 = sampled.sequences
        assert len(seq0.tokens) == 4 and len(seq1.tokens) == 4
        assert seq0.sequence_id != seq1.sequence_id

        # Standard RL autoregressive datum: model_input = full[:-1], targets = full[1:].
        full0 = prompt + list(seq0.tokens)
        base_datum = types.Datum(
            model_input=types.ModelInput.from_ints(full0[:-1]),
            loss_fn_inputs={
                "target_tokens": types.TensorData(data=full0[1:], dtype="int64"),
                "weights": types.TensorData(data=[1.0] * (len(full0) - 1), dtype="float32"),
            },
        )
        replayed_datum = base_datum.with_provenance(
            model_input=[
                types.PromptProvenanceSpan(
                    sequence_id="unused-zero-length-span", offset=0, length=0
                ),
                types.PromptProvenanceSpan(
                    sequence_id=seq0.sequence_id, offset=0, length=len(prompt)
                ),
                types.SampledProvenanceSpan(
                    sequence_id=seq0.sequence_id, offset=0, length=len(seq0.tokens) - 1
                ),
            ],
            loss_fn_inputs=[
                types.PromptProvenanceSpan(
                    sequence_id=seq0.sequence_id, offset=1, length=len(prompt) - 1
                ),
                types.SampledProvenanceSpan(
                    sequence_id=seq0.sequence_id, offset=0, length=len(seq0.tokens)
                ),
            ],
        )

        # Stitched cross-sequence datum (prompt slice from seq0 + sampled slice from seq1).
        stitched_tokens = prompt[1:] + list(seq1.tokens[:2])
        stitched_datum = types.Datum(
            model_input=types.ModelInput.from_ints(stitched_tokens),
            loss_fn_inputs={
                "target_tokens": types.TensorData(data=stitched_tokens, dtype="int64"),
                "weights": types.TensorData(data=[1.0] * len(stitched_tokens), dtype="float32"),
            },
        ).with_provenance(
            model_input=[
                types.PromptProvenanceSpan(sequence_id=seq0.sequence_id, offset=1, length=2),
                types.SampledProvenanceSpan(sequence_id=seq1.sequence_id, offset=0, length=2),
            ],
            loss_fn_inputs=[
                types.PromptProvenanceSpan(sequence_id=seq0.sequence_id, offset=1, length=2),
                types.SampledProvenanceSpan(sequence_id=seq1.sequence_id, offset=0, length=2),
            ],
        )

        # Identical initial models stepping with vs without R3 must diverge in trained state.
        tr_r3 = await alpha.create_lora_training_client(base_model="mock", rank=8, seed=7)
        tr_plain = await alpha.create_lora_training_client(base_model="mock", rank=8, seed=7)
        adam = types.AdamParams(learning_rate=1e-3)

        # Forward-only and mixed R3 + plain forward_backward succeed cleanly.
        fwd_out = await tr_r3.forward([replayed_datum, stitched_datum], "cross_entropy")
        assert len(fwd_out.loss_fn_outputs) == 2

        await tr_r3.forward_backward([replayed_datum, base_datum], "cross_entropy")
        await tr_r3.optim_step(adam)
        await tr_plain.forward_backward([base_datum, base_datum], "cross_entropy")
        await tr_plain.optim_step(adam)

        r3_after = await tr_r3.forward([base_datum], "cross_entropy")
        plain_after = await tr_plain.forward([base_datum], "cross_entropy")
        assert r3_after.loss_fn_outputs[0]["logprobs"].tolist() != (
            plain_after.loss_fn_outputs[0]["logprobs"].tolist()
        ), "replayed routing must reach the trainer and change its gradient digest"

        # Sampled span past recorded P + G - 1 length fails as a user error.
        oob_datum = types.Datum(
            model_input=types.ModelInput.from_ints(list(seq0.tokens)),
            loss_fn_inputs={
                "target_tokens": types.TensorData(data=list(seq0.tokens), dtype="int64"),
                "weights": types.TensorData(data=[1.0] * len(seq0.tokens), dtype="float32"),
            },
        ).with_provenance(
            model_input=[
                types.SampledProvenanceSpan(
                    sequence_id=seq0.sequence_id, offset=0, length=len(seq0.tokens)
                )
            ],
            loss_fn_inputs=[
                types.SampledProvenanceSpan(
                    sequence_id=seq0.sequence_id, offset=0, length=len(seq0.tokens)
                )
            ],
        )
        with pytest.raises(tinker.RequestFailedError, match="exceeds sequence"):
            await tr_r3.forward([oob_datum], "cross_entropy")

        # Cross-org isolation: beta cannot read alpha's recorded sequence_id.
        tr_beta = await beta.create_lora_training_client(base_model="mock", rank=8, seed=7)
        with pytest.raises(tinker.RequestFailedError, match="not found"):
            await tr_beta.forward([replayed_datum], "cross_entropy")

        # Crash replay must survive expiration of `orgs/*/routing/*.bin` via
        # the task-retained `routing.bin` snapshot written beside `input.pb`.
        seq_routing_files = list(object_dir.glob("orgs/*/routing/*.bin"))
        assert len(seq_routing_files) >= 2, "expected per-sequence routing files in object store"
        for path in seq_routing_files:
            path.unlink()
        task_routing_files = list(object_dir.glob("orgs/*/tasks/*/*/*/routing.bin"))
        assert task_routing_files, "expected task-retained routing snapshot beside input.pb"

        # Kill the worker holding `tr_r3` and start a fresh replacement so the
        # server must replay `tr_r3`'s R3 `forward_backward` + `optim_step`.
        cluster.worker.kill()
        cluster.worker.wait(timeout=10)
        replacement_grpc, replacement_system = free_ports(2)
        replacement_addr = f"127.0.0.1:{replacement_grpc}"
        replacement_env = cluster.worker_env | {
            "METRL_GRPC_ADDR": replacement_addr,
            "METRL_SYSTEM_ADDR": f"127.0.0.1:{replacement_system}",
        }
        with (
            ExitStack() as stack,
            (tmp_path / "replacement_worker.log").open("wb") as log,
        ):
            spawn(stack, [WORKER], replacement_env, log)
            wait_for(
                lambda: replacement_addr in cluster.psql("worker_addrs").splitlines(),
                "replacement worker never registered",
                timeout=15,
            )
            replayed_after = await tr_r3.forward([base_datum], "cross_entropy")
            assert replayed_after.loss_fn_outputs[0]["logprobs"].tolist() == (
                r3_after.loss_fn_outputs[0]["logprobs"].tolist()
            ), "crash replay must reconstruct exact R3 state after orgs/*/routing/ deletion"

    asyncio.run(run())
