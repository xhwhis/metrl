"""Multi-server `join_sampling_session` and `retrieve_futures` coordination,
failover, and chaos tests."""

import asyncio
import hashlib
import os
import signal
import time
import uuid
from contextlib import ExitStack
from pathlib import Path

import httpx
import pytest
import tinker
from conftest import WORKER, Cluster, create_key, free_ports, spawn, wait_for
from tinker.proto.response_conv import deserialize_sample_response


def _rank_server_indices(cluster: Cluster, org: str, sampler_id: str) -> list[int]:
    """Matches `Peers::rank` in `crates/server/src/sampling/peer.rs`."""
    rows = cluster.psql("servers").splitlines()
    addr_to_idx = {env["METRL_GRPC_ADDR"]: idx for idx, env in enumerate(cluster.server_envs)}
    sampler_bytes = uuid.UUID(sampler_id).bytes
    ranked: list[tuple[bytes, int]] = []
    for row in rows:
        server_id, peer_addr = row.split("|")
        digest = hashlib.sha256(
            org.encode() + sampler_bytes + (0).to_bytes(8, "big") + uuid.UUID(server_id).bytes
        ).digest()
        ranked.append((digest, addr_to_idx[peer_addr]))
    ranked.sort(key=lambda item: item[0], reverse=True)
    return [idx for _, idx in ranked]


@pytest.mark.parametrize("servers", [3])
def test_join_sampling_session_and_retrieve_futures_across_servers(cluster: Cluster) -> None:
    """Cloned SamplingClients join through Postgres across three servers without
    seq_id collisions (both base samplers and unnamed checkpoint samplers), and
    retrieve_futures routes to the target's home server, trims on prev_cursor,
    drops acknowledged payloads, and enforces org isolation."""
    alpha_key, beta_key = cluster.key("alpha"), cluster.key("beta")
    prompt = tinker.ModelInput.from_ints([2, 7, 11])
    params = tinker.SamplingParams(max_tokens=6, seed=11)

    async def run() -> tuple[str, str]:
        client = tinker.ServiceClient(base_url=cluster.url, api_key=alpha_key)
        base_sampler = await client.create_sampling_client(base_model="mock")
        training = await client.create_lora_training_client(base_model="mock", rank=8)
        ckpt_sampler = await training.save_weights_and_get_sampling_client()

        base_handle = base_sampler.get_sampler_handle()
        ckpt_handle = ckpt_sampler.get_sampler_handle()
        base_clone_a = tinker.SamplingClient.from_sampler_handle(base_handle, api_key=alpha_key)
        base_clone_b = tinker.SamplingClient.from_sampler_handle(base_handle, api_key=alpha_key)
        ckpt_clone_a = tinker.SamplingClient.from_sampler_handle(ckpt_handle, api_key=alpha_key)
        ckpt_clone_b = tinker.SamplingClient.from_sampler_handle(ckpt_handle, api_key=alpha_key)

        base_results = await asyncio.gather(
            base_sampler.sample(prompt, 1, params),
            base_clone_a.sample(prompt, 1, params),
            base_clone_b.sample(prompt, 1, params),
        )
        expected_base = base_results[0].sequences[0].tokens
        assert all(r.sequences[0].tokens == expected_base for r in base_results)

        ckpt_results = await asyncio.gather(
            ckpt_sampler.sample(prompt, 1, params),
            ckpt_clone_a.sample(prompt, 1, params),
            ckpt_clone_b.sample(prompt, 1, params),
        )
        expected_ckpt = ckpt_results[0].sequences[0].tokens
        assert all(r.sequences[0].tokens == expected_ckpt for r in ckpt_results)
        return base_sampler._sampling_session_id, ckpt_sampler._sampling_session_id

    base_sampler_id, ckpt_sampler_id = asyncio.run(run())

    alpha, beta = {"x-api-key": alpha_key}, {"x-api-key": beta_key}
    s0, s1, s2 = (httpx.Client(base_url=url, timeout=15) for url in cluster.server_urls)
    with s0, s1, s2:
        # Clones 1 and 2 were allocated by the SDK; next joins increment cleanly
        # across different replicas for both base and checkpoint samplers.
        j1 = s0.post(
            "/api/v1/join_sampling_session",
            headers=alpha,
            json={"sampling_session_id": base_sampler_id},
        )
        j2 = s1.post(
            "/api/v1/join_sampling_session",
            headers=alpha,
            json={"sampling_session_id": base_sampler_id},
        )
        assert j1.status_code == 200 and j2.status_code == 200
        assert (j1.json()["client_counter"], j2.json()["client_counter"]) == (3, 4)
        jc = s2.post(
            "/api/v1/join_sampling_session",
            headers=alpha,
            json={"sampling_session_id": ckpt_sampler_id},
        )
        assert jc.status_code == 200 and jc.json()["client_counter"] == 3
        assert (
            s0.post(
                "/api/v1/join_sampling_session",
                headers=beta,
                json={"sampling_session_id": base_sampler_id},
            ).status_code
            == 404
        )

        # Direct retrieve_futures across three servers: submit on s0 (clone 9),
        # poll on s1, ack + drop on s2, verify payload dropped on s0.
        req_id = s0.post(
            "/api/v1/asample",
            headers=alpha,
            json={
                "sampling_session_id": base_sampler_id,
                "seq_id": 9_000_000_000,
                "num_samples": 1,
                "prompt": {"chunks": [{"type": "encoded_text", "tokens": [2, 7, 11]}]},
                "sampling_params": {"max_tokens": 4, "seed": 7},
            },
        ).json()["request_id"]
        target = {
            "type": "sampling_session",
            "sampling_session_id": base_sampler_id,
            "cloned_sampler_id": 9,
        }
        assert (
            s1.post(
                "/api/v1/retrieve_futures",
                headers=beta,
                json={"target": target, "prev_cursor": 0, "timeout": 0},
            ).status_code
            == 404
        )
        polled = s1.post(
            "/api/v1/retrieve_futures",
            headers=alpha,
            json={"target": target, "prev_cursor": 0, "timeout": 10},
        )
        assert polled.status_code == 200, polled.text
        body = polled.json()
        assert body["cursor"] >= 1
        assert len(body["completions"]) == 1
        assert body["completions"][0]["request_id"] == req_id
        assert body["completions"][0]["state"] == "finished"
        assert body["completions"][0]["response_payload_uncompressed_size"] > 0

        # Ack cursor and report req_id retrieved: trims event and frees payload.
        # Empty `timeout=0` polls preserve `prev_cursor` without fabricating a
        # new epoch, and > 4096 `retrieved_request_ids` are truncated rather
        # than rejected with 400.
        empty_fresh = s2.post(
            "/api/v1/retrieve_futures",
            headers=alpha,
            json={
                "target": target | {"cloned_sampler_id": 99},
                "prev_cursor": 0,
                "timeout": 0,
            },
        )
        assert empty_fresh.status_code == 200
        assert empty_fresh.json() == {"completions": [], "cursor": 0}
        acked = s2.post(
            "/api/v1/retrieve_futures",
            headers=alpha,
            json={
                "target": target,
                "prev_cursor": body["cursor"],
                "timeout": 0,
                "retrieved_request_ids": [req_id],
            },
        )
        assert acked.status_code == 200 and acked.json()["completions"] == []
        assert acked.json()["cursor"] == body["cursor"]
        second_empty = s1.post(
            "/api/v1/retrieve_futures",
            headers=alpha,
            json={
                "target": target,
                "prev_cursor": body["cursor"],
                "timeout": 0,
                "retrieved_request_ids": [str(uuid.uuid4()) for _ in range(4100)],
            },
        )
        assert second_empty.status_code == 200, second_empty.text
        assert second_empty.json() == {"completions": [], "cursor": body["cursor"]}
        dropped = s0.post("/api/v1/retrieve_future", headers=alpha, json={"request_id": req_id})
        assert dropped.status_code == 404


@pytest.mark.parametrize("servers", [3])
@pytest.mark.parametrize(
    "mock_fault",
    ["delay:sample:1:3,delay:sample:2:3,delay:sample:3:3,delay:sample:5:3,delay:sample:6:3"],
)
def test_retrieve_futures_recovers_when_holder_or_home_is_killed(cluster: Cluster) -> None:
    """Killing a non-home holder lets the home's probe fail its sample so the
    SDK retries, and killing the rendezvous home itself lets the backup server
    hydrate, advance the cursor epoch, fail the dead home's sample, and
    complete all seeded retries."""
    alpha_key = cluster.key("alpha")
    prompt = tinker.ModelInput.from_ints([2, 7, 11])
    params = tinker.SamplingParams(max_tokens=8, seed=19)

    async def wait_inflight(target: int, *, exact: bool = False) -> None:
        deadline = time.monotonic() + 15.0
        while True:
            inflight = int(
                cluster.metrics(cluster.worker_metrics_url).get(
                    'metrl_engine_calls_inflight{kind="sample"}', 0
                )
            )
            if (inflight == target) if exact else (inflight >= target):
                return
            assert time.monotonic() < deadline, (
                f"worker sample inflight {inflight} did not reach {target}"
            )
            await asyncio.sleep(0.05)

    async def run() -> tuple[list[list[int]], list[list[int]]]:
        client = tinker.ServiceClient(base_url=cluster.url, api_key=alpha_key)
        sampler = await client.create_sampling_client(base_model="mock")
        order = _rank_server_indices(cluster, "alpha", sampler._sampling_session_id)
        home_idx, holder_idx = order[0], order[2]

        # Phase 1: kill a non-home holder (s_holder) while all 3 samples are in
        # flight across all 3 servers. Home H1 stays alive and probes s_holder.
        phase1_tasks = [
            asyncio.create_task(sampler.sample(prompt, 1, params).result_async()) for _ in range(3)
        ]
        await wait_inflight(3)
        cluster.servers[holder_idx].kill()
        cluster.servers[holder_idx].wait()
        phase1_results = await asyncio.gather(*phase1_tasks)
        await wait_inflight(0, exact=True)

        # Phase 2: kill the rendezvous home H1 itself while both samples are in
        # flight across the 2 surviving servers. Backup H2 hydrates and fails H1's sample.
        phase2_tasks = [
            asyncio.create_task(sampler.sample(prompt, 1, params).result_async()) for _ in range(2)
        ]
        await wait_inflight(2)
        cluster.servers[home_idx].kill()
        cluster.servers[home_idx].wait()
        phase2_results = await asyncio.gather(*phase2_tasks)
        await wait_inflight(0, exact=True)
        return (
            [res.sequences[0].tokens for res in phase1_results],
            [res.sequences[0].tokens for res in phase2_results],
        )

    phase1, phase2 = asyncio.run(run())
    assert len(phase1) == 3 and len(phase2) == 2
    assert all(len(seq) == 8 and seq == phase1[0] for seq in phase1 + phase2)
    worker_metrics = cluster.metrics(cluster.worker_metrics_url)
    completed = sum(
        worker_metrics.get(
            f'metrl_engine_call_duration_seconds_count{{kind="sample",status="{status}"}}', 0
        )
        for status in ("ok", "error")
    )
    assert completed >= 7, (
        f"expected >= 7 worker sample calls (5 initial + 2 killed retries), got {completed}"
    )


@pytest.mark.parametrize("servers", [2])
@pytest.mark.parametrize("server_env", [{"FAILPOINTS": "notify_sample_drop=return"}])
def test_retrieve_futures_rehydrates_after_dropped_notify_sample(cluster: Cluster) -> None:
    """When peer `NotifySample` RPCs fail transiently and leave home hydrated
    with `remote_holders` empty, an empty non-zero `retrieve_futures` timeout
    marks the queue unhydrated so the next poll re-hydrates from live peers and
    delivers the finished sample."""
    headers = {"x-api-key": cluster.key("alpha")}
    urls = [f"http://{env['METRL_HTTP_ADDR']}" for env in cluster.server_envs]

    with httpx.Client(timeout=30) as http:
        session = http.post(f"{urls[0]}/api/v1/create_session", headers=headers).json()[
            "session_id"
        ]
        sampler_id = http.post(
            f"{urls[0]}/api/v1/create_sampling_session",
            headers=headers,
            json={"session_id": session, "sampling_session_seq_id": 0, "base_model": "mock"},
        ).json()["sampling_session_id"]
        order = _rank_server_indices(cluster, "alpha", sampler_id)
        home_url, holder_url = urls[order[0]], urls[order[1]]
        target = {
            "type": "sampling_session",
            "sampling_session_id": sampler_id,
            "cloned_sampler_id": 0,
        }
        sample_body = {
            "sampling_session_id": sampler_id,
            "num_samples": 1,
            "prompt": {"chunks": [{"type": "encoded_text", "tokens": [2, 7, 11]}]},
            "sampling_params": {"max_tokens": 4, "seed": 3},
        }

        # Hydrate home with one local sample so `hydrated = true` and `remote_holders` is empty.
        first_id = http.post(
            f"{home_url}/api/v1/asample", headers=headers, json=sample_body | {"seq_id": 0}
        ).json()["request_id"]
        initial = http.post(
            f"{home_url}/api/v1/retrieve_futures",
            headers=headers,
            json={"target": target, "prev_cursor": 0, "timeout": 10},
        )
        assert initial.status_code == 200, initial.text
        initial_body = initial.json()
        assert [c["request_id"] for c in initial_body["completions"]] == [first_id]
        cursor = initial_body["cursor"]

        # Submit a second sample on the non-home holder; `notify_sample_drop` drops
        # both `Started` and `Finished` RPCs to home.
        second_id = http.post(
            f"{holder_url}/api/v1/asample", headers=headers, json=sample_body | {"seq_id": 1}
        ).json()["request_id"]
        deadline = time.monotonic() + 15.0
        while (
            cluster.metrics(cluster.worker_metrics_url).get(
                'metrl_engine_call_duration_seconds_count{kind="sample",status="ok"}', 0
            )
            < 2
        ):
            assert time.monotonic() < deadline, "second sample never completed on worker"
            time.sleep(0.05)

        # First non-zero poll sees empty `remote_holders`, times out empty (proving the
        # failpoint dropped `NotifySample`), and marks the queue unhydrated.
        timed_out = http.post(
            f"{home_url}/api/v1/retrieve_futures",
            headers=headers,
            json={"target": target, "prev_cursor": cursor, "timeout": 1},
        )
        assert timed_out.status_code == 200, timed_out.text
        timed_out_body = timed_out.json()
        assert timed_out_body["completions"] == [], (
            "expected NotifySample failpoint to drop push notifications before timeout"
        )

        # Follow-up poll re-hydrates from the holder and delivers the completion.
        recovered = http.post(
            f"{home_url}/api/v1/retrieve_futures",
            headers=headers,
            json={"target": target, "prev_cursor": timed_out_body["cursor"], "timeout": 5},
        )
        assert recovered.status_code == 200, recovered.text
        recovered_body = recovered.json()
        assert len(recovered_body["completions"]) == 1
        assert recovered_body["completions"][0]["request_id"] == second_id
        assert recovered_body["completions"][0]["state"] == "finished"
        assert recovered_body["cursor"] > timed_out_body["cursor"]


@pytest.mark.parametrize("servers", [3])
@pytest.mark.parametrize(
    "mock_fault",
    ["delay:sample:1:3,delay:sample:2:3,delay:sample:3:3"],
)
def test_retrieve_futures_tolerates_two_simultaneous_server_kills(cluster: Cluster) -> None:
    """Killing both the rendezvous home and a non-home holder simultaneously
    leaves the sole surviving RF=3 backup server able to hydrate its replicated
    `Started` entries, fail both dead servers' samples, and let the SDK retry
    and complete all three seeded samples."""
    alpha_key = cluster.key("alpha")
    prompt = tinker.ModelInput.from_ints([2, 7, 11])
    params = tinker.SamplingParams(max_tokens=8, seed=23)

    async def wait_submitted_and_inflight() -> None:
        deadline = time.monotonic() + 15.0
        while True:
            inflight = int(
                cluster.metrics(cluster.worker_metrics_url).get(
                    'metrl_engine_calls_inflight{kind="sample"}', 0
                )
            )
            admitted = sum(
                int(
                    cluster.metrics(url).get(
                        'metrl_http_requests_total{kind="/api/v1/asample",status="200"}', 0
                    )
                )
                for url in cluster.server_metrics_urls
            )
            if inflight >= 3 and admitted >= 3:
                return
            assert time.monotonic() < deadline, (
                f"expected 3 admitted and inflight samples, "
                f"got admitted={admitted} inflight={inflight}"
            )
            await asyncio.sleep(0.05)

    async def run() -> list[list[int]]:
        client = tinker.ServiceClient(base_url=cluster.url, api_key=alpha_key)
        sampler = await client.create_sampling_client(base_model="mock")
        order = _rank_server_indices(cluster, "alpha", sampler._sampling_session_id)
        home_idx, holder_idx = order[0], order[2]

        tasks = [
            asyncio.create_task(sampler.sample(prompt, 1, params).result_async()) for _ in range(3)
        ]
        await wait_submitted_and_inflight()
        # Kill home and holder together so only the third RF=3 replica survives.
        cluster.servers[home_idx].kill()
        cluster.servers[holder_idx].kill()
        cluster.servers[home_idx].wait()
        cluster.servers[holder_idx].wait()

        results = await asyncio.gather(*tasks)
        return [res.sequences[0].tokens for res in results]

    sequences = asyncio.run(run())
    assert len(sequences) == 3
    assert all(len(seq) == 8 and seq == sequences[0] for seq in sequences)
    worker_metrics = cluster.metrics(cluster.worker_metrics_url)
    completed = sum(
        worker_metrics.get(
            f'metrl_engine_call_duration_seconds_count{{kind="sample",status="{status}"}}', 0
        )
        for status in ("ok", "error")
    )
    assert completed >= 5, (
        f"expected >= 5 worker sample calls (3 initial + 2 kill retries), got {completed}"
    )


@pytest.mark.parametrize("servers", [3])
def test_retrieve_futures_survives_home_pause_and_return_flap(cluster: Cluster) -> None:
    """Pausing the rendezvous home with SIGSTOP while its `servers` row lapses
    lets the backup take over with a higher epoch and distinct owner tag; when
    the original home resumes and renews its row with its stale in-memory queue
    intact, traffic returns to it, it re-epochs above the backup's cursor, and
    cursors stay strictly monotonic across the full A -> B -> A flap."""
    headers = {"x-api-key": cluster.key("alpha")}
    urls = [f"http://{env['METRL_HTTP_ADDR']}" for env in cluster.server_envs]

    def decode(cursor: int) -> tuple[int, int]:
        return cursor >> 48, (cursor >> 16) & 0xFFFFFFFF

    with httpx.Client(timeout=30) as http:
        session = http.post(f"{urls[0]}/api/v1/create_session", headers=headers).json()[
            "session_id"
        ]
        sampler_id = http.post(
            f"{urls[0]}/api/v1/create_sampling_session",
            headers=headers,
            json={"session_id": session, "sampling_session_seq_id": 0, "base_model": "mock"},
        ).json()["sampling_session_id"]
        order = _rank_server_indices(cluster, "alpha", sampler_id)
        home_idx, backup_idx, other_idx = order[0], order[1], order[2]
        home_proc = cluster.servers[home_idx]
        home_peer_addr = cluster.server_envs[home_idx]["METRL_GRPC_ADDR"]
        backup_url, other_url = urls[backup_idx], urls[other_idx]
        target = {
            "type": "sampling_session",
            "sampling_session_id": sampler_id,
            "cloned_sampler_id": 0,
        }
        sample_body = {
            "sampling_session_id": sampler_id,
            "num_samples": 1,
            "prompt": {"chunks": [{"type": "encoded_text", "tokens": [2, 7, 11]}]},
            "sampling_params": {"max_tokens": 4, "seed": 7},
        }

        def fetch_sample(request_id: str) -> list[int]:
            resp = http.post(
                f"{backup_url}/api/v1/retrieve_future",
                headers=headers | {"accept": "application/x-protobuf"},
                json={"request_id": request_id},
            )
            assert resp.status_code == 200, resp.text
            return list(deserialize_sample_response(resp.content).sequences[0].tokens)

        # Phase 1: home A owns the queue and delivers seq=0 (held on C).
        id0 = http.post(
            f"{other_url}/api/v1/asample", headers=headers, json=sample_body | {"seq_id": 0}
        ).json()["request_id"]
        first = (
            http.post(
                f"{backup_url}/api/v1/retrieve_futures",
                headers=headers,
                json={"target": target, "prev_cursor": 0, "timeout": 10},
            )
            .raise_for_status()
            .json()
        )
        assert [c["request_id"] for c in first["completions"]] == [id0]
        c1 = int(first["cursor"])
        epoch1, owner1 = decode(c1)
        assert epoch1 >= 1 and owner1 > 0
        assert len(fetch_sample(id0)) == 4

        # Phase 2: SIGSTOP A and expire its `servers` row so B takes over as home
        # while A keeps its stale in-memory queue (epoch1, owner1).
        paused = False
        try:
            os.kill(home_proc.pid, signal.SIGSTOP)
            paused = True
            cluster.psql("backdate_server", peer_addr=home_peer_addr, age="40")
            wait_for(
                lambda: home_peer_addr not in cluster.psql("servers"),
                "original home row did not expire in Postgres",
                timeout=10,
            )

            id1 = http.post(
                f"{other_url}/api/v1/asample", headers=headers, json=sample_body | {"seq_id": 1}
            ).json()["request_id"]
            # B's CDC observes A's expired row within milliseconds; retry briefly if
            # the first poll raced CDC and timed out trying paused A.
            deadline = time.monotonic() + 20.0
            c2 = c1
            while True:
                poll = http.post(
                    f"{backup_url}/api/v1/retrieve_futures",
                    headers=headers,
                    json={
                        "target": target,
                        "prev_cursor": c1,
                        "timeout": 5,
                        "retrieved_request_ids": [id0],
                    },
                )
                if poll.status_code == 200:
                    body = poll.json()
                    finished_ids = {
                        c["request_id"] for c in body["completions"] if c["state"] == "finished"
                    }
                    if id1 in finished_ids:
                        c2 = int(body["cursor"])
                        break
                assert time.monotonic() < deadline, (
                    f"backup B never took over and delivered {id1}: "
                    f"status={poll.status_code} body={poll.text}"
                )
                time.sleep(0.1)

            epoch2, owner2 = decode(c2)
            assert c2 > c1, f"cursor did not advance on A -> B failover: {c1} -> {c2}"
            assert epoch2 > epoch1, f"epoch did not advance on A -> B: {epoch1} -> {epoch2}"
            assert owner2 != owner1, "expected backup B's owner_tag to differ from home A's"
            assert len(fetch_sample(id1)) == 4
        finally:
            if paused:
                os.kill(home_proc.pid, signal.SIGCONT)

        # Phase 3: A resumes, `peer::stay` renews its `servers` row with the same
        # server_id and tag, and B routes back to A. A must re-epoch its stale
        # in-memory queue past epoch2 and emit strictly monotonic cursors.
        wait_for(
            lambda: home_peer_addr in cluster.psql("servers"),
            "resumed home A never renewed its servers row",
            timeout=25,
        )

        cur_cursor = c2
        acked = [id1]
        seq = 2
        returned_to_a = False
        deadline = time.monotonic() + 20.0
        while time.monotonic() < deadline and not returned_to_a:
            req_id = http.post(
                f"{other_url}/api/v1/asample", headers=headers, json=sample_body | {"seq_id": seq}
            ).json()["request_id"]
            seq += 1
            # Resumed home A still has un-acked `id0` in its stale queue, so its
            # first re-epoched batch may re-deliver `id0` before `req_id` finishes.
            # Drain until `req_id` arrives, checking monotonic cursors on each batch.
            while True:
                body = (
                    http.post(
                        f"{backup_url}/api/v1/retrieve_futures",
                        headers=headers,
                        json={
                            "target": target,
                            "prev_cursor": cur_cursor,
                            "timeout": 10,
                            "retrieved_request_ids": acked,
                        },
                    )
                    .raise_for_status()
                    .json()
                )
                finished_ids = {
                    c["request_id"] for c in body["completions"] if c["state"] == "finished"
                }
                next_cursor = int(body["cursor"])
                if body["completions"]:
                    assert next_cursor > cur_cursor, (
                        f"cursor regressed after A resumed: {cur_cursor} -> {next_cursor}"
                    )
                    epoch_next, owner_next = decode(next_cursor)
                    cur_cursor = next_cursor
                    acked = list(finished_ids)
                    if owner_next == owner1:
                        assert epoch_next > epoch2 > epoch1, (
                            f"expected A to re-epoch past B ({epoch1} -> {epoch2} -> {epoch_next})"
                        )
                        returned_to_a = True
                if req_id in finished_ids:
                    assert len(fetch_sample(req_id)) == 4
                    break
                assert time.monotonic() < deadline, f"missing completion {req_id} in {body}"
                time.sleep(0.05)

        assert returned_to_a, "traffic never returned to resumed home A after row renewal"


@pytest.mark.parametrize("servers", [2])
@pytest.mark.parametrize("mock_fault", ["delay:sample:1:10,delay:sample:2:10"])
def test_retrieve_futures_recovers_when_sampling_worker_is_killed(
    cluster: Cluster, tmp_path: Path
) -> None:
    """SIGKILLing the worker executing in-flight samples breaks the holder's
    gRPC stream, delivers `Failed` through `retrieve_futures`, and lets the
    Tinker SDK retry onto a surviving worker; with zero live workers the
    server records a failed sample and the SDK retries until a replacement
    worker returns on the original address."""
    alpha_key = cluster.key("alpha")
    prompt = tinker.ModelInput.from_ints([2, 7, 11])
    params = tinker.SamplingParams(max_tokens=8, seed=29)

    def server_failed_samples() -> int:
        return sum(
            int(cluster.metrics(url).get('metrl_sample_duration_seconds_count{status="failed"}', 0))
            for url in cluster.server_metrics_urls
        )

    async def wait_inflight(target: int) -> None:
        deadline = time.monotonic() + 15.0
        while True:
            inflight = int(
                cluster.metrics(cluster.worker_metrics_url).get(
                    'metrl_engine_calls_inflight{kind="sample"}', 0
                )
            )
            if inflight >= target:
                return
            assert time.monotonic() < deadline, (
                f"worker sample inflight {inflight} did not reach {target}"
            )
            await asyncio.sleep(0.05)

    worker2_grpc, worker2_system = free_ports(2)
    worker2_addr = f"127.0.0.1:{worker2_grpc}"
    worker2_metrics_url = f"http://127.0.0.1:{worker2_system}/metrics"
    worker2_env = cluster.worker_env | {
        "METRL_GRPC_ADDR": worker2_addr,
        "METRL_SYSTEM_ADDR": f"127.0.0.1:{worker2_system}",
        "METRL_MOCK_FAULT": "",
    }
    worker3_env = cluster.worker_env | {"METRL_MOCK_FAULT": ""}

    with (
        ExitStack() as stack,
        (tmp_path / "worker2.log").open("wb") as log2,
        (tmp_path / "worker3.log").open("wb") as log3,
    ):

        async def run() -> tuple[list[list[int]], list[int], float, float]:
            client = tinker.ServiceClient(base_url=cluster.url, api_key=alpha_key)
            sampler = await client.create_sampling_client(base_model="mock")

            # Phase 1: both samples land on worker1 and block inside `delay:sample`.
            tasks = [
                asyncio.create_task(sampler.sample(prompt, 1, params).result_async())
                for _ in range(2)
            ]
            await wait_inflight(2)

            # Bring up a clean surviving worker2, SIGKILL worker1 mid-flight,
            # and expire worker1's row so retries route to worker2 immediately.
            worker2 = spawn(stack, [WORKER], worker2_env, log2)
            wait_for(
                lambda: worker2_addr in cluster.psql("worker_addrs").splitlines(),
                "second worker never registered",
                timeout=15,
            )
            cluster.worker.kill()
            cluster.worker.wait()
            cluster.psql("backdate_worker", addr=cluster.worker_env["METRL_GRPC_ADDR"], age="40")

            results = await asyncio.gather(*tasks)
            worker2_ok = cluster.metrics(worker2_metrics_url).get(
                'metrl_engine_call_duration_seconds_count{kind="sample",status="ok"}', 0
            )

            # Phase 2: stop worker2 so zero workers are live, submit via SDK,
            # confirm the server records a failed sample, then restart a clean
            # worker on the original address so the SDK finishes automatically.
            worker2.terminate()
            worker2.wait(timeout=10)
            async with httpx.AsyncClient(timeout=5) as http:
                deadline = time.monotonic() + 15.0
                while True:
                    if worker2_addr not in cluster.psql("worker_addrs").splitlines():
                        caps = [
                            await http.get(
                                f"{url}/api/v1/get_server_capabilities",
                                headers={"x-api-key": alpha_key},
                            )
                            for url in cluster.server_urls
                        ]
                        if all(
                            resp.status_code == 200 and not resp.json()["supported_models"]
                            for resp in caps
                        ):
                            break
                    assert time.monotonic() < deadline, (
                        "servers still saw a live worker after worker2 stopped"
                    )
                    await asyncio.sleep(0.05)

                failed_before = server_failed_samples()
                third_task = asyncio.create_task(sampler.sample(prompt, 1, params).result_async())
                deadline = time.monotonic() + 15.0
                while server_failed_samples() <= failed_before:
                    assert time.monotonic() < deadline, "zero-worker sample did not record failure"
                    await asyncio.sleep(0.05)

                spawn(stack, [WORKER], worker3_env, log3)
                worker3_ready_url = cluster.worker_metrics_url.removesuffix("/metrics") + "/ready"
                deadline = time.monotonic() + 15.0
                while True:
                    try:
                        if (await http.get(worker3_ready_url, timeout=2)).status_code == 200:
                            break
                    except httpx.TransportError:
                        pass
                    assert time.monotonic() < deadline, (
                        "replacement worker on original address never became ready"
                    )
                    await asyncio.sleep(0.05)
            third = await third_task
            worker3_ok = cluster.metrics(cluster.worker_metrics_url).get(
                'metrl_engine_call_duration_seconds_count{kind="sample",status="ok"}', 0
            )
            return (
                [res.sequences[0].tokens for res in results],
                third.sequences[0].tokens,
                worker2_ok,
                worker3_ok,
            )

        sequences, third_seq, worker2_ok, worker3_ok = asyncio.run(run())

    assert len(sequences) == 2
    assert all(len(seq) == 8 and seq == sequences[0] for seq in (*sequences, third_seq))
    failed_samples = server_failed_samples()
    assert failed_samples >= 3, (
        f"expected >= 3 failed server samples (2 kills + >=1 zero-worker), got {failed_samples}"
    )
    assert worker2_ok >= 2, (
        f"expected surviving second worker to complete >= 2 retried samples, got {worker2_ok}"
    )
    assert worker3_ok >= 1, (
        f"expected replacement worker on original address to complete >= 1 sample, got {worker3_ok}"
    )


@pytest.mark.parametrize("servers", [3])
@pytest.mark.parametrize("mock_fault", ["delay:sample:1:8"])
def test_retrieve_futures_survives_holder_pause_and_resume(cluster: Cluster) -> None:
    """Pausing a non-home holder with SIGSTOP while its `servers` row lapses
    causes home to fail its in-flight sample and answer 410 on `retrieve_future`;
    when the holder resumes and renews its row with the same tag, its stale held
    sample becomes readable again, late `NotifyTerminal` does not regress home's
    queue, and subsequent samples admitted on the resumed holder succeed."""
    headers = {"x-api-key": cluster.key("alpha")}
    urls = [f"http://{env['METRL_HTTP_ADDR']}" for env in cluster.server_envs]

    with httpx.Client(timeout=30) as http:
        session = (
            http.post(f"{urls[0]}/api/v1/create_session", headers=headers)
            .raise_for_status()
            .json()["session_id"]
        )
        sampler_id = (
            http.post(
                f"{urls[0]}/api/v1/create_sampling_session",
                headers=headers,
                json={"session_id": session, "sampling_session_seq_id": 0, "base_model": "mock"},
            )
            .raise_for_status()
            .json()["sampling_session_id"]
        )
        order = _rank_server_indices(cluster, "alpha", sampler_id)
        home_idx, holder_idx = order[0], order[2]
        home_url, holder_url = urls[home_idx], urls[holder_idx]
        holder_proc = cluster.servers[holder_idx]
        holder_peer_addr = cluster.server_envs[holder_idx]["METRL_GRPC_ADDR"]
        holder_metrics_url = cluster.server_metrics_urls[holder_idx]
        target = {
            "type": "sampling_session",
            "sampling_session_id": sampler_id,
            "cloned_sampler_id": 0,
        }
        sample_body = {
            "sampling_session_id": sampler_id,
            "num_samples": 1,
            "prompt": {"chunks": [{"type": "encoded_text", "tokens": [2, 7, 11]}]},
            "sampling_params": {"max_tokens": 4, "seed": 31},
        }

        # Phase 1: admit seq=0 on non-home holder; `asample` returns after
        # `Started` is replicated to home and backup while the worker sleeps 8s.
        id0 = (
            http.post(
                f"{holder_url}/api/v1/asample", headers=headers, json=sample_body | {"seq_id": 0}
            )
            .raise_for_status()
            .json()["request_id"]
        )
        wait_for(
            lambda: (
                int(
                    cluster.metrics(cluster.worker_metrics_url).get(
                        'metrl_engine_calls_inflight{kind="sample"}', 0
                    )
                )
                >= 1
            ),
            "sample never reached worker before pausing holder",
            timeout=15,
        )

        # SIGSTOP the non-home holder and expire its row so home fails `id0` and
        # answers 410 Gone on `retrieve_future`.
        paused = False
        try:
            os.kill(holder_proc.pid, signal.SIGSTOP)
            paused = True
            cluster.psql("backdate_server", peer_addr=holder_peer_addr, age="40")
            wait_for(
                lambda: holder_peer_addr not in cluster.psql("servers"),
                "paused holder row did not expire in Postgres",
                timeout=10,
            )

            failed = (
                http.post(
                    f"{home_url}/api/v1/retrieve_futures",
                    headers=headers,
                    json={"target": target, "prev_cursor": 0, "timeout": 10},
                )
                .raise_for_status()
                .json()
            )
            assert len(failed["completions"]) == 1, failed
            assert failed["completions"][0]["request_id"] == id0
            assert failed["completions"][0]["state"] == "failed"
            c1 = int(failed["cursor"])
            assert c1 > 0

            gone = http.post(
                f"{home_url}/api/v1/retrieve_future",
                headers=headers | {"accept": "application/x-protobuf"},
                json={"request_id": id0},
            )
            assert gone.status_code == 410, (
                f"expected 410 while holder paused, got {gone.status_code}"
            )
        finally:
            if paused:
                os.kill(holder_proc.pid, signal.SIGCONT)

        # Phase 2: resumed holder finishes `id0`, pushes late `NotifyTerminal`,
        # and renews its `servers` row with the same server_id and tag.
        wait_for(
            lambda: holder_peer_addr in cluster.psql("servers"),
            "resumed holder never renewed its servers row",
            timeout=25,
        )
        wait_for(
            lambda: (
                cluster.metrics(holder_metrics_url).get(
                    'metrl_sample_duration_seconds_count{status="complete"}', 0
                )
                >= 1
            ),
            "resumed holder never completed its in-flight sample",
            timeout=15,
        )

        # Wait briefly for home's CDC view to observe the renewed row, then
        # verify the stale in-memory result is readable again through home.
        deadline = time.monotonic() + 10.0
        while True:
            fetched = http.post(
                f"{home_url}/api/v1/retrieve_future",
                headers=headers | {"accept": "application/x-protobuf"},
                json={"request_id": id0},
            )
            if fetched.status_code == 200:
                assert len(deserialize_sample_response(fetched.content).sequences[0].tokens) == 4
                break
            assert fetched.status_code == 410, fetched.text
            assert time.monotonic() < deadline, "home never routed back to resumed holder"
            time.sleep(0.05)

        # Long-poll briefly so any late `NotifyTerminal` for already-completed
        # `id0` has time to land on home; it must not emit a duplicate
        # completion or regress the cursor.
        quiet = (
            http.post(
                f"{home_url}/api/v1/retrieve_futures",
                headers=headers,
                json={"target": target, "prev_cursor": c1, "timeout": 1},
            )
            .raise_for_status()
            .json()
        )
        assert quiet == {"completions": [], "cursor": c1}

        # A new sample admitted on the resumed holder must complete cleanly and
        # not be false-failed by stale dead-tag state on home.
        id1 = (
            http.post(
                f"{holder_url}/api/v1/asample", headers=headers, json=sample_body | {"seq_id": 1}
            )
            .raise_for_status()
            .json()["request_id"]
        )
        second = (
            http.post(
                f"{home_url}/api/v1/retrieve_futures",
                headers=headers,
                json={
                    "target": target,
                    "prev_cursor": c1,
                    "timeout": 10,
                    "retrieved_request_ids": [id0],
                },
            )
            .raise_for_status()
            .json()
        )
        assert len(second["completions"]) == 1, second
        assert second["completions"][0]["request_id"] == id1
        assert second["completions"][0]["state"] == "finished"
        assert int(second["cursor"]) > c1
        second_payload = http.post(
            f"{home_url}/api/v1/retrieve_future",
            headers=headers | {"accept": "application/x-protobuf"},
            json={"request_id": id1},
        )
        assert second_payload.status_code == 200, second_payload.text
        assert len(deserialize_sample_response(second_payload.content).sequences[0].tokens) == 4


@pytest.mark.parametrize("servers", [3])
@pytest.mark.parametrize("mock_fault", ["delay:sample:1:10"])
def test_retrieve_futures_hydrates_unread_failed_event_when_higher_ranked_server_resumes(
    cluster: Cluster,
) -> None:
    """Reproduces the `SamplingFuturesPauseLiveness` scenario: when the middle-
    ranked server is paused, the top-ranked holder crashes, and the lowest-ranked
    backup converts the dead holder's sample from `in_flight` into an unread
    `Failed` event, resuming the higher-ranked server must still hydrate and
    deliver that unread `Failed` event instead of hanging."""
    headers = {"x-api-key": cluster.key("alpha")}
    urls = [f"http://{env['METRL_HTTP_ADDR']}" for env in cluster.server_envs]

    with httpx.Client(timeout=30) as http:
        session = (
            http.post(f"{urls[0]}/api/v1/create_session", headers=headers)
            .raise_for_status()
            .json()["session_id"]
        )
        sampler_id = (
            http.post(
                f"{urls[0]}/api/v1/create_sampling_session",
                headers=headers,
                json={"session_id": session, "sampling_session_seq_id": 0, "base_model": "mock"},
            )
            .raise_for_status()
            .json()["sampling_session_id"]
        )
        order = _rank_server_indices(cluster, "alpha", sampler_id)
        top_idx, mid_idx, low_idx = order[0], order[1], order[2]
        top_url, mid_url, low_url = urls[top_idx], urls[mid_idx], urls[low_idx]
        mid_proc = cluster.servers[mid_idx]
        mid_peer_addr = cluster.server_envs[mid_idx]["METRL_GRPC_ADDR"]
        target = {
            "type": "sampling_session",
            "sampling_session_id": sampler_id,
            "cloned_sampler_id": 0,
        }
        sample_body = {
            "sampling_session_id": sampler_id,
            "num_samples": 1,
            "prompt": {"chunks": [{"type": "encoded_text", "tokens": [2, 7, 11]}]},
            "sampling_params": {"max_tokens": 4, "seed": 37},
        }

        paused = False
        try:
            # Pause mid-ranked server so `Started` replicates only to low.
            os.kill(mid_proc.pid, signal.SIGSTOP)
            paused = True
            cluster.psql("backdate_server", peer_addr=mid_peer_addr, age="40")
            wait_for(
                lambda: mid_peer_addr not in cluster.psql("servers"),
                "paused mid server row did not expire in Postgres",
                timeout=10,
            )
            # WAL-ordered CDC barrier: ensure both `top` and `low` have applied
            # `mid`'s deletion before `asample` (so `top` never sends `Started`
            # into `mid`'s kernel socket buffer and `low` never forwards to
            # paused `mid`).
            barrier = create_key(cluster.env, "cdc-barrier")
            wait_for(
                lambda: (
                    cluster.capabilities(barrier, top_url).status_code == 200
                    and cluster.capabilities(barrier, low_url).status_code == 200
                ),
                "top and low CDC views never caught up past paused mid expiry",
                timeout=10,
            )

            id0 = (
                http.post(
                    f"{top_url}/api/v1/asample", headers=headers, json=sample_body | {"seq_id": 0}
                )
                .raise_for_status()
                .json()["request_id"]
            )
            wait_for(
                lambda: (
                    int(
                        cluster.metrics(cluster.worker_metrics_url).get(
                            'metrl_engine_calls_inflight{kind="sample"}', 0
                        )
                    )
                    >= 1
                ),
                "sample never reached worker before killing top holder",
                timeout=15,
            )

            # Kill top holder so low is the sole live server, then poll low once
            # so low moves `id0` out of `in_flight` into unread `events` (`Failed`),
            # without ever acknowledging low's cursor back to low.
            cluster.servers[top_idx].kill()
            cluster.servers[top_idx].wait()
            low_batch = (
                http.post(
                    f"{low_url}/api/v1/retrieve_futures",
                    headers=headers,
                    json={"target": target, "prev_cursor": 0, "timeout": 10},
                )
                .raise_for_status()
                .json()
            )
            assert [c["request_id"] for c in low_batch["completions"]] == [id0]
            assert low_batch["completions"][0]["state"] == "failed"
        finally:
            if paused:
                os.kill(mid_proc.pid, signal.SIGCONT)

        # Resume mid-ranked server: it outranks low and becomes the new home,
        # with an empty local queue while low holds `id0` only in unread `events`.
        wait_for(
            lambda: mid_peer_addr in cluster.psql("servers"),
            "resumed mid server never renewed its servers row",
            timeout=25,
        )

        # A client retrying with `prev_cursor=0` (as after losing low's reply)
        # must still receive `Failed(id0)` from new home `mid` once `mid`'s CDC
        # view observes its own renewed row.
        low_owner = (int(low_batch["cursor"]) >> 16) & 0xFFFFFFFF
        deadline = time.monotonic() + 10.0
        while True:
            mid_batch = (
                http.post(
                    f"{mid_url}/api/v1/retrieve_futures",
                    headers=headers,
                    json={"target": target, "prev_cursor": 0, "timeout": 5},
                )
                .raise_for_status()
                .json()
            )
            mid_cursor = int(mid_batch["cursor"])
            mid_owner = (mid_cursor >> 16) & 0xFFFFFFFF
            if mid_owner != low_owner:
                break
            assert time.monotonic() < deadline, (
                "resumed mid server kept forwarding to low instead of serving as home"
            )
            time.sleep(0.05)
        assert len(mid_batch["completions"]) == 1, mid_batch
        assert mid_batch["completions"][0]["request_id"] == id0
        assert mid_batch["completions"][0]["state"] == "failed"

        # Acknowledge `id0` so `DropSamples` clears low's unread event too.
        acked = (
            http.post(
                f"{mid_url}/api/v1/retrieve_futures",
                headers=headers,
                json={
                    "target": target,
                    "prev_cursor": mid_cursor,
                    "timeout": 0,
                    "retrieved_request_ids": [id0],
                },
            )
            .raise_for_status()
            .json()
        )
        assert acked == {"completions": [], "cursor": mid_cursor}

        # Killing `mid` forces `low` to re-epoch above `mid_cursor`; because
        # `DropSamples` cleared `id0` from `low`'s unread events, `low` must
        # not re-deliver `Failed(id0)`.
        mid_proc.kill()
        mid_proc.wait()
        after_drop = (
            http.post(
                f"{low_url}/api/v1/retrieve_futures",
                headers=headers,
                json={"target": target, "prev_cursor": mid_cursor, "timeout": 0},
            )
            .raise_for_status()
            .json()
        )
        assert after_drop["completions"] == [], after_drop
