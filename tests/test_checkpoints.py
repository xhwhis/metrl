import asyncio
import json
import os
import random
import re
import string
import subprocess
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path

import httpx
import numpy as np
import pytest
import tinker
from conftest import (
    SERVER,
    WORKER,
    Cluster,
    finish_upload,
    free_ports,
    put_upload,
    spawn,
    start_upload,
    wait_for,
)
from metrl.worker import TensorData
from tinker.types import external_weights_upload as upload_types
from training import ADAM, create, datum, forward_backward, outcome, result, run, submit


def stored(root: Path) -> set[tuple[str, str, str]]:
    """What a local object store holds: (model, `input` or `output`, seq) for task
    files, (model, `auto`, seq) for auto checkpoints, (model, kind, request) for
    saves, and (upload, `upload`, file) for the files of uploads."""
    held: set[tuple[str, str, str]] = set()
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        match path.relative_to(root).parts:
            case ("cluster",):
                pass
            case ("orgs", _, "tasks", model, seq, _, "input.pb"):
                held.add((model, "input", str(int(seq))))
            case ("orgs", _, "tasks", model, seq, _, _, "output.pb"):
                held.add((model, "output", str(int(seq))))
            case ("orgs", _, "models", model, "checkpoints", "auto", seq, _, _):
                held.add((model, "auto", str(int(seq))))
            case ("orgs", _, "models", model, kind, request, _, _):
                held.add((model, kind, request))
            case ("orgs", _, "uploads", upload, name):
                held.add((upload, "upload", name))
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
                "METRL_SWEEP__GRACE": "600",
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
        expected = run(client, alpha, reference, range(1, 41))
        wait_for(
            lambda: cluster.psql("auto_checkpoints", model=reference) == "40",
            "reference auto checkpoint at seq 40 never recorded",
        )
        expected.extend(run(client, alpha, reference, range(41, 91)))
        wait_for(
            lambda: cluster.psql("auto_checkpoints", model=reference) == "40,80",
            "reference auto checkpoints at seqs 40 and 80 never recorded",
        )
        # Submitted first, so their request ids are known; seq 85 waits for the rest.
        first, last = submit(client, alpha, swept, 1), submit(client, alpha, swept, 85)
        # Auto checkpoints after seqs 40 and 80; sweeps delete the tasks before the
        # newest, so recovery must start from it. The model stops after a
        # forward-backward pass, so a replay needs the inputs after the checkpoint.
        assert run(client, alpha, swept, range(1, 41)) == expected[:40]
        wait_for(
            lambda: cluster.psql("auto_checkpoints", model=swept) == "40",
            "swept auto checkpoint at seq 40 never recorded",
        )
        assert run(client, alpha, swept, range(41, 86)) == expected[40:85]
        wait_for(
            lambda: cluster.psql("auto_checkpoints", model=swept) == "40,80",
            "swept auto checkpoints at seqs 40 and 80 never recorded",
        )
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
        expiring_req = save(3, path="expiring", ttl_seconds=3600)
        finished = client.post("/api/v1/create_session", headers=alpha).json()["session_id"]
        # The model ends with its session before any trainer bound it, so no row
        # keeps the files it was created from once their checkpoint expires and
        # its retired prefix passes the grace period.
        ended = load | {"session_id": finished, "path": f"tinker://{saver}/weights/expiring"}
        response = client.post("/api/v1/load_weights", headers=alpha, json=ended)
        assert response.status_code == 200, response.text
        cluster.psql("expire_checkpoint", model=saver, name="expiring")
        # Unfinished uploads keep their files until their URLs expire.
        uploads = {}
        for name, ttl in (("live", "3600"), ("expired", "-1")):
            uploads[name] = str(uuid.uuid4())
            prefix = f"orgs/alpha/uploads/{uploads[name]}/"
            cluster.psql("insert_upload", id=uploads[name], org="alpha", prefix=prefix, ttl=ttl)
            objects.joinpath(prefix, "adapter_model.safetensors").parent.mkdir(parents=True)
            objects.joinpath(prefix, "adapter_model.safetensors").write_bytes(b"")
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
        cluster.age_objects()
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
            (uploads["live"], "upload", "adapter_model.safetensors"),
        }
        # Expired checkpoints and uploads retire into `retired_prefixes` for
        # `sweep.grace` before their files are dropped.
        wait_for(
            lambda: (
                stored(objects)
                == kept
                | {
                    (saver, "weights", expiring_req),
                    (uploads["expired"], "upload", "adapter_model.safetensors"),
                }
            ),
            (
                "sweeps dropped an expired checkpoint or upload during grace,"
                " or kept an unreferenced object"
            ),
            timeout=60,
        )
        cluster.psql("backdate_retired_prefixes", age="700")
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
    ("local_objects", "server_env"),
    [
        (
            True,
            {
                "METRL_SWEEP__INTERVAL": "1",
                "METRL_SWEEP__RESULT_TTL": "15",
                "METRL_SWEEP__GRACE": "600",
                "FAILPOINTS": "load_weights_delay_ms=return(6000)",
            },
        )
    ],
)
def test_deleted_and_overwritten_checkpoints_keep_files_for_grace_period(
    cluster: Cluster,
) -> None:
    """Deleting or overwriting a checkpoint keeps its old files for
    `sweep.grace` so a load that resolved it just before still finds them
    through sweeps while committing, and sweeps reclaim unreferenced files once
    the grace period passes."""
    alpha = {"x-api-key": cluster.key("alpha")}
    objects = cluster.object_dir
    assert objects is not None, "the cluster keeps objects in a local directory"
    with httpx.Client(base_url=cluster.url, timeout=30) as client:
        session = client.post("/api/v1/create_session", headers=alpha).json()["session_id"]
        reference, saver = create(client, alpha, session, 0), create(client, alpha, session, 1)
        expected = run(client, alpha, reference, range(1, 5))
        assert run(client, alpha, saver, range(1, 3)) == expected[:2]

        def save(seq: int, **fields: object) -> str:
            body = {"model_id": saver, "seq_id": seq} | fields
            response = client.post("/api/v1/save_weights", headers=alpha, json=body)
            assert response.status_code == 200, response.text
            request = response.json()["request_id"]
            outcome(client, alpha, request)
            return request

        raced = save(3, path="raced")
        deleted = save(4, path="deleted")
        overwritten = save(5, path="overwritten")

        # Age every object past the grace period so only Postgres rows keep them.
        hour_ago = cluster.age_objects()

        load_body = {
            "session_id": session,
            "model_seq_id": 2,
            "path": f"tinker://{saver}/weights/raced",
            "optimizer": True,
        }

        def load_raced() -> tuple[float, httpx.Response]:
            started = time.monotonic()
            with httpx.Client(base_url=cluster.url, timeout=30) as loader:
                response = loader.post("/api/v1/load_weights", headers=alpha, json=load_body)
            return time.monotonic() - started, response

        # Delete `deleted` and overwrite `overwritten` before entering the
        # timed `load_weights` pause so only the raced delete and intervening
        # sweep run inside the pause window.
        deleted_url = f"/api/v1/training_runs/{saver}/checkpoints/weights/deleted"
        assert client.delete(deleted_url, headers=alpha).status_code == 204
        replacement = save(6, path="overwritten", overwrite=True)

        with ThreadPoolExecutor(max_workers=1) as pool:
            loading = pool.submit(load_raced)
            # Let load_weights resolve `raced` and pause before creating the model.
            time.sleep(0.5)
            raced_url = f"/api/v1/training_runs/{saver}/checkpoints/weights/raced"
            assert client.delete(raced_url, headers=alpha).status_code == 204
            # Plant an aged unreferenced object after the deletes and overwrite;
            # waiting for a sweep to delete it while `load_weights` is still
            # paused proves an object sweep ran between the delete/overwrite
            # and the model row committing.
            sentinel = str(uuid.uuid4())
            orphan = objects.joinpath(
                "orgs", "alpha", "uploads", sentinel, "adapter_model.safetensors"
            )
            orphan.parent.mkdir(parents=True)
            orphan.write_bytes(b"")
            os.utime(orphan, (hour_ago, hour_ago))
            wait_for(
                lambda: (sentinel, "upload", "adapter_model.safetensors") not in stored(objects),
                "no sweep ran during the grace period",
                timeout=30,
            )
            assert not loading.done(), "load_weights finished before the intervening sweep ran"
            elapsed, load_response = loading.result()

        assert elapsed >= 6.0, f"load_weights_delay_ms failpoint did not fire ({elapsed:.2f}s)"
        assert load_response.status_code == 200, load_response.text
        loaded = load_response.json()["model_id"]

        present = stored(objects)
        for request in (raced, deleted, overwritten, replacement):
            assert (saver, "weights", request) in present, (
                f"sweep deleted checkpoint {request} within the grace period"
            )

        # The model that resolved `raced` before deletion binds and continues
        # training with the exact weights it saved.
        assert run(client, alpha, loaded, range(1, 3)) == expected[2:4], (
            "the loaded model could not bind from a checkpoint deleted mid-load"
        )

        # Once retired_prefixes outlives `sweep.grace`, unreferenced retired
        # files are deleted while the loaded model's source and active
        # replacement stay.
        cluster.psql("backdate_retired_prefixes", age="700")
        wait_for(
            lambda: (
                (saver, "weights", deleted) not in stored(objects)
                and (saver, "weights", overwritten) not in stored(objects)
            ),
            "sweeps kept retired checkpoint files past the grace period",
            timeout=30,
        )
        remaining = stored(objects)
        assert (saver, "weights", raced) in remaining
        assert (saver, "weights", replacement) in remaining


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


@pytest.mark.parametrize("worker_extra_env", [{"METRL_CACHED_ADAPTERS": "2"}])
def test_sampler_evicts_the_least_recently_used_adapter(cluster: Cluster) -> None:
    client = tinker.ServiceClient(base_url=cluster.url, api_key=cluster.key("alpha"))
    prompt = tinker.ModelInput.from_ints([2, 7, 11])
    params = tinker.SamplingParams(max_tokens=8, seed=3)

    def loads() -> float:
        metrics = cluster.metrics(cluster.worker_metrics_url)
        return metrics['metrl_adapter_loads_total{status="ok"}']

    async def run() -> None:
        training = await client.create_lora_training_client(base_model="mock", rank=8, seed=5)
        samplers: dict[str, tinker.SamplingClient] = {}
        for name in "ABC":
            await step(training)
            samplers[name] = await training.save_weights_and_get_sampling_client()
        assert loads() == 0, "a save loaded its adapter on the sampler"
        sampled: dict[str, list[list[int]]] = {name: [] for name in samplers}
        for name in "ABACAB":
            response = await samplers[name].sample(prompt, 1, params)
            sampled[name].append(response.sequences[0].tokens)
        assert loads() == 4, "the sampler did not evict the least recently used adapter"
        assert len({tuple(tokens[0]) for tokens in sampled.values()}) == 3, (
            "each adapter must sample its own weights"
        )
        assert all(tokens == tokens[:1] * len(tokens) for tokens in sampled.values()), (
            "an adapter loaded again sampled other weights"
        )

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
            # The name ends a tinker:// path, and URL paths drop `.` and `..`.
            {"path": "a/b"},
            {"path": ".."},
            # Below the table's check, which would fail the commit forever.
            {"path": "a", "ttl_seconds": 60},
            {"sampling_session_seq_id": 0, "ttl_seconds": 60},
            # Unnamed saves cap ttl_seconds at 24h; inflight saves reject it.
            {"sampling_session_seq_id": 0, "ttl_seconds": 86401},
            {"sampling_session_seq_id": 0, "kind": "inflight", "ttl_seconds": 3600},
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


async def scored(training: tinker.TrainingClient) -> list[float]:
    """The logprobs a forward pass gives under the model's current weights."""
    output = await training.forward([datum([7, 11, 4, 9])], "cross_entropy")
    return output.loss_fn_outputs[0]["logprobs"].tolist()


async def resumed(client: tinker.ServiceClient, seed: int) -> list[float]:
    """Saves a model's state and its weights for sampling, keeps training it,
    and resumes each save in fresh models; returns every state hash."""
    ours = await client.create_lora_training_client(base_model="mock", rank=8, seed=seed)
    await step(ours)
    saved = await ours.save_state("step-1")
    assert saved.path == f"tinker://{ours.model_id}/weights/step-1"
    sampler = await ours.save_weights_for_sampler("step-1")
    after = await step(ours)

    restored = await client.create_training_client_from_state_with_optimizer(saved.path)
    weights_only = await client.create_training_client_from_state(saved.path)
    from_sampler = await client.create_training_client_from_state(sampler.path)
    assert re.fullmatch(r"[0-9a-f-]{36}:train:\d+", restored.model_id), restored.model_id
    assert restored.get_info().lora_rank == 8
    # A model loads the files its path named when it was created, even once a
    # later save replaces them.
    await ours.save_state("step-1", overwrite=True)
    later = await step(ours)
    current = await client.create_training_client_from_state_with_optimizer(saved.path)

    assert await scored(weights_only) == await scored(restored), (
        "a model created without the optimizer must still load the saved weights"
    )
    assert await scored(from_sampler) == await scored(restored), (
        "a model created from a sampler save must load its weights"
    )
    hashes = [after, later]
    hashes += [await step(restored), await step(weights_only), await step(current)]
    hashes.append(await step(from_sampler))
    assert hashes[2] == after, "a model created from a save must train as the original"
    assert hashes[3] != after, "a model created without the optimizer must start a fresh one"
    assert hashes[4] == later, "a model must load the save that holds the name when it is created"
    assert hashes[5] == hashes[3], (
        "a model created from a sampler save must train as one loaded without the optimizer"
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
        # A save's checkpoint takes its request's id, which no upload has.
        finished = post("external_weights_upload_finish", alpha, upload_id=request["request_id"])
        assert finished.status_code == 404, finished.text
        taken = post("save_weights", alpha, model_id=model, seq_id=3, path="ckpt").json()
        failed = outcome(client, alpha, taken["request_id"])
        assert isinstance(failed, dict) and failed["category"] == "user", failed
        # Training and sampler checkpoints are named apart.
        sampler = post("save_weights_for_sampler", alpha, model_id=model, seq_id=4, path="ckpt")
        assert outcome(client, alpha, sampler.json()["request_id"]) == {
            "path": f"tinker://{model}/sampler_weights/ckpt",
            "type": "save_weights_for_sampler",
        }

        # Exports are stored unencrypted, and only external weights download.
        encrypted = {"path": "x", "age_encryption_recipients": ["age1example"]}
        response = post("save_weights_external", alpha, model_id=model, seq_id=5, **encrypted)
        assert response.status_code == 400, response.text
        checkpoints = f"/api/v1/training_runs/{model}/checkpoints"
        urls = client.get(f"{checkpoints}/weights/ckpt/external_weights_urls", headers=alpha)
        assert urls.status_code == 400, urls.text

        # A ttl takes a save's bounds and reaches only the org's own checkpoint
        # of the kind and name.
        def set_ttl(headers: dict[str, str], name: str, ttl: int | None) -> int:
            body = {"ttl_seconds": ttl}
            return client.put(f"{checkpoints}/{name}/ttl", headers=headers, json=body).status_code

        def ttl(kind: str) -> str:
            return cluster.psql("checkpoint_ttl", model=model, kind=kind, name="ckpt")

        assert set_ttl(alpha, "weights/ckpt", 60) == 400
        assert set_ttl(beta, "weights/ckpt", 7200) == 404
        assert set_ttl(alpha, "weights/missing", 7200) == 404
        assert set_ttl(alpha, "weights/ckpt", 7200) == 204
        assert (ttl("training"), ttl("sampler")) == ("7200|t", "|")
        assert set_ttl(alpha, "weights/ckpt", None) == 204
        assert ttl("training") == "|"

        # A load creates the model on the checkpoint's base and rank. Tinker 0.41
        # dropped loads into an existing model, so `model_id` and `seq_id` do not
        # address one.
        by_session = {"session_id": session, "model_seq_id": 3, "path": path, "optimizer": False}
        # Sampler and external weights saves hold no optimizer state.
        for invalid in (
            {"path": f"tinker://{model}/sampler_weights/ckpt", "optimizer": True},
            {"path": f"tinker://{model}/external_weights/ckpt", "optimizer": True},
            {"path": "ckpt"},
            {"optimizer_config": {"type": "dimuon"}},
            {"session_id": None, "model_id": model, "seq_id": 2},
        ):
            body = by_session | invalid
            assert post("load_weights", alpha, **body).status_code == 400, invalid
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
        missing = f"tinker://{model}/weights/missing"
        for changed in ({"optimizer": True}, {"path": missing}, {"base_model": "other"}):
            assert post("load_weights", alpha, **by_session | changed).status_code == 400, changed
        taken = {"session_id": session, "model_seq_id": 3, "base_model": "mock"}
        assert post("create_model", alpha, **taken, lora_config={"rank": 8}).status_code == 400
        new_seq = by_session | {"model_seq_id": 4}
        assert post("load_weights", alpha, **new_seq | {"path": missing}).status_code == 404
        assert post("load_weights", alpha, **new_seq, base_model="other").status_code == 400
        assert post("load_weights", beta, **new_seq).status_code == 404
        theirs = client.post("/api/v1/create_session", headers=beta).json()["session_id"]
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

        # An expired checkpoint reads as deleted, so its ttl cannot revive it.
        cluster.psql("expire_checkpoint", model=model, name="ckpt")
        assert set_ttl(alpha, "weights/ckpt", 7200) == 404


def renamed(file: bytes, old: str, new: str) -> bytes:
    """A safetensors file with `old` replaced by `new` in every tensor name."""
    length = int.from_bytes(file[:8], "little")
    header = json.loads(file[8 : 8 + length])
    header = {name.replace(old, new): info for name, info in header.items()}
    encoded = json.dumps(header).encode()
    return len(encoded).to_bytes(8, "little") + encoded + file[8 + length :]


def mock_adapter(
    rank: int,
    modules: tuple[str, ...] = ("mock_attn", "mock_mlp", "mock_unembed"),
    *,
    dtype: str = "F32",
) -> bytes:
    """A safetensors file of zero tensors laid out as a mock base adapter of
    `rank` for `modules`: `lora_A` of shape (rank, 16) and `lora_B` of shape
    (16, rank) per module."""
    elem_bytes = {"F32": 4, "BF16": 2, "F16": 2}[dtype]
    size = elem_bytes * 16 * rank
    header: dict[str, dict[str, object]] = {}
    offset = 0
    for mod in modules:
        header[f"base_model.model.{mod}.lora_A.weight"] = {
            "dtype": dtype,
            "shape": [rank, 16],
            "data_offsets": [offset, offset + size],
        }
        offset += size
        header[f"base_model.model.{mod}.lora_B.weight"] = {
            "dtype": dtype,
            "shape": [16, rank],
            "data_offsets": [offset, offset + size],
        }
        offset += size
    encoded = json.dumps(header).encode()
    return len(encoded).to_bytes(8, "little") + encoded + bytes(offset)


def test_external_weights_export_download_and_upload(cluster: Cluster, tmp_path: Path) -> None:
    """An export downloads as a PEFT adapter, uploads back, and loads into a
    model that scores as the one it came from; an upload that does not fit the
    base's modules is refused at finish. The CLI downloads a sampler save
    through an export of its own."""
    alpha_key = cluster.key("alpha")
    alpha = tinker.ServiceClient(base_url=cluster.url, api_key=alpha_key)
    rest = tinker.RestClient(base_url=cluster.url, api_key=alpha_key)
    beta = tinker.RestClient(base_url=cluster.url, api_key=cluster.key("beta"))
    headers = {"alpha": {"x-api-key": alpha_key}, "beta": {"x-api-key": cluster.key("beta")}}

    def upload(client: httpx.Client, file: bytes | None, rank: int = 8) -> httpx.Response:
        """Uploads `file`, or nothing for `None`, and returns the finish's
        response."""
        started = start_upload(client, headers["alpha"], rank=rank)
        if file is not None:
            put_upload(started, file, tmp_path)
        theirs = finish_upload(client, headers["beta"], started.upload_id)
        assert theirs.status_code == 404, theirs.text
        finished = finish_upload(client, headers["alpha"], started.upload_id)
        if finished.status_code == 200:
            again = finish_upload(client, headers["alpha"], started.upload_id)
            assert again.json() == finished.json(), (
                "a retried finish must return the same checkpoint"
            )
        return finished

    async def run() -> tuple[str, dict[str, bytes]]:
        with httpx.Client(base_url=cluster.url, timeout=30) as client:
            return await scenario(client)

    async def scenario(client: httpx.Client) -> tuple[str, dict[str, bytes]]:
        ours = await trained(alpha)
        expected = await scored(ours)
        exported = await ours.save_weights_external("export")
        assert exported.path == f"tinker://{ours.model_id}/external_weights/export"
        with pytest.raises(tinker.NotFoundError):
            await beta.get_external_weights_urls(exported.path)
        downloads = await rest.get_external_weights_urls(exported.path)
        # A time without a zone would read as local and miss by hours.
        left = datetime.fromisoformat(str(downloads.expires)).timestamp() - time.time()
        assert 3000 < left <= 3600, downloads.expires
        async with httpx.AsyncClient() as storage:
            files = {
                name: (await storage.get(url)).raise_for_status().content
                for name, url in downloads.urls.items()
            }
        assert set(files) == {"adapter_model.safetensors", "adapter_config.json"}
        config = json.loads(files["adapter_config.json"])
        assert (config["peft_type"], config["r"]) == ("LORA", 8), config

        adapter = files["adapter_model.safetensors"]
        response = (await asyncio.to_thread(upload, client, adapter)).raise_for_status()
        uploaded = upload_types.ExternalWeightsUploadFinishResponse.model_validate(
            response.json()
        ).tinker_path
        # The upload's model holds the checkpoint, and no call created it.
        upload_model = uploaded.removeprefix("tinker://").split("/")[0]
        own = {
            "session_id": upload_model.split(":")[0],
            "model_seq_id": 0,
            "path": uploaded,
            "optimizer": False,
        }
        loaded = await asyncio.to_thread(
            client.post, "/api/v1/load_weights", headers=headers["alpha"], json=own
        )
        assert loaded.status_code == 400, loaded.text
        # The mock scores a load under another lora_alpha differently, as a
        # real engine would, so the finished config must carry Tinker's.
        for path in (exported.path, uploaded):
            loaded = await alpha.create_training_client_from_state(path)
            assert await scored(loaded) == expected, f"{path} must load the weights it holds"
        with pytest.raises(tinker.BadRequestError):
            await alpha.create_training_client_from_state_with_optimizer(exported.path)

        # Homogeneous BF16 adapters upload and load into a trainer cleanly.
        bf16_bytes = mock_adapter(8, dtype="BF16")
        bf16_resp = (await asyncio.to_thread(upload, client, bf16_bytes)).raise_for_status()
        uploaded_bf16 = upload_types.ExternalWeightsUploadFinishResponse.model_validate(
            bf16_resp.json()
        ).tinker_path
        bf16_loaded = await alpha.create_training_client_from_state(uploaded_bf16)
        bf16_scores = await scored(bf16_loaded)
        assert bf16_scores != expected, "BF16 zero adapter must differ from trained adapter"
        bf16_again = await alpha.create_training_client_from_state(uploaded_bf16)
        assert await scored(bf16_again) == bf16_scores, "BF16 load must be deterministic"

        # Mixed F32 + BF16 adapter must be rejected even though every tensor is
        # an allowed dtype individually.
        mixed_header: dict[str, dict[str, object]] = {}
        mixed_offset = 0
        for idx, mod in enumerate(("mock_attn", "mock_mlp", "mock_unembed")):
            dt = "BF16" if idx == 0 else "F32"
            sz = (2 if dt == "BF16" else 4) * 16 * 8
            for suffix, shape in (("lora_A", [8, 16]), ("lora_B", [16, 8])):
                mixed_header[f"base_model.model.{mod}.{suffix}.weight"] = {
                    "dtype": dt,
                    "shape": shape,
                    "data_offsets": [mixed_offset, mixed_offset + sz],
                }
                mixed_offset += sz
        mixed_raw = json.dumps(mixed_header).encode()
        mixed_adapter = len(mixed_raw).to_bytes(8, "little") + mixed_raw + bytes(mixed_offset)

        for invalid, rank in (
            (None, 8),
            # A header length of 0, which the object store cannot read a range of.
            (bytes(8), 8),
            (bytes(8) + adapter[8:], 8),
            (adapter, 4),
            # As large as the base's adapter, but of other modules.
            (renamed(adapter, ".mock_attn.", ".other."), 8),
            (mock_adapter(8, dtype="F16"), 8),
            (mixed_adapter, 8),
        ):
            response = await asyncio.to_thread(upload, client, invalid, rank)
            assert response.status_code == 400, response.text

        sampler = await ours.save_weights_for_sampler("cli")
        return sampler.path, files

    sampler, exported = asyncio.run(run())
    env = os.environ | {"TINKER_BASE_URL": cluster.url, "TINKER_API_KEY": alpha_key}
    command = [str(Path(sys.executable).with_name("tinker")), "checkpoint", "download", sampler]
    downloaded = subprocess.run(
        [*command, "--output", str(tmp_path / "cli")], env=env, capture_output=True, text=True
    )
    assert downloaded.returncode == 0, downloaded.stdout + downloaded.stderr
    # The CLI only warns when it cannot delete its temporary export.
    assert "failed to delete" not in downloaded.stderr, downloaded.stderr
    [directory] = (tmp_path / "cli").iterdir()
    files = {file.name: file.read_bytes() for file in directory.iterdir()}
    assert files == exported, "the CLI must download a sampler save as its export"


def test_storage_limit_fails_saves_until_checkpoints_are_deleted(
    cluster: Cluster, tmp_path: Path
) -> None:
    """All live checkpoints (named and unnamed) count against their org's
    storage limit; at the limit, new saves and uploads fail while overwriting
    an existing training checkpoint of the same model succeeds."""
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
        sessions = {}
        models = {}
        for org, org_headers in headers.items():
            sessions[org] = client.post("/api/v1/create_session", headers=org_headers).json()[
                "session_id"
            ]
            models[org] = create(client, org_headers, sessions[org], 0)
        other_alpha = create(client, headers["alpha"], sessions["alpha"], 1)

        def save(
            org: str,
            seq: int,
            route: str = "save_weights",
            model_id: str | None = None,
            /,
            **fields: object,
        ) -> object:
            body = {"model_id": model_id or models[org], "seq_id": seq} | fields
            response = client.post(f"/api/v1/{route}", headers=headers[org], json=body)
            assert response.status_code == 200, response.text
            return outcome(client, headers[org], response.json()["request_id"])

        assert usage("alpha") == (0, 0)
        save("alpha", 1, path="first")
        count, size = usage("alpha")
        assert (count, size > 0) == (1, True)
        # Started while there is room, and uploaded files of any number and size
        # until it finishes.
        early = start_upload(client, headers["alpha"])
        put_upload(early, mock_adapter(8), tmp_path)
        # Full once the checkpoints hold the limit, so new saves fail (including
        # unnamed and inflight sampler saves).
        limit("alpha", "--max-bytes", str(size))
        for seq, route, fields in (
            (2, "save_weights", {"path": "second"}),
            (3, "save_weights_for_sampler", {"path": "s"}),
            (4, "save_weights_external", {"path": "e"}),
            (5, "save_weights_for_sampler", {"sampling_session_seq_id": 0}),
            (6, "save_weights_for_sampler", {"sampling_session_seq_id": 1, "kind": "inflight"}),
        ):
            failed = save("alpha", seq, route, **fields)
            assert isinstance(failed, dict) and failed["category"] == "user", failed
        with pytest.raises(httpx.HTTPStatusError) as refused:
            start_upload(client, headers["alpha"])
        assert refused.value.response.status_code == 400, refused.value.response.text
        assert finish_upload(client, headers["alpha"], early.upload_id).status_code == 400
        assert usage("alpha") == (1, size)

        # At the limit, overwriting an existing training checkpoint of the same
        # model succeeds, while overwriting without the flag, a missing name, or
        # another model's name still fails.
        assert save("alpha", 7, path="first", overwrite=True) == {
            "path": f"tinker://{models['alpha']}/weights/first",
            "type": "save_weights",
        }
        assert usage("alpha") == (1, size)
        for seq, model_id, fields in (
            (8, models["alpha"], {"path": "first", "overwrite": False}),
            (9, models["alpha"], {"path": "missing", "overwrite": True}),
            (1, other_alpha, {"path": "first", "overwrite": True}),
        ):
            failed = save("alpha", seq, "save_weights", model_id, **fields)
            assert isinstance(failed, dict) and failed["category"] == "user", failed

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

        # An unnamed sampler save counts against the limit and frees its room
        # once it expires, before any sweep runs.
        unnamed = save(
            "alpha", 10, "save_weights_for_sampler", sampling_session_seq_id=2, ttl_seconds=3600
        )
        assert isinstance(unnamed, dict) and "sampling_session_id" in unnamed, unnamed
        unnamed_count, unnamed_size = usage("alpha")
        assert (unnamed_count, unnamed_size > 0) == (1, True)
        limit("alpha", "--max-bytes", str(unnamed_size))
        for seq, route, fields in (
            (11, "save_weights", {"path": "blocked"}),
            # Overwriting a missing name must still count the unnamed row
            # (whose `name` is NULL) against the limit.
            (12, "save_weights", {"path": "blocked", "overwrite": True}),
            (13, "save_weights_for_sampler", {"sampling_session_seq_id": 3}),
        ):
            blocked = save("alpha", seq, route, **fields)
            assert isinstance(blocked, dict) and blocked["category"] == "user", blocked
        cluster.psql("expire_checkpoint_id", id=unnamed["sampling_session_id"])
        assert usage("alpha") == (0, 0)

        # Overwriting a training checkpoint does not exclude a sampler
        # checkpoint of the same name.
        limit("alpha", "--max-bytes", str(size))
        assert save("alpha", 14, "save_weights_for_sampler", path="same-name") == {
            "path": f"tinker://{models['alpha']}/sampler_weights/same-name",
            "type": "save_weights_for_sampler",
        }
        _, sampler_size = usage("alpha")
        limit("alpha", "--max-bytes", str(sampler_size))
        wrong_kind = save("alpha", 15, path="same-name", overwrite=True)
        assert isinstance(wrong_kind, dict) and wrong_kind["category"] == "user", wrong_kind
        rest.delete_checkpoint_from_tinker_path(
            f"tinker://{models['alpha']}/sampler_weights/same-name"
        ).result()
        assert usage("alpha") == (0, 0)
        limit("alpha", "--max-bytes", str(size))

        assert save("alpha", 16, path="second") == {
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
        assert save("alpha", 17, path="second") == {
            "path": f"tinker://{models['alpha']}/weights/second",
            "type": "save_weights",
        }
        # Without --max-bytes the org has no limit.
        limit("alpha")
        save("alpha", 18, path="third")
        assert usage("alpha") == (2, 2 * size)

        # Unfinished external uploads are capped at 16 per org, serialized
        # across concurrent starts, isolated per org, and freed once finished.
        def try_start(org_headers: dict[str, str]) -> httpx.Response:
            return httpx.post(
                f"{cluster.url}/api/v1/external_weights_upload_start",
                headers=org_headers,
                json={"base_model": "mock", "lora_config": {"rank": 8}},
                timeout=30,
            )

        with ThreadPoolExecutor(max_workers=10) as pool:
            uploads = list(pool.map(lambda _: try_start(headers["alpha"]), range(20)))
        started = [response for response in uploads if response.status_code == 200]
        throttled = [response for response in uploads if response.status_code == 429]
        # `early` already holds 1 of alpha's 16 slots, so 15 more succeed.
        assert len(started) == 15 and len(throttled) == 5, (
            f"concurrent upload_start bypassed per-org cap of 16: "
            f"{[response.status_code for response in uploads]}"
        )
        assert all(response.headers["retry-after"] == "1" for response in throttled)
        assert try_start(headers["beta"]).status_code == 200, (
            "another org's upload was blocked by alpha's cap"
        )
        assert finish_upload(client, headers["alpha"], early.upload_id).status_code == 200
        assert try_start(headers["alpha"]).status_code == 200
        assert try_start(headers["alpha"]).status_code == 429
        (metrics_url,) = cluster.server_metrics_urls
        assert (
            cluster.metrics(metrics_url)['metrl_admission_rejected_total{kind="max_uploads"}'] >= 6
        )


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
        load = {"session_id": session, "model_seq_id": 1, "path": f"tinker://{model}/weights/state"}
        loaded = post(owner, "load_weights", **load, optimizer=True).json()
        outcome(owner, alpha, loaded["request_id"])
        rest = f"/api/v1/training_runs/{model}/checkpoints/weights/state"
        assert owner.delete(rest, headers=alpha).status_code == 204
        assert post(lagging, "load_weights", **load, optimizer=True).json() == loaded, (
            "a load's retry missed the model once its checkpoint was deleted"
        )


@pytest.mark.parametrize(
    ("local_objects", "server_env"),
    [
        (
            True,
            {
                "METRL_SWEEP__INTERVAL": "1",
                "METRL_SWEEP__RESULT_TTL": "15",
                "METRL_SWEEP__GRACE": "600",
            },
        )
    ],
)
def test_sweeps_reclaim_ended_models(cluster: Cluster) -> None:
    """Once a model ends and its trainer drops its state, sweeps reclaim its
    auto checkpoints, its expired tasks (even without an auto checkpoint or
    after the last one), their objects, and finally the model row once its
    session, tasks, and checkpoints are gone."""
    alpha = {"x-api-key": cluster.key("alpha")}
    objects = cluster.object_dir
    assert objects is not None, "the cluster keeps objects in a local directory"
    with httpx.Client(base_url=cluster.url, timeout=30) as client:
        s_auto, s_short, s_saved = (
            client.post("/api/v1/create_session", headers=alpha).json()["session_id"]
            for _ in range(3)
        )
        created_auto = client.post(
            "/api/v1/create_model",
            headers=alpha,
            json={
                "session_id": s_auto,
                "model_seq_id": 0,
                "base_model": "mock",
                "lora_config": {"rank": 8, "seed": 5},
            },
        ).json()
        with_auto, auto_req = created_auto["model_id"], created_auto["request_id"]
        short = create(client, alpha, s_short, 0)
        saved = create(client, alpha, s_saved, 0)

        # `with_auto` reaches an auto checkpoint at seq 40 and runs two tasks
        # past it; `short` never reaches one; `saved` keeps a named checkpoint.
        run(client, alpha, with_auto, range(1, 43))
        wait_for(
            lambda: cluster.psql("auto_checkpoints", model=with_auto) == "40",
            "auto checkpoint 40 was not recorded for with_auto",
        )
        run(client, alpha, short, range(1, 4))
        run(client, alpha, saved, range(1, 4))
        saved_req = client.post(
            "/api/v1/save_weights",
            headers=alpha,
            json={"model_id": saved, "seq_id": 4, "path": "keep"},
        ).json()["request_id"]
        outcome(client, alpha, saved_req)

        finish_body = {"reason": {"type": "success"}, "detail": None}
        for sid in (s_auto, s_short, s_saved):
            assert (
                client.post(
                    f"/api/v1/sessions/{sid}/finish", headers=alpha, json=finish_body
                ).status_code
                == 200
            )
        for mid in (with_auto, short, saved):
            wait_for(
                lambda m=mid: cluster.psql("model_worker", model=m) == "",
                f"trainer never released ended model {mid}",
                timeout=15,
            )
        for sid in (s_auto, s_short, s_saved):
            cluster.psql("backdate_session", session=sid)

        cluster.age_objects()

        kept = {(saved, "weights", saved_req)}
        wait_for(
            lambda: stored(objects) == kept,
            "sweeps kept auto checkpoints or task objects of ended models",
            timeout=60,
        )
        assert cluster.psql("auto_checkpoints", model=with_auto) == ""
        for mid in (with_auto, short, saved):
            assert cluster.psql("task_seqs", model=mid) == ""

        def info_status(mid: str) -> int:
            return client.post(
                "/api/v1/get_info", headers=alpha, json={"model_id": mid}
            ).status_code

        wait_for(
            lambda: info_status(with_auto) == 404 and info_status(short) == 404,
            "sweeps never deleted ended models without checkpoints",
            timeout=30,
        )
        # The deleted model's creation future answers 400 (expired), not 404.
        assert result(client, alpha, auto_req).status_code == 400
        # The model that still owns a named checkpoint stays until it is deleted.
        assert info_status(saved) == 200
        assert (
            client.delete(
                f"/api/v1/training_runs/{saved}/checkpoints/weights/keep", headers=alpha
            ).status_code
            == 204
        )
        # The ended model row goes once its checkpoint is deleted; its files
        # stay for `sweep.grace` in `retired_prefixes` before sweeps drop them.
        wait_for(
            lambda: info_status(saved) == 404,
            "sweeps kept an ended model after its checkpoint was deleted",
            timeout=30,
        )
        assert stored(objects) == kept
        cluster.psql("backdate_retired_prefixes", age="700")
        wait_for(
            lambda: stored(objects) == set(),
            "sweeps kept a deleted checkpoint's files past the grace period",
            timeout=30,
        )


@pytest.mark.parametrize("local_objects", [True])
@pytest.mark.parametrize(
    "worker_extra_env",
    [
        {
            "FAILPOINTS": (
                "worker_upload_fresh_ms=return(2000);worker_unavailable_output=2*off->4*return->off"
            )
        }
    ],
)
def test_stale_multifile_save_rewrites_swept_first_file(cluster: Cluster) -> None:
    """When a multi-file save's first file lands, retries on the second file cross
    the upload freshness window, and a sweep removes the aged first file in between,
    the worker restarts from the first file so the committed checkpoint is complete
    and loads cleanly."""
    alpha = {"x-api-key": cluster.key("alpha")}
    objects = cluster.object_dir
    assert objects is not None, "the cluster keeps objects in a local directory"
    with httpx.Client(base_url=cluster.url, timeout=30) as client:
        session = client.post("/api/v1/create_session", headers=alpha).json()["session_id"]
        model = create(client, alpha, session, 0)
        # Put #1 (forward_backward seq 1) consumes the first `off`; seq 2 is optim_step.
        run(client, alpha, model, range(1, 3))

        started = time.monotonic()
        save_resp = client.post(
            "/api/v1/save_weights",
            headers=alpha,
            json={"model_id": model, "seq_id": 3, "path": "stale-retry"},
        )
        assert save_resp.status_code == 200, save_resp.text
        save_req = save_resp.json()["request_id"]

        prefix_dir = objects.joinpath("orgs", "alpha", "models", model, "weights", save_req, "g1")
        weights_file = prefix_dir / "weights.safetensors"
        manifest_file = prefix_dir / "manifest.json"
        # Put #2 (weights.safetensors) consumes the second `off`, then optimizer.safetensors
        # fails transiently across the 2s freshness window. Delete weights.safetensors while
        # retries are in flight, standing for a sweep past sweep.grace.
        wait_for(
            weights_file.exists,
            "first checkpoint file never landed before retry failure",
            timeout=15,
        )
        assert not manifest_file.exists(), (
            "manifest landed before worker_unavailable_output blocked optimizer.safetensors"
        )
        weights_file.unlink()
        assert not weights_file.exists()

        saved = outcome(client, alpha, save_req, timeout=30)
        assert saved == {"path": f"tinker://{model}/weights/stale-retry", "type": "save_weights"}
        assert time.monotonic() - started >= 3.0, (
            "worker_unavailable_output did not stall retries across the freshness window"
        )
        for filename in ("weights.safetensors", "optimizer.safetensors", "manifest.json"):
            assert (prefix_dir / filename).is_file(), (
                f"committed checkpoint missed {filename} after mid-upload deletion"
            )

        # Loading the checkpoint and stepping proves the rewritten files are valid
        # and match continuing directly on `model`.
        loaded_resp = client.post(
            "/api/v1/load_weights",
            headers=alpha,
            json={
                "session_id": session,
                "model_seq_id": 1,
                "path": f"tinker://{model}/weights/stale-retry",
                "optimizer": True,
            },
        )
        assert loaded_resp.status_code == 200, loaded_resp.text
        restored = loaded_resp.json()["model_id"]
        assert outcome(client, alpha, loaded_resp.json()["request_id"]) == {
            "model_id": restored,
            "path": f"tinker://{model}/weights/stale-retry",
            "type": "load_weights",
        }
        # Same forward_backward + optim_step on both models (explicitly, because
        # `save_weights` took odd seq 3 so `model`'s next step starts on even seq 4).
        m_fb = client.post(
            "/api/v1/forward_backward", headers=alpha, content=forward_backward(model, 4)
        ).json()["request_id"]
        m_step = client.post(
            "/api/v1/optim_step",
            headers=alpha,
            json={"model_id": model, "seq_id": 5, "adam_params": ADAM.model_dump()},
        ).json()["request_id"]
        r_fb = client.post(
            "/api/v1/forward_backward", headers=alpha, content=forward_backward(restored, 1)
        ).json()["request_id"]
        r_step = client.post(
            "/api/v1/optim_step",
            headers=alpha,
            json={"model_id": restored, "seq_id": 2, "adam_params": ADAM.model_dump()},
        ).json()["request_id"]
        assert outcome(client, alpha, r_fb) == outcome(client, alpha, m_fb)
        assert outcome(client, alpha, r_step) == outcome(client, alpha, m_step)


def test_lora_layer_selection_roundtrip(cluster: Cluster, tmp_path: Path) -> None:
    """`train_mlp`, `train_attn`, and `train_unembed` select the adapted LoRA
    modules across training, checkpoints, `weights_info`, sampling, state
    resumption, and external weight export/upload."""
    key = cluster.key("alpha")
    headers = {"x-api-key": key}
    client = tinker.ServiceClient(base_url=cluster.url, api_key=key)
    rest = tinker.RestClient(base_url=cluster.url, api_key=key)

    async def run() -> None:
        full = await client.create_lora_training_client(base_model="mock", rank=4, seed=9)
        attn = await client.create_lora_training_client(
            base_model="mock",
            rank=4,
            seed=9,
            train_attn=True,
            train_mlp=False,
            train_unembed=False,
        )
        mlp = await client.create_lora_training_client(
            base_model="mock",
            rank=4,
            seed=9,
            train_attn=False,
            train_mlp=True,
            train_unembed=False,
        )
        for model in (full, attn, mlp):
            await model.forward_backward([datum([7, 11, 4, 9])], "cross_entropy")
            await model.optim_step(ADAM)
        full_lp, attn_lp, mlp_lp = await scored(full), await scored(attn), await scored(mlp)
        assert len({tuple(full_lp), tuple(attn_lp), tuple(mlp_lp)}) == 3

        state_ckpt = await attn.save_state("attn-state")
        sampler_ckpt = await attn.save_weights_for_sampler("attn-sampler")
        external_ckpt = await attn.save_weights_external("attn-ext")

        for path in (state_ckpt.path, sampler_ckpt.path, external_ckpt.path):
            info = await rest.get_weights_info_by_tinker_path(path)
            assert (info.lora_rank, info.train_attn, info.train_mlp, info.train_unembed) == (
                4,
                True,
                False,
                False,
            )

        # On-policy sampling from the partial-layer adapter matches trainer logprobs.
        sampler = await client.create_sampling_client(model_path=sampler_ckpt.path)
        prompt_lps = await sampler.compute_logprobs(tinker.ModelInput.from_ints([2, 7, 11, 4, 9]))
        assert prompt_lps[1:] == pytest.approx(attn_lp, abs=1e-5)

        # Resuming from state preserves layers and matches subsequent training.
        resumed = await client.create_training_client_from_state_with_optimizer(state_ckpt.path)
        assert await scored(resumed) == attn_lp
        for m in (attn, resumed):
            await m.forward_backward([datum([3, 5, 1, 2])], "cross_entropy")
            await m.optim_step(ADAM)
        assert await scored(resumed) == await scored(attn)

        # External export holds only `mock_attn` tensors and target_modules.
        urls = (await rest.get_external_weights_urls(external_ckpt.path)).urls
        async with httpx.AsyncClient() as storage:
            files = {
                name: (await storage.get(url)).raise_for_status().content
                for name, url in urls.items()
            }
        config = json.loads(files["adapter_config.json"])
        assert config["target_modules"] == ["mock_attn"], config
        adapter_bytes = files["adapter_model.safetensors"]
        header_len = int.from_bytes(adapter_bytes[:8], "little")
        header = json.loads(adapter_bytes[8 : 8 + header_len])
        assert {k for k in header if k != "__metadata__"} == {
            "base_model.model.mock_attn.lora_A.weight",
            "base_model.model.mock_attn.lora_B.weight",
        }

        def check_uploads() -> str:
            with httpx.Client(base_url=cluster.url, timeout=30) as api:
                # All-false layer config is refused at upload start.
                bad_start = api.post(
                    "/api/v1/external_weights_upload_start",
                    headers=headers,
                    json={
                        "base_model": "mock",
                        "lora_config": {
                            "rank": 4,
                            "train_mlp": False,
                            "train_attn": False,
                            "train_unembed": False,
                        },
                    },
                )
                assert bad_start.status_code == 400, bad_start.text

                # Partial adapter uploaded under full LoraConfig is refused at finish.
                mismatch = start_upload(api, headers, rank=4)
                put_upload(mismatch, adapter_bytes, tmp_path)
                assert finish_upload(api, headers, mismatch.upload_id).status_code == 400

                # Full adapter uploaded under partial LoraConfig is refused at finish.
                mismatch_rev = start_upload(
                    api, headers, rank=4, train_attn=True, train_mlp=False, train_unembed=False
                )
                put_upload(mismatch_rev, mock_adapter(4), tmp_path)
                assert finish_upload(api, headers, mismatch_rev.upload_id).status_code == 400

                # Matching partial upload succeeds and preserves layer flags.
                matched = start_upload(
                    api, headers, rank=4, train_attn=True, train_mlp=False, train_unembed=False
                )
                put_upload(matched, adapter_bytes, tmp_path)
                finished = finish_upload(api, headers, matched.upload_id).raise_for_status()
                return str(finished.json()["tinker_path"])

        uploaded_path = await asyncio.to_thread(check_uploads)
        uploaded_info = await rest.get_weights_info_by_tinker_path(uploaded_path)
        assert (
            uploaded_info.lora_rank,
            uploaded_info.train_attn,
            uploaded_info.train_mlp,
            uploaded_info.train_unembed,
        ) == (4, True, False, False)
        loaded_upload = await client.create_training_client_from_state(uploaded_path)
        assert await scored(loaded_upload) == attn_lp

    asyncio.run(run())


@pytest.mark.parametrize("servers", [2])
@pytest.mark.parametrize("server_env", [{"FAILPOINTS": "upload_stage_delay_ms=return(800)"}])
def test_concurrent_finish_upload_across_servers_keeps_winner_intact(
    cluster: Cluster, tmp_path: Path
) -> None:
    """Two concurrent `finish_upload` calls across 2 servers stage separate
    private prefixes while delayed; the loser discards only its unused prefix
    without touching the winner's committed files, both return the same
    `tinker_path`, and the resulting checkpoint loads identically."""
    alpha_key = cluster.key("alpha")
    headers = {"x-api-key": alpha_key}

    async def flow() -> None:
        client = tinker.ServiceClient(base_url=cluster.url, api_key=alpha_key)
        rest = tinker.RestClient(base_url=cluster.url, api_key=alpha_key)
        ours = await trained(client)
        expected = await scored(ours)
        exported = await ours.save_weights_external("src-race")
        urls = (await rest.get_external_weights_urls(exported.path)).urls
        async with httpx.AsyncClient() as storage:
            resp = await storage.get(urls["adapter_model.safetensors"])
            adapter = resp.raise_for_status().content

        def run_race() -> str:
            with httpx.Client(base_url=cluster.url, timeout=30) as api:
                started = start_upload(api, headers, rank=8)
                put_upload(started, adapter, tmp_path)

            barrier = threading.Barrier(2)

            def finish_on(server_url: str) -> tuple[int, str, float]:
                with httpx.Client(base_url=server_url, timeout=30) as api:
                    barrier.wait()
                    t0 = time.monotonic()
                    resp = finish_upload(api, headers, started.upload_id)
                    elapsed = time.monotonic() - t0
                    body = str(resp.json()["tinker_path"]) if resp.status_code == 200 else resp.text
                    return resp.status_code, body, elapsed

            with ThreadPoolExecutor(max_workers=2) as pool:
                results = list(pool.map(finish_on, cluster.server_urls))

            assert all(code == 200 for code, _, _ in results), results
            # Proves `upload_stage_delay_ms=800` fired on both servers so both
            # staged concurrently instead of the second hitting `upload_finished`.
            assert all(elapsed >= 0.7 for _, _, elapsed in results), (
                f"upload_stage_delay_ms failpoint did not fire on both servers: {results}"
            )
            paths = {path for _, path, _ in results}
            assert len(paths) == 1, f"concurrent finish_upload returned different paths: {paths}"
            return next(iter(paths))

        uploaded_path = await asyncio.to_thread(run_race)
        loaded = await client.create_training_client_from_state(uploaded_path)
        assert await scored(loaded) == expected

    asyncio.run(flow())


@pytest.mark.parametrize(
    "server_env",
    [
        {
            "FAILPOINTS": (
                "upload_fresh_ms=1*return(1000)->off;upload_stage_delay_ms=1*return(1300)->off"
            )
        }
    ],
)
def test_finish_upload_aborts_when_staging_outlasts_freshness_window(
    cluster: Cluster, tmp_path: Path
) -> None:
    """When staging outlasts `UPLOAD_FRESH`, `finish_upload` discards the aged
    staged prefix and fails with 503 instead of committing a checkpoint near
    `sweep.grace`; a subsequent clean retry succeeds and loads faithfully."""
    alpha_key = cluster.key("alpha")
    headers = {"x-api-key": alpha_key}

    async def flow() -> None:
        client = tinker.ServiceClient(base_url=cluster.url, api_key=alpha_key)
        rest = tinker.RestClient(base_url=cluster.url, api_key=alpha_key)
        ours = await trained(client)
        expected = await scored(ours)
        exported = await ours.save_weights_external("src-fresh")
        urls = (await rest.get_external_weights_urls(exported.path)).urls
        async with httpx.AsyncClient() as storage:
            resp = await storage.get(urls["adapter_model.safetensors"])
            adapter = resp.raise_for_status().content

        def run_cutoff() -> str:
            with httpx.Client(base_url=cluster.url, timeout=30) as api:
                started = start_upload(api, headers, rank=8)
                put_upload(started, adapter, tmp_path)

                t0 = time.monotonic()
                stale = finish_upload(api, headers, started.upload_id)
                stale_elapsed = time.monotonic() - t0
                assert stale.status_code == 503, (
                    f"expected 503 freshness cutoff, got {stale.status_code}: {stale.text}"
                )
                assert "freshness" in stale.text.lower(), stale.text
                assert stale_elapsed >= 1.2, (
                    f"upload_stage_delay_ms failpoint did not delay staging: {stale_elapsed:.2f}s"
                )

                # Second attempt has delay turned off; upload row and source file remain
                # intact so the clean retry commits cleanly.
                retry = finish_upload(api, headers, started.upload_id)
                assert retry.status_code == 200, retry.text
                return str(retry.json()["tinker_path"])

        uploaded_path = await asyncio.to_thread(run_cutoff)
        loaded = await client.create_training_client_from_state(uploaded_path)
        assert await scored(loaded) == expected

    asyncio.run(flow())


def test_tensor_data_buffer_ffi_roundtrip_and_errors() -> None:
    """`TensorData.from_buffer` and `copy_into` round-trip F32/BF16/I64,
    empty, and scalar tensors cleanly, reject invalid buffers, and release
    every `Py_buffer` export on both success and failure paths."""
    f32 = np.array([[1.25, -2.5], [0.0, 42.0]], dtype=np.float32)
    t_f32 = TensorData.from_buffer(memoryview(f32), "float32", list(f32.shape))
    assert t_f32.dtype == "float32", "float32 dtype must round-trip"
    assert t_f32.shape == [2, 2], "float32 shape must round-trip"
    out_f32 = np.zeros_like(f32)
    t_f32.copy_into(memoryview(out_f32))
    assert np.array_equal(out_f32, f32), "float32 bytes must copy identically"

    # Mutating the source after `from_buffer` must not affect the owned copy.
    f32[0, 0] = -999.0
    assert np.frombuffer(t_f32.view(), dtype=np.float32).reshape(2, 2)[0, 0] == 1.25, (
        "from_buffer must own an independent byte copy"
    )

    bf16 = np.array([[0x3F80, 0xC020], [0x0000, 0x4228]], dtype=np.uint16)
    t_bf16 = TensorData.from_buffer(memoryview(bf16), "bfloat16", list(bf16.shape))
    assert t_bf16.dtype == "bfloat16", "bfloat16 dtype must round-trip"
    out_bf16 = np.zeros_like(bf16)
    t_bf16.copy_into(memoryview(out_bf16))
    assert np.array_equal(out_bf16, bf16), "bfloat16 raw uint16 bits must copy identically"

    i64 = np.array([-7, 0, 1234567890123], dtype=np.int64)
    t_i64 = TensorData.from_buffer(memoryview(i64), "int64", list(i64.shape))
    assert t_i64.dtype == "int64", "int64 dtype must round-trip"
    out_i64 = np.zeros_like(i64)
    t_i64.copy_into(memoryview(out_i64))
    assert np.array_equal(out_i64, i64), "int64 bytes must copy identically"

    empty = np.empty((0, 4), dtype=np.float32)
    t_empty = TensorData.from_buffer(memoryview(empty), "float32", [0, 4])
    assert t_empty.shape == [0, 4], "empty tensor shape must round-trip"
    out_empty = np.empty((0, 4), dtype=np.float32)
    t_empty.copy_into(memoryview(out_empty))
    assert bytes(t_empty.view()) == b"", "empty tensor must hold zero bytes"

    scalar = np.array(3.5, dtype=np.float32)
    t_scalar = TensorData.from_buffer(memoryview(scalar), "float32", [])
    assert t_scalar.shape == [], "0-D scalar shape must round-trip"
    out_scalar = np.array(0.0, dtype=np.float32)
    t_scalar.copy_into(memoryview(out_scalar))
    assert float(out_scalar) == 3.5, "0-D scalar bytes must copy identically"

    src = bytearray(16)
    view = memoryview(src)
    tensor = TensorData.from_buffer(view, "float32", [4])
    tensor.copy_into(view)
    view.release()
    src.extend(b"\x00" * 4)

    with pytest.raises(ValueError, match="released"):
        TensorData.from_buffer(view, "float32", [4])
    with pytest.raises(ValueError, match="released"):
        tensor.copy_into(view)

    mat = np.arange(16, dtype=np.float32).reshape(4, 4)
    for bad in (mat[:, ::2], np.asfortranarray(mat)):
        with pytest.raises(BufferError):
            TensorData.from_buffer(memoryview(bad), "float32", list(bad.shape))
        sized = TensorData.from_buffer(
            memoryview(np.ascontiguousarray(bad)), "float32", list(bad.shape)
        )
        with pytest.raises(BufferError):
            sized.copy_into(memoryview(bad))

    with pytest.raises(BufferError):
        tensor.copy_into(memoryview(bytes(16)))

    buf = bytearray(16)
    buf_view = memoryview(buf)
    with pytest.raises(ValueError, match="do not fill"):
        TensorData.from_buffer(buf_view, "float32", [5])
    with pytest.raises(ValueError, match="unsupported dtype"):
        TensorData.from_buffer(buf_view, "float16", [8])
    with pytest.raises(ValueError, match="do not fill"):
        TensorData.from_buffer(buf_view, "float32", [sys.maxsize, 4])
    with pytest.raises(ValueError, match="destination buffer"):
        TensorData.from_buffer(memoryview(bytes(8)), "float32", [2]).copy_into(buf_view)
    buf_view.release()
    buf.extend(b"\x01")
    assert len(buf) == 17, "buffer export must be released after every error path"
