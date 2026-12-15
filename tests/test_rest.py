from __future__ import annotations

import asyncio
import subprocess
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING

import httpx
import pytest
import tinker
import zstandard as zstd
from conftest import SERVER, wait_for
from tinker import types
from training import ADAM, create, datum, forward_backward, outcome, run

if TYPE_CHECKING:
    from pathlib import Path

    from conftest import Cluster


def _search_checkpoints(
    http: httpx.Client,
    headers: dict[str, str],
    request: types.CheckpointSearchRequest,
) -> types.CheckpointSearchResponse:
    """Posts a checkpoint search as the SDK's experimental method does, with its
    wire types."""
    body = request.model_dump(mode="json", exclude_none=True)
    response = http.post("/api/v1/checkpoints/search", headers=headers, json=body)
    return types.CheckpointSearchResponse.model_validate(response.raise_for_status().json())


def _search_sessions(
    http: httpx.Client,
    headers: dict[str, str],
    request: types.SessionSearchRequest,
) -> types.SessionSearchResponse:
    """Posts a session search as the SDK's experimental method does, with its
    wire types."""
    body = request.model_dump(mode="json", exclude_none=True)
    response = http.post("/api/v1/sessions/search", headers=headers, json=body)
    return types.SessionSearchResponse.model_validate(response.raise_for_status().json())


def _wait_all_checkpoint_pages(
    http: httpx.Client,
    headers: dict[str, str],
    request: types.CheckpointSearchRequest,
) -> list[types.Checkpoint]:
    found: list[types.Checkpoint] = []
    seen_paths: set[str] = set()
    page = _search_checkpoints(http, headers, request)
    while True:
        for checkpoint in page.checkpoints:
            assert checkpoint.tinker_path not in seen_paths, (
                f"duplicate checkpoint {checkpoint.tinker_path} across keyset pages"
            )
            seen_paths.add(checkpoint.tinker_path)
            found.append(checkpoint)
        if page.next_cursor is None:
            return found
        request = request.model_copy(update={"cursor": page.next_cursor})
        page = _search_checkpoints(http, headers, request)


def _wait_all_session_pages(
    http: httpx.Client,
    headers: dict[str, str],
    request: types.SessionSearchRequest,
) -> list[types.SessionSummary]:
    found: list[types.SessionSummary] = []
    seen_ids: set[str] = set()
    page = _search_sessions(http, headers, request)
    while True:
        for session in page.sessions:
            assert session.session_id not in seen_ids, (
                f"duplicate session {session.session_id} across keyset pages"
            )
            seen_ids.add(session.session_id)
            found.append(session)
        if page.next_cursor is None:
            return found
        request = request.model_copy(update={"cursor": page.next_cursor})
        page = _search_sessions(http, headers, request)


@pytest.mark.parametrize("servers", [2])
def test_rest_queries_metadata_and_isolation(cluster: Cluster) -> None:
    alpha_key = cluster.key("alpha")
    beta_key = cluster.key("beta")
    alpha_headers = {"x-api-key": alpha_key}
    beta_headers = {"x-api-key": beta_key}

    alpha_svc_1 = tinker.ServiceClient(
        base_url=cluster.url,
        api_key=alpha_key,
        display_name="Nightly Math run_100%",
        user_metadata={"env": "math", "tier": "nightly"},
    )
    alpha_model_0 = alpha_svc_1.create_lora_training_client(
        base_model="mock",
        rank=8,
        seed=5,
        user_metadata={"stage": "sft"},
    ).result()
    model_0_id = alpha_model_0.get_info().model_id
    session_1_id = model_0_id.split(":train:")[0]

    # Forward-backward runs over zstd-compressed protobuf through the real SDK.
    fb_out = alpha_model_0.forward_backward([datum([7, 11, 4, 9])], "cross_entropy").result()
    assert "loss:sum" in fb_out.metrics
    alpha_model_0.optim_step(ADAM).result()

    step1 = alpha_model_0.save_state(
        "step-1", ttl_seconds=7200, user_metadata={"step": "1", "split": "train"}
    ).result()
    sample1 = alpha_model_0.save_weights_for_sampler(
        "sample-1", ttl_seconds=7200, user_metadata={"step": "1"}
    ).result()
    unnamed_sampler = alpha_model_0.save_weights_and_get_sampling_client().result()
    assert unnamed_sampler.get_base_model() == "mock"
    ext1 = alpha_model_0.save_weights_external("ext-1", ttl_seconds=7200).result()
    step2 = alpha_model_0.save_state("step-2", user_metadata={"step": "2"}).result()
    # Overwriting step-1 refreshes its metadata and pushes it ahead of step-2.
    step1_overwritten = alpha_model_0.save_state(
        "step-1", overwrite=True, user_metadata={"step": "1b"}
    ).result()
    assert step1_overwritten.path == step1.path

    explicit_sampler = alpha_svc_1.create_sampling_client(base_model="mock").result()
    assert explicit_sampler.get_base_model() == "mock"

    alpha_model_1 = alpha_svc_1.create_training_client_from_state(
        step2.path, user_metadata={"stage": "rl"}
    ).result()
    model_1_id = alpha_model_1.get_info().model_id

    # Finish session 1 with reason/detail; a second finish must not overwrite it.
    alpha_svc_1.close("success", detail="all done").result()
    with httpx.Client(base_url=cluster.url, timeout=30) as http:
        second_finish = http.post(
            f"/api/v1/sessions/{session_1_id}/finish",
            headers=alpha_headers,
            json={"reason": {"type": "errored"}, "detail": "late error"},
        )
        assert second_finish.status_code == 200, second_finish.text

    # Session 2 stays active; beta creates an identically named session/model/checkpoint
    # to verify strict org isolation across every listing and search route.
    alpha_svc_2 = tinker.ServiceClient(
        base_url=cluster.url,
        api_key=alpha_key,
        display_name="Daily Eval",
        user_metadata={"env": "eval"},
    )
    # Trigger session creation on alpha_svc_2.
    alpha_s2_sampler = alpha_svc_2.create_sampling_client(base_model="mock").result()
    assert alpha_s2_sampler.get_base_model() == "mock"

    # Create a third alpha session and backdate it without finish_reason so its
    # status reads as None (neither active nor client-finished).
    with httpx.Client(base_url=cluster.url, timeout=30) as http:
        expired_session_id = http.post(
            "/api/v1/create_session",
            headers=alpha_headers,
            json={"display_name": "Expired Orphan", "user_metadata": {"env": "stale"}},
        ).json()["session_id"]
    cluster.psql("backdate_session", session=expired_session_id)

    beta_svc = tinker.ServiceClient(
        base_url=cluster.url,
        api_key=beta_key,
        display_name="Nightly Math run_100%",
        user_metadata={"env": "math", "tier": "nightly"},
    )
    beta_model = beta_svc.create_lora_training_client(
        base_model="mock",
        rank=8,
        seed=5,
        user_metadata={"stage": "sft"},
    ).result()
    beta_model_id = beta_model.get_info().model_id
    beta_session_id = beta_model_id.split(":train:")[0]
    beta_ckpt = beta_model.save_state("step-1", user_metadata={"step": "1b"}).result()

    try:
        alpha_rest = tinker.RestClient(base_url=cluster.url, api_key=alpha_key)
        beta_rest = tinker.RestClient(base_url=cluster.url, api_key=beta_key)
        with httpx.Client(base_url=cluster.url, timeout=30) as http:
            # 1. GET /training_runs/{model_id} and by tinker path.
            run_0 = alpha_rest.get_training_run(model_0_id).result()
            assert run_0.training_run_id == model_0_id
            assert run_0.base_model == "mock"
            assert run_0.model_owner == "alpha"
            assert run_0.is_lora is True
            assert run_0.corrupted is False
            assert run_0.lora_rank == 8
            assert run_0.user_metadata == {"stage": "sft"}
            assert run_0.last_checkpoint is not None
            assert run_0.last_checkpoint.tinker_path == step1.path
            assert run_0.last_checkpoint.checkpoint_id == "weights/step-1"
            assert run_0.last_checkpoint.user_metadata == {"step": "1b"}
            assert run_0.last_sampler_checkpoint is not None
            assert run_0.last_sampler_checkpoint.tinker_path == sample1.path
            assert run_0.last_sampler_checkpoint.checkpoint_id == "sampler_weights/sample-1"

            run_by_path = alpha_rest.get_training_run_by_tinker_path(step2.path).result()
            assert run_by_path.training_run_id == model_0_id

            with pytest.raises(tinker.NotFoundError):
                beta_rest.get_training_run(model_0_id).result()

            # 2. GET /training_runs with pagination and past-end offset preserving total_count.
            runs_p0 = alpha_rest.list_training_runs(limit=1, offset=0).result()
            runs_p1 = alpha_rest.list_training_runs(limit=1, offset=1).result()
            runs_past = alpha_rest.list_training_runs(limit=10, offset=99).result()
            assert runs_p0.cursor.total_count == 2
            assert runs_p1.cursor.total_count == 2
            assert runs_past.cursor.total_count == 2
            assert runs_past.training_runs == []
            assert [r.training_run_id for r in runs_p0.training_runs + runs_p1.training_runs] == [
                model_1_id,
                model_0_id,
            ]
            assert runs_p0.training_runs[0].user_metadata == {"stage": "rl"}
            beta_runs = beta_rest.list_training_runs().result().training_runs
            assert [r.training_run_id for r in beta_runs] == [beta_model_id]

            # 3. GET /training_runs/{model_id}/checkpoints excludes unnamed sampler saves.
            model_ckpts = alpha_rest.list_checkpoints(model_0_id).result()
            assert model_ckpts.cursor is None
            expected_paths = {step1.path, step2.path, sample1.path, ext1.path}
            assert {c.tinker_path for c in model_ckpts.checkpoints} == expected_paths
            for ckpt in model_ckpts.checkpoints:
                parsed = types.ParsedCheckpointTinkerPath.from_tinker_path(ckpt.tinker_path)
                assert ckpt.checkpoint_id == parsed.checkpoint_id
                assert ckpt.base_model == "mock"
                assert ckpt.public is False
                assert ckpt.size_bytes is not None and ckpt.size_bytes > 0
            with pytest.raises(tinker.NotFoundError):
                beta_rest.list_checkpoints(model_0_id).result()

            # 4. GET /checkpoints with pagination and org isolation.
            ckpts_p0 = alpha_rest.list_user_checkpoints(limit=2, offset=0).result()
            ckpts_p1 = alpha_rest.list_user_checkpoints(limit=2, offset=2).result()
            ckpts_past = alpha_rest.list_user_checkpoints(limit=10, offset=50).result()
            assert ckpts_p0.cursor is not None and ckpts_p0.cursor.total_count == 4
            assert ckpts_past.cursor is not None and ckpts_past.cursor.total_count == 4
            assert ckpts_past.checkpoints == []
            paged_paths = {c.tinker_path for c in ckpts_p0.checkpoints + ckpts_p1.checkpoints}
            assert paged_paths == expected_paths
            beta_ckpts = beta_rest.list_user_checkpoints().result()
            assert [c.tinker_path for c in beta_ckpts.checkpoints] == [beta_ckpt.path]

            # 5. POST /checkpoints/search with filters, empty base_models, owner, and keyset paging.
            all_searched = _wait_all_checkpoint_pages(
                http, alpha_headers, types.CheckpointSearchRequest(limit=2)
            )
            assert {c.tinker_path for c in all_searched} == expected_paths

            training_only = _search_checkpoints(
                http, alpha_headers, types.CheckpointSearchRequest(checkpoint_type="training")
            )
            assert {c.tinker_path for c in training_only.checkpoints} == {step1.path, step2.path}

            meta_match = _search_checkpoints(
                http, alpha_headers, types.CheckpointSearchRequest(user_metadata={"step": "1b"})
            )
            assert [c.tinker_path for c in meta_match.checkpoints] == [step1.path]

            assert (
                _search_checkpoints(
                    http, alpha_headers, types.CheckpointSearchRequest(base_models=[])
                ).checkpoints
                == []
            )
            assert (
                _search_checkpoints(
                    http, alpha_headers, types.CheckpointSearchRequest(base_models=["other-base"])
                ).checkpoints
                == []
            )
            assert (
                len(
                    _search_checkpoints(
                        http,
                        alpha_headers,
                        types.CheckpointSearchRequest(
                            base_models=["mock"],
                            owner=types.UserSearchOwner(owner_urns=["alpha"]),
                        ),
                    ).checkpoints
                )
                == 4
            )
            assert (
                _search_checkpoints(
                    http,
                    alpha_headers,
                    types.CheckpointSearchRequest(owner=types.UserSearchOwner(owner_urns=["beta"])),
                ).checkpoints
                == []
            )

            # Expiring ext-1 hides it from listing/search; deleting step-1 via its returned
            # checkpoint_id falls back last_checkpoint to step-2.
            cluster.psql("expire_checkpoint", model=model_0_id, name="ext-1")
            step1_record = next(c for c in model_ckpts.checkpoints if c.tinker_path == step1.path)
            alpha_rest.delete_checkpoint(model_0_id, step1_record.checkpoint_id).result()
            remaining = alpha_rest.list_checkpoints(model_0_id).result().checkpoints
            assert {c.tinker_path for c in remaining} == {step2.path, sample1.path}
            refreshed_run_0 = alpha_rest.get_training_run(model_0_id).result()
            assert refreshed_run_0.last_checkpoint is not None
            assert refreshed_run_0.last_checkpoint.tinker_path == step2.path

            # 6. GET /sessions and GET /sessions/{session_id}.
            alpha_sessions = alpha_rest.list_sessions(limit=10, offset=0).result().sessions
            assert len(alpha_sessions) == 3
            assert session_1_id in alpha_sessions
            assert expired_session_id in alpha_sessions
            assert beta_session_id not in alpha_sessions
            session_2_id = next(
                sid for sid in alpha_sessions if sid not in {session_1_id, expired_session_id}
            )
            assert alpha_rest.list_sessions(limit=1, offset=0).result().sessions == [
                alpha_sessions[0]
            ]
            assert alpha_rest.list_sessions(limit=1, offset=1).result().sessions == [
                alpha_sessions[1]
            ]

            s1_info = alpha_rest.get_session(session_1_id).result()
            assert s1_info.training_run_ids == [model_0_id, model_1_id]
            # Both the explicit base sampler and the unnamed sampler save appear.
            assert len(s1_info.sampler_ids) == 2
            assert len(set(s1_info.sampler_ids)) == 2
            assert s1_info.display_name == "Nightly Math run_100%"
            assert s1_info.user_metadata == {"env": "math", "tier": "nightly"}
            with pytest.raises(tinker.NotFoundError):
                beta_rest.get_session(session_1_id).result()

            # 7. POST /sessions/search: multi-word ILIKE escaping, OR with session_id,
            # statuses (active / client_finished / expired None / cancelled), checkpoint stats,
            # and keyset pagination.
            all_sessions = _wait_all_session_pages(
                http, alpha_headers, types.SessionSearchRequest(limit=1)
            )
            assert [s.session_id for s in all_sessions] == alpha_sessions
            by_id = {s.session_id: s for s in all_sessions}
            assert by_id[session_1_id].owner == "alpha"
            assert by_id[session_1_id].checkpoints_count == 2
            assert (by_id[session_1_id].checkpoint_storage_bytes or 0) > 0
            status_1 = by_id[session_1_id].status
            assert isinstance(status_1, types.ClientSessionFinished)
            assert isinstance(status_1.reason, types.ClientSessionFinishSuccess)
            assert status_1.detail == "all done"

            assert isinstance(by_id[session_2_id].status, types.SessionActive)
            assert by_id[session_2_id].checkpoints_count == 0
            assert by_id[expired_session_id].status is None

            # Multi-word case-insensitive substring match and literal wildcard escaping.
            assert [
                s.session_id
                for s in _search_sessions(
                    http, alpha_headers, types.SessionSearchRequest(display_name="math nightly")
                ).sessions
            ] == [session_1_id]
            assert [
                s.session_id
                for s in _search_sessions(
                    http, alpha_headers, types.SessionSearchRequest(display_name="run_100%")
                ).sessions
            ] == [session_1_id]
            assert (
                _search_sessions(
                    http, alpha_headers, types.SessionSearchRequest(display_name="runX100")
                ).sessions
                == []
            )

            # Combined session_id + display_name uses OR semantics; non-UUID session_id
            # alone matches nothing, but combined with display_name still matches display_name.
            assert (
                _search_sessions(
                    http, alpha_headers, types.SessionSearchRequest(session_id="not-a-uuid")
                ).sessions
                == []
            )
            assert [
                s.session_id
                for s in _search_sessions(
                    http,
                    alpha_headers,
                    types.SessionSearchRequest(session_id="not-a-uuid", display_name="daily"),
                ).sessions
            ] == [session_2_id]
            assert {
                s.session_id
                for s in _search_sessions(
                    http,
                    alpha_headers,
                    types.SessionSearchRequest(session_id=session_1_id, display_name="daily"),
                ).sessions
            } == {session_1_id, session_2_id}

            # Metadata and status filters.
            assert [
                s.session_id
                for s in _search_sessions(
                    http, alpha_headers, types.SessionSearchRequest(user_metadata={"env": "math"})
                ).sessions
            ] == [session_1_id]
            assert [
                s.session_id
                for s in _search_sessions(
                    http,
                    alpha_headers,
                    types.SessionSearchRequest(statuses=[types.ActiveSessionStatusQuery()]),
                ).sessions
            ] == [session_2_id]
            assert [
                s.session_id
                for s in _search_sessions(
                    http,
                    alpha_headers,
                    types.SessionSearchRequest(
                        statuses=[types.ClientFinishedSessionStatusQuery(reasons=["success"])]
                    ),
                ).sessions
            ] == [session_1_id]
            assert (
                _search_sessions(
                    http,
                    alpha_headers,
                    types.SessionSearchRequest(
                        statuses=[types.ClientFinishedSessionStatusQuery(reasons=["errored"])]
                    ),
                ).sessions
                == []
            )
            assert (
                _search_sessions(
                    http,
                    alpha_headers,
                    types.SessionSearchRequest(
                        statuses=[
                            types.CancelledSessionStatusQuery(),
                            types.FailedSessionStatusQuery(),
                        ]
                    ),
                ).sessions
                == []
            )
            assert {
                s.session_id
                for s in _search_sessions(
                    http,
                    alpha_headers,
                    types.SessionSearchRequest(
                        statuses=[
                            types.ActiveSessionStatusQuery(),
                            types.ClientFinishedSessionStatusQuery(),
                        ]
                    ),
                ).sessions
            } == {session_1_id, session_2_id}

            # Owner isolation on search_sessions.
            assert (
                _search_sessions(
                    http,
                    alpha_headers,
                    types.SessionSearchRequest(owner=types.UserSearchOwner(owner_urns=["beta"])),
                ).sessions
                == []
            )
            assert [
                s.session_id
                for s in _search_sessions(
                    http, beta_headers, types.SessionSearchRequest(display_name="Nightly Math")
                ).sessions
            ] == [beta_session_id]
    finally:
        alpha_svc_2.close("success").result()
        beta_svc.close("success").result()


def test_forward_backward_zstd_and_rest_validation(cluster: Cluster) -> None:
    alpha = {"x-api-key": cluster.key("alpha")}
    with httpx.Client(base_url=cluster.url, timeout=30) as client:
        config = client.post("/api/v1/client/config", headers=alpha, json={})
        assert config.status_code == 200
        assert config.json()["proto_compress_fwdbwd"] is True

        session = client.post(
            "/api/v1/create_session",
            headers=alpha,
            json={"display_name": "zstd-test", "user_metadata": {"k": "v"}},
        ).json()["session_id"]
        create_body = {
            "session_id": session,
            "model_seq_id": 0,
            "base_model": "mock",
            "lora_config": {"rank": 8, "seed": 5},
            "user_metadata": {"run": "zstd"},
        }
        model = client.post("/api/v1/create_model", headers=alpha, json=create_body).json()[
            "model_id"
        ]
        # Retrying create_model with different user_metadata must be rejected.
        assert (
            client.post(
                "/api/v1/create_model",
                headers=alpha,
                json=create_body | {"user_metadata": {"run": "changed"}},
            ).status_code
            == 400
        )

        raw_proto = forward_backward(model, 1)
        compressed = zstd.ZstdCompressor().compress(raw_proto)

        # Compressed submit succeeds and matches an uncompressed retry of the same seq.
        first = client.post(
            "/api/v1/forward_backward",
            headers=alpha | {"Content-Encoding": "zstd"},
            content=compressed,
        )
        assert first.status_code == 200, first.text
        req_id = first.json()["request_id"]

        retry_plain = client.post(
            "/api/v1/forward_backward",
            headers=alpha,
            content=raw_proto,
        )
        assert retry_plain.status_code == 200, retry_plain.text
        assert retry_plain.json()["request_id"] == req_id

        retry_identity = client.post(
            "/api/v1/forward_backward",
            headers=alpha | {"Content-Encoding": "identity"},
            content=raw_proto,
        )
        assert retry_identity.status_code == 200, retry_identity.text
        assert retry_identity.json()["request_id"] == req_id

        res = outcome(client, alpha, req_id)
        assert isinstance(res, list) and "loss:sum" in res[1]

        # Malformed / empty zstd and unsupported Content-Encoding rejections.
        assert (
            client.post(
                "/api/v1/forward_backward",
                headers=alpha | {"Content-Encoding": "zstd"},
                content=b"not-valid-zstd",
            ).status_code
            == 400
        )
        assert (
            client.post(
                "/api/v1/forward_backward",
                headers=alpha | {"Content-Encoding": "zstd"},
                content=b"",
            ).status_code
            == 400
        )
        assert (
            client.post(
                "/api/v1/forward_backward",
                headers=alpha | {"Content-Encoding": "gzip"},
                content=raw_proto,
            ).status_code
            == 415
        )

        # Metadata size cap, finish validation, and REST query/search validation.
        big_meta = {"k": "x" * 4100}
        assert (
            client.post(
                "/api/v1/create_session", headers=alpha, json={"user_metadata": big_meta}
            ).status_code
            == 400
        )
        assert (
            client.post(
                "/api/v1/create_model",
                headers=alpha,
                json=create_body | {"model_seq_id": 1, "user_metadata": big_meta},
            ).status_code
            == 400
        )
        assert (
            client.post(
                f"/api/v1/sessions/{session}/finish",
                headers=alpha,
                json={"detail": "no reason"},
            ).status_code
            == 400
        )
        assert (
            client.post(
                f"/api/v1/sessions/{session}/finish",
                headers=alpha,
                json={"reason": {"type": "bogus"}},
            ).status_code
            == 400
        )
        for bad_get in (
            "/api/v1/training_runs?limit=0",
            "/api/v1/training_runs?limit=1001",
            "/api/v1/training_runs?offset=-1",
            "/api/v1/training_runs?access_scope=invalid",
            "/api/v1/checkpoints?limit=0",
            "/api/v1/sessions?limit=0",
        ):
            assert client.get(bad_get, headers=alpha).status_code == 400, bad_get

        for bad_search in (
            {"display_name": ""},
            {"display_name": "   "},
            {"statuses": []},
            {"statuses": [{"type": "client_finished", "reasons": []}]},
            {"limit": 0},
            {"limit": 201},
            {"owner": {"type": "user", "owner_urns": []}},
            {
                "cursor": {
                    "last_created_at": "2026-12-13T10:20:30",
                    "last_session_id": session,
                }
            },
        ):
            resp = client.post("/api/v1/sessions/search", headers=alpha, json=bad_search)
            assert resp.status_code == 400, (bad_search, resp.text)

        assert client.post(f"/api/v1/sessions/{session}/finish", headers=alpha).status_code == 200


def _stored_checkpoints(root: Path) -> set[tuple[str, str, str]]:
    """Named checkpoint prefixes `(model, kind, request)` currently on disk."""
    held: set[tuple[str, str, str]] = set()
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        match path.relative_to(root).parts:
            case ("orgs", _, "models", model, kind, request, _, _):
                held.add((model, kind, request))
            case _:
                pass
    return held


@pytest.mark.parametrize("servers", [2])
def test_copy_weights_zero_copy_modes_idempotency_and_quotas(cluster: Cluster) -> None:
    """`POST /api/v1/copy_weights` zero-copy clones training, sampler, and
    external checkpoints into read-only models (via `destination_project_id`
    or `session_id`+`model_seq_id`), deduplicates retries across servers via
    `X-Idempotency-Key`, keeps TTLs independent, and deduplicates shared
    storage bytes across usage, storage limits, and session search."""
    alpha_key, beta_key = cluster.key("alpha"), cluster.key("beta")
    alpha = {"x-api-key": alpha_key}
    beta = {"x-api-key": beta_key}

    def set_max_models(n: int) -> None:
        subprocess.run(
            [SERVER, "org", "set-quotas", "--org", "alpha", "--max-models", str(n)],
            env=cluster.env,
            check=True,
        )

    def set_storage_limit(max_bytes: int | None) -> None:
        args = ["--max-bytes", str(max_bytes)] if max_bytes is not None else []
        subprocess.run(
            [SERVER, "org", "set-storage-limit", "--org", "alpha", *args],
            env=cluster.env,
            check=True,
        )

    async def flow() -> None:
        client = tinker.ServiceClient(base_url=cluster.url, api_key=alpha_key)
        svc_copy = tinker.ServiceClient(
            base_url=cluster.url, api_key=alpha_key, project_id="proj-svc"
        )
        rest = tinker.RestClient(base_url=cluster.url, api_key=alpha_key)
        admin = tinker.AdminClient(base_url=cluster.url, api_key=alpha_key)

        set_max_models(1)
        training = await client.create_lora_training_client(
            base_model="mock",
            rank=4,
            seed=7,
            train_attn=True,
            train_mlp=False,
            train_unembed=False,
        )
        sample_datum = datum([2, 7, 11, 13])
        await training.forward_backward([sample_datum], "cross_entropy")
        await training.optim_step(tinker.AdamParams(learning_rate=1e-3))

        state_ckpt = await training.save_state("train-v1", ttl_seconds=7200)
        sampler_ckpt = await training.save_weights_for_sampler("sampler-v1", ttl_seconds=7200)
        ext_ckpt = await training.save_weights_external("ext-v1", ttl_seconds=7200)

        usage_before = (await admin.get_current_checkpoint_storage_usage()).data[0]
        assert usage_before.checkpoint_count == 3
        assert usage_before.size_bytes > 0

        # Mode B: RestClient.copy_weights + ServiceClient(project_id=...).copy_weights
        # across all 3 checkpoint kinds; source TTL is NOT inherited.
        train_copy = await rest.copy_weights(state_ckpt.path, "proj-archive")
        sampler_copy = await rest.copy_weights(sampler_ckpt.path, "proj-archive", ttl_seconds=10800)
        ext_copy = await svc_copy.copy_weights(ext_ckpt.path)
        assert train_copy != state_ckpt.path and train_copy.endswith("/weights/train-v1")
        assert sampler_copy != sampler_ckpt.path and sampler_copy.endswith(
            "/sampler_weights/sampler-v1"
        )
        assert ext_copy != ext_ckpt.path and ext_copy.endswith("/external_weights/ext-v1")

        # Copying a copy also works.
        train_copy_2 = await rest.copy_weights(train_copy, "proj-archive-2")
        assert train_copy_2 != train_copy and train_copy_2.endswith("/weights/train-v1")

        for path in (train_copy, sampler_copy, ext_copy, train_copy_2):
            info = await rest.get_weights_info_by_tinker_path(path)
            assert (
                info.base_model,
                info.lora_rank,
                info.train_attn,
                info.train_mlp,
                info.train_unembed,
            ) == ("mock", 4, True, False, False)

        # Source TTL was 7200; train_copy omitted ttl_seconds so it must not expire,
        # while sampler_copy got its own 10800s TTL.
        train_copy_model = train_copy.removeprefix("tinker://").split("/", 1)[0]
        sampler_copy_model = sampler_copy.removeprefix("tinker://").split("/", 1)[0]
        train_copy_ckpts = (await rest.list_checkpoints(train_copy_model)).checkpoints
        assert len(train_copy_ckpts) == 1
        assert train_copy_ckpts[0].expires_at is None
        sampler_copy_ckpts = (await rest.list_checkpoints(sampler_copy_model)).checkpoints
        assert len(sampler_copy_ckpts) == 1
        assert sampler_copy_ckpts[0].expires_at is not None

        # Copied external weights serve valid downloadable PEFT files.
        ext_urls = (await rest.get_external_weights_urls(ext_copy)).urls
        assert {"adapter_config.json", "adapter_model.safetensors"} <= set(ext_urls)

        # Copied checkpoints behave identically to their sources when sampled or loaded.
        prompt = tinker.ModelInput.from_ints([2, 7, 11, 13])
        params = tinker.SamplingParams(max_tokens=8, seed=3)
        orig_sampler = await client.create_sampling_client(model_path=sampler_ckpt.path)
        copy_sampler = await client.create_sampling_client(model_path=sampler_copy)
        assert (await copy_sampler.sample(prompt, 1, params)).sequences[0].tokens == (
            await orig_sampler.sample(prompt, 1, params)
        ).sequences[0].tokens

        # Free live model quota so we can test loading copied weights + Mode A.
        set_max_models(4)
        loaded_orig = await client.create_training_client_from_state_with_optimizer(state_ckpt.path)
        loaded_copy = await client.create_training_client_from_state_with_optimizer(train_copy_2)
        orig_out = await loaded_orig.forward([sample_datum], "cross_entropy")
        copy_out = await loaded_copy.forward([sample_datum], "cross_entropy")
        assert copy_out.loss_fn_outputs[0]["logprobs"].tolist() == (
            orig_out.loss_fn_outputs[0]["logprobs"].tolist()
        )
        loaded_ext = await client.create_training_client_from_state(ext_copy)
        ext_out = await loaded_ext.forward([sample_datum], "cross_entropy")
        assert ext_out.loss_fn_outputs[0]["logprobs"].tolist() == (
            orig_out.loss_fn_outputs[0]["logprobs"].tolist()
        )

        # Zero-copy storage accounting: 7 live checkpoints, exact same unique bytes.
        usage_after = (await admin.get_current_checkpoint_storage_usage()).data[0]
        assert usage_after.checkpoint_count == 7
        assert usage_after.size_bytes == usage_before.size_bytes

        # Storage limit at current unique bytes blocks a new save while copies
        # sharing existing prefixes still succeed.
        set_storage_limit(usage_before.size_bytes)
        with pytest.raises(tinker.RequestFailedError):
            await training.save_state("over-limit")
        extra_copy = await rest.copy_weights(state_ckpt.path, "proj-at-limit")
        assert extra_copy.endswith("/weights/train-v1")
        set_storage_limit(None)

        def check_http_modes_and_idempotency() -> None:
            with httpx.Client(base_url=cluster.url, timeout=30) as api:
                # Copied model is read-only: training tasks answer 410.
                ro_resp = api.post(
                    "/api/v1/forward_backward",
                    headers=alpha,
                    content=forward_backward(train_copy_model, 1),
                )
                assert ro_resp.status_code == 410, ro_resp.text

                # Mode A: copy into a live session slot + check `max_models` does not
                # count the ended copied model, and session search deduplicates bytes.
                live_session = api.post("/api/v1/create_session", headers=alpha).json()[
                    "session_id"
                ]
                idem_key = f"copy-{uuid.uuid4()}"
                mode_a_body = {
                    "source_path": state_ckpt.path,
                    "session_id": live_session,
                    "model_seq_id": 7,
                    "ttl_seconds": 7200,
                }
                first = api.post(
                    "/api/v1/copy_weights",
                    headers=alpha | {"X-Idempotency-Key": idem_key},
                    json=mode_a_body,
                )
                assert first.status_code == 200, first.text
                expected_mode_a = f"tinker://{live_session}:train:7/weights/train-v1"
                assert first.json() == {"tinker_path": expected_mode_a}

                # Retry across the 2-server balancer with same X-Idempotency-Key returns
                # the same path; changed params with same key return 400.
                for _ in range(2):
                    retry = api.post(
                        "/api/v1/copy_weights",
                        headers=alpha | {"X-Idempotency-Key": idem_key},
                        json=mode_a_body,
                    )
                    assert retry.status_code == 200, retry.text
                    assert retry.json() == {"tinker_path": expected_mode_a}

                conflict = api.post(
                    "/api/v1/copy_weights",
                    headers=alpha | {"X-Idempotency-Key": idem_key},
                    json=mode_a_body | {"ttl_seconds": 10800},
                )
                assert conflict.status_code == 400, conflict.text

                # Same (session_id, model_seq_id) with a new key is rejected (400),
                # and `create_model` on that slot is rejected (400).
                dup_slot = api.post(
                    "/api/v1/copy_weights",
                    headers=alpha | {"X-Idempotency-Key": f"copy-{uuid.uuid4()}"},
                    json=mode_a_body,
                )
                assert dup_slot.status_code == 400, dup_slot.text
                create_on_copy = api.post(
                    "/api/v1/create_model",
                    headers=alpha,
                    json={
                        "session_id": live_session,
                        "model_seq_id": 7,
                        "base_model": "mock",
                        "lora_config": {"rank": 4, "seed": 1},
                        "optimizer_config": {"type": "adamw"},
                    },
                )
                assert create_on_copy.status_code == 400, create_on_copy.text

                # Second copy of the same source into the same session at slot 8:
                # `search_sessions` sees 2 checkpoints but counts their shared bytes once.
                second_slot = api.post(
                    "/api/v1/copy_weights",
                    headers=alpha,
                    json={
                        "source_path": state_ckpt.path,
                        "session_id": live_session,
                        "model_seq_id": 8,
                    },
                )
                assert second_slot.status_code == 200, second_slot.text
                sess_info = api.get(f"/api/v1/sessions/{live_session}", headers=alpha).json()
                assert f"{live_session}:train:7" in sess_info["training_run_ids"]
                assert f"{live_session}:train:8" in sess_info["training_run_ids"]
                searched = api.post(
                    "/api/v1/sessions/search",
                    headers=alpha,
                    json={"session_id": live_session},
                ).json()["sessions"]
                assert len(searched) == 1
                assert searched[0]["checkpoints_count"] == 2
                one_size = api.get(
                    f"/api/v1/training_runs/{live_session}:train:7/checkpoints", headers=alpha
                ).json()["checkpoints"][0]["size_bytes"]
                assert searched[0]["checkpoint_storage_bytes"] == one_size

                # Ended copied models in `live_session` do not consume `max_models`:
                # 4 live trainable models exist above, so setting max_models=5 allows
                # creating a 5th live model even with 2 ended copied models in `live_session`.
                set_max_models(5)
                created_real = api.post(
                    "/api/v1/create_model",
                    headers=alpha,
                    json={
                        "session_id": live_session,
                        "model_seq_id": 0,
                        "base_model": "mock",
                        "lora_config": {"rank": 4, "seed": 1},
                        "optimizer_config": {"type": "adamw"},
                    },
                )
                assert created_real.status_code == 200, created_real.text

                # Cross-org copy answers 404; missing source/session answer 404.
                assert (
                    api.post(
                        "/api/v1/copy_weights",
                        headers=beta,
                        json={"source_path": state_ckpt.path, "destination_project_id": "p"},
                    ).status_code
                    == 404
                )
                assert (
                    api.post(
                        "/api/v1/copy_weights",
                        headers=alpha,
                        json={
                            "source_path": state_ckpt.path,
                            "session_id": str(uuid.uuid4()),
                            "model_seq_id": 0,
                        },
                    ).status_code
                    == 404
                )

                # Copying into an ended session answers 410.
                ended_session = api.post("/api/v1/create_session", headers=alpha).json()[
                    "session_id"
                ]
                assert (
                    api.post(
                        f"/api/v1/sessions/{ended_session}/finish",
                        headers=alpha,
                        json={"reason": {"type": "success"}, "detail": None},
                    ).status_code
                    == 200
                )
                assert (
                    api.post(
                        "/api/v1/copy_weights",
                        headers=alpha,
                        json={
                            "source_path": state_ckpt.path,
                            "session_id": ended_session,
                            "model_seq_id": 0,
                        },
                    ).status_code
                    == 410
                )

                # Invalid destination combinations, TTL, and source_path answer 400.
                for bad_body in (
                    {"source_path": state_ckpt.path},
                    {
                        "source_path": state_ckpt.path,
                        "destination_project_id": "proj",
                        "session_id": live_session,
                        "model_seq_id": 9,
                    },
                    {"source_path": state_ckpt.path, "session_id": live_session},
                    {"source_path": state_ckpt.path, "destination_project_id": ""},
                    {
                        "source_path": state_ckpt.path,
                        "destination_project_id": "proj",
                        "ttl_seconds": 60,
                    },
                    {"source_path": "not-a-tinker-path", "destination_project_id": "proj"},
                ):
                    assert (
                        api.post("/api/v1/copy_weights", headers=alpha, json=bad_body).status_code
                        == 400
                    ), bad_body

        await asyncio.to_thread(check_http_modes_and_idempotency)

    asyncio.run(flow())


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
def test_copy_weights_shared_prefix_survives_source_delete_until_copy_deleted(
    cluster: Cluster,
) -> None:
    """Deleting a source checkpoint retires its prefix without removing objects
    while a zero-copy clone still references it; once the clone is also deleted
    and grace passes, sweeps remove both the shared objects and the clone model."""
    alpha_key = cluster.key("alpha")
    alpha = {"x-api-key": alpha_key}
    objects = cluster.object_dir
    assert objects is not None, "the cluster keeps objects in a local directory"

    with httpx.Client(base_url=cluster.url, timeout=30) as api:
        session = api.post("/api/v1/create_session", headers=alpha).json()["session_id"]
        model = create(api, alpha, session, 0)
        run(api, alpha, model, range(1, 3))

        keep_req = api.post(
            "/api/v1/save_weights",
            headers=alpha,
            json={"model_id": model, "seq_id": 3, "path": "shared"},
        ).json()["request_id"]
        shared_outcome = outcome(api, alpha, keep_req)
        assert isinstance(shared_outcome, dict)
        shared_path = str(shared_outcome["path"])

        canary_req = api.post(
            "/api/v1/save_weights",
            headers=alpha,
            json={"model_id": model, "seq_id": 4, "path": "canary"},
        ).json()["request_id"]
        outcome(api, alpha, canary_req)

        # Copying must create zero new object prefixes on disk.
        before_copy = _stored_checkpoints(objects)
        copied_path = (
            api.post(
                "/api/v1/copy_weights",
                headers=alpha,
                json={"source_path": shared_path, "destination_project_id": "proj-keep"},
            )
            .raise_for_status()
            .json()["tinker_path"]
        )
        assert _stored_checkpoints(objects) == before_copy
        copy_model = copied_path.removeprefix("tinker://").split("/", 1)[0]

        # Delete both the source checkpoint and the unrelated canary checkpoint,
        # then age retired_prefixes and object mtimes past `sweep.grace`.
        for name in ("shared", "canary"):
            assert (
                api.delete(
                    f"/api/v1/training_runs/{model}/checkpoints/weights/{name}", headers=alpha
                ).status_code
                == 204
            )
        cluster.age_objects()
        cluster.psql("backdate_retired_prefixes", age="700")

        # Canary disappearing proves a full object sweep ran; shared prefix stays.
        wait_for(
            lambda: (model, "weights", canary_req) not in _stored_checkpoints(objects),
            "sweep never deleted the unreferenced canary checkpoint",
            timeout=30,
        )
        assert (model, "weights", keep_req) in _stored_checkpoints(objects), (
            "sweep deleted shared checkpoint objects still referenced by a copy"
        )

        # The copy remains loadable after the source was deleted and swept.
        async def verify_load() -> str:
            client = tinker.ServiceClient(base_url=cluster.url, api_key=alpha_key)
            loaded = await client.create_training_client_from_state(copied_path)
            out = await loaded.forward([datum([2, 7, 11, 13])], "cross_entropy")
            assert out.loss_fn_outputs
            return loaded.model_id

        loaded_model = asyncio.run(verify_load())
        loaded_session = loaded_model.split(":", 1)[0]
        assert (
            api.post(
                f"/api/v1/sessions/{loaded_session}/finish",
                headers=alpha,
                json={"reason": {"type": "success"}, "detail": None},
            ).status_code
            == 200
        )
        wait_for(
            lambda: cluster.psql("model_worker", model=loaded_model) == "",
            f"trainer never released ended model {loaded_model}",
            timeout=15,
        )

        # Make two more copies sharing the same prefix: expire `copy_model` and
        # `copy_model_2` simultaneously (verifying `delete_expired_checkpoints`
        # deduplicates shared prefixes without Postgres error 21000), then age
        # `retired_prefixes` to 400s (< 600s grace) and delete `copy_model_3`
        # to verify `ON CONFLICT (prefix) DO UPDATE SET retired_at = GREATEST(...)`
        # refreshes the grace window for the last surviving copy.
        copied_path_2 = (
            api.post(
                "/api/v1/copy_weights",
                headers=alpha,
                json={"source_path": copied_path, "destination_project_id": "proj-keep-2"},
            )
            .raise_for_status()
            .json()["tinker_path"]
        )
        copy_model_2 = copied_path_2.removeprefix("tinker://").split("/", 1)[0]
        copied_path_3 = (
            api.post(
                "/api/v1/copy_weights",
                headers=alpha,
                json={"source_path": copied_path, "destination_project_id": "proj-keep-3"},
            )
            .raise_for_status()
            .json()["tinker_path"]
        )
        copy_model_3 = copied_path_3.removeprefix("tinker://").split("/", 1)[0]
        assert (model, "weights", keep_req) in _stored_checkpoints(objects)

        for target_model in (copy_model, copy_model_2):
            cluster.psql("expire_checkpoint", model=target_model, name="shared")
        wait_for(
            lambda: all(
                api.post(
                    "/api/v1/get_info", headers=alpha, json={"model_id": target_model}
                ).status_code
                == 404
                for target_model in (copy_model, copy_model_2)
            ),
            "sweep did not delete both simultaneously expired shared-prefix copies",
            timeout=30,
        )

        # Age `retired_prefixes` by 400s (< 600s grace), then delete the last copy
        # (`copy_model_3`). Without `GREATEST(..., now())`, aging another 300s would
        # reach 700s (> 600s grace) and sweep `keep_req` alongside the orphan sentinel.
        cluster.psql("backdate_retired_prefixes", age="400")
        assert (
            api.delete(
                f"/api/v1/training_runs/{copy_model_3}/checkpoints/weights/shared", headers=alpha
            ).status_code
            == 204
        )
        orphan = objects.joinpath(
            "orgs", "alpha", "uploads", str(uuid.uuid4()), "adapter_model.safetensors"
        )
        orphan.parent.mkdir(parents=True)
        orphan.write_bytes(b"")
        cluster.age_objects()
        cluster.psql("backdate_retired_prefixes", age="300")
        wait_for(
            lambda: not orphan.exists(),
            "sweep never deleted the unreferenced orphan sentinel",
            timeout=30,
        )
        assert (model, "weights", keep_req) in _stored_checkpoints(objects), (
            "deleting the last copy did not refresh retired_at for its shared prefix"
        )

        # Aging another 400s pushes refreshed `retired_at` to 700s (> 600s grace),
        # so the next sweep reclaims the shared objects.
        cluster.psql("backdate_retired_prefixes", age="400")
        wait_for(
            lambda: (model, "weights", keep_req) not in _stored_checkpoints(objects),
            "sweep kept shared checkpoint objects after refreshed grace elapsed",
            timeout=30,
        )


@pytest.mark.parametrize("servers", [3])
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
def test_copy_weights_concurrent_idempotency_and_delete_race(cluster: Cluster) -> None:
    """Concurrent `copy_weights` requests with the same `X-Idempotency-Key`
    across 3 servers produce one checkpoint and identical paths; concurrent
    `copy_weights` racing `DELETE` on the source checkpoint return only 200 or
    404, and every winning copy remains loadable after `retired_prefixes` are
    aged and swept."""
    alpha_key = cluster.key("alpha")
    alpha = {"x-api-key": alpha_key}
    objects = cluster.object_dir
    assert objects is not None, "the cluster keeps objects in a local directory"

    with httpx.Client(base_url=cluster.url, timeout=30) as api:
        session = api.post("/api/v1/create_session", headers=alpha).json()["session_id"]
        model = create(api, alpha, session, 0)
        run(api, alpha, model, range(1, 3))

        idem_req = api.post(
            "/api/v1/save_weights",
            headers=alpha,
            json={"model_id": model, "seq_id": 3, "path": "idem-src"},
        ).json()["request_id"]
        idem_out = outcome(api, alpha, idem_req)
        assert isinstance(idem_out, dict)
        idem_path = str(idem_out["path"])

        race_sources: list[tuple[str, str, str]] = []
        for idx in range(3):
            name = f"race-{idx}"
            req = api.post(
                "/api/v1/save_weights",
                headers=alpha,
                json={"model_id": model, "seq_id": 4 + idx, "path": name},
            ).json()["request_id"]
            out = outcome(api, alpha, req)
            assert isinstance(out, dict)
            race_sources.append((name, req, str(out["path"])))

        canary_req = api.post(
            "/api/v1/save_weights",
            headers=alpha,
            json={"model_id": model, "seq_id": 7, "path": "canary"},
        ).json()["request_id"]
        outcome(api, alpha, canary_req)

        # (a) 8 concurrent calls with one `X-Idempotency-Key` spread across all 3 servers.
        before_copy = _stored_checkpoints(objects)
        idem_key = f"idem-{uuid.uuid4()}"
        idem_barrier = threading.Barrier(8)

        def call_idempotent(slot: int) -> tuple[int, str]:
            server_url = cluster.server_urls[slot % len(cluster.server_urls)]
            with httpx.Client(base_url=server_url, timeout=30) as client:
                idem_barrier.wait()
                resp = client.post(
                    "/api/v1/copy_weights",
                    headers=alpha | {"x-idempotency-key": idem_key},
                    json={"source_path": idem_path, "destination_project_id": "proj-idem"},
                )
                body = str(resp.json()["tinker_path"]) if resp.status_code == 200 else resp.text
                return resp.status_code, body

        with ThreadPoolExecutor(max_workers=8) as pool:
            idem_results = list(pool.map(call_idempotent, range(8)))

        assert all(code == 200 for code, _ in idem_results), idem_results
        idem_paths = {body for _, body in idem_results}
        assert len(idem_paths) == 1, f"idempotent copies diverged: {idem_paths}"
        copied_idem_path = next(iter(idem_paths))
        copied_idem_model = copied_idem_path.removeprefix("tinker://").split("/", 1)[0]
        assert _stored_checkpoints(objects) == before_copy
        listed = (
            api.get(f"/api/v1/training_runs/{copied_idem_model}/checkpoints", headers=alpha)
            .raise_for_status()
            .json()["checkpoints"]
        )
        assert len(listed) == 1

        # (b) Concurrent `copy_weights` racing `DELETE` on 3 source checkpoints.
        winners_by_req: dict[str, list[str]] = {}
        for idx, (name, req, src_path) in enumerate(race_sources):
            race_barrier = threading.Barrier(5)

            def copy_worker(
                slot: int,
                src: str = src_path,
                run_idx: int = idx,
                barrier: threading.Barrier = race_barrier,
            ) -> tuple[int, str]:
                server_url = cluster.server_urls[(slot + run_idx) % len(cluster.server_urls)]
                with httpx.Client(base_url=server_url, timeout=30) as client:
                    barrier.wait()
                    resp = client.post(
                        "/api/v1/copy_weights",
                        headers=alpha,
                        json={
                            "source_path": src,
                            "destination_project_id": f"proj-race-{run_idx}-{slot}",
                        },
                    )
                    body = str(resp.json()["tinker_path"]) if resp.status_code == 200 else resp.text
                    return resp.status_code, body

            def delete_worker(
                ckpt_name: str = name,
                run_idx: int = idx,
                barrier: threading.Barrier = race_barrier,
            ) -> tuple[int, str]:
                server_url = cluster.server_urls[run_idx % len(cluster.server_urls)]
                with httpx.Client(base_url=server_url, timeout=30) as client:
                    barrier.wait()
                    resp = client.delete(
                        f"/api/v1/training_runs/{model}/checkpoints/weights/{ckpt_name}",
                        headers=alpha,
                    )
                    return resp.status_code, resp.text

            with ThreadPoolExecutor(max_workers=5) as pool:
                copy_futs = [pool.submit(copy_worker, slot) for slot in range(4)]
                del_fut = pool.submit(delete_worker)
                del_code, del_body = del_fut.result()
                copy_outcomes = [fut.result() for fut in copy_futs]

            assert del_code == 204, f"delete {name} failed: {del_code} {del_body}"
            assert all(code in (200, 404) for code, _ in copy_outcomes), copy_outcomes
            winners_by_req[req] = [body for code, body in copy_outcomes if code == 200]

        # Delete the canary, age retired_prefixes + object mtimes past grace, and wait
        # for a full object sweep to delete the unreferenced canary.
        assert (
            api.delete(
                f"/api/v1/training_runs/{model}/checkpoints/weights/canary", headers=alpha
            ).status_code
            == 204
        )
        cluster.age_objects()
        cluster.psql("backdate_retired_prefixes", age="700")

        wait_for(
            lambda: (model, "weights", canary_req) not in _stored_checkpoints(objects),
            "sweep never deleted the unreferenced canary checkpoint",
            timeout=30,
        )

        # Every checkpoint that produced >= 1 winning copy keeps its shared objects
        # intact and every winning copy loads; any checkpoint with 0 winners is swept.
        held_after_sweep = _stored_checkpoints(objects)
        winning_paths: list[str] = []
        for _, req, _ in race_sources:
            winners = winners_by_req[req]
            if winners:
                assert (model, "weights", req) in held_after_sweep, (
                    f"sweep deleted shared prefix for {req} despite {len(winners)} live copies"
                )
                winning_paths.extend(winners)
            else:
                wait_for(
                    lambda r=req: (model, "weights", r) not in _stored_checkpoints(objects),
                    f"sweep leaked unreferenced prefix for {req}",
                    timeout=30,
                )

        async def verify_loads() -> None:
            client = tinker.ServiceClient(base_url=cluster.url, api_key=alpha_key)
            for path in [copied_idem_path, *winning_paths]:
                loaded = await client.create_training_client_from_state(path)
                out = await loaded.forward([datum([2, 7, 11, 13])], "cross_entropy")
                assert out.loss_fn_outputs

        asyncio.run(verify_loads())
