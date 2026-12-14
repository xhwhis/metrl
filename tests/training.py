import itertools
import time

import httpx
import pytest
import tinker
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


def forward_backward(
    model: str,
    seq: int,
    loss_fn: types.LossFnType = "cross_entropy",
    data: list[tinker.Datum] | None = None,
    loss_fn_config: dict[str, float | str] | None = None,
) -> bytes:
    """A forward-backward request body as the SDK encodes it."""
    request = types.ForwardBackwardRequest(
        forward_backward_input=types.ForwardBackwardInput(
            data=data or [datum([7, 11, 4, 9])],
            loss_fn=loss_fn,
            loss_fn_config=loss_fn_config,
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


def run(client: httpx.Client, headers: dict[str, str], model: str, seqs: range) -> list[object]:
    """Runs `seqs` in batches the pending limit admits; returns their outcomes in order."""
    outcomes = []
    for batch in itertools.batched(seqs, 50, strict=False):
        requests = [submit(client, headers, model, seq) for seq in batch]
        outcomes += [outcome(client, headers, request, timeout=60) for request in requests]
    return outcomes
