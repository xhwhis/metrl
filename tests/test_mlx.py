"""The flows of `test_training`, `test_checkpoints`, and `test_sampling` on the
MLX engine with a tiny Qwen3. Left out of the default run; `just test-mlx` runs
it on macOS."""

import asyncio
import random
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import httpx
import pytest
import tinker
from conftest import (
    WORKER,
    Cluster,
    finish_upload,
    put_upload,
    spawn,
    start_upload,
    wait_for,
)

TINY = "trl-internal-testing/tiny-Qwen3ForCausalLM"
# Clients see the alias; the worker loads `TINY` from its `path`.
BASE = "tiny-qwen3"
PROMPT = [9707, 11, 1879, 0]
ADAM = tinker.AdamParams(learning_rate=1e-2, beta2=0.95, grad_clip_norm=1.0)
# Trains on the prompt itself.
DATUM = tinker.Datum(
    model_input=tinker.ModelInput.from_ints(PROMPT[:-1]),
    loss_fn_inputs={
        "target_tokens": tinker.TensorData(data=PROMPT[1:], dtype="int64"),
        "weights": tinker.TensorData(data=[1.0] * (len(PROMPT) - 1), dtype="float32"),
    },
)
# Smaller than `ADAM`'s, so the loss still moves late in a long run.
SLOW = tinker.AdamParams(learning_rate=1e-3)


@pytest.fixture
def worker_config(tmp_path: Path) -> Path:
    path = tmp_path / "worker.toml"
    path.write_text(
        "\n".join(
            [
                'grpc_addr = "127.0.0.1:7590"',
                'system_addr = "127.0.0.1:7591"',
                "servers = []",
                "max_engine_calls = 4",
                "[engine]",
                'name = "mlx"',
                "[object]",
                'url = "s3://metrl"',
                'endpoint = "http://127.0.0.1:9000"',
                'access_key_id = "metrl"',
                "[[bases]]",
                f'name = "{BASE}"',
                f'path = "{TINY}"',
                'roles = ["trainer", "sampler"]',
            ]
        )
    )
    return path


@pytest.fixture
def startup() -> float:
    # The first run downloads the model.
    return 120


def rl_datum(completion: list[int], logprobs: list[float], advantage: float) -> tinker.Datum:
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
    """Three rounds of sample, reward, and train with `importance_sampling` at
    one seed, rewarding tokens of parity `wanted`; returns what each round
    sampled and the loss it trained on."""
    training = await client.create_lora_training_client(base_model=BASE, rank=4, seed=5)
    trace: list[Any] = []
    for _ in range(3):
        sampler = await training.save_weights_and_get_sampling_client()
        sampled = await sampler.sample(
            tinker.ModelInput.from_ints(PROMPT), 4, tinker.SamplingParams(max_tokens=6, seed=1)
        )
        completions = [(s.tokens, s.logprobs or []) for s in sampled.sequences]
        rewards = [
            sum(token % 2 == wanted for token in tokens) / len(tokens) - 0.5
            for tokens, _ in completions
        ]
        data = [rl_datum(*c, r) for c, r in zip(completions, rewards, strict=True)]
        backward = training.forward_backward(data, "importance_sampling")
        step = training.optim_step(ADAM)
        output, _ = await backward, await step
        for (_, sampled_logprobs), out in zip(completions, output.loss_fn_outputs, strict=True):
            learner = out["logprobs"].tolist()[len(PROMPT) - 1 :]
            # The sampler decodes one token at a time and the trainer scores the
            # whole sequence; in bfloat16 they agree to a few ten-thousandths.
            assert learner == pytest.approx(sampled_logprobs, abs=2e-3), (
                "the trainer must score sampled tokens as the sampler drew them"
            )
        trace += [completions, output.metrics["loss:sum"]]
    return trace


def test_rl_loop_and_isolation(cluster: Cluster) -> None:
    alpha = tinker.ServiceClient(base_url=cluster.url, api_key=cluster.key("alpha"))
    beta = tinker.ServiceClient(base_url=cluster.url, api_key=cluster.key("beta"))

    async def run() -> None:
        interleaved = await asyncio.gather(rl(alpha, 1), rl(beta, 0))
        alone = [await rl(alpha, 1), await rl(beta, 0)]
        assert interleaved == alone, "one org's RL loop changed another org's"
        ours, theirs = interleaved
        assert ours[0] == theirs[0], "both orgs start from the same weights"
        assert ours[4] != theirs[4], "different rewards must train different weights"
        assert ours[4] != ours[0], "each round must sample the weights the last one trained"

    asyncio.run(run())
    # Closing the sessions ends their models, and the trainer drops their state.
    alpha.close("success").result()
    beta.close("success").result()
    wait_for(
        lambda: cluster.metrics(cluster.worker_metrics_url).get("metrl_trainer_models") == 0,
        "the trainer kept the closed sessions' models",
        timeout=20,
    )


def test_random_trainer_kills_keep_the_loss_curve(
    cluster: Cluster, tmp_path: Path, seed: int
) -> None:
    """The trainer dies right after a random step is submitted, once before the
    first auto checkpoint and once after it; the loss curve matches a run without
    kills."""
    rng = random.Random(seed)
    # Auto checkpoints follow steps 20 and 40. A kill at step 21 may land before
    # the checkpoint after step 20 is saved.
    kills = {rng.randrange(1, 20), rng.randrange(22, 45)}
    client = tinker.ServiceClient(base_url=cluster.url, api_key=cluster.key("alpha"))

    async def curve(stack: ExitStack, kill: set[int]) -> list[float]:
        training = await client.create_lora_training_client(base_model=BASE, rank=4, seed=5)
        losses = []
        worker = cluster.worker
        for step in range(1, 46):
            backward = training.forward_backward([DATUM], "cross_entropy")
            update = training.optim_step(SLOW)
            if step in kill:
                worker.kill()
                worker.wait()
                log = stack.enter_context((tmp_path / f"restarted-{step}.log").open("wb"))
                # On the same address, so its registration replaces the dead one.
                worker = spawn(stack, [WORKER], cluster.worker_env, log)
            output, _ = await backward, await update
            losses.append(output.metrics["loss:sum"])
        return losses

    async def run() -> None:
        with ExitStack() as stack:
            expected = await curve(stack, set())
            killed = await curve(stack, kills)
        assert expected[-1] < expected[0], "training must lower the loss"
        # A lost or repeated step moves the rest of the curve far more than this;
        # replay runs the same kernels, so only float noise may differ.
        assert killed == pytest.approx(expected, rel=0, abs=1e-5), (
            f"the loss curve diverged after the trainer died at steps {sorted(kills)}"
        )

    asyncio.run(run())


async def losses(training: tinker.TrainingClient, steps: int) -> list[float]:
    """The loss of each of `steps` training steps."""
    trace = []
    for _ in range(steps):
        backward = training.forward_backward([DATUM], "cross_entropy")
        update = training.optim_step(SLOW)
        output, _ = await backward, await update
        trace.append(output.metrics["loss:sum"])
    return trace


def test_saved_state_resumes_training(cluster: Cluster, tmp_path: Path) -> None:
    """A save before any step holds AdamW's step alone, and one after it every
    moment; a model created from either trains on as the original did, and one
    created without the optimizer state, from a sampler save, or from its
    exported weights uploaded back, starts AdamW over."""
    key = cluster.key("alpha")
    client = tinker.ServiceClient(base_url=cluster.url, api_key=key)
    rest = tinker.RestClient(base_url=cluster.url, api_key=key)

    def upload(file: bytes) -> str:
        """Uploads `file` as an adapter of rank 4 on the base; the checkpoint's
        path."""
        with httpx.Client(base_url=cluster.url, timeout=30) as api:
            started = start_upload(api, {"x-api-key": key}, base=BASE, rank=4)
            put_upload(started, file, tmp_path)
            finished = finish_upload(api, {"x-api-key": key}, started.upload_id)
            return finished.raise_for_status().json()["tinker_path"]

    async def run() -> None:
        original = await client.create_lora_training_client(base_model=BASE, rank=4, seed=5)
        fresh = await original.save_state("fresh")
        expected = await losses(original, 1)
        stepped = await original.save_state("stepped")
        adapter = await original.save_weights_for_sampler("stepped")
        exported = await original.save_weights_external("stepped")
        expected += await losses(original, 3)

        from_fresh = await client.create_training_client_from_state_with_optimizer(fresh.path)
        from_stepped = await client.create_training_client_from_state_with_optimizer(stepped.path)
        weights_only = await client.create_training_client_from_state(stepped.path)
        # The same kernels on the same state, so only float noise may differ.
        assert await losses(from_fresh, 4) == pytest.approx(expected, rel=0, abs=1e-5)
        assert await losses(from_stepped, 3) == pytest.approx(expected[1:], rel=0, abs=1e-5), (
            "a model created from a save must keep AdamW's moments and step"
        )
        restarted = await losses(weights_only, 3)
        assert restarted[0] == pytest.approx(expected[1], rel=0, abs=1e-5), "the weights must load"
        assert restarted[1:] != pytest.approx(expected[2:], rel=0, abs=1e-5), (
            "a model created without the optimizer state must start AdamW over"
        )
        from_adapter = await client.create_training_client_from_state(adapter.path)
        assert await losses(from_adapter, 3) == pytest.approx(restarted, rel=0, abs=1e-5), (
            "a model created from a sampler save must train as one loaded without the optimizer"
        )
        # Finish checks the upload against the modules the engine reports, so
        # its own export must fit them exactly.
        urls = (await rest.get_external_weights_urls(exported.path)).urls
        async with httpx.AsyncClient() as storage:
            response = await storage.get(urls["adapter_model.safetensors"])
        uploaded = await asyncio.to_thread(upload, response.raise_for_status().content)
        from_upload = await client.create_training_client_from_state(uploaded)
        assert await losses(from_upload, 3) == pytest.approx(restarted, rel=0, abs=1e-5), (
            "a model created from an uploaded export must train as one loaded without the optimizer"
        )

    asyncio.run(run())


def test_sampling_and_short_training(cluster: Cluster) -> None:
    client = tinker.ServiceClient(base_url=cluster.url, api_key=cluster.key("alpha"))
    prompt = tinker.ModelInput.from_ints(PROMPT)

    async def run() -> None:
        sampler = await client.create_sampling_client(base_model=BASE)
        training = await client.create_lora_training_client(base_model=BASE, rank=4, seed=5)
        # Only the training client's tokenizer follows the reported
        # `tokenizer_id`; the sampling client's loads the alias itself.
        tokenizer = training.get_tokenizer()
        # A fresh adapter changes nothing, so the trainer's logprobs of the
        # prompt are the base's.
        scored = await sampler.compute_logprobs(prompt)
        output = await training.forward_backward([DATUM], "cross_entropy")
        assert scored[0] is None
        assert output.loss_fn_outputs[0]["logprobs"].tolist() == pytest.approx(scored[1:], abs=1e-3)
        # Inputs this short take MLX attention kernels without a backward pass.
        await training.optim_step(ADAM)
        after = await training.forward([DATUM], "cross_entropy")
        assert after.metrics["loss:sum"] < output.metrics["loss:sum"], "a step must lower the loss"
        assert await sampler.compute_logprobs(prompt) == scored, (
            "a trained model must not change the base other clients sample"
        )

        greedy = tinker.SamplingParams(max_tokens=8, temperature=0)
        tokens = (await sampler.sample(prompt, 1, greedy)).sequences[0].tokens
        stop = next(text for token in tokens[2:] if (text := tokenizer.decode([token])).strip())
        params = tinker.SamplingParams(max_tokens=8, temperature=0, stop=[stop])
        stopped = (await sampler.sample(prompt, 1, params)).sequences[0]
        assert stopped.stop_reason == "stop"
        assert stopped.tokens == tokens[: len(stopped.tokens)], "a stop only cuts the completion"
        assert stop in tokenizer.decode(stopped.tokens)

    asyncio.run(run())


@pytest.mark.parametrize("worker_extra_env", [{"METRL_CACHED_ADAPTERS": "1"}])
def test_sampling_options_cache_and_failed_calls(cluster: Cluster) -> None:
    """Exercises MLX top_k/top_p and token-id/empty stop paths, verifies that a
    failed multi-datum forward_backward or an interleaved forward() leaves
    pending gradients untouched, and checks single-slot adapter cache eviction."""
    client = tinker.ServiceClient(base_url=cluster.url, api_key=cluster.key("alpha"))
    prompt = tinker.ModelInput.from_ints(PROMPT)

    def loads() -> float:
        return cluster.metrics(cluster.worker_metrics_url)['metrl_adapter_loads_total{status="ok"}']

    async def run() -> None:
        sampler = await client.create_sampling_client(base_model=BASE)
        greedy = (
            (await sampler.sample(prompt, 1, tinker.SamplingParams(max_tokens=8, temperature=0)))
            .sequences[0]
            .tokens
        )
        assert len(greedy) == 8

        # Degenerate top_k=1 and tiny top_p collapse to the greedy token with
        # logprob 0, exercising MLX's top_k and nucleus masking kernels.
        for params in (
            tinker.SamplingParams(max_tokens=8, temperature=0.8, top_k=1, seed=1),
            tinker.SamplingParams(max_tokens=8, temperature=0.8, top_p=1e-6, seed=1),
        ):
            seq = (await sampler.sample(prompt, 1, params)).sequences[0]
            assert seq.tokens == greedy
            assert seq.logprobs == pytest.approx([0.0] * len(greedy), abs=1e-5)

        # Non-trivial top_k + top_p must be deterministic for a fixed seed and
        # return finite non-positive logprobs.
        nucleus = tinker.SamplingParams(max_tokens=6, temperature=1.0, top_k=4, top_p=0.8, seed=7)
        first = await sampler.sample(prompt, 2, nucleus)
        again = await sampler.sample(prompt, 2, nucleus)
        assert [(s.tokens, s.logprobs) for s in first.sequences] == [
            (s.tokens, s.logprobs) for s in again.sequences
        ]
        for seq in first.sequences:
            assert seq.logprobs is not None and len(seq.logprobs) == len(seq.tokens)
            assert all(lp <= 1e-5 for lp in seq.logprobs)

        # Token-id stop cuts at that exact token; empty stop list disables EOS.
        stop_id = greedy[3]
        by_id = (
            await sampler.sample(
                prompt, 1, tinker.SamplingParams(max_tokens=8, temperature=0, stop=[stop_id])
            )
        ).sequences[0]
        assert by_id.stop_reason == "stop"
        assert by_id.tokens == greedy[:4]
        no_stop = (
            await sampler.sample(
                prompt, 1, tinker.SamplingParams(max_tokens=8, temperature=0, stop=[])
            )
        ).sequences[0]
        assert no_stop.stop_reason == "length"
        assert no_stop.tokens == greedy

        # Out-of-vocabulary prompt token is rejected as a user error.
        with pytest.raises(tinker.RequestFailedError) as sample_err:
            await sampler.sample(
                tinker.ModelInput.from_ints([*PROMPT, 999_999]),
                1,
                tinker.SamplingParams(max_tokens=2),
            )
        assert sample_err.value.category == tinker.types.RequestErrorCategory.User

        # Protocol state preservation: an interleaved forward() and a multi-
        # datum forward_backward whose second datum raises ValueError must not
        # alter the pending gradients accumulated from the first pass.
        model = await client.create_lora_training_client(base_model=BASE, rank=4, seed=5)
        reference = await client.create_lora_training_client(base_model=BASE, rank=4, seed=5)
        bad_datum = tinker.Datum(
            model_input=tinker.ModelInput.from_ints(PROMPT[:-1]),
            loss_fn_inputs={
                "target_tokens": tinker.TensorData(
                    data=[999_999] * (len(PROMPT) - 1), dtype="int64"
                ),
                "weights": tinker.TensorData(data=[1.0] * (len(PROMPT) - 1), dtype="float32"),
            },
        )
        await model.forward_backward([DATUM], "cross_entropy")
        await model.forward([DATUM], "cross_entropy")
        with pytest.raises(tinker.RequestFailedError) as train_err:
            await model.forward_backward([DATUM, bad_datum], "cross_entropy")
        assert train_err.value.category == tinker.types.RequestErrorCategory.User
        await model.optim_step(ADAM)
        actual = await model.forward([DATUM], "cross_entropy")

        await reference.forward_backward([DATUM], "cross_entropy")
        await reference.optim_step(ADAM)
        expected = await reference.forward([DATUM], "cross_entropy")
        assert actual.metrics["loss:sum"] == pytest.approx(expected.metrics["loss:sum"], abs=1e-5)
        assert actual.loss_fn_outputs[0]["logprobs"].tolist() == pytest.approx(
            expected.loss_fn_outputs[0]["logprobs"].tolist(), abs=1e-5
        )

        # Single-slot adapter cache evicts A when B loads and reloads A with
        # identical outputs.
        adapter_a = await model.save_weights_and_get_sampling_client()
        await model.forward_backward([DATUM], "cross_entropy")
        await model.optim_step(ADAM)
        adapter_b = await model.save_weights_and_get_sampling_client()

        probe = tinker.SamplingParams(max_tokens=6, temperature=0)
        a_first = (await adapter_a.sample(prompt, 1, probe)).sequences[0].tokens
        b_tokens = (await adapter_b.sample(prompt, 1, probe)).sequences[0].tokens
        a_reloaded = (await adapter_a.sample(prompt, 1, probe)).sequences[0].tokens
        assert loads() == 3, "single-slot cache did not evict and reload the first adapter"
        assert a_reloaded == a_first, "reloaded adapter sampled different tokens"
        assert b_tokens != a_first, "trained adapter B did not differ from adapter A"

    asyncio.run(run())
