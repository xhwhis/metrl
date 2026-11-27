"""The flows of `test_training` and `test_sampling` on the MLX engine with a
tiny Qwen3. Left out of the default run; `just test-mlx` runs it on macOS."""

import asyncio
import random
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import pytest
import tinker
from conftest import WORKER, Cluster, spawn, wait_for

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


def test_saved_state_resumes_training(cluster: Cluster) -> None:
    """A save before any step holds AdamW's step alone, and one after it every
    moment; a model created from either trains on as the original did, and one
    created without the optimizer state starts AdamW over."""
    client = tinker.ServiceClient(base_url=cluster.url, api_key=cluster.key("alpha"))

    async def run() -> None:
        original = await client.create_lora_training_client(base_model=BASE, rank=4, seed=5)
        fresh = await original.save_state("fresh")
        expected = await losses(original, 1)
        stepped = await original.save_state("stepped")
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
