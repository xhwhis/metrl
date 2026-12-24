"""The flows of `test_training`, `test_checkpoints`, and `test_sampling` on the
MLX engine with a tiny Qwen3. Left out of the default run; `just test-mlx` runs
it on macOS."""

import asyncio
import json
import math
import random
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import httpx
import numpy as np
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
def max_context_length() -> int | None:
    """Optional `max_context_length` override for the MLX base."""
    return None


@pytest.fixture
def worker_config(tmp_path: Path, max_context_length: int | None) -> Path:
    lines = [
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
    if max_context_length is not None:
        lines.append(f"max_context_length = {max_context_length}")
    path = tmp_path / "worker.toml"
    path.write_text("\n".join(lines))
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
        exported_bytes = response.raise_for_status().content
        uploaded = await asyncio.to_thread(upload, exported_bytes)
        from_upload = await client.create_training_client_from_state(uploaded)
        assert await losses(from_upload, 3) == pytest.approx(restarted, rel=0, abs=1e-5), (
            "a model created from an uploaded export must train as one loaded without the optimizer"
        )

        # Convert the exported F32 adapter to BF16 and verify external upload,
        # trainer load, sampler export, and sampler scoring all work end to end.
        hdr_len = int.from_bytes(exported_bytes[:8], "little")
        f32_header = json.loads(exported_bytes[8 : 8 + hdr_len])
        f32_body = exported_bytes[8 + hdr_len :]
        bf16_header: dict[str, object] = {}
        bf16_chunks: list[bytes] = []
        bf16_off = 0
        for name, info in f32_header.items():
            if name == "__metadata__":
                bf16_header[name] = info
                continue
            start, end = info["data_offsets"]
            u32 = np.frombuffer(f32_body[start:end], dtype=np.uint32)
            # Round-to-nearest-even FP32 -> BF16.
            rounding = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
            bf16 = ((u32 + rounding) >> np.uint32(16)).astype(np.uint16)
            raw = bf16.tobytes()
            bf16_header[name] = {
                "dtype": "BF16",
                "shape": info["shape"],
                "data_offsets": [bf16_off, bf16_off + len(raw)],
            }
            bf16_off += len(raw)
            bf16_chunks.append(raw)
        bf16_hdr_raw = json.dumps(bf16_header).encode()
        bf16_file = len(bf16_hdr_raw).to_bytes(8, "little") + bf16_hdr_raw + b"".join(bf16_chunks)
        uploaded_bf16 = await asyncio.to_thread(upload, bf16_file)
        from_bf16 = await client.create_training_client_from_state(uploaded_bf16)
        # Save for sampling before `losses()` runs `optim_step` on `from_bf16`.
        bf16_adapter = await from_bf16.save_weights_for_sampler("bf16_stepped")
        assert (await losses(from_bf16, 1))[0] == pytest.approx(restarted[0], rel=0, abs=5e-3), (
            "a BF16 uploaded adapter must load into MLX within BF16 rounding tolerance"
        )
        prompt = tinker.ModelInput.from_ints(PROMPT)
        f32_sampler = await client.create_sampling_client(model_path=adapter.path)
        bf16_sampler = await client.create_sampling_client(model_path=bf16_adapter.path)
        f32_scored = await f32_sampler.compute_logprobs(prompt)
        bf16_scored = await bf16_sampler.compute_logprobs(prompt)
        assert bf16_scored[0] is None, "prompt logprobs must leave the first token unscored"
        assert bf16_scored[1:] == pytest.approx(f32_scored[1:], rel=0, abs=5e-3), (
            "a BF16 uploaded adapter must score on the MLX sampler within BF16 rounding tolerance"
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


def test_mlx_rl_losses_and_2d_cross_entropy(cluster: Cluster) -> None:
    """MLX autograd and wire behavior for `ppo`, `cispo`, `dro`, `gspo`, and
    2-D `(N, K)` `cross_entropy` (dense and sparse CSR)."""
    key = cluster.key("mlx-losses")

    async def run() -> None:
        client = tinker.ServiceClient(base_url=cluster.url, api_key=key)
        model_input = tinker.ModelInput.from_ints(PROMPT[:-1])
        targets = PROMPT[1:]
        n = len(targets)

        # Measure initial logprobs on a seed-7 model.
        ppo_model = await client.create_lora_training_client(base_model=BASE, rank=4, seed=7)
        cispo_model = await client.create_lora_training_client(base_model=BASE, rank=4, seed=7)
        probe_out = await ppo_model.forward([DATUM], "cross_entropy")
        lp = probe_out.loss_fn_outputs[0]["logprobs"].tolist()

        # Off-policy ratio = exp(0.5) ~= 1.649 > high (1.2) with positive
        # advantages: PPO's min selects the constant clipped branch so its
        # gradient is identically zero, whereas CISPO keeps the detached clipped
        # ratio * logprob * advantage and moves the weights upward.
        clipped_datum = tinker.Datum(
            model_input=model_input,
            loss_fn_inputs={
                "target_tokens": tinker.TensorData(data=targets, dtype="int64"),
                "logprobs": tinker.TensorData(data=[v - 0.5 for v in lp], dtype="float32"),
                "advantages": tinker.TensorData(data=[1.0] * n, dtype="float32"),
            },
        )
        await ppo_model.forward_backward(
            [clipped_datum],
            "ppo",
            loss_fn_config={"clip_low_threshold": 0.8, "clip_high_threshold": 1.2},
        )
        await ppo_model.optim_step(ADAM)
        after_ppo = (
            (await ppo_model.forward([DATUM], "cross_entropy"))
            .loss_fn_outputs[0]["logprobs"]
            .tolist()
        )
        assert after_ppo == pytest.approx(lp, abs=1e-5)

        await cispo_model.forward_backward(
            [clipped_datum],
            "cispo",
            loss_fn_config={"clip_low_threshold": 0.0, "clip_high_threshold": 1.2},
        )
        await cispo_model.optim_step(ADAM)
        after_cispo = (
            (await cispo_model.forward([DATUM], "cross_entropy"))
            .loss_fn_outputs[0]["logprobs"]
            .tolist()
        )
        assert sum(after_cispo) > sum(lp) + 1e-2

        # Unclipped CISPO (ratio = 1.0 inside [0, 4] with lp < -1 and adv > 0):
        # with `stop_gradient` the gradient w.r.t. logprobs is +1.0 (pushing
        # logprobs up); without `stop_gradient` it would be 1 + lp < 0 (down).
        cispo_unclipped = await client.create_lora_training_client(base_model=BASE, rank=4, seed=7)
        assert all(v < -2.0 for v in lp), f"expected negative base logprobs, got {lp}"
        unclipped_datum = tinker.Datum(
            model_input=model_input,
            loss_fn_inputs={
                "target_tokens": tinker.TensorData(data=targets, dtype="int64"),
                "logprobs": tinker.TensorData(data=lp, dtype="float32"),
                "advantages": tinker.TensorData(data=[1.0] * n, dtype="float32"),
            },
        )
        await cispo_unclipped.forward_backward([unclipped_datum], "cispo")
        await cispo_unclipped.optim_step(ADAM)
        after_unclipped = (
            (await cispo_unclipped.forward([DATUM], "cross_entropy"))
            .loss_fn_outputs[0]["logprobs"]
            .tolist()
        )
        assert sum(after_unclipped) > sum(lp) + 1e-2

        # Extreme off-policy log-ratio (> 88.7, float32 exp overflow) paired
        # with positive and zero advantages must keep both loss and gradients
        # finite (never poisoning weights with NaN through VJP).
        overflow_ppo = tinker.Datum(
            model_input=model_input,
            loss_fn_inputs={
                "target_tokens": tinker.TensorData(data=targets, dtype="int64"),
                "logprobs": tinker.TensorData(data=[v - 100.0 for v in lp], dtype="float32"),
                "advantages": tinker.TensorData(data=[1.0, 0.0, 0.5], dtype="float32"),
            },
        )
        overflow_ppo_out = await ppo_model.forward_backward([overflow_ppo], "ppo")
        assert math.isfinite(overflow_ppo_out.metrics["loss:sum"])
        await ppo_model.optim_step(ADAM)
        after_overflow_ppo = (
            (await ppo_model.forward([DATUM], "cross_entropy"))
            .loss_fn_outputs[0]["logprobs"]
            .tolist()
        )
        assert all(math.isfinite(v) for v in after_overflow_ppo)
        assert after_overflow_ppo == pytest.approx(lp, abs=1e-5)

        overflow_gspo_model = await client.create_lora_training_client(
            base_model=BASE, rank=4, seed=7
        )
        overflow_gspo = tinker.Datum(
            model_input=model_input,
            loss_fn_inputs={
                "target_tokens": tinker.TensorData(data=targets, dtype="int64"),
                "logprobs": tinker.TensorData(data=[v - 100.0 for v in lp], dtype="float32"),
                "advantages": tinker.TensorData(data=[0.0, 1.0, 0.5], dtype="float32"),
                "sequence_ratio_mask": tinker.TensorData(data=[0.0, 1.0, 1.0], dtype="float32"),
            },
        )
        overflow_gspo_out = await overflow_gspo_model.forward_backward([overflow_gspo], "gspo")
        assert math.isfinite(overflow_gspo_out.metrics["loss:sum"])
        await overflow_gspo_model.optim_step(ADAM)
        after_overflow_gspo = (
            (await overflow_gspo_model.forward([DATUM], "cross_entropy"))
            .loss_fn_outputs[0]["logprobs"]
            .tolist()
        )
        assert all(math.isfinite(v) for v in after_overflow_gspo)
        assert after_overflow_gspo == pytest.approx(lp, abs=1e-5)

        # DRO with zero advantages reduces to 0.5 * beta * sum((lp - q)^2), so
        # stepping pulls learner logprobs toward `q` and lowers the DRO loss.
        dro_model = await client.create_lora_training_client(base_model=BASE, rank=4, seed=7)
        q_target = [v - 1.0 for v in lp]
        dro_datum = tinker.Datum(
            model_input=model_input,
            loss_fn_inputs={
                "target_tokens": tinker.TensorData(data=targets, dtype="int64"),
                "logprobs": tinker.TensorData(data=q_target, dtype="float32"),
                "advantages": tinker.TensorData(data=[0.0] * n, dtype="float32"),
            },
        )
        dro_before = await dro_model.forward_backward(
            [dro_datum], "dro", loss_fn_config={"beta": 1.0}
        )
        await dro_model.optim_step(ADAM)
        dro_after = await dro_model.forward([dro_datum], "dro", loss_fn_config={"beta": 1.0})
        assert dro_after.metrics["loss:sum"] < dro_before.metrics["loss:sum"]

        # GSPO with 2 datums: one inside the clip range (with an unmasked
        # large-shift prompt token ignored) and one outside.
        gspo_model = await client.create_lora_training_client(base_model=BASE, rank=4, seed=7)
        gspo_in = tinker.Datum(
            model_input=model_input,
            loss_fn_inputs={
                "target_tokens": tinker.TensorData(data=targets, dtype="int64"),
                "logprobs": tinker.TensorData(data=[lp[0] - 5.0, lp[1], lp[2]], dtype="float32"),
                "advantages": tinker.TensorData(data=[0.0, 1.0, 1.0], dtype="float32"),
                "sequence_ratio_mask": tinker.TensorData(data=[0.0, 1.0, 1.0], dtype="float32"),
            },
        )
        gspo_out_datum = tinker.Datum(
            model_input=model_input,
            loss_fn_inputs={
                "target_tokens": tinker.TensorData(data=targets, dtype="int64"),
                "logprobs": tinker.TensorData(
                    data=[lp[0] + 4.0, lp[1] - 0.1, lp[2] - 0.1], dtype="float32"
                ),
                "advantages": tinker.TensorData(data=[0.0, 1.0, 1.0], dtype="float32"),
                "sequence_ratio_mask": tinker.TensorData(data=[0.0, 1.0, 1.0], dtype="float32"),
            },
        )
        # Clipped GSPO alone (ratio > high, adv > 0) has zero gradient;
        # pairing it with an unclipped sequence reports clipped_fraction=0.5 and updates weights.
        await gspo_model.forward_backward([gspo_out_datum], "gspo")
        await gspo_model.optim_step(ADAM)
        assert (await gspo_model.forward([DATUM], "cross_entropy")).loss_fn_outputs[0][
            "logprobs"
        ].tolist() == pytest.approx(lp, abs=1e-5)

        gspo_before = await gspo_model.forward_backward([gspo_in, gspo_out_datum], "gspo")
        assert gspo_before.metrics["gspo_clipped_fraction:mean"] == pytest.approx(0.5, abs=1e-6)
        assert gspo_before.metrics["gspo_sequence_log_ratio:mean"] == pytest.approx(0.05, abs=1e-4)
        await gspo_model.optim_step(ADAM)
        gspo_after = await gspo_model.forward([DATUM], "cross_entropy")
        assert gspo_after.loss_fn_outputs[0]["logprobs"].tolist() != pytest.approx(lp, abs=1e-4)

        # 2-D (N, K) cross_entropy distillation: dense and sparse CSR match,
        # and an optim_step lowers the 2-D loss.
        distill_model = await client.create_lora_training_client(base_model=BASE, rank=4, seed=7)
        k_targets = [
            [targets[0], 1, 2],
            [0, targets[1], 0],
            [3, 0, targets[2]],
        ]
        k_weights = [
            [0.7, 0.2, 0.1],
            [0.0, 1.0, 0.0],
            [0.3, 0.0, 0.7],
        ]
        dense_2d = tinker.Datum(
            model_input=model_input,
            loss_fn_inputs={
                "target_tokens": tinker.TensorData(
                    data=[v for row in k_targets for v in row], dtype="int64", shape=[n, 3]
                ),
                "weights": tinker.TensorData(
                    data=[v for row in k_weights for v in row], dtype="float32", shape=[n, 3]
                ),
            },
        )
        sparse_2d = tinker.Datum(
            model_input=model_input,
            loss_fn_inputs={
                "target_tokens": tinker.TensorData(
                    data=[targets[0], 1, 2, targets[1], 3, targets[2]],
                    dtype="int64",
                    shape=[n, 3],
                    sparse_crow_indices=[0, 3, 4, 6],
                    sparse_col_indices=[0, 1, 2, 1, 0, 2],
                ),
                "weights": tinker.TensorData(
                    data=[0.7, 0.2, 0.1, 1.0, 0.3, 0.7],
                    dtype="float32",
                    shape=[n, 3],
                    sparse_crow_indices=[0, 3, 4, 6],
                    sparse_col_indices=[0, 1, 2, 1, 0, 2],
                ),
            },
        )
        dense_before = await distill_model.forward([dense_2d], "cross_entropy")
        sparse_before = await distill_model.forward([sparse_2d], "cross_entropy")
        assert dense_before.loss_fn_outputs[0]["logprobs"].shape == [n, 3]
        assert sparse_before.loss_fn_outputs[0]["logprobs"].shape == [n, 3]
        assert sparse_before.loss_fn_outputs[0]["logprobs"].data == pytest.approx(
            dense_before.loss_fn_outputs[0]["logprobs"].data, abs=1e-5
        )
        assert sparse_before.metrics["loss:sum"] == pytest.approx(
            dense_before.metrics["loss:sum"], abs=1e-4
        )
        await distill_model.forward_backward([sparse_2d], "cross_entropy")
        await distill_model.optim_step(ADAM)
        distill_after = await distill_model.forward([dense_2d], "cross_entropy")
        assert distill_after.metrics["loss:sum"] < dense_before.metrics["loss:sum"]

    asyncio.run(run())

    # Regression checks for MLX log-space surrogate numerics hard to trigger
    # through the API: GSPO small `log_ratio` precision with large-magnitude
    # `logprobs`, and NaN `logprobs` propagation instead of silent clipping.
    from typing import cast

    import mlx.core as mx
    from metrl.engines.mlx import loss as mlx_loss

    lp_large = mx.full((100,), -100000.0, dtype=mx.float32)
    old_lp = mx.array([-100000.0 - 0.1] + [-100000.0] * 99, dtype=mx.float32)
    gspo_inputs = {
        "logprobs": old_lp,
        "advantages": mx.ones((100,), dtype=mx.float32),
        "sequence_ratio_mask": mx.ones((100,), dtype=mx.float32),
    }
    gspo_spec = mlx_loss.Gspo(0.8, math.exp(5e-4))
    gspo_val, gspo_lr = mlx_loss.evaluate(gspo_spec, lp_large, gspo_inputs)
    gspo_grad = mx.grad(lambda x: mlx_loss.evaluate(gspo_spec, x, gspo_inputs)[0])(lp_large)
    assert cast(float, gspo_lr.item()) > 5e-4
    assert cast(float, gspo_val.item()) == pytest.approx(-100.0 * math.exp(5e-4), abs=1e-3)
    assert cast(float, mx.abs(gspo_grad).max().item()) == 0.0

    nan_loss, _ = mlx_loss.evaluate(
        mlx_loss.Ppo(0.8, 1.2),
        mx.array([math.nan, -1.0], dtype=mx.float32),
        {
            "logprobs": mx.array([-1.0, -1.0], dtype=mx.float32),
            "advantages": mx.array([1.0, 1.0], dtype=mx.float32),
        },
    )
    assert math.isnan(cast(float, nan_loss.item()))


def test_mlx_sampling_extensions(cluster: Cluster) -> None:
    """MLX sampler supports top-k prompt/sample logprobs, prompt_logprobs_last_n,
    dense and sparse CSR target_prompt_logprobs, prompt_alt_tokens_k, and
    max_tokens > 256, matching compute_logprobs on the same tiny Qwen3."""
    key = cluster.key("alpha")

    async def run() -> None:
        client = tinker.ServiceClient(base_url=cluster.url, api_key=key)
        sampler = await client.create_sampling_client(base_model=BASE)
        prompt_tokens = [10, 20, 30, 40, 50]
        prompt = tinker.ModelInput.from_ints(prompt_tokens)

        full = await sampler.sample(
            prompt,
            1,
            tinker.SamplingParams(max_tokens=4, temperature=0),
            include_prompt_logprobs=True,
            topk_prompt_logprobs=4,
            topk_sample_logprobs=3,
        )
        assert full.prompt_logprobs is not None and full.prompt_logprobs[0] is None
        assert full.topk_prompt_logprobs is not None and full.topk_prompt_logprobs[0] is None
        seq = full.sequences[0]
        assert seq.logprobs == [0.0] * len(seq.tokens)
        assert seq.topk_logprobs is not None and len(seq.topk_logprobs) == len(seq.tokens)
        scored_full = await sampler.compute_logprobs(
            tinker.ModelInput.from_ints([*prompt_tokens, *seq.tokens])
        )
        for step, (tok, entries) in enumerate(zip(seq.tokens, seq.topk_logprobs, strict=True)):
            assert entries is not None and len(entries) == 3
            assert entries[0][0] == tok
            assert entries[0][1] == pytest.approx(scored_full[len(prompt_tokens) + step], abs=1e-4)

        # prompt_logprobs_last_n + dense and sparse CSR target_prompt_logprobs + alt tokens.
        dense_target = tinker.TensorData(
            data=[-1, 15, -1, -1, 25, -1, prompt_tokens[4], -1],
            dtype="int64",
            shape=[len(prompt_tokens) - 1, 2],
        )
        sparse_target = tinker.TensorData(
            data=[15, 25, prompt_tokens[4]],
            dtype="int64",
            shape=[len(prompt_tokens) - 1, 2],
            sparse_crow_indices=[0, 1, 1, 2, 3],
            sparse_col_indices=[1, 0, 0],
        )
        dense_res = await sampler.sample(
            prompt,
            1,
            tinker.SamplingParams(max_tokens=1, temperature=0),
            include_prompt_logprobs=True,
            topk_prompt_logprobs=3,
            prompt_logprobs_last_n=2,
            target_prompt_logprobs=dense_target,
            prompt_alt_tokens_k=3,
        )
        sparse_res = await sampler.sample(
            prompt,
            1,
            tinker.SamplingParams(max_tokens=1, temperature=1.0, seed=5),
            target_prompt_logprobs=sparse_target,
            prompt_alt_tokens_k=3,
        )
        assert dense_res.prompt_logprobs is not None
        assert dense_res.prompt_logprobs[:3] == [None, None, None]
        assert dense_res.prompt_logprobs[3:] == pytest.approx(full.prompt_logprobs[3:], abs=1e-4)
        assert dense_res.topk_prompt_logprobs is not None
        assert dense_res.topk_prompt_logprobs[:3] == [None, None, None]

        last_n_lps = await sampler.compute_logprobs(prompt, prompt_logprobs_last_n=2)
        assert last_n_lps[:3] == [None, None, None]
        assert last_n_lps[3:] == pytest.approx(full.prompt_logprobs[3:], abs=1e-4)

        assert dense_res.target_prompt_logprobs is not None
        assert sparse_res.target_prompt_logprobs is not None
        dense_vals = dense_res.target_prompt_logprobs.data
        assert dense_vals[0] == 0.0 and dense_vals[2] == 0.0 and dense_vals[7] == 0.0
        assert sparse_res.target_prompt_logprobs.sparse_crow_indices == [0, 1, 1, 2, 3]
        assert sparse_res.target_prompt_logprobs.sparse_col_indices == [1, 0, 0]
        assert sparse_res.target_prompt_logprobs.data == pytest.approx(
            [dense_vals[1], dense_vals[4], dense_vals[6]], abs=1e-4
        )
        cand0 = await sampler.compute_logprobs(tinker.ModelInput.from_ints([10, 15]))
        assert dense_vals[1] == pytest.approx(cand0[1], abs=1e-4)
        assert dense_vals[6] == pytest.approx(full.prompt_logprobs[4], abs=1e-4)

        assert dense_res.prompt_alt_tokens is not None
        assert dense_res.prompt_alt_tokens.tokens.shape == [len(prompt_tokens) - 1, 3]
        assert sparse_res.prompt_alt_tokens is not None
        assert sparse_res.prompt_alt_tokens.tokens.shape == [len(prompt_tokens) - 1, 3]
        alt_tok = int(sparse_res.prompt_alt_tokens.tokens.data[0])
        alt_scored = await sampler.compute_logprobs(tinker.ModelInput.from_ints([10, alt_tok]))
        assert sparse_res.prompt_alt_tokens.logprobs.data[0] == pytest.approx(
            alt_scored[1], abs=1e-4
        )

        # Requesting `prompt_alt_tokens_k` at temperature != 1.0 must return
        # raw model logprobs without perturbing the RNG of sampled tokens.
        seeded_params = tinker.SamplingParams(max_tokens=6, temperature=0.5, seed=13)
        plain_seeded = await sampler.sample(prompt, 1, seeded_params)
        alt_seeded = await sampler.sample(prompt, 1, seeded_params, prompt_alt_tokens_k=3)
        assert alt_seeded.sequences[0].tokens == plain_seeded.sequences[0].tokens
        assert alt_seeded.prompt_alt_tokens is not None
        temp_alt_tok = int(alt_seeded.prompt_alt_tokens.tokens.data[0])
        temp_alt_scored = await sampler.compute_logprobs(
            tinker.ModelInput.from_ints([10, temp_alt_tok])
        )
        assert alt_seeded.prompt_alt_tokens.logprobs.data[0] == pytest.approx(
            temp_alt_scored[1], abs=1e-4
        )

        # Single-token prompt with prompt_logprobs, topk_prompt_logprobs, and
        # prompt_alt_tokens_k has 0 scored positions and must return [None] and
        # an empty [0, k] alt tensor without crashing MLX.
        one_tok = await sampler.sample(
            tinker.ModelInput.from_ints([10]),
            1,
            tinker.SamplingParams(max_tokens=2, temperature=0),
            include_prompt_logprobs=True,
            topk_prompt_logprobs=3,
            prompt_alt_tokens_k=2,
        )
        assert one_tok.prompt_logprobs == [None]
        assert one_tok.topk_prompt_logprobs == [None]
        assert one_tok.prompt_alt_tokens is not None
        assert one_tok.prompt_alt_tokens.tokens.shape == [0, 2]
        assert one_tok.prompt_alt_tokens.tokens.data == []
        assert one_tok.prompt_alt_tokens.logprobs.shape == [0, 2]
        assert one_tok.prompt_alt_tokens.logprobs.data == []

        # max_tokens > 256 succeeds (disable EOS stop so all 260 tokens emit).
        long_res = await sampler.sample(
            prompt, 1, tinker.SamplingParams(max_tokens=260, temperature=0, stop=[])
        )
        assert len(long_res.sequences[0].tokens) == 260

    asyncio.run(run())


def test_mlx_lora_layer_selection(cluster: Cluster, tmp_path: Path) -> None:
    """MLX adapts only the requested `train_attn`, `train_mlp`, and
    `train_unembed` module groups: exported PEFT adapters contain only those
    tensors, shared-base sampling matches trainer logprobs, and state/external
    resumption preserves the layer selection."""
    key = cluster.key("alpha")
    headers = {"x-api-key": key}
    client = tinker.ServiceClient(base_url=cluster.url, api_key=key)
    rest = tinker.RestClient(base_url=cluster.url, api_key=key)
    prompt = tinker.ModelInput.from_ints(PROMPT)

    async def run() -> None:
        base_sampler = await client.create_sampling_client(base_model=BASE)
        base_lps = await base_sampler.compute_logprobs(prompt)

        full = await client.create_lora_training_client(base_model=BASE, rank=4, seed=5)
        attn = await client.create_lora_training_client(
            base_model=BASE,
            rank=4,
            seed=5,
            train_attn=True,
            train_mlp=False,
            train_unembed=False,
        )
        mlp = await client.create_lora_training_client(
            base_model=BASE,
            rank=4,
            seed=5,
            train_attn=False,
            train_mlp=True,
            train_unembed=False,
        )

        # Fresh partial adapters leave base behavior unchanged.
        attn_init = await attn.forward([DATUM], "cross_entropy")
        assert attn_init.loss_fn_outputs[0]["logprobs"].tolist() == pytest.approx(
            base_lps[1:], abs=1e-3
        )

        # Step all three; each lowers loss and diverges from the others.
        stepped_lps: list[list[float]] = []
        for model in (full, attn, mlp):
            before = await model.forward_backward([DATUM], "cross_entropy")
            await model.optim_step(ADAM)
            after = await model.forward([DATUM], "cross_entropy")
            assert after.metrics["loss:sum"] < before.metrics["loss:sum"]
            stepped_lps.append(after.loss_fn_outputs[0]["logprobs"].tolist())
        assert stepped_lps[1] != pytest.approx(stepped_lps[0], abs=1e-4)
        assert stepped_lps[2] != pytest.approx(stepped_lps[0], abs=1e-4)
        assert stepped_lps[1] != pytest.approx(stepped_lps[2], abs=1e-4)

        state_ckpt = await attn.save_state("mlx-attn-state")
        sampler_ckpt = await attn.save_weights_for_sampler("mlx-attn-sampler")
        external_ckpt = await attn.save_weights_external("mlx-attn-ext")

        for path in (state_ckpt.path, sampler_ckpt.path, external_ckpt.path):
            info = await rest.get_weights_info_by_tinker_path(path)
            assert (info.lora_rank, info.train_attn, info.train_mlp, info.train_unembed) == (
                4,
                True,
                False,
                False,
            )

        # Exported PEFT files contain only attention projections, no MLP or lm_head.
        urls = (await rest.get_external_weights_urls(external_ckpt.path)).urls
        async with httpx.AsyncClient() as storage:
            files = {
                name: (await storage.get(url)).raise_for_status().content
                for name, url in urls.items()
            }
        config = json.loads(files["adapter_config.json"])
        assert config["target_modules"] == ["q_proj", "k_proj", "v_proj", "o_proj"], config
        adapter_bytes = files["adapter_model.safetensors"]
        header_len = int.from_bytes(adapter_bytes[:8], "little")
        header = json.loads(adapter_bytes[8 : 8 + header_len])
        tensor_names = [k for k in header if k != "__metadata__"]
        assert tensor_names
        for tensor_name in tensor_names:
            assert any(
                f".{proj}.lora_" in tensor_name for proj in ("q_proj", "k_proj", "v_proj", "o_proj")
            ), f"unexpected non-attn tensor exported: {tensor_name}"

        # Sampling the partial adapter on the shared resident base matches the
        # trainer and leaves the bare base untouched.
        attn_sampler = await client.create_sampling_client(model_path=sampler_ckpt.path)
        sampled_lps = await attn_sampler.compute_logprobs(prompt)
        assert sampled_lps[1:] == pytest.approx(stepped_lps[1], abs=2e-3)
        assert await base_sampler.compute_logprobs(prompt) == base_lps

        # State resumption with optimizer and external upload resumption both work.
        expected_tail = await losses(attn, 2)
        resumed = await client.create_training_client_from_state_with_optimizer(state_ckpt.path)
        assert await losses(resumed, 2) == pytest.approx(expected_tail, rel=0, abs=1e-5)

        def upload_partial() -> str:
            with httpx.Client(base_url=cluster.url, timeout=30) as api:
                started = start_upload(
                    api,
                    headers,
                    base=BASE,
                    rank=4,
                    train_attn=True,
                    train_mlp=False,
                    train_unembed=False,
                )
                put_upload(started, adapter_bytes, tmp_path)
                finished = finish_upload(api, headers, started.upload_id).raise_for_status()
                return str(finished.json()["tinker_path"])

        uploaded = await asyncio.to_thread(upload_partial)
        from_upload = await client.create_training_client_from_state(uploaded)
        from_adapter = await client.create_training_client_from_state(sampler_ckpt.path)
        assert await losses(from_upload, 2) == pytest.approx(
            await losses(from_adapter, 2), rel=0, abs=1e-5
        )

    asyncio.run(run())


# 1024 spans two 512-token MLX prefill chunks without hitting tiny-Qwen3's
# 40960 `max_position_embeddings` O(L^2) CPU prefill cost on macOS CI runners.
@pytest.mark.parametrize("max_context_length", [1024])
def test_mlx_forward_backward_custom_and_max_tokens_none(cluster: Cluster) -> None:
    """Two-phase `forward_backward_custom` protocol descends a nonlinear
    objective with mixed-sign `dC/dlogprobs` on real MLX LoRA weights, and
    `max_tokens=None` generates up to `max_context_length - len(prompt)` or
    stops early on a stop token."""
    key = cluster.key("mlx-custom")

    async def run() -> None:
        client = tinker.ServiceClient(base_url=cluster.url, api_key=key)
        training = await client.create_lora_training_client(base_model=BASE, rank=8, seed=17)

        tokens = PROMPT
        model_input = tinker.ModelInput.from_ints(tokens[:-1])
        targets = tokens[1:]
        n = len(targets)

        zero_datum = tinker.Datum(
            model_input=model_input,
            loss_fn_inputs={
                "target_tokens": tinker.TensorData(data=targets, dtype="int64"),
                "weights": tinker.TensorData(data=[0.0] * n, dtype="float32"),
            },
        )
        init = await training.forward([zero_datum], "cross_entropy")
        init_lp = [float(x) for x in init.loss_fn_outputs[0]["logprobs"].tolist()]
        # Push even positions up and odd positions down so dC/dlogprobs has mixed signs.
        target_lp = [v + (0.5 if i % 2 == 0 else -0.5) for i, v in enumerate(init_lp)]

        def custom_loss(lps: list[float]) -> float:
            return 0.5 * sum((v - t) ** 2 for v, t in zip(lps, target_lp, strict=True))

        initial_cost = custom_loss(init_lp)
        assert initial_cost > 0.0

        current_lp = init_lp
        for _ in range(4):
            grad = [v - t for v, t in zip(current_lp, target_lp, strict=True)]
            weights = [-g for g in grad]
            step_datum = tinker.Datum(
                model_input=model_input,
                loss_fn_inputs={
                    "target_tokens": tinker.TensorData(data=targets, dtype="int64"),
                    "weights": tinker.TensorData(data=weights, dtype="float32"),
                },
            )
            fb = await training.forward_backward([step_datum], "cross_entropy")
            expected_surrogate = sum(-w * v for w, v in zip(weights, current_lp, strict=True))
            assert fb.metrics["loss:sum"] == pytest.approx(expected_surrogate, rel=1e-4, abs=1e-4)
            await training.optim_step(tinker.AdamParams(learning_rate=1e-2))
            after = await training.forward([zero_datum], "cross_entropy")
            current_lp = [float(x) for x in after.loss_fn_outputs[0]["logprobs"].tolist()]

        assert custom_loss(current_lp) < initial_cost * 0.8, (
            f"signed-weight custom backward did not reduce nonlinear cost: "
            f"{initial_cost:.4f} -> {custom_loss(current_lp):.4f}"
        )

        # MLX `max_tokens=None`: stops early on stop token and caps at
        # `max_context_length - len(prompt)` when near the context window.
        rest = tinker.RestClient(base_url=cluster.url, api_key=key)
        caps = await rest.get_server_capabilities()
        base_cap = next(m for m in caps.supported_models if m.model_name == BASE)
        max_ctx = base_cap.max_context_length
        assert max_ctx == 1024

        sampler = await client.create_sampling_client(base_model=BASE)
        prompt = tinker.ModelInput.from_ints(PROMPT)
        greedy = await sampler.sample(
            prompt, 1, tinker.SamplingParams(max_tokens=8, temperature=0, stop=[])
        )
        stop_tok = greedy.sequences[0].tokens[2]
        stopped = await sampler.sample(
            prompt, 1, tinker.SamplingParams(max_tokens=None, temperature=0, stop=[stop_tok])
        )
        assert stopped.sequences[0].tokens == greedy.sequences[0].tokens[:3]
        assert stopped.sequences[0].stop_reason == "stop"

        near_full_tokens = [PROMPT[i % len(PROMPT)] for i in range(max_ctx - 3)]
        near_full = tinker.ModelInput.from_ints(near_full_tokens)
        capped = await sampler.sample(
            near_full, 1, tinker.SamplingParams(max_tokens=None, temperature=0, stop=[])
        )
        assert len(capped.sequences[0].tokens) == 3
        assert capped.sequences[0].stop_reason == "length"

        # Multi-chunk prefill scoring across both 512-token chunks:
        # `prompt_logprobs_last_n=600` starts inside chunk 0 and crosses into
        # chunk 1, while sparse `target_prompt_logprobs` hits row 1 (chunk 0)
        # and row 600 (chunk 1) and must match `prompt_logprobs` and decode.
        scored_rows = [1, 600]
        rows = len(near_full_tokens) - 1
        crow = [0] * (rows + 1)
        for count, row in enumerate(scored_rows, start=1):
            for pos in range(row + 1, len(crow)):
                crow[pos] = count
        sparse_target = tinker.TensorData(
            data=[near_full_tokens[row + 1] for row in scored_rows],
            dtype="int64",
            shape=[rows, 1],
            sparse_crow_indices=crow,
            sparse_col_indices=[0, 0],
        )
        chunked = await sampler.sample(
            near_full,
            1,
            tinker.SamplingParams(max_tokens=1, temperature=0, stop=[]),
            include_prompt_logprobs=True,
            prompt_logprobs_last_n=600,
            topk_prompt_logprobs=2,
            target_prompt_logprobs=sparse_target,
        )
        prefix_none = len(near_full_tokens) - 600
        assert chunked.prompt_logprobs is not None
        assert len(chunked.prompt_logprobs) == len(near_full_tokens)
        assert all(v is None for v in chunked.prompt_logprobs[:prefix_none])
        assert all(v is not None for v in chunked.prompt_logprobs[prefix_none:])
        assert chunked.topk_prompt_logprobs is not None
        assert len(chunked.topk_prompt_logprobs) == len(near_full_tokens)
        assert chunked.target_prompt_logprobs is not None
        assert chunked.target_prompt_logprobs.data[1] == pytest.approx(
            chunked.prompt_logprobs[601], abs=1e-4
        )
        assert chunked.sequences[0].tokens == capped.sequences[0].tokens[:1]

        # Multi-chunk (> 512 token) training exercises chunked unembedding VJP
        # (including a zero-weight first chunk) and layer activation
        # checkpointing, lowering loss for both full and unembed-only LoRA
        # without leaving checkpointing enabled for later sampling.
        long_len = 600
        long_seq = [PROMPT[i % len(PROMPT)] for i in range(long_len + 1)]
        long_datum = tinker.Datum(
            model_input=tinker.ModelInput.from_ints(long_seq[:-1]),
            loss_fn_inputs={
                "target_tokens": tinker.TensorData(data=long_seq[1:], dtype="int64"),
                "weights": tinker.TensorData(
                    data=[0.0] * 512 + [1.0] * (long_len - 512), dtype="float32"
                ),
            },
        )
        unembed_only = await client.create_lora_training_client(
            base_model=BASE,
            rank=4,
            seed=17,
            train_attn=False,
            train_mlp=False,
            train_unembed=True,
        )
        for model_client in (training, unembed_only):
            before_long = await model_client.forward([long_datum], "cross_entropy")
            fb_long = await model_client.forward_backward([long_datum], "cross_entropy")
            assert fb_long.metrics["loss:sum"] == pytest.approx(
                before_long.metrics["loss:sum"], rel=1e-4, abs=1e-4
            )
            await model_client.optim_step(ADAM)
            after_long = await model_client.forward([long_datum], "cross_entropy")
            assert after_long.metrics["loss:sum"] < before_long.metrics["loss:sum"]
        after_sample = await sampler.sample(
            near_full, 1, tinker.SamplingParams(max_tokens=1, temperature=0, stop=[])
        )
        assert after_sample.sequences[0].tokens == capped.sequences[0].tokens[:1]

    asyncio.run(run())
