"""End-to-end tests for built-in RL loss functions, `loss_fn_config`, and 2-D
`(N, K)` `cross_entropy` inputs (dense, sparse CSR, and variable-K batches)."""

import asyncio
import math
from typing import Any

import httpx
import pytest
import tinker
from conftest import Cluster
from tinker import types
from training import ADAM, create, forward_backward


def test_rl_losses_and_2d_cross_entropy(cluster: Cluster) -> None:
    """Built-in RL losses (`ppo`, `cispo`, `dro`, `gspo`), `loss_fn_config`,
    2-D `(N, K)` `cross_entropy` (dense, sparse CSR, and variable-K batches),
    and strict input/config rejection."""
    key = cluster.key("losses")

    async def flow() -> None:
        service = tinker.ServiceClient(base_url=cluster.url, api_key=key)
        training = await service.create_lora_training_client(base_model="mock", rank=8, seed=11)

        tokens = [3, 9, 14, 21, 5, 17]
        model_input = tinker.ModelInput.from_ints(tokens[:-1])
        targets = tokens[1:]
        n = len(targets)

        # Fetch the trainer's actual logprobs for `targets` via a zero-weight forward pass.
        probe = tinker.Datum(
            model_input=model_input,
            loss_fn_inputs={
                "target_tokens": tinker.TensorData(data=targets, dtype="int64"),
                "weights": tinker.TensorData(data=[0.0] * n, dtype="float32"),
            },
        )
        probe_out = await training.forward([probe], "cross_entropy")
        lp = probe_out.loss_fn_outputs[0]["logprobs"].tolist()
        assert len(lp) == n

        # Asymmetric off-policy logprobs covering ratios on every side of the
        # clip bounds: > 1.2 (upper clip), in [0.8, 1.2] (unclipped), and < 0.8
        # (lower clip), paired with both positive and negative advantages so
        # PPO, CISPO, DRO, and importance_sampling all produce distinct values.
        deltas = [0.4, -0.4, 0.4, -0.4, 0.05]  # lp - q => ratios ~ [1.49, 0.67, 1.49, 0.67, 1.05]
        q = [v - d for v, d in zip(lp, deltas, strict=True)]
        adv = [1.5, -2.0, -0.7, 0.9, 1.2]
        rl_datum = tinker.Datum(
            model_input=model_input,
            loss_fn_inputs={
                "target_tokens": tinker.TensorData(data=targets, dtype="int64"),
                "logprobs": tinker.TensorData(data=q, dtype="float32"),
                "advantages": tinker.TensorData(data=adv, dtype="float32"),
            },
        )

        def ref_ppo(low: float, high: float) -> float:
            total = 0.0
            for v, qv, av in zip(lp, q, adv, strict=True):
                r = math.exp(v - qv)
                clipped = min(max(r, low), high)
                total += -min(r * av, clipped * av)
            return total

        def ref_cispo(low: float, high: float) -> float:
            total = 0.0
            for v, qv, av in zip(lp, q, adv, strict=True):
                r = min(max(math.exp(v - qv), low), high)
                total += -(r * v * av)
            return total

        def ref_dro(beta: float) -> float:
            return sum(
                -(v * av - 0.5 * beta * (v - qv) ** 2) for v, qv, av in zip(lp, q, adv, strict=True)
            )

        ppo_default = await training.forward([rl_datum], "ppo")
        assert ppo_default.metrics["loss:sum"] == pytest.approx(ref_ppo(0.8, 1.2), abs=1e-4)
        ppo_custom = await training.forward(
            [rl_datum],
            "ppo",
            loss_fn_config={"clip_low_threshold": 0.95, "clip_high_threshold": 1.05},
        )
        assert ppo_custom.metrics["loss:sum"] == pytest.approx(ref_ppo(0.95, 1.05), abs=1e-4)
        assert ppo_custom.metrics["loss:sum"] != pytest.approx(
            ppo_default.metrics["loss:sum"], abs=1e-3
        )

        cispo_default = await training.forward([rl_datum], "cispo")
        assert cispo_default.metrics["loss:sum"] == pytest.approx(ref_cispo(0.0, 4.0), abs=1e-4)
        cispo_custom = await training.forward(
            [rl_datum],
            "cispo",
            loss_fn_config={"clip_low_threshold": 0.85, "clip_high_threshold": 1.1},
        )
        assert cispo_custom.metrics["loss:sum"] == pytest.approx(ref_cispo(0.85, 1.1), abs=1e-4)

        dro_default = await training.forward([rl_datum], "dro")
        assert dro_default.metrics["loss:sum"] == pytest.approx(ref_dro(0.05), abs=1e-4)
        dro_custom = await training.forward([rl_datum], "dro", loss_fn_config={"beta": 0.5})
        assert dro_custom.metrics["loss:sum"] == pytest.approx(ref_dro(0.5), abs=1e-4)

        # GSPO with two datums in one batch: datum 0 stays inside the clip band
        # even though its masked-out prompt token has a huge log-ratio; datum 1
        # exceeds the high clip threshold. Non-0/1 mask entries verify that
        # `sequence_ratio_mask` acts as an unweighted indicator (`mask != 0`).
        q_inside = [lp[0] - 5.0, lp[1], lp[2] - 0.0001, lp[3] + 0.0001, lp[4]]
        mask_inside = [0.0, 0.0, 2.0, 0.5, 1.0]
        adv_inside = [0.0, 0.0, 1.0, -0.5, 0.5]
        q_outside = [lp[0] + 4.0, lp[1] - 0.05, lp[2] - 0.05, lp[3] - 0.05, lp[4] - 0.05]
        mask_outside = [0.0, 3.0, 1.0, 0.25, 1.0]
        adv_outside = [0.0, 1.0, 1.0, 1.0, 1.0]
        gspo_data = [
            tinker.Datum(
                model_input=model_input,
                loss_fn_inputs={
                    "target_tokens": tinker.TensorData(data=targets, dtype="int64"),
                    "logprobs": tinker.TensorData(data=q_inside, dtype="float32"),
                    "advantages": tinker.TensorData(data=adv_inside, dtype="float32"),
                    "sequence_ratio_mask": tinker.TensorData(data=mask_inside, dtype="float32"),
                },
            ),
            tinker.Datum(
                model_input=model_input,
                loss_fn_inputs={
                    "target_tokens": tinker.TensorData(data=targets, dtype="int64"),
                    "logprobs": tinker.TensorData(data=q_outside, dtype="float32"),
                    "advantages": tinker.TensorData(data=adv_outside, dtype="float32"),
                    "sequence_ratio_mask": tinker.TensorData(data=mask_outside, dtype="float32"),
                },
            ),
        ]
        gspo_out = await training.forward(gspo_data, "gspo")
        low_g, high_g = 1.0 - 3e-4, 1.0 + 4e-4
        expected_gspo_loss = 0.0
        expected_log_ratios: list[float] = []
        for qv_list, mv_list, av_list in (
            (q_inside, mask_inside, adv_inside),
            (q_outside, mask_outside, adv_outside),
        ):
            masked_diffs = [
                v - qv for mv, v, qv in zip(mv_list, lp, qv_list, strict=True) if mv != 0.0
            ]
            lr = sum(masked_diffs) / len(masked_diffs)
            expected_log_ratios.append(lr)
            r = math.exp(lr)
            rc = min(max(r, low_g), high_g)
            expected_gspo_loss += sum(-min(r * av, rc * av) for av in av_list)
        assert gspo_out.metrics["loss:sum"] == pytest.approx(expected_gspo_loss, abs=1e-4)
        assert gspo_out.metrics["gspo_sequence_log_ratio:mean"] == pytest.approx(
            sum(expected_log_ratios) / 2, abs=1e-5
        )
        assert gspo_out.metrics["gspo_clipped_fraction:mean"] == pytest.approx(0.5, abs=1e-6)

        # Extreme off-policy log-ratios paired with positive and zero advantages
        # must stay finite (never `inf * 0.0 = NaN`).
        extreme_ppo = tinker.Datum(
            model_input=model_input,
            loss_fn_inputs={
                "target_tokens": tinker.TensorData(data=targets, dtype="int64"),
                "logprobs": tinker.TensorData(data=[v - 800.0 for v in lp], dtype="float32"),
                "advantages": tinker.TensorData(data=[1.0, 0.0, 0.5, 0.0, 0.0], dtype="float32"),
            },
        )
        extreme_ppo_out = await training.forward([extreme_ppo], "ppo")
        assert math.isfinite(extreme_ppo_out.metrics["loss:sum"])
        assert extreme_ppo_out.metrics["loss:sum"] == pytest.approx(-1.2 * 1.5, abs=1e-4)
        extreme_gspo = tinker.Datum(
            model_input=model_input,
            loss_fn_inputs={
                "target_tokens": tinker.TensorData(data=targets, dtype="int64"),
                "logprobs": tinker.TensorData(data=[v - 800.0 for v in lp], dtype="float32"),
                "advantages": tinker.TensorData(data=[0.0, 1.0, 0.0, 0.5, 0.0], dtype="float32"),
                "sequence_ratio_mask": tinker.TensorData(
                    data=[0.0, 1.0, 1.0, 1.0, 1.0], dtype="float32"
                ),
            },
        )
        extreme_gspo_out = await training.forward([extreme_gspo], "gspo")
        assert math.isfinite(extreme_gspo_out.metrics["loss:sum"])
        assert extreme_gspo_out.metrics["loss:sum"] == pytest.approx(-high_g * 1.5, abs=1e-4)

        # Mock importance_sampling overflows at the float32 threshold (~88.72),
        # matching MLX's `mx.exp`, while still ignoring `advantage == 0.0`.
        extreme_is = tinker.Datum(
            model_input=model_input,
            loss_fn_inputs={
                "target_tokens": tinker.TensorData(data=targets, dtype="int64"),
                "logprobs": tinker.TensorData(data=[v - 100.0 for v in lp], dtype="float32"),
                "advantages": tinker.TensorData(data=[1.0, 0.0, 0.0, 0.0, 0.0], dtype="float32"),
            },
        )
        extreme_is_out = await training.forward([extreme_is], "importance_sampling")
        assert extreme_is_out.metrics["loss:sum"] == -math.inf

        # Effective loss_fn_config is reflected in the trainer state hash:
        # omitting a default matches passing it explicitly, while changing a
        # threshold produces a distinct post-step hash.
        base_m = await service.create_lora_training_client(base_model="mock", rank=8, seed=19)
        explicit_m = await service.create_lora_training_client(base_model="mock", rank=8, seed=19)
        custom_m = await service.create_lora_training_client(base_model="mock", rank=8, seed=19)
        await base_m.forward_backward([rl_datum], "ppo")
        await explicit_m.forward_backward(
            [rl_datum],
            "ppo",
            loss_fn_config={"clip_low_threshold": 0.8, "clip_high_threshold": 1.2},
        )
        await custom_m.forward_backward(
            [rl_datum],
            "ppo",
            loss_fn_config={"clip_low_threshold": 0.9, "clip_high_threshold": 1.1},
        )
        h_base = (await base_m.optim_step(ADAM)).metrics["state_hash:unique"]
        h_explicit = (await explicit_m.optim_step(ADAM)).metrics["state_hash:unique"]
        h_custom = (await custom_m.optim_step(ADAM)).metrics["state_hash:unique"]
        assert h_base == h_explicit
        assert h_base != h_custom

        # 2-D (N, K) cross_entropy: dense, sparse CSR, and variable-K batches.
        # Compute per-column 1-D reference logprobs to independently verify the 2-D gather.
        k3_targets = [
            [targets[0], 1, 2],
            [0, targets[1], 0],
            [4, 0, targets[2]],
            [targets[3], 6, 7],
            [0, 0, targets[4]],
        ]
        k3_weights = [
            [0.6, 0.3, 0.1],
            [0.0, 1.0, 0.0],
            [0.25, 0.0, 0.75],
            [0.5, 0.5, 0.0],
            [0.0, 0.0, 1.0],
        ]
        col_lps: list[list[float]] = []
        for col in range(3):
            col_targets = [row[col] for row in k3_targets]
            col_datum = tinker.Datum(
                model_input=model_input,
                loss_fn_inputs={
                    "target_tokens": tinker.TensorData(data=col_targets, dtype="int64"),
                    "weights": tinker.TensorData(data=[0.0] * n, dtype="float32"),
                },
            )
            col_out = await training.forward([col_datum], "cross_entropy")
            col_lps.append(col_out.loss_fn_outputs[0]["logprobs"].tolist())
        expected_2d_lp = [col_lps[col][row] for row in range(n) for col in range(3)]
        expected_2d_loss = -sum(
            k3_weights[r][c] * col_lps[c][r] for r in range(n) for c in range(3)
        )

        dense_2d = tinker.Datum(
            model_input=model_input,
            loss_fn_inputs={
                "target_tokens": tinker.TensorData(
                    data=[v for row in k3_targets for v in row], dtype="int64", shape=[n, 3]
                ),
                "weights": tinker.TensorData(
                    data=[v for row in k3_weights for v in row], dtype="float32", shape=[n, 3]
                ),
            },
        )
        dense_out = await training.forward([dense_2d], "cross_entropy")
        dense_lp = dense_out.loss_fn_outputs[0]["logprobs"]
        assert dense_lp.shape == [n, 3]
        assert dense_lp.data == pytest.approx(expected_2d_lp, abs=1e-5)
        assert dense_out.metrics["loss:sum"] == pytest.approx(expected_2d_loss, abs=1e-4)

        # Encode the exact same 2-D tensors as SparseCsr (unlisted zeros fill as 0).
        def to_csr(matrix: list[list[Any]]) -> tuple[list[Any], list[int], list[int]]:
            vals: list[Any] = []
            crow = [0]
            cols: list[int] = []
            for row in matrix:
                for col_idx, val in enumerate(row):
                    if val != 0:
                        vals.append(val)
                        cols.append(col_idx)
                crow.append(len(vals))
            return vals, crow, cols

        t_vals, t_crow, t_cols = to_csr(k3_targets)
        w_vals, w_crow, w_cols = to_csr(k3_weights)
        sparse_2d = tinker.Datum(
            model_input=model_input,
            loss_fn_inputs={
                "target_tokens": tinker.TensorData(
                    data=t_vals,
                    dtype="int64",
                    shape=[n, 3],
                    sparse_crow_indices=t_crow,
                    sparse_col_indices=t_cols,
                ),
                "weights": tinker.TensorData(
                    data=w_vals,
                    dtype="float32",
                    shape=[n, 3],
                    sparse_crow_indices=w_crow,
                    sparse_col_indices=w_cols,
                ),
            },
        )
        sparse_out = await training.forward([sparse_2d], "cross_entropy")
        assert sparse_out.loss_fn_outputs[0]["logprobs"].shape == [n, 3]
        assert sparse_out.loss_fn_outputs[0]["logprobs"].data == pytest.approx(
            expected_2d_lp, abs=1e-5
        )
        assert sparse_out.metrics["loss:sum"] == pytest.approx(expected_2d_loss, abs=1e-4)

        # Mixed sparse-CSR `target_tokens` paired with dense `weights`.
        mixed_2d = tinker.Datum(
            model_input=model_input,
            loss_fn_inputs={
                "target_tokens": tinker.TensorData(
                    data=t_vals,
                    dtype="int64",
                    shape=[n, 3],
                    sparse_crow_indices=t_crow,
                    sparse_col_indices=t_cols,
                ),
                "weights": tinker.TensorData(
                    data=[v for row in k3_weights for v in row], dtype="float32", shape=[n, 3]
                ),
            },
        )
        mixed_out = await training.forward([mixed_2d], "cross_entropy")
        assert mixed_out.loss_fn_outputs[0]["logprobs"].shape == [n, 3]
        assert mixed_out.loss_fn_outputs[0]["logprobs"].data == pytest.approx(
            expected_2d_lp, abs=1e-5
        )
        assert mixed_out.metrics["loss:sum"] == pytest.approx(expected_2d_loss, abs=1e-4)

        # Variable-K batch in one forward_backward call: datum 0 is (5, 3),
        # datum 1 is (3, 2) -> exercises multi-ArrayRecord response encoding.
        short_input = tinker.ModelInput.from_ints(tokens[:3])
        k2_datum = tinker.Datum(
            model_input=short_input,
            loss_fn_inputs={
                "target_tokens": tinker.TensorData(
                    data=[1, 2, 3, 4, 5, 6], dtype="int64", shape=[3, 2]
                ),
                "weights": tinker.TensorData(
                    data=[0.5, 0.5, -0.2, 0.8, 1.0, 0.0], dtype="float32", shape=[3, 2]
                ),
            },
        )
        ragged_out = await training.forward_backward([dense_2d, k2_datum], "cross_entropy")
        assert ragged_out.loss_fn_outputs[0]["logprobs"].shape == [n, 3]
        assert ragged_out.loss_fn_outputs[1]["logprobs"].shape == [3, 2]
        assert ragged_out.loss_fn_outputs[0]["logprobs"].data == pytest.approx(
            expected_2d_lp, abs=1e-5
        )
        assert (await training.optim_step(ADAM)).metrics["state_hash:unique"] != 0

        # Validation failures must fail cleanly as User errors without losing model state.
        invalid_cases: list[
            tuple[list[tinker.Datum], types.LossFnType, dict[str, float | str] | None]
        ] = [
            # Extra loss_fn_inputs key
            (
                [
                    tinker.Datum(
                        model_input=model_input,
                        loss_fn_inputs={
                            "target_tokens": tinker.TensorData(data=targets, dtype="int64"),
                            "logprobs": tinker.TensorData(data=q, dtype="float32"),
                            "advantages": tinker.TensorData(data=adv, dtype="float32"),
                            "weights": tinker.TensorData(data=[1.0] * n, dtype="float32"),
                        },
                    )
                ],
                "ppo",
                None,
            ),
            # Unknown config key on cross_entropy
            ([probe], "cross_entropy", {"beta": 0.1}),
            # Unknown config key on ppo
            ([rl_datum], "ppo", {"beta": 0.1}),
            # clip_low_threshold > clip_high_threshold
            ([rl_datum], "ppo", {"clip_low_threshold": 1.3, "clip_high_threshold": 1.1}),
            # Negative beta on dro
            ([rl_datum], "dro", {"beta": -0.1}),
            # String value where number is expected
            ([rl_datum], "dro", {"beta": "fast"}),
            # All-zero sequence_ratio_mask on gspo
            (
                [
                    tinker.Datum(
                        model_input=model_input,
                        loss_fn_inputs={
                            "target_tokens": tinker.TensorData(data=targets, dtype="int64"),
                            "logprobs": tinker.TensorData(data=q, dtype="float32"),
                            "advantages": tinker.TensorData(data=adv, dtype="float32"),
                            "sequence_ratio_mask": tinker.TensorData(
                                data=[0.0] * n, dtype="float32"
                            ),
                        },
                    )
                ],
                "gspo",
                None,
            ),
            # Mismatched 2-D shapes on cross_entropy
            (
                [
                    tinker.Datum(
                        model_input=model_input,
                        loss_fn_inputs={
                            "target_tokens": tinker.TensorData(
                                data=[1] * (n * 2), dtype="int64", shape=[n, 2]
                            ),
                            "weights": tinker.TensorData(
                                data=[0.5] * (n * 3), dtype="float32", shape=[n, 3]
                            ),
                        },
                    )
                ],
                "cross_entropy",
                None,
            ),
        ]
        for bad_data, bad_loss, bad_cfg in invalid_cases:
            with pytest.raises(tinker.RequestFailedError) as err:
                await training.forward(bad_data, bad_loss, loss_fn_config=bad_cfg)
            assert err.value.category == types.RequestErrorCategory.User

        # Model stays usable after all user errors.
        after_err = await training.forward([probe], "cross_entropy")
        assert len(after_err.loss_fn_outputs[0]["logprobs"].tolist()) == n

    asyncio.run(flow())

    # Retry on the same seq_id with a changed loss_fn_config must return HTTP 400.
    headers = {"x-api-key": key}
    with httpx.Client(base_url=cluster.url, timeout=10) as client:
        session = client.post("/api/v1/create_session", headers=headers).json()["session_id"]
        model = create(client, headers, session, 0)
        first = client.post(
            "/api/v1/forward_backward",
            headers=headers,
            content=forward_backward(model, 1, "dro", loss_fn_config={"beta": 0.1}),
        )
        assert first.status_code == 200, first.text
        changed_cfg = client.post(
            "/api/v1/forward_backward",
            headers=headers,
            content=forward_backward(model, 1, "dro", loss_fn_config={"beta": 0.2}),
        )
        assert changed_cfg.status_code == 400


def test_forward_backward_custom_protocol(cluster: Cluster) -> None:
    """Verifies the two-phase `forward_backward_custom` protocol driven by the
    Tinker SDK: Phase 1 `forward` with zero weights (no gradient accumulation),
    client-side nonlinear objective differentiation producing mixed-sign
    gradients `dC/dlogprobs`, and Phase 2 `forward_backward` with signed
    `weights = -dC/dlogprobs` for both 1-D and 2-D (dense and sparse CSR)
    `cross_entropy` inputs."""
    key = cluster.key("custom-loss")

    async def flow() -> None:
        service = tinker.ServiceClient(base_url=cluster.url, api_key=key)
        training = await service.create_lora_training_client(base_model="mock", rank=8, seed=29)
        control = await service.create_lora_training_client(base_model="mock", rank=8, seed=29)

        tokens = [4, 12, 19, 27, 8, 31, 6]
        model_input = tinker.ModelInput.from_ints(tokens[:-1])
        targets = tokens[1:]
        n = len(targets)

        # Phase 1: zero-weight forward pass retrieves raw logprobs without
        # mutating weights or accumulating gradients.
        phase1_datum = tinker.Datum(
            model_input=model_input,
            loss_fn_inputs={
                "target_tokens": tinker.TensorData(data=targets, dtype="int64"),
                "weights": tinker.TensorData(data=[0.0] * n, dtype="float32"),
            },
        )
        p1 = await training.forward([phase1_datum], "cross_entropy")
        assert p1.metrics["loss:sum"] == pytest.approx(0.0, abs=1e-6)
        lp = [float(x) for x in p1.loss_fn_outputs[0]["logprobs"].tolist()]
        assert len(lp) == n

        # Confirm `forward` left model state identical to untouched `control`
        # even after an optim_step on zero accumulated gradient.
        p1_ctrl = await control.forward([phase1_datum], "cross_entropy")
        assert [float(x) for x in p1_ctrl.loss_fn_outputs[0]["logprobs"].tolist()] == lp

        # Nonlinear custom objective C(lp) = 0.5 * sum((lp - target_lp)^2)
        # where target_lp straddles lp so dC/dlp has both positive and negative values.
        target_lp = [v + (0.4 if i % 2 == 0 else -0.4) for i, v in enumerate(lp)]
        grad = [v - t for v, t in zip(lp, target_lp, strict=True)]
        assert any(g > 0 for g in grad) and any(g < 0 for g in grad)
        surrogate_weights = [-g for g in grad]

        # Phase 2: forward_backward with signed weights = -dC/dlogprobs.
        phase2_datum = tinker.Datum(
            model_input=model_input,
            loss_fn_inputs={
                "target_tokens": tinker.TensorData(data=targets, dtype="int64"),
                "weights": tinker.TensorData(data=surrogate_weights, dtype="float32"),
            },
        )
        p2 = await training.forward_backward([phase2_datum], "cross_entropy")
        assert [float(x) for x in p2.loss_fn_outputs[0]["logprobs"].tolist()] == pytest.approx(
            lp, abs=1e-6
        )
        expected_surrogate = sum(-w * v for w, v in zip(surrogate_weights, lp, strict=True))
        assert p2.metrics["loss:sum"] == pytest.approx(expected_surrogate, rel=1e-5, abs=1e-5)

        await training.optim_step(tinker.AdamParams(learning_rate=1e-2))
        after = await training.forward([phase1_datum], "cross_entropy")
        lp_after = [float(x) for x in after.loss_fn_outputs[0]["logprobs"].tolist()]
        assert lp_after != lp, "signed-weight custom backward + optim_step must update weights"

        # 2-D dense and 2-D sparse CSR custom loss protocol with mixed-sign weights.
        dense_targets = [item for t in targets for item in (t, (t + 3) % 256)]
        dense_zero = [0.0] * (n * 2)
        p1_2d = await training.forward(
            [
                tinker.Datum(
                    model_input=model_input,
                    loss_fn_inputs={
                        "target_tokens": tinker.TensorData(
                            data=dense_targets, dtype="int64", shape=[n, 2]
                        ),
                        "weights": tinker.TensorData(
                            data=dense_zero, dtype="float32", shape=[n, 2]
                        ),
                    },
                )
            ],
            "cross_entropy",
        )
        lp_2d_flat = [float(x) for x in p1_2d.loss_fn_outputs[0]["logprobs"].data]
        assert len(lp_2d_flat) == n * 2

        # Leave col 1 zero on even rows so CSR drops those positions cleanly.
        signed_2d = [
            0.0 if (k % 2 == 1 and (k // 2) % 2 == 0) else (0.75 if k % 3 == 0 else -0.5)
            for k in range(n * 2)
        ]
        assert any(w > 0 for w in signed_2d) and any(w < 0 for w in signed_2d)
        p2_dense = await training.forward_backward(
            [
                tinker.Datum(
                    model_input=model_input,
                    loss_fn_inputs={
                        "target_tokens": tinker.TensorData(
                            data=dense_targets, dtype="int64", shape=[n, 2]
                        ),
                        "weights": tinker.TensorData(data=signed_2d, dtype="float32", shape=[n, 2]),
                    },
                )
            ],
            "cross_entropy",
        )
        expected_2d = sum(-w * v for w, v in zip(signed_2d, lp_2d_flat, strict=True))
        assert p2_dense.metrics["loss:sum"] == pytest.approx(expected_2d, rel=1e-5, abs=1e-5)

        # Equivalent sparse CSR layout omitting zero-weight positions yields the
        # exact same surrogate loss.
        crow = [0]
        cols: list[int] = []
        csr_targets: list[int] = []
        csr_weights: list[float] = []
        for row in range(n):
            for col in range(2):
                idx = row * 2 + col
                if signed_2d[idx] != 0.0:
                    cols.append(col)
                    csr_targets.append(dense_targets[idx])
                    csr_weights.append(signed_2d[idx])
            crow.append(len(cols))

        p2_csr = await training.forward_backward(
            [
                tinker.Datum(
                    model_input=model_input,
                    loss_fn_inputs={
                        "target_tokens": tinker.TensorData(
                            data=csr_targets,
                            dtype="int64",
                            shape=[n, 2],
                            sparse_crow_indices=crow,
                            sparse_col_indices=cols,
                        ),
                        "weights": tinker.TensorData(
                            data=csr_weights,
                            dtype="float32",
                            shape=[n, 2],
                            sparse_crow_indices=crow,
                            sparse_col_indices=cols,
                        ),
                    },
                )
            ],
            "cross_entropy",
        )
        assert p2_csr.metrics["loss:sum"] == pytest.approx(
            p2_dense.metrics["loss:sum"], rel=1e-5, abs=1e-5
        )

    asyncio.run(flow())

    # Server-side `/create_custom_loss` stays explicitly unimplemented (400).
    with httpx.Client(base_url=cluster.url, timeout=10) as client:
        resp = client.post("/api/v1/create_custom_loss", headers={"x-api-key": key}, json={})
        assert resp.status_code == 400
        assert "does not implement" in resp.json()["error"]
