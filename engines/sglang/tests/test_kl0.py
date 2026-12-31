import os
import types
import unittest
from typing import cast
from unittest.mock import patch

import torch
from metrl.engines.sglang.engine import (
    _parse_settings,
    _scoped_engine_env,
)


class TestKl0Settings(unittest.TestCase):
    def test_default_kl0_false_preserves_existing_defaults(self) -> None:
        parsed = _parse_settings({})
        self.assertFalse(parsed.kl0)
        self.assertIs(parsed.dtype, torch.bfloat16)
        self.assertEqual(parsed.tp_size, 1)
        self.assertIsNone(parsed.attention_backend)
        self.assertEqual(parsed.lora_backend, "csgmv")

        non_kl0 = _parse_settings(
            {
                "kl0": False,
                "dtype": "fp16",
                "tp_size": 2,
                "attention_backend": "fa3",
                "lora_backend": "csgmv",
            }
        )
        self.assertFalse(non_kl0.kl0)
        self.assertIs(non_kl0.dtype, torch.float16)
        self.assertEqual(non_kl0.tp_size, 2)
        self.assertEqual(non_kl0.attention_backend, "fa3")
        self.assertEqual(non_kl0.lora_backend, "csgmv")

    def test_kl0_true_defaults_fa4_and_torch_native(self) -> None:
        for raw_flag in (True, "true"):
            parsed = _parse_settings({"kl0": raw_flag})
            self.assertTrue(parsed.kl0)
            self.assertIs(parsed.dtype, torch.bfloat16)
            self.assertEqual(parsed.tp_size, 1)
            self.assertEqual(parsed.attention_backend, "fa4")
            self.assertEqual(parsed.lora_backend, "torch_native")

        explicit = _parse_settings(
            {
                "kl0": True,
                "dtype": "bf16",
                "tp_size": 1,
                "attention_backend": "fa4",
                "lora_backend": "torch_native",
            }
        )
        self.assertTrue(explicit.kl0)
        self.assertEqual(explicit.attention_backend, "fa4")
        self.assertEqual(explicit.lora_backend, "torch_native")

    def test_kl0_true_rejects_incompatible_settings(self) -> None:
        for bad_settings, pattern in (
            ({"kl0": True, "dtype": "fp16"}, "bfloat16"),
            ({"kl0": True, "tp_size": 2}, "tp_size=1"),
            ({"kl0": True, "routing_replay": True}, "routing_replay=false"),
            ({"kl0": True, "moe_runner_backend": "triton"}, "moe_runner_backend"),
            ({"kl0": True, "moe_runner_backend": "lora_triton"}, "moe_runner_backend"),
            ({"kl0": True, "attention_backend": "fa3"}, "attention_backend='fa4'"),
            ({"kl0": True, "lora_backend": "csgmv"}, "lora_backend='torch_native'"),
        ):
            with (
                self.subTest(bad_settings=bad_settings),
                self.assertRaisesRegex(ValueError, pattern),
            ):
                _parse_settings(bad_settings)


class TestScopedEngineEnv(unittest.TestCase):
    def test_sets_and_restores_env_on_normal_exit_and_error(self) -> None:
        unset_key = "METRL_TEST_KL0_UNSET_VAR"
        existing_key = "METRL_TEST_KL0_EXISTING_VAR"
        pkg_key = "SGLANG_EXTERNAL_MODEL_PACKAGE"
        orig_unset = os.environ.pop(unset_key, None)
        orig_existing = os.environ.get(existing_key)
        orig_pkg = os.environ.pop(pkg_key, None)
        os.environ[existing_key] = "before"
        try:
            overrides = {
                unset_key: "0",
                existing_key: "during",
                pkg_key: "metrl.engines.sglang.kl0",
            }
            with _scoped_engine_env(overrides, register_model_pkg="metrl.engines.sglang.kl0"):
                self.assertEqual(os.environ[unset_key], "0")
                self.assertEqual(os.environ[existing_key], "during")
                self.assertEqual(os.environ[pkg_key], "metrl.engines.sglang.kl0")

            self.assertNotIn(unset_key, os.environ)
            self.assertEqual(os.environ[existing_key], "before")
            self.assertNotIn(pkg_key, os.environ)

            with (
                self.assertRaisesRegex(RuntimeError, "boom"),
                _scoped_engine_env(overrides, register_model_pkg="metrl.engines.sglang.kl0"),
            ):
                self.assertEqual(os.environ[unset_key], "0")
                raise RuntimeError("boom")

            self.assertNotIn(unset_key, os.environ)
            self.assertEqual(os.environ[existing_key], "before")
            self.assertNotIn(pkg_key, os.environ)
        finally:
            if orig_unset is None:
                os.environ.pop(unset_key, None)
            else:
                os.environ[unset_key] = orig_unset
            if orig_existing is None:
                os.environ.pop(existing_key, None)
            else:
                os.environ[existing_key] = orig_existing
            if orig_pkg is None:
                os.environ.pop(pkg_key, None)
            else:
                os.environ[pkg_key] = orig_pkg

    def test_rejects_conflicting_external_model_package_without_mutating_env(self) -> None:
        other_key = "METRL_TEST_KL0_SIDE_EFFECT"
        pkg_key = "SGLANG_EXTERNAL_MODEL_PACKAGE"
        orig_other = os.environ.pop(other_key, None)
        orig_pkg = os.environ.get(pkg_key)
        os.environ[pkg_key] = "other.external.pkg"
        try:
            with (
                self.assertRaisesRegex(ValueError, "SGLANG_EXTERNAL_MODEL_PACKAGE"),
                _scoped_engine_env(
                    {other_key: "0", pkg_key: "metrl.engines.sglang.kl0"},
                    register_model_pkg="metrl.engines.sglang.kl0",
                ),
            ):
                pass
            self.assertEqual(os.environ[pkg_key], "other.external.pkg")
            self.assertNotIn(other_key, os.environ)

            os.environ[pkg_key] = "metrl.engines.sglang.kl0"
            with _scoped_engine_env(
                {other_key: "0", pkg_key: "metrl.engines.sglang.kl0"},
                register_model_pkg="metrl.engines.sglang.kl0",
            ):
                self.assertEqual(os.environ[other_key], "0")
            self.assertEqual(os.environ[pkg_key], "metrl.engines.sglang.kl0")
            self.assertNotIn(other_key, os.environ)
        finally:
            if orig_other is None:
                os.environ.pop(other_key, None)
            else:
                os.environ[other_key] = orig_other
            if orig_pkg is None:
                os.environ.pop(pkg_key, None)
            else:
                os.environ[pkg_key] = orig_pkg


class TestKl0MoeLoraMergedSegments(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA for SGLang MoE LoRA kernel")
    def test_merged_same_adapter_segments_populate_every_token(self) -> None:
        from metrl.engines.sglang.kl0.hooks import install_kl0_hooks
        from sglang.srt.lora.backend.torch_backend import TorchNativeLoRABackend
        from sglang.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode

        install_kl0_hooks()
        backend = TorchNativeLoRABackend(max_device_loras=4, device=torch.device("cuda:0"))
        backend.is_moe_lora = True

        # Two consecutive same-adapter requests merge into one 8168-token segment
        # exceeding the 6900-token single-request max_len.
        fb_single = cast(
            ForwardBatch,
            types.SimpleNamespace(
                forward_mode=ForwardMode.EXTEND,
                batch_size=2,
                extend_seq_lens_cpu=[6900, 1268],
                extend_seq_lens=torch.tensor([6900, 1268], dtype=torch.int32, device="cuda:0"),
                extend_num_tokens=8168,
                input_ids=torch.zeros(8168, dtype=torch.int64, device="cuda:0"),
                return_logprob=False,
                is_prefill_only=False,
                extend_logprob_start_lens_cpu=None,
            ),
        )
        with (
            patch(
                "metrl.engines.sglang.kl0.moe.is_batch_invariant_mode_enabled",
                return_value=True,
            ),
            patch(
                "metrl.engines.sglang.kl0.lora.is_batch_invariant_mode_enabled",
                return_value=True,
            ),
        ):
            backend.prepare_lora_batch(
                fb_single, [1, 1], [0, 16, 0, 0], [0.0, 2.0, 0.0, 0.0], False
            )
            assert (
                backend.batch_info is not None and backend.batch_info.moe_lora_info is not None
            ), "prepare_lora_batch must populate moe_lora_info"
            mapping_single = backend.batch_info.moe_lora_info.token_lora_mapping
            self.assertEqual(tuple(mapping_single.shape), (8168,))
            self.assertTrue(bool((mapping_single == 1).all()))

            # Two merged segments [7000, 500] from per-request max_len 4000 would
            # pass grid_size * 256 >= 7500 while leaving tokens [4096, 7000) uninitialized.
            fb_multi = cast(
                ForwardBatch,
                types.SimpleNamespace(
                    forward_mode=ForwardMode.EXTEND,
                    batch_size=4,
                    extend_seq_lens_cpu=[4000, 3000, 250, 250],
                    extend_seq_lens=torch.tensor(
                        [4000, 3000, 250, 250], dtype=torch.int32, device="cuda:0"
                    ),
                    extend_num_tokens=7500,
                    input_ids=torch.zeros(7500, dtype=torch.int64, device="cuda:0"),
                    return_logprob=False,
                    is_prefill_only=False,
                    extend_logprob_start_lens_cpu=None,
                ),
            )
            backend.prepare_lora_batch(
                fb_multi, [1, 1, 2, 2], [0, 16, 8, 0], [0.0, 2.0, 2.0, 0.0], False
            )
            assert (
                backend.batch_info is not None and backend.batch_info.moe_lora_info is not None
            ), "prepare_lora_batch must populate moe_lora_info"
            mapping_multi = backend.batch_info.moe_lora_info.token_lora_mapping
            self.assertEqual(tuple(mapping_multi.shape), (7500,))
            self.assertTrue(bool((mapping_multi[:7000] == 1).all()))
            self.assertTrue(bool((mapping_multi[7000:] == 2).all()))


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA for SGLang KL0 kernels")
class TestKl0KernelRegressions(unittest.TestCase):
    def setUp(self) -> None:
        self.device = torch.device("cuda:0")

    def test_grouped_rmsnorm_large_rows_no_int32_overflow(self) -> None:
        from metrl.engines.sglang.kl0.qwen4 import _kl0_grouped_rmsnorm

        # 262200 * 8192 = 2,147,942,400 > INT32_MAX (2,147,483,647).
        rows, width, groups = 262200, 8192, 4
        x = torch.zeros((rows, width), dtype=torch.bfloat16, device=self.device)
        x[-4:] = torch.randn((4, width), dtype=torch.bfloat16, device=self.device)
        w = torch.randn((width,), dtype=torch.bfloat16, device=self.device) * 0.1
        out = _kl0_grouped_rmsnorm(x, w, groups, 1e-6)
        torch.cuda.synchronize()
        tail_ref = _kl0_grouped_rmsnorm(x[-4:].contiguous(), w, groups, 1e-6)
        self.assertTrue(torch.equal(out[-4:], tail_ref))

    def test_gdn_decode_grid_exceeds_65535(self) -> None:
        from metrl.kl0.gdn import kl0_gdn_recurrent_fwd

        bs, hv, hk, k_dim, v_dim = 1024, 64, 16, 32, 16
        q = torch.randn((bs, hk, k_dim), dtype=torch.bfloat16, device=self.device)
        k = torch.randn((bs, hk, k_dim), dtype=torch.bfloat16, device=self.device)
        v = torch.randn((bs, hv, v_dim), dtype=torch.bfloat16, device=self.device)
        g = torch.full((bs, hv), -0.5, dtype=torch.float32, device=self.device)
        beta = torch.full((bs, hv), 0.5, dtype=torch.float32, device=self.device)
        ssm = torch.zeros((bs, hv, v_dim, k_dim), dtype=torch.float32, device=self.device)
        cache_idx = torch.arange(bs, dtype=torch.int32, device=self.device)
        out = kl0_gdn_recurrent_fwd(
            q, k, v, g, beta, ssm_states=ssm, cache_indices=cache_idx, decode_only=True
        )
        self.assertEqual(tuple(out.shape), (bs, hv, v_dim))
        self.assertTrue(bool(torch.isfinite(out).all()))

    def test_qsa_select_decode_clamps_vis_and_rejects_multi_row(self) -> None:
        from metrl.engines.sglang.kl0.qwen4 import install_kl0_qwen4_hooks
        from sglang.srt.layers.attention.qsa import qsa_indexer

        install_kl0_qwen4_hooks()
        fake_indexer = types.SimpleNamespace(
            compress_ratio=4,
            block_topk=2,
            index_n_heads=4,
            index_head_dim=64,
        )
        q = torch.randn((2, 4, 64), dtype=torch.bfloat16, device=self.device)
        # Non-contiguous view of compressed KV cache with 4 visible blocks > block_topk=2
        # so decode genuinely runs the top-k score kernel over non-contiguous strides.
        cache_raw = torch.randn((4, 16, 1, 128), dtype=torch.bfloat16, device=self.device)
        cache_view = cache_raw[..., :64]
        self.assertFalse(cache_view.is_contiguous())
        pt = torch.zeros((2, 2), dtype=torch.int32, device=self.device)
        # Row 0 is a padded CUDA-graph slot (`query_positions=0`) with stale `compressed_lengths=4`.
        cl = torch.tensor([4, 4], dtype=torch.int32, device=self.device)
        q_pos = torch.tensor([0, 17], dtype=torch.int32, device=self.device)
        seq_lens = torch.tensor([1, 18], dtype=torch.int32, device=self.device)

        typed_indexer = cast(qsa_indexer.QSAIndexer, fake_indexer)
        with patch(
            "metrl.engines.sglang.kl0.qwen4.is_batch_invariant_mode_enabled",
            return_value=True,
        ):
            with self.assertRaisesRegex(RuntimeError, "rows_per_request=1"):
                qsa_indexer.QSAIndexer.select_decode_tokens(
                    typed_indexer,
                    q,
                    cache_view,
                    pt,
                    cl,
                    4,
                    q_pos,
                    seq_lens,
                    rows_per_request=2,
                )
            selected = qsa_indexer.QSAIndexer.select_decode_tokens(
                typed_indexer,
                q,
                cache_view,
                pt,
                cl,
                4,
                q_pos,
                seq_lens,
                rows_per_request=1,
            )
            selected_contig = qsa_indexer.QSAIndexer.select_decode_tokens(
                typed_indexer,
                q,
                cache_view.contiguous(),
                pt,
                cl,
                4,
                q_pos,
                seq_lens,
                rows_per_request=1,
            )
            # Prefill head-padding slice: extra padded heads must not alter top-k selection.
            q_prefill = torch.randn((18, 4, 64), dtype=torch.bfloat16, device=self.device)
            q_prefill_padded = torch.cat(
                [
                    q_prefill,
                    torch.full((18, 2, 64), 100.0, dtype=torch.bfloat16, device=self.device),
                ],
                dim=1,
            )
            k_comp = torch.randn((4, 1, 64), dtype=torch.bfloat16, device=self.device)
            row_starts = torch.zeros((18,), dtype=torch.int32, device=self.device)
            row_ends = torch.full((18,), 4, dtype=torch.int32, device=self.device)
            q_pos_pref = torch.arange(18, dtype=torch.int32, device=self.device)
            seq_lens_pref = torch.full((18,), 18, dtype=torch.int32, device=self.device)
            pref_exact = qsa_indexer.QSAIndexer.select_prefill_tokens(
                typed_indexer,
                q_prefill,
                k_comp,
                row_starts,
                row_ends,
                q_pos_pref,
                seq_lens_pref,
            )
            pref_padded = qsa_indexer.QSAIndexer.select_prefill_tokens(
                typed_indexer,
                q_prefill_padded,
                k_comp,
                row_starts,
                row_ends,
                q_pos_pref,
                seq_lens_pref,
            )
        # Row 0 (pos=0): causal_vis=0, tail block 0 appears exactly once (not duplicated).
        self.assertEqual(selected[0].tolist(), [0, -1, -1])
        # Row 1 (pos=17): non-contiguous cache view must match contiguous cache bit for bit.
        self.assertTrue(torch.equal(selected, selected_contig))
        self.assertTrue(torch.equal(pref_exact, pref_padded))

    def test_lora_spaced_layout_is_bi_gated(self) -> None:
        from metrl.engines.sglang.kl0.lora import install_kl0_lora_hooks
        from sglang.srt.lora.backend.torch_backend import TorchNativeLoRABackend

        install_kl0_lora_hooks()
        dummy = object.__new__(TorchNativeLoRABackend)
        with patch(
            "metrl.engines.sglang.kl0.lora.is_batch_invariant_mode_enabled",
            return_value=True,
        ):
            self.assertTrue(dummy.uses_max_rank_spaced_lora_layout)
        # During `ModelRunner.maybe_init_lora_manager()`, BI mode is not enabled yet
        # but `get_exec().deterministic.enable_deterministic_inference` is already True.
        det_exec = types.SimpleNamespace(
            deterministic=types.SimpleNamespace(enable_deterministic_inference=True)
        )
        non_det_exec = types.SimpleNamespace(
            deterministic=types.SimpleNamespace(enable_deterministic_inference=False)
        )
        with (
            patch(
                "metrl.engines.sglang.kl0.lora.is_batch_invariant_mode_enabled",
                return_value=False,
            ),
            patch("metrl.engines.sglang.kl0.lora.get_exec", return_value=det_exec),
        ):
            self.assertTrue(dummy.uses_max_rank_spaced_lora_layout)
        with (
            patch(
                "metrl.engines.sglang.kl0.lora.is_batch_invariant_mode_enabled",
                return_value=False,
            ),
            patch("metrl.engines.sglang.kl0.lora.get_exec", return_value=non_det_exec),
        ):
            self.assertFalse(dummy.uses_max_rank_spaced_lora_layout)

    def test_moe_out_of_range_expert_id_and_topk_fail_fast(self) -> None:
        from metrl.engines.sglang.kl0.moe import kl0_fused_topk_torch_native, kl0_moe_forward
        from sglang.srt.layers.moe.topk import StandardTopKOutput

        num_experts, hidden, inter = 4, 64, 32
        layer = types.SimpleNamespace(
            w13_weight=torch.randn(
                (num_experts, 2 * inter, hidden), dtype=torch.bfloat16, device=self.device
            ),
            w2_weight=torch.randn(
                (num_experts, hidden, inter), dtype=torch.bfloat16, device=self.device
            ),
            moe_runner_config=types.SimpleNamespace(
                activation="silu",
                is_gated=True,
                apply_router_weight_on_input=False,
                no_combine=False,
                routed_scaling_factor=None,
                gemm1_alpha=None,
                gemm1_clamp_limit=None,
                swiglu_limit=None,
                num_fused_shared_experts=0,
            ),
            should_fuse_routed_scaling_factor_in_topk=True,
            moe_tp_size=1,
            moe_ep_size=1,
            quant_method=None,
        )
        x = torch.randn((2, hidden), dtype=torch.bfloat16, device=self.device)
        # Sentinel `eid == num_experts` must be treated as invalid and contribute zero.
        topk_out = StandardTopKOutput(
            topk_weights=torch.tensor(
                [[1.0, 1.0], [1.0, 1.0]], dtype=torch.float32, device=self.device
            ),
            topk_ids=torch.tensor(
                [[num_experts, -1], [num_experts, num_experts + 1]],
                dtype=torch.int32,
                device=self.device,
            ),
            router_logits=torch.zeros((2, num_experts), dtype=torch.bfloat16, device=self.device),
        )
        out = kl0_moe_forward(layer, x, topk_out)
        self.assertTrue(torch.equal(out, torch.zeros_like(out)))

        with patch(
            "metrl.engines.sglang.kl0.moe.is_batch_invariant_mode_enabled",
            return_value=True,
        ):
            with self.assertRaisesRegex(RuntimeError, "bias-free softmax"):
                kl0_fused_topk_torch_native(
                    x,
                    torch.zeros((2, num_experts), dtype=torch.bfloat16, device=self.device),
                    2,
                    True,
                    scoring_func="sigmoid",
                )
            with self.assertRaisesRegex(RuntimeError, "bfloat16"):
                kl0_fused_topk_torch_native(
                    x,
                    torch.zeros((2, num_experts), dtype=torch.float32, device=self.device),
                    2,
                    True,
                )


if __name__ == "__main__":
    unittest.main()
