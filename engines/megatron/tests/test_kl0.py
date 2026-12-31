import unittest
from typing import cast

import torch
import torch.nn.functional as F
from metrl.engines.megatron import loss
from metrl.engines.megatron.engine import _parse_settings
from metrl.engines.megatron.kl0_gdn import (
    kl0_causal_conv1d,
    kl0_gdn_recurrent,
    kl0_l2norm,
)
from metrl.engines.megatron.kl0_moe import (
    _HAVE_TRITON,
    frozen_kl0_grouped_mm,
    kl0_grouped_mm,
    trainable_kl0_grouped_mm,
)
from metrl.engines.megatron.qsa import (
    _select_qsa_blocks,
    qsa_sparse_attention,
)
from metrl.kl0.gdn import kl0_causal_conv1d_fwd, kl0_gdn_recurrent_fwd
from metrl.kl0.moe import build_tiles_from_group_ids
from metrl.kl0.qsa import kl0_qsa_fwd, topk_nonneg_tie_free


class TestKl0Settings(unittest.TestCase):
    def test_kl0_defaults_false_and_accepts_true(self) -> None:
        self.assertFalse(_parse_settings({}).kl0)
        self.assertFalse(_parse_settings({"kl0": False}).kl0)
        self.assertTrue(_parse_settings({"kl0": True}).kl0)
        self.assertTrue(_parse_settings({"kl0": "true"}).kl0)

    def test_kl0_rejects_parallelism_above_one(self) -> None:
        for key in ("tp_size", "pp_size", "ep_size"):
            with self.subTest(setting=key):
                with self.assertRaisesRegex(ValueError, "kl0=true"):
                    _parse_settings({"kl0": True, key: 2})
                parsed = _parse_settings({"kl0": False, key: 2})
                self.assertEqual(getattr(parsed, key), 2)

    def test_kl0_cp_min_tokens_defaults_zero_and_rejects_positive(self) -> None:
        self.assertGreater(_parse_settings({}).cp_min_tokens, 0)
        self.assertEqual(_parse_settings({"kl0": True}).cp_min_tokens, 0)
        self.assertEqual(_parse_settings({"kl0": True, "cp_min_tokens": 0}).cp_min_tokens, 0)
        with self.assertRaisesRegex(ValueError, "context parallelism"):
            _parse_settings({"kl0": True, "cp_min_tokens": 1024})


class TestGatherLogprobsParity(unittest.TestCase):
    def test_2d_matches_1d_identically(self) -> None:
        gen = torch.Generator().manual_seed(0)
        for dtype in (torch.bfloat16, torch.float32):
            with self.subTest(dtype=dtype):
                logits = torch.randn((16, 128), generator=gen, dtype=dtype)
                targets_2d = torch.randint(0, 128, (16, 4), generator=gen, dtype=torch.long)
                lp_2d = loss.gather_logprobs(logits, targets_2d)
                self.assertEqual(lp_2d.shape, (16, 4))
                self.assertEqual(lp_2d.dtype, torch.float32)
                for col in range(targets_2d.shape[1]):
                    lp_1d = loss.gather_logprobs(logits, targets_2d[:, col])
                    self.assertTrue(torch.equal(lp_2d[:, col], lp_1d))


@unittest.skipUnless(torch.cuda.is_available() and _HAVE_TRITON, "CUDA + Triton required")
class TestKl0MoEGroupedMM(unittest.TestCase):
    def setUp(self) -> None:
        self.device = torch.device("cuda:0")

    def test_kl0_grouped_mm_batch_invariance_and_empty(self) -> None:
        gen = torch.Generator(device=self.device).manual_seed(17)
        num_experts, in_dim, out_dim = 8, 256, 384
        weight = torch.randn(
            (num_experts, out_dim, in_dim),
            generator=gen,
            device=self.device,
            dtype=torch.bfloat16,
        )
        probe_e = 3
        probe_x = torch.randn((1, in_dim), generator=gen, device=self.device, dtype=torch.bfloat16)

        empty_offs = torch.zeros((num_experts + 1,), dtype=torch.int64, device=self.device)
        empty_out = kl0_grouped_mm(
            torch.empty((0, in_dim), dtype=torch.bfloat16, device=self.device),
            weight,
            empty_offs,
        )
        self.assertEqual(empty_out.shape, (0, out_dim))
        self.assertEqual(empty_out.dtype, torch.bfloat16)

        ref_counts = [0] * num_experts
        ref_counts[probe_e] = 1
        ref_offs = torch.tensor(
            [0, *torch.tensor(ref_counts).cumsum(0).tolist()],
            dtype=torch.int64,
            device=self.device,
        )
        ref_out = kl0_grouped_mm(probe_x, weight, ref_offs)
        fp32_ref = F.linear(probe_x.float(), weight[probe_e].float()).to(torch.bfloat16)
        self.assertLess(float((ref_out.float() - fp32_ref.float()).abs().max().item()), 0.25)

        for total_m in (1, 2, 7, 17, 63, 64, 65, 69, 70, 97, 128):
            with self.subTest(M=total_m):
                counts = [0] * num_experts
                counts[probe_e] = min(total_m, max(1, total_m - 5))
                rem = total_m - counts[probe_e]
                for idx in range(rem):
                    e = idx if idx < probe_e else idx + 1
                    counts[e % num_experts] += 1
                offs_list = [0]
                for c in counts:
                    offs_list.append(offs_list[-1] + c)
                base_offs = torch.tensor(offs_list, dtype=torch.int64, device=self.device)
                x = torch.randn(
                    (total_m, in_dim), generator=gen, device=self.device, dtype=torch.bfloat16
                )
                probe_pos = offs_list[probe_e] + (counts[probe_e] - 1)
                x[probe_pos] = probe_x[0]
                out = kl0_grouped_mm(x, weight, base_offs)
                self.assertTrue(
                    torch.equal(out[probe_pos], ref_out[0]),
                    f"M={total_m} diverged from M=1 at pos={probe_pos}",
                )

    def test_trainable_and_frozen_kl0_grouped_mm_forward_and_backward(self) -> None:
        gen = torch.Generator(device=self.device).manual_seed(29)
        num_experts, in_dim, out_dim, max_rank = 6, 128, 192, 32
        counts = [0, 5, 67, 1, 16, 6]
        total_m = sum(counts)
        split_sizes = torch.tensor(counts, dtype=torch.int64, device=self.device)
        base_offs = torch.zeros((num_experts + 1,), dtype=torch.int64, device=self.device)
        torch.cumsum(split_sizes, dim=0, out=base_offs[1:])

        x0 = (
            torch.randn((total_m, in_dim), generator=gen, device=self.device, dtype=torch.bfloat16)
            * 0.25
        )
        grad_out = (
            torch.randn((total_m, out_dim), generator=gen, device=self.device, dtype=torch.bfloat16)
            * 0.25
        )
        base_w = (
            torch.randn(
                (num_experts, out_dim, in_dim),
                generator=gen,
                device=self.device,
                dtype=torch.bfloat16,
            )
            * 0.25
        )
        x_base = x0.detach().clone().requires_grad_(True)
        frozen_out = frozen_kl0_grouped_mm(x_base, base_w, base_offs)
        self.assertTrue(torch.equal(frozen_out.detach(), kl0_grouped_mm(x0, base_w, base_offs)))
        frozen_out.backward(grad_out)
        assert x_base.grad is not None, "frozen_kl0_grouped_mm must compute dX"
        frozen_dx_chunks: list[torch.Tensor] = []
        frozen_cursor = 0
        for e, c in enumerate(counts):
            if c > 0:
                frozen_dx_chunks.append(
                    grad_out[frozen_cursor : frozen_cursor + c].float() @ base_w[e].float()
                )
                frozen_cursor += c
        frozen_ref_dx = torch.cat(frozen_dx_chunks, dim=0)
        self.assertLess(float((x_base.grad.float() - frozen_ref_dx).abs().max().item()), 0.15)

        for rank in (7, 16):
            with self.subTest(rank=rank):
                a_full_init = (
                    torch.randn(
                        (num_experts, max_rank, in_dim),
                        generator=gen,
                        device=self.device,
                        dtype=torch.bfloat16,
                    )
                    * 0.25
                )
                b_full_init = (
                    torch.randn(
                        (num_experts, out_dim, max_rank),
                        generator=gen,
                        device=self.device,
                        dtype=torch.bfloat16,
                    )
                    * 0.25
                )

                x_ref = x0.detach().float().requires_grad_(True)
                a_ref = a_full_init[:, :rank, :].detach().float().requires_grad_(True)
                b_ref = b_full_init[:, :, :rank].detach().float().requires_grad_(True)
                ref_chunks: list[torch.Tensor] = []
                cursor = 0
                for e, count in enumerate(counts):
                    if count == 0:
                        continue
                    x_e = x_ref[cursor : cursor + count]
                    mid_e = F.linear(x_e, a_ref[e])
                    ref_chunks.append(F.linear(mid_e, b_ref[e]))
                    cursor += count
                ref_y = torch.cat(ref_chunks, dim=0)
                ref_y.backward(grad_out.float())
                assert (
                    x_ref.grad is not None and a_ref.grad is not None and b_ref.grad is not None
                ), "reference grouped LoRA backward must populate grads"

                x_t = x0.detach().clone().requires_grad_(True)
                a_full = a_full_init.detach().clone().requires_grad_(True)
                b_full = b_full_init.detach().clone().requires_grad_(True)
                mid = trainable_kl0_grouped_mm(x_t, a_full[:, :rank, :], base_offs)
                out = trainable_kl0_grouped_mm(mid, b_full[:, :, :rank], base_offs)
                out.backward(grad_out)
                assert (
                    x_t.grad is not None and a_full.grad is not None and b_full.grad is not None
                ), "trainable_kl0_grouped_mm must populate grads"

                self.assertLess(float((out.float() - ref_y).abs().max().item()), 0.15)
                self.assertLess(float((x_t.grad.float() - x_ref.grad).abs().max().item()), 0.15)
                self.assertLess(
                    float((a_full.grad[:, :rank, :].float() - a_ref.grad).abs().max().item()),
                    0.15,
                )
                self.assertLess(
                    float((b_full.grad[:, :, :rank].float() - b_ref.grad).abs().max().item()),
                    0.15,
                )
                self.assertTrue(torch.equal(a_full.grad[0], torch.zeros_like(a_full.grad[0])))
                self.assertTrue(torch.equal(b_full.grad[0], torch.zeros_like(b_full.grad[0])))
                self.assertTrue(
                    torch.equal(
                        a_full.grad[:, rank:, :], torch.zeros_like(a_full.grad[:, rank:, :])
                    )
                )
                self.assertTrue(
                    torch.equal(
                        b_full.grad[:, :, rank:], torch.zeros_like(b_full.grad[:, :, rank:])
                    )
                )

                x_t2 = x0.detach().clone().requires_grad_(True)
                a_full2 = a_full_init.detach().clone().requires_grad_(True)
                b_full2 = b_full_init.detach().clone().requires_grad_(True)
                mid2 = trainable_kl0_grouped_mm(x_t2, a_full2[:, :rank, :], base_offs)
                out2 = trainable_kl0_grouped_mm(mid2, b_full2[:, :, :rank], base_offs)
                out2.backward(grad_out)
                assert (
                    x_t2.grad is not None and a_full2.grad is not None and b_full2.grad is not None
                ), "repeated trainable_kl0_grouped_mm must populate grads"
                self.assertTrue(torch.equal(out, out2))
                self.assertTrue(torch.equal(x_t.grad, x_t2.grad))
                self.assertTrue(torch.equal(a_full.grad, a_full2.grad))
                self.assertTrue(torch.equal(b_full.grad, b_full2.grad))

    def test_non_multiple_of_64_and_rank_1_grouped_mm(self) -> None:
        gen = torch.Generator(device=self.device).manual_seed(29)
        counts = [3, 0, 11, 5]
        base_offs = torch.tensor([0, 3, 3, 14, 19], dtype=torch.int64, device=self.device)
        x = torch.randn((19, 37), generator=gen, device=self.device, dtype=torch.bfloat16)
        a_w = torch.randn((4, 1, 37), generator=gen, device=self.device, dtype=torch.bfloat16)
        b_w = torch.randn((4, 73, 1), generator=gen, device=self.device, dtype=torch.bfloat16)
        dy = torch.randn((19, 73), generator=gen, device=self.device, dtype=torch.bfloat16) * 0.25

        x_ref = x.detach().float().requires_grad_(True)
        a_ref = a_w.detach().float().requires_grad_(True)
        b_ref = b_w.detach().float().requires_grad_(True)
        refs: list[torch.Tensor] = []
        cursor = 0
        for e, c in enumerate(counts):
            if c > 0:
                refs.append(F.linear(F.linear(x_ref[cursor : cursor + c], a_ref[e]), b_ref[e]))
                cursor += c
        y_ref = torch.cat(refs, dim=0)
        y_ref.backward(dy.float())
        assert x_ref.grad is not None and a_ref.grad is not None and b_ref.grad is not None, (
            "reference rank-1 grouped_mm backward must populate grads"
        )

        x_t = x.detach().clone().requires_grad_(True)
        a_t = a_w.detach().clone().requires_grad_(True)
        b_t = b_w.detach().clone().requires_grad_(True)
        mid = trainable_kl0_grouped_mm(x_t, a_t, base_offs)
        out = trainable_kl0_grouped_mm(mid, b_t, base_offs)
        out.backward(dy)
        assert x_t.grad is not None and a_t.grad is not None and b_t.grad is not None, (
            "rank-1 trainable_kl0_grouped_mm backward must populate grads"
        )
        self.assertLess(float((out.float() - y_ref).abs().max().item()), 0.1)
        self.assertLess(float((x_t.grad.float() - x_ref.grad).abs().max().item()), 0.1)
        self.assertLess(float((a_t.grad.float() - a_ref.grad).abs().max().item()), 0.1)
        self.assertLess(float((b_t.grad.float() - b_ref.grad).abs().max().item()), 0.1)
        self.assertTrue(torch.equal(a_t.grad[1], torch.zeros_like(a_t.grad[1])))
        self.assertTrue(torch.equal(b_t.grad[1], torch.zeros_like(b_t.grad[1])))

        # Zero-group tile build must return empty tiles cleanly even when num_rows >= 64.
        empty_tiles = build_tiles_from_group_ids(
            torch.zeros((128,), dtype=torch.int32, device=self.device), num_groups=0
        )
        self.assertEqual(empty_tiles.max_m_blocks, 0)


@unittest.skipUnless(torch.cuda.is_available() and _HAVE_TRITON, "CUDA + Triton required")
class TestKl0GdnRecurrent(unittest.TestCase):
    def setUp(self) -> None:
        self.device = torch.device("cuda:0")

    def test_causal_conv1d_and_l2norm_forward_backward(self) -> None:
        gen = torch.Generator(device=self.device).manual_seed(31)
        total_t, dim = 45, 256
        cu_list = [0, 17, 45]
        cu = torch.tensor(cu_list, dtype=torch.int32, device=self.device)
        x0 = torch.randn((total_t, dim), generator=gen, device=self.device, dtype=torch.bfloat16)
        w0 = torch.randn((dim, 4), generator=gen, device=self.device, dtype=torch.bfloat16) * 0.25
        dy = torch.randn((total_t, dim), generator=gen, device=self.device, dtype=torch.bfloat16)

        x_ref = x0.detach().double().requires_grad_(True)
        w_ref = w0.detach().double()
        ref_parts: list[torch.Tensor] = []
        for s_idx in range(len(cu_list) - 1):
            bos, eos = cu_list[s_idx], cu_list[s_idx + 1]
            seg = x_ref[bos:eos]
            padded = F.pad(seg, (0, 0, 3, 0))
            acc = (
                padded[:-3] * w_ref[:, 0]
                + padded[1:-2] * w_ref[:, 1]
                + padded[2:-1] * w_ref[:, 2]
                + padded[3:] * w_ref[:, 3]
            )
            ref_parts.append(F.silu(acc))
        y_ref = torch.cat(ref_parts, dim=0)
        y_ref.backward(dy.double())
        assert x_ref.grad is not None, "reference conv1d backward must populate x_ref.grad"

        x_t = x0.detach().clone().requires_grad_(True)
        y_t = kl0_causal_conv1d(x_t, w0, cu, use_silu=True)
        y_t.backward(dy)
        assert x_t.grad is not None, "kl0_causal_conv1d backward must populate x_t.grad"
        self.assertLess(float((y_t.double() - y_ref).abs().max().item()), 5e-2)
        self.assertLess(float((x_t.grad.double() - x_ref.grad).abs().max().item()), 5e-2)

        y_single = kl0_causal_conv1d(x0[:17], w0, None, use_silu=True)
        self.assertTrue(torch.equal(y_t.detach()[:17], y_single))

        ln_x0 = torch.randn(
            (total_t, 4, 64), generator=gen, device=self.device, dtype=torch.bfloat16
        )
        ln_dy = torch.randn_like(ln_x0)
        ln_ref = ln_x0.detach().double().requires_grad_(True)
        ln_y_ref = ln_ref * torch.rsqrt((ln_ref * ln_ref).sum(dim=-1, keepdim=True) + 1e-6)
        ln_y_ref.backward(ln_dy.double())
        assert ln_ref.grad is not None, "reference l2norm backward must populate ln_ref.grad"

        ln_t = ln_x0.detach().clone().requires_grad_(True)
        ln_y = kl0_l2norm(ln_t)
        ln_y.backward(ln_dy)
        assert ln_t.grad is not None, "kl0_l2norm backward must populate ln_t.grad"
        self.assertLess(float((ln_y.double() - ln_y_ref).abs().max().item()), 1e-2)
        self.assertLess(float((ln_t.grad.double() - ln_ref.grad).abs().max().item()), 5e-2)

    def test_gdn_recurrent_forward_backward_thd_and_invariance(self) -> None:
        gen = torch.Generator(device=self.device).manual_seed(43)
        total_t, hk, hv, k_dim, v_dim = 81, 4, 8, 64, 64
        cu_list = [0, 19, 81]
        cu = torch.tensor(cu_list, dtype=torch.int32, device=self.device)
        q0 = kl0_l2norm(
            torch.randn(
                (total_t, hk, k_dim), generator=gen, device=self.device, dtype=torch.bfloat16
            )
        )
        k0 = kl0_l2norm(
            torch.randn(
                (total_t, hk, k_dim), generator=gen, device=self.device, dtype=torch.bfloat16
            )
        )
        v0 = (
            torch.randn(
                (total_t, hv, v_dim), generator=gen, device=self.device, dtype=torch.bfloat16
            )
            * 0.5
        )
        g0 = -F.softplus(
            torch.randn((total_t, hv), generator=gen, device=self.device, dtype=torch.float32) - 1.0
        )
        g0[7, 0] = -80.0
        b0 = torch.sigmoid(
            torch.randn((total_t, hv), generator=gen, device=self.device, dtype=torch.float32)
        )
        do = (
            torch.randn(
                (total_t, hv, v_dim), generator=gen, device=self.device, dtype=torch.bfloat16
            )
            * 0.5
        )

        qr = q0.detach().double().requires_grad_(True)
        kr = k0.detach().double().requires_grad_(True)
        vr = v0.detach().double().requires_grad_(True)
        gr = g0.detach().double().requires_grad_(True)
        br = b0.detach().double().requires_grad_(True)
        scale = k_dim**-0.5
        outs: list[torch.Tensor] = []
        for s_idx in range(len(cu_list) - 1):
            bos, eos = cu_list[s_idx], cu_list[s_idx + 1]
            state = torch.zeros((hv, v_dim, k_dim), dtype=torch.float64, device=self.device)
            for t in range(bos, eos):
                qt = qr[t].repeat_interleave(hv // hk, dim=0) * scale
                kt = kr[t].repeat_interleave(hv // hk, dim=0)
                vt = vr[t]
                gt = torch.exp(gr[t])[:, None, None]
                bt = br[t][:, None]
                state = state * gt
                v_pred = (state * kt[:, None, :]).sum(dim=-1)
                delta = (vt - v_pred) * bt
                state = state + delta[:, :, None] * kt[:, None, :]
                outs.append((state * qt[:, None, :]).sum(dim=-1))
        o_ref = torch.stack(outs, dim=0)
        o_ref.backward(do.double())
        assert (
            qr.grad is not None
            and kr.grad is not None
            and vr.grad is not None
            and gr.grad is not None
            and br.grad is not None
        ), "reference GDN backward must populate all input grads"

        qt_in = q0.detach().clone().requires_grad_(True)
        kt_in = k0.detach().clone().requires_grad_(True)
        vt_in = v0.detach().clone().requires_grad_(True)
        gt_in = g0.detach().clone().requires_grad_(True)
        bt_in = b0.detach().clone().requires_grad_(True)
        out = kl0_gdn_recurrent(qt_in, kt_in, vt_in, gt_in, bt_in, cu)
        out.backward(do)
        assert (
            qt_in.grad is not None
            and kt_in.grad is not None
            and vt_in.grad is not None
            and gt_in.grad is not None
            and bt_in.grad is not None
        ), "kl0_gdn_recurrent backward must populate all input grads"

        self.assertLess(float((out.double() - o_ref).abs().max().item()), 1e-2)
        self.assertLess(float((qt_in.grad.double() - qr.grad).abs().max().item()), 1e-2)
        self.assertLess(float((kt_in.grad.double() - kr.grad).abs().max().item()), 1e-2)
        self.assertLess(float((vt_in.grad.double() - vr.grad).abs().max().item()), 1e-2)
        self.assertLess(float((gt_in.grad.double() - gr.grad).abs().max().item()), 1e-4)
        self.assertLess(float((bt_in.grad.double() - br.grad).abs().max().item()), 1e-4)

        out_doc0 = kl0_gdn_recurrent(q0[:19], k0[:19], v0[:19], g0[:19], b0[:19], None)
        self.assertTrue(torch.equal(out.detach()[:19], out_doc0))

    def test_gdn_grid_exceeds_65535_and_nonsquare_and_chunked_state_carry(self) -> None:
        # Catches gridDim.y overflow when num_seqs * hv >= 65536.
        num_seqs, hv, hk, k_dim, v_dim = 1024, 64, 16, 32, 16
        cu_large = torch.arange(0, num_seqs + 1, dtype=torch.int32, device=self.device)
        q_l = torch.randn((num_seqs, hk, k_dim), device=self.device, dtype=torch.bfloat16)
        k_l = torch.randn((num_seqs, hk, k_dim), device=self.device, dtype=torch.bfloat16)
        v_l = torch.randn((num_seqs, hv, v_dim), device=self.device, dtype=torch.bfloat16)
        g_l = torch.full((num_seqs, hv), -0.5, device=self.device, dtype=torch.float32)
        b_l = torch.full((num_seqs, hv), 0.5, device=self.device, dtype=torch.float32)
        q_l.requires_grad_(True)
        out_l = kl0_gdn_recurrent(q_l, k_l, v_l, g_l, b_l, cu_large)
        out_l.sum().backward()
        assert q_l.grad is not None, "large-grid GDN backward must populate q_l.grad"
        self.assertTrue(bool(torch.isfinite(out_l).all()))
        self.assertTrue(bool(torch.isfinite(q_l.grad).all()))

        # Chunked no-grad state carry must match full unchunked forward bit for bit.
        gen = torch.Generator(device=self.device).manual_seed(47)
        seq_len, dim_c = 55, 64
        x_c = torch.randn((seq_len, dim_c), generator=gen, device=self.device, dtype=torch.bfloat16)
        w_c = torch.randn((dim_c, 4), generator=gen, device=self.device, dtype=torch.bfloat16) * 0.2
        full_conv = kl0_causal_conv1d_fwd(x_c, w_c, None, use_silu=True)
        conv_state = torch.zeros((1, dim_c, 3), dtype=torch.bfloat16, device=self.device)
        slot0 = torch.zeros((1,), dtype=torch.int32, device=self.device)
        has_init = torch.ones((1,), dtype=torch.int8, device=self.device)
        conv_parts: list[torch.Tensor] = []
        for lo in range(0, seq_len, 17):
            hi = min(lo + 17, seq_len)
            conv_parts.append(
                kl0_causal_conv1d_fwd(
                    x_c[lo:hi],
                    w_c,
                    torch.tensor([0, hi - lo], dtype=torch.int32, device=self.device),
                    conv_states=conv_state,
                    cache_indices=slot0,
                    has_initial_state=has_init,
                    use_silu=True,
                )
            )
        self.assertTrue(torch.equal(full_conv, torch.cat(conv_parts, dim=0)))

        q_ns = kl0_l2norm(
            torch.randn((seq_len, 2, 64), generator=gen, device=self.device, dtype=torch.bfloat16)
        )
        k_ns = kl0_l2norm(
            torch.randn((seq_len, 2, 64), generator=gen, device=self.device, dtype=torch.bfloat16)
        )
        v_ns = torch.randn(
            (seq_len, 4, 32), generator=gen, device=self.device, dtype=torch.bfloat16
        )
        g_ns = -F.softplus(
            torch.randn((seq_len, 4), generator=gen, device=self.device, dtype=torch.float32)
        )
        b_ns = torch.sigmoid(
            torch.randn((seq_len, 4), generator=gen, device=self.device, dtype=torch.float32)
        )
        full_gdn = kl0_gdn_recurrent_fwd(q_ns, k_ns, v_ns, g_ns, b_ns, None)
        ssm_state = torch.zeros((1, 4, 32, 64), dtype=torch.float32, device=self.device)
        gdn_parts: list[torch.Tensor] = []
        for lo in range(0, seq_len, 17):
            hi = min(lo + 17, seq_len)
            gdn_parts.append(
                kl0_gdn_recurrent_fwd(
                    q_ns[lo:hi],
                    k_ns[lo:hi],
                    v_ns[lo:hi],
                    g_ns[lo:hi],
                    b_ns[lo:hi],
                    torch.tensor([0, hi - lo], dtype=torch.int32, device=self.device),
                    ssm_states=ssm_state,
                    cache_indices=slot0,
                    has_initial_state=has_init,
                )
            )
        self.assertTrue(torch.equal(full_gdn, torch.cat(gdn_parts, dim=0)))

        # Stateless decode_only=True (no state tensors) must compute 1-token steps
        # rather than zeroing outputs.
        cu_ones = torch.arange(0, 5, dtype=torch.int32, device=self.device)
        conv_dec_stateless = kl0_causal_conv1d_fwd(x_c[:4], w_c, None, decode_only=True)
        conv_ext_ones = kl0_causal_conv1d_fwd(x_c[:4], w_c, cu_ones, decode_only=False)
        self.assertTrue(torch.equal(conv_dec_stateless, conv_ext_ones))
        gdn_dec_stateless = kl0_gdn_recurrent_fwd(
            q_ns[:4], k_ns[:4], v_ns[:4], g_ns[:4], b_ns[:4], None, decode_only=True
        )
        gdn_ext_ones = kl0_gdn_recurrent_fwd(
            q_ns[:4], k_ns[:4], v_ns[:4], g_ns[:4], b_ns[:4], cu_ones, decode_only=False
        )
        self.assertTrue(torch.equal(gdn_dec_stateless, gdn_ext_ones))


@unittest.skipUnless(torch.cuda.is_available() and _HAVE_TRITON, "CUDA + Triton required")
class TestKl0Qsa(unittest.TestCase):
    def setUp(self) -> None:
        self.device = torch.device("cuda:0")

    def test_topk_nonneg_tie_free_is_invariant_to_trailing_column_padding(self) -> None:
        rows, active_cols, wide_cols, k = 16, 600, 2048, 512
        gen = torch.Generator(device=self.device).manual_seed(53)
        raw = torch.randn(
            (rows, active_cols), generator=gen, device=self.device, dtype=torch.float32
        )
        narrow = torch.where(raw > 0.0, raw, 0.0)
        wide = torch.full((rows, wide_cols), float("-inf"), device=self.device, dtype=torch.float32)
        wide[:, :active_cols] = narrow
        idx_narrow = topk_nonneg_tie_free(narrow, k)
        idx_wide = topk_nonneg_tie_free(wide, k)
        self.assertTrue(torch.equal(idx_narrow, idx_wide))
        all_zero = torch.zeros((2, 600), device=self.device, dtype=torch.float32)
        expected = torch.arange(k, dtype=torch.int32, device=self.device).unsqueeze(0).expand(2, -1)
        self.assertTrue(torch.equal(topk_nonneg_tie_free(all_zero, k), expected))

    def test_kl0_qsa_forward_backward_and_prefix_invariance(self) -> None:
        gen = torch.Generator(device=self.device).manual_seed(61)
        seq_len, hq, hkv, head_dim = 64, 4, 2, 64
        compress_ratio, block_topk = 4, 6
        idx_heads, idx_dim = 4, 64
        scale = head_dim**-0.5

        q0 = (
            torch.randn(
                (seq_len, hq, head_dim), generator=gen, device=self.device, dtype=torch.bfloat16
            )
            * 0.5
        )
        k0 = (
            torch.randn(
                (seq_len, hkv, head_dim), generator=gen, device=self.device, dtype=torch.bfloat16
            )
            * 0.5
        )
        v0 = (
            torch.randn(
                (seq_len, hkv, head_dim), generator=gen, device=self.device, dtype=torch.bfloat16
            )
            * 0.5
        )
        do = torch.randn_like(q0) * 0.5
        idx_q = torch.randn(
            (seq_len, idx_heads, idx_dim), generator=gen, device=self.device, dtype=torch.bfloat16
        )
        idx_k = torch.randn(
            (1, seq_len // compress_ratio, idx_dim),
            generator=gen,
            device=self.device,
            dtype=torch.bfloat16,
        )

        sel_full = _select_qsa_blocks(
            idx_q,
            idx_k,
            [0],
            [seq_len],
            compress_ratio=compress_ratio,
            block_topk=block_topk,
            kl0=True,
        )
        prefix = 40
        sel_pref = _select_qsa_blocks(
            idx_q[:prefix],
            idx_k[:, : prefix // compress_ratio],
            [0],
            [prefix],
            compress_ratio=compress_ratio,
            block_topk=block_topk,
            kl0=True,
        )
        out_full_det = qsa_sparse_attention(q0, k0, v0, sel_full, scale=scale, kl0=True)
        out_pref_det = qsa_sparse_attention(
            q0[:prefix], k0[:prefix], v0[:prefix], sel_pref, scale=scale, kl0=True
        )
        self.assertTrue(torch.equal(out_full_det[:prefix], out_pref_det))

        mask = torch.zeros((seq_len, seq_len), dtype=torch.bool, device=self.device)
        bstarts = sel_full.block_starts.cpu().tolist()
        for t in range(seq_len):
            for st in bstarts[t]:
                if st >= 0:
                    hi = min(st + compress_ratio, t + 1)
                    mask[t, st:hi] = True
        qr = q0.detach().double().requires_grad_(True)
        kr = k0.detach().double().requires_grad_(True)
        vr = v0.detach().double().requires_grad_(True)
        group = hq // hkv
        k_rep = kr.repeat_interleave(group, dim=1)
        v_rep = vr.repeat_interleave(group, dim=1)
        scores = torch.einsum("thd,shd->hts", qr, k_rep) * scale
        scores = scores.masked_fill(~mask.unsqueeze(0), float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        o_ref = torch.einsum("hts,shd->thd", probs, v_rep)
        o_ref.backward(do.double())
        assert qr.grad is not None and kr.grad is not None and vr.grad is not None, (
            "reference QSA backward must populate grads"
        )

        qt = q0.detach().clone().requires_grad_(True)
        kt = k0.detach().clone().requires_grad_(True)
        vt = v0.detach().clone().requires_grad_(True)
        out_t = qsa_sparse_attention(qt, kt, vt, sel_full, scale=scale, kl0=True)
        out_t.backward(do)
        assert qt.grad is not None and kt.grad is not None and vt.grad is not None, (
            "KL0 QSA backward must populate grads"
        )
        self.assertLess(float((out_t.double() - o_ref).abs().max().item()), 1e-2)
        self.assertLess(float((qt.grad.double() - qr.grad).abs().max().item()), 2e-2)
        self.assertLess(float((kt.grad.double() - kr.grad).abs().max().item()), 2e-2)
        self.assertLess(float((vt.grad.double() - vr.grad).abs().max().item()), 2e-2)

        qt2 = q0.detach().clone().requires_grad_(True)
        kt2 = k0.detach().clone().requires_grad_(True)
        vt2 = v0.detach().clone().requires_grad_(True)
        out_t2 = qsa_sparse_attention(qt2, kt2, vt2, sel_full, scale=scale, kl0=True)
        out_t2.backward(do)
        assert qt2.grad is not None and kt2.grad is not None and vt2.grad is not None, (
            "repeated KL0 QSA backward must populate grads"
        )
        self.assertTrue(torch.equal(out_t.detach(), out_t2.detach()))
        self.assertTrue(torch.equal(qt.grad, qt2.grad))
        self.assertTrue(torch.equal(kt.grad, kt2.grad))
        self.assertTrue(torch.equal(vt.grad, vt2.grad))

    def test_kl0_qsa_empty_row_no_nan_and_packed_thd_and_no_block_ids(self) -> None:
        gen = torch.Generator(device=self.device).manual_seed(67)
        q = torch.randn((4, 4, 64), generator=gen, device=self.device, dtype=torch.bfloat16)
        k = torch.randn((8, 2, 64), generator=gen, device=self.device, dtype=torch.bfloat16)
        v = torch.randn((8, 2, 64), generator=gen, device=self.device, dtype=torch.bfloat16)
        req_to_token = torch.arange(8, dtype=torch.int32, device=self.device).unsqueeze(0)
        row_req = torch.zeros(4, dtype=torch.int32, device=self.device)
        q_pos = torch.tensor([0, -1, 3, 5], dtype=torch.int32, device=self.device)
        blk_starts = torch.tensor(
            [[0, -1], [-1, -1], [0, -1], [0, 4]], dtype=torch.int32, device=self.device
        )
        blk_lens = torch.tensor([1, 0, 1, 2], dtype=torch.int32, device=self.device)
        out, lse = kl0_qsa_fwd(
            q,
            k,
            v,
            req_to_token,
            row_req,
            q_pos,
            blk_starts,
            blk_lens,
            scale=64**-0.5,
            compress_ratio=4,
        )
        self.assertTrue(bool(torch.isfinite(out).all()))
        self.assertTrue(torch.equal(out[1], torch.zeros_like(out[1])))
        self.assertTrue(bool(torch.isneginf(lse[1]).all()))

        # Multi-document packed THD selection + need_block_ids=False parity across
        # non-multiple-of-4 doc lengths and non-zero document offsets.
        doc_lens = [19, 28]
        total_t = sum(doc_lens)
        q_thd = torch.randn(
            (total_t, 4, 64), generator=gen, device=self.device, dtype=torch.bfloat16
        )
        k_thd = torch.randn(
            (total_t, 2, 64), generator=gen, device=self.device, dtype=torch.bfloat16
        )
        v_thd = torch.randn(
            (total_t, 2, 64), generator=gen, device=self.device, dtype=torch.bfloat16
        )
        idx_q = torch.randn(
            (total_t, 4, 64), generator=gen, device=self.device, dtype=torch.bfloat16
        )
        idx_k = torch.randn((2, 7, 64), generator=gen, device=self.device, dtype=torch.bfloat16)
        sel_thd = _select_qsa_blocks(
            idx_q,
            idx_k,
            [0, 19],
            doc_lens,
            compress_ratio=4,
            block_topk=4,
            kl0=True,
            need_block_ids=False,
        )
        out_thd = qsa_sparse_attention(q_thd, k_thd, v_thd, sel_thd, scale=64**-0.5, kl0=True)
        sel_d0 = _select_qsa_blocks(
            idx_q[:19], idx_k[0:1, :4], [0], [19], compress_ratio=4, block_topk=4, kl0=True
        )
        out_d0 = qsa_sparse_attention(
            q_thd[:19], k_thd[:19], v_thd[:19], sel_d0, scale=64**-0.5, kl0=True
        )
        sel_d1 = _select_qsa_blocks(
            idx_q[19:], idx_k[1:2, :7], [0], [28], compress_ratio=4, block_topk=4, kl0=True
        )
        out_d1 = qsa_sparse_attention(
            q_thd[19:], k_thd[19:], v_thd[19:], sel_d1, scale=64**-0.5, kl0=True
        )
        self.assertTrue(torch.equal(out_thd[:19], out_d0))
        self.assertTrue(torch.equal(out_thd[19:], out_d1))


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class TestChunkedQwen4Ops(unittest.TestCase):
    def setUp(self) -> None:
        self.device = torch.device("cuda:0")

    def test_checkpoint_no_inplace_corruption_and_cp_bypass(self) -> None:
        from megatron.bridge.models.qwen.modeling_qwen4_exp.gated_residual import (
            GatedResidualHyperConnection,
        )
        from megatron.bridge.models.qwen.modeling_qwen4_exp.model import (
            Qwen4ExpTransformerLayer,
        )
        from megatron.bridge.models.qwen.modeling_qwen4_exp.per_layer_embedding import (
            PerLayerEmbedding,
        )
        from megatron.core.transformer.transformer_config import TransformerConfig
        from metrl.engines.megatron.offload import BoundaryOffloadPool, _OffloadedCheckpointFn
        from metrl.engines.megatron.qwen4 import install_chunked_qwen4_ops

        cfg = TransformerConfig(
            num_layers=2,
            hidden_size=64,
            num_attention_heads=4,
            bf16=True,
            params_dtype=torch.bfloat16,
        )
        cfg.mhc_num_residual_streams = 4
        for attr, val in (
            ("mhc_gated_residual_rank", 16),
            ("mhc_init_alpha", 0.01),
            ("mhc_norm_eps", 1e-6),
            ("layernorm_epsilon", 1e-6),
            ("use_fused_hc_mix", False),
            ("mhc_rmsnorm_eps", 1e-6),
        ):
            setattr(cfg, attr, val)

        class _DummyHcLayer(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.hc = GatedResidualHyperConnection(cfg, layer_number=1, use_combine=True)
                self.w = torch.nn.Parameter(torch.randn(64, 64, dtype=torch.bfloat16) * 0.02)

            def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
                block_in, inj = self.hc._mix(hidden_states)
                assert inj is not None, "use_combine=True must produce an inject tensor"
                x = block_in @ self.w
                return self.hc._inject(hidden_states, inj, x, None, self.hc.n)

        torch.manual_seed(0)
        layer_ref = _DummyHcLayer().to(device=self.device, dtype=torch.bfloat16)
        layer_chk = _DummyHcLayer().to(device=self.device, dtype=torch.bfloat16)
        layer_chk.load_state_dict(layer_ref.state_dict())

        q4_ops = install_chunked_qwen4_ops(
            [layer_chk], kl0=False, chunk_tokens=32, no_grad_trigger=64
        )
        self.assertEqual(q4_ops.patched, 1)
        # Re-installing must be idempotent.
        self.assertEqual(
            install_chunked_qwen4_ops(
                [layer_chk], kl0=False, chunk_tokens=32, no_grad_trigger=64
            ).patched,
            0,
        )

        x0 = torch.randn((96, 1, 256), device=self.device, dtype=torch.bfloat16)

        # Pure no-grad forward with explicit inplace_no_grad() reuses the input buffer
        # in-place and matches the unpatched reference.
        with torch.no_grad():
            y_ref_ng = layer_ref(x0.clone())
        x_in = x0.clone()
        with torch.no_grad(), q4_ops.inplace_no_grad():
            y_chk_ng = layer_chk(x_in)
        self.assertEqual(y_chk_ng.data_ptr(), x_in.data_ptr())
        torch.testing.assert_close(y_chk_ng, y_ref_ng, atol=1e-2, rtol=1e-2)

        # Checkpointed forward_backward outside inplace_no_grad() (both on-GPU and
        # BoundaryOffloadPool-offloaded) must never mutate input and must match unpatched
        # gradients.
        x_ref = x0.clone().requires_grad_(True)
        y_ref = cast(
            torch.Tensor,
            _OffloadedCheckpointFn.apply(layer_ref, None, None, 0, None, False, 0, x_ref, None),
        )
        (y_ref.float() ** 2).mean().backward()
        assert layer_ref.w.grad is not None and x_ref.grad is not None, (
            "reference checkpointed backward must populate grads"
        )
        ref_w_grad = layer_ref.w.grad.clone()
        ref_x_grad = x_ref.grad.clone()

        for use_offload in (False, True):
            with self.subTest(use_offload=use_offload):
                layer_chk.zero_grad(set_to_none=True)
                pool: BoundaryOffloadPool | None = None
                if use_offload:
                    pool = BoundaryOffloadPool(num_layers=2, device=self.device)
                    pool.configure(
                        pack_tokens=96,
                        boundary_bytes_per_token=256 * 2,
                        working_bytes=0,
                        force_offload_layers=1,
                    )
                try:
                    x_chk = x0.clone().requires_grad_(True)
                    y_chk = cast(
                        torch.Tensor,
                        _OffloadedCheckpointFn.apply(
                            layer_chk, None, None, 0, pool, use_offload, 0, x_chk, None
                        ),
                    )
                    self.assertTrue(torch.equal(x_chk.detach(), x0))
                    (y_chk.float() ** 2).mean().backward()
                    assert layer_chk.w.grad is not None and x_chk.grad is not None, (
                        "checkpointed backward must populate weight and input grads"
                    )
                    torch.testing.assert_close(layer_chk.w.grad, ref_w_grad, atol=1e-2, rtol=1e-2)
                    torch.testing.assert_close(x_chk.grad, ref_x_grad, atol=1e-2, rtol=1e-2)
                finally:
                    if pool is not None:
                        pool.close()

        # CP bypass: when cp_active() returns True, both PerLayerEmbedding.forward and
        # Qwen4ExpTransformerLayer._forward_attention must delegate to their original
        # methods (preserving CP halo exchange) instead of zero-halo _run_chunked_ple.
        class _FakePle(PerLayerEmbedding):
            def __init__(self) -> None:
                torch.nn.Module.__init__(self)
                self.conv_calls = 0
                self.orig_fwd_calls = 0
                self.halo = 6
                self.conv_kernel_size = 4
                self.conv_dilation = 2
                self.config = cfg

            def _causal_dilated_conv(
                self, x: torch.Tensor, positions: torch.Tensor
            ) -> torch.Tensor:
                self.conv_calls += 1
                return x

            def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
                self.orig_fwd_calls += 1
                return self._causal_dilated_conv(
                    hidden_states, torch.arange(hidden_states.shape[0])
                )

        class _FakeQwen4Layer(Qwen4ExpTransformerLayer):
            def __init__(self, ple: PerLayerEmbedding) -> None:
                torch.nn.Module.__init__(self)
                self.per_layer_embedding = ple
                self.orig_attn_calls = 0

            def _forward_attention(
                self, hidden_states: torch.Tensor, *_args: object, **_kwargs: object
            ) -> tuple[torch.Tensor, torch.Tensor | None]:
                self.orig_attn_calls += 1
                return hidden_states, None

        fake_ple = _FakePle()
        fake_layer = _FakeQwen4Layer(fake_ple)
        cp_flag = [True]
        ple_ops = install_chunked_qwen4_ops(
            [fake_layer],
            kl0=False,
            cp_active=lambda: cp_flag[0],
            chunk_tokens=32,
            no_grad_trigger=64,
        )
        self.assertEqual(ple_ops.patched, 2)
        with torch.no_grad():
            out_cp = fake_ple(x0)
            attn_out_cp, _ = fake_layer._forward_attention(x0)
        self.assertTrue(torch.equal(out_cp, x0))
        self.assertTrue(torch.equal(attn_out_cp, x0))
        self.assertEqual(fake_ple.orig_fwd_calls, 1)
        self.assertEqual(fake_ple.conv_calls, 1)
        self.assertEqual(fake_layer.orig_attn_calls, 1)


if __name__ == "__main__":
    unittest.main()
