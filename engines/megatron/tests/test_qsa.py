"""Parity, determinism, and CUDA Graph capture tests for the Triton QSA
block-sparse attention fast path (`metrl.engines.megatron.qsa`).

Run on a CUDA host with `.venv-megatron`:
    CUDA_VISIBLE_DEVICES=0 .venv-megatron/bin/python -m unittest \
        engines/megatron/tests/test_qsa.py -v
"""

import math
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F
from metrl.engines.megatron.qsa import (
    _HAVE_TRITON,
    QsaIndexedSelection,
    _select_qsa_blocks,
    qsa_sparse_attention,
)


def _reference_qsa_mask(
    doc_lens: list[int],
    selection: QsaIndexedSelection,
    device: torch.device,
) -> torch.Tensor:
    """Materializes the exact `[1, T, T]` boolean attention mask directly from
    `selection.block_starts` and causal boundaries for FP32 SDPA parity."""
    total = sum(doc_lens)
    mask = torch.zeros((total, total), dtype=torch.bool, device=device)
    r = selection.compress_ratio
    starts = selection.block_starts.cpu().tolist()
    cur = 0
    for length in doc_lens:
        for local_pos in range(length):
            t = cur + local_pos
            for bs in starts[t]:
                if bs < 0:
                    continue
                hi = min(bs + r, t + 1, cur + length)
                if bs < hi:
                    mask[t, bs:hi] = True
        cur += length
    return mask.unsqueeze(0)


def _upstream_qsa_mask(
    q_idx: torch.Tensor,
    pooled: torch.Tensor,
    doc_lens: list[int],
    *,
    compress_ratio: int,
    block_topk: int,
) -> torch.Tensor | None:
    """Computes the exact boolean mask selected by upstream `select_document_blocks`
    so `_select_qsa_blocks` is verified directly against Megatron-Bridge."""
    try:
        from megatron.bridge.models.qwen.modeling_qwen4_exp.qsa_selection import (
            select_document_blocks,
        )
    except ImportError:
        return None

    device = q_idx.device
    total = sum(doc_lens)
    max_comp = int(pooled.shape[1])
    doc_ids = torch.cat(
        [
            torch.full((length,), idx, dtype=torch.int32, device=device)
            for idx, length in enumerate(doc_lens)
        ]
    )
    positions = torch.cat(
        [torch.arange(length, dtype=torch.int32, device=device) for length in doc_lens]
    )
    blocks_per_doc = torch.tensor(
        [length // compress_ratio for length in doc_lens], dtype=torch.long, device=device
    )
    block_valid = torch.arange(max_comp, device=device).unsqueeze(0) < blocks_per_doc.unsqueeze(1)
    bits, _ = select_document_blocks(
        q_idx,
        pooled,
        block_valid,
        doc_ids,
        positions,
        compress_ratio=compress_ratio,
        block_topk=block_topk,
        unpacked_sequence_length=doc_lens[0] if len(doc_lens) == 1 else None,
    )
    nbytes = int(bits.shape[1])
    bits_cpu = bits.cpu()
    mask = torch.zeros((total, total), dtype=torch.bool)
    max_blk = nbytes * 8
    byte_idx = torch.arange(max_blk) // 8
    bit_idx = torch.arange(max_blk) & 7
    cur = 0
    for length in doc_lens:
        blk_sel = ((bits_cpu[cur : cur + length, byte_idx] >> bit_idx) & 1).bool()
        for local_pos in range(length):
            t = cur + local_pos
            for blk in torch.nonzero(blk_sel[local_pos], as_tuple=True)[0].tolist():
                bs = cur + blk * compress_ratio
                hi = min(bs + compress_ratio, t + 1, cur + length)
                if bs < hi:
                    mask[t, bs:hi] = True
            if (local_pos + 1) % compress_ratio != 0:
                tail_start = (local_pos // compress_ratio) * compress_ratio
                mask[t, cur + tail_start : t + 1] = True
        cur += length
    return mask.unsqueeze(0).to(device=device)


@unittest.skipUnless(torch.cuda.is_available() and _HAVE_TRITON, "CUDA + Triton required")
class TestQsaSparseAttention(unittest.TestCase):
    def setUp(self) -> None:
        self.device = torch.device("cuda:0")
        torch.use_deterministic_algorithms(True, warn_only=True)

    def _check_parity_and_determinism(
        self, doc_lens: list[int], *, sink_heavy: bool = False
    ) -> None:
        total = sum(doc_lens)
        hq, hkv, head_dim = 16, 2, 256
        r, block_topk = 4, 512
        scale = 1.0 / math.sqrt(head_dim)
        doc_starts: list[int] = []
        cur = 0
        for length in doc_lens:
            doc_starts.append(cur)
            cur += length
        max_comp = max(length // r for length in doc_lens)

        gen = torch.Generator(device=self.device).manual_seed(77)
        q_idx = torch.randn(
            (total, 4, 128), generator=gen, device=self.device, dtype=torch.bfloat16
        )
        pooled = torch.randn(
            (len(doc_lens), max_comp, 128), generator=gen, device=self.device, dtype=torch.bfloat16
        )
        if sink_heavy and max_comp > 0:
            q_idx.abs_()
            pooled[:, 0, :] = 10.0

        selection = _select_qsa_blocks(
            q_idx,
            pooled,
            doc_starts,
            doc_lens,
            compress_ratio=r,
            block_topk=block_topk,
        )

        torch.manual_seed(42)
        q0 = torch.randn((total, hq, head_dim), device=self.device, dtype=torch.bfloat16)
        k0 = torch.randn((total, hkv, head_dim), device=self.device, dtype=torch.bfloat16)
        v0 = torch.randn((total, hkv, head_dim), device=self.device, dtype=torch.bfloat16)
        do = torch.randn((total, hq, head_dim), device=self.device, dtype=torch.bfloat16)

        mask = _reference_qsa_mask(doc_lens, selection, self.device)
        upstream_mask = _upstream_qsa_mask(
            q_idx, pooled, doc_lens, compress_ratio=r, block_topk=block_topk
        )
        if upstream_mask is not None:
            self.assertTrue(
                torch.equal(mask, upstream_mask),
                "_select_qsa_blocks must match upstream select_document_blocks bit-for-bit",
            )
        qr = q0.detach().float().requires_grad_(True)
        kr = k0.detach().float().requires_grad_(True)
        vr = v0.detach().float().requires_grad_(True)
        kr_rep = kr.repeat_interleave(hq // hkv, dim=1)
        vr_rep = vr.repeat_interleave(hq // hkv, dim=1)
        out_ref = (
            F.scaled_dot_product_attention(
                qr.unsqueeze(0).transpose(1, 2),
                kr_rep.unsqueeze(0).transpose(1, 2),
                vr_rep.unsqueeze(0).transpose(1, 2),
                attn_mask=mask.unsqueeze(1),
                scale=scale,
            )
            .transpose(1, 2)
            .squeeze(0)
        )
        out_ref.backward(do.float())

        qt = q0.detach().clone().requires_grad_(True)
        kt = k0.detach().clone().requires_grad_(True)
        vt = v0.detach().clone().requires_grad_(True)
        out = qsa_sparse_attention(qt, kt, vt, selection, scale=scale)
        out.backward(do)

        qt2 = q0.detach().clone().requires_grad_(True)
        kt2 = k0.detach().clone().requires_grad_(True)
        vt2 = v0.detach().clone().requires_grad_(True)
        out2 = qsa_sparse_attention(qt2, kt2, vt2, selection, scale=scale)
        out2.backward(do)

        self.assertTrue(torch.equal(out, out2), "forward output must be deterministic")
        assert qt.grad is not None and qt2.grad is not None
        assert kt.grad is not None and kt2.grad is not None
        assert vt.grad is not None and vt2.grad is not None
        assert qr.grad is not None and kr.grad is not None and vr.grad is not None
        self.assertTrue(torch.equal(qt.grad, qt2.grad), "dQ must be deterministic")
        self.assertTrue(torch.equal(kt.grad, kt2.grad), "dK must be deterministic")
        self.assertTrue(torch.equal(vt.grad, vt2.grad), "dV must be deterministic")

        for name, actual, expected in (
            ("out", out, out_ref),
            ("dq", qt.grad, qr.grad),
            ("dk", kt.grad, kr.grad),
            ("dv", vt.grad, vr.grad),
        ):
            cos = F.cosine_similarity(
                actual.float().reshape(-1), expected.float().reshape(-1), dim=0
            ).item()
            self.assertGreater(cos, 0.9995, f"{name} cosine similarity dropped to {cos:.6f}")

    def test_single_sequence_crossing_budget(self) -> None:
        self._check_parity_and_determinism([2056])

    def test_packed_thd_mixed_non_multiple_of_four_docs(self) -> None:
        self._check_parity_and_determinism([5, 2047, 4099, 13])

    def test_cp_split_query_offset_parity(self) -> None:
        """Splitting queries into 4 contiguous `q_offset` slices against global
        K/V must match single-pass QSA forward and backward (`dQ`, summed
        `dK`/`dV`) across the sparse budget boundary."""
        total = 4096
        world = 4
        local = total // world
        hq, hkv, head_dim = 16, 2, 256
        r, block_topk = 4, 512
        scale = 1.0 / math.sqrt(head_dim)

        gen = torch.Generator(device=self.device).manual_seed(123)
        q_idx = torch.randn(
            (total, 4, 128), generator=gen, device=self.device, dtype=torch.bfloat16
        )
        pooled = torch.randn(
            (1, total // r, 128), generator=gen, device=self.device, dtype=torch.bfloat16
        )
        torch.manual_seed(99)
        q0 = torch.randn((total, hq, head_dim), device=self.device, dtype=torch.bfloat16)
        k0 = torch.randn((total, hkv, head_dim), device=self.device, dtype=torch.bfloat16)
        v0 = torch.randn((total, hkv, head_dim), device=self.device, dtype=torch.bfloat16)
        do = torch.randn((total, hq, head_dim), device=self.device, dtype=torch.bfloat16)

        full_sel = _select_qsa_blocks(
            q_idx, pooled, [0], [total], compress_ratio=r, block_topk=block_topk
        )
        qf = q0.detach().clone().requires_grad_(True)
        kf = k0.detach().clone().requires_grad_(True)
        vf = v0.detach().clone().requires_grad_(True)
        out_full = qsa_sparse_attention(qf, kf, vf, full_sel, scale=scale)
        out_full.backward(do)

        out_parts: list[torch.Tensor] = []
        dq_parts: list[torch.Tensor] = []
        dk_sum = torch.zeros_like(k0, dtype=torch.float32)
        dv_sum = torch.zeros_like(v0, dtype=torch.float32)
        for rank in range(world):
            lo = rank * local
            hi = lo + local
            cp_sel = _select_qsa_blocks(
                q_idx[lo:hi],
                pooled,
                [0],
                [total],
                compress_ratio=r,
                block_topk=block_topk,
                q_offset=lo,
                q_len=local,
            )
            qs = q0[lo:hi].detach().clone().requires_grad_(True)
            ks = k0.detach().clone().requires_grad_(True)
            vs = v0.detach().clone().requires_grad_(True)
            os_part = qsa_sparse_attention(qs, ks, vs, cp_sel, scale=scale)
            os_part.backward(do[lo:hi])
            out_parts.append(os_part.detach())
            assert qs.grad is not None and ks.grad is not None and vs.grad is not None
            dq_parts.append(qs.grad.detach())
            dk_sum += ks.grad.float()
            dv_sum += vs.grad.float()

        assert qf.grad is not None and kf.grad is not None and vf.grad is not None
        out_cp = torch.cat(out_parts, dim=0)
        dq_cp = torch.cat(dq_parts, dim=0)
        self.assertTrue(torch.equal(out_cp, out_full), "CP split forward must match bit-for-bit")
        self.assertTrue(torch.equal(dq_cp, qf.grad), "CP split dQ must match bit-for-bit")
        for name, actual, expected in (("dk", dk_sum, kf.grad), ("dv", dv_sum, vf.grad)):
            cos = F.cosine_similarity(
                actual.float().reshape(-1), expected.float().reshape(-1), dim=0
            ).item()
            self.assertGreater(cos, 0.9999, f"CP split {name} cosine dropped to {cos:.6f}")

    def test_sink_heavy_selection_and_cuda_graph_capture(self) -> None:
        self._check_parity_and_determinism([4096], sink_heavy=True)
        total = 4096
        q_idx = torch.randn((total, 4, 128), device=self.device, dtype=torch.bfloat16)
        pooled = torch.randn((1, total // 4, 128), device=self.device, dtype=torch.bfloat16)
        q = torch.randn(
            (total, 16, 256), device=self.device, dtype=torch.bfloat16, requires_grad=True
        )
        k = torch.randn(
            (total, 2, 256), device=self.device, dtype=torch.bfloat16, requires_grad=True
        )
        v = torch.randn(
            (total, 2, 256), device=self.device, dtype=torch.bfloat16, requires_grad=True
        )
        do = torch.randn((total, 16, 256), device=self.device, dtype=torch.bfloat16)

        stream = torch.cuda.Stream(device=self.device)
        with torch.cuda.stream(stream):
            for _ in range(2):
                q.grad = k.grad = v.grad = None
                sel = _select_qsa_blocks(
                    q_idx, pooled, [0], [total], compress_ratio=4, block_topk=512
                )
                out = qsa_sparse_attention(q, k, v, sel, scale=1.0 / 16.0)
                out.backward(do)
        stream.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            sel = _select_qsa_blocks(q_idx, pooled, [0], [total], compress_ratio=4, block_topk=512)
            out = qsa_sparse_attention(q, k, v, sel, scale=1.0 / 16.0)
            out.backward(do)
        stream.synchronize()
        graph.replay()
        stream.synchronize()

    def test_triton_indexer_scores_and_hc_inject_parity(self) -> None:
        from metrl.engines.megatron.fusions import _make_inject_runner

        torch.manual_seed(17)
        total, r, block_topk = 2048, 4, 64
        q_idx = torch.randn((total, 4, 128), device=self.device, dtype=torch.bfloat16)
        pooled = torch.randn((1, total // r, 128), device=self.device, dtype=torch.bfloat16)

        sel_triton = _select_qsa_blocks(
            q_idx[512:1536],
            pooled,
            [0],
            [total],
            compress_ratio=r,
            block_topk=block_topk,
            q_offset=512,
            q_len=1024,
        )
        sel_fp32 = _select_qsa_blocks(
            q_idx[512:1536].float(),
            pooled.float(),
            [0],
            [total],
            compress_ratio=r,
            block_topk=block_topk,
            q_offset=512,
            q_len=1024,
        )
        self.assertTrue(
            torch.equal(sel_triton.block_ids[:, -1], sel_fp32.block_ids[:, -1]),
            "causal tail slot must match FP32 reference bit-for-bit",
        )
        matched = 0
        total_slots = 0
        for row in range(1024):
            s_t = {int(v) for v in sel_triton.block_ids[row, :-1].tolist() if v >= 0}
            s_f = {int(v) for v in sel_fp32.block_ids[row, :-1].tolist() if v >= 0}
            matched += len(s_t & s_f)
            total_slots += len(s_f)
        self.assertGreater(matched / total_slots, 0.999)

        n, width = 4, 2048
        runner = _make_inject_runner(n, width)
        for req_res, req_inj, req_x in (
            (False, False, True),
            (True, True, True),
            (True, False, True),
        ):
            res0 = torch.randn((513, 1, n * width), device=self.device, dtype=torch.bfloat16)
            inj0 = torch.randn((513, 1, n), device=self.device, dtype=torch.bfloat16)
            x0 = torch.randn((513, 1, width), device=self.device, dtype=torch.bfloat16)
            go = torch.randn_like(res0)

            res_t = res0.clone().requires_grad_(req_res)
            inj_t = inj0.clone().requires_grad_(req_inj)
            x_t = x0.clone().requires_grad_(req_x)
            out_t = runner(res_t, inj_t, x_t)
            out_t.backward(go)

            res_e = res0.float().clone().requires_grad_(req_res)
            inj_e = inj0.float().clone().requires_grad_(req_inj)
            x_e = x0.float().clone().requires_grad_(req_x)
            out_e = (res_e.view(513, 1, n, width) + inj_e.unsqueeze(-1) * x_e.unsqueeze(2)).view(
                513, 1, n * width
            )
            out_e.backward(go.float())

            self.assertTrue(torch.allclose(out_t.float(), out_e, atol=2e-2, rtol=2e-2))
            if req_res:
                assert res_t.grad is not None and res_e.grad is not None
                self.assertTrue(torch.equal(res_t.grad, go))
            if req_inj:
                assert inj_t.grad is not None and inj_e.grad is not None
                cos_i = F.cosine_similarity(
                    inj_t.grad.float().reshape(-1), inj_e.grad.reshape(-1), dim=0
                ).item()
                self.assertGreater(cos_i, 0.9999)
            if req_x:
                assert x_t.grad is not None and x_e.grad is not None
                cos_x = F.cosine_similarity(
                    x_t.grad.float().reshape(-1), x_e.grad.reshape(-1), dim=0
                ).item()
                self.assertGreater(cos_x, 0.9999)

        from metrl.engines.megatron.fusions import _make_group_rmsnorm_runner

        fallback_calls: list[tuple[int, str]] = []

        def _spy_fallback(x: torch.Tensor, w: torch.Tensor, g: int, eps: float) -> torch.Tensor:
            fallback_calls.append((g, w.device.type))
            return x

        guarded_rms = _make_group_rmsnorm_runner(_spy_fallback)
        x_guard = torch.randn((4, 1, 16), device=self.device, dtype=torch.bfloat16)
        # `groups=0` and CPU weights must fall back cleanly instead of raising
        # `ZeroDivisionError` or passing a host pointer to Triton.
        guarded_rms(x_guard, torch.ones(16, device=self.device, dtype=torch.bfloat16), 0, 1e-6)
        guarded_rms(x_guard, torch.ones(16, device="cpu", dtype=torch.bfloat16), 4, 1e-6)
        self.assertEqual(fallback_calls, [(0, "cuda"), (4, "cpu")])

        from metrl.engines.megatron.fusions import _FastL2Norm

        l2_run = _FastL2Norm(lambda x, eps=1e-6, output_dtype=None: x)
        x_l2 = torch.randn((4, 257, 16, 128), device=self.device, dtype=torch.bfloat16)
        go_l2 = torch.randn_like(x_l2)
        xa_l2 = x_l2.clone().requires_grad_(True)
        xb_l2 = x_l2.clone().requires_grad_(True)
        ya_l2 = l2_run(xa_l2, eps=1e-6)
        xb_f = xb_l2.float()
        yb_l2 = (xb_f * torch.rsqrt((xb_f * xb_f).sum(dim=-1, keepdim=True) + 1e-6)).to(x_l2.dtype)
        ya_l2.backward(go_l2)
        yb_l2.backward(go_l2)
        self.assertTrue(torch.allclose(ya_l2.float(), yb_l2.float(), atol=2e-2, rtol=2e-2))
        assert xa_l2.grad is not None and xb_l2.grad is not None
        cos_l2 = F.cosine_similarity(
            xa_l2.grad.float().reshape(-1), xb_l2.grad.float().reshape(-1), dim=0
        ).item()
        self.assertGreater(cos_l2, 0.9999)

        try:
            from megatron.bridge.models.qwen.modeling_qwen4_exp.norms import grouped_rmsnorm
        except ImportError:
            return

        rms_run = _make_group_rmsnorm_runner(grouped_rmsnorm)
        x_r = torch.randn((1025, 1, n * width), device=self.device, dtype=torch.bfloat16)
        w_r = torch.randn(n * width, device=self.device, dtype=torch.bfloat16) * 0.02
        go_r = torch.randn_like(x_r)
        xa = x_r.clone().requires_grad_(True)
        xb = x_r.clone().requires_grad_(True)
        ya = rms_run(xa, w_r, n, 1e-6)
        yb = grouped_rmsnorm(xb, w_r, n, 1e-6)
        ya.backward(go_r)
        yb.backward(go_r)
        self.assertTrue(torch.allclose(ya.float(), yb.float(), atol=2e-2, rtol=2e-2))
        assert xa.grad is not None and xb.grad is not None
        cos_dx = F.cosine_similarity(
            xa.grad.float().reshape(-1), xb.grad.float().reshape(-1), dim=0
        ).item()
        self.assertGreater(cos_dx, 0.9999)

    def test_boundary_offload_clear_sync_and_split_mlp_parity(self) -> None:
        """Verifies aborted `BoundaryOffloadPool.clear()` drains in-flight H2D
        DMA completely and split-MLP `offloaded_checkpoint` matches eager grads."""
        from metrl.engines.megatron.offload import (
            _PARALLEL_HOST_COPY_MIN_ELEMS,
            BoundaryOffloadPool,
            _cgroup_reclaimable_file_bytes,
            offloaded_checkpoint,
        )

        # 0) cgroup v1/v2 reclaimable cache must exclude `shmem`/`memfd` and dirty pages.
        with tempfile.TemporaryDirectory() as td:
            v1_stat = Path(td) / "v1.stat"
            v1_stat.write_text(
                "total_cache 500\ntotal_shmem 200\ntotal_active_file 180\n"
                "total_inactive_file 120\ntotal_dirty 30\ntotal_writeback 10\n"
            )
            self.assertEqual(_cgroup_reclaimable_file_bytes(v1_stat, hierarchical=True), 260)
            v2_stat = Path(td) / "v2.stat"
            v2_stat.write_text(
                "file 500\nshmem 220\nactive_file 200\ninactive_file 150\n"
                "file_dirty 20\nfile_writeback 5\n"
            )
            self.assertEqual(_cgroup_reclaimable_file_bytes(v2_stat, hierarchical=False), 255)

        pool = BoundaryOffloadPool(num_layers=4, device=self.device, local_world_size=1)
        try:
            # 1) Aborted prefetch: trigger H2D prefetch for layer 0, then abort
            # via `clear()` and confirm both copy streams are completely idle.
            pool.configure(64, 16, 0, force_offload_layers=3)
            big = torch.randn((16384, 1, 256), device=self.device, dtype=torch.bfloat16)
            pool.offload_async(0, big)
            pool.offload_async(1, big)
            _ = pool.fetch_and_prefetch_prev(1)
            pool.clear()
            assert pool._h2d_stream is not None and pool._d2h_stream is not None
            self.assertTrue(pool._h2d_stream.query(), "_h2d_stream still busy after clear()")
            self.assertTrue(pool._d2h_stream.query(), "_d2h_stream still busy after clear()")
            # Smaller variable-length tensor must reuse the existing host slab
            # without reallocating/re-faulting host pages when budget allows,
            # and trim oversized slabs when retaining them exceeds `per_rank_host`.
            ptr_before = pool._host_pool[0].data_ptr()
            small = torch.randn((8192, 1, 256), device=self.device, dtype=torch.bfloat16)
            pool.offload_async(0, small)
            restored = pool.fetch_and_prefetch_prev(0)
            self.assertEqual(pool._host_pool[0].data_ptr(), ptr_before)
            self.assertTrue(torch.equal(restored, small))
            pool.clear()
            pool.offload_layers = 3
            pool._staging_slots = 1
            small_bytes = int(small.numel()) * int(small.element_size())
            pool._trim_host_buffers(small_bytes, small_bytes * 4)
            self.assertEqual(int(pool._host_pool[0].numel()), 0)
            self.assertIsNone(pool._pinned_staging[0])

            # Parallel `_copy_host_flat` path under `OMP_NUM_THREADS=1`.
            prev_threads = torch.get_num_threads()
            try:
                torch.set_num_threads(1)
                src_flat = torch.arange(
                    _PARALLEL_HOST_COPY_MIN_ELEMS + 13, dtype=torch.int32, device="cpu"
                )
                dst_flat = torch.empty_like(src_flat)
                pool._copy_host_flat(dst_flat, src_flat)
                self.assertTrue(torch.equal(dst_flat, src_flat))
            finally:
                torch.set_num_threads(prev_threads)

            # 2) Split-MLP `offloaded_checkpoint` gradient parity vs eager.
            torch.manual_seed(17)
            w_attn = torch.nn.Parameter(
                torch.randn((32, 32), device=self.device, dtype=torch.float32) * 0.1
            )
            w_mlp = torch.nn.Parameter(
                torch.randn((32, 32), device=self.device, dtype=torch.float32) * 0.1
            )
            x0 = torch.randn((40, 1, 32), device=self.device, dtype=torch.float32)
            go = torch.randn_like(x0)

            x_ref = x0.clone().requires_grad_(True)
            y_ref = F.silu(x_ref @ w_attn) @ w_mlp
            y_ref.backward(go)
            assert x_ref.grad is not None and w_attn.grad is not None and w_mlp.grad is not None
            ref_gx = x_ref.grad.clone()
            ref_ga = w_attn.grad.clone()
            ref_gm = w_mlp.grad.clone()
            w_attn.grad = None
            w_mlp.grad = None

            x_chk = x0.clone().requires_grad_(True)
            y_chk = offloaded_checkpoint(
                lambda h: F.silu(h @ w_attn) @ w_mlp,
                0,
                pool,
                x_chk,
                use_offload=True,
                attn_fn=lambda h: F.silu(h @ w_attn),
                mlp_fn=lambda c, _lo, _hi: c @ w_mlp,
                chunk_tokens=16,
            )
            y_chk.backward(go)
            assert x_chk.grad is not None and w_attn.grad is not None and w_mlp.grad is not None
            self.assertTrue(torch.allclose(y_chk, y_ref, atol=1e-5, rtol=1e-5))
            self.assertTrue(torch.allclose(x_chk.grad, ref_gx, atol=1e-5, rtol=1e-5))
            self.assertTrue(torch.allclose(w_attn.grad, ref_ga, atol=1e-5, rtol=1e-5))
            self.assertTrue(torch.allclose(w_mlp.grad, ref_gm, atol=1e-5, rtol=1e-5))
        finally:
            pool.close()

        # 3) `QsaCpHolder` async CPU selection cache: store, prefetch, abort drain.
        from metrl.engines.megatron.qsa import QsaCpHolder

        holder = QsaCpHolder()
        try:
            gb_start = torch.arange(0, 64, 4, device=self.device, dtype=torch.int32)
            gb_end = gb_start + 4
            sel0 = QsaIndexedSelection(
                block_starts=torch.zeros((512, 4), device=self.device, dtype=torch.int32),
                block_ids=torch.arange(512 * 4, device=self.device, dtype=torch.int32).reshape(
                    512, 4
                )
                % 16,
                gb_tok_start=gb_start,
                gb_tok_end=gb_end,
                compress_ratio=4,
                all_selected=False,
            )
            sel1 = QsaIndexedSelection(
                block_starts=sel0.block_starts.clone(),
                block_ids=(sel0.block_ids + 1) % 16,
                gb_tok_start=gb_start,
                gb_tok_end=gb_end,
                compress_ratio=4,
                all_selected=False,
            )
            with holder.selection_cache(offload_to_cpu=True):
                holder.store_cached_selection(0, sel0)
                holder.store_cached_selection(1, sel1)
                popped1 = holder.pop_cached_selection(1, self.device)
                assert popped1 is not None
                self.assertTrue(torch.equal(popped1.block_ids, sel1.block_ids))
            assert holder._copy_stream is not None
            self.assertTrue(
                holder._copy_stream.query(), "_copy_stream still busy after selection_cache exit"
            )
        finally:
            holder.release_cpu_cache()


if __name__ == "__main__":
    unittest.main()
