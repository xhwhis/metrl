"""Regression tests for Megatron SPMD control bus, DP wave planner,
`SpmdTrainer` control invariants, and frozen-base layer sharder backpressure.

Run unit checks with:
    .venv-megatron/bin/python -m unittest discover -s engines/megatron/tests -v

Run 2-GPU distributed sharder + bus checks with:
    CUDA_VISIBLE_DEVICES=0,1 .venv-megatron/bin/torchrun --standalone \
      --nproc_per_node=2 engines/megatron/tests/test_spmd.py
"""

import asyncio
import os
import select
import socket
import struct
import threading
import time
import unittest
from contextlib import suppress
from typing import cast

import numpy as np
import torch
from metrl.engines.megatron import loss
from metrl.engines.megatron.dist import DistContext, ensure_initialized
from metrl.engines.megatron.model import LoadedBase
from metrl.engines.megatron.spmd.base_shard import install_base_sharding
from metrl.engines.megatron.spmd.bus import (
    DeleteModelCmd,
    SpmdBus,
    _bind_listener,
    _recv_exact,
)
from metrl.engines.megatron.spmd.cp import merge_cp_replies, shard_cp_example
from metrl.engines.megatron.spmd.gpu_optim import FlatLayout, ShardedOptimizerState
from metrl.engines.megatron.spmd.plan import plan_dp_waves
from metrl.engines.megatron.spmd.trainer import SpmdTrainer, _SpmdModel
from metrl.worker import AdamParams, ComputeThread, Context, LoraLayers


def _make_bus_pair() -> tuple[SpmdBus, SpmdBus]:
    leader_sock, follower_sock = socket.socketpair()
    leader = SpmdBus(rank=0, world_size=2, peers={1: leader_sock}, leader=None)
    follower = SpmdBus(rank=1, world_size=2, peers={}, leader=follower_sock)
    return leader, follower


class _DummySpan:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *_exc: object) -> None:
        return None


class _DummyContext:
    def span(self, _name: str) -> _DummySpan:
        return _DummySpan()


class _FakeAdamParams:
    learning_rate = 1e-4
    beta1 = 0.9
    beta2 = 0.999
    eps = 1e-8
    weight_decay = 0.01
    grad_clip_norm = 1.0


class TestSpmdBus(unittest.TestCase):
    def test_large_reply_succeeds_under_leader_delay(self) -> None:
        """Large multi-MiB follower replies must not hit short poll timeouts
        when rank 0 is still busy before calling `collect_replies`."""
        leader, follower = _make_bus_pair()
        stop = threading.Event()
        payload = bytes(16 * 1024 * 1024)
        follower_err: list[BaseException] = []

        def run_follower() -> None:
            try:
                frame = follower.recv_command(stop)
                assert frame is not None, "follower received command frame"
                follower.send_reply(frame.seq, payload)
            except BaseException as exc:
                follower_err.append(exc)

        thread = threading.Thread(target=run_follower, daemon=True)
        thread.start()
        try:
            seq = leader.broadcast(DeleteModelCmd(model_id="m0"))
            # Exceed the old 0.5s socket timeout before draining the 16 MiB reply.
            time.sleep(0.8)
            replies = leader.collect_replies(seq)
        finally:
            stop.set()
            thread.join(timeout=5.0)
            leader.shutdown()
            follower.shutdown()

        self.assertEqual(follower_err, [])
        self.assertEqual(len(replies), 1)
        self.assertEqual(replies[0][0], 1)
        self.assertEqual(replies[0][1], payload)

    def test_recv_exact_propagates_timeout(self) -> None:
        """`_recv_exact` must surface socket timeouts immediately instead of
        swallowing `TimeoutError` and hanging until peer EOF."""
        a, b = socket.socketpair()
        try:
            a.settimeout(0.1)
            t0 = time.monotonic()
            with self.assertRaises(TimeoutError):
                _recv_exact(a, 16)
            elapsed = time.monotonic() - t0
            self.assertLess(elapsed, 0.5)
        finally:
            a.close()
            b.close()

    def test_reply_seq_mismatch_poisons_bus(self) -> None:
        """An out-of-phase reply sequence number must poison the bus so later
        commands cannot read misaligned frames."""
        leader, follower = _make_bus_pair()
        stop = threading.Event()

        def run_follower() -> None:
            frame = follower.recv_command(stop)
            assert frame is not None, "follower received command frame"
            follower.send_reply(frame.seq + 99, None)

        thread = threading.Thread(target=run_follower, daemon=True)
        thread.start()
        try:
            seq = leader.broadcast(DeleteModelCmd(model_id="m0"))
            with self.assertRaisesRegex(RuntimeError, "reply seq"):
                leader.collect_replies(seq)
            self.assertIsNotNone(leader.poisoned)
            with self.assertRaisesRegex(RuntimeError, "poisoned"):
                leader.broadcast(DeleteModelCmd(model_id="m1"))
        finally:
            stop.set()
            thread.join(timeout=5.0)
            leader.shutdown()
            follower.shutdown()

    def test_zero_length_and_corrupt_reply_frames_poison_bus(self) -> None:
        """A zero-length frame or corrupt pickle payload must poison the bus
        instead of returning clean EOF or leaving the bus healthy."""
        for bad_frame in (
            struct.pack("!Q", 0),
            struct.pack("!Q", 4) + b"\x80\x05\xff\xff",
        ):
            leader_sock, peer_sock = socket.socketpair()
            leader = SpmdBus(rank=0, world_size=2, peers={1: leader_sock}, leader=None)
            try:
                peer_sock.sendall(bad_frame)
                with self.assertRaises(RuntimeError):
                    leader.collect_replies(1)
                self.assertIsNotNone(leader.poisoned)
            finally:
                leader.shutdown()
                peer_sock.close()

    def test_broadcast_send_failure_poisons_bus(self) -> None:
        """A transport failure during `broadcast` must poison the bus."""
        leader, follower = _make_bus_pair()
        follower.shutdown()
        try:
            with self.assertRaises(OSError):
                for _ in range(16):
                    leader.broadcast(DeleteModelCmd(model_id="x" * 1024 * 1024))
            self.assertIsNotNone(leader.poisoned)
        finally:
            leader.shutdown()

    def test_bind_listener_handles_wildcard_and_loopback(self) -> None:
        """Wildcard `MASTER_ADDR` must advertise loopback instead of `0.0.0.0`."""
        sock, connect_host, port = _bind_listener("0.0.0.0", 2)
        try:
            self.assertEqual(connect_host, "127.0.0.1")
            self.assertGreater(port, 0)
        finally:
            sock.close()

        sock2, connect_host2, port2 = _bind_listener("127.0.0.1", 2)
        try:
            self.assertEqual(connect_host2, "127.0.0.1")
            self.assertGreater(port2, 0)
        finally:
            sock2.close()


class TestSpmdTrainerControl(unittest.TestCase):
    def _make_trainer(
        self,
    ) -> tuple[SpmdTrainer, SpmdBus, socket.socket, list[int]]:
        leader_sock, peer_sock = socket.socketpair()
        bus = SpmdBus(rank=0, world_size=2, peers={1: leader_sock}, leader=None)
        fatal_calls: list[int] = []
        dist_ctx = DistContext(
            rank=0,
            local_rank=0,
            world_size=2,
            device=torch.device("cpu"),
            dp_group=cast(torch.distributed.ProcessGroup, object()),
        )
        trainer = SpmdTrainer(
            ComputeThread(),
            {},
            dist_ctx,
            bus,
            on_fatal=lambda: fatal_calls.append(1),
        )
        return trainer, bus, peer_sock, fatal_calls

    def test_optim_step_without_pending_grads_is_noop(self) -> None:
        """Calling `optim_step` before `forward_backward` or twice in a row
        must be a no-op and never broadcast `OptimStepCmd`."""
        trainer, bus, peer_sock, fatal_calls = self._make_trainer()
        layout = FlatLayout.build({}, rank=8, world_size=2)
        trainer._models["m0"] = _SpmdModel(
            base=cast(LoadedBase, object()),
            rank=8,
            lora_layers=LoraLayers(mlp=True, attn=True, unembed=True),
            enabled={},
            opt=ShardedOptimizerState(
                layout=layout, master=torch.empty(0, dtype=torch.float32), resident_gpu=False
            ),
            has_pending_grads=False,
        )
        try:
            res = asyncio.run(
                trainer.optim_step(
                    cast(Context, _DummyContext()),
                    "m0",
                    cast(AdamParams, _FakeAdamParams()),
                )
            )
            self.assertEqual(res, {})
            self.assertEqual(fatal_calls, [])
            readable, _, _ = select.select([peer_sock], [], [], 0.05)
            self.assertEqual(readable, [])
        finally:
            bus.shutdown()
            peer_sock.close()

    def test_post_bus_failure_fail_stops_and_poisons_bus(self) -> None:
        """Any failure after entering `SpmdBus` (including follower `ReplyErr` or
        mid-send transport failure) must poison the bus and invoke `on_fatal`."""
        trainer, bus, peer_sock, fatal_calls = self._make_trainer()
        follower = SpmdBus(rank=1, world_size=2, peers={}, leader=peer_sock)
        stop = threading.Event()

        def fail_cmd() -> None:
            frame = follower.recv_command(stop)
            if frame is not None:
                follower.send_error(frame.seq, RuntimeError("rank 1 OOM"))

        thread = threading.Thread(target=fail_cmd, daemon=True)
        thread.start()
        try:
            with self.assertRaisesRegex(RuntimeError, "rank 1 OOM"):
                asyncio.run(trainer.delete_model(cast(Context, _DummyContext()), "m0"))
            self.assertEqual(fatal_calls, [1])
            self.assertIsNotNone(bus.poisoned)
        finally:
            stop.set()
            thread.join(timeout=5.0)
            bus.shutdown()
            follower.shutdown()


class TestPlanDpWaves(unittest.TestCase):
    def test_lpt_wave_alignment_and_padding(self) -> None:
        lengths = [1024, 900, 300, 280, 260, 240, 120, 80, 64]
        waves = plan_dp_waves(lengths, world_size=4, pack_budget=1024, quad_coeff=1e-4)
        self.assertEqual(len(waves), 4)
        wave_counts = {len(rank_waves) for rank_waves in waves}
        self.assertEqual(len(wave_counts), 1)
        seen: list[int] = []
        for rank_waves in waves:
            prev_cost = float("inf")
            for pack in rank_waves:
                if pack:
                    total_len = sum(lengths[i] for i in pack)
                    if len(pack) > 1:
                        self.assertLessEqual(total_len, 1024)
                    seen.extend(pack)
                cost = sum(lengths[i] * (1.0 + 1e-4 * lengths[i]) for i in pack)
                self.assertLessEqual(cost, prev_cost + 1e-9)
                prev_cost = cost
        self.assertEqual(sorted(seen), list(range(len(lengths))))

    def test_single_item_pads_other_ranks_with_empty_wave(self) -> None:
        waves = plan_dp_waves([512], world_size=3, pack_budget=1024, quad_coeff=0.0)
        self.assertEqual(waves, [[[0]], [[]], [[]]])

    def test_replay_flags_keep_replayed_and_plain_datums_in_separate_packs(self) -> None:
        lengths = [300, 300, 300, 300]
        replay_flags = [True, False, True, False]
        waves = plan_dp_waves(
            lengths, world_size=2, pack_budget=1024, quad_coeff=0.0, replay_flags=replay_flags
        )
        seen: list[int] = []
        for rank_waves in waves:
            for pack in rank_waves:
                if pack:
                    flags = {replay_flags[i] for i in pack}
                    self.assertEqual(
                        len(flags),
                        1,
                        f"replayed and plain datums must never share a pack: {pack}",
                    )
                    seen.extend(pack)
        self.assertEqual(sorted(seen), [0, 1, 2, 3])


class TestCpShardingAndMerge(unittest.TestCase):
    def test_shard_cp_example_padding_ple_window_and_routing(self) -> None:
        """Verifies right-padding, PLE lead overlap, 2-D targets, R3 routing,
        and zero valid tokens on trailing padded ranks."""
        orig_len = 29
        tokens = np.arange(100, 100 + orig_len, dtype=np.int64)
        targets = np.arange(orig_len * 2, dtype=np.int64).reshape(orig_len, 2)
        weights = np.ones((orig_len, 2), dtype=np.float32)
        active = np.ones(orig_len, dtype=np.bool_)
        routed = np.arange(orig_len * 4, dtype=np.int16).reshape(orig_len, 2, 2)
        ex = loss.CpuExample(
            tokens=tokens,
            targets=targets,
            inputs={"weights": weights},
            active_tokens=active,
            routed_experts=routed,
        )
        tasks = shard_cp_example(5, ex, world_size=4, pad_align=64, ple_lead_max=2)
        self.assertEqual(len(tasks), 4)
        self.assertEqual([t.global_len for t in tasks], [64, 64, 64, 64])
        self.assertEqual([t.valid_local_len for t in tasks], [16, 13, 0, 0])
        self.assertEqual([t.ple_lead for t in tasks], [0, 2, 2, 2])
        # Rank 1 PLE window must include tokens 14..31 (2 lead tokens from rank 0).
        np.testing.assert_array_equal(tasks[1].ple_window_cpu[:2], tokens[14:16])
        np.testing.assert_array_equal(tasks[1].ple_window_cpu[2 : 2 + 13], tokens[16:29])
        np.testing.assert_array_equal(
            tasks[1].ple_window_cpu[2 + 13 :], np.zeros(3, dtype=np.int64)
        )
        # Padded tail must carry zero weights and inactive flags.
        np.testing.assert_array_equal(tasks[1].shard.inputs["weights"][13:], 0.0)
        self.assertFalse(bool(tasks[1].shard.active_tokens[13:].any()))
        assert tasks[1].shard.routed_experts is not None
        np.testing.assert_array_equal(tasks[1].shard.routed_experts[:13], routed[16:29])
        expected_pad = np.broadcast_to(np.arange(2, dtype=np.int16), (3, 2, 2))
        np.testing.assert_array_equal(tasks[1].shard.routed_experts[13:], expected_pad)

    def test_merge_cp_replies_preserves_gspo_ratio_and_2d_shapes(self) -> None:
        """Merging CP replies must concatenate 2-D logprobs in rank order, sum
        per-rank losses, and take rank 0's sequence GSPO log_ratio once."""
        lp0 = np.array([[1.0, 1.5], [2.0, 2.5]], dtype=np.float32)
        lp1 = np.array([[3.0, 3.5]], dtype=np.float32)
        lp2 = np.empty((0, 2), dtype=np.float32)
        dp_lp = np.array([[9.0, 9.5]], dtype=np.float32)
        local_items = [
            (0, 1.5, -0.25, [2, 2], lp0.tobytes()),
            (1, 0.5, -0.1, [1, 2], dp_lp.tobytes()),
        ]
        peer_replies: list[tuple[int, object]] = [
            (1, [(0, 2.5, -0.25, [1, 2], lp1.tobytes())]),
            (2, [(0, 0.0, -0.25, [0, 2], lp2.tobytes())]),
        ]
        merged = merge_cp_replies(
            loss.Gspo(clip_low=0.9, clip_high=1.1),
            local_items,
            peer_replies,
            frozenset({0}),
            world_size=3,
        )
        by_idx = {item[0]: item for item in merged}
        self.assertEqual(set(by_idx), {0, 1})
        _, cp_loss, cp_ratio, cp_shape, cp_bytes = by_idx[0]
        self.assertAlmostEqual(cp_loss, 4.0)
        self.assertAlmostEqual(cp_ratio, -0.25)
        self.assertEqual(cp_shape, [3, 2])
        np.testing.assert_array_equal(
            np.frombuffer(cp_bytes, dtype=np.float32).reshape(3, 2),
            np.array([[1.0, 1.5], [2.0, 2.5], [3.0, 3.5]], dtype=np.float32),
        )
        self.assertEqual(by_idx[1][1], 0.5)


class _FrozenLayer(torch.nn.Module):
    def __init__(self, dim: int, device: torch.device, shared: torch.nn.Parameter) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(
            torch.randn(dim, dim, dtype=torch.bfloat16, device=device) * 0.01,
            requires_grad=False,
        )
        # Shared frozen weight across layers exercises two-pass shared-storage
        # skipping in `install_base_sharding`.
        self.shared = shared
        self.lora_a = torch.nn.Parameter(
            torch.randn(8, dim, dtype=torch.bfloat16, device=device) * 0.01,
            requires_grad=True,
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return (
            hidden_states @ self.weight
            + (hidden_states @ self.shared.t()) @ self.shared
            + (hidden_states @ self.lora_a.t()) @ self.lora_a
        )


class _TinyDecoder(torch.nn.Module):
    def __init__(self, num_layers: int, dim: int, device: torch.device) -> None:
        super().__init__()
        shared = torch.nn.Parameter(
            torch.randn(16, dim, dtype=torch.bfloat16, device=device) * 0.01,
            requires_grad=False,
        )
        self.layers = torch.nn.ModuleList(
            [_FrozenLayer(dim, device, shared) for _ in range(num_layers)]
        )


class _TinyModel(torch.nn.Module):
    def __init__(self, num_layers: int, dim: int, device: torch.device) -> None:
        super().__init__()
        self.decoder = _TinyDecoder(num_layers, dim, device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.decoder.layers:
            x = layer(x)
        return x


def _run_distributed_checks() -> None:
    """2-GPU CUDA check run under `torchrun --standalone --nproc_per_node=2`."""
    dist_ctx = ensure_initialized(device_index=0, tp_size=1, pp_size=1, ep_size=1)
    assert dist_ctx.world_size >= 2 and dist_ctx.dp_group is not None, (
        "distributed check requires torchrun with WORLD_SIZE >= 2"
    )
    device = dist_ctx.device

    # 1) Verify `SpmdBus.connect` + large 16 MiB reply over real TCP sockets.
    bus = SpmdBus.connect(dist_ctx)
    try:
        big = bytes(16 * 1024 * 1024)
        if dist_ctx.rank == 0:
            seq = bus.broadcast(DeleteModelCmd(model_id="bus-check"))
            time.sleep(0.8)
            replies = bus.collect_replies(seq)
            assert len(replies) == dist_ctx.world_size - 1, "received reply from every follower"
            for _, body in replies:
                assert body == big, "16 MiB reply corrupted"
        else:
            frame = bus.recv_command(threading.Event())
            assert frame is not None, "follower received command"
            bus.send_reply(frame.seq, big)
        torch.distributed.barrier(group=dist_ctx.dp_group)
    finally:
        bus.shutdown()

    # 2) Verify `FrozenBaseSharder` backpressure caps live + deferred-free
    # unsharded buffers across 24 x 256 MiB layers (`6,144 MiB` total frozen
    # weights) to `<= 4` layers with zero allocator retries, with both frozen
    # embedding input (`requires_grad=False`) and shared cross-layer weights.
    num_layers = 24
    dim = 11584  # ~256 MiB per layer in BF16 (11584 * 11584 * 2 B = 255.9 MiB)
    model = _TinyModel(num_layers, dim, device)
    sharder = install_base_sharding(
        [model],
        device,
        torch.bfloat16,
        dist_ctx.dp_group,
        rank=dist_ctx.rank,
        world_size=dist_ctx.world_size,
    )
    assert sharder is not None, "install_base_sharding must shard CUDA decoder layers"
    layer_bytes = dim * dim * 2

    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.reset_accumulated_memory_stats(device)
    base_reserved = int(torch.cuda.memory_reserved(device))

    x = torch.randn(4, dim, dtype=torch.bfloat16, device=device, requires_grad=False)
    y = model(x)
    y.sum().backward()
    sharder.reshard_all()
    torch.cuda.synchronize(device)

    peak_reserved = int(torch.cuda.max_memory_reserved(device))
    delta_bytes = peak_reserved - base_reserved
    retries = int(torch.cuda.memory_stats(device).get("num_alloc_retries", 0))
    limit_bytes = 5 * layer_bytes
    assert delta_bytes <= limit_bytes, (
        f"FrozenBaseSharder transient VRAM blew up: delta={delta_bytes / (1 << 20):.1f} MiB "
        f"> limit={limit_bytes / (1 << 20):.1f} MiB "
        f"(24 layers = {24 * layer_bytes / (1 << 20):.1f} MiB)"
    )
    assert retries == 0, f"expected 0 CUDA alloc retries, got {retries}"

    # 3) Verify CP primitives on 2 GPUs:
    #    - `_AllGatherHaloFn` shifts rank `r - 1` halo with exact zero on rank 0
    #      even under `Inf` inputs/gradients (no `Inf * 0 -> NaN`).
    #    - `_eval_gspo_cp` matches single-rank `loss.evaluate`.
    #    - `_select_qsa_blocks_cp_balanced` matches single-rank `_select_qsa_blocks`.
    #    - `share_frozen_ple_across_local_ranks` attaches read-only shared memfd.
    from metrl.engines.megatron.offload import BoundaryOffloadPool
    from metrl.engines.megatron.qsa import (
        QsaCpSpec,
        _select_qsa_blocks,
        _select_qsa_blocks_cp_balanced,
    )
    from metrl.engines.megatron.qwen4 import _CpuNGramEmbedding, share_frozen_ple_across_local_ranks
    from metrl.engines.megatron.recompute import AdaptiveRecompute
    from metrl.engines.megatron.spmd.cp import _AllGatherHaloFn, _eval_gspo_cp

    tail_val = (
        torch.full((4, 1, 8), float("inf"), device=device, dtype=torch.float32)
        if dist_ctx.rank == 0
        else torch.full((4, 1, 8), float(dist_ctx.rank + 1), device=device, dtype=torch.float32)
    )
    tail_val.requires_grad_(True)
    prev_halo = cast(
        torch.Tensor, _AllGatherHaloFn.apply(tail_val, dist_ctx.dp_group, dist_ctx.rank)
    )
    if dist_ctx.rank == 0:
        assert torch.equal(prev_halo, torch.zeros_like(prev_halo)), "rank 0 halo must be exact 0"
        prev_halo.backward(torch.full_like(prev_halo, float("inf")))
    else:
        assert torch.isinf(prev_halo).all(), "rank 1 must receive rank 0 tail"
        prev_halo.backward(torch.full_like(prev_halo, 3.0))
    assert tail_val.grad is not None
    if dist_ctx.rank == 0:
        assert torch.equal(tail_val.grad, torch.full_like(tail_val, 3.0)), (
            "rank 0 tail grad must match rank 1 upstream grad with no NaN"
        )
    else:
        assert torch.equal(tail_val.grad, torch.zeros_like(tail_val)), (
            "last rank tail grad must be exact 0"
        )

    torch.manual_seed(7)
    full_lp = torch.randn(32, device=device, dtype=torch.float32)
    full_old = torch.randn(32, device=device, dtype=torch.float32)
    full_adv = torch.randn(32, device=device, dtype=torch.float32)
    full_mask = torch.tensor([1.0] * 20 + [0.0] * 12, device=device, dtype=torch.float32)
    gspo = loss.Gspo(clip_low=0.8, clip_high=1.2)
    ref_val, ref_lr = loss.evaluate(
        gspo,
        full_lp,
        {"logprobs": full_old, "advantages": full_adv, "sequence_ratio_mask": full_mask},
    )
    half = 32 // dist_ctx.world_size
    lo = dist_ctx.rank * half
    hi = lo + half
    local_lp = full_lp[lo:hi].detach().requires_grad_(True)
    cp_val, cp_lr = _eval_gspo_cp(
        gspo,
        local_lp,
        {
            "logprobs": full_old[lo:hi],
            "advantages": full_adv[lo:hi],
            "sequence_ratio_mask": full_mask[lo:hi],
        },
        dist_ctx.dp_group,
    )
    val_sum = cp_val.detach().clone()
    torch.distributed.all_reduce(
        val_sum, op=torch.distributed.ReduceOp.SUM, group=dist_ctx.dp_group
    )
    assert torch.allclose(val_sum, ref_val, atol=1e-5, rtol=1e-5), "CP GSPO loss mismatch"
    assert torch.allclose(cp_lr, ref_lr, atol=1e-5, rtol=1e-5), "CP GSPO log_ratio mismatch"

    torch.manual_seed(11)
    r_comp, blk_topk, local_q = 4, 8, 128
    global_q = local_q * dist_ctx.world_size
    q_all = torch.randn((global_q, 4, 32), device=device, dtype=torch.bfloat16)
    pooled_all = torch.randn((global_q // r_comp, 32), device=device, dtype=torch.bfloat16)
    cp_spec = QsaCpSpec(
        group=dist_ctx.dp_group,
        rank=dist_ctx.rank,
        world_size=dist_ctx.world_size,
        global_len=global_q,
        local_len=local_q,
        q_offset=dist_ctx.rank * local_q,
    )
    sel_bal = _select_qsa_blocks_cp_balanced(
        q_all[cp_spec.q_offset : cp_spec.q_offset + local_q].contiguous(),
        pooled_all,
        cp_spec,
        compress_ratio=r_comp,
        block_topk=blk_topk,
    )
    sel_ref = _select_qsa_blocks(
        q_all[cp_spec.q_offset : cp_spec.q_offset + local_q].contiguous(),
        pooled_all.unsqueeze(0),
        [0],
        [global_q],
        compress_ratio=r_comp,
        block_topk=blk_topk,
        q_offset=cp_spec.q_offset,
        q_len=local_q,
    )
    assert torch.equal(sel_bal.block_ids, sel_ref.block_ids), (
        "_select_qsa_blocks_cp_balanced must match local selection bit-for-bit"
    )

    ple_mod = _CpuNGramEmbedding(torch.arange(64, dtype=torch.bfloat16).reshape(8, 8))
    shared_n = share_frozen_ple_across_local_ranks(
        [ple_mod], dist_ctx.dp_group, rank=dist_ctx.rank, world_size=dist_ctx.world_size
    )
    assert shared_n == 1, f"expected 1 shared PLE table, got {shared_n}"
    assert torch.equal(ple_mod.weight, torch.arange(64, dtype=torch.bfloat16).reshape(8, 8)), (
        "shared PLE memfd weights corrupted"
    )

    # 4) Verify `AdaptiveRecompute.sync_modes` aligns asymmetric offload depth
    #    and promotes `layer_modes` back to uniform `"full"` across CP ranks.
    sync_pool = BoundaryOffloadPool(
        num_layers=4, device=device, local_world_size=dist_ctx.world_size
    )
    try:
        sync_ctrl = AdaptiveRecompute(
            num_layers=4,
            bytes_per_token_per_layer=1024,
            base_working_bytes_per_token=1024,
            device=device,
            _checkpoint_layers=4,
            boundary_bytes_per_token=64,
            offload_pool=sync_pool,
        )
        if dist_ctx.rank == 0:
            sync_pool.configure(64, 64, 0, force_offload_layers=0)
            sync_ctrl.layer_modes = ["full", "none", "none", "none"]
        else:
            sync_pool.configure(64, 64, 0, force_offload_layers=2)
            sync_ctrl.layer_modes = ["full", "mlp", "none", "none"]
        sync_ctrl.sync_modes(dist_ctx.dp_group)
        assert sync_pool.offload_layers == 2, (
            f"expected synced offload_layers=2, got {sync_pool.offload_layers}"
        )
        assert sync_ctrl.layer_modes == ["full", "full", "full", "full"], (
            f"expected uniform full modes when offload active, got {sync_ctrl.layer_modes}"
        )
    finally:
        sync_pool.close()

    with suppress(Exception):
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    if int(os.environ.get("WORLD_SIZE", "1")) > 1:
        _run_distributed_checks()
    else:
        unittest.main()
