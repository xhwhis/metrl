"""Dynamic contiguous Context Parallelism (`CP = world_size`) for long-context
Qwen4 (QSA + GDN + PLE) sequences inside an SPMD worker group.

Reuses the worker's existing `dp_group` and `FrozenBaseSharder` layout so short
and medium packs continue running standard DP waves at full throughput while
sequences above `cp_min_tokens` (up to `1,048,576` tokens on 4 GPUs) switch to
a lockstep CP wave across all ranks without re-sharding weights or optimizer
state:
- Embedding + mRoPE: each rank embeds its contiguous `[q_offset, q_offset + L_loc)`
  slice with global `position_ids`.
- PLE (layer 2): each rank hashes its `[q_offset - lead, q_offset + L_loc)`
  token window (`lead <= ngram_size - 1`) for bit-exact n-gram lookup and
  exchanges a differentiable `halo`-token (`9`-token) boundary for fused
  `F.conv1d`.
- GDN (`GatedDeltaNet`, 30 layers): uses FLA's native `FLACPContext`
  (`layout="contiguous"`) in both `causal_conv1d` (3-token halo) and
  `chunk_gated_delta_rule` (~2 MiB state exchange), avoiding 6 GiB All-to-All.
- QSA (`QwenSparseSelfAttention`, 10 layers): gathers compressed indexer keys
  (`64 MiB` at 1M) and differentiable K/V (`1 GiB` each at 1M) across CP ranks
  and runs `qsa.py`'s offset-aware Triton block-sparse kernels.
- MoE MLP + chunked unembed: token-wise independent across ranks (with
  `offload.py` bounding MoE chunk VRAM and offloading checkpoint boundaries).
"""

import contextlib
import logging
import math
import types
from collections.abc import Callable, Generator, Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol, cast

import numpy as np
import torch
import torch.distributed
import torch.nn.functional as F
import torch.utils.checkpoint
from metrl.engines.megatron import loss
from metrl.engines.megatron.dist import DistContext
from metrl.engines.megatron.model import (
    LoadedBase,
    WrappedSlotModule,
    gpt_model,
    project_hidden,
)
from metrl.engines.megatron.packs import PackedLogprobItem, RawPackResult, route_slot
from metrl.engines.megatron.qsa import QsaCpHolder, QsaCpSpec
from metrl.engines.megatron.qwen4 import PlePrefetcher
from metrl.engines.megatron.recompute import decoder_layers
from metrl.engines.megatron.spmd.bus import CpShardTask

_LOG = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class CpWaveSpec:
    """Active per-rank coordinates for one contiguous CP wave."""

    group: torch.distributed.ProcessGroup
    rank: int
    world_size: int
    global_len: int
    local_len: int
    q_offset: int
    ple_lead: int
    ple_window_gpu: torch.Tensor
    fla_cp: object


class _CpState:
    __slots__ = ("active",)

    def __init__(self) -> None:
        self.active: CpWaveSpec | None = None


class _GdnProto(Protocol):
    conv1d: torch.nn.Conv1d
    conv_bias: bool
    activation: str
    A_log: torch.Tensor
    dt_bias: torch.Tensor
    in_proj: Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor | None]]
    forward_pre_attn_and_core_attn: Callable[..., torch.Tensor]

    def _split_projection(
        self, qkvzba: torch.Tensor, batch: int, seq_len: int, cp_size: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]: ...

    def _prepare_input_for_gated_delta_rule(
        self,
        qkv: torch.Tensor,
        gate: torch.Tensor,
        A_log_local_cp: torch.Tensor,
        dt_bias_local_cp: torch.Tensor,
        batch: int,
        seq_len: int,
        *gate_feats: torch.Tensor,
        cp_size_headwise: int | None = None,
    ) -> dict[str, torch.Tensor]: ...

    def _apply_gated_norm(self, x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor: ...


class _PleEmbeddingProto(Protocol):
    ngram_size: int

    def compute_ngram_ids(
        self, token_ids: torch.Tensor, cu_seqlens: torch.Tensor | None = None
    ) -> torch.Tensor: ...


class _PleProto(Protocol):
    ple_embedding: _PleEmbeddingProto
    conv1d: torch.nn.Module
    conv_kernel_size: int
    conv_dilation: int
    halo: int
    _ngram_ids: torch.Tensor | None
    _position_in_sequence: torch.Tensor | None
    prepare: Callable[..., None]
    _local_positions: Callable[..., torch.Tensor]
    _causal_dilated_conv: Callable[..., torch.Tensor]
    forward: Callable[[torch.Tensor], torch.Tensor]


def _make_gdn_cp_forward(
    gdn: _GdnProto,
    orig_forward: Callable[..., torch.Tensor],
    cp_state: _CpState,
    causal_conv1d_fn: Callable[..., tuple[torch.Tensor, torch.Tensor | None]],
    chunk_gdr_fn: Callable[..., tuple[torch.Tensor, torch.Tensor | None]],
) -> Callable[..., torch.Tensor]:
    def _forward(
        _self: object,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None,
        inference_context: object = None,
        packed_seq_params: object = None,
        sequence_len_offset: int | None = None,
        *,
        inference_params: object = None,
        packed_sequence_cp_metadata: object = None,
        **kwargs: object,
    ) -> torch.Tensor:
        cp = cp_state.active
        if cp is None:
            return orig_forward(
                hidden_states,
                attention_mask,
                inference_context=inference_context,
                packed_seq_params=packed_seq_params,
                sequence_len_offset=sequence_len_offset,
                inference_params=inference_params,
                packed_sequence_cp_metadata=packed_sequence_cp_metadata,
                **kwargs,
            )
        assert packed_seq_params is None, "CP GDN expects an unpacked contiguous sequence slice"
        local_len, batch, _ = (
            int(hidden_states.shape[0]),
            int(hidden_states.shape[1]),
            int(hidden_states.shape[2]),
        )
        assert batch == 1 and local_len == cp.local_len, (
            f"CP GDN shape mismatch: got ({local_len}, {batch}), expected ({cp.local_len}, 1)"
        )
        qkvzba, _ = gdn.in_proj(hidden_states)
        qkv, gate, beta, alpha = gdn._split_projection(qkvzba.transpose(0, 1), batch, local_len, 1)
        del qkvzba
        conv_w = gdn.conv1d.weight.squeeze(1)
        conv_b = gdn.conv1d.bias if gdn.conv_bias else None
        qkv, _ = causal_conv1d_fn(
            x=qkv,
            weight=conv_w,
            bias=conv_b,
            activation=gdn.activation,
            initial_state=None,
            output_final_state=False,
            cp_context=cp.fla_cp,
        )
        kernel_inputs = gdn._prepare_input_for_gated_delta_rule(
            qkv,
            gate,
            gdn.A_log,
            gdn.dt_bias,
            batch,
            local_len,
            beta,
            alpha,
            cp_size_headwise=1,
        )
        del qkv, beta, alpha
        gate_out = kernel_inputs.pop("gate")
        core_attn_out, _ = chunk_gdr_fn(
            **kernel_inputs,
            initial_state=None,
            output_final_state=False,
            use_qk_l2norm_in_kernel=False,
            cp_context=cp.fla_cp,
        )
        del kernel_inputs
        norm_out = gdn._apply_gated_norm(core_attn_out, gate_out)
        del core_attn_out, gate_out
        return norm_out.reshape(batch, local_len, -1).transpose(0, 1).contiguous()

    return _forward


class _HaloGatherCtx(Protocol):
    group: torch.distributed.ProcessGroup
    rank: int
    world_size: int


class _AllGatherHaloFn(torch.autograd.Function):
    """Differentiable PLE boundary-halo shift (`all_gather_into_tensor` forward,
    `reduce_scatter_tensor` backward): rank 0 receives exact zeros (avoiding
    `Inf * 0.0 -> NaN`) and rank `r > 0` receives rank `r - 1`'s trailing halo."""

    @staticmethod
    def forward(
        ctx: object, tail: torch.Tensor, group: torch.distributed.ProcessGroup, rank: int
    ) -> torch.Tensor:
        hc = cast(_HaloGatherCtx, ctx)
        hc.group = group
        hc.rank = rank
        hc.world_size = group.size()
        t_c = tail.contiguous()
        gathered = torch.empty((hc.world_size, *t_c.shape), dtype=t_c.dtype, device=t_c.device)
        torch.distributed.all_gather_into_tensor(gathered, t_c, group=group)
        if rank == 0:
            return torch.zeros_like(t_c)
        return gathered[rank - 1].clone()

    @staticmethod
    def backward(ctx: object, *grad_outputs: torch.Tensor) -> tuple[torch.Tensor, None, None]:
        hc = cast(_HaloGatherCtx, ctx)
        g_prev = grad_outputs[0].contiguous()
        g_all = torch.zeros(
            (hc.world_size, *g_prev.shape), dtype=g_prev.dtype, device=g_prev.device
        )
        if hc.rank > 0:
            g_all[hc.rank - 1].copy_(g_prev)
        g_local = torch.empty(g_prev.shape, dtype=g_prev.dtype, device=g_prev.device)
        torch.distributed.reduce_scatter_tensor(g_local, g_all, group=hc.group)
        return g_local, None, None


def _patch_ple_cp(ple: _PleProto, cp_state: _CpState) -> None:
    orig_prepare = ple.prepare
    orig_local_positions = ple._local_positions
    orig_causal_conv = ple._causal_dilated_conv
    orig_forward = ple.forward

    def _prepare(
        _self: object, token_ids: torch.Tensor, cu_seqlens: torch.Tensor | None = None
    ) -> None:
        cp = cp_state.active
        if cp is None:
            orig_prepare(token_ids, cu_seqlens)
            return
        assert cu_seqlens is None, "CP PLE expects an unpacked contiguous sequence slice"
        with torch.no_grad():
            ngram_window = ple.ple_embedding.compute_ngram_ids(cp.ple_window_gpu, None)
            ple._ngram_ids = ngram_window[:, cp.ple_lead :].contiguous()
            ple._position_in_sequence = torch.arange(
                cp.q_offset,
                cp.q_offset + cp.local_len,
                device=token_ids.device,
                dtype=torch.long,
            ).unsqueeze(0)

    def _local_positions(_self: object, seq_len_local: int) -> torch.Tensor:
        if cp_state.active is None:
            return orig_local_positions(seq_len_local)
        positions = ple._position_in_sequence
        assert positions is not None, "PLE.prepare() must run before _local_positions()"
        out = positions.transpose(0, 1)
        assert int(out.shape[0]) == seq_len_local, (
            f"CP PLE positions cover {out.shape[0]} tokens, expected {seq_len_local}"
        )
        return out

    def _causal_dilated_conv(
        _self: object, x: torch.Tensor, positions: torch.Tensor
    ) -> torch.Tensor:
        cp = cp_state.active
        if cp is None:
            return orig_causal_conv(x, positions)
        s_local = int(x.shape[0])
        expected_halo = (ple.conv_kernel_size - 1) * ple.conv_dilation
        assert ple.halo == expected_halo, (
            f"CP PLE halo ({ple.halo}) must match (kernel - 1) * dilation ({expected_halo})"
        )
        assert s_local >= ple.halo, (
            f"CP PLE chunk ({s_local}) must be at least the conv halo ({ple.halo})"
        )
        if ple.halo > 0:
            prev = cast(
                torch.Tensor,
                _AllGatherHaloFn.apply(x[-ple.halo :].contiguous(), cp.group, cp.rank),
            )
            x_ext = torch.cat([prev, x], dim=0)
        else:
            x_ext = x
        # For a single contiguous document with rank 0 left-padded by zeros and
        # ranks > 0 carrying their exact `halo`-token predecessor slice, a
        # single fused depthwise `F.conv1d` is mathematically identical to the
        # 4-tap masked loop while avoiding ~40 GiB of FP32 intermediates at 1M.
        weight = cast(torch.Tensor, ple.conv1d.weight).to(dtype=x.dtype)
        raw_bias = getattr(ple.conv1d, "bias", None)
        bias = raw_bias.to(dtype=x.dtype) if isinstance(raw_bias, torch.Tensor) else None
        channels = int(x.shape[2])
        conv_in = x_ext.permute(1, 2, 0).contiguous()
        conv_out = F.conv1d(
            conv_in,
            weight,
            bias=bias,
            dilation=ple.conv_dilation,
            groups=channels,
        )
        return conv_out.permute(2, 0, 1).contiguous()

    def _forward(_self: object, hidden_states: torch.Tensor) -> torch.Tensor:
        cp = cp_state.active
        # On very long CP slices (e.g. 512k/1M), checkpoint the single PLE
        # submodule inside its decoder layer so its ~36 GiB of 4-stream HC
        # intermediates are not held live during the same layer's GDN backward.
        if cp is None or not torch.is_grad_enabled() or int(hidden_states.shape[0]) <= 32768:
            return orig_forward(hidden_states)
        if hidden_states.requires_grad:
            return torch.utils.checkpoint.checkpoint(
                orig_forward, hidden_states, use_reentrant=True, preserve_rng_state=False
            )
        anchor = hidden_states.new_empty((), requires_grad=True)
        return torch.utils.checkpoint.checkpoint(
            lambda h, _a: orig_forward(h),
            hidden_states,
            anchor,
            use_reentrant=True,
            preserve_rng_state=False,
        )

    ple.prepare = types.MethodType(_prepare, ple)
    ple._local_positions = types.MethodType(_local_positions, ple)
    ple._causal_dilated_conv = types.MethodType(_causal_dilated_conv, ple)
    ple.forward = types.MethodType(_forward, ple)


class SpmdCpController:
    """Manages scoped contiguous CP=W execution across QSA, GDN, and PLE layers."""

    def __init__(
        self,
        *,
        group: torch.distributed.ProcessGroup,
        rank: int,
        world_size: int,
        device: torch.device,
        cp_state: _CpState,
        qsa_holder: QsaCpHolder,
        build_fla_cp: Callable[..., object],
        conv1d_kernel_size: int,
        compress_ratio: int,
        ple_ngram_size: int,
        ple_halo: int,
    ) -> None:
        self.group = group
        self.rank = rank
        self.world_size = world_size
        self.device = device
        self._cp_state = cp_state
        self._qsa_holder = qsa_holder
        self._build_fla_cp = build_fla_cp
        self._conv1d_kernel_size = conv1d_kernel_size
        self.compress_ratio = compress_ratio
        self.ple_lead_max = max(0, ple_ngram_size - 1)
        # Align each rank's local length to FLA's 64-token GDN chunk size as
        # well as QSA `compress_ratio` and `ple_halo`.
        base_align = math.lcm(64, compress_ratio)
        local_align = base_align * max(1, (ple_halo + base_align - 1) // base_align)
        self.pad_align = world_size * local_align

    @contextlib.contextmanager
    def activate(
        self,
        global_len: int,
        ple_window_gpu: torch.Tensor,
        ple_lead: int,
    ) -> Generator[CpWaveSpec, None, None]:
        assert global_len % self.pad_align == 0, (
            f"CP global_len ({global_len}) must be divisible by pad_align ({self.pad_align})"
        )
        local_len = global_len // self.world_size
        q_offset = self.rank * local_len
        cu_cpu = torch.tensor([0, global_len], dtype=torch.long)
        cu_gpu = cu_cpu.to(device=self.device)
        fla_cp = self._build_fla_cp(
            cu_gpu,
            group=self.group,
            conv1d_kernel_size=self._conv1d_kernel_size,
            cu_seqlens_cpu=cu_cpu,
            layout="contiguous",
        )
        spec = CpWaveSpec(
            group=self.group,
            rank=self.rank,
            world_size=self.world_size,
            global_len=global_len,
            local_len=local_len,
            q_offset=q_offset,
            ple_lead=ple_lead,
            ple_window_gpu=ple_window_gpu,
            fla_cp=fla_cp,
        )
        self._cp_state.active = spec
        self._qsa_holder.active = QsaCpSpec(
            group=self.group,
            rank=self.rank,
            world_size=self.world_size,
            global_len=global_len,
            local_len=local_len,
            q_offset=q_offset,
        )
        try:
            yield spec
        finally:
            self._qsa_holder.active = None
            self._cp_state.active = None

    @contextlib.contextmanager
    def selection_cache(self, *, offload_to_cpu: bool) -> Generator[None, None, None]:
        with self._qsa_holder.selection_cache(offload_to_cpu=offload_to_cpu):
            yield

    def release_caches(self) -> None:
        self._qsa_holder.release_cpu_cache()


def install_spmd_cp(
    chunks: Sequence[torch.nn.Module],
    device: torch.device,
    dist_ctx: DistContext,
    qsa_holder: QsaCpHolder | None,
    *,
    use_mrope: bool,
) -> SpmdCpController | None:
    """Installs dynamic CP hooks on QSA + GDN + PLE layers when every decoder
    attention layer supports contiguous CP and mRoPE applies offset
    `position_ids`. Returns `None` on single-GPU workers, non-mRoPE models, or
    models with unpatched/non-QSA full-attention layers."""
    if (
        not use_mrope
        or dist_ctx.world_size <= 1
        or dist_ctx.dp_group is None
        or dist_ctx.dp_group.size() != dist_ctx.world_size
        or device.type != "cuda"
        or qsa_holder is None
    ):
        return None
    try:
        from fla.modules.causal_conv1d import causal_conv1d
        from fla.ops.cp import build_cp_context
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule

        from megatron.bridge.models.qwen.modeling_qwen4_exp.per_layer_embedding import (
            PerLayerEmbedding,
        )
        from megatron.bridge.models.qwen.modeling_qwen4_exp.qsa import (
            QwenSparseSelfAttention,
        )
        from megatron.core.ssm.gated_delta_net import GatedDeltaNet
    except ImportError:
        return None

    layers = decoder_layers(chunks)
    if not layers:
        return None

    qsa_layers: list[object] = []
    gdn_layers: list[_GdnProto] = []
    ple_layers: list[_PleProto] = []
    conv_kernel_size: int | None = None
    compress_ratio = 1
    ple_ngram_size = 0
    ple_halo = 0

    for layer in layers:
        attn = getattr(layer, "self_attention", None)
        if attn is None or not any(True for _ in attn.parameters()):
            pass
        elif isinstance(attn, QwenSparseSelfAttention):
            if id(attn) not in qsa_holder.patched_modules or not bool(
                getattr(attn.config, "qwen4_mrope", False)
            ):
                return None
            qsa_layers.append(attn)
            compress_ratio = math.lcm(compress_ratio, int(attn.indexer.compress_ratio))
        elif isinstance(attn, GatedDeltaNet):
            gdn_layers.append(cast(_GdnProto, attn))
            layer_k = int(cast(torch.Tensor, attn.conv1d.weight).shape[-1])
            if conv_kernel_size is None:
                conv_kernel_size = layer_k
            elif conv_kernel_size != layer_k:
                return None
        else:
            return None

        ple = getattr(layer, "per_layer_embedding", None)
        if isinstance(ple, PerLayerEmbedding):
            ple_typed = cast(_PleProto, ple)
            ple_layers.append(ple_typed)
            ple_ngram_size = max(ple_ngram_size, int(ple_typed.ple_embedding.ngram_size))
            ple_halo = max(ple_halo, int(ple_typed.halo))

    if not qsa_layers:
        return None
    resolved_conv_k = 4 if conv_kernel_size is None else conv_kernel_size

    cp_state = _CpState()
    conv1d_fn = cast(Callable[..., tuple[torch.Tensor, torch.Tensor | None]], causal_conv1d)
    gdr_fn = cast(Callable[..., tuple[torch.Tensor, torch.Tensor | None]], chunk_gated_delta_rule)
    for gdn in gdn_layers:
        gdn.forward_pre_attn_and_core_attn = types.MethodType(
            _make_gdn_cp_forward(
                gdn,
                gdn.forward_pre_attn_and_core_attn,
                cp_state,
                conv1d_fn,
                gdr_fn,
            ),
            gdn,
        )
    for ple in ple_layers:
        _patch_ple_cp(ple, cp_state)

    controller = SpmdCpController(
        group=dist_ctx.dp_group,
        rank=torch.distributed.get_rank(dist_ctx.dp_group),
        world_size=dist_ctx.dp_group.size(),
        device=device,
        cp_state=cp_state,
        qsa_holder=qsa_holder,
        build_fla_cp=build_cp_context,
        conv1d_kernel_size=resolved_conv_k,
        compress_ratio=compress_ratio,
        ple_ngram_size=ple_ngram_size,
        ple_halo=ple_halo,
    )
    _LOG.info(
        "enabled dynamic CP=%d across %d QSA, %d GDN, and %d PLE layer(s) (pad_align=%d)",
        dist_ctx.world_size,
        len(qsa_layers),
        len(gdn_layers),
        len(ple_layers),
        controller.pad_align,
    )
    return controller


def _cp_position_ids(
    q_offset: int, local_len: int, device: torch.device, *, use_mrope: bool
) -> torch.Tensor:
    pos_1d = torch.arange(q_offset, q_offset + local_len, dtype=torch.long, device=device)
    if use_mrope:
        return pos_1d.view(1, 1, local_len).expand(3, 1, local_len).contiguous()
    return pos_1d.unsqueeze(0)


def _forward_hidden_cp(
    chunks: list[torch.nn.Module],
    local_tokens: torch.Tensor,
    *,
    q_offset: int,
    use_mrope: bool,
    ple_prefetch: PlePrefetcher | None,
    ple_window_cpu: torch.Tensor,
    ple_lead: int,
) -> torch.Tensor:
    gpt = gpt_model(chunks)
    local_len = int(local_tokens.shape[0])
    ids = local_tokens.unsqueeze(0)
    pos = _cp_position_ids(q_offset, local_len, local_tokens.device, use_mrope=use_mrope)
    gpt.post_process = False
    try:
        with contextlib.ExitStack() as stack:
            if ple_prefetch is not None:
                stack.enter_context(
                    ple_prefetch.prefetch(
                        ple_window_cpu.unsqueeze(0),
                        None,
                        cp_slice=(ple_lead, ple_lead + local_len),
                    )
                )
            return gpt(input_ids=ids, position_ids=pos, attention_mask=None)
    finally:
        gpt.post_process = True


def _pad_axis0(arr: np.ndarray, pad_len: int, value: int | float | bool) -> np.ndarray:
    if pad_len <= 0:
        return arr
    pad_width = [(0, pad_len), *([(0, 0)] * (arr.ndim - 1))]
    return np.pad(arr, pad_width, mode="constant", constant_values=value)


def shard_cp_example(
    orig_idx: int,
    ex: loss.CpuExample,
    *,
    world_size: int,
    pad_align: int,
    ple_lead_max: int,
) -> list[CpShardTask]:
    """Right-pads one long `CpuExample` to a multiple of `pad_align` and splits
    it into `world_size` contiguous per-rank `CpShardTask` slices."""
    orig_len = int(ex.tokens.shape[0])
    rem = orig_len % pad_align
    global_len = orig_len if rem == 0 else orig_len + (pad_align - rem)
    local_len = global_len // world_size
    pad_len = global_len - orig_len

    padded_tokens = _pad_axis0(ex.tokens, pad_len, 0)
    padded_targets = _pad_axis0(ex.targets, pad_len, 0)
    padded_inputs = {name: _pad_axis0(arr, pad_len, 0.0) for name, arr in ex.inputs.items()}
    padded_active = _pad_axis0(ex.active_tokens, pad_len, False)
    if ex.routed_experts is not None:
        if pad_len > 0:
            # Assign distinct expert IDs `[0..topk - 1]` to padded tokens so
            # dropless MoE `routing_map` scatter never collapses duplicate IDs.
            topk = int(ex.routed_experts.shape[-1])
            pad_row = np.arange(topk, dtype=ex.routed_experts.dtype)
            pad_routed = np.broadcast_to(pad_row, (pad_len, *ex.routed_experts.shape[1:]))
            padded_routed: np.ndarray | None = np.concatenate(
                [ex.routed_experts, pad_routed], axis=0
            )
        else:
            padded_routed = ex.routed_experts
    else:
        padded_routed = None

    tasks: list[CpShardTask] = []
    for rank in range(world_size):
        lo = rank * local_len
        hi = lo + local_len
        valid_local_len = max(0, min(local_len, orig_len - lo))
        ple_lead = min(lo, ple_lead_max)
        ple_window_cpu = padded_tokens[lo - ple_lead : hi].copy()
        shard = loss.CpuExample(
            tokens=padded_tokens[lo:hi].copy(),
            targets=padded_targets[lo:hi].copy(),
            inputs={name: arr[lo:hi].copy() for name, arr in padded_inputs.items()},
            active_tokens=padded_active[lo:hi].copy(),
            routed_experts=padded_routed[lo:hi].copy() if padded_routed is not None else None,
        )
        tasks.append(
            CpShardTask(
                orig_idx=orig_idx,
                global_len=global_len,
                valid_local_len=valid_local_len,
                ple_lead=ple_lead,
                ple_window_cpu=ple_window_cpu,
                shard=shard,
            )
        )
    return tasks


def merge_cp_replies(
    spec: loss.Loss,
    local_items: Sequence[PackedLogprobItem],
    peer_replies: Sequence[tuple[int, object]],
    cp_indices: frozenset[int],
    world_size: int,
) -> list[PackedLogprobItem]:
    """Combines per-rank DP items and merges CP-sharded replies in rank order
    `0..world_size - 1` into one `PackedLogprobItem` per original datum."""
    if not cp_indices:
        merged: list[PackedLogprobItem] = list(local_items)
        for _, reply in peer_replies:
            merged.extend(cast(list[PackedLogprobItem], reply))
        return merged

    dp_items: list[PackedLogprobItem] = []
    cp_parts: dict[int, dict[int, PackedLogprobItem]] = {idx: {} for idx in cp_indices}

    def ingest(rank: int, items: Sequence[PackedLogprobItem]) -> None:
        for item in items:
            orig_idx = item[0]
            if orig_idx in cp_indices:
                cp_parts[orig_idx][rank] = item
            else:
                dp_items.append(item)

    ingest(0, local_items)
    for peer_rank, reply in peer_replies:
        ingest(peer_rank, cast(list[PackedLogprobItem], reply))

    for orig_idx in sorted(cp_indices):
        by_rank = cp_parts[orig_idx]
        assert len(by_rank) == world_size, (
            f"CP datum {orig_idx} returned {len(by_rank)}/{world_size} rank shards"
        )
        ordered = [by_rank[r] for r in range(world_size)]
        loss_sum = sum(item[1] for item in ordered)
        # All CP ranks hold the identical sequence-level GSPO log-ratio.
        ratio_val = ordered[0][2] if isinstance(spec, loss.Gspo) else 0.0
        merged_shape = [sum(item[3][0] for item in ordered), *ordered[0][3][1:]]
        merged_bytes = b"".join(item[4] for item in ordered)
        dp_items.append((orig_idx, loss_sum, ratio_val, merged_shape, merged_bytes))
    return dp_items


def _score_hidden_cp_chunked(
    base: LoadedBase,
    slot: int,
    hidden: torch.Tensor,
    targets: torch.Tensor,
    valid_len: int,
) -> torch.Tensor:
    if valid_len <= 0:
        return torch.empty((0, *targets.shape[1:]), dtype=torch.float32, device=hidden.device)
    gpt = gpt_model(base.chunks)
    chunk_size = base.score_chunk_size
    vocab_size = base.spec.vocab_size
    seq_first = hidden.ndim == 3 and hidden.shape[1] == 1
    parts: list[torch.Tensor] = []
    for start in range(0, valid_len, chunk_size):
        end = min(start + chunk_size, valid_len)
        h_slice = hidden[start:end] if seq_first else hidden[:, start:end]
        route_slot(base, slot, end - start)
        logits_chunk = project_hidden(gpt, h_slice, vocab_size)[0]
        parts.append(loss.gather_logprobs(logits_chunk, targets[start:end]))
        del logits_chunk, h_slice
    return parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)


def run_cp_shard(
    base: LoadedBase,
    cp: SpmdCpController,
    enabled: Mapping[str, WrappedSlotModule],
    slot: int,
    orig_idx: int,
    shard_ex: loss.Example,
    *,
    global_len: int,
    valid_local_len: int,
    ple_window_cpu: torch.Tensor,
    ple_lead: int,
    spec: loss.Loss,
    backward: bool,
) -> RawPackResult:
    """Runs forward (or chunked-unembed backward) for one CP rank's contiguous
    `[q_offset, q_offset + local_len)` slice of a single long example."""
    assert base.supports_chunked_head, "CP execution requires chunked unembedding head"
    local_len = int(shard_ex.tokens.shape[0])
    ple_window_gpu = ple_window_cpu.unsqueeze(0).to(device=base.device, dtype=torch.long)
    need_body = backward and any(info.group != "unembed" for info in enabled.values())
    gpt = gpt_model(base.chunks)
    chunk_size = base.score_chunk_size
    vocab_size = base.spec.vocab_size
    zero = torch.zeros((), dtype=torch.float64, device=base.device)
    valid_targets = shard_ex.targets[:valid_local_len]
    valid_inputs = {name: arr[:valid_local_len] for name, arr in shard_ex.inputs.items()}

    try:
        with contextlib.ExitStack() as stack:
            if shard_ex.routed_experts is not None:
                assert base.router_replay is not None, (
                    "routing replay requires an MoE router replay controller"
                )
                stack.enter_context(base.router_replay.replay(shard_ex.routed_experts))
            cp_spec = stack.enter_context(cp.activate(global_len, ple_window_gpu, ple_lead))
            if backward and base.recompute is not None:
                base.recompute.sync_modes(cp.group)
            if need_body:
                offload_active = (
                    base.recompute is not None
                    and base.recompute.offload_pool is not None
                    and base.recompute.offload_pool.offload_layers > 0
                )
                stack.enter_context(cp.selection_cache(offload_to_cpu=offload_active))
            route_slot(base, slot, local_len)

            if not backward:
                with torch.no_grad(), contextlib.ExitStack() as eval_stack:
                    if base.qwen4_ops is not None:
                        eval_stack.enter_context(base.qwen4_ops.inplace_no_grad())
                    hidden = _forward_hidden_cp(
                        base.chunks,
                        shard_ex.tokens,
                        q_offset=cp_spec.q_offset,
                        use_mrope=base.use_mrope,
                        ple_prefetch=base.ple_prefetch,
                        ple_window_cpu=ple_window_cpu,
                        ple_lead=ple_lead,
                    )
                    lp_valid = _score_hidden_cp_chunked(
                        base, slot, hidden, valid_targets, valid_local_len
                    )
                    del hidden
                    if isinstance(spec, loss.Gspo):
                        val, lr = _eval_gspo_cp(spec, lp_valid, valid_inputs, cp.group)
                    elif valid_local_len > 0:
                        val, lr = loss.evaluate(spec, lp_valid, valid_inputs)
                    else:
                        val, lr = zero, zero
                    return (
                        orig_idx,
                        val.detach().to(dtype=torch.float64),
                        lp_valid.detach(),
                        lr.detach().to(dtype=torch.float64),
                    )

            if need_body:
                hidden = _forward_hidden_cp(
                    base.chunks,
                    shard_ex.tokens,
                    q_offset=cp_spec.q_offset,
                    use_mrope=base.use_mrope,
                    ple_prefetch=base.ple_prefetch,
                    ple_window_cpu=ple_window_cpu,
                    ple_lead=ple_lead,
                )
            else:
                with torch.no_grad(), contextlib.ExitStack() as body_stack:
                    if base.qwen4_ops is not None:
                        body_stack.enter_context(base.qwen4_ops.inplace_no_grad())
                    hidden = _forward_hidden_cp(
                        base.chunks,
                        shard_ex.tokens,
                        q_offset=cp_spec.q_offset,
                        use_mrope=base.use_mrope,
                        ple_prefetch=base.ple_prefetch,
                        ple_window_cpu=ple_window_cpu,
                        ple_lead=ple_lead,
                    )

            hidden_detached = hidden.detach()
            seq_first = hidden_detached.ndim == 3 and hidden_detached.shape[1] == 1

            if isinstance(spec, loss.Gspo):
                with torch.no_grad():
                    lp_valid = _score_hidden_cp_chunked(
                        base, slot, hidden_detached, valid_targets, valid_local_len
                    )
                lp_leaf = lp_valid.detach().requires_grad_(True)
                val, lr = _eval_gspo_cp(spec, lp_leaf, valid_inputs, cp.group)
                if val.requires_grad:
                    val.backward()
                d_lp = (
                    lp_leaf.grad.detach()
                    if lp_leaf.grad is not None
                    else torch.zeros_like(lp_valid)
                )
                d_hidden = torch.zeros_like(hidden_detached) if need_body else None
                chunk_spans = [
                    (start, min(start + chunk_size, valid_local_len))
                    for start in range(0, valid_local_len, chunk_size)
                ]
                chunk_active: list[bool] = (
                    torch.stack([(d_lp[s:e] != 0.0).any() for s, e in chunk_spans])
                    .to(device="cpu")
                    .tolist()
                    if chunk_spans
                    else []
                )
                for (start, end), active in zip(chunk_spans, chunk_active, strict=True):
                    if not active:
                        continue
                    h_slice = (
                        hidden_detached[start:end] if seq_first else hidden_detached[:, start:end]
                    )
                    h_chunk = h_slice.detach().requires_grad_(need_body)
                    route_slot(base, slot, end - start)
                    logits_chunk = project_hidden(gpt, h_chunk, vocab_size)[0]
                    lp_sub = loss.gather_logprobs(logits_chunk, valid_targets[start:end])
                    lp_sub.backward(d_lp[start:end])
                    if d_hidden is not None and h_chunk.grad is not None:
                        if seq_first:
                            d_hidden[start:end].copy_(h_chunk.grad)
                        else:
                            d_hidden[:, start:end].copy_(h_chunk.grad)
                    del h_chunk, logits_chunk, lp_sub, h_slice
                del hidden_detached
                if need_body and d_hidden is not None and hidden.requires_grad:
                    route_slot(base, slot, local_len)
                    hidden.backward(d_hidden)
                del hidden, d_hidden
                return (
                    orig_idx,
                    val.detach().to(dtype=torch.float64),
                    lp_valid.detach(),
                    lr.detach().to(dtype=torch.float64),
                )

            d_hidden = torch.zeros_like(hidden_detached) if need_body else None
            lp_parts: list[torch.Tensor] = []
            loss_sum = zero.clone()
            for start in range(0, valid_local_len, chunk_size):
                end = min(start + chunk_size, valid_local_len)
                sub_targets = valid_targets[start:end]
                sub_inputs = {name: arr[start:end] for name, arr in valid_inputs.items()}
                has_active = bool(shard_ex.active_tokens[start:end].any())
                h_slice = hidden_detached[start:end] if seq_first else hidden_detached[:, start:end]
                route_slot(base, slot, end - start)
                if has_active:
                    h_chunk = h_slice.detach().requires_grad_(need_body)
                    logits_chunk = project_hidden(gpt, h_chunk, vocab_size)[0]
                    lp_sub = loss.gather_logprobs(logits_chunk, sub_targets)
                    sub_loss, _ = loss.evaluate(spec, lp_sub, sub_inputs)
                    if sub_loss.requires_grad:
                        sub_loss.backward()
                    if d_hidden is not None and h_chunk.grad is not None:
                        if seq_first:
                            d_hidden[start:end].copy_(h_chunk.grad)
                        else:
                            d_hidden[:, start:end].copy_(h_chunk.grad)
                    loss_sum = loss_sum + sub_loss.detach().to(dtype=torch.float64)
                    lp_parts.append(lp_sub.detach())
                    del h_chunk, logits_chunk, lp_sub, sub_loss
                else:
                    with torch.no_grad():
                        logits_chunk = project_hidden(gpt, h_slice, vocab_size)[0]
                        lp_sub = loss.gather_logprobs(logits_chunk, sub_targets)
                        sub_loss, _ = loss.evaluate(spec, lp_sub, sub_inputs)
                        loss_sum = loss_sum + sub_loss.detach().to(dtype=torch.float64)
                        lp_parts.append(lp_sub.detach())
                    del logits_chunk, lp_sub, sub_loss
                del h_slice

            if not lp_parts:
                lp_valid = torch.empty(
                    (0, *valid_targets.shape[1:]), dtype=torch.float32, device=base.device
                )
            elif len(lp_parts) == 1:
                lp_valid = lp_parts[0]
            else:
                lp_valid = torch.cat(lp_parts, dim=0)
            del hidden_detached
            # Always invoke backbone backward on every CP rank in lockstep so
            # collective hooks (`FrozenBaseSharder`, QSA, GDN, PLE) stay paired
            # even when one rank holds only masked prompt or padding tokens.
            if need_body and d_hidden is not None and hidden.requires_grad:
                route_slot(base, slot, local_len)
                hidden.backward(d_hidden)
            del hidden, d_hidden
            return (orig_idx, loss_sum, lp_valid.detach(), zero)
    finally:
        if base.recompute is not None:
            base.recompute.clear_offload()
        if base.base_shard is not None:
            base.base_shard.reshard_all()


def _eval_gspo_cp(
    spec: loss.Gspo,
    local_lp: torch.Tensor,
    inputs: Mapping[str, torch.Tensor],
    group: torch.distributed.ProcessGroup,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact sequence-level GSPO across CP ranks matching `loss.evaluate`:
    all-reduces the detached `(diff_sum, count)` over `sequence_ratio_mask != 0`
    and evaluates `loss.clipped_surrogate` on each rank's valid tokens."""
    sg_logprobs = local_lp.detach()
    in_ratio = inputs["sequence_ratio_mask"] != 0
    stats = torch.stack(
        (
            torch.where(in_ratio, sg_logprobs - inputs["logprobs"], 0.0).sum().to(torch.float32),
            in_ratio.to(torch.float32).sum(),
        )
    )
    torch.distributed.all_reduce(stats, op=torch.distributed.ReduceOp.SUM, group=group)
    log_ratio = stats[0] / stats[1]
    log_r = log_ratio + (local_lp - sg_logprobs)
    return (
        loss.clipped_surrogate(log_r, inputs["advantages"], spec.clip_low, spec.clip_high),
        log_ratio,
    )
