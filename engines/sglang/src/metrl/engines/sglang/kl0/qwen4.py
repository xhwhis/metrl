"""KL0 hooks and external model override for Qwen4 (`Qwen4ExpForConditionalGeneration`).

Loaded automatically inside SGLang's scheduler subprocess when `kl0 = true` via
`SGLANG_EXTERNAL_MODEL_PACKAGE = "metrl.engines.sglang.kl0"`. Aligns Qwen4
HyperConnections, Per-Layer N-Gram Embeddings (PLE), and QSA block-sparse
attention with `metrl.kl0.qsa` and `metrl.engines.megatron.qsa` bit for
bit across prefill, RadixCache reuse, and CUDA-graph decode.
"""

from collections.abc import Callable
from typing import Protocol, cast

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from metrl.kl0.qsa import (
    append_tail_and_sort,
    kl0_mix_streams,
    kl0_qsa_fwd,
    kl0_qsa_indexer_scores_prefill,
    topk_nonneg_tie_free,
)

from sglang.kernels.ops.elementwise import qwen4_gate
from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
from sglang.srt.configs.qwen4_exp import Qwen4ExpConfig
from sglang.srt.layers import hyperconnection
from sglang.srt.layers.attention import qwen_sparse_attn_backend
from sglang.srt.layers.attention.qsa import qsa_indexer
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.models import qwen4_exp
from sglang.srt.models.qwen3_5 import Qwen3_5ForCausalLM
from sglang.srt.models.qwen4_exp import (
    Qwen4ExpForConditionalGeneration as _UpstreamQwen4ExpForConditionalGeneration,
)
from sglang.srt.models.qwen4_exp import Qwen4ExpVLModel

_NORM_BM = 8
_NORM_BC = 128
_NORM_WARPS = 8
_INDEXER_SCORE_BYTES = 256 << 20


class _Kl0Marker(Protocol):
    _metrl_kl0: bool


class _HasHiddenDim(Protocol):
    def get_hidden_dim(self, module_name: str, layer_idx: int) -> tuple[int, int]: ...


class _GroupedNormLike(Protocol):
    group_size: int | None
    weight: torch.Tensor
    variance_epsilon: float


class _GroupedNormCls(Protocol):
    forward: Callable[[_GroupedNormLike, torch.Tensor], torch.Tensor]


class _PleNormLike(Protocol):
    group_size: int | None
    weight: torch.Tensor
    eps: float


class _PleNormCls(Protocol):
    forward: Callable[[_PleNormLike, torch.Tensor], torch.Tensor]


class _HyperconnectionModule(Protocol):
    fused_hc_mix_supported: Callable[..., bool]


class _GatedResidualLike(Protocol):
    _jit_mix_ok: bool
    _fused_hc_ok: bool
    _jit_combine_ok: bool
    _split_combine_ok: bool
    _gate_stream: object
    _mix_flydsl_ok: bool
    _mix_compute: Callable[..., torch.Tensor]
    _combine_compute: Callable[..., torch.Tensor]


class _GatedResidualInitFn(Protocol):
    def __call__(self, inst: _GatedResidualLike, /, *args: object, **kwargs: object) -> None: ...


class _GatedResidualCls(Protocol):
    __init__: _GatedResidualInitFn


class _Qwen4GateModule(Protocol):
    can_fuse_qwen4_gate_reduce: Callable[..., bool]
    can_fuse_qwen4_gate_value: Callable[..., bool]


class _PleBatchLike(Protocol):
    use_decode_fast_path: bool
    state_indices: torch.Tensor
    lengths: torch.Tensor
    tokens_per_seq: int
    req_indices: torch.Tensor
    token_offsets: torch.Tensor


class _Conv1dLike(Protocol):
    weight: torch.Tensor


class _PleLayerLike(Protocol):
    layer_id: int
    conv1d: _Conv1dLike
    conv_kernel_size: int
    short_conv_dilation: int
    conv_channels: int
    short_conv_state_len: int


class _PleLayerCls(Protocol):
    _short_conv: Callable[[_PleLayerLike, torch.Tensor, ForwardBatch, _PleBatchLike], torch.Tensor]


class _ShortConvViewLike(Protocol):
    def layer_cache(self, layer_id: int) -> torch.Tensor: ...


class _ShortConvReaderLike(Protocol):
    view: _ShortConvViewLike
    view_layer_id: int


class _LayerRouterLike(Protocol):
    def read(self, layer_id: int, part: object = ...) -> object: ...


class _KvReaderLike(Protocol):
    def key(self) -> torch.Tensor: ...
    def value(self) -> torch.Tensor: ...


class _KvPoolLike(Protocol):
    layer_router: _LayerRouterLike


class _Qwen4ExpModule(Protocol):
    SHORT_CONV_PART: object

    def get_token_to_kv_pool(self) -> _KvPoolLike: ...

    def _ple_track_targets(
        self, forward_batch: ForwardBatch, batch: _PleBatchLike
    ) -> tuple[torch.Tensor, torch.Tensor] | None: ...


class _QsaIndexerLike(Protocol):
    compress_ratio: int
    block_topk: int
    index_n_heads: int
    index_head_dim: int


class _SelectPrefillFn(Protocol):
    def __call__(
        self,
        inst: _QsaIndexerLike,
        /,
        q: torch.Tensor,
        compressed_keys: torch.Tensor,
        row_starts: torch.Tensor,
        row_ends: torch.Tensor,
        query_positions: torch.Tensor,
        sequence_lengths_for_rows: torch.Tensor,
        max_row_keys: int | None = None,
        *,
        defer_expansion: bool = False,
    ) -> torch.Tensor: ...


class _SelectDecodeFn(Protocol):
    def __call__(
        self,
        inst: _QsaIndexerLike,
        /,
        q: torch.Tensor,
        compressed_cache: torch.Tensor,
        compressed_page_table: torch.Tensor,
        compressed_lengths: torch.Tensor,
        max_model_len: int,
        query_positions: torch.Tensor,
        sequence_lengths: torch.Tensor,
        defer_expansion: bool = False,
        rows_per_request: int = 1,
    ) -> torch.Tensor: ...


class _QsaIndexerCls(Protocol):
    _use_fused_prep: Callable[[_QsaIndexerLike, int], bool]
    select_prefill_tokens: _SelectPrefillFn
    select_decode_tokens: _SelectDecodeFn


class _QsaLayerLike(Protocol):
    layer_id: int
    tp_q_head_num: int
    tp_k_head_num: int
    head_dim: int
    scaling: float


class _KvLayerStoreLike(Protocol):
    def store(
        self,
        layer: _QsaLayerLike,
        out_cache_loc: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
    ) -> None: ...


class _KvLayersLike(Protocol):
    def layer(self, layer_id: int) -> _KvLayerStoreLike: ...


class _ReqToTokenPoolLike(Protocol):
    req_to_token: torch.Tensor


class _IndexerMetadataLike(Protocol):
    decode_logical_positions: torch.Tensor | None


class _QsaMetadataLike(Protocol):
    token_to_batch_idx: torch.Tensor
    row_req_pool_indices: torch.Tensor | None
    sequence_lengths: torch.Tensor
    indexer_metadata: _IndexerMetadataLike


class _QsaBackendLike(Protocol):
    compress_ratio: int
    kv_layers: _KvLayersLike
    token_to_kv_pool: _KvPoolLike
    req_to_token_pool: _ReqToTokenPoolLike

    def _resolve_metadata(self, forward_batch: ForwardBatch) -> _QsaMetadataLike: ...
    def _pad_extend_output(self, output: torch.Tensor, num_output_rows: int) -> torch.Tensor: ...


class _QsaForwardFn(Protocol):
    def __call__(
        self,
        inst: _QsaBackendLike,
        /,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: _QsaLayerLike,
        forward_batch: ForwardBatch,
        save_kv_cache: bool = True,
        topk_indices: torch.Tensor | None = None,
        **kwargs: object,
    ) -> torch.Tensor: ...


class _QsaBackendCls(Protocol):
    _finish_output: object
    _forward_extend: _QsaForwardFn
    _forward_decode: _QsaForwardFn


@triton.jit
def _kl0_grouped_rmsnorm_fwd_kernel(
    x_ptr: tl.tensor,
    weight_ptr: tl.tensor,
    output_ptr: tl.tensor,
    rows_count: int,
    eps: float,
    GROUPS: tl.constexpr,
    CHANNELS: tl.constexpr,
    BM: tl.constexpr,
    BC: tl.constexpr,
) -> None:
    width: tl.constexpr = GROUPS * CHANNELS
    rows = tl.program_id(0).to(tl.int64) * BM + tl.arange(0, BM).to(tl.int64)
    group = tl.program_id(1).to(tl.int64)
    row_mask = rows < rows_count
    base = rows[:, None] * width + group * CHANNELS
    squares = tl.zeros([BM, BC], dtype=tl.float32)
    for start in range(0, CHANNELS, BC):
        channels = start + tl.arange(0, BC)
        mask = row_mask[:, None] & (channels[None, :] < CHANNELS)
        values = tl.load(x_ptr + base + channels[None, :], mask=mask, other=0.0).to(tl.float32)
        squares += values * values
    rstd = tl.rsqrt(tl.sum(squares, axis=1) / CHANNELS + eps)
    for start in range(0, CHANNELS, BC):
        channels = start + tl.arange(0, BC)
        channel_mask = channels < CHANNELS
        mask = row_mask[:, None] & channel_mask[None, :]
        values = tl.load(x_ptr + base + channels[None, :], mask=mask, other=0.0).to(tl.float32)
        gain = (
            tl.load(weight_ptr + group * CHANNELS + channels, mask=channel_mask, other=0.0).to(
                tl.float32
            )
            + 1.0
        )
        normalized = values * rstd[:, None] * gain[None, :]
        tl.store(
            output_ptr + base + channels[None, :],
            normalized.to(output_ptr.dtype.element_ty),
            mask=mask,
        )


def _kl0_grouped_rmsnorm(
    x: torch.Tensor, weight: torch.Tensor, groups: int, eps: float
) -> torch.Tensor:
    orig_shape = x.shape
    width = int(orig_shape[-1])
    channels = width // groups
    x2 = x.reshape(-1, width).contiguous()
    rows = int(x2.shape[0])
    out = torch.empty_like(x2)
    if rows > 0:
        with torch.cuda.device(x2.device):
            _kl0_grouped_rmsnorm_fwd_kernel[(triton.cdiv(rows, _NORM_BM), groups)](
                x2,
                weight.contiguous(),
                out,
                rows,
                eps,
                GROUPS=groups,
                CHANNELS=channels,
                BM=_NORM_BM,
                BC=_NORM_BC,
                num_warps=_NORM_WARPS,
            )
    return out.reshape(orig_shape)


@triton.jit(do_not_specialize=["N_B"])
def _kl0_qsa_indexer_scores_decode_kernel(
    q_ptr: tl.tensor,
    k_cache_ptr: tl.tensor,
    page_table_ptr: tl.tensor,
    comp_lens_ptr: tl.tensor,
    out_ptr: tl.tensor,
    stride_qt: int,
    stride_qh: int,
    stride_qd: int,
    stride_kp: int,
    stride_ki: int,
    stride_kd: int,
    stride_pt_b: int,
    stride_pt_p: int,
    stride_out_t: int,
    stride_out_b: int,
    N_B: int,
    PAGE_SIZE: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
) -> None:
    pid_row = tl.program_id(0).to(tl.int64)
    pid_n = tl.program_id(1)
    offs_m = tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_d = tl.arange(0, D)

    vis = tl.load(comp_lens_ptr + pid_row).to(tl.int32)
    m_n = (offs_n < vis) & (offs_n < N_B)
    if pid_n * BN >= vis:
        tl.store(
            out_ptr + pid_row * stride_out_t + offs_n.to(tl.int64) * stride_out_b,
            float("-inf"),
            mask=offs_n < N_B,
        )
        return

    page_idx = tl.where(m_n, offs_n // PAGE_SIZE, 0)
    in_page = tl.where(m_n, offs_n % PAGE_SIZE, 0)
    phys_page = tl.load(
        page_table_ptr + pid_row * stride_pt_b + page_idx.to(tl.int64) * stride_pt_p,
        mask=m_n,
        other=0,
    ).to(tl.int64)
    k = tl.load(
        k_cache_ptr
        + phys_page[:, None] * stride_kp
        + in_page.to(tl.int64)[:, None] * stride_ki
        + offs_d.to(tl.int64)[None, :] * stride_kd,
        mask=m_n[:, None],
        other=0.0,
    )
    k_t = tl.trans(k)

    m_row0 = offs_m == 0
    acc_sum = tl.zeros([BM, BN], dtype=tl.float32)
    for h in tl.static_range(0, H):
        q = tl.load(
            q_ptr + pid_row * stride_qt + h * stride_qh + offs_d.to(tl.int64)[None, :] * stride_qd,
            mask=m_row0[:, None],
            other=0.0,
        )
        dot = tl.dot(q, k_t, out_dtype=tl.float32)
        acc_sum += tl.maximum(dot, 0.0)

    row0 = tl.sum(tl.where(m_row0[:, None], acc_sum, 0.0), axis=0)
    out_val = tl.where(m_n, row0, float("-inf"))
    tl.store(
        out_ptr + pid_row * stride_out_t + offs_n.to(tl.int64) * stride_out_b,
        out_val,
        mask=offs_n < N_B,
    )


def _mix_eager(
    hyper_input_normed: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    hc: int,
    hs: int,
) -> torch.Tensor:
    del hs
    down = F.silu(F.linear(hyper_input_normed, w_down) / hc)
    up = F.linear(down, w_up)
    return kl0_mix_streams(up, hyper_input_normed, hc)


def _combine_eager(
    block_output: torch.Tensor,
    residual: torch.Tensor,
    normed_residual: torch.Tensor,
    w_inject: torch.Tensor,
    hc: int,
    hs: int,
) -> torch.Tensor:
    streams = residual.unflatten(-1, (hc, hs))
    inject = 2.0 * torch.sigmoid(F.linear(normed_residual, w_inject) / hc)
    return (streams + block_output.unsqueeze(-2) * inject.unsqueeze(-1)).flatten(-2)


def _run_kl0_qsa_paged(
    backend: _QsaBackendLike,
    q_3d: torch.Tensor,
    layer: _QsaLayerLike,
    row_req_ids: torch.Tensor,
    q_pos: torch.Tensor,
    blk_ids: torch.Tensor,
) -> torch.Tensor:
    r = backend.compress_ratio
    kv_reader = cast(_KvReaderLike, backend.token_to_kv_pool.layer_router.read(layer.layer_id))
    k_buf = kv_reader.key()
    v_buf = kv_reader.value()
    req_to_token = backend.req_to_token_pool.req_to_token
    blk_i32 = blk_ids.to(device=q_3d.device, dtype=torch.int32).contiguous()
    blk_starts = torch.where(blk_i32 >= 0, blk_i32 * r, -1).contiguous()
    blk_lens = (blk_starts >= 0).sum(dim=-1, dtype=torch.int32)
    req_i32 = row_req_ids.to(device=q_3d.device, dtype=torch.int32).contiguous()
    pos_i32 = q_pos.to(device=q_3d.device, dtype=torch.int32).contiguous()
    out, _ = kl0_qsa_fwd(
        q_3d,
        k_buf,
        v_buf,
        req_to_token,
        req_i32,
        pos_i32,
        blk_starts,
        blk_lens,
        scale=float(layer.scaling),
        compress_ratio=r,
    )
    return out


def install_kl0_qwen4_hooks() -> None:
    if getattr(hyperconnection.GroupedGemmaRMSNorm.forward, "_metrl_kl0", False):
        return

    for obj, attr in (
        (hyperconnection.GroupedGemmaRMSNorm, "forward"),
        (hyperconnection, "fused_hc_mix_supported"),
        (hyperconnection.GatedResidual, "__init__"),
        (qwen4_exp.Qwen4ExpPLEGroupedNorm, "forward"),
        (qwen4_exp.Qwen4ExpPLELayer, "_short_conv"),
        (qwen4_gate, "can_fuse_qwen4_gate_reduce"),
        (qwen4_gate, "can_fuse_qwen4_gate_value"),
        (qsa_indexer.QSAIndexer, "_use_fused_prep"),
        (qsa_indexer.QSAIndexer, "select_prefill_tokens"),
        (qsa_indexer.QSAIndexer, "select_decode_tokens"),
        (qwen_sparse_attn_backend.QwenSparseAttnBackend, "_finish_output"),
        (qwen_sparse_attn_backend.QwenSparseAttnBackend, "_forward_extend"),
        (qwen_sparse_attn_backend.QwenSparseAttnBackend, "_forward_decode"),
    ):
        if not hasattr(obj, attr):
            raise RuntimeError(f"KL0 Qwen4 hook target {obj!r}.{attr} is missing in SGLang")

    hc_norm_cls = cast(_GroupedNormCls, hyperconnection.GroupedGemmaRMSNorm)
    hc_mod = cast(_HyperconnectionModule, hyperconnection)
    gr_cls = cast(_GatedResidualCls, hyperconnection.GatedResidual)
    ple_norm_cls = cast(_PleNormCls, qwen4_exp.Qwen4ExpPLEGroupedNorm)
    ple_layer_cls = cast(_PleLayerCls, qwen4_exp.Qwen4ExpPLELayer)
    q4_mod = cast(_Qwen4ExpModule, qwen4_exp)
    q4_gate_mod = cast(_Qwen4GateModule, qwen4_gate)
    indexer_cls = cast(_QsaIndexerCls, qsa_indexer.QSAIndexer)
    backend_cls = cast(_QsaBackendCls, qwen_sparse_attn_backend.QwenSparseAttnBackend)

    orig_hc_norm_fwd = hc_norm_cls.forward
    orig_fused_hc_mix_supported = hc_mod.fused_hc_mix_supported
    orig_gr_init = gr_cls.__init__
    orig_ple_norm_fwd = ple_norm_cls.forward
    orig_ple_short_conv = ple_layer_cls._short_conv
    orig_can_fuse_gate_reduce = q4_gate_mod.can_fuse_qwen4_gate_reduce
    orig_can_fuse_gate_value = q4_gate_mod.can_fuse_qwen4_gate_value
    orig_use_fused_prep = indexer_cls._use_fused_prep
    orig_select_prefill = indexer_cls.select_prefill_tokens
    orig_select_decode = indexer_cls.select_decode_tokens
    orig_finish = cast(
        Callable[[torch.Tensor, torch.dtype, torch.Tensor | None], torch.Tensor],
        backend_cls._finish_output,
    )
    orig_extend = backend_cls._forward_extend
    orig_decode = backend_cls._forward_decode

    def _kl0_hc_norm_fwd(self: _GroupedNormLike, x: torch.Tensor) -> torch.Tensor:
        if not is_batch_invariant_mode_enabled():
            return orig_hc_norm_fwd(self, x)
        groups = 1 if self.group_size is None else int(x.shape[-1]) // self.group_size
        return _kl0_grouped_rmsnorm(x, self.weight, groups, self.variance_epsilon)

    def _kl0_fused_hc_mix_supported(*args: object, **kwargs: object) -> bool:
        if is_batch_invariant_mode_enabled():
            return False
        return orig_fused_hc_mix_supported(*args, **kwargs)

    def _kl0_can_fuse_gate_reduce(*args: object, **kwargs: object) -> bool:
        if is_batch_invariant_mode_enabled():
            return False
        return orig_can_fuse_gate_reduce(*args, **kwargs)

    def _kl0_can_fuse_gate_value(*args: object, **kwargs: object) -> bool:
        if is_batch_invariant_mode_enabled():
            return False
        return orig_can_fuse_gate_value(*args, **kwargs)

    def _kl0_gr_init(self: _GatedResidualLike, /, *args: object, **kwargs: object) -> None:
        orig_gr_init(self, *args, **kwargs)
        self._jit_mix_ok = False
        self._fused_hc_ok = False
        self._jit_combine_ok = False
        self._split_combine_ok = False
        self._gate_stream = None
        self._mix_flydsl_ok = False
        self._mix_compute = _mix_eager
        self._combine_compute = _combine_eager

    def _kl0_ple_norm_fwd(self: _PleNormLike, x: torch.Tensor) -> torch.Tensor:
        if not is_batch_invariant_mode_enabled():
            return orig_ple_norm_fwd(self, x)
        groups = 1 if self.group_size is None else int(x.shape[-1]) // self.group_size
        return _kl0_grouped_rmsnorm(x, self.weight, groups, self.eps)

    def _kl0_ple_short_conv(
        self: _PleLayerLike,
        x: torch.Tensor,
        forward_batch: ForwardBatch,
        batch: _PleBatchLike,
    ) -> torch.Tensor:
        if not is_batch_invariant_mode_enabled():
            return orig_ple_short_conv(self, x, forward_batch, batch)
        if x.shape[0] == 0:
            return x
        short_conv = cast(
            _ShortConvReaderLike,
            q4_mod.get_token_to_kv_pool().layer_router.read(self.layer_id, q4_mod.SHORT_CONV_PART),
        )
        conv_state = short_conv.view.layer_cache(short_conv.view_layer_id)
        weight = self.conv1d.weight.squeeze(1).to(dtype=x.dtype)
        k_size = self.conv_kernel_size
        dilation = self.short_conv_dilation

        if batch.use_decode_fast_path:
            state = conv_state.index_select(0, batch.state_indices).to(dtype=x.dtype)
            conv_input = torch.cat([state, x.unsqueeze(-1)], dim=-1)
            out_f32 = torch.zeros_like(x, dtype=torch.float32)
            for tap in range(k_size):
                col = tap * dilation
                out_f32 = out_f32 + conv_input[:, :, col].float() * weight[:, tap].float()
            next_state = conv_input[:, :, 1:]
            conv_state[batch.state_indices] = next_state.to(dtype=conv_state.dtype)
            track = q4_mod._ple_track_targets(forward_batch, batch)
            if track is not None:
                track_indices, _ = track
                conv_state[track_indices] = next_state.to(dtype=conv_state.dtype)
            return F.silu(out_f32.to(x.dtype))

        state = conv_state.index_select(0, batch.state_indices).to(dtype=x.dtype)
        bs = int(batch.lengths.shape[0])
        tps = int(batch.tokens_per_seq)
        padded_seq = x.new_zeros((bs, tps, self.conv_channels))
        padded_seq[batch.req_indices, batch.token_offsets] = x
        conv_input = torch.cat([state, padded_seq.transpose(1, 2)], dim=-1)
        out_f32 = torch.zeros((bs, self.conv_channels, tps), dtype=torch.float32, device=x.device)
        for tap in range(k_size):
            col0 = tap * dilation
            out_f32 = out_f32 + conv_input[:, :, col0 : col0 + tps].float() * weight[
                :, tap
            ].float().unsqueeze(-1)
        conv_out = out_f32.to(x.dtype).transpose(1, 2)

        state_cols = torch.arange(self.short_conv_state_len, device=x.device, dtype=torch.long)

        def _gather_at(offsets: torch.Tensor) -> torch.Tensor:
            return conv_input.gather(
                2,
                (offsets.unsqueeze(1) + state_cols.unsqueeze(0))
                .unsqueeze(1)
                .expand(-1, self.conv_channels, -1),
            )

        conv_state[batch.state_indices] = _gather_at(batch.lengths).to(dtype=conv_state.dtype)
        track = q4_mod._ple_track_targets(forward_batch, batch)
        if track is not None:
            track_indices, track_offsets = track
            conv_state[track_indices] = _gather_at(track_offsets).to(dtype=conv_state.dtype)
        return F.silu(conv_out[batch.req_indices, batch.token_offsets])

    def _kl0_use_fused_prep(self: _QsaIndexerLike, num_tokens: int) -> bool:
        if is_batch_invariant_mode_enabled():
            return False
        return orig_use_fused_prep(self, num_tokens)

    def _kl0_select_prefill(
        self: _QsaIndexerLike,
        q: torch.Tensor,
        compressed_keys: torch.Tensor,
        row_starts: torch.Tensor,
        row_ends: torch.Tensor,
        query_positions: torch.Tensor,
        sequence_lengths_for_rows: torch.Tensor,
        max_row_keys: int | None = None,
        *,
        defer_expansion: bool = False,
    ) -> torch.Tensor:
        if not is_batch_invariant_mode_enabled():
            return orig_select_prefill(
                self,
                q,
                compressed_keys,
                row_starts,
                row_ends,
                query_positions,
                sequence_lengths_for_rows,
                max_row_keys=max_row_keys,
                defer_expansion=defer_expansion,
            )
        if compressed_keys.ndim != 3 or int(compressed_keys.shape[1]) != 1:
            raise RuntimeError(
                f"KL0 QSA prefill requires single-head compressed_keys [N, 1, D], "
                f"got {tuple(compressed_keys.shape)}"
            )
        rows = int(q.shape[0])
        r = self.compress_ratio
        k_slots = self.block_topk
        if rows == 0:
            return torch.empty((0, k_slots + 1), dtype=torch.int32, device=q.device)
        out_blocks = torch.full((rows, k_slots), -1, dtype=torch.int32, device=q.device)

        # Single D2H sync for all four 1-D metadata arrays instead of four per QSA layer.
        packed_meta = torch.stack(
            [
                row_starts.to(dtype=torch.int64),
                row_ends.to(dtype=torch.int64),
                query_positions.to(dtype=torch.int64),
                sequence_lengths_for_rows.to(dtype=torch.int64),
            ]
        ).tolist()
        starts_host = [int(x) for x in packed_meta[0]]
        ends_host = [int(x) for x in packed_meta[1]]
        pos_host = [int(x) for x in packed_meta[2]]
        seq_lens_host = [int(x) for x in packed_meta[3]]
        spans: list[tuple[int, int, int, int]] = []
        i = 0
        while i < rows:
            s_val = starts_host[i]
            seq_val = seq_lens_host[i]
            j = i + 1
            while (
                j < rows
                and starts_host[j] == s_val
                and seq_lens_host[j] == seq_val
                and pos_host[j] == pos_host[j - 1] + 1
            ):
                j += 1
            spans.append((i, j, s_val, max(ends_host[i:j])))
            i = j

        for r0, r1, comp_start, comp_end in spans:
            n_q = r1 - r0
            max_vis = comp_end - comp_start
            if max_vis <= 0:
                continue
            q_offset = pos_host[r0]
            if max_vis <= k_slots:
                vis = torch.div(
                    query_positions[r0:r1].to(torch.int32) + 1, r, rounding_mode="floor"
                ).clamp_max(max_vis)
                blk_1d = torch.arange(max_vis, dtype=torch.int32, device=q.device).unsqueeze(0)
                out_blocks[r0:r1, :max_vis] = torch.where(blk_1d < vis.unsqueeze(1), blk_1d, -1)
            else:
                k_doc = compressed_keys[comp_start:comp_end, 0, :].contiguous()
                chunk = max(64, min(512, _INDEXER_SCORE_BYTES // max(1, max_vis * 4)))
                score_buf = torch.empty(
                    min(chunk, n_q) * max_vis, dtype=torch.float32, device=q.device
                )
                assert (
                    int(q.shape[1]) >= self.index_n_heads and int(q.shape[2]) >= self.index_head_dim
                ), (
                    f"KL0 QSA prefill q shape {tuple(q.shape)} smaller than "
                    f"(heads={self.index_n_heads}, dim={self.index_head_dim})"
                )
                for st in range(0, n_q, chunk):
                    en = min(st + chunk, n_q)
                    rc = en - st
                    q_chunk = q[
                        r0 + st : r0 + en, : self.index_n_heads, : self.index_head_dim
                    ].contiguous()
                    scores = score_buf[: rc * max_vis].view(rc, max_vis)
                    kl0_qsa_indexer_scores_prefill(
                        q_chunk,
                        k_doc,
                        compress_ratio=r,
                        q_offset=q_offset + st,
                        out=scores,
                    )
                    out_blocks[r0 + st : r0 + en] = topk_nonneg_tie_free(scores, k_slots)
        return append_tail_and_sort(out_blocks, query_positions, r)

    def _kl0_select_decode(
        self: _QsaIndexerLike,
        q: torch.Tensor,
        compressed_cache: torch.Tensor,
        compressed_page_table: torch.Tensor,
        compressed_lengths: torch.Tensor,
        max_model_len: int,
        query_positions: torch.Tensor,
        sequence_lengths: torch.Tensor,
        defer_expansion: bool = False,
        rows_per_request: int = 1,
    ) -> torch.Tensor:
        if not is_batch_invariant_mode_enabled():
            return orig_select_decode(
                self,
                q,
                compressed_cache,
                compressed_page_table,
                compressed_lengths,
                max_model_len,
                query_positions,
                sequence_lengths,
                defer_expansion=defer_expansion,
                rows_per_request=rows_per_request,
            )
        if rows_per_request != 1:
            raise RuntimeError(
                f"KL0 QSA decode requires rows_per_request=1, got {rows_per_request}"
            )
        if compressed_cache.ndim != 4 or int(compressed_cache.shape[2]) != 1:
            raise RuntimeError(
                f"KL0 QSA decode requires single-head compressed_cache [P, PS, 1, D], "
                f"got {tuple(compressed_cache.shape)}"
            )
        bs = int(q.shape[0])
        r = self.compress_ratio
        k_slots = self.block_topk
        if bs == 0:
            return torch.empty((0, k_slots + 1), dtype=torch.int32, device=q.device)
        # Clamp visible compressed blocks to `(query_positions + 1) // r` so
        # padded CUDA graph slots (`query_positions == 0`) never select the
        # partial causal tail block twice.
        cl = compressed_lengths.to(device=q.device, dtype=torch.int32)
        causal_vis = torch.div(
            query_positions.to(device=q.device, dtype=torch.int32) + 1,
            r,
            rounding_mode="floor",
        ).clamp_min(0)
        vis_lens = torch.minimum(cl, causal_vis).contiguous()
        if max_model_len <= k_slots:
            out_blocks = torch.full((bs, k_slots), -1, dtype=torch.int32, device=q.device)
            if max_model_len > 0:
                blk_1d = torch.arange(max_model_len, dtype=torch.int32, device=q.device).unsqueeze(
                    0
                )
                out_blocks[:, :max_model_len] = torch.where(
                    blk_1d < vis_lens.unsqueeze(1), blk_1d, -1
                )
            return append_tail_and_sort(out_blocks, query_positions, r)

        q_active = q[:, : self.index_n_heads, :].contiguous()
        scores = torch.empty((bs, max_model_len), dtype=torch.float32, device=q.device)
        page_size = int(compressed_cache.shape[1])
        pt = compressed_page_table.to(device=q.device, dtype=torch.int32).contiguous()
        with torch.cuda.device(q.device):
            _kl0_qsa_indexer_scores_decode_kernel[(bs, triton.cdiv(max_model_len, 256))](
                q_active,
                compressed_cache,
                pt,
                vis_lens,
                scores,
                q_active.stride(0),
                q_active.stride(1),
                q_active.stride(2),
                compressed_cache.stride(0),
                compressed_cache.stride(1),
                compressed_cache.stride(3),
                pt.stride(0),
                pt.stride(1),
                scores.stride(0),
                scores.stride(1),
                max_model_len,
                PAGE_SIZE=page_size,
                H=self.index_n_heads,
                D=self.index_head_dim,
                BM=64,
                BN=256,
                num_warps=8,
                num_stages=3,
            )
        out_blocks = topk_nonneg_tie_free(scores, k_slots)
        return append_tail_and_sort(out_blocks, query_positions, r)

    def _kl0_finish_output(
        output: torch.Tensor, dtype: torch.dtype, output_gate: torch.Tensor | None
    ) -> torch.Tensor:
        if not is_batch_invariant_mode_enabled():
            return orig_finish(output, dtype, output_gate)
        if output_gate is None:
            return output.to(dtype)
        return (output * torch.sigmoid(output_gate.reshape(output.shape).float())).to(dtype)

    def _kl0_forward_extend(
        self: _QsaBackendLike,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: _QsaLayerLike,
        forward_batch: ForwardBatch,
        save_kv_cache: bool = True,
        topk_indices: torch.Tensor | None = None,
        **kwargs: object,
    ) -> torch.Tensor:
        if not is_batch_invariant_mode_enabled():
            return orig_extend(
                self, q, k, v, layer, forward_batch, save_kv_cache, topk_indices, **kwargs
            )
        assert topk_indices is not None, "KL0 QSA extend requires topk_indices"
        if save_kv_cache:
            self.kv_layers.layer(layer.layer_id).store(layer, forward_batch.out_cache_loc, k, v)
        q_3d = q.reshape(-1, layer.tp_q_head_num, layer.head_dim)
        num_output_rows = int(q_3d.shape[0])
        num_valid_rows = int(topk_indices.shape[0])
        metadata = self._resolve_metadata(forward_batch)
        row_req_ids = forward_batch.req_pool_indices.index_select(
            0, metadata.token_to_batch_idx[:num_valid_rows].long()
        )
        q_pos = forward_batch.positions
        if q_pos.ndim == 2:
            q_pos = q_pos[0]
        out = _run_kl0_qsa_paged(
            self, q_3d[:num_valid_rows], layer, row_req_ids, q_pos[:num_valid_rows], topk_indices
        )
        return self._pad_extend_output(out, num_output_rows)

    def _kl0_forward_decode(
        self: _QsaBackendLike,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: _QsaLayerLike,
        forward_batch: ForwardBatch,
        save_kv_cache: bool = True,
        topk_indices: torch.Tensor | None = None,
        **kwargs: object,
    ) -> torch.Tensor:
        if not is_batch_invariant_mode_enabled():
            return orig_decode(
                self, q, k, v, layer, forward_batch, save_kv_cache, topk_indices, **kwargs
            )
        assert topk_indices is not None, "KL0 QSA decode requires topk_indices"
        if save_kv_cache:
            self.kv_layers.layer(layer.layer_id).store(layer, forward_batch.out_cache_loc, k, v)
        q_3d = q.reshape(-1, layer.tp_q_head_num, layer.head_dim)
        metadata = self._resolve_metadata(forward_batch)
        row_req_ids = (
            metadata.row_req_pool_indices
            if metadata.row_req_pool_indices is not None
            else forward_batch.req_pool_indices
        )
        q_pos = metadata.indexer_metadata.decode_logical_positions
        if q_pos is None:
            q_pos = metadata.sequence_lengths - 1
        out = _run_kl0_qsa_paged(self, q_3d, layer, row_req_ids, q_pos, topk_indices)
        return out.reshape(q_3d.shape[0], -1)

    cast(_Kl0Marker, _kl0_hc_norm_fwd)._metrl_kl0 = True
    hc_norm_cls.forward = _kl0_hc_norm_fwd
    hc_mod.fused_hc_mix_supported = _kl0_fused_hc_mix_supported
    gr_cls.__init__ = _kl0_gr_init
    ple_norm_cls.forward = _kl0_ple_norm_fwd
    ple_layer_cls._short_conv = _kl0_ple_short_conv
    q4_gate_mod.can_fuse_qwen4_gate_reduce = _kl0_can_fuse_gate_reduce
    q4_gate_mod.can_fuse_qwen4_gate_value = _kl0_can_fuse_gate_value
    indexer_cls._use_fused_prep = _kl0_use_fused_prep
    indexer_cls.select_prefill_tokens = _kl0_select_prefill
    indexer_cls.select_decode_tokens = _kl0_select_decode
    backend_cls._finish_output = staticmethod(_kl0_finish_output)
    backend_cls._forward_extend = _kl0_forward_extend
    backend_cls._forward_decode = _kl0_forward_decode


class Qwen4ExpForConditionalGeneration(_UpstreamQwen4ExpForConditionalGeneration):
    """KL0 subclass of SGLang's `Qwen4ExpForConditionalGeneration` with LoRA
    hooks, BF16 router alignment, and disabled `kv_fp4_quant` / `alt_stream`."""

    supported_lora_modules = Qwen3_5ForCausalLM.supported_lora_modules

    def __init__(
        self,
        config: Qwen4ExpConfig,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        language_model_cls: type[torch.nn.Module] = Qwen4ExpVLModel,
    ) -> None:
        install_kl0_qwen4_hooks()
        super().__init__(config, quant_config, prefix, language_model_cls)
        layers = tuple(getattr(self.model, "layers", ()))
        if not layers:
            raise RuntimeError(
                "Qwen4ExpForConditionalGeneration has no model.layers; "
                "cannot apply Qwen4 KL0 overrides"
            )
        # SGLang calls `load_model()` before `maybe_enable_batch_invariant_mode()`,
        # so disable synthetic FP4 KV round-trips and `alt_stream` unconditionally
        # here (`metrl.engines.sglang.kl0` is only loaded when `kl0 = true`).
        # Keeping `alt_stream = None` avoids an upstream CUDA-graph race where
        # `_apply_qk_norm` writes `k` on `alt_stream` without `record_stream`.
        for layer in layers:
            if getattr(layer, "kv_fp4_quant", False):
                layer.kv_fp4_quant = False
            if hasattr(layer, "alt_stream"):
                layer.alt_stream = None

    def get_hidden_dim(self, module_name: str, layer_idx: int) -> tuple[int, int]:
        return cast(_HasHiddenDim, self.model).get_hidden_dim(module_name, layer_idx)


EntryClass = [Qwen4ExpForConditionalGeneration]
