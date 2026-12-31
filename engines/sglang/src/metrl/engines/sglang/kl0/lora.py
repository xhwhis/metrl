"""KL0 dense LoRA dispatch hooks for SGLang's `TorchNativeLoRABackend`.

Replaces `.addmm_`-based eager and graph LoRA GEMMs with separate `torch.mm` +
FP32 intermediate scaling + BF16 residual add matching Megatron bit for bit,
while falling back to upstream ops whenever batch-invariant mode is disabled.
"""

import dataclasses
from collections.abc import Callable
from typing import Protocol, cast

import torch

from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
from sglang.srt.lora import torch_ops
from sglang.srt.lora.backend import torch_backend
from sglang.srt.lora.backend.torch_backend import (
    TorchNativeLoRABackend,
    TorchNativeLoRABatchInfo,
)
from sglang.srt.lora.torch_ops import graph_lora_ops, lora_ops
from sglang.srt.lora.utils import get_lm_head_pruned_lens, merge_and_chunk_segments
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.runtime_context import get_exec


class _Kl0Marker(Protocol):
    _metrl_kl0: bool


type _LoraAControlFn = Callable[
    [
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        int,
    ],
    torch.Tensor,
]
type _LoraBControlFn = Callable[
    [
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
    ],
    torch.Tensor,
]
type _LoraAGraphFn = Callable[
    [
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor,
        int,
        torch.Tensor | None,
    ],
    torch.Tensor,
]
type _LoraBGraphFn = Callable[
    [
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
    ],
    torch.Tensor,
]
type _LoraADispatchFn = Callable[
    [torch.Tensor, torch.Tensor, TorchNativeLoRABatchInfo, int],
    torch.Tensor,
]
type _LoraBDispatchFn = Callable[
    [
        torch.Tensor,
        torch.Tensor,
        TorchNativeLoRABatchInfo,
        torch.Tensor,
        torch.Tensor | None,
    ],
    torch.Tensor,
]


class _LoraControlOpsModule(Protocol):
    sgemm_lora_a_fwd: _LoraAControlFn
    sgemm_lora_b_fwd: _LoraBControlFn


class _LoraGraphOpsModule(Protocol):
    sgemm_lora_a_graph_fwd: _LoraAGraphFn
    sgemm_lora_b_graph_fwd: _LoraBGraphFn


class _TorchOpsModule(Protocol):
    sgemm_lora_a_control_fwd: _LoraAControlFn
    sgemm_lora_b_control_fwd: _LoraBControlFn
    sgemm_lora_a_graph_fwd: _LoraAGraphFn
    sgemm_lora_b_graph_fwd: _LoraBGraphFn
    sgemm_lora_a_fwd: _LoraADispatchFn
    sgemm_lora_b_fwd: _LoraBDispatchFn


class _TorchBackendModule(Protocol):
    sgemm_lora_a_fwd: _LoraADispatchFn
    sgemm_lora_b_fwd: _LoraBDispatchFn


class _TorchNativeBackendLike(Protocol):
    device: torch.device
    batch_info: TorchNativeLoRABatchInfo | None
    lm_head_batch_info: TorchNativeLoRABatchInfo | None
    lm_head_pass_batch_infos: list[TorchNativeLoRABatchInfo] | None

    def _get_lm_head_pass_segments(
        self,
        weight_indices: list[int],
        pruned_lens: list[int],
    ) -> list[tuple[list[int], list[int]]] | None: ...

    def _build_lm_head_batch_info(
        self,
        lm_head_segments: tuple[list[int], list[int]],
        batch_info: TorchNativeLoRABatchInfo,
        expected_tokens: int,
    ) -> TorchNativeLoRABatchInfo: ...

    def _prepare_lm_head_batch_info(
        self,
        forward_batch: ForwardBatch,
        weight_indices: list[int],
        batch_info: TorchNativeLoRABatchInfo,
    ) -> tuple[TorchNativeLoRABatchInfo | None, list[TorchNativeLoRABatchInfo] | None]: ...


class _RunLoraASgemmFn(Protocol):
    def __call__(
        self,
        backend: _TorchNativeBackendLike,
        /,
        x: torch.Tensor,
        weights: torch.Tensor,
        stack_num: int = 1,
        *args: object,
        pruned_batch_info: TorchNativeLoRABatchInfo | None = None,
        **kwargs: object,
    ) -> torch.Tensor: ...


class _RunLoraBSgemmFn(Protocol):
    def __call__(
        self,
        backend: _TorchNativeBackendLike,
        /,
        x: torch.Tensor,
        weights: torch.Tensor,
        output_offset_cpu: torch.Tensor,
        base_output: torch.Tensor | None = None,
        *args: object,
        pruned_batch_info: TorchNativeLoRABatchInfo | None = None,
        **kwargs: object,
    ) -> torch.Tensor: ...


class _PrepareLoraBatchFn(Protocol):
    def __call__(
        self,
        backend: _TorchNativeBackendLike,
        /,
        forward_batch: ForwardBatch,
        weight_indices: list[int],
        lora_ranks: list[int],
        scalings: list[float],
        use_cuda_graph: bool,
        use_prefill_cuda_graph: bool = False,
    ) -> None: ...


class _TorchNativeBackendCls(Protocol):
    uses_max_rank_spaced_lora_layout: bool | property
    _build_lm_head_batch_info: Callable[
        [_TorchNativeBackendLike, tuple[list[int], list[int]], TorchNativeLoRABatchInfo, int],
        TorchNativeLoRABatchInfo,
    ]
    _prepare_lm_head_batch_info: Callable[
        [_TorchNativeBackendLike, ForwardBatch, list[int], TorchNativeLoRABatchInfo],
        tuple[TorchNativeLoRABatchInfo | None, list[TorchNativeLoRABatchInfo] | None],
    ]
    run_lora_a_sgemm: _RunLoraASgemmFn
    run_lora_b_sgemm: _RunLoraBSgemmFn
    prepare_lora_batch: _PrepareLoraBatchFn


def _kl0_sgemm_lora_a_control_fwd(
    inputs: torch.Tensor,
    weights: torch.Tensor,
    weight_indices: torch.Tensor,
    seg_len_tensor: torch.Tensor,
    lora_ranks: torch.Tensor,
    scaling_tensor: torch.Tensor,
    num_slices: int = 1,
) -> torch.Tensor:
    total_seq_len = inputs.shape[0]
    if weights.numel() == 0:
        return torch.zeros(total_seq_len, 0, dtype=inputs.dtype, device=inputs.device)

    _, weight_out_dim, _ = weights.shape
    max_rank = weight_out_dim // num_slices
    output = torch.zeros(
        total_seq_len,
        num_slices * max_rank,
        dtype=inputs.dtype,
        device=inputs.device,
    )

    token_offset = 0
    for lora_idx_t, seq_len_t in zip(weight_indices, seg_len_tensor, strict=True):
        seq_len = int(seq_len_t.item())
        if seq_len == 0:
            continue
        lora_idx = int(lora_idx_t.item())
        if lora_idx >= 0:
            rank = int(lora_ranks[lora_idx].item())
            if rank > 0:
                x_seq = inputs[token_offset : token_offset + seq_len]
                scale = float(scaling_tensor[lora_idx].item())
                for slice_idx in range(num_slices):
                    s = slice_idx * max_rank
                    mid = torch.mm(x_seq, weights[lora_idx, s : s + rank].T)
                    if scale != 1.0:
                        mid = mid * scale
                    output[token_offset : token_offset + seq_len, s : s + rank] = mid
        token_offset += seq_len

    return output


def _kl0_sgemm_lora_b_control_fwd(
    inputs: torch.Tensor,
    weights: torch.Tensor,
    weight_indices: torch.Tensor,
    seg_len_tensor: torch.Tensor,
    lora_ranks: torch.Tensor,
    slice_offsets: torch.Tensor,
    base_output: torch.Tensor | None = None,
) -> torch.Tensor:
    total_seq_len, input_dim = inputs.shape
    total_output_dim = int(slice_offsets[-1].item()) if len(slice_offsets) > 0 else 0
    if weights.numel() == 0:
        if base_output is not None:
            return base_output
        return torch.zeros(
            total_seq_len,
            total_output_dim,
            dtype=inputs.dtype,
            device=inputs.device,
        )

    num_slices = len(slice_offsets) - 1
    max_rank = input_dim // num_slices if num_slices > 0 else 0
    output = (
        base_output
        if base_output is not None
        else torch.zeros(
            total_seq_len,
            total_output_dim,
            dtype=inputs.dtype,
            device=inputs.device,
        )
    )

    token_offset = 0
    for lora_idx_t, seq_len_t in zip(weight_indices, seg_len_tensor, strict=True):
        seq_len = int(seq_len_t.item())
        if seq_len == 0:
            continue
        lora_idx = int(lora_idx_t.item())
        if lora_idx >= 0:
            rank = int(lora_ranks[lora_idx].item())
            if rank > 0:
                row = slice(token_offset, token_offset + seq_len)
                for slice_idx in range(num_slices):
                    s_in = slice_idx * max_rank
                    s_out = int(slice_offsets[slice_idx].item())
                    e_out = int(slice_offsets[slice_idx + 1].item())
                    x_slice = inputs[row, s_in : s_in + rank]
                    w_slice = weights[lora_idx, s_out:e_out, :rank]
                    # Separate `torch.mm` + BF16 add matches Megatron instead of `.addmm_`.
                    delta = torch.mm(x_slice, w_slice.T)
                    output[row, s_out:e_out] = output[row, s_out:e_out] + delta
        token_offset += seq_len

    return output


def _kl0_sgemm_lora_a_graph_fwd(
    inputs: torch.Tensor,
    weights: torch.Tensor,
    weight_indices: torch.Tensor,
    seg_len_tensor: torch.Tensor | None,
    scaling_tensor: torch.Tensor,
    num_slices: int = 1,
    lora_ranks: torch.Tensor | None = None,
) -> torch.Tensor:
    del seg_len_tensor
    total_seq_len = inputs.shape[0]
    if weights.numel() == 0:
        return torch.zeros(total_seq_len, 0, dtype=inputs.dtype, device=inputs.device)

    num_loras, weight_out_dim, _ = weights.shape
    max_rank = weight_out_dim // num_slices
    output = torch.zeros(
        total_seq_len,
        num_slices * max_rank,
        dtype=inputs.dtype,
        device=inputs.device,
    )

    active_ids = weight_indices[:total_seq_len]
    for lora_idx in range(num_loras):
        mask = active_ids == lora_idx
        if lora_ranks is not None:
            mask = mask & (lora_ranks[lora_idx] > 0)
        mask_2d = mask.unsqueeze(1)
        x_seq = torch.where(mask_2d, inputs, 0)
        mid = torch.mm(x_seq, weights[lora_idx].t())
        # Multiply in FP32 and cast back so CUDA graphs match eager `mid * py_float` on odd ranks.
        scaled = (mid.float() * scaling_tensor[lora_idx]).to(inputs.dtype)
        output = torch.where(mask_2d, scaled, output)

    return output


def _kl0_sgemm_lora_b_graph_fwd(
    inputs: torch.Tensor,
    weights: torch.Tensor,
    weight_indices: torch.Tensor,
    seg_len_tensor: torch.Tensor | None,
    slice_offsets: torch.Tensor,
    base_output: torch.Tensor | None = None,
    lora_ranks: torch.Tensor | None = None,
) -> torch.Tensor:
    del seg_len_tensor
    total_seq_len, input_dim = inputs.shape
    num_loras = weights.shape[0]
    total_output_dim = int(slice_offsets[-1].item()) if len(slice_offsets) > 0 else 0
    if weights.numel() == 0:
        if base_output is not None:
            return base_output
        return torch.zeros(
            total_seq_len,
            total_output_dim,
            dtype=inputs.dtype,
            device=inputs.device,
        )

    num_slices = len(slice_offsets) - 1
    max_rank = input_dim // num_slices if num_slices > 0 else 0
    output = (
        base_output
        if base_output is not None
        else torch.zeros(
            total_seq_len,
            total_output_dim,
            dtype=inputs.dtype,
            device=inputs.device,
        )
    )

    active_ids = weight_indices[:total_seq_len]
    for lora_idx in range(num_loras):
        mask = active_ids == lora_idx
        if lora_ranks is not None:
            mask = mask & (lora_ranks[lora_idx] > 0)
        mask_2d = mask.unsqueeze(1)
        inputs_masked = torch.where(mask_2d, inputs, 0)
        for slice_idx in range(num_slices):
            s_in = slice_idx * max_rank
            s_out = int(slice_offsets[slice_idx].item())
            e_out = int(slice_offsets[slice_idx + 1].item())
            x_slice = inputs_masked[..., s_in : s_in + max_rank]
            w_slice = weights[lora_idx, s_out:e_out]
            delta = torch.mm(x_slice, w_slice.t())
            cur = output[..., s_out:e_out]
            output[..., s_out:e_out] = torch.where(mask_2d, cur + delta, cur)

    return output


def _kl0_build_lm_head_batch_info(
    self: _TorchNativeBackendLike,
    lm_head_segments: tuple[list[int], list[int]],
    batch_info: TorchNativeLoRABatchInfo,
    expected_tokens: int,
) -> TorchNativeLoRABatchInfo:
    seg_wi_list, seg_lens_list = lm_head_segments
    num_segments = len(seg_wi_list)

    wi_cpu = torch.tensor(seg_wi_list, dtype=torch.int32, device="cpu")
    lens_cpu = torch.tensor(seg_lens_list, dtype=torch.int32, device="cpu")
    indptr_cpu = torch.zeros((num_segments + 1,), dtype=torch.int32, device="cpu")
    if num_segments > 0:
        indptr_cpu[1:] = torch.cumsum(lens_cpu, dim=0)

    return dataclasses.replace(
        batch_info,
        use_cuda_graph=False,
        bs=num_segments,
        num_segments=num_segments,
        max_len=max(seg_lens_list) if seg_lens_list else 0,
        seg_lens=lens_cpu.to(device=self.device),
        seg_indptr=indptr_cpu.to(device=self.device),
        weight_indices=wi_cpu.to(device=self.device),
        seg_lens_cpu=lens_cpu,
        seg_indptr_cpu=indptr_cpu,
        weight_indices_cpu=wi_cpu,
        expected_tokens=expected_tokens,
    )


def _kl0_prepare_lm_head_batch_info(
    self: _TorchNativeBackendLike,
    forward_batch: ForwardBatch,
    weight_indices: list[int],
    batch_info: TorchNativeLoRABatchInfo,
) -> tuple[TorchNativeLoRABatchInfo | None, list[TorchNativeLoRABatchInfo] | None]:
    pruned_lens = get_lm_head_pruned_lens(forward_batch)
    if pruned_lens is None:
        return None, None

    pruned_total = sum(pruned_lens)
    lm_head_segments = merge_and_chunk_segments(
        weight_indices, pruned_lens, chunk_size=max(pruned_total, 1)
    )
    lm_head_batch_info = self._build_lm_head_batch_info(lm_head_segments, batch_info, pruned_total)

    lm_head_pass_batch_infos: list[TorchNativeLoRABatchInfo] | None = None
    pass_segments = self._get_lm_head_pass_segments(weight_indices, pruned_lens)
    if pass_segments is not None:
        lm_head_pass_batch_infos = []
        for seg_wi, seg_lens_list in pass_segments:
            pass_total = sum(seg_lens_list)
            merged_segments = merge_and_chunk_segments(
                seg_wi, seg_lens_list, chunk_size=max(pass_total, 1)
            )
            lm_head_pass_batch_infos.append(
                self._build_lm_head_batch_info(merged_segments, batch_info, pass_total)
            )

    return lm_head_batch_info, lm_head_pass_batch_infos


def install_kl0_lora_hooks() -> None:
    """Installs idempotent KL0 dense LoRA hooks gated on batch-invariant mode."""
    if getattr(TorchNativeLoRABackend.run_lora_a_sgemm, "_metrl_kl0", False):
        return

    for obj, attr in (
        (lora_ops, "sgemm_lora_a_fwd"),
        (lora_ops, "sgemm_lora_b_fwd"),
        (graph_lora_ops, "sgemm_lora_a_graph_fwd"),
        (graph_lora_ops, "sgemm_lora_b_graph_fwd"),
        (torch_ops, "sgemm_lora_a_control_fwd"),
        (torch_ops, "sgemm_lora_b_control_fwd"),
        (torch_ops, "sgemm_lora_a_graph_fwd"),
        (torch_ops, "sgemm_lora_b_graph_fwd"),
        (torch_ops, "sgemm_lora_a_fwd"),
        (torch_ops, "sgemm_lora_b_fwd"),
        (torch_backend, "sgemm_lora_a_fwd"),
        (torch_backend, "sgemm_lora_b_fwd"),
        (TorchNativeLoRABackend, "uses_max_rank_spaced_lora_layout"),
        (TorchNativeLoRABackend, "_get_lm_head_pass_segments"),
        (TorchNativeLoRABackend, "run_lora_a_sgemm"),
        (TorchNativeLoRABackend, "run_lora_b_sgemm"),
        (TorchNativeLoRABackend, "prepare_lora_batch"),
    ):
        if not hasattr(obj, attr):
            raise RuntimeError(f"KL0 LoRA hook target {obj!r}.{attr} is missing in SGLang")

    control_mod = cast(_LoraControlOpsModule, lora_ops)
    graph_mod = cast(_LoraGraphOpsModule, graph_lora_ops)
    ops_mod = cast(_TorchOpsModule, torch_ops)
    backend_mod = cast(_TorchBackendModule, torch_backend)
    backend_cls = cast(_TorchNativeBackendCls, TorchNativeLoRABackend)

    orig_a_control = control_mod.sgemm_lora_a_fwd
    orig_b_control = control_mod.sgemm_lora_b_fwd
    orig_a_graph = graph_mod.sgemm_lora_a_graph_fwd
    orig_b_graph = graph_mod.sgemm_lora_b_graph_fwd
    orig_a_fwd = ops_mod.sgemm_lora_a_fwd
    orig_b_fwd = ops_mod.sgemm_lora_b_fwd
    orig_run_a = backend_cls.run_lora_a_sgemm
    orig_run_b = backend_cls.run_lora_b_sgemm
    orig_prepare_lora_batch = backend_cls.prepare_lora_batch

    def _guarded_a_control(
        inputs: torch.Tensor,
        weights: torch.Tensor,
        weight_indices: torch.Tensor,
        seg_len_tensor: torch.Tensor,
        lora_ranks: torch.Tensor,
        scaling_tensor: torch.Tensor,
        num_slices: int = 1,
    ) -> torch.Tensor:
        if not is_batch_invariant_mode_enabled():
            return orig_a_control(
                inputs,
                weights,
                weight_indices,
                seg_len_tensor,
                lora_ranks,
                scaling_tensor,
                num_slices,
            )
        return _kl0_sgemm_lora_a_control_fwd(
            inputs,
            weights,
            weight_indices,
            seg_len_tensor,
            lora_ranks,
            scaling_tensor,
            num_slices,
        )

    def _guarded_b_control(
        inputs: torch.Tensor,
        weights: torch.Tensor,
        weight_indices: torch.Tensor,
        seg_len_tensor: torch.Tensor,
        lora_ranks: torch.Tensor,
        slice_offsets: torch.Tensor,
        base_output: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if not is_batch_invariant_mode_enabled():
            return orig_b_control(
                inputs,
                weights,
                weight_indices,
                seg_len_tensor,
                lora_ranks,
                slice_offsets,
                base_output,
            )
        return _kl0_sgemm_lora_b_control_fwd(
            inputs,
            weights,
            weight_indices,
            seg_len_tensor,
            lora_ranks,
            slice_offsets,
            base_output,
        )

    def _guarded_a_graph(
        inputs: torch.Tensor,
        weights: torch.Tensor,
        weight_indices: torch.Tensor,
        seg_len_tensor: torch.Tensor | None,
        scaling_tensor: torch.Tensor,
        num_slices: int = 1,
        lora_ranks: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if not is_batch_invariant_mode_enabled():
            return orig_a_graph(
                inputs,
                weights,
                weight_indices,
                seg_len_tensor,
                scaling_tensor,
                num_slices,
                lora_ranks,
            )
        return _kl0_sgemm_lora_a_graph_fwd(
            inputs,
            weights,
            weight_indices,
            seg_len_tensor,
            scaling_tensor,
            num_slices,
            lora_ranks,
        )

    def _guarded_b_graph(
        inputs: torch.Tensor,
        weights: torch.Tensor,
        weight_indices: torch.Tensor,
        seg_len_tensor: torch.Tensor | None,
        slice_offsets: torch.Tensor,
        base_output: torch.Tensor | None = None,
        lora_ranks: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if not is_batch_invariant_mode_enabled():
            return orig_b_graph(
                inputs,
                weights,
                weight_indices,
                seg_len_tensor,
                slice_offsets,
                base_output,
                lora_ranks,
            )
        return _kl0_sgemm_lora_b_graph_fwd(
            inputs,
            weights,
            weight_indices,
            seg_len_tensor,
            slice_offsets,
            base_output,
            lora_ranks,
        )

    def _kl0_sgemm_lora_a_fwd(
        inputs: torch.Tensor,
        weights: torch.Tensor,
        batch_info: TorchNativeLoRABatchInfo,
        num_slices: int = 1,
    ) -> torch.Tensor:
        if not is_batch_invariant_mode_enabled():
            return orig_a_fwd(inputs, weights, batch_info, num_slices)
        if batch_info.use_cuda_graph:
            return _kl0_sgemm_lora_a_graph_fwd(
                inputs,
                weights,
                batch_info.weight_indices,
                batch_info.seg_lens,
                batch_info.scalings,
                num_slices,
                lora_ranks=batch_info.lora_ranks,
            )
        assert batch_info.weight_indices_cpu is not None, "eager LoRA requires weight_indices_cpu"
        assert batch_info.seg_lens_cpu is not None, "eager LoRA requires seg_lens_cpu"
        assert batch_info.lora_ranks_cpu is not None, "eager LoRA requires lora_ranks_cpu"
        assert batch_info.scalings_cpu is not None, "eager LoRA requires scalings_cpu"
        return _kl0_sgemm_lora_a_control_fwd(
            inputs,
            weights,
            batch_info.weight_indices_cpu,
            batch_info.seg_lens_cpu,
            batch_info.lora_ranks_cpu,
            batch_info.scalings_cpu,
            num_slices,
        )

    def _kl0_sgemm_lora_b_fwd(
        inputs: torch.Tensor,
        weights: torch.Tensor,
        batch_info: TorchNativeLoRABatchInfo,
        slice_offsets: torch.Tensor,
        base_output: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if not is_batch_invariant_mode_enabled():
            return orig_b_fwd(inputs, weights, batch_info, slice_offsets, base_output)
        if batch_info.use_cuda_graph:
            return _kl0_sgemm_lora_b_graph_fwd(
                inputs,
                weights,
                batch_info.weight_indices,
                batch_info.seg_lens,
                slice_offsets,
                base_output,
                lora_ranks=batch_info.lora_ranks,
            )
        assert batch_info.weight_indices_cpu is not None, "eager LoRA requires weight_indices_cpu"
        assert batch_info.seg_lens_cpu is not None, "eager LoRA requires seg_lens_cpu"
        assert batch_info.lora_ranks_cpu is not None, "eager LoRA requires lora_ranks_cpu"
        return _kl0_sgemm_lora_b_control_fwd(
            inputs,
            weights,
            batch_info.weight_indices_cpu,
            batch_info.seg_lens_cpu,
            batch_info.lora_ranks_cpu,
            slice_offsets,
            base_output,
        )

    def _kl0_run_lora_a_sgemm(
        self: _TorchNativeBackendLike,
        /,
        x: torch.Tensor,
        weights: torch.Tensor,
        stack_num: int = 1,
        *args: object,
        pruned_batch_info: TorchNativeLoRABatchInfo | None = None,
        **kwargs: object,
    ) -> torch.Tensor:
        if not is_batch_invariant_mode_enabled():
            return orig_run_a(
                self, x, weights, stack_num, *args, pruned_batch_info=pruned_batch_info, **kwargs
            )
        batch_info = pruned_batch_info if pruned_batch_info is not None else self.batch_info
        assert batch_info is not None, "LoRA batch_info must be prepared before run_lora_a_sgemm"
        return _kl0_sgemm_lora_a_fwd(
            inputs=x,
            weights=weights,
            batch_info=batch_info,
            num_slices=stack_num,
        )

    def _kl0_run_lora_b_sgemm(
        self: _TorchNativeBackendLike,
        /,
        x: torch.Tensor,
        weights: torch.Tensor,
        output_offset_cpu: torch.Tensor,
        base_output: torch.Tensor | None = None,
        *args: object,
        pruned_batch_info: TorchNativeLoRABatchInfo | None = None,
        **kwargs: object,
    ) -> torch.Tensor:
        if not is_batch_invariant_mode_enabled():
            return orig_run_b(
                self,
                x,
                weights,
                output_offset_cpu,
                base_output,
                *args,
                pruned_batch_info=pruned_batch_info,
                **kwargs,
            )
        batch_info = pruned_batch_info if pruned_batch_info is not None else self.batch_info
        assert batch_info is not None, "LoRA batch_info must be prepared before run_lora_b_sgemm"
        return _kl0_sgemm_lora_b_fwd(
            inputs=x,
            weights=weights,
            batch_info=batch_info,
            slice_offsets=output_offset_cpu,
            base_output=base_output,
        )

    def _kl0_prepare_lora_batch(
        self: _TorchNativeBackendLike,
        forward_batch: ForwardBatch,
        weight_indices: list[int],
        lora_ranks: list[int],
        scalings: list[float],
        use_cuda_graph: bool,
        use_prefill_cuda_graph: bool = False,
    ) -> None:
        orig_prepare_lora_batch(
            self,
            forward_batch,
            weight_indices,
            lora_ranks,
            scalings,
            use_cuda_graph,
            use_prefill_cuda_graph,
        )
        if not is_batch_invariant_mode_enabled():
            return
        assert self.batch_info is not None, "prepare_lora_batch must populate self.batch_info"
        self.lm_head_batch_info, self.lm_head_pass_batch_infos = self._prepare_lm_head_batch_info(
            forward_batch, weight_indices, self.batch_info
        )

    cast(_Kl0Marker, _kl0_run_lora_a_sgemm)._metrl_kl0 = True

    control_mod.sgemm_lora_a_fwd = _guarded_a_control
    control_mod.sgemm_lora_b_fwd = _guarded_b_control
    graph_mod.sgemm_lora_a_graph_fwd = _guarded_a_graph
    graph_mod.sgemm_lora_b_graph_fwd = _guarded_b_graph
    ops_mod.sgemm_lora_a_control_fwd = _guarded_a_control
    ops_mod.sgemm_lora_b_control_fwd = _guarded_b_control
    ops_mod.sgemm_lora_a_graph_fwd = _guarded_a_graph
    ops_mod.sgemm_lora_b_graph_fwd = _guarded_b_graph
    ops_mod.sgemm_lora_a_fwd = _kl0_sgemm_lora_a_fwd
    ops_mod.sgemm_lora_b_fwd = _kl0_sgemm_lora_b_fwd
    backend_mod.sgemm_lora_a_fwd = _kl0_sgemm_lora_a_fwd
    backend_mod.sgemm_lora_b_fwd = _kl0_sgemm_lora_b_fwd

    # Zero adapter slots on load and space stacked `lora_A` slices by `max_lora_rank`
    # only for deterministic/BI engines so non-BI runs keep SGLang's compact layout.
    # `ModelRunner.maybe_init_lora_manager()` initializes `LoRAMemoryPool` before
    # `maybe_enable_batch_invariant_mode()`, so inspect `get_exec()` as well.
    orig_spaced_layout = bool(
        getattr(TorchNativeLoRABackend, "uses_max_rank_spaced_lora_layout", False)
    )

    def _kl0_uses_max_rank_spaced_lora_layout(_self: object) -> bool:
        if is_batch_invariant_mode_enabled():
            return True
        try:
            if bool(get_exec().deterministic.enable_deterministic_inference):
                return True
        except ValueError:
            pass
        return orig_spaced_layout

    backend_cls.uses_max_rank_spaced_lora_layout = property(_kl0_uses_max_rank_spaced_lora_layout)
    backend_cls._build_lm_head_batch_info = _kl0_build_lm_head_batch_info
    backend_cls._prepare_lm_head_batch_info = _kl0_prepare_lm_head_batch_info
    backend_cls.run_lora_a_sgemm = _kl0_run_lora_a_sgemm
    backend_cls.run_lora_b_sgemm = _kl0_run_lora_b_sgemm
    backend_cls.prepare_lora_batch = _kl0_prepare_lora_batch
