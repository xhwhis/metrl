"""Shared bitwise-exact KL0 Triton kernels used by Megatron and SGLang."""

from metrl.kl0.gdn import (
    KL0_GDN_BV,
    KL0_GDN_CONV_WIDTH,
    KL0_GDN_L2NORM_EPS,
    KL0_GDN_TRACK_CHUNK_SIZE,
    kl0_causal_conv1d_fwd,
    kl0_gdn_recurrent_fwd,
    kl0_gdn_recurrent_fwd_with_bwd,
    kl0_l2norm,
)
from metrl.kl0.moe import (
    KL0_MOE_BLOCK_K,
    KL0_MOE_BLOCK_M,
    KL0_MOE_BLOCK_N,
    TileTable,
    build_tiles_from_base_offs,
    build_tiles_from_group_ids,
    run_grouped_gemm,
)
from metrl.kl0.qsa import (
    append_tail_and_sort,
    kl0_mix_streams,
    kl0_qsa_fwd,
    kl0_qsa_indexer_scores_prefill,
    topk_nonneg_tie_free,
)

__all__ = [
    "KL0_GDN_BV",
    "KL0_GDN_CONV_WIDTH",
    "KL0_GDN_L2NORM_EPS",
    "KL0_GDN_TRACK_CHUNK_SIZE",
    "KL0_MOE_BLOCK_K",
    "KL0_MOE_BLOCK_M",
    "KL0_MOE_BLOCK_N",
    "TileTable",
    "append_tail_and_sort",
    "build_tiles_from_base_offs",
    "build_tiles_from_group_ids",
    "kl0_causal_conv1d_fwd",
    "kl0_gdn_recurrent_fwd",
    "kl0_gdn_recurrent_fwd_with_bwd",
    "kl0_l2norm",
    "kl0_mix_streams",
    "kl0_qsa_fwd",
    "kl0_qsa_indexer_scores_prefill",
    "run_grouped_gemm",
    "topk_nonneg_tie_free",
]
