"""Synthetic BF16 MoE, Qwen3.5 GDN+MoE, and Qwen4 QSA+GDN+PLE+HC checkpoint
builders shared by GPU KL0 E2E tests."""

import json
import shutil
import struct
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np


def _copy_tokenizer_files(out_dir: Path, base_name: str, base_path: str | None) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    tok_files = ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt")
    source_dir = Path(base_path) if base_path else None
    if source_dir is not None and source_dir.is_dir():
        for fname in tok_files:
            src = source_dir / fname
            if src.is_file():
                shutil.copy2(src, out_dir / fname)
        return
    from huggingface_hub import snapshot_download

    snap = Path(snapshot_download(base_name, allow_patterns=list(tok_files)))
    for fname in tok_files:
        src = snap / fname
        if src.is_file():
            shutil.copy2(src, out_dir / fname)


def _write_safetensors(out_dir: Path, tensors: Mapping[str, tuple[str, np.ndarray]]) -> None:
    header: dict[str, object] = {}
    offset = 0
    chunks: list[bytes] = []
    for name, (dtype_tag, arr) in tensors.items():
        if dtype_tag == "F32":
            raw = np.ascontiguousarray(arr, dtype="<f4").tobytes()
        elif dtype_tag == "I64":
            raw = np.ascontiguousarray(arr, dtype="<i8").tobytes()
        else:
            raw = np.ascontiguousarray(arr, dtype="<u2").tobytes()
        header[name] = {
            "dtype": dtype_tag,
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        offset += len(raw)
        chunks.append(raw)
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with (out_dir / "model.safetensors").open("wb") as handle:
        handle.write(struct.pack("<Q", len(header_bytes)))
        handle.write(header_bytes)
        for chunk in chunks:
            handle.write(chunk)


def build_synthetic_qwen3_moe_checkpoint(
    out_dir: Path, *, tokenizer_base: str, tokenizer_path: str | None
) -> Path:
    _copy_tokenizer_files(out_dir, tokenizer_base, tokenizer_path)
    vocab_size = 151936
    hidden_size = 512
    num_layers = 4
    num_heads = 8
    num_kv_heads = 4
    head_dim = 64
    num_experts = 8
    top_k = 2
    moe_inter = 256

    cfg = {
        "architectures": ["Qwen3MoeForCausalLM"],
        "model_type": "qwen3_moe",
        "vocab_size": vocab_size,
        "hidden_size": hidden_size,
        "intermediate_size": 1024,
        "moe_intermediate_size": moe_inter,
        "num_hidden_layers": num_layers,
        "num_attention_heads": num_heads,
        "num_key_value_heads": num_kv_heads,
        "head_dim": head_dim,
        "num_experts": num_experts,
        "num_experts_per_tok": top_k,
        "decoder_sparse_step": 1,
        "mlp_only_layers": [],
        "norm_topk_prob": True,
        "hidden_act": "silu",
        "max_position_embeddings": 4096,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1000000.0,
        "tie_word_embeddings": False,
        "attention_bias": False,
        "attention_dropout": 0.0,
        "use_sliding_window": False,
        "sliding_window": None,
        "torch_dtype": "bfloat16",
        "bos_token_id": 151643,
        "eos_token_id": 151645,
    }
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    rng = np.random.default_rng(2026)

    def bf16_rand(shape: tuple[int, ...], scale: float = 0.02) -> tuple[str, np.ndarray]:
        arr = (rng.standard_normal(shape, dtype=np.float32) * np.float32(scale)).astype(np.float32)
        return "BF16", (arr.view(np.uint32) >> 16).astype(np.uint16)

    def bf16_ones(shape: tuple[int, ...]) -> tuple[str, np.ndarray]:
        return "BF16", np.full(shape, 0x3F80, dtype=np.uint16)

    tensors: dict[str, tuple[str, np.ndarray]] = {
        "model.embed_tokens.weight": bf16_rand((vocab_size, hidden_size)),
        "model.norm.weight": bf16_ones((hidden_size,)),
        "lm_head.weight": bf16_rand((vocab_size, hidden_size)),
    }
    for i in range(num_layers):
        p = f"model.layers.{i}"
        tensors[f"{p}.input_layernorm.weight"] = bf16_ones((hidden_size,))
        tensors[f"{p}.post_attention_layernorm.weight"] = bf16_ones((hidden_size,))
        tensors[f"{p}.self_attn.q_proj.weight"] = bf16_rand((num_heads * head_dim, hidden_size))
        tensors[f"{p}.self_attn.k_proj.weight"] = bf16_rand((num_kv_heads * head_dim, hidden_size))
        tensors[f"{p}.self_attn.v_proj.weight"] = bf16_rand((num_kv_heads * head_dim, hidden_size))
        tensors[f"{p}.self_attn.o_proj.weight"] = bf16_rand((hidden_size, num_heads * head_dim))
        tensors[f"{p}.self_attn.q_norm.weight"] = bf16_ones((head_dim,))
        tensors[f"{p}.self_attn.k_norm.weight"] = bf16_ones((head_dim,))
        tensors[f"{p}.mlp.gate.weight"] = bf16_rand((num_experts, hidden_size), scale=0.1)
        for e in range(num_experts):
            tensors[f"{p}.mlp.experts.{e}.gate_proj.weight"] = bf16_rand((moe_inter, hidden_size))
            tensors[f"{p}.mlp.experts.{e}.up_proj.weight"] = bf16_rand((moe_inter, hidden_size))
            tensors[f"{p}.mlp.experts.{e}.down_proj.weight"] = bf16_rand((hidden_size, moe_inter))

    _write_safetensors(out_dir, tensors)
    return out_dir


def build_synthetic_qwen3_5_moe_checkpoint(
    out_dir: Path, *, tokenizer_base: str, tokenizer_path: str | None
) -> Path:
    _copy_tokenizer_files(out_dir, tokenizer_base, tokenizer_path)
    vocab_size = 151936
    hidden_size = 512
    num_layers = 4
    num_heads = 4
    num_kv_heads = 2
    head_dim = 128
    lin_k_heads = 4
    lin_v_heads = 8
    lin_k_dim = 64
    lin_v_dim = 64
    conv_k = 4
    conv_dim = 2 * lin_k_heads * lin_k_dim + lin_v_heads * lin_v_dim
    num_experts = 8
    top_k = 2
    moe_inter = 256
    shared_inter = 256

    cfg = {
        "architectures": ["Qwen3_5MoeForCausalLM"],
        "model_type": "qwen3_5_moe_text",
        "vocab_size": vocab_size,
        "hidden_size": hidden_size,
        "num_hidden_layers": num_layers,
        "num_attention_heads": num_heads,
        "num_key_value_heads": num_kv_heads,
        "head_dim": head_dim,
        "layer_types": ["linear_attention", "full_attention", "linear_attention", "full_attention"],
        "full_attention_interval": 2,
        "linear_conv_kernel_dim": conv_k,
        "linear_key_head_dim": lin_k_dim,
        "linear_value_head_dim": lin_v_dim,
        "linear_num_key_heads": lin_k_heads,
        "linear_num_value_heads": lin_v_heads,
        "moe_intermediate_size": moe_inter,
        "shared_expert_intermediate_size": shared_inter,
        "num_experts": num_experts,
        "num_experts_per_tok": top_k,
        "hidden_act": "silu",
        "max_position_embeddings": 4096,
        "rms_norm_eps": 1e-6,
        "partial_rotary_factor": 0.25,
        "rope_parameters": {
            "rope_type": "default",
            "rope_theta": 10000000.0,
            "partial_rotary_factor": 0.25,
            "mrope_interleaved": True,
            "mrope_section": [6, 5, 5],
        },
        "tie_word_embeddings": False,
        "attention_bias": False,
        "attention_dropout": 0.0,
        "dtype": "bfloat16",
        "torch_dtype": "bfloat16",
        "bos_token_id": 151643,
        "eos_token_id": 151645,
    }
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    rng = np.random.default_rng(2035)

    def bf16_rand(shape: tuple[int, ...], scale: float = 0.04) -> tuple[str, np.ndarray]:
        arr = (rng.standard_normal(shape, dtype=np.float32) * np.float32(scale)).astype(np.float32)
        return "BF16", (arr.view(np.uint32) >> 16).astype(np.uint16)

    def f32_uniform(shape: tuple[int, ...], lo: float, hi: float) -> tuple[str, np.ndarray]:
        return "F32", rng.uniform(lo, hi, size=shape).astype(np.float32)

    tensors: dict[str, tuple[str, np.ndarray]] = {
        "model.embed_tokens.weight": bf16_rand((vocab_size, hidden_size)),
        "model.norm.weight": bf16_rand((hidden_size,), scale=0.1),
        "lm_head.weight": bf16_rand((vocab_size, hidden_size)),
    }
    for i in range(num_layers):
        p = f"model.layers.{i}"
        tensors[f"{p}.input_layernorm.weight"] = bf16_rand((hidden_size,), scale=0.1)
        tensors[f"{p}.post_attention_layernorm.weight"] = bf16_rand((hidden_size,), scale=0.1)
        if i % 2 == 0:
            tensors[f"{p}.linear_attn.A_log"] = f32_uniform((lin_v_heads,), -2.0, 0.5)
            tensors[f"{p}.linear_attn.dt_bias"] = bf16_rand((lin_v_heads,), scale=0.25)
            tensors[f"{p}.linear_attn.conv1d.weight"] = bf16_rand((conv_dim, 1, conv_k), scale=0.1)
            tensors[f"{p}.linear_attn.in_proj_qkv.weight"] = bf16_rand((conv_dim, hidden_size))
            tensors[f"{p}.linear_attn.in_proj_z.weight"] = bf16_rand(
                (lin_v_heads * lin_v_dim, hidden_size)
            )
            tensors[f"{p}.linear_attn.in_proj_b.weight"] = bf16_rand((lin_v_heads, hidden_size))
            tensors[f"{p}.linear_attn.in_proj_a.weight"] = bf16_rand((lin_v_heads, hidden_size))
            tensors[f"{p}.linear_attn.norm.weight"] = bf16_rand((lin_v_dim,), scale=0.1)
            tensors[f"{p}.linear_attn.out_proj.weight"] = bf16_rand(
                (hidden_size, lin_v_heads * lin_v_dim)
            )
        else:
            tensors[f"{p}.self_attn.q_proj.weight"] = bf16_rand(
                (2 * num_heads * head_dim, hidden_size)
            )
            tensors[f"{p}.self_attn.k_proj.weight"] = bf16_rand(
                (num_kv_heads * head_dim, hidden_size)
            )
            tensors[f"{p}.self_attn.v_proj.weight"] = bf16_rand(
                (num_kv_heads * head_dim, hidden_size)
            )
            tensors[f"{p}.self_attn.o_proj.weight"] = bf16_rand((hidden_size, num_heads * head_dim))
            tensors[f"{p}.self_attn.q_norm.weight"] = bf16_rand((head_dim,), scale=0.1)
            tensors[f"{p}.self_attn.k_norm.weight"] = bf16_rand((head_dim,), scale=0.1)
        tensors[f"{p}.mlp.gate.weight"] = bf16_rand((num_experts, hidden_size), scale=0.1)
        tensors[f"{p}.mlp.experts.gate_up_proj"] = bf16_rand(
            (num_experts, 2 * moe_inter, hidden_size)
        )
        tensors[f"{p}.mlp.experts.down_proj"] = bf16_rand((num_experts, hidden_size, moe_inter))
        tensors[f"{p}.mlp.shared_expert.gate_proj.weight"] = bf16_rand((shared_inter, hidden_size))
        tensors[f"{p}.mlp.shared_expert.up_proj.weight"] = bf16_rand((shared_inter, hidden_size))
        tensors[f"{p}.mlp.shared_expert.down_proj.weight"] = bf16_rand((hidden_size, shared_inter))
        tensors[f"{p}.mlp.shared_expert_gate.weight"] = bf16_rand((1, hidden_size), scale=0.1)

    _write_safetensors(out_dir, tensors)
    return out_dir


def build_synthetic_qwen4_checkpoint(
    out_dir: Path, *, tokenizer_base: str, tokenizer_path: str | None
) -> Path:
    _copy_tokenizer_files(out_dir, tokenizer_base, tokenizer_path)
    vocab_size = 151936
    hidden_size = 512
    hc_count = 4
    hc_dim = hc_count * hidden_size
    hc_lowrank = 64
    num_layers = 4
    num_heads = 4
    num_kv_heads = 2
    head_dim = 128
    idx_heads = 4
    idx_kv_heads = 1
    idx_dim = 64
    lin_k_heads = 4
    lin_v_heads = 8
    lin_k_dim = 64
    lin_v_dim = 64
    conv_k = 4
    conv_dim = 2 * lin_k_heads * lin_k_dim + lin_v_heads * lin_v_dim
    num_experts = 8
    top_k = 2
    moe_inter = 256
    shared_inter = 256
    ple_embed_dim = 256

    cfg = {
        "architectures": ["Qwen4ExpForConditionalGeneration"],
        "dtype": "bfloat16",
        "torch_dtype": "bfloat16",
        "image_token_id": 248056,
        "video_token_id": 248057,
        "vision_start_token_id": 248053,
        "vision_end_token_id": 248054,
        "model_type": "qwen4_exp",
        "tie_word_embeddings": False,
        "text_config": {
            "attention_bias": False,
            "attention_dropout": 0.0,
            "bos_token_id": 151643,
            "dtype": "bfloat16",
            "torch_dtype": "bfloat16",
            "eos_token_id": 151645,
            "full_attention_interval": 2,
            "hc_count": hc_count,
            "hc_lowrank": hc_lowrank,
            "head_dim": head_dim,
            "heads_per_ngram": 4,
            "hidden_act": "silu",
            "hidden_size": hidden_size,
            "indexer_budget": 2048,
            "indexer_compress_ratio": 4,
            "indexer_head_dim": idx_dim,
            "indexer_kv_heads": idx_kv_heads,
            "indexer_n_heads": idx_heads,
            "initializer_range": 0.02,
            "layer_types": [
                "linear_attention",
                "indexed_attention",
                "linear_attention",
                "indexed_attention",
            ],
            "linear_conv_kernel_dim": conv_k,
            "linear_key_head_dim": lin_k_dim,
            "linear_num_key_heads": lin_k_heads,
            "linear_num_value_heads": lin_v_heads,
            "linear_value_head_dim": lin_v_dim,
            "make_ngram_vocab_size_divisible_by": 128,
            "max_position_embeddings": 8192,
            "model_type": "qwen4_exp_text",
            "moe_intermediate_size": moe_inter,
            "ngram_size": 3,
            "ngram_vocab_size_base": 1024,
            "norm_topk_prob": True,
            "num_attention_heads": num_heads,
            "num_experts": num_experts,
            "num_experts_per_tok": top_k,
            "num_hidden_layers": num_layers,
            "num_key_value_heads": num_kv_heads,
            "number_of_conv_states": 3,
            "output_gate_type": "sigmoid",
            "output_router_logits": False,
            "pad_token_id": None,
            "partial_rotary_factor": 0.25,
            "ple_conv_kernel_size": 4,
            "ple_embed_dim": ple_embed_dim,
            "ple_layer_ids": [3],
            "rms_norm_eps": 1e-6,
            "rope_parameters": {
                "mrope_interleaved": True,
                "mrope_section": [6, 5, 5],
                "partial_rotary_factor": 0.25,
                "rope_theta": 10000000.0,
                "rope_type": "default",
            },
            "router_aux_loss_coef": 0.001,
            "seed": 1234,
            "shared_expert_intermediate_size": shared_inter,
            "split_ngram_parts": 2,
            "tie_word_embeddings": False,
            "use_cache": True,
            "vocab_size": vocab_size,
        },
        "vision_config": {
            "depth": 1,
            "hidden_act": "gelu_pytorch_tanh",
            "hidden_size": 128,
            "in_channels": 3,
            "initializer_range": 0.02,
            "intermediate_size": 256,
            "model_type": "qwen4_exp_vision",
            "num_heads": 4,
            "num_position_embeddings": 64,
            "out_hidden_size": hidden_size,
            "patch_size": 16,
            "rope_parameters": {"rope_theta": 10000.0, "rope_type": "axial"},
            "spatial_merge_size": 2,
            "temporal_patch_size": 2,
        },
    }
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    (out_dir / "preprocessor_config.json").write_text(
        json.dumps(
            {
                "do_convert_rgb": True,
                "do_normalize": True,
                "do_rescale": True,
                "do_resize": True,
                "image_mean": [0.48145466, 0.4578275, 0.40821073],
                "image_processor_type": "Qwen2VLImageProcessor",
                "image_std": [0.26862954, 0.26130258, 0.27577711],
                "merge_size": 2,
                "patch_size": 14,
                "resample": 3,
                "rescale_factor": 0.00392156862745098,
                "size": {"longest_edge": 1003520, "shortest_edge": 3136},
                "temporal_patch_size": 2,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (out_dir / "video_preprocessor_config.json").write_text(
        json.dumps(
            {
                "do_convert_rgb": True,
                "do_normalize": True,
                "do_rescale": True,
                "do_resize": True,
                "do_sample_frames": True,
                "fps": 2,
                "image_mean": [0.5, 0.5, 0.5],
                "image_std": [0.5, 0.5, 0.5],
                "max_frames": 768,
                "max_video_tokens": 768,
                "merge_size": 2,
                "min_frames": 4,
                "patch_size": 16,
                "resample": 3,
                "rescale_factor": 0.00392156862745098,
                "return_metadata": False,
                "size": {"longest_edge": 786432, "shortest_edge": 131072},
                "temporal_patch_size": 2,
                "video_processor_type": "Qwen3VLVideoProcessor",
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    rng = np.random.default_rng(2040)

    def bf16_rand(shape: tuple[int, ...], scale: float = 0.04) -> tuple[str, np.ndarray]:
        arr = (rng.standard_normal(shape, dtype=np.float32) * np.float32(scale)).astype(np.float32)
        return "BF16", (arr.view(np.uint32) >> 16).astype(np.uint16)

    def f32_uniform(shape: tuple[int, ...], lo: float, hi: float) -> tuple[str, np.ndarray]:
        return "F32", rng.uniform(lo, hi, size=shape).astype(np.float32)

    def i64_vals(vals: Sequence[int]) -> tuple[str, np.ndarray]:
        return "I64", np.array(vals, dtype=np.int64)

    tensors: dict[str, tuple[str, np.ndarray]] = {
        "lm_head.weight": bf16_rand((vocab_size, hidden_size)),
        "model.language_model.embed_tokens.weight": bf16_rand((vocab_size, hidden_size)),
        "model.language_model.hyper_connection_mixer.hc_norm.weight": bf16_rand(
            (hc_dim,), scale=0.1
        ),
        "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight": bf16_rand(
            (hc_lowrank, hc_dim)
        ),
        "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight": bf16_rand(
            (hc_dim, hc_lowrank)
        ),
        "model.visual.blocks.0.attn.proj.bias": bf16_rand((128,)),
        "model.visual.blocks.0.attn.proj.weight": bf16_rand((128, 128)),
        "model.visual.blocks.0.attn.qkv.bias": bf16_rand((384,)),
        "model.visual.blocks.0.attn.qkv.weight": bf16_rand((384, 128)),
        "model.visual.blocks.0.mlp.linear_fc1.bias": bf16_rand((256,)),
        "model.visual.blocks.0.mlp.linear_fc1.weight": bf16_rand((256, 128)),
        "model.visual.blocks.0.mlp.linear_fc2.bias": bf16_rand((128,)),
        "model.visual.blocks.0.mlp.linear_fc2.weight": bf16_rand((128, 256)),
        "model.visual.blocks.0.norm1.bias": bf16_rand((128,), scale=0.1),
        "model.visual.blocks.0.norm1.weight": bf16_rand((128,), scale=0.1),
        "model.visual.blocks.0.norm2.bias": bf16_rand((128,), scale=0.1),
        "model.visual.blocks.0.norm2.weight": bf16_rand((128,), scale=0.1),
        "model.visual.merger.linear_fc1.bias": bf16_rand((512,)),
        "model.visual.merger.linear_fc1.weight": bf16_rand((512, 512)),
        "model.visual.merger.linear_fc2.bias": bf16_rand((512,)),
        "model.visual.merger.linear_fc2.weight": bf16_rand((512, 512)),
        "model.visual.merger.norm.bias": bf16_rand((128,), scale=0.1),
        "model.visual.merger.norm.weight": bf16_rand((128,), scale=0.1),
        "model.visual.patch_embed.proj.bias": bf16_rand((128,)),
        "model.visual.patch_embed.proj.weight": bf16_rand((128, 3, 2, 16, 16)),
        "model.visual.pos_embed.weight": bf16_rand((64, 128)),
    }

    for i in range(num_layers):
        p = f"model.language_model.layers.{i}"
        for hc_name in ("attn_hyper_connection", "mlp_hyper_connection"):
            tensors[f"{p}.{hc_name}.hc_norm.weight"] = bf16_rand((hc_dim,), scale=0.1)
            tensors[f"{p}.{hc_name}.input_mix_weight_down.weight"] = bf16_rand((hc_lowrank, hc_dim))
            tensors[f"{p}.{hc_name}.input_mix_weight_up.weight"] = bf16_rand((hc_dim, hc_lowrank))
            tensors[f"{p}.{hc_name}.block_inject_weight.weight"] = bf16_rand((hc_count, hc_dim))

        if i % 2 == 0:
            tensors[f"{p}.linear_attn.A_log"] = f32_uniform((lin_v_heads,), -2.0, 0.5)
            tensors[f"{p}.linear_attn.dt_bias"] = bf16_rand((lin_v_heads,), scale=0.25)
            tensors[f"{p}.linear_attn.conv1d.weight"] = bf16_rand((conv_dim, 1, conv_k), scale=0.1)
            tensors[f"{p}.linear_attn.in_proj_qkv.weight"] = bf16_rand((conv_dim, hidden_size))
            tensors[f"{p}.linear_attn.in_proj_z.weight"] = bf16_rand(
                (lin_v_heads * lin_v_dim, hidden_size)
            )
            tensors[f"{p}.linear_attn.in_proj_b.weight"] = bf16_rand((lin_v_heads, hidden_size))
            tensors[f"{p}.linear_attn.in_proj_a.weight"] = bf16_rand((lin_v_heads, hidden_size))
            tensors[f"{p}.linear_attn.norm.weight"] = bf16_rand((lin_v_dim,), scale=0.1)
            tensors[f"{p}.linear_attn.out_proj.weight"] = bf16_rand(
                (hidden_size, lin_v_heads * lin_v_dim)
            )
        else:
            tensors[f"{p}.self_attn.q_proj.weight"] = bf16_rand(
                (2 * num_heads * head_dim, hidden_size)
            )
            tensors[f"{p}.self_attn.k_proj.weight"] = bf16_rand(
                (num_kv_heads * head_dim, hidden_size)
            )
            tensors[f"{p}.self_attn.v_proj.weight"] = bf16_rand(
                (num_kv_heads * head_dim, hidden_size)
            )
            tensors[f"{p}.self_attn.o_proj.weight"] = bf16_rand((hidden_size, num_heads * head_dim))
            tensors[f"{p}.self_attn.q_norm.weight"] = bf16_rand((head_dim,), scale=0.1)
            tensors[f"{p}.self_attn.k_norm.weight"] = bf16_rand((head_dim,), scale=0.1)
            tensors[f"{p}.self_attn.indexer.index_qk_proj.weight"] = bf16_rand(
                ((idx_heads + idx_kv_heads) * idx_dim, hidden_size)
            )
            tensors[f"{p}.self_attn.indexer.q_layernorm.weight"] = bf16_rand((idx_dim,), scale=0.1)
            tensors[f"{p}.self_attn.indexer.k_layernorm.weight"] = bf16_rand((idx_dim,), scale=0.1)

        if i == 2:
            tensors[f"{p}.ple.conv1d.weight"] = bf16_rand((hc_dim, 1, 4), scale=0.1)
            tensors[f"{p}.ple.key_proj.weight"] = bf16_rand((hc_dim, ple_embed_dim))
            tensors[f"{p}.ple.value_proj.weight"] = bf16_rand((hidden_size, ple_embed_dim))
            tensors[f"{p}.ple.norm_conv.weight"] = bf16_rand((hc_dim,), scale=0.1)
            tensors[f"{p}.ple.norm_key.weight"] = bf16_rand((hc_dim,), scale=0.1)
            tensors[f"{p}.ple.norm_query.weight"] = bf16_rand((hc_dim,), scale=0.1)
            tensors[f"{p}.ple.ple_embedding.layer_multipliers"] = i64_vals(
                [15411308609579, 2523213358983, 11275943025685]
            )
            tensors[f"{p}.ple.ple_embedding.ngram_heads_offsets"] = i64_vals(
                [0, 1031, 2064, 3103, 4152, 5203, 6264, 7327]
            )
            tensors[f"{p}.ple.ple_embedding.ngram_heads_vocab_sizes"] = i64_vals(
                [1031, 1033, 1039, 1049, 1051, 1061, 1063, 1069]
            )
            tensors[f"{p}.ple.ple_embedding.ngram_embedding.shard_0.weight"] = bf16_rand((4224, 32))
            tensors[f"{p}.ple.ple_embedding.ngram_embedding.shard_1.weight"] = bf16_rand((4224, 32))

        tensors[f"{p}.mlp.gate.weight"] = bf16_rand((num_experts, hidden_size), scale=0.1)
        for e in range(num_experts):
            tensors[f"{p}.mlp.experts.{e}.gate_proj.weight"] = bf16_rand((moe_inter, hidden_size))
            tensors[f"{p}.mlp.experts.{e}.up_proj.weight"] = bf16_rand((moe_inter, hidden_size))
            tensors[f"{p}.mlp.experts.{e}.down_proj.weight"] = bf16_rand((hidden_size, moe_inter))
        tensors[f"{p}.mlp.shared_expert.gate_proj.weight"] = bf16_rand((shared_inter, hidden_size))
        tensors[f"{p}.mlp.shared_expert.up_proj.weight"] = bf16_rand((shared_inter, hidden_size))
        tensors[f"{p}.mlp.shared_expert.down_proj.weight"] = bf16_rand((hidden_size, shared_inter))
        tensors[f"{p}.mlp.shared_expert_gate.weight"] = bf16_rand((1, hidden_size), scale=0.1)

    _write_safetensors(out_dir, tensors)
    return out_dir
