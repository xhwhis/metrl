"""Pure-stdlib Hugging Face checkpoint inspection for GPU engines.

Computes a deterministic `Base` (`revision`, `arch`, `max_context_length`, and
`lora_modules`) directly from the on-disk `config.json` and `.safetensors`
shards so decoupled trainer (Megatron) and sampler (SGLang) workers always
advertise identical base metadata regardless of sharding or QKV fusion.
"""

import hashlib
import json
import struct
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from metrl._core import Base, BaseConfig, LoraModule

ATTN_MODULES: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj")
# GDN `linear_attn` projections supported by both Megatron-Bridge and SGLang 1.0
# LoRA (`in_proj_b` and `in_proj_a` have no LoRA support in SGLang 1.0).
LINEAR_ATTN_MODULES: tuple[str, ...] = ("in_proj_qkv", "in_proj_z", "out_proj")
MLP_MODULES: tuple[str, ...] = ("gate_proj", "up_proj", "down_proj")
MOE_EXPERT_MODULES: tuple[str, ...] = ("gate_up_proj", "down_proj")
UNEMBEDDING: str = "lm_head"

_ATTN_SET = frozenset(ATTN_MODULES)
_LINEAR_ATTN_SET = frozenset(LINEAR_ATTN_MODULES)
_MLP_SET = frozenset(MLP_MODULES)
_MOE_EXPERT_SET = frozenset(MOE_EXPERT_MODULES)
_DEFAULT_CONTEXT = 4096
_MAX_HEADER_BYTES = 128 << 20


@dataclass(frozen=True, slots=True)
class HFModelSpec:
    """Resolved Hugging Face base metadata shared by GPU trainer and sampler
    engines."""

    base: Base
    path: Path
    vocab_size: int
    hidden_size: int
    num_layers: int
    tie_word_embeddings: bool
    layer_prefix: str
    config: Mapping[str, object]
    text_config: Mapping[str, object]


def inspect_hf_base(
    config: BaseConfig,
    directory: Path,
    *,
    max_lora_rank: int,
    unembed_lora: bool = True,
) -> HFModelSpec:
    """Reads `config.json` and `.safetensors` headers/bytes under `directory`
    and returns a deterministic [`HFModelSpec`] for `config`."""
    if max_lora_rank <= 0:
        raise ValueError(f"max_lora_rank must be positive, got {max_lora_rank}")
    config_path = directory / "config.json"
    if not config_path.is_file():
        raise ValueError(f"{directory}: missing config.json")
    raw_config = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(raw_config, dict):
        raise ValueError(f"{config_path}: expected a JSON object")

    raw_text = raw_config.get("text_config")
    text_config: Mapping[str, object] = raw_text if isinstance(raw_text, dict) else raw_config

    arch = _require_str(raw_config, "model_type", config_path)
    vocab_size = _require_positive_int(text_config, "vocab_size", config_path)
    hidden_size = _require_positive_int(text_config, "hidden_size", config_path)
    num_layers = _require_positive_int(text_config, "num_hidden_layers", config_path)
    # Hugging Face `PretrainedConfig` defaults `tie_word_embeddings` to `True`;
    # VLMs put it at top level and may omit it from `text_config`.
    raw_tie = raw_config.get("tie_word_embeddings")
    if raw_tie is None:
        raw_tie = text_config.get("tie_word_embeddings")
    tie_word_embeddings = True if raw_tie is None else bool(raw_tie)
    expected_experts = _configured_num_experts(raw_config, text_config)
    raw_ctx = text_config.get("max_position_embeddings")
    max_context_length = (
        raw_ctx
        if isinstance(raw_ctx, int) and not isinstance(raw_ctx, bool) and raw_ctx > 0
        else _DEFAULT_CONTEXT
    )
    if config.max_context_length is not None and config.max_context_length > max_context_length:
        raise ValueError(
            f"base {config.name!r} sets max_context_length {config.max_context_length}, "
            f"above the {max_context_length} the model supports"
        )

    shards = _discover_shards(directory)
    revision = _compute_revision(raw_config, directory, shards)
    shapes = _read_tensor_shapes(shards)
    lora_modules, layer_prefix = _discover_lora_modules(
        shapes,
        hidden_size=hidden_size,
        tie_word_embeddings=tie_word_embeddings,
        unembed_lora=unembed_lora,
        expected_experts=expected_experts,
    )

    source = config.path or config.name
    tokenizer_id = config.name if Path(source).is_dir() else source
    base = Base(
        name=config.name,
        revision=revision,
        arch=arch,
        tokenizer_id=tokenizer_id,
        max_context_length=max_context_length,
        max_lora_rank=max_lora_rank,
        lora_modules=lora_modules,
    )
    return HFModelSpec(
        base=base,
        path=directory,
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        num_layers=num_layers,
        tie_word_embeddings=tie_word_embeddings,
        layer_prefix=layer_prefix,
        config=raw_config,
        text_config=text_config,
    )


def validate_kl0_base(spec: HFModelSpec) -> None:
    """Rejects Hugging Face base architectures and config flags unsupported by
    KL0 so Megatron and SGLang fail fast with identical rules."""
    name = spec.base.name
    raw_cfg = spec.config
    text_cfg = spec.text_config

    def pick(key: str) -> object:
        val = text_cfg.get(key)
        return raw_cfg.get(key) if val is None else val

    if bool(text_cfg.get("quantization_config")) or bool(raw_cfg.get("quantization_config")):
        raise ValueError(f"base {name!r}: kl0=true does not support quantized models")
    if bool(pick("qk_nope_head_dim")):
        raise ValueError(f"base {name!r}: kl0=true does not support MLA models")
    for cap_key in ("attn_logit_softcapping", "final_logit_softcapping"):
        cap = pick(cap_key)
        if isinstance(cap, (int, float)) and not isinstance(cap, bool) and cap != 0:
            raise ValueError(f"base {name!r}: kl0=true does not support {cap_key}")
    sliding_window = pick("sliding_window")
    use_sliding_window = pick("use_sliding_window")
    layer_types = pick("layer_types")
    has_sliding_layer = isinstance(layer_types, list) and any(
        isinstance(lt, str) and "sliding" in lt.lower() for lt in layer_types
    )
    if has_sliding_layer or (sliding_window is not None and use_sliding_window is not False):
        raise ValueError(
            f"base {name!r}: kl0=true does not support sliding-window attention models"
        )
    for act_key in ("hidden_act", "hidden_activation"):
        act = pick(act_key)
        if act is not None and (not isinstance(act, str) or act.lower() not in ("silu", "swish")):
            raise ValueError(
                f"base {name!r}: kl0=true requires SiLU activation, got {act_key}={act!r}"
            )
    is_moe = (
        any(mod.num_experts > 0 for mod in spec.base.lora_modules.values())
        or (_configured_num_experts(raw_cfg, text_cfg) or 0) > 0
    )
    if is_moe:
        if any(
            isinstance(val, int) and not isinstance(val, bool) and val > 1
            for key in ("n_group", "topk_group", "num_groups", "group_topk")
            for val in (pick(key),)
        ):
            raise ValueError(f"base {name!r}: kl0=true does not support grouped MoE routing")
        scoring_func = pick("scoring_func")
        if scoring_func is not None and (
            not isinstance(scoring_func, str) or scoring_func.lower() != "softmax"
        ):
            raise ValueError(
                f"base {name!r}: kl0=true requires softmax MoE scoring_func, got {scoring_func!r}"
            )
        if any(bool(pick(key)) for key in ("router_bias", "moe_router_bias", "use_expert_bias")):
            raise ValueError(f"base {name!r}: kl0=true does not support MoE router or expert bias")
    is_gdn = (
        any(".linear_attn." in mod_name for mod_name in spec.base.lora_modules)
        or (
            isinstance(layer_types, list)
            and any(isinstance(lt, str) and "linear" in lt.lower() for lt in layer_types)
        )
        or pick("linear_conv_kernel_dim") is not None
        or bool(pick("linear_conv_bias"))
        or pick("linear_num_key_heads") is not None
    )
    if is_gdn:
        conv_k = pick("linear_conv_kernel_dim")
        if isinstance(conv_k, int) and not isinstance(conv_k, bool) and conv_k != 4:
            raise ValueError(
                f"base {name!r}: kl0=true requires GDN linear_conv_kernel_dim=4, got {conv_k}"
            )
        if bool(pick("linear_conv_bias")):
            raise ValueError(f"base {name!r}: kl0=true does not support GDN conv bias")
    for idx_kv_key in ("indexer_kv_heads", "index_n_kv_heads"):
        idx_kv = pick(idx_kv_key)
        if isinstance(idx_kv, int) and not isinstance(idx_kv, bool) and idx_kv != 1:
            raise ValueError(f"base {name!r}: kl0=true requires QSA {idx_kv_key}=1, got {idx_kv}")


def index_safetensors_shards(directory: Path) -> dict[str, Path]:
    """Maps every safetensors tensor name under `directory` to its validated
    shard path, handling both indexed and unindexed checkpoint layouts."""
    indexed = _load_index_weight_map(directory)
    if indexed is not None:
        return indexed
    tensor_to_shard: dict[str, Path] = {}
    for shard in _discover_shards(directory):
        for name, entry in _read_shard_header(shard).items():
            if name == "__metadata__" or not isinstance(entry, dict):
                continue
            key = str(name)
            if key in tensor_to_shard:
                raise ValueError(f"{shard}: duplicate tensor {key!r}")
            tensor_to_shard[key] = shard
    return tensor_to_shard


def _load_index_weight_map(directory: Path) -> dict[str, Path] | None:
    index_path = directory / "model.safetensors.index.json"
    if not index_path.is_file():
        return None
    index = json.loads(index_path.read_text(encoding="utf-8"))
    weight_map = index.get("weight_map") if isinstance(index, dict) else None
    if not isinstance(weight_map, dict) or not weight_map:
        raise ValueError(f"{index_path}: missing weight_map")
    root_resolved = directory.resolve()
    validated: dict[str, Path] = {}
    for name in sorted({str(shard) for shard in weight_map.values()}):
        rel = Path(name)
        # Validate lexically and ensure parent directories stay inside
        # `directory`, without resolving the leaf symlink (HF Hub snapshot
        # directories symlink each shard to `../../blobs/<sha256>`).
        if not name or rel.is_absolute() or ".." in rel.parts:
            raise ValueError(f"{index_path}: invalid shard path {name!r}")
        shard = directory / rel
        if not shard.parent.resolve().is_relative_to(root_resolved):
            raise ValueError(f"{index_path}: shard parent escapes {directory}: {name!r}")
        if not shard.is_file():
            raise ValueError(f"{index_path}: shard {name!r} does not exist under {directory}")
        validated[name] = shard
    return {str(tensor): validated[str(shard)] for tensor, shard in weight_map.items()}


def _discover_shards(directory: Path) -> list[Path]:
    indexed = _load_index_weight_map(directory)
    if indexed is not None:
        return sorted(set(indexed.values()))
    single = directory / "model.safetensors"
    if single.is_file():
        return [single]
    shards = sorted(path for path in directory.glob("*.safetensors") if path.is_file())
    if not shards:
        raise ValueError(f"{directory}: no .safetensors files found")
    return shards


def _hash_shard(shard: Path) -> bytes:
    with shard.open("rb") as handle:
        return hashlib.file_digest(handle, lambda: hashlib.blake2b(digest_size=32)).digest()


def _compute_revision(raw_config: Mapping[str, object], directory: Path, shards: list[Path]) -> str:
    digest = hashlib.blake2b(
        json.dumps(raw_config, sort_keys=True, separators=(",", ":")).encode("utf-8"),
        digest_size=16,
    )
    if len(shards) == 1:
        shard_digests = [_hash_shard(shards[0])]
    else:
        workers = min(len(shards), 8)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            shard_digests = list(pool.map(_hash_shard, shards))
    for shard, shard_digest in zip(shards, shard_digests, strict=True):
        # Hash the logical relative shard path so HF Hub symlink caches and
        # local checkpoint copies compute identical revisions.
        digest.update(shard.relative_to(directory).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(shard_digest)
    return digest.hexdigest()


def _read_shard_header(shard: Path) -> dict[str, object]:
    with shard.open("rb") as handle:
        raw_len = handle.read(8)
        if len(raw_len) != 8:
            raise ValueError(f"{shard}: truncated safetensors header")
        (header_len,) = struct.unpack("<Q", raw_len)
        if header_len == 0 or header_len > _MAX_HEADER_BYTES:
            raise ValueError(f"{shard}: invalid safetensors header size {header_len}")
        header = json.loads(handle.read(header_len).decode("utf-8"))
    if not isinstance(header, dict):
        raise ValueError(f"{shard}: safetensors header is not a JSON object")
    return header


def _read_tensor_shapes(shards: list[Path]) -> dict[str, list[int]]:
    shapes: dict[str, list[int]] = {}
    for shard in shards:
        for name, entry in _read_shard_header(shard).items():
            if name == "__metadata__" or not isinstance(entry, dict):
                continue
            shape = entry.get("shape")
            if isinstance(shape, list) and all(
                isinstance(dim, int) and not isinstance(dim, bool) for dim in shape
            ):
                key = str(name)
                if key in shapes:
                    raise ValueError(f"{shard}: duplicate tensor {key!r}")
                shapes[key] = [int(dim) for dim in shape]
    return shapes


def _configured_num_experts(
    raw_config: Mapping[str, object], text_config: Mapping[str, object]
) -> int | None:
    for cfg_obj in (text_config, raw_config):
        for moe_key in ("num_experts", "num_local_experts", "n_routed_experts"):
            raw_experts = cfg_obj.get(moe_key)
            if (
                isinstance(raw_experts, int)
                and not isinstance(raw_experts, bool)
                and raw_experts > 1
            ):
                return raw_experts
    return None


def _discover_lora_modules(
    shapes: Mapping[str, list[int]],
    *,
    hidden_size: int,
    tie_word_embeddings: bool,
    unembed_lora: bool,
    expected_experts: int | None,
) -> tuple[dict[str, LoraModule], str]:
    modules: dict[str, LoraModule] = {}
    prefixes: set[str] = set()
    moe_layers: dict[str, set[str]] = {}
    unpacked_moe: dict[str, dict[int, dict[str, int]]] = {}
    for name in sorted(shapes):
        shape = shapes[name]
        if any(dim <= 0 for dim in shape):
            continue
        has_weight = name.endswith(".weight")
        module_path = name.removesuffix(".weight") if has_weight else name
        parsed = _parse_layer_subpath(module_path)
        if parsed is None:
            continue
        prefix, layer_key, rest = parsed
        module: LoraModule | None = None
        if len(rest) >= 3 and rest[0] == "mlp" and rest[1] == "experts":
            if rest[2].isdigit():
                if not rest[2].isascii() or (len(rest[2]) > 1 and rest[2].startswith("0")):
                    raise ValueError(f"invalid unpacked MoE expert id in tensor {name!r}")
                if len(rest) != 4 or rest[3] not in _MLP_SET or not has_weight:
                    raise ValueError(
                        f"unsupported unpacked MoE tensor {name!r}; "
                        "expected mlp.experts.<id>.{gate_proj,up_proj,down_proj}.weight"
                    )
                if len(shape) != 2:
                    raise ValueError(
                        f"unpacked MoE tensor {name!r} has shape {shape}, expected 2-D [out, in]"
                    )
                leaf = rest[3]
                if leaf == "down_proj":
                    if shape[0] != hidden_size:
                        raise ValueError(
                            f"unpacked MoE tensor {name!r} has shape {shape}, "
                            f"expected [hidden_size={hidden_size}, inter]"
                        )
                    inter = shape[1]
                else:
                    if shape[1] != hidden_size:
                        raise ValueError(
                            f"unpacked MoE tensor {name!r} has shape {shape}, "
                            f"expected [inter, hidden_size={hidden_size}]"
                        )
                    inter = shape[0]
                expert_id = int(rest[2])
                unpacked_moe.setdefault(layer_key, {}).setdefault(expert_id, {})[leaf] = inter
                prefixes.add(prefix)
            elif len(rest) == 3:
                leaf = rest[2]
                if leaf in ("gate_proj", "up_proj"):
                    raise ValueError(
                        f"unfused 3-D MoE tensor {name!r} is not supported; "
                        "only fused 3-D mlp.experts.{gate_up_proj,down_proj} are supported"
                    )
                if leaf in _MOE_EXPERT_SET:
                    if len(shape) != 3:
                        raise ValueError(
                            f"packed MoE tensor {name!r} has shape {shape}, "
                            "expected 3-D [E, out, in]"
                        )
                    if shape[0] < 2:
                        raise ValueError(
                            f"packed MoE tensor {name!r} has {shape[0]} experts, expected >= 2"
                        )
                    if expected_experts is not None and shape[0] != expected_experts:
                        raise ValueError(
                            f"packed MoE tensor {name!r} has {shape[0]} experts, "
                            f"expected {expected_experts}"
                        )
                    if leaf == "gate_up_proj" and shape[2] != hidden_size:
                        raise ValueError(
                            f"packed MoE tensor {name!r} has shape {shape}, "
                            f"expected [E, out, hidden_size={hidden_size}]"
                        )
                    if leaf == "down_proj" and shape[1] != hidden_size:
                        raise ValueError(
                            f"packed MoE tensor {name!r} has shape {shape}, "
                            f"expected [E, hidden_size={hidden_size}, in]"
                        )
                    module = LoraModule(shape[2], shape[1], "mlp", num_experts=shape[0])
                    moe_layers.setdefault(layer_key, set()).add(leaf)
        elif has_weight and len(shape) == 2:
            if len(rest) == 2:
                parent, leaf = rest
                if (parent == "self_attn" and leaf in _ATTN_SET) or (
                    parent == "linear_attn" and leaf in _LINEAR_ATTN_SET
                ):
                    module = LoraModule(shape[1], shape[0], "attn")
                elif parent == "mlp" and leaf in _MLP_SET:
                    module = LoraModule(shape[1], shape[0], "mlp")
            elif len(rest) == 3 and rest[0] == "mlp" and rest[2] in _MLP_SET:
                if rest[1] == "shared_expert":
                    module = LoraModule(shape[1], shape[0], "mlp")
                elif rest[1] == "shared_experts":
                    raise ValueError(
                        f"plural mlp.shared_experts tensor {name!r} is not supported; "
                        "only mlp.shared_expert.* is supported"
                    )
        if module is not None:
            if module_path in modules:
                raise ValueError(f"duplicate LoRA module {module_path!r} from tensor {name!r}")
            modules[module_path] = module
            prefixes.add(prefix)

    mixed_layers = sorted(moe_layers.keys() & unpacked_moe.keys())
    if mixed_layers:
        raise ValueError(
            f"MoE layer {mixed_layers[0]!r} mixes packed 3-D and unpacked per-expert tensors"
        )

    layer_experts: set[int] = set()
    for layer_key, seen in sorted(moe_layers.items()):
        missing = _MOE_EXPERT_SET - seen
        if missing:
            raise ValueError(
                f"MoE layer {layer_key!r} is missing packed expert tensor(s): "
                f"{', '.join(sorted(missing))}"
            )
        gate_up = modules[f"{layer_key}.mlp.experts.gate_up_proj"]
        down = modules[f"{layer_key}.mlp.experts.down_proj"]
        if gate_up.num_experts != down.num_experts:
            raise ValueError(
                f"MoE layer {layer_key!r} mixes expert counts: "
                f"gate_up_proj has {gate_up.num_experts}, down_proj has {down.num_experts}"
            )
        if gate_up.output_dims != 2 * down.input_dims:
            raise ValueError(
                f"MoE layer {layer_key!r} has mismatched expert intermediate dims: "
                f"gate_up_proj output_dims={gate_up.output_dims}, "
                f"down_proj 2*input_dims={2 * down.input_dims}"
            )
        layer_experts.add(gate_up.num_experts)

    for layer_key, experts_by_id in sorted(unpacked_moe.items()):
        num_experts = len(experts_by_id)
        sorted_ids = sorted(experts_by_id)
        if sorted_ids != list(range(num_experts)):
            raise ValueError(
                f"unpacked MoE layer {layer_key!r} has non-contiguous expert IDs: "
                f"{sorted_ids}, expected 0..{num_experts - 1}"
            )
        if num_experts < 2:
            raise ValueError(
                f"unpacked MoE layer {layer_key!r} has {num_experts} experts, expected >= 2"
            )
        if expected_experts is not None and num_experts != expected_experts:
            raise ValueError(
                f"unpacked MoE layer {layer_key!r} has {num_experts} experts, "
                f"expected {expected_experts}"
            )
        inters: set[int] = set()
        for expert_id in sorted_ids:
            projs = experts_by_id[expert_id]
            missing = _MLP_SET - projs.keys()
            if missing:
                raise ValueError(
                    f"unpacked MoE layer {layer_key!r} expert {expert_id} is missing "
                    f"projection(s): {', '.join(sorted(missing))}"
                )
            inters.update(projs.values())
        if len(inters) != 1:
            raise ValueError(
                f"unpacked MoE layer {layer_key!r} has mismatched expert intermediate dims: "
                f"{sorted(inters)}"
            )
        inter = next(iter(inters))
        modules[f"{layer_key}.mlp.experts.gate_up_proj"] = LoraModule(
            hidden_size, 2 * inter, "mlp", num_experts=num_experts
        )
        modules[f"{layer_key}.mlp.experts.down_proj"] = LoraModule(
            inter, hidden_size, "mlp", num_experts=num_experts
        )
        layer_experts.add(num_experts)

    if len(layer_experts) > 1:
        raise ValueError(
            f"checkpoint mixes MoE expert counts across layers: {sorted(layer_experts)}"
        )

    if expected_experts is not None and not moe_layers and not unpacked_moe:
        raise ValueError(
            f"checkpoint configures {expected_experts} experts but has no supported "
            "mlp.experts tensors"
        )
    if len(prefixes) > 1:
        raise ValueError(f"checkpoint mixes multiple language layer prefixes: {sorted(prefixes)}")
    layer_prefix = next(iter(prefixes), "model.layers")

    if unembed_lora:
        head_shape = shapes.get(f"{UNEMBEDDING}.weight")
        if head_shape is None and tie_word_embeddings:
            head_shape = shapes.get("model.embed_tokens.weight") or shapes.get(
                "model.language_model.embed_tokens.weight"
            )
        if head_shape is None or len(head_shape) != 2 or head_shape[0] <= 0 or head_shape[1] <= 0:
            raise ValueError("cannot locate lm_head or tied embed_tokens weight for unembed LoRA")
        modules[UNEMBEDDING] = LoraModule(head_shape[1], head_shape[0], "unembed")

    if not modules:
        raise ValueError("checkpoint has no supported LoRA target modules")
    return modules, layer_prefix


def _parse_layer_subpath(module_path: str) -> tuple[str, str, tuple[str, ...]] | None:
    parts = module_path.split(".")
    if len(parts) >= 5 and parts[0] == "model" and parts[1] == "layers" and parts[2].isdigit():
        return "model.layers", f"model.layers.{parts[2]}", tuple(parts[3:])
    if (
        len(parts) >= 6
        and parts[0] == "model"
        and parts[1] == "language_model"
        and parts[2] == "layers"
        and parts[3].isdigit()
    ):
        return (
            "model.language_model.layers",
            f"model.language_model.layers.{parts[3]}",
            tuple(parts[4:]),
        )
    return None


def _require_str(raw: Mapping[str, object], key: str, path: Path) -> str:
    value = raw.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(f"{path}: missing non-empty string {key!r}")
    return value


def _require_positive_int(raw: Mapping[str, object], key: str, path: Path) -> int:
    value = raw.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{path}: missing positive integer {key!r}")
    return value
