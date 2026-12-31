"""SGLang 1.0 sampler engine entrypoint (`metrl.engines.sglang.load`)."""

import atexit
import contextlib
import json
import os
import sys
from collections.abc import Generator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import torch
from huggingface_hub import snapshot_download
from metrl.engines.sglang.adapter import SglangAdapterCache, SglangLoraBackend
from metrl.engines.sglang.cuda import ensure_cuda_toolchain
from metrl.engines.sglang.sampler import LoadedBase, RoutingConfig, SglangSampler
from metrl.worker import (
    ATTN_MODULES,
    MLP_MODULES,
    MOE_EXPERT_MODULES,
    UNEMBEDDING,
    AdamParams,
    AdapterWeights,
    BaseConfig,
    ComputeThread,
    Context,
    Datum,
    Engine,
    ForwardBackwardOutput,
    LoraLayers,
    TrainingState,
    inspect_hf_base,
    validate_kl0_base,
)

_ALLOWED_SETTINGS = frozenset(
    {
        "attention_backend",
        "cuda_home",
        "disable_cuda_graph",
        "dp_size",
        "dtype",
        "enable_lora_overlap_loading",
        "kl0",
        "lora_backend",
        "max_device_loras",
        "max_lora_rank",
        "mem_fraction_static",
        "moe_runner_backend",
        "routing_replay",
        "sampling_backend",
        "tp_size",
        "trust_remote_code",
        "unembed_lora",
    }
)

_QWEN4_ARCHS = frozenset({"qwen4_moe", "qwen4_moe_text", "qwen4_exp", "qwen4_exp_text", "qwen4"})
_EXTERNAL_MODELS_PKG = "metrl.engines.sglang.models"
_KL0_HOOKS_PKG = "metrl.engines.sglang.kl0"

_DTYPES: dict[str, torch.dtype] = {
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
    "float16": torch.float16,
    "fp16": torch.float16,
}


@dataclass(frozen=True, slots=True)
class _Settings:
    max_lora_rank: int
    unembed_lora: bool
    tp_size: int
    dp_size: int
    max_device_loras: int
    mem_fraction_static: float | None
    lora_backend: str
    moe_runner_backend: str | None
    attention_backend: str | None
    sampling_backend: str | None
    routing_replay: bool
    enable_lora_overlap_loading: bool
    disable_cuda_graph: bool
    trust_remote_code: bool
    dtype_name: str
    dtype: torch.dtype
    cuda_home: str | None
    kl0: bool


async def load(
    settings: Mapping[str, object],
    bases: Sequence[BaseConfig],
    compute: ComputeThread,
    cached_adapters: int,
) -> Engine:
    """Loads every configured sampler base into SGLang 1.0 with multi-LoRA
    enabled."""
    parsed = _parse_settings(settings)
    if not bases:
        raise ValueError("the sglang engine requires at least one base")
    for config in bases:
        if "trainer" in config.roles:
            raise ValueError(
                f"base {config.name!r} configures role 'trainer', which the sglang engine "
                "does not serve; run a separate trainer worker (such as megatron)"
            )
        if "sampler" not in config.roles:
            raise ValueError(f"base {config.name!r} must enable role 'sampler' for sglang")

    # Build SGLang engines on the main thread so its `TokenizerManager` binds
    # to the worker's asyncio loop and process signal handlers safely.
    loaded: dict[str, LoadedBase] = {}
    try:
        for config in bases:
            item = _load_base(config, parsed, compute, cached_adapters)
            loaded[item.spec.base.name] = item
    except BaseException:
        for item in reversed(list(loaded.values())):
            _shutdown_engine(item.engine)
        raise
    return Engine(
        bases=[item.spec.base for item in loaded.values()],
        trainer=_UnsupportedTrainer(),
        sampler=SglangSampler(loaded),
    )


def _load_base(
    config: BaseConfig,
    settings: _Settings,
    compute: ComputeThread,
    cached_adapters: int,
) -> LoadedBase:
    ensure_cuda_toolchain(settings.cuda_home)
    source = config.path or config.name
    directory = Path(source) if Path(source).is_dir() else Path(snapshot_download(source))
    spec = inspect_hf_base(
        config,
        directory,
        max_lora_rank=settings.max_lora_rank,
        unembed_lora=settings.unembed_lora,
    )
    if settings.kl0:
        validate_kl0_base(spec)

    import sglang

    targets = [*ATTN_MODULES, *MLP_MODULES]
    has_moe = any(mod.num_experts > 0 for mod in spec.base.lora_modules.values())
    if has_moe:
        for name in MOE_EXPERT_MODULES:
            if name not in targets:
                targets.append(name)
    has_linear_attn = any(".linear_attn." in name for name in spec.base.lora_modules)
    if has_linear_attn:
        # SGLang 1.0 expects `in_proj_qkvz` (fused q/k/v/z) and `out_proj` for
        # hybrid Gated DeltaNet layers.
        targets.extend(("in_proj_qkvz", "out_proj"))
    if settings.unembed_lora:
        targets.append(UNEMBEDDING)
    # Leave `max_host_loras` unset (unbounded host tier in SGLang) so
    # `SglangAdapterCache` owns eviction exclusively and SGLang never silently
    # evicts an in-memory `"__tensor__"` adapter.
    kwargs: dict[str, object] = {
        "model_path": str(directory),
        "dtype": settings.dtype_name,
        "tp_size": settings.tp_size,
        "dp_size": settings.dp_size,
        "enable_lora": True,
        "max_lora_rank": settings.max_lora_rank,
        "lora_target_modules": targets,
        "max_device_loras": settings.max_device_loras,
        "lora_backend": settings.lora_backend,
        "enable_lora_overlap_loading": settings.enable_lora_overlap_loading,
        "disable_cuda_graph": settings.disable_cuda_graph,
        "trust_remote_code": settings.trust_remote_code,
        "sampling_defaults": "openai",
    }
    if has_moe:
        # Keep shared experts separate so LoRA attaches to `shared_expert.*`
        # and routed `experts.*` stays sized to `num_experts` (not +1).
        kwargs["disable_shared_experts_fusion"] = True
    moe_runner_backend = settings.moe_runner_backend
    if moe_runner_backend is None and has_moe and settings.lora_backend == "triton_v2":
        # SGLang 1.0.1 requires pairing `triton_v2` with a `lora_*` MoE runner.
        moe_runner_backend = "lora_triton"
    if (
        has_moe
        and settings.lora_backend == "triton_v2"
        and moe_runner_backend is not None
        and not moe_runner_backend.startswith("lora_")
    ):
        raise ValueError(
            f"sglang lora_backend='triton_v2' on MoE bases requires a 'lora_*' "
            f"moe_runner_backend, got {moe_runner_backend!r}"
        )
    if moe_runner_backend is not None:
        kwargs["moe_runner_backend"] = moe_runner_backend
    if config.max_context_length is not None:
        kwargs["context_length"] = config.max_context_length
    if settings.mem_fraction_static is not None:
        kwargs["mem_fraction_static"] = settings.mem_fraction_static
    if settings.kl0:
        kwargs["enable_deterministic_inference"] = True
        if has_linear_attn:
            kwargs["mamba_ssm_dtype"] = "float32"
        if spec.base.arch in _QWEN4_ARCHS:
            kwargs["kv_cache_dtype"] = "bfloat16"
            kwargs["qsa_indexer_dtype"] = "bfloat16"
    if settings.attention_backend is not None:
        kwargs["attention_backend"] = settings.attention_backend
    if settings.sampling_backend is not None:
        kwargs["sampling_backend"] = settings.sampling_backend

    routing_config: RoutingConfig | None = None
    if has_moe and settings.routing_replay:
        routing_config = _read_routing_config(directory)
        kwargs["enable_return_routed_experts"] = True

    if settings.kl0:
        kl0_env = {
            "SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_DEEPGEMM": "0",
            "SGLANG_ENABLE_DETERMINISTIC_FLASHINFER_BI_KERNELS": "0",
            "SGLANG_ENABLE_QWEN_MOE_FINALIZE_GATE_FUSION": "0",
            "SGLANG_EXTERNAL_MODEL_PACKAGE": _KL0_HOOKS_PKG,
        }
        if has_linear_attn:
            kl0_env["SGLANG_MAMBA_SSM_DTYPE"] = "float32"
            kl0_env["SGLANG_ENABLE_GDN_DECODE_FUSED_PROJ_CONV"] = "0"
        scoped_env: contextlib.AbstractContextManager[None] = _scoped_engine_env(
            kl0_env,
            register_model_pkg=_KL0_HOOKS_PKG,
        )
    elif spec.base.arch in _QWEN4_ARCHS:
        scoped_env = _scoped_engine_env(
            {"SGLANG_EXTERNAL_MODEL_PACKAGE": _EXTERNAL_MODELS_PKG},
            register_model_pkg=_EXTERNAL_MODELS_PKG,
        )
    else:
        scoped_env = contextlib.nullcontext()
    with scoped_env:
        engine = cast(SglangLoraBackend, sglang.Engine(**kwargs))
    atexit.register(_shutdown_engine, engine)
    adapters = SglangAdapterCache(engine, compute, cached_adapters, dtype=settings.dtype)
    return LoadedBase(
        spec=spec,
        engine=engine,
        adapters=adapters,
        dtype=settings.dtype,
        routing_replay=routing_config,
    )


def _read_routing_config(directory: Path) -> RoutingConfig:
    raw = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{directory}/config.json must be a JSON object")
    text = raw.get("text_config")
    cfg = text if isinstance(text, dict) else raw

    def pick_pos(*keys: str) -> int:
        for src in (cfg, raw):
            for key in keys:
                val = src.get(key)
                if isinstance(val, int) and not isinstance(val, bool) and val > 0:
                    return val
        raise ValueError(
            f"{directory}/config.json is missing positive integer metadata for {keys!r} "
            "required by routing_replay=true"
        )

    return RoutingConfig(
        num_layers=pick_pos("num_hidden_layers"),
        topk=pick_pos("num_experts_per_tok", "top_k"),
        num_experts=pick_pos("num_experts", "num_local_experts", "n_routed_experts"),
    )


@contextlib.contextmanager
def _scoped_engine_env(
    env_overrides: Mapping[str, str],
    *,
    register_model_pkg: str | None = None,
) -> Generator[None, None, None]:
    """Scopes process environment overrides and optional external model package
    registration around `sglang.Engine` startup so spawned scheduler subprocesses
    inherit them without leaking across other bases in the same worker."""
    if register_model_pkg is not None:
        previous_pkg = os.environ.get("SGLANG_EXTERNAL_MODEL_PACKAGE")
        if previous_pkg is not None and previous_pkg.strip() and previous_pkg != register_model_pkg:
            raise ValueError(
                f"SGLANG_EXTERNAL_MODEL_PACKAGE is already set to {previous_pkg!r}; "
                f"cannot register {register_model_pkg!r}"
            )
    previous = {key: os.environ.get(key) for key in env_overrides}
    os.environ.update(env_overrides)
    try:
        if register_model_pkg is not None and "sglang.srt.models.registry" in sys.modules:
            from sglang.srt.models.registry import ModelRegistry

            ModelRegistry.register(register_model_pkg, overwrite=True)
        yield
    finally:
        for key, old in previous.items():
            if old is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old


def _shutdown_engine(engine: SglangLoraBackend) -> None:
    with contextlib.suppress(Exception):
        engine.shutdown()


def _parse_settings(settings: Mapping[str, object]) -> _Settings:
    unknown = set(settings) - _ALLOWED_SETTINGS
    if unknown:
        raise ValueError(f"unknown sglang engine settings: {', '.join(sorted(unknown))}")
    dtype_raw = _opt_str(settings, "dtype") or "bfloat16"
    dtype = _DTYPES.get(dtype_raw.lower())
    if dtype is None:
        raise ValueError(f"sglang dtype must be one of {sorted(_DTYPES)}, got {dtype_raw!r}")
    dtype_name = "bfloat16" if dtype is torch.bfloat16 else "float16"
    tp_size = _pos_int(settings, "tp_size", 1)
    dp_size = _pos_int(settings, "dp_size", 1)
    if dp_size != 1:
        raise ValueError(
            f"sglang dynamic LoRA loading requires dp_size=1, got {dp_size}; "
            "scale out by running multiple sampler workers"
        )
    kl0 = _bool(settings, "kl0", False)
    routing_replay = _bool(settings, "routing_replay", False)
    raw_lora_backend = _opt_str(settings, "lora_backend")
    attention_backend = _opt_str(settings, "attention_backend")
    moe_runner_backend = _opt_str(settings, "moe_runner_backend")
    if kl0:
        if dtype is not torch.bfloat16:
            raise ValueError(f"sglang kl0=true requires dtype='bfloat16', got {dtype_raw!r}")
        if tp_size != 1:
            raise ValueError(f"sglang kl0=true requires tp_size=1, got {tp_size}")
        if routing_replay:
            raise ValueError(
                "sglang kl0=true guarantees bitwise-identical MoE routing without R3 "
                "overhead; set routing_replay=false"
            )
        if moe_runner_backend is not None:
            raise ValueError(
                "sglang kl0=true uses built-in batch-invariant MoE hooks and rejects "
                f"moe_runner_backend={moe_runner_backend!r}"
            )
        if attention_backend is not None and attention_backend != "fa4":
            raise ValueError(
                f"sglang kl0=true requires attention_backend='fa4', got {attention_backend!r}"
            )
        attention_backend = "fa4"
        if raw_lora_backend is not None and raw_lora_backend != "torch_native":
            raise ValueError(
                f"sglang kl0=true requires lora_backend='torch_native', got {raw_lora_backend!r}"
            )
        lora_backend = "torch_native"
    else:
        lora_backend = raw_lora_backend or "csgmv"
    if (
        moe_runner_backend is not None
        and moe_runner_backend.startswith("lora_")
        and lora_backend != "triton_v2"
    ):
        raise ValueError(
            f"sglang moe_runner_backend {moe_runner_backend!r} requires "
            f"lora_backend='triton_v2', got {lora_backend!r}"
        )
    enable_lora_overlap_loading = _bool(settings, "enable_lora_overlap_loading", False)
    if enable_lora_overlap_loading:
        raise ValueError(
            "sglang enable_lora_overlap_loading=true is unsupported because Metrl leaves "
            "max_host_loras unbounded so SglangAdapterCache owns adapter eviction"
        )
    return _Settings(
        max_lora_rank=_pos_int(settings, "max_lora_rank", 64),
        unembed_lora=_bool(settings, "unembed_lora", True),
        tp_size=tp_size,
        dp_size=dp_size,
        max_device_loras=_pos_int(settings, "max_device_loras", 8),
        mem_fraction_static=_opt_fraction(settings, "mem_fraction_static"),
        lora_backend=lora_backend,
        moe_runner_backend=moe_runner_backend,
        attention_backend=attention_backend,
        sampling_backend=_opt_str(settings, "sampling_backend"),
        routing_replay=routing_replay,
        enable_lora_overlap_loading=enable_lora_overlap_loading,
        disable_cuda_graph=_bool(settings, "disable_cuda_graph", False),
        trust_remote_code=_bool(settings, "trust_remote_code", False),
        dtype_name=dtype_name,
        dtype=dtype,
        cuda_home=_opt_str(settings, "cuda_home"),
        kl0=kl0,
    )


def _pos_int(settings: Mapping[str, object], key: str, default: int) -> int:
    if key not in settings:
        return default
    raw = settings[key]
    if isinstance(raw, bool):
        raise ValueError(f"sglang setting {key!r} must be a positive integer")
    try:
        value = int(raw) if isinstance(raw, (int, str)) else -1
    except ValueError as exc:
        raise ValueError(f"sglang setting {key!r} must be a positive integer") from exc
    if value <= 0:
        raise ValueError(f"sglang setting {key!r} must be positive, got {value}")
    return value


def _bool(settings: Mapping[str, object], key: str, default: bool) -> bool:
    if key not in settings:
        return default
    raw = settings[key]
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, str):
        lowered = raw.strip().lower()
        if lowered in ("true", "1", "yes"):
            return True
        if lowered in ("false", "0", "no"):
            return False
    raise ValueError(f"sglang setting {key!r} must be a boolean, got {raw!r}")


def _opt_str(settings: Mapping[str, object], key: str) -> str | None:
    if key not in settings or settings[key] is None:
        return None
    raw = settings[key]
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"sglang setting {key!r} must be a non-empty string")
    return raw.strip()


def _opt_fraction(settings: Mapping[str, object], key: str) -> float | None:
    if key not in settings or settings[key] is None:
        return None
    raw = settings[key]
    if isinstance(raw, bool):
        raise ValueError(f"sglang setting {key!r} must be in (0, 1]")
    try:
        value = float(raw) if isinstance(raw, (int, float, str)) else -1.0
    except ValueError as exc:
        raise ValueError(f"sglang setting {key!r} must be a float in (0, 1]") from exc
    if not (0.0 < value <= 1.0):
        raise ValueError(f"sglang setting {key!r} must be in (0, 1], got {value}")
    return value


class _UnsupportedTrainer:
    """Sampler-only stub satisfying `metrl.worker.Trainer`."""

    async def create_model(
        self,
        ctx: Context,
        model_id: str,
        base_model: str,
        rank: int,
        seed: int,
        lora_layers: LoraLayers,
    ) -> None:
        raise ValueError("the sglang engine only serves the sampler role")

    async def forward(
        self,
        ctx: Context,
        model_id: str,
        data: list[Datum],
        loss_fn: str,
        loss_fn_config: Mapping[str, float | str],
    ) -> ForwardBackwardOutput:
        raise ValueError("the sglang engine only serves the sampler role")

    async def forward_backward(
        self,
        ctx: Context,
        model_id: str,
        data: list[Datum],
        loss_fn: str,
        loss_fn_config: Mapping[str, float | str],
    ) -> ForwardBackwardOutput:
        raise ValueError("the sglang engine only serves the sampler role")

    async def optim_step(
        self, ctx: Context, model_id: str, adam_params: AdamParams
    ) -> dict[str, float]:
        raise ValueError("the sglang engine only serves the sampler role")

    async def save_weights_for_sampler(self, ctx: Context, model_id: str) -> AdapterWeights:
        raise ValueError("the sglang engine only serves the sampler role")

    async def save_state(self, ctx: Context, model_id: str) -> TrainingState:
        raise ValueError("the sglang engine only serves the sampler role")

    async def load_state(self, ctx: Context, model_id: str, state: TrainingState) -> None:
        raise ValueError("the sglang engine only serves the sampler role")

    async def load_adapter(self, ctx: Context, model_id: str, weights: AdapterWeights) -> None:
        raise ValueError("the sglang engine only serves the sampler role")

    async def delete_model(self, ctx: Context, model_id: str) -> None:
        return None
