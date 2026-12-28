from collections.abc import Mapping, Sequence

from metrl.engines.mock.fault import Faults
from metrl.engines.mock.sampler import Sampler
from metrl.engines.mock.trainer import Trainer
from metrl.worker import Base, BaseConfig, ComputeThread, Engine, LoraModule

_ALLOWED_SETTINGS = frozenset({"routing_replay"})


def _parse_bool(settings: Mapping[str, object], key: str) -> bool:
    if key not in settings:
        return False
    raw = settings[key]
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, str):
        lowered = raw.strip().lower()
        if lowered in ("true", "1", "yes"):
            return True
        if lowered in ("false", "0", "no"):
            return False
    raise ValueError(f"mock setting {key!r} must be a boolean, got {raw!r}")


async def load(
    settings: Mapping[str, object],
    bases: Sequence[BaseConfig],
    compute: ComputeThread,
    cached_adapters: int,
) -> Engine:
    """Takes optional `routing_replay = true` for testing provenance routing
    replay on CPU. Every base reports the `Qwen/Qwen3-0.6B` tokenizer, so SDK
    tokenizer calls work against it. The mock loads nothing, but a base's
    `path` changes its revision as a real engine's files would."""
    unknown = set(settings) - _ALLOWED_SETTINGS
    if unknown:
        raise ValueError(f"unknown mock engine settings: {sorted(unknown)}")
    routing_replay = _parse_bool(settings, "routing_replay")
    faults = Faults.from_env()
    return Engine(
        bases=[
            Base(
                name=base.name,
                revision=f"mock-1:{base.path}" if base.path else "mock-1",
                arch="mock",
                tokenizer_id="Qwen/Qwen3-0.6B",
                max_context_length=4096,
                max_lora_rank=64,
                # One 16x16 module per Tinker LoRA layer group, as wide as the
                # mock's 16-byte state digest.
                lora_modules={
                    "mock_attn": LoraModule(16, 16, "attn"),
                    "mock_mlp": LoraModule(16, 16, "mlp"),
                    "mock_unembed": LoraModule(16, 16, "unembed"),
                },
            )
            for base in bases
        ],
        trainer=Trainer(compute, faults, routing_replay=routing_replay),
        sampler=Sampler(compute, faults, cached_adapters, routing_replay=routing_replay),
    )
