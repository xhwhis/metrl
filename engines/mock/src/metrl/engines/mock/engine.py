from collections.abc import Mapping, Sequence

from metrl.engines.mock.fault import Faults
from metrl.engines.mock.sampler import Sampler
from metrl.engines.mock.trainer import Trainer
from metrl.worker import Base, BaseConfig, ComputeThread, Engine, LoraModule


async def load(
    settings: Mapping[str, object],
    bases: Sequence[BaseConfig],
    compute: ComputeThread,
    cached_adapters: int,
) -> Engine:
    """Takes no settings. Every base reports the `Qwen/Qwen3-0.6B` tokenizer, so
    SDK tokenizer calls work against it. The mock loads nothing, but a base's
    `path` changes its revision as a real engine's files would."""
    if settings:
        raise ValueError(f"the mock engine takes no settings, got {sorted(settings)}")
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
        trainer=Trainer(compute, faults),
        sampler=Sampler(compute, faults, cached_adapters),
    )
