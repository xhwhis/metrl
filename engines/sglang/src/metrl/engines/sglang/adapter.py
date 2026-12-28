"""Reference-counted LRU cache of in-memory LoRA adapters loaded into an
SGLang engine via `load_lora_adapter_from_tensors`.

SGLang 1.0 refuses loading a second copy under a name that is already resident,
and throws an internal error if a request references an adapter that has been
unloaded. Tracking loaded keys, in-flight reference counts, and pending
load/unload tasks prevents both races while keeping `has_adapter(key)` an O(1)
dict check safe to call off the event loop.
"""

import asyncio
import logging
from collections import OrderedDict
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager, suppress
from typing import Protocol

import torch
from metrl.worker import Adapter, AdapterWeights, ComputeThread, TensorData

_LOG = logging.getLogger(__name__)


class SglangTokenizerManager(Protocol):
    """Subset of SGLang's `TokenizerManager` used for async LoRA loading and
    request cancellation."""

    async def load_lora_adapter_from_tensors(self, obj: object, request: object) -> object: ...

    def abort_request(self, rid: str = "", abort_all: bool = False) -> None: ...


class SglangLoraBackend(Protocol):
    """Minimal SGLang `Engine` surface needed to load and unload LoRA tensors."""

    tokenizer_manager: SglangTokenizerManager

    def serialize_tensors_per_rank(
        self,
        tensors: dict[str, torch.Tensor],
        load_format: str | None,
    ) -> list[bytes]: ...

    async def async_unload_lora_adapter(self, lora_name: str) -> object: ...

    async def async_generate(
        self,
        *,
        input_ids: list[int] | list[list[int]],
        sampling_params: dict[str, object] | list[dict[str, object]],
        return_logprob: bool = False,
        logprob_start_len: int | list[int] | None = None,
        top_logprobs_num: int | list[int] | None = None,
        token_ids_logprob: list[int] | list[list[int] | None] | None = None,
        return_routed_experts: bool = False,
        lora_path: str | None,
        rid: str | list[str],
    ) -> object: ...

    def shutdown(self) -> None: ...


class SglangAdapterCache:
    """Loaded LoRA adapters for one SGLang base engine, keyed by immutable
    `Adapter.key`, with LRU eviction that never unloads an in-flight adapter."""

    def __init__(
        self,
        engine: SglangLoraBackend,
        compute: ComputeThread,
        capacity: int,
        *,
        dtype: torch.dtype,
    ) -> None:
        if capacity <= 0:
            raise ValueError(f"cached_adapters must be positive, got {capacity}")
        self._engine = engine
        self._compute = compute
        self._capacity = capacity
        self._dtype = dtype
        self._loaded: OrderedDict[str, None] = OrderedDict()
        self._in_use: dict[str, int] = {}
        self._loading: dict[str, asyncio.Task[None]] = {}
        self._unloading: dict[str, asyncio.Task[None]] = {}
        self._evict_lock = asyncio.Lock()

    def has_adapter(self, key: str) -> bool:
        """Fast thread-safe check used by the Rust worker gate before acquiring
        a slot. True only once the adapter is fully loaded and not being
        unloaded."""
        return key in self._loaded and key not in self._unloading

    @asynccontextmanager
    async def acquire(self, adapter: Adapter) -> AsyncGenerator[str, None]:
        """Ensures `adapter` is loaded in SGLang and pins its reference count
        before loading completes so concurrent eviction can never drop it."""
        key = adapter.key
        self._in_use[key] = self._in_use.get(key, 0) + 1
        try:
            while key not in self._loaded or key in self._unloading:
                await self._ensure_loaded(adapter)
            self._loaded.move_to_end(key)
            yield key
        finally:
            remaining = self._in_use.get(key, 1) - 1
            if remaining <= 0:
                self._in_use.pop(key, None)
            else:
                self._in_use[key] = remaining
            try:
                await self._evict_excess()
            except Exception:
                _LOG.exception("failed to evict excess SGLang LoRA adapter after %s", key)

    async def _ensure_loaded(self, adapter: Adapter) -> None:
        key = adapter.key
        unloading = self._unloading.get(key)
        if unloading is not None:
            # A failed unload leaves `key` resident in SGLang and `self._loaded`;
            # let the next check reuse it instead of failing the caller.
            with suppress(Exception):
                await asyncio.shield(unloading)
        if key in self._loaded and key not in self._unloading:
            self._loaded.move_to_end(key)
            return

        task = self._loading.get(key)
        if task is None:
            task = asyncio.create_task(self._load_into_engine(adapter))
            task.add_done_callback(_consume_task_exception)
            self._loading[key] = task
        await asyncio.shield(task)

    async def _load_into_engine(self, adapter: Adapter) -> None:
        key = adapter.key
        current = asyncio.current_task()
        loaded_ok = False
        try:
            weights = await adapter.load()
            await self._evict_excess()
            serialized, config_dict = await self._compute.run(
                lambda: _serialize_for_sglang(self._engine, weights, self._dtype)
            )

            from sglang.srt.managers.io_struct import LoadLoRAAdapterFromTensorsReqInput

            request = LoadLoRAAdapterFromTensorsReqInput(
                lora_name=key,
                config_dict=config_dict,
                serialized_named_tensors=serialized,
                load_format=None,
            )
            result = await self._engine.tokenizer_manager.load_lora_adapter_from_tensors(
                request, None
            )
            success = bool(getattr(result, "success", False))
            if not success:
                message = str(getattr(result, "error_message", "failed to load LoRA adapter"))
                if "incompatible" in message.lower() or "rank" in message.lower():
                    raise ValueError(message)
                raise RuntimeError(f"SGLang failed to load adapter {key}: {message}")
            self._loaded[key] = None
            self._loaded.move_to_end(key)
            loaded_ok = True
        finally:
            if self._loading.get(key) is current:
                self._loading.pop(key, None)

        if loaded_ok and self._in_use.get(key, 0) == 0:
            try:
                await self._evict_excess()
            except Exception:
                _LOG.exception("failed to evict orphaned SGLang LoRA adapter %s", key)

    async def _evict_excess(self) -> None:
        async with self._evict_lock:
            while len(self._loaded) + len(self._loading) - len(self._unloading) > self._capacity:
                victim = next(
                    (
                        key
                        for key in self._loaded
                        if self._in_use.get(key, 0) == 0 and key not in self._unloading
                    ),
                    None,
                )
                if victim is None:
                    break
                unload_task = asyncio.create_task(self._unload_one(victim))
                unload_task.add_done_callback(_consume_task_exception)
                self._unloading[victim] = unload_task
                await asyncio.shield(unload_task)

    async def _unload_one(self, key: str) -> None:
        try:
            result = await self._engine.async_unload_lora_adapter(key)
            if not bool(getattr(result, "success", False)):
                message = str(getattr(result, "error_message", "unknown unload error"))
                raise RuntimeError(f"SGLang failed to unload adapter {key}: {message}")
            self._loaded.pop(key, None)
        finally:
            self._unloading.pop(key, None)


def _consume_task_exception(task: asyncio.Task[None]) -> None:
    if not task.cancelled():
        task.exception()


def _read_adapter_tensor(name: str, tensor: TensorData) -> torch.Tensor:
    if tensor.dtype == "bfloat16":
        out = torch.empty(tensor.shape, dtype=torch.bfloat16)
        tensor.copy_into(memoryview(out.view(torch.int16).numpy()))
        return out
    if tensor.dtype == "float32":
        out = torch.empty(tensor.shape, dtype=torch.float32)
        tensor.copy_into(memoryview(out.numpy()))
        return out
    raise ValueError(f"adapter tensor {name} must be bfloat16 or float32, not {tensor.dtype}")


def _serialize_for_sglang(
    engine: SglangLoraBackend,
    weights: AdapterWeights,
    dtype: torch.dtype,
) -> tuple[list[bytes], dict[str, object]]:
    """Converts Metrl `AdapterWeights` into owned PyTorch CPU tensors and
    serializes them for SGLang's IPC loader on `ComputeThread`."""
    raw_tensors = weights.tensors
    tensors: dict[str, torch.Tensor] = {}
    consumed: set[str] = set()
    for name, raw_tensor in raw_tensors.items():
        if name in consumed:
            continue
        if ".linear_attn.in_proj_qkv.lora_" in name:
            prefix = name.split(".linear_attn.in_proj_qkv.lora_", 1)[0]
            qkv_a_k = f"{prefix}.linear_attn.in_proj_qkv.lora_A.weight"
            qkv_b_k = f"{prefix}.linear_attn.in_proj_qkv.lora_B.weight"
            z_a_k = f"{prefix}.linear_attn.in_proj_z.lora_A.weight"
            z_b_k = f"{prefix}.linear_attn.in_proj_z.lora_B.weight"
            if not all(k in raw_tensors for k in (qkv_a_k, qkv_b_k, z_a_k, z_b_k)):
                raise ValueError(
                    f"{prefix}.linear_attn requires both in_proj_qkv and in_proj_z "
                    "LoRA tensors for SGLang"
                )
            qkv_a = _read_adapter_tensor(qkv_a_k, raw_tensors[qkv_a_k])
            qkv_b = _read_adapter_tensor(qkv_b_k, raw_tensors[qkv_b_k])
            z_a = _read_adapter_tensor(z_a_k, raw_tensors[z_a_k])
            z_b = _read_adapter_tensor(z_b_k, raw_tensors[z_b_k])
            if qkv_a.shape != z_a.shape:
                raise ValueError(
                    f"{prefix}.linear_attn: in_proj_qkv lora_A shape {tuple(qkv_a.shape)} "
                    f"does not match in_proj_z lora_A shape {tuple(z_a.shape)}"
                )
            if qkv_b.ndim != 2 or z_b.ndim != 2 or qkv_b.shape[1] != z_b.shape[1]:
                raise ValueError(
                    f"{prefix}.linear_attn: in_proj_qkv lora_B shape {tuple(qkv_b.shape)} "
                    f"and in_proj_z lora_B shape {tuple(z_b.shape)} must be 2D with matching rank"
                )
            same_a = (qkv_a.dtype is z_a.dtype and torch.equal(qkv_a, z_a)) or torch.allclose(
                qkv_a.to(torch.float32), z_a.to(torch.float32), atol=1e-5, rtol=1e-4
            )
            if not same_a:
                raise ValueError(
                    f"{prefix}.linear_attn: in_proj_qkv and in_proj_z have distinct lora_A "
                    "matrices, which cannot fuse into SGLang in_proj_qkvz"
                )
            tensors[f"{prefix}.linear_attn.in_proj_qkvz.lora_A.weight"] = qkv_a.to(dtype=dtype)
            tensors[f"{prefix}.linear_attn.in_proj_qkvz.lora_B.weight"] = (
                torch.cat([qkv_b, z_b], dim=0).to(dtype=dtype).contiguous()
            )
            consumed.update((qkv_a_k, qkv_b_k, z_a_k, z_b_k))
            continue
        if ".linear_attn.in_proj_z.lora_" in name:
            prefix = name.split(".linear_attn.in_proj_z.lora_", 1)[0]
            if f"{prefix}.linear_attn.in_proj_qkv.lora_A.weight" not in raw_tensors:
                raise ValueError(
                    f"{prefix}.linear_attn: in_proj_z without matching in_proj_qkv is unsupported"
                )
            continue
        tensors[name] = _read_adapter_tensor(name, raw_tensor).to(dtype=dtype)

    target_modules: list[str] = []
    for mod in weights.target_modules:
        mapped = "in_proj_qkvz" if mod in ("in_proj_qkv", "in_proj_z") else mod
        if mapped not in target_modules:
            target_modules.append(mapped)
    config_dict: dict[str, object] = {
        "peft_type": "LORA",
        "r": weights.rank,
        "lora_alpha": weights.alpha,
        "target_modules": target_modules,
        "lora_dropout": 0.0,
        "bias": "none",
        "task_type": "CAUSAL_LM",
    }
    serialized = engine.serialize_tensors_per_rank(tensors, None)
    return serialized, config_dict
