# 0014. Sampler weights

## Context

RL alternates training and sampling on the latest weights. LoRA adapters are megabytes;
bases are gigabytes and must not be reloaded per adapter.

## Decision

- `save_weights_for_sampler` writes an immutable, manifest-complete adapter path that
  sampling sessions reference.
- Samplers keep bases resident and load adapters lazily from the object store into an
  LRU of the worker's `cached_adapters` (8). The engine owns the cache and exposes a
  fast `has_adapter(key)` check. Before taking a worker gate place, the worker checks
  `has_adapter` and, on a miss, downloads and decodes the adapter in Rust once across
  concurrent misses, holding only weak references so nothing stays in Rust memory once
  those calls finish. The worker then hands the engine an `Adapter` whose `key` is the
  checkpoint's immutable prefix and whose `load()` returns the preloaded weights (or
  downloads them on a fallback miss if evicted while waiting in the gate), so engines
  never touch storage and downloads never hold a gate place.
- Sampler choice: rendezvous hashing over the workers that serve the base revision,
  keyed by the checkpoint id, or by the sampling session for a bare base. Every server
  picks the same worker without coordinating, and a worker joining or leaving moves only
  the keys it ranks first for. Load-aware placement comes later.
- One worker may hold both roles over a shared base, or roles may run separately.
- Inflight sampling clients (Tinker's `kind: "inflight"`) are resolved by the server,
  not the engine: each inflight save writes its own immutable checkpoint, and a
  session created on one samples the model's newest inflight checkpoint in the view.
  Samplers see only new adapter keys, so their cache and affinity work unchanged.

## Alternatives

- Direct trainer-to-sampler transfer: doesn't survive restarts or scale-out.
- NCCL or RDMA weight transfer: unneeded at LoRA sizes.
- KV-cache-aware routing as in Dynamo: more complexity than adapter affinity needs now.
- Modulo hashing over a sorted worker list: a worker joining or leaving moves almost
  every adapter, and every sampler reloads.
- Rust passing decoded weights on every call: a download per request even on a cache
  hit.
- A cache in Rust: the engine still holds the weights it applies, so the memory would
  count twice.
- One mutable adapter per model that inflight saves overwrite in place: a sample that
  loads it mid-write sees a mix, every sampler must learn to reload it, and replay
  cannot tell which version a session started on.

## Consequences

Sampler reads go through the object store. Adapter churn beyond the LRU costs a reload.
