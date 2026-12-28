# 0012. Engine model

## Context

Engines wrap ML libraries that block for seconds, while the worker must keep serving
RPCs, heartbeats, and cancellation. Local development happens on Macs.

## Decision

- An engine package exports `async load(settings, bases, compute, cached_adapters) ->
  Engine`. It gets its `[engine.<name>]` table untouched, the `[[bases]]` entries
  (`name`, `path`), the worker's `ComputeThread`, and how many adapters its sampler
  keeps loaded, and returns the loaded `Base` for each configured base
  (revision, arch, tokenizer, limits, and `lora_modules`, the input and output sizes and
  layer group of each module an adapter adapts by its PEFT path, against which servers
  check uploaded adapters) with a `Trainer`, a `Sampler`, and optional `follower` and
  `close` lifecycle hooks (used for multi-GPU SPMD follower loops and clean shutdown).
- `Trainer` and `Sampler` are async Protocols whose methods follow Tinker names:
  `create_model`, `forward`, `forward_backward`, `optim_step`,
  `save_weights_for_sampler`, and `sample`. Every call carries `model_id`.
  `Trainer.delete_model` drops the state of a model whose session ended, or whose bind
  failed partway.
- `Trainer.save_state` returns a `TrainingState`: weights and optimizer tensors whose
  names and layout only the engine knows. `load_state` takes one back for the same
  base, with or without the optimizer, and drops gradients pending a step. The worker
  stores it as `weights.safetensors` and `optimizer.safetensors`; samplers never read
  it. `load_adapter` takes back `AdapterWeights` that `save_weights_for_sampler`
  returned, or one uploaded in that layout, as the model's weights with a fresh
  optimizer.
- Blocking compute runs on the one `ComputeThread` per worker via
  `await compute.run(fn)`, in submission order. A cancelled await leaves a running
  call running to the end and drops one still queued, so engine state never sees half
  a call. The worker never cancels an engine call, so only a closing loop does this.
  Engines with independent non-device work may overlap it outside `ComputeThread` when
  they preserve per-`model_id` isolation and cancellation safety (for example, SGLang
  drives continuous batching on the event loop, and `MegatronTrainer` runs CPU-only
  `optim_step` and CPU weight serialization/init on dedicated single-thread executors;
  decision 0019).
- Engines exchange tensors and metadata only: `save_weights_for_sampler` returns
  `AdapterWeights` (rank, alpha, target modules, and `TensorData` by PEFT name), and the
  worker's Rust runtime encodes and stores them; `sample` gets an `Adapter` whose
  `load()` returns them decoded. Optional `int16` `routed_experts` tensors cross on
  `Datum` and `SampledSequence` for MoE Rollout Routing Replay (R3). Python never touches
  storage.
- An engine raises `ValueError` for a request it cannot run as given; the message
  reaches the user. Any other exception is a server error, and its text stays in the
  worker log.
- Python owns the event loop (uvloop).
- One package per engine under `engines/`, imported as `metrl.engines.<name>` through
  PEP 420 namespaces and selected by `[engine] name` in `worker.toml`.
- First engines: `mlx` for Apple silicon and `mock`, a deterministic engine with no
  dependencies whose outputs carry a state hash chain.

## Alternatives

- Synchronous engine API with a host-managed thread: two calling conventions, and
  samplers that batch must be async anyway.
- Rust owning the Python loop: fights the Python async ecosystem.
- All engines in one package: every worker installs every ML stack.
- Starting with a real engine only: fast deterministic E2E and chaos tests need a mock.
- Rust parsing engine settings: every engine option would need a Rust field.
- Passing request id, seq, or deadlines on `Context`: ids would invite engines to key
  state on them instead of on `model_id`, and trainers never cut a started step short.
  `Context` therefore carries only tracing (`ctx.span`, decision 0016) and cooperative
  cancellation (`is_cancelled()` / `await ctx.wait_cancelled()`, used by samplers to
  abort in-flight generations on `CancelSample`).

## Consequences

Adding an engine is adding a package. Engines can't use module-level state because
models from different orgs share one process. Settings overridden through `METRL_`
variables arrive as strings, so engines parse their own types.
