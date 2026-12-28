# engines

One package per engine: dist `metrl-engine-<name>`, module `metrl.engines.<name>`,
selected by `[engine] name` in `worker.toml`.

- `metrl/` and `metrl/engines/` are PEP 420 namespaces. Never add `__init__.py` there.
- Export `load` (the `metrl.worker.Load` Protocol). It validates the engine's
  `[engine.<name>]` table, loads every `[[bases]]` entry, and returns an `Engine`.
- Implement the `Trainer` and `Sampler` Protocols from `metrl.worker`. Methods are
  `async`; blocking compute goes through `ComputeThread`. Samplers cache loaded
  adapters with `AdapterCache`.
- Every call carries a `Context` first and `model_id`. Each call is a span; mark its
  phases worth telling apart, such as loading an adapter and computing, with
  `with ctx.span(name):`, once per `Phase`. Adapters from different orgs may share
  one process, so keep no global mutable state and never let one model's state leak
  into another.
- Report a real `revision` for each base; servers reject mismatched revisions for the
  same name.
- `mock` has no dependencies and must match the observable semantics of real engines.
  Faults are injected only through `METRL_MOCK_FAULT`.
- When a Protocol changes, update every engine in the same change.
- Any change to `engines/megatron` (especially scheduling, recompute, fusions,
  or linear/attention fast paths) must be verified for both accuracy and
  real-dataset throughput on both `Qwen/Qwen3.8-27B` (dense split-layer hybrid)
  and `Qwen/Qwen4-35B-A3B` (MoE + QSA) so optimizing one does not regress the
  other.
- In docs and comments, describe benchmark hardware only by GPU count and
  TFLOPS; do not name specific GPU models or memory/interconnect specs.
