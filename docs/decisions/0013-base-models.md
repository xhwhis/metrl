# 0013. Base models

## Context

The SDK asks which base models exist and creates LoRA models on them. Only workers know
what they actually loaded.

## Decision

- Workers alone advertise bases, from `worker.toml` `[[bases]]` (`name`, `path`,
  `roles`, optional `max_context_length`), each name at most once.
- Registration reports `name`, `revision`, `arch`, `tokenizer_id`, `max_context_length`,
  `max_lora_rank`, `roles`, and `lora_modules`, the input and output sizes and layer
  group (`attn`, `mlp`, `unembed`) of each module an adapter adapts; servers store them
  in `workers.bases` and check uploaded adapters against `lora_modules`. A worker keeps
  its id, address, and bases for its
  whole process, so periodic re-registration updates only `alive_until` (30s TTL)
  without rewriting `bases`; when Postgres omits an unchanged TOASTed `bases` value on
  `UPDATE`, CDC preserves the view's cached bases instead of resyncing.
- A different revision, `max_context_length`, `max_lora_rank`, or `lora_modules` for an
  existing name is rejected while any live worker (`alive_until > now()`) serves it, so
  a task replays on any trainer of its base, a sample checked against the limit runs on
  any sampler, and a rank or an upload checked against one worker's base loads on any
  trainer. An engine's revision covers its weights, not the modules it adapts, so an
  engine upgrade that changes those is refused too. The worker keeps registering, so it
  joins once every worker serving the other one has left or expired; a refused
  registration still replaces a dead worker's on its address at once.
- `get_server_capabilities` aggregates live workers. CreateModel returns 400 when no live
  trainer serves the base or the rank exceeds its `max_lora_rank`. Models snapshot the
  base's name, `revision`, `arch`, and `tokenizer_id`, so `get_info` answers after its
  workers leave.

## Alternatives

- A server-side base registry: can advertise bases no worker serves.

## Consequences

Capabilities change as workers come and go. The external `name` is decoupled from the
loaded `path`.
