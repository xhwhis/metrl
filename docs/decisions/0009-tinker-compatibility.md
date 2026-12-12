# 0009. Tinker compatibility

## Context

Users already train with the Tinker SDK. A new API would force them to change code and
would give us nothing they need.

## Decision

- The Tinker SDK HTTP API is the only external contract: routes, payloads, status codes,
  and naming follow it.
- Track the latest `tinker` release; `uv.lock` pins the version used in tests.
- `proto/tinker.proto` is generated from the SDK's wire descriptor by
  `just tinker-proto`; on upgrade, regenerate it and diff the SDK's `types/` and routes
  against the API.
- Model ids follow Tinker's `{session_id}:train:{model_seq_id}`: the SDK derives it
  when it creates a model by `load_weights`, without reading the server's answer.
- A save's name holds at most 128 bytes and its `user_metadata` at most 512 bytes of
  JSON. Both live in the task's input and in its checkpoint row; a row Postgres moves
  out of line streams its unchanged columns without their values when the outcome is
  recorded, which no view can apply, so every server would rescan.
- A route the SDK calls that Metrl does not implement answers 400 saying so. Not 501:
  the SDK's clients retry every 5xx for 5 minutes, whatever `x-should-retry` says.
  `/telemetry`, which the SDK posts to on its own, stays 404.
- Everything internal may change without compatibility.

## Alternatives

- A Metrl-specific API: users must port code.
- Pinning one SDK version: drifts from what users install.

## Consequences

E2E tests run through the real SDK. Each SDK release may require API work.
