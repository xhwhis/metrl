# 0010. Worker protocol

## Context

Servers and workers exchange control messages and tensors. Inside a worker, tensors
cross from Rust to Python.

## Decision

- Server, worker, and peer RPCs are gRPC with protobuf. All `.proto` files live flat in
  `proto/`; each consuming crate compiles them with `tonic-prost-build` and the system
  `protoc`. Generated code is not committed.
- Every model-scoped call carries `model_id`, trainer calls carry `generation` and
  `worker_epoch` (`Bind`, `Execute`, `StageCheckpoint`, `FlushCheckpoint`, plus `seq` on
  tasks), and `CancelSample` carries `request_id`. Trace
  context travels as W3C `traceparent` metadata. A server gives up on a worker call
  after `worker_rpc_timeout` (default 30s, minimum 30s, so the 25s slot wait answers
  first) and sends no deadline: a worker never cuts an engine call short, and
  answers a call still waiting for its model's slot after 25s with `UNAVAILABLE`, so
  the server retries it. Peer calls send their deadline.
- Large payloads travel through the object store by key; RPCs carry keys, not tensors.
  Forward-backward inputs and outputs keep the Tinker protobuf format. The server
  stores a request body re-encoded with sorted maps, so a retry compares equal, which
  drops fields its `tinker.proto` lacks; it serves outputs as the worker wrote them.
- Workers include their idle held `(model_id, generation, worker_epoch)` triples (plus
  any model holding an orphaned staged auto checkpoint) in periodic `Register`
  calls; the server checks `models` in Postgres and returns any that are deleted, ended,
  or superseded on another trainer so the worker drops orphaned state and staged
  checkpoints at or below `(generation, worker_epoch)` (including same-generation trainer
  switches) unless a newer bind arrived since.
- Inside a worker, tensors cross as `TensorData` through the buffer protocol.
- A task that fails is an `Execute` response with a user or server category. gRPC
  errors mean the call did not run as asked: `ABORTED` for a newer generation or a
  later seq; `FAILED_PRECONDITION` for an unbound generation, a base revision the
  worker does not serve, or another worker at the address; `INVALID_ARGUMENT` for a
  Bind or sample the engine rejects; `UNAVAILABLE` for a call to retry, as after a
  transient object store failure; and `INTERNAL` for anything else.

## Alternatives

- protox (pure-Rust protoc): one more dependency where the system protoc works.
- Shared files between runtime and engine: extra I/O and lifecycle for data that is
  already in memory.
- rust-numpy: an extra layer the buffer protocol makes unnecessary.

## Consequences

Builds need `protoc` installed. Tensor transfer inside a worker is zero-copy.
