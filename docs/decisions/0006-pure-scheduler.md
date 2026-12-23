# 0006. Pure scheduler

## Context

Ordering, gaps, timeouts, and replay are the subtle parts of Metrl's task log. Mixing
them with I/O makes them hard to test and impossible to replay deterministically.

## Decision

- The scheduler is sans-I/O: `on_event(&mut State, now, Event) -> Vec<Effect>` and
  `next_deadline(&State)`.
- It holds `model/`, the per-model task log. Placement and fairness live where their
  inputs are: model owners are chosen in `renew_leases.sql`, trainers by fewest bound
  models with rendezvous tie-breaking in the server's registry, samplers by bounded-load
  rendezvous hashing in the sampling service, and per-org fairness in the worker gate,
  the only place that sees every server's calls to a worker (0015).
- Model actors in `server` feed events, execute effects, and own all I/O.
- State invariants are checked with `debug_assert!` after every event.

## Alternatives

- Scheduler doing Postgres, RPC, or object I/O: correctness depends on timing.
- Reading the wall clock inside: timers can't be tested without sleeping.

## Consequences

Scheduler behavior is tested with events alone, including property tests over
interleavings. New behavior must be expressed as new events or effects.
