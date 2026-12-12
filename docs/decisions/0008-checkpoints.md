# 0008. Checkpoints

## Context

Saves are the durable snapshots users rely on, and auto checkpoints bound recovery.
Object stores have no transactions, so a crash mid-write must never look like a valid
checkpoint.

## Decision

- Objects are write-once under `orgs/{org_id}/models/{model}/...`.
- Clients put external weights uploads under `orgs/{org_id}/uploads/{upload}/` through
  signed URLs. Finishing an upload copies its `adapter_model.safetensors` under the
  model it becomes before the server checks it, so no later put changes the
  checkpoint, and then writes the config and manifest itself.
- Payload files are written first and `manifest.json` last.
- A checkpoint exists only when its manifest exists and a Postgres row points to it.
- `tinker://` paths are logical and resolve through the `checkpoints` table.
- A checkpoint past `expires_at` reads as deleted: lookups, storage, and a new save of
  its name ignore it. Deleting or overwriting a checkpoint by name records its old
  prefix in `retired_prefixes`, an unpublished table whose rows sweeps keep for
  `sweep.grace` before dropping them. Sweeps delete expired checkpoint rows even when
  deleting objects failed, and delete files no row names once unchanged for
  `sweep.grace`. Rows that name files: checkpoints, retired prefixes, auto checkpoints,
  the source of a model with no auto checkpoint yet that a trainer may still bind, the
  checkpoints sampling sessions were created on, and unfinished uploads.

## Alternatives

- Overwrite in place: readers can see partial state.
- Listing the object store as the index: not authoritative and slow.

## Consequences

Orphaned objects from failed or fenced writes, and the files of replaced, expired, or
trimmed checkpoints, are harmless until a sweep deletes them. The grace period must
exceed the longest time between writing files and committing the row that names them. A
sweep deletes expired checkpoint rows after the objects, so their files last until the
next sweep, which sees any new model that resolved them just before they expired.
Renaming or moving a checkpoint is a row update, not an object copy.
