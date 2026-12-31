# Architecture

Metrl is an RL orchestration layer that serves the Tinker HTTP API. Rust servers own the
API, scheduling, tasks, and execution history. Python engines own compute and memory
state. The task log makes training recoverable; user saves are durable snapshots.

See [docs/decisions/README.md](docs/decisions/README.md) for why each choice was made,
[docs/specs/README.md](docs/specs/README.md) for the TLA+ protocol specs checked with
`everystate`, and [docs/gpu.md](docs/gpu.md) for production NVIDIA GPU deployment.

## Topology

```diagram
┌──────────┐ HTTP  ┌────────────────────┐ gRPC  ┌────────────────────────────┐
│ Tinker   │──────▶│ server × N         │──────▶│ worker × M                 │
│ SDK      │       │ api · model actors │◀──────│ Rust runtime + Python      │
└──────────┘       │ scheduler · meta   │ peer  │ engine (trainer / sampler) │
                   └──┬──────────────┬──┘       └─────────────┬──────────────┘
                 SQL+CDC         input blobs          weights, outputs
                   ┌──▼───────┐   ┌──▼────────────────────────▼──┐
                   │ Postgres │   │ object store                 │
                   └──────────┘   └──────────────────────────────┘
```

### Components

- **server**: Tinker HTTP API (`7580`), worker and peer gRPC (`7581`), system endpoints
  (`7582`). The only process that talks to Postgres. Runs one actor per owned model.
- **scheduler**: pure `on_event(&mut State, now, Event) -> Vec<Effect>` and
  `next_deadline(&State)`. Model actors execute effects; all I/O lives in the actor.
- **worker**: a Rust runtime (gRPC `7590`, system `7591`, object I/O, safetensors,
  fencing, fair admission gate) hosting one Python engine. Engines compute on tensors in
  memory and never talk to Postgres or object storage directly.
- **Postgres**: durable control plane and single source of truth (orgs, keys, sessions,
  models, tasks, `task_attempts`, checkpoints, auto checkpoints, uploads, workers,
  servers). Servers maintain an in-memory view fed by logical replication CDC.
- **object store**: forward-backward protobuf inputs and outputs, checkpoints, auto
  checkpoints, and external uploads. Write-once; Postgres is the index.

## Repository

```diagram
crates/
  common/{config,error,proto,telemetry,types,utils}   shared by every crate
  scheduler         pure task-log decisions           ◀── server
  meta              Postgres, schema.sql, CDC         ◀── server, bin
  object            object keys, checkpoints, sweep   ◀── server, worker
  api               Tinker HTTP routes                ◀── bin
  server            actors, leases, peers, sampling   ◀── api, bin
  worker            worker gRPC runtime, WRR gate     ◀── py
  bin               metrl-server binary
  py                metrl-py (src/ → metrl._core) + metrl/{worker,kl0}/ → metrl wheel
engines/{megatron,mlx,mock,sglang}   metrl.engines.<name>
proto/              worker.proto, server.proto, peer.proto, tinker.proto
config/             server.toml, worker*.toml, grafana-dashboard.json
docker/             compose.yaml, Dockerfile (server + mock), {megatron,sglang}.Dockerfile
docs/               decisions/ (ADRs 0001–0019), specs/ (TLA+), gpu.md
```

Crates are split by ownership boundary rather than technical layer: `scheduler` is pure
and tested by events alone, `meta` is the sole Postgres client (`crates/meta/sql/*.sql`),
and `worker` / `metrl-py` never link `scheduler`, `meta`, or `server`. All `.proto` files
live flat in `proto/`; each consuming crate compiles what it needs with
`tonic-prost-build` and the system `protoc`.

## Control plane

Postgres holds control state in `crates/meta/sql/schema.sql`. `metrl-server migrate`
creates the schema only in an empty database under an advisory lock and stamps the
sha256 of `schema.sql` on `orgs`, so every replica can run it at startup without owning
schema `public`; a database stamped with a different digest fails `migrate` until
reset. All server SQL lives in `crates/meta/sql/` (one statement per file); test SQL
lives in `tests/sql/`.

Each server gets a random `ServerId` and, per connection attempt, a temporary logical
replication slot `metrl_<server_id>_<attempt>`. The slot exports a snapshot; the server
scans published tables in that snapshot, then streams binary pgoutput from the slot.
Transactions apply to the in-memory view at commit and are acked afterward. Temporary
slots vanish when their connection closes, so a crashed server leaves no WAL pinned; any
stream error rebuilds the view from a fresh slot and scan. Writes commit to Postgres
first and reach every server, including the writer, through CDC.

Each server writes heartbeat logical messages (Postgres 17+) and reads its own back to
prove the stream is live and caught up. Authenticated requests and `/api/v1/healthz`
return 503 once the view is not known to be recent (30s without a heartbeat). Replication
connections set Postgres timeouts so a broken link never holds a slot or walsender for
long, and every setup step and pool checkout is bounded (ADR 0002).

Each server records its tag and peer address in `servers` (published), renews the row
every 10s for 30s, and deletes it on shutdown. Servers judge worker and peer server
liveness, task ages (`created_at`, `completed_at`), and checkpoint expiry (`expires_at`)
on their local monotonic clock anchored to the Postgres scan or CDC commit time, never
comparing Postgres wall time against the local wall clock. Clock skew or a lagging view
neither drops live processes nor revives expired rows.

## Sessions and Tinker API

- **Sessions**: `sessions`, `samplers`, and `sampler_clones` live in Postgres
  (unpublished) so any server answers for them. A session expires 1h after its last
  heartbeat. A server extends a session immediately on a heartbeat it does not hold in
  memory, then holds it for 5 minutes without a heartbeat and flushes extensions every
  30s while heartbeats arrive (extending directly if its last extension is older than
  55m). `create_session` persists `tags`, `display_name`, `user_metadata` (up to 4 KiB),
  and `sdk_version`. `ServiceClient.close()` ends the session immediately via
  `POST /api/v1/sessions/{id}/finish` (first-wins reason/detail); repeating finish
  succeeds during the 10-minute retention window before sweeps delete the row, and REST
  session queries still show the ended session during that window. Heartbeats, new
  models, sampling sessions, and training tasks on an ended session answer 410 (another
  server holding the session in memory may still answer heartbeats as live for up to 5
  minutes, while Postgres-checked inserts answer 410 immediately).
- **Sampling sessions and clones**: a sampling session is keyed by
  `(session_id, sampling_session_seq_id)` so retries on any server return the same
  session. A session on a named checkpoint pins the files that path named at creation,
  surviving later deletes or overwrites. Cloned sampling clients call
  `POST /api/v1/join_sampling_session` (`sample_join_sampling_session: true`) to allocate
  a monotonic `client_counter` (≥ 1; 0 is the original client) in `sampler_clones`, valid
  for live `samplers` rows and unexpired `sampler` checkpoints. Each org may hold at most
  1024 live sessions and 1024 sampling sessions on them.
- **Training API**: model IDs follow Tinker's `{session_id}:train:{model_seq_id}`, so
  retries find the existing model even on another server. `create_model` validates base
  and rank against a live trainer, records `user_metadata` (up to 4 KiB, also on
  `load_weights`), and returns a finished future. It accepts LoRA on any non-empty subset
  of `train_unembed`, `train_mlp`, and `train_attn` (defaulting to true, validated
  against the base's `lora_modules` groups and persisted across models, checkpoints, and
  uploads) and AdamW (missing `adam_params` take Tinker defaults). `forward_backward`
  (and `forward`) accepts plain or `Content-Encoding: zstd` protobuf bodies
  (`proto_compress_fwdbwd: true`, bounded to 256 MiB on the wire and decompressed, with at
  most 4 concurrent decompressions). Datums longer than `max_context_length` or head
  losses fail their task as user errors; Tinker provenance spans are resolved for MoE
  Rollout Routing Replay (R3) when supported, and fail as user errors when invalid,
  missing, or submitted to non-R3 bases or engines.
- **Futures**: `retrieve_future` answers from the local view, falling back to Postgres
  when the view lags. Because the Tinker SDK retries 408 and 5xx immediately, the server
  long-polls pending or unavailable futures for up to 25s before answering 408 with
  `queue_state` or the error (draining immediately on shutdown). When
  `allow_metadata_only: true`, completed protobuf responses larger than 64 KiB
  (`ForwardBackward` and `Sample`) answer with
  `{"status": "complete_metadata", "response_payload_size": <bytes>}` without reading the
  object or shortening a sample's post-read TTL.
- **REST queries**: `GET /training_runs`, `GET /training_runs/{model}`,
  `GET /training_runs/{model}/checkpoints`, `GET /checkpoints`,
  `POST /checkpoints/search`, `GET /sessions`, `GET /sessions/{id}`, and
  `POST /sessions/search` read the caller org's rows from Postgres newest first. Offset
  endpoints read counts and rows under a `REPEATABLE READ` read-only snapshot; search
  endpoints use microsecond keyset cursors `(created_at, id)` over live named checkpoints
  and sessions, reporting `owner` as `org_id` and ignoring `project_id` / `project_ids`.
  `GET /sessions/{id}` lists both explicit `samplers` rows and live unnamed sampler
  checkpoints of that session. Unimplemented Tinker routes answer 400 (not 501, which the
  SDK retries for 5 minutes); `/telemetry` stays 404.

## Training path

1. The SDK assigns `seq_id` per model. Any server accepts the request, stores a
   forward-backward body as `input.pb` (other inputs stay inline in `tasks.input jsonb`),
   and inserts with `ON CONFLICT (model_id, seq) DO NOTHING`. A retry returns the
   existing `request_id`; changed inputs return 400. Forward-backward protobufs are
   re-encoded with sorted maps so retries compare byte for byte (dropping fields absent
   from `proto/tinker.proto`).
2. CDC delivers the task to the owning server's model actor.
3. The actor runs pure `scheduler::model` (ADR 0005) and dispatches only
   `seq == applied + 1` as `Execute{seq, generation, keys}`.
4. When binding a new or replacement trainer, the server merges every `models.worker_id`
   still held in Postgres (including ended models awaiting `Release`) with its in-process
   trainer claims (keyed by model ID with lease generation and monotonic drop token),
   picks the live trainer serving the base with the fewest bound models (breaking ties by
   rendezvous rank), binds it, and records `models.worker_id`.
5. The worker reads `input.pb`, runs the engine, writes `g{generation}/output.pb`, and
   replies. Each worker caches each model's last response, so a takeover repeating a seq
   gets the kept response (naming the generation that ran it) instead of applying a
   second step; the owner binds before checking storage so an already-executed save keeps
   its outcome.
6. The owner commits the outcome and `applied`, fenced by `models.generation`. Small
   results go in `tasks.outcome jsonb`; forward-backward outputs stay in `output.pb`.

Each dispatch records an attempt in `task_attempts` (generation, worker, start/end times,
and answer); `metrl-server task attempts --model <id> [--seq <n>]` prints them. Replays
record no attempts, a stopped wait leaves no end time, failed attempt writes only log,
and sweeps delete attempts with their task.

A missing seq blocking later tasks for 10 minutes (timed from the earliest waiting task's
`tasks.created_at`) inserts a failed placeholder task (`"seq N was never received"`) and
advances `applied` in one fenced statement; a late submission of that seq answers 400.
Failed tasks are no-ops that advance `applied` and are skipped on replay.

Workers report their idle held `(model_id, generation, worker_epoch)` tuples on every
`Register` call and drop any that the server finds deleted, ended, or superseded on
another trainer (either at a newer generation or a newer `worker_epoch` within the same
generation), cleaning up orphaned state from timed-out `Bind` calls or same-generation
trainer switches. When object uploads or database retries age past `UPLOAD_FRESH`
(`MIN_GRACE / 4 = 150s`), workers restart multi-file uploads from the first file or
refresh stale kept outputs so sweeps cannot delete part of a prefix before commit. Pooled
Postgres connections enforce a 30s `statement_timeout` (300s on sweep connections) so a
client-timed-out write never lingers past `sweep.grace`.

## Sampling path

Sampling skips the task log. The receiving server ranks live samplers serving the base by
rendezvous hashing over the checkpoint ID (or sampling session on a bare base) and picks
the highest-ranked worker below its bounded concurrent share: cold bursts stay pinned to
rank-1 with a `1.25×` slack over fair share for LoRA cache affinity, tightening to exact
fair share once an adapter reaches the cluster-wide affinity floor of 16 or the worker's
`max_engine_calls` share so hot rollouts spill evenly across replicas. Each RPC names the
chosen worker so a different process at that address rejects it.

Sample results live in the receiving server's memory, isolated by org (1h TTL, 60s after
first read of a finished result, capped per server at 16,384 results total and 1,024 per
org). A sample's request ID is a version 8 UUID carrying the millisecond and its
holder server's tag, so any server can route to the holder through `PeerService`:

- **`GetSampleResult`**: fetches or long-polls a sample from its holder (falling back to
  a Postgres lookup if the view lacks the tag). If the holder's row lapsed, its address
  refuses connections, another process answers, or the holder started shutting down with
  an unfinished sample, the call answers 410 and the SDK resubmits. Transient sampler
  worker failures (crash, broken stream, restart, or no live sampler) likewise end as
  410; internal engine failures return a redacted server error.
- **`CancelSample`**: `POST /api/v1/cancel_future` (`sample_cancel_enabled: true`) routes
  to the holder, cancels the holder's wait (releasing queued worker gate places
  immediately), and sends cooperative `WorkerService::CancelSample` so an active engine
  aborts between decode steps. Idempotent once finished or gone; 404 for unknown or
  cross-org live samples; 400 for training IDs.
- **`retrieve_futures`**: `POST /api/v1/retrieve_futures`
  (`sample_use_retrieve_futures: true`) long-polls one completion queue per
  `(org, sampler, cloned_sampler_id)` on its rendezvous-hashed home server. Holders
  replicate `Started` to up to two remote ranked peers concurrently with worker execution
  (RF 3 alongside the holder, surviving two simultaneous server failures), deliver
  `Finished` / `Failed` to the first reachable ranked peer, hydrate via
  `ListTargetSamples` and probe remote holders every second on failover, re-hydrate on
  the next poll after an empty non-zero timeout, and fan out `DropSamples` for up to
  4,096 acknowledged `retrieved_request_ids` per poll (while expired read/cancelled
  samples batch-drop their backup entries during the periodic observe sweep).

Retrying the same sampling session and sequence on the same server returns the existing
request (changed inputs return 400). A holder judges unknown IDs by UUID age: 410 once
one minute old and 404 before, returning the same answer for another org's IDs. Bases stay
resident on samplers while LoRA adapters load lazily from immutable paths into an LRU
cache of `cached_adapters` (default `8`).

**Sampling options**: `max_tokens` (≥ 1, or omitted/null to generate up to
`max_context_length - len(prompt)`, 400 if no room remains), `num_samples` (1–16),
`seed`, `temperature` (≥ 0), `top_k` (-1 or ≥ 1), `top_p` in `(0, 1]`, `stop` (at most 64
strings or token IDs), `prompt_logprobs`, `prompt_logprobs_last_n` (requires
`prompt_logprobs`, `1..len(prompt)-1`, restricting both prompt and top-k prompt
logprobs), `topk_prompt_logprobs` and `topk_sample_logprobs` (up to 1,024; capped at
1,000,000 cells using resolved `max_tokens`; unscored/padded cells carry sentinel
`(0, -99999.0)`), `target_prompt_logprobs` (`int64 [len(prompt)-1, K]`, dense with `-1`
skips up to 2,000,000 cells or sparse CSR with strictly increasing row columns up to
1,000,000 entries, returning float32 with the same layout), and `prompt_alt_tokens_k` (up
to 1,024 independent draws with replacement at `temperature`). Sampled logprobs are under
the filtered sampling distribution; prompt, top-k, target, and alternative-token logprobs
are under raw `log_softmax`. `record_stability_info: true` returns 400.

## Ownership and recovery

A model has one owner server, held by a 10s lease in Postgres renewed every 3s on
Postgres `now()` (ADR 0004). A server stops all model actors if no renewal was sent for
7s, and its next renewal advances `models.generation` even before the lease lapses so
writes from stopped actors are fenced. A server whose CDC view is stale renews nothing.
Every fenced write and trainer record is bounded by 5s.

Placement is rendezvous hashing of the model ID over live `servers` inside the renewal
statement: a free or expired lease goes to the highest-ranked live server excluding its
last owner (unless the renewing server is that last owner), or to any renewing server
once free for a full TTL (10s).
An owner whose model ranks another live server higher sets `models.handoff_to` and keeps
running until that peer takes the lease; the trainer keeps the model's state so handoff
avoids replay. On shutdown, a server releases its leases so models move within one
renewal; its system port, gauges, sweeps, and session heartbeats stay up until API and
models drain.

Takeover (or re-acquisition after a self-fence) increments `models.generation`, the sole
fencing token: stale binds, executes, and commits are rejected. A newly acquired owner
waits for its CDC view to catch up past lease acquisition before initializing its
scheduler, dispatching tasks, or ending an already-ended model. The new owner binds the
recorded trainer; if that trainer is gone, it picks another trainer and binds from the
newest auto checkpoint (or the model's `source_prefix` or seed before the first), dropping
any leftover state on that trainer. `Bind` returns the last seq the trainer's state
reflects, and the owner replays every applied task after it with `replay` set (skipping
saves and failed tasks, rebinding from Postgres if tasks were already swept past the
trainer's seq). A rebuild that outlasts the worker RPC timeout (default 30s) finishes on the worker, and
the retried `Bind` finds it done. A forward-backward pass whose object write failed still
replays because its gradients are pending (its result reads as failed). Recovery is
semantically equivalent, not bit-exact.

Auto checkpoints run outside the task log every 20 optimizer steps, keeping the latest 2.
After the step commits, the owner stages an in-memory snapshot (`StageCheckpoint`) while
the next task waits so the snapshot reflects that exact step, then runs encoding,
object-store upload (`FlushCheckpoint`), and database recording asynchronously in the
background while subsequent tasks execute. Workers hold the staged checkpoint outside the
model's execution lock (cancelling it on rebuild, release, or newer-generation bind), and
owners retry transient RPC or DB failures while the trainer stays registered (aborting if
upload or DB retries age past `UPLOAD_FRESH`). Workers do not save on SIGTERM.

**Model end**: a model ends with its session (finished or expired). Renewals notify the
owner, which stops starting tasks, waits for any in-flight `Bind` to finish and record
its trainer, locks the model row, sets `ended_at`, and fails pending tasks as user errors
in one transaction. Task inserts take `FOR KEY SHARE` on the model row and check
`ended_at` and session state, so they either land before the lock (and fail) or answer
410; completions, saves, and auto-checkpoint records also check `ended_at`. The owner
then sends `Release` to the recorded trainer (`Trainer.delete_model`) and clears
`worker_id` if unchanged; renewals skip ended models with `worker_id IS NULL`. Tasks
still pending at `close()` fail even if submitted earlier; Tinker does not document
whether it drains them, so an unawaited save sent before `close()` may leave a checkpoint
on Tinker and leaves none here. Checkpoints outlive their session until deleted or
expired.

## Checkpoints, external weights, and retention

| Data | Location |
| --- | --- |
| Control state, small task inputs (`input jsonb`), small outcomes (`outcome jsonb`) | Postgres |
| Forward-backward inputs, outputs, and task-retained R3 routing snapshots | `orgs/{org}/tasks/{model}/{seq:020}/{request}/…` |
| Checkpoints | `orgs/{org}/models/{model}/{weights,sampler_weights,external_weights,checkpoints/auto}/…` |
| External uploads (until finished) | `orgs/{org}/uploads/{upload}/…` |
| MoE rollout routing replay (`MRR1` `int16` expert IDs) | `orgs/{org}/routing/{sequence_id}.bin` |
| Sample results | server memory |

Objects are write-once with payload files written before `manifest.json`; a checkpoint
exists only when both its manifest and Postgres row exist. `tinker://` paths are logical
and resolve through `checkpoints`. Save names hold at most 128 bytes and save
`user_metadata` at most 512 bytes of JSON so task and checkpoint rows stay inline (ADR
0009).

- **Sampler saves (`save_weights_for_sampler`)**: writes `adapter_model.safetensors`,
  `adapter_config.json`, then `manifest.json` under `sampler_weights/{request}/g{gen}/`.
  Named saves return `tinker://{model}/sampler_weights/{name}` (duplicate names fail as a
  user error). Unnamed saves return the checkpoint ID as a sampling session with
  `ttl_seconds` defaulting to and capped at 24h. Inflight saves (`kind: "inflight"`,
  unnamed, refusing `ttl_seconds`) sample the newest inflight save of the model in the
  receiving server's view if newer than their own; each sample keeps the adapter it
  started on, and superseded files remain for the session's 24h lifetime. `GET
  /samplers/{id}` returns the base model and, for named saves, its `tinker://` path.
- **Training saves (`save_weights`) and `load_weights`**: writes `weights.safetensors`,
  `optimizer.safetensors`, then `manifest.json` under `weights/{request}/g{gen}/`,
  returning `tinker://{model}/weights/{name}` (supporting `overwrite`, which replaces the
  row). `load_weights` creates a new model (`session_id`, `model_seq_id`) from a training
  checkpoint (with or without optimizer state) or from a sampler / external weights
  checkpoint (weights only via `Trainer.load_adapter`; requesting optimizer state is 400).
  `weights_info` returns a checkpoint's base, rank, and `train_unembed` / `train_mlp` /
  `train_attn` flags. Samplers never read training checkpoints.
- **External weights and `copy_weights`**: `save_weights_external` writes a sampler-style
  checkpoint under `external_weights/{request}/g{gen}/`; `external_weights_urls` returns
  1h signed download URLs (requiring S3; `[object] public_endpoint` sets the client-facing
  endpoint when distinct from `endpoint`, and `PUT .../ttl` renews TTLs).
  `external_weights_upload_start` checks base, rank, LoRA layer selection, storage quota,
  and the 16-unfinished-upload per-org cap, returning a 1h signed PUT URL under
  `orgs/{org}/uploads/{upload}/`. `external_weights_upload_finish` validates byte size,
  re-checks storage quota, copies `adapter_model.safetensors` under model
  `{upload}:train:0` so later PUTs cannot mutate it, verifies exact homogeneous BF16/F32
  PEFT tensor names and 2-D/3-D shapes against a live trainer's `lora_modules` (503 if no
  trainer serves the base), writes `adapter_config.json` (`lora_alpha = 32`) and
  `manifest.json`, and atomically deletes the upload row and records an ended model plus
  checkpoint `upload` (idempotent on retry; losers discard their copy).
  `POST /copy_weights` zero-copy clones a live named checkpoint into a new ended model
  (standalone via `destination_project_id` or in a live session slot) sharing the
  source's object prefix, locking the source `FOR KEY SHARE`, taking an independent
  `ttl_seconds`, and deduplicating retries via `X-Idempotency-Key` in `weight_copies`.
- **Storage quota and billing**: all live checkpoints of an org (named and unnamed,
  excluding auto checkpoints; shared prefixes counted once) count against
  `orgs.max_storage_bytes` (`metrl-server org set-storage-limit`, unlimited by default).
  A save that would exceed the limit fails as a user error before writing (while
  `overwrite` excludes the replaced checkpoint). `DELETE
  /training_runs/{model}/checkpoints/{kind}/{name}` deletes a named checkpoint, and
  `GET /billing/usage/checkpoints/current` reports live checkpoint count and bytes.
- **Retention and sweeps**: task results stay readable for `sweep.result_ttl` (1h) after
  `tasks.completed_at`; expired tasks answer 400 (including UUIDv7 age fallback once
  swept, and submissions at or below `applied` append nothing). Each database stores a
  singleton `cluster` UUID and stamps a `cluster` marker at the root of its object store
  prefix on startup (atomically via conditional create): servers refuse to start or
  sweep when the marker belongs to another cluster or when `orgs/` already contains
  unmarked objects, so distinct
  databases sharing one bucket must use separate URL prefixes (for example
  `s3://bucket/prefix`). Every `sweep.interval`
  (10m), one server holding a Postgres advisory lock sweeps across all orgs: dead
  `servers`/`workers` rows (> 10m), auto checkpoints of ended released models, expired
  tasks covered by the newest auto checkpoint or on ended released models,
  `retired_prefixes` past `sweep.grace` (left behind by deleted/overwritten/expired
  checkpoints, finished/expired uploads, and a model's initial `source_prefix` once its
  first auto checkpoint records), unreferenced objects under `orgs/` unchanged since
  `sweep.grace` (1h; min 10m, cutoff taken before reading retained rows), then ended
  sessions (> 10m) with their sampling sessions, expired checkpoints/uploads, orphaned
  `sampler_clones`, ended released models past `sweep.result_ttl` with no remaining
  references, and old `weight_copies` idempotency rows. Expired checkpoints immediately
  read as deleted before sweeps run.

## Workers, base models, and engines

A worker registers with the first reachable server in `servers`; that server verifies the
worker answers `Describe` at its advertised address before recording it (rejecting
wildcard addresses and cross-host loopback addresses; workers bound to `0.0.0.0` set
`advertise_addr`). Workers re-register every 10s (30s `alive_until` TTL without rewriting
`bases`, or every 1s until accepted). On SIGINT/SIGTERM, a worker unregisters, waits 1s
for propagation, then drains in-flight calls for up to 30s.

Registration reports `max_engine_calls` and every `[[bases]]` entry (`name`, `revision`,
`arch`, `tokenizer_id`, `max_context_length`, `max_lora_rank`, `roles`, `lora_modules`).
Live workers advertising the same base name must agree on `revision`,
`max_context_length`, `max_lora_rank`, and `lora_modules`; mismatches are rejected and
retried until older workers leave (while still replacing dead workers on the same
address). `get_server_capabilities` aggregates live workers, and models snapshot
`base_model` and `base_revision`. One worker process can serve both roles or specialize
as trainer-only / sampler-only.

### Rust and Python boundary

`crates/py` (`metrl-py`) builds the `metrl` wheel containing the native
module `metrl._core` and the Python runtime `metrl.worker`. Python owns the `uvloop`
event loop; Rust async functions run on the `pyo3-async-runtimes` tokio runtime and
respect Python cancellation. Tensors cross as `TensorData` via the buffer protocol, with
GIL-free `TensorData.from_buffer` and `TensorData.copy_into` for multi-GiB bulk copies.

Each engine package (`engines/<name>`, module `metrl.engines.<name>`) exports
`async load(settings, bases, compute, cached_adapters) -> Engine`, receiving its
`[engine.<name>]` table, configured bases, the shared `ComputeThread`, and
`cached_adapters`, and returning optional `follower` and `close` lifecycle hooks alongside
its `Trainer` and `Sampler`. Async `Trainer` and `Sampler` Protocols carry `Context` first
(whose `with ctx.span(name):` creates Rust child spans in the request trace and whose
`is_cancelled()` / `await ctx.wait_cancelled()` propagate cooperative cancellation) and
`model_id`, implementing `create_model`, `forward`, `forward_backward`, `optim_step`,
`save_weights_for_sampler`, `save_state`, `load_state`, `load_adapter`, `delete_model`,
and `sample` (with optional `int16` `routed_experts` on `Datum` and `SampledSequence` for
MoE R3); `Sampler` also implements a synchronous, thread-safe
`has_adapter(key) -> bool` cache check. Engines return tensors and metadata only; the
Rust worker handles encoding, safetensors, object storage, and fencing.

### Engines

- **`mock` (`engines/mock`, `config/worker.toml`)**: dependency-free deterministic engine
  over token IDs `< 256` (reporting the `Qwen/Qwen3-0.6B` tokenizer, rank up to 64).
  Supports all six built-in losses (`cross_entropy` 1-D/2-D dense/CSR,
  `importance_sampling`, `ppo`, `cispo`, `dro`, `gspo`), `loss_fn_config`, and optional
  `[engine.mock] routing_replay = true`; trainer and
  sampler share the same deterministic logit model so on-policy logprobs match.
  `optim_step` emits `state_hash:unique` for bit-exact chaos and multi-tenant parity
  checks. Faults are injected exclusively via `METRL_MOCK_FAULT`.
- **`mlx` (`engines/mlx`, `config/worker-mlx.toml`)**: local Apple silicon trainer and
  sampler on `mlx_lm` sharing one resident base across models. Wraps attention, MLP, and
  unembedding (`lm_head` or tied embedding) linears up to rank 64 with `alpha = 32`,
  AdamW with global grad-norm clipping, all six RL losses, activation checkpointing
  (`mx.checkpoint`), 512-token chunked unembedding backward (skipping zero-cotangent
  chunks), batched KV-cache decoding, and minimum-9-token training padding for MLX 0.32's
  attention backward kernels.
- **`megatron` (`engines/megatron`, `config/worker-megatron.toml`)**: production NVIDIA
  CUDA trainer on `Megatron-Core 0.21` + `Megatron-Bridge 0.8` + `Transformer Engine
  2.22` (Python 3.12, ADR 0019, [docs/gpu.md](docs/gpu.md)). Wraps frozen dense, hybrid
  Gated DeltaNet + gated-attention VLM (e.g. Qwen3.8-27B), and packed 3-D MoE + PLE (e.g.
  Qwen4-35B-A3B) bases with `MultiLoRA` (including `output_layer`), keeps FP32 master
  weights and AdamW moments in host RAM behind an LRU pool of GPU slots, keeps at most
  one active FP32 gradient slab resident in VRAM across back-to-back `forward_backward`
  RPCs for the same model (flushing asynchronously to CPU on `metrl-d2h` at `optim_step`,
  `forward`, or tenant switch), decouples CPU
  AdamW (`metrl-optim`) and CPU export/checkpoint I/O (`metrl-io`) from GPU
  `ComputeThread`, overlaps paced async D2H/H2D transfers on dedicated CUDA streams,
  uses per-pack adaptive selective activation checkpointing across all Megatron
  bases (`AdaptiveRecompute` in `recompute.py`, with single-GPU OOM
  self-calibration) plus host-RAM checkpoint boundary offloading and token-chunked MoE
  MLP (`offload.py`), alongside `single_slot.py` (`TE grouped_tensor` /
  `torch._grouped_mm`, `EP=1` dispatcher bypass, sync-free GDN/QSA THD paths held across
  backward recomputation, async PLE
  prefetch and Linux `memfd_create` PLE sharing plus `Qwen4ChunkedOps` explicit
  `inplace_no_grad()` / CP-bypass chunking in `qwen4.py`), `fusions.py`
  (Megatron/TE built-in fusions, 64-bit Triton kernels for Qwen4 HyperConnection `_inject`
  and grouped RMSNorm, plus startup-warmed `@torch.compile` non-GEMM kernels), `qsa.py`
  (sync-free Qwen4 QSA block selection and deterministic `O(L * budget)` Triton
  block-sparse attention), `routing.py` (MoE R3 `RouterReplay` under `REPLAY_FORWARD`
  with separated replayed/plain THD packs), `kl0_moe.py` / `kl0_gdn.py` (opt-in `kl0 = true`
  bitwise train-inference parity sharing Triton grouped GEMM, GDN, and QSA forward kernels
  from `metrl.kl0` and base validation from `metrl.worker.hf.validate_kl0_base`), and
  `warmup.py` (startup kernel and
  collective warmup before `/ready`), supports optional THD packing (`pack_max_tokens`)
  and sync-free chunked unembedding, and exchanges PEFT `AdapterWeights` in `bfloat16`
  (keeping `save_state` / `load_state` in FP32). Launching via
  `torchrun --standalone --nproc_per_node=N -m metrl.worker` activates SPMD
  data parallelism (`spmd/`) and dynamic contiguous Context Parallelism (`spmd/cp.py`,
  `cp_min_tokens`, default `65536`, on supported mRoPE QSA + GDN + PLE models up to 1M
  tokens on 4 GPUs) with zero Rust control-plane
  changes (`Engine.follower`/`close` hooks): rank 0 serves gRPC and drives follower ranks
  over an authenticated TCP `SpmdBus`, `FrozenBaseSharder` shards frozen decoder-layer
  weights `1/W` with 1-layer overlapped `all_gather_into_tensor` prefetch, and ZeRO-2
  GPU-sharded FP32 LoRA AdamW executes `optim_step` on GPU over NCCL while keeping
  `TrainingState` checkpoints portable between 1-GPU and N-GPU workers (`tp = pp = ep = 1`).
- **`sglang` (`engines/sglang`, `config/worker-sglang.toml`)**: production NVIDIA CUDA
  sampler on `SGLang 1.0.1` (Python 3.12, ADR 0019, [docs/gpu.md](docs/gpu.md)). Runs
  directly on `uvloop` for continuous batching across orgs, manages in-memory dynamic
  LoRA adapters in a reference-counted LRU cache (`load_lora_adapter_from_tensors`,
  fusing Gated DeltaNet `in_proj_qkv` + `in_proj_z` into `in_proj_qkvz`), defaults to
  `lora_backend = "csgmv"` (auto-pairing `moe_runner_backend = "lora_triton"` with
  `triton_v2`), adds Qwen4 external LoRA + FP32 router parity, supports opt-in MoE R3
  expert recording (`routing_replay = true`, persisted to
  `orgs/{org_id}/routing/{sequence_id}.bin`) and opt-in bitwise train-inference parity
  (`kl0 = true`, via `kl0/{hooks,lora,moe,gdn,qwen4}.py` sharing `metrl.kl0` Triton
  kernels and `metrl.worker.hf.validate_kl0_base`), aborts requests via
  `await ctx.wait_cancelled()`, and supports prompt/sample/top-K/target prompt logprobs
  (up to 256 unique targets; `prompt_alt_tokens_k > 0` returns a user error).

## Tenancy and admission

The org is the isolation boundary: `org_id` on every tenant row and query,
`orgs/{org_id}/` on every tenant object key (beside the root `cluster` marker), and 404
across orgs. Shared cluster rows
(`workers`, `servers`, `cluster`) have no `org_id`; CDC, lease renewal, sweeps, and
operator CLI commands operate across orgs without tenant access. API keys are stored as sha256 hashes
and cached via CDC (`metrl-server key create|list|revoke`); keys are validated before
reading request bodies. Body limits return 413 above 256 MiB for `forward_backward`, 32
MiB for `asample`, and 2 MiB elsewhere.

Org quotas live on `orgs` and replicate via CDC (`metrl-server org set-quotas --org <org>
[--weight <n>] [--max-models <n>] [--max-pending-per-model <n>]
[--max-sampling-inflight <n>]`; omitted flags reset to their defaults, removing omitted
limits). Exceeding a quota fails early with 429:

- `max_models` (unlimited by default): live non-ended models with a live session
  (retries pass; ended read-only models do not count).
- `max_pending_per_model` (64): pending tasks of a model excluding `applied + 1`.
  `/client/config` disables `parallel_fwdbwd_chunks` so split chunks arrive in seq order.
- `max_sampling_inflight` (unlimited): unfinished org samples, split evenly across live
  servers (rounded up).

Pending training requests answer 408 `paused_capacity` while no live trainer serves the
base revision and `active` otherwise (`paused_rate_limit` is never sent).

Workers are shared across orgs. Each worker runs at most `max_engine_calls` calls
concurrently; excess calls wait in per-org queues scheduled by smooth weighted round
robin over `orgs.weight` (passed by servers on every call), with credit bounded to twice
the total waiting weight. Training calls hold a gate place only around engine execution,
not during object I/O. Samplers check `Sampler.has_adapter` and deduplicate uncached
adapter downloads across concurrent misses in Rust (weakly referenced so nothing pins
memory afterward) before taking a gate place. A sample cancelled while queued releases
its place immediately; one already inside the engine keeps its place until the engine
returns.

## Configuration and local runs

`config/server.toml` and `config/worker*.toml` provide defaults overridden by `METRL_`
environment variables (`__` separates nested keys, e.g. `METRL_HTTP_ADDR`,
`METRL_ENGINE__NAME`). Secrets come only from the environment. Ports: server `7580` HTTP,
`7581` gRPC (worker registration and peer RPCs; internal, unauthenticated; `peer_addr`
defaults to `grpc_addr` and is required when `grpc_addr` is a wildcard), `7582` system;
worker `7590` gRPC, `7591` system.

Local development commands (see `just --list`):

```sh
just setup
just db-reset                        # Postgres with a fresh schema
just dev                             # server on 7580 (HTTP) / 7581 (gRPC)
just worker                          # mock worker (config/worker.toml)
just worker config/worker-mlx.toml   # or MLX on Qwen3-0.6B (Apple silicon)
just key local                       # prints a tml-... API key for org "local"
just rl <key>                        # MLX RL acceptance on Qwen3-0.6B (scripts/rl_loop.py)
just cluster                         # 3 servers + mock worker + Caddy on 7580 in Docker
just cluster observability           # same + Grafana/Prometheus/Tempo on 3000
just down                            # stop cluster, Postgres, and RustFS (keeping data)
```

`just cluster` builds `server` (distroless) and `worker` (Python slim + venv) targets
from `docker/Dockerfile` and runs `migrate`, three servers, one mock worker, and Caddy on
`127.0.0.1:7580` (routing round-robin and skipping unhealthy replicas via
`/api/v1/healthz`). Both containers run as `uid 65532` on a read-only root filesystem
(with a `/tmp` tmpfs on servers for heap profiles) and check health via
`metrl-server health` / `metrl-worker health` against `/live`. CI builds and smoke-tests
both images on `ubuntu-latest`.

`just test` runs Rust unit/integration tests, `metrl-worker` shuttle concurrency tests,
and the Python Tinker SDK E2E and chaos suite (per-test cloned Postgres DB + isolated
RustFS prefix, injecting faults via Rust `fail` points and `METRL_MOCK_FAULT`; seeded
failures print `METRL_TEST_SEED`). `just test-mlx` runs Apple silicon MLX E2E,
`just test-gpu` runs engine unit tests (`engines/megatron/tests`,
`engines/sglang/tests`) plus disaggregated, SPMD, and KL0 E2E on CUDA (`tests/gpu/`,
[docs/gpu.md](docs/gpu.md)),
and `just specs` checks all TLA+ protocol specs with `everystate`.

## Observability

Each process's system port serves `/metrics` (Prometheus), `/live` (from port open
through drain), and `/ready` (200 only while ready: fresh CDC view for servers, latest
registration accepted for workers; 503 during shutdown). On Linux, servers also serve
`/debug/pprof/heap`. Histograms drain into buckets on scrape and every 5s. Metric labels
are restricted to `kind`, `role`, and `status` (`crates/common/telemetry/src/metric.rs`),
with known-label counters and task-duration histograms zero-initialized at startup and
background gauges (CDC lag, held samples, tokio runtime stats) sampled every 5s.

Both processes log to stdout via one `tracing` subscriber (`METRL_LOG` in `EnvFilter`
syntax, default `info`; `METRL_LOG_FORMAT=jsonl` for JSON lines). Workers route Python
`logging` and warnings into `tracing` under target `python` (e.g.
`METRL_LOG=info,python=debug`).

When `[telemetry] otlp_endpoint` (`METRL_TELEMETRY__OTLP_ENDPOINT`) is set to an `http://`
OTLP gRPC address, servers and workers export batched spans (flushing up to 5s on exit)
carrying `service.name` and `service.instance.id`. Entering API requests open a sampled
server span tagged with `metrl.org_id` (linking, not continuing, any caller W3C
`traceparent`), propagate `traceparent` over gRPC and `tasks.trace_ctx`, and wrap worker
engine calls and `ctx.span` phases under it. Spans that may outlive their trigger (such
as detached samples or timed-out worker calls) follow its trace context without keeping
the parent span open. `just cluster observability` runs `grafana/otel-lgtm` (Grafana on
`127.0.0.1:3000`, OTLP on `4317`) preloaded with `config/grafana-dashboard.json`.

## Operations

- **CPU profiling**: binaries retain frame pointers and line tables; `just profile`
  records `metrl-server` with `samply` on the `profiling` profile.
- **Memory profiling**: major in-memory holders (held samples, in-flight request bodies,
  CDC backlog) export byte gauges. On Linux, `metrl-server` uses jemalloc with heap
  profiling enabled and serves symbolized pprof snapshots at `/debug/pprof/heap`
  (`MALLOC_CONF`, e.g. `narenas:4`, tunes arenas). Continuous eBPF profiling is left to
  cluster deployment.
- **Control-plane benchmarks (`just bench`)**: release builds on real processes and the
  mock engine (`tests/bench.py`, ~300ms scenarios, median of 5 runs after 1 warmup).
  Measured on an Apple M5 Pro with Postgres 18.7 in OrbStack on 2026-12-10 (a single pass
  ran up to 44% slower; one `gate_orgs` pass took 756ms):

| Scenario | What it times | ms |
| --- | --- | --- |
| `train_round_trip` | 15 rounds of one model's `forward_backward` and `optim_step` (auto checkpoints included), one server | 304 |
| `task_delivery` | log-to-dispatch wait of 200 tasks sent one at a time through 3 servers, summed by the owner | 269 |
| `cross_server_sample` | 76 samples one at a time through 3 servers, most read from another server than the one that took them | 309 |
| `lease_renewal` | one renewal round of a server that owns 13,000 models | 352 |
| `gate_orgs` | 4 orgs × 2 models × 9 rounds at once, on a worker that runs one engine call at a time | 341 |

Lease renewal grows super-linearly with models owned per server (204ms at 10,000, 392ms
at 15,000), and a round exceeding the 2s renewal timeout fences the server.

- **60-minute cluster soak test**: drove the 3-server + 1-mock-worker Compose cluster on
  the same host (2 orgs × 3 models; each round: `4 × 256` token `forward_backward`,
  `optim_step`, 8 samples; new sampler every 15s, save every 5m, new client from save
  every 10m; 1m sweeps, 5m result TTL; ~21,400 rounds and 171,000 samples with zero
  errors). Median server `RssAnon` in MB across the 3 servers and 5-minute windows:

| Allocator | Start | 20 min | 40 min | 60 min | 10 min idle |
| --- | --- | --- | --- | --- | --- |
| glibc malloc | 3 | 40 | 75 | 100 | 103 |
| jemalloc | 10 | 48 | 53 | 62 | 52 |

The gauged total stayed near 1.9 MB and live heap profiles measured 9–20 MB. glibc kept
freed pages across 21–23 arenas, whereas jemalloc returned freed pages after 10s
(`narenas:4` reduced 20-minute RSS by 18% and `narenas:1` by 31% vs the default).

## Known limitations

- **Training API**: `stable_reinforce`, server-side custom losses
  (`create_custom_loss` / `loss_fn="custom"`), output-head losses, full fine-tuning, and
  optimizers other than AdamW are not implemented.
- **Security and transport**: TLS to Postgres and authenticated worker registration /
  peer gRPC are not implemented yet.
- **Sampling state**: a server restart loses the in-memory sample results it holds;
  `max_sampling_inflight` is split evenly across live servers, so uneven load balancing
  can trigger 429 below the org total; a sample retried on another server runs under a
  new request ID.
- **Uploads and storage**: up to 16 unfinished external uploads per org (up to 5 GiB each
  for 1h) do not count against `max_storage_bytes` until finished.
- **Clock skew on swept IDs**: request IDs carry the submitting server's wall clock, so
  wall-clock skew between servers can turn a 400 for a swept request into a 404 during
  the skew window.
- **Checkpoint delete idempotency**: `DELETE` of a named checkpoint returns 404 on a
  retry after a lost 204.
- **Submission-time rejections**: training requests rejected before inserting into the
  task log (invalid save name, TTL, size cap, or unparsable body) do not write a failed
  row, so later seqs wait the 10-minute gap timeout.
- **Scale boundaries**: lease renewal rewrites and re-ranks every active model a server
  owns (~350ms at 13k models per server); ended released models stay excluded via
  `models_active`.
- **Worker fairness**: an org with only one call in flight at a time receives less than
  its weighted share against an org with a deep queue because admitted calls run first.
- **GPU model/context parallelism**: `engines/megatron` scales single models via SPMD
  data parallelism (`DP = WORLD_SIZE` with frozen-base layer sharding and ZeRO-2 GPU
  AdamW, `tp = pp = ep = 1`) plus dynamic contiguous `CP = WORLD_SIZE` (`cp_min_tokens`)
  on supported mRoPE QSA + GDN + PLE models, leaving TP/PP/EP > 1 (and CP on non-QSA
  models) to later phases; `engines/sglang`
  rejects `prompt_alt_tokens_k > 0` and keeps base EOS tokens active even when explicit
  token-ID `stop` lists are provided. See [docs/gpu.md](docs/gpu.md).
