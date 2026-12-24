# Architecture

Metrl is an RL orchestration layer that serves the Tinker HTTP API. Rust servers own the
API, scheduling, tasks, and execution history. Python engines own compute and memory
state. The task log makes training recoverable; user saves are durable snapshots.

## Current implementation

The runnable slice is token-only sampling of bases and saved adapters, and LoRA training,
on the mock engine, and on the MLX engine on Apple silicon, through
the real Tinker SDK: HTTP → Rust server → task log in Postgres → model actor → gRPC
worker → PyO3 → async Python engine → protobuf or JSON future result.

- Control plane: Postgres holds orgs, API keys (sha256 only), workers, models, and
  tasks. Each server follows org quotas, keys, workers, and tasks through CDC into an
  in-memory view, so changes apply without restarts. All server SQL is in
  `crates/meta/sql/`; test SQL is in `tests/sql/`.
- Workers: a worker registers with the first reachable server in `servers`; the server
  confirms the worker answers `Describe` at its address before recording it. Every
  server dials that address from its own host, so servers reject wildcard addresses such
  as `0.0.0.0`, and loopback addresses unless their gRPC port listens on loopback; a
  worker bound to a wildcard address must set `advertise_addr`. Workers re-register
  every 10s (extending `alive_until` by 30s without rewriting `bases`), and every
  second while no server accepts them. Each server's view judges worker and server
  liveness on its local monotonic clock from each row change's arrival time (using
  remaining lifetime at the Postgres commit or scan, never comparing Postgres wall time
  against the local wall clock), so clock skew or a lagging view neither drops live
  processes nor revives expired ones. A worker whose liveness deadline passes stops
  receiving traffic, no longer blocks other revisions or limits from registering, lets
  its models recover on other trainers and ended models finish releasing, and has its
  row swept after 10 minutes. On SIGINT/SIGTERM a worker
  unregisters, keeps serving for 1s while the removal reaches every server, then lets
  requests in flight finish for up to 30s; a second signal exits at once. Sampling ranks
  the registered workers that serve the base by rendezvous hashing over the checkpoint
  id, or the sampling session on a bare base (so every server agrees on order and a
  joining or leaving worker moves only its own keys), and picks the highest-ranked
  worker below its bounded concurrent share, preserving rank-1 adapter cache affinity
  with a `1.25×` slack over fair share while an adapter stays below its affinity floor
  (cluster-wide 16, capped by each worker's `max_engine_calls`) and tightening to exact
  fair share once hot so single-LoRA rollouts spill evenly across lower-ranked replicas
  in deterministic order. Each request names the chosen worker, so a different process
  at that address
  rejects it. Before taking a worker gate place,
  the worker asks `Sampler.has_adapter` whether the adapter is cached and preloads a
  miss once across concurrent misses, dropping its reference once those calls finish; it
  gives the engine an `Adapter` whose `key` is the checkpoint's immutable prefix and
  whose `load()` returns those weights (or downloads and decodes on a fallback miss),
  and engines cache loaded adapters by key.
- Sessions: sessions, sampling sessions, and clone counters are in Postgres
  (`sessions`, `samplers`, `sampler_clones`, not published), so any server answers for
  them. A session expires an hour after its last heartbeat. A server extends a session
  when it answers a heartbeat for one it does not hold in memory, then holds it there
  until 5 minutes pass without a heartbeat and extends it every 30s while heartbeats
  come. A heartbeat is answered from memory only while this server extended the session
  within 55 minutes, so when extensions keep failing it extends the session itself or
  fails. Holding a session for 5 minutes keeps the extensions batched behind a balancer
  that spreads a client's heartbeats over many servers. `create_session` persists
  `tags`, `display_name`, `user_metadata` (up to 4 KiB), and `sdk_version` in
  `sessions`, and `ServiceClient.close()` ends its session at once with
  `POST /api/v1/sessions/{id}/finish`, recording its client finish reason and detail
  first-wins; finishing an ended session succeeds until a sweep deletes it (after 10 minutes),
  so a retried finish does, and `RestClient` session queries (`GET /sessions`,
  `GET /sessions/{id}`, `POST /sessions/search`) continue to show an ended session during
  that 10-minute retention window until the sweep deletes its row. Heartbeats for an ended session, and models, sampling
  sessions, and training tasks created on it, answer 410, which stops the SDK's
  heartbeats. Another server holding the session in memory answers its heartbeats as
  live until it forgets it, about 5 minutes after the finish; models and sampling
  sessions created on it there still answer 410, since their inserts check the session
  in Postgres. An ended session's models end at their owner's next renewal (Ownership
  and recovery). A sampling session is keyed by its session and
  `sampling_session_seq_id`, so a retry on any server gets the one the first call
  created. One on a named checkpoint keeps the files the path named then, even after
  the name is deleted or replaced, and sweeps keep them while it lives. Cloned sampling
  clients (`get_sampler_handle` / `from_sampler_handle` or pickle) call
  `POST /api/v1/join_sampling_session` (`sample_join_sampling_session: true`) to
  allocate a monotonic `client_counter` (≥ 1; 0 is the original client) in
  `sampler_clones`, valid for both live `samplers` rows and unexpired `kind = 'sampler'`
  checkpoints (named or unnamed), so clones never collide on `seq_id`. Each org holds at most 1024 live
  sessions and 1024 sampling sessions on them.
- Sample results are in the memory of the server that took the sample, isolated by
  org. A sample's request id is a version 8 UUID that carries the millisecond and
  that server's tag, so any server knows whom to ask: it waits on the holder through
  peer `GetSampleResult`, which holds the call until the sample finishes or the poll
  ends. Each server records its tag and peer address in `servers`, published, renews
  the row every 10s for 30s, and deletes it on shutdown. A holder is gone when it has
  no live row, or when its address refuses connections or is answered by a process
  that did not issue the id, as after a crash and restart; its samples then answer 410
  and the SDK samples again. Transient sampling worker failures (worker crash, broken
  stream, worker restart, or no live worker for the base) likewise end as 410 so the SDK
  resubmits onto a live worker, while internal engine failures return a redacted server
  error. `POST /api/v1/cancel_future` (`sample_cancel_enabled: true`)
  routes by sample tag through peer `CancelSample`, cancels the holder's wait (freeing
  queued worker gate places immediately), and sends cooperative `WorkerService::CancelSample`
  so an active engine exits between decode steps; it is idempotent once finished or gone,
  returns 404 for unknown or cross-org live samples, and 400 for training ids.
  `POST /api/v1/retrieve_futures` (`sample_use_retrieve_futures: true`) long-polls one
  completion queue per `(org, sampler, cloned_sampler_id)` on its rendezvous-hashed home
  server, replicates `Started` to up to two remote ranked peers (replication factor 3
  alongside the holder, tolerating two simultaneous server failures), hydrates from live
  peers and probes remote holders every second on failover so killed holders emit `failed`
  without Postgres writes, marks queues unhydrated on empty non-zero poll timeouts as a pull
  safety net, and fans out `DropSamples` for up to 4096 acknowledged `retrieved_request_ids`
  per poll to free held payloads at once (samples that expire after a `retrieve_future` read
  or cancel without a `retrieve_futures` ack batch-clear their original backup entries in
  the periodic observe sweep, avoiding per-read RPC overhead and 1-hour backup leaks).
  Retrying the same sampling session and sequence on the same server returns the same
  request; changed inputs return 400. Results expire one hour after submission, or 60s
  after a finished result is first read; then they are gone (410). The holder judges an
  id it no longer holds by its age, as tasks are: 410 once it is a minute old, before
  which no sample expires, and 404 before. Another org gets the same answer as for an
  id no org has. Each org holds at most 1024 samples per server.
- Sampling options: `max_tokens` (≥ 1, or omitted/null to generate up to the base's
  remaining `max_context_length - len(prompt)`, answering 400 if the prompt leaves no
  room), `num_samples` (1–16), `seed`, `temperature`
  (≥ 0), `top_k` (-1 or ≥ 1), `top_p` (0, 1], `stop` (at most 64 strings or token ids),
  `prompt_logprobs`, `prompt_logprobs_last_n` (requires `prompt_logprobs`, 1 to
  `len(prompt) - 1`, restricting both `prompt_logprobs` and `topk_prompt_logprobs`),
  `topk_prompt_logprobs` and `topk_sample_logprobs` (up to 1024, capped at 1,000,000
  cells across prompt or generated tokens using the resolved `max_tokens`; unscored or
  padded
  cells carry sentinel `(0, -99999.0)`), `target_prompt_logprobs` (int64
  `[len(prompt) - 1, K]`, dense with `-1` skips up to 2,000,000 cells or sparse CSR
  with strictly increasing row columns up to 1,000,000 entries, returning float32 with
  the same shape and layout), and `prompt_alt_tokens_k` (up to 1024; draws `k`
  independent tokens with replacement at `temperature` for positions `1..len(prompt)`
  and returns their model logprobs), each taking Tinker's default when left out or null,
  with a nonempty prompt of nonnegative token IDs that, with `max_tokens`, fits the
  base's `max_context_length` as `get_server_capabilities` reports it. Other values
  return 400, as does `record_stability_info: true`. Sampled logprobs are under the
  distribution the token was drawn from, after temperature, `top_k`, and `top_p`; prompt,
  top-k, target, and alternative-token logprobs are under the model's raw `log_softmax`.
  An engine's rejection, such as a string stop on the mock, fails the future as a user
  error with the engine's message.
- Mock sampler: a fake language model over token IDs below 256 whose logits follow from
  the weights (base name, or adapter digest) and the tokens before. A seed reproduces
  samples, and no seed draws a fresh one. It has no tokenizer and no end-of-sequence
  token, so only token-id stops end a sequence early, and prompt logprobs need prompt
  IDs below 256. Like every sampler, it keeps the `cached_adapters` (`worker.toml`,
  default 8) most recently used adapters, and requests that arrive while one loads wait
  for that load.
- Task log: every server renews its model leases every 3s and runs one actor per owned
  model; it stops all of them when no renewal was sent for 7s, and its next renewal
  advances `models.generation` even if its lease has not lapsed yet, fencing any write
  still in flight from those stopped actors. A model belongs to the
  live server in `servers` it ranks first for (rendezvous hashing, computed in the
  renewal). A server takes a free or expired lease only when it ranks first among the
  servers other than the lease's last owner, which counts only when it is the server
  renewing, or when the lease has been free for one TTL, as when the server it ranks
  first stopped with its row still live. An owner hands a model that ranks another live
  server first to that server, and runs it until that server takes it; the trainer keeps
  the model's state, so the new owner binds without replay. On shutdown a server
  releases its leases, so its models move within one renewal; its system port, gauge
  sampling, sweeps, and session heartbeats run until its API and models have drained,
  and it waits for them to stop before it exits. A server whose view is stale (30s
  without a heartbeat) renews nothing, so its models move to a server whose stream
  works. Every fenced write and trainer record is bounded by 5s. An actor runs
  `scheduler::model` over the tasks CDC delivers. When binding a new or replacement
  trainer, it merges every `models.worker_id` row still held in Postgres (including
  ended models waiting for `Release`) with this server's in-process trainer claims
  (keyed by model id with lease generation and a monotonic drop token, preventing
  double-counting and concurrent `Bind` collisions on the same server while
  overlapping cross-server `Bind`s break ties by rendezvous rank), picks the live
  trainer serving the base with the fewest bound models (breaking ties by rendezvous
  rank for the model id), binds it, records it in `models.worker_id`, sends `Execute`
  for `applied + 1`, and commits the outcome and `applied` fenced by generation.
  Workers report their idle held
  `(model_id, generation, worker_epoch)` tuples on every registration and drop any that
  the server finds deleted, ended, or superseded on another trainer (either in a newer
  generation or at a newer `worker_epoch` within the same generation), cleaning up
  orphaned state from an in-flight `Bind` or same-generation trainer switch. Workers keep
  each model's last response, so an owner that repeats a seq after a takeover gets the
  earlier result instead of a second step; the owner binds before it checks storage, so a
  save the trainer already ran keeps its outcome even if storage changed. When object
  uploads or database retries age past `UPLOAD_FRESH` (`MIN_GRACE / 4 = 150s`), workers
  restart multi-file uploads from the first file or refresh stale kept outputs so a sweep
  cannot delete part of a prefix before its row commits; pooled Postgres connections set a
  30s server-side `statement_timeout` (raised to 300s on dedicated sweep connections) so a
  client-timed-out write cannot linger in Postgres past `sweep.grace`. After every 20th
  optimizer step since the last one, the owner has the trainer write an auto checkpoint
  (`Checkpoint`, outside the log) and records it in `auto_checkpoints`, keeping the
  newest 2; the worker keeps the saved checkpoint until the next task runs, and the
  owner retries transient call failures (including a call that outlasts the 30s timeout)
  and database errors while the trainer stays registered, so a slow save finishes and
  records instead of timing out again. When the recorded trainer is no longer
  registered, the owner binds another
  one with the newest auto checkpoint, or the model's source or seed before the first,
  and that trainer drops any state it still held for the model; `Bind` answers with the
  last seq the trainer's state reflects, and the owner sends every applied task after it
  again with `replay` set, skipping saves and failed tasks. If tasks to replay were
  already swept past the trainer's seq, replay checks Postgres and rebinds from the
  newer auto checkpoint. A replay writes no output
  and records nothing; a replayed task that fails drops the trainer's state and fails
  the task being dispatched, and the next task's Bind rebuilds the state.
  Forward-backward inputs and outputs are Tinker protobufs in the object store; the
  worker decodes them into `TensorData`, which crosses to Python through the buffer
  protocol.
- Mock trainer: `cross_entropy` (`target_tokens`, `weights`, 1-D `(N,)` or 2-D `(N, K)`
  top-K distillation, dense or sparse CSR), `importance_sampling`, `ppo`
  (`clip_low_threshold=0.8`, `clip_high_threshold=1.2`), `cispo` (`0.0`, `4.0`, detached
  clipped ratio), `dro` (`beta=0.05`), and `gspo` (`sequence_ratio_mask`, `1 - 3e-4`,
  `1 + 4e-4`, reporting `gspo_sequence_log_ratio:mean` and `gspo_clipped_fraction:mean`),
  returning `logprobs` and `loss:sum` and rejecting extra `loss_fn_inputs` or unknown
  `loss_fn_config` keys. Logprobs come from the mock sampler's language model under the
  adapter the trainer would save, so on-policy logprobs match the sampler's and every
  importance ratio is 1; targets must be below 256. `optim_step` returns
  `state_hash:unique`, a digest of every applied step, so tests can tell whether each
  step applied exactly once.
- MLX engine (Apple silicon): loads each base with `mlx_lm` once for both roles; its
  revision is a digest of the loaded weights and config, and its `tokenizer_id` is the
  Hugging Face repository it loaded, or the name for a local directory. LoRA of rank up
  to 64 wraps every attention (`q_proj`, `k_proj`, `v_proj`, `o_proj`) and MLP
  (`gate_proj`, `up_proj`, `down_proj`) linear and the unembedding (`lm_head`, or a tied
  embedding only as the output projection), tagged by group (`attn`, `mlp`, `unembed`),
  and each model trains the subset selected by `train_attn`, `train_mlp`, and
  `train_unembed`, scaled by 32 / rank as in Tinker, with AdamW (bias-corrected, global
  grad-norm clipping); supports all six built-in losses (`cross_entropy` 1-D/2-D,
  `importance_sampling`, `ppo`, `cispo`, `dro`, `gspo`) and `loss_fn_config` as on the
  mock, with logprobs in float32. All models share the resident base: each call installs
  its own low-rank deltas first and clears deltas on unselected layers. Sampling decodes all samples of a
  request as one batch over the prompt's KV cache; without `stop` it ends at the
  tokenizer's end-of-sequence tokens, and stop strings end a sequence once its decoded
  completion contains one. Inputs shorter than 9 tokens are padded for training, since
  MLX 0.32's short-query attention kernels have no backward pass. Backward passes enable
  layer activation checkpointing (`mx.checkpoint`) across transformer blocks, and
  sequences longer than 512 tokens score and backpropagate through the unembedding in
  512-token chunks (skipping chunks whose loss cotangent is zero) so float32 logits stay
  bounded in memory.
- GPU engines (NVIDIA CUDA, ADR 0019): disaggregated trainer and sampler workers in
  separate Python 3.12 environments (`scripts/install_megatron.sh`,
  `scripts/install_sglang.sh`, `docker/Dockerfile.{megatron,sglang}`), sharing
  `metrl.worker.hf.inspect_hf_base` so both sides report byte-identical `Base`
  descriptors (`revision`, `arch`, `tokenizer_id`, `max_context_length`,
  `max_lora_rank`, `lora_modules`):
  - `engines/megatron` (`config/worker-megatron.toml`): trainer-only worker built on
    `Megatron-Core 0.21` + `Megatron-Bridge 0.8` + `Transformer Engine 2.22`. Wraps the
    frozen base — dense, hybrid Gated DeltaNet + gated-attention VLMs (such as
    Qwen3.8-27B with nested `text_config`, M-RoPE, and `mtp_num_layers = None`), and
    packed 3-D MoE models (such as Qwen4-35B-A3B `qwen4_moe` via `qwen4_exp` bridge
    aliases, host-RAM offload of the frozen 38 GiB PLE n-gram table with async
    `metrl-ple` pinned H2D prefetch overlapping Layer 0, and
    `MultiLoRAGroupedExpertLinear` with `moe_permute_fusion = false` at wrap time and aux
    loss disabled) — with `MultiLoRA` (including `output_layer` when `unembed_lora = true`),
    keeps FP32 master LoRA weights and AdamW moments per tenant in host memory swapped
    into an LRU pool of GPU slots (with double-buffered 64 MiB pinned H2D weight
    staging, background H2D weight prefetch on a dedicated CUDA stream from
    `metrl-optim` when `gpu_slots >= 2` and single-active-slot routing isolates slot
    reads, flat GPU gradient slabs, paced 32 MiB `inflight = 1` async pinned D2H on a
    dedicated CUDA stream and `metrl-d2h` thread up to 4 GiB / staged D2H above 4 GiB,
    and flat global grad-norm clipping in `transfer.py`), accelerates
    single-GPU (`tp=ep=1`) layers via `single_slot.py` (single-active-slot
    `MultiLoRA` scaling on the rank-`r` intermediate, `TE grouped_tensor` MoE LoRA,
    hybrid `TE grouped_tensor` / `torch._grouped_mm` packed frozen base, `EP=1` identity
    `sort_chunks_by_idxs` dispatcher bypass with GPU-resident `tokens_per_expert`,
    sync-free GDN THD `_resolve_cu_seqlens`, and `QSAIndexer` THD `max_seqlen_q` skip)
    and post-wrap non-GEMM operator fusions via `fusions.py` (built-in Megatron/TE
    `bias_activation_fusion`, `moe_router_fusion`, and single-slot post-wrap
    `moe_permute_fusion` across per-layer configs, plus per-instance `@torch.compile`
    with token-dim-only `mark_dynamic(0)` for Qwen4 HyperConnection `_inject`/stream mix
    and GDN fused RMSNorm+sigmoid), disables PyTorch's
    uninitialized-buffer NaN fill while keeping deterministic CUDA kernels, supports all
    six built-in losses, `lora_layers`, optional variable-length THD microbatch packing
    (`pack_max_tokens`, with host-precomputed `PackedSeqParams.seq_idx`), and sync-free
    single-backbone chunked unembedding backward (host-side active-token masks, GPU FP64
    loss accumulation, and batched scalar/logprobs readback) with GPU microbatch gradient
    accumulation above `score_chunk_size`, masks `linear_attn` `in_proj_b`/`in_proj_a`
    rows to zero before CPU transfer, and exports PEFT `AdapterWeights` in `bfloat16`
    (accepting both `bfloat16` and `float32` on import) with
    GQA QKV interleaving (including `provider.attention_output_gate`), packed 3-D MoE
    expert tensors (`[num_experts, r, in]` / `[num_experts, out, r]`), and contiguous
    `linear_attn` fusion (Phase 1 is single-GPU `tp=pp=ep=1`).
  - `engines/sglang` (`config/worker-sglang.toml`): sampler-only worker built on
    `SGLang 1.0.1`. Runs requests directly on `uvloop` for continuous batching across
    orgs, caches in-memory LoRA adapters (`load_lora_adapter_from_tensors`, fusing
    shared-`lora_A` `linear_attn` `in_proj_qkv`+`in_proj_z` into `in_proj_qkvz`) in a
    reference-counted LRU cache, defaults to `lora_backend = "csgmv"`, enables
    `disable_shared_experts_fusion` on MoE bases, and auto-pairs
    `moe_runner_backend = "lora_triton"` when `lora_backend = "triton_v2"` is configured
    without an explicit MoE runner (rejecting mismatched `lora_*` / `triton_v2` pairings
    and `enable_lora_overlap_loading = true`). On `qwen4`/`qwen4_moe`/`qwen4_exp` bases,
    it registers an external `Qwen4ExpForConditionalGeneration` subclass that adds LoRA
    hooks, disables non-deterministic `fused_hc_mix` GPU atomics and BF16-mode
    `kv_fp4_quant` round-trips, and computes MoE router logits in FP32 to match
    Megatron; forwards `CancelSample` through `await ctx.wait_cancelled()` to
    `tokenizer_manager.abort_request`, and supports prompt/sample logprobs, top-K
    logprobs, and target prompt logprobs (up to 256 unique targets;
    `prompt_alt_tokens_k > 0` returns a user error).
- Training API: a model's id is Tinker's `{session_id}:train:{model_seq_id}`, which the
  SDK also derives itself, so a retry with the same session and `model_seq_id` finds the
  model the first call created, even on another server. `create_model` checks the base
  and rank against a registered trainer, stores the model with a request id of its own
  and its `user_metadata` (up to 4 KiB, also on `load_weights`),
  and answers with that request as a finished future. It takes LoRA on any non-empty
  subset of `train_unembed`, `train_mlp`, and `train_attn` (each defaulting to true as
  in Tinker, validated against the base's `lora_modules` groups and persisted across
  models, checkpoints, and uploads) and AdamW. `forward_backward` (also `forward`)
  accepts uncompressed or `Content-Encoding: zstd` protobuf bodies
  (`proto_compress_fwdbwd: true` in `client/config`, bounded to 256 MiB both on the wire
  and decompressed) and `optim_step` append to the task log as described in Training
  path; a datum longer than the base's `max_context_length`, or with provenance spans,
  which no engine reads, and a request with head losses (Tinker 0.43) fail their task as
  a user error, and `adam_params` fields left out take Tinker's defaults. `get_info` and
  `retrieve_future` read Postgres or the view; when `retrieve_future` sets
  `allow_metadata_only: true`, completed protobuf responses larger than 64 KiB
  (`ForwardBackward` and `Sample`) answer with `{"status": "complete_metadata",
  "response_payload_size": <bytes>}` first without fetching the object or shortening a
  sample's read TTL, so the SDK can acquire its response-byte budget before requesting
  the payload with `allow_metadata_only: false`. The mock base reports the
  `Qwen/Qwen3-0.6B` tokenizer so that SDK tokenizer calls work, and LoRA rank up to 64.
- REST queries: `GET /training_runs`, `GET /training_runs/{model}`,
  `GET /training_runs/{model}/checkpoints`, `GET /checkpoints`,
  `POST /checkpoints/search`, `GET /sessions`, `GET /sessions/{id}`, and
  `POST /sessions/search` read the caller org's rows from Postgres newest first. Offset
  endpoints read counts and rows under a `REPEATABLE READ` read-only snapshot; search
  endpoints use microsecond keyset cursors `(created_at, id)` over live named
  checkpoints and sessions, reporting `owner` as `org_id` and ignoring `project_id` /
  `project_ids` since Metrl has no projects. `GET /sessions/{id}` lists both explicit
  `samplers` rows and live unnamed sampler checkpoints of that session.
- Sampler saves: `save_weights_for_sampler` is a task. The trainer writes
  `adapter_model.safetensors`, `adapter_config.json`, then `manifest.json` under
  `orgs/{org}/models/{model}/sampler_weights/{request}/g{generation}/`, and the owner
  inserts the `checkpoints` row in the statement that commits the outcome. A named save
  answers with `tinker://{model}/sampler_weights/{name}`, and a name already used by the
  model fails the task as a user error. An unnamed save answers with the checkpoint's id
  as a sampling session; its `ttl_seconds` defaults to and is capped at 24h, since
  Tinker treats it as backing one sampling client and RL loops make one per step.
  `create_sampling_session` and `asample` find a checkpoint in the view, or in Postgres
  when the view lags a save that `retrieve_future` already answered from Postgres.
  `GET /samplers/{id}` answers with the session's base model and, for a named save, its
  `tinker://` path; the SDK calls it when it creates a sampling client from a path.
- Inflight saves: an unnamed save with `kind: "inflight"` is a checkpoint like any
  other, marked `inflight`, and refuses `ttl_seconds`. Its sampling session samples the
  newest inflight save of the model that the receiving server's view holds, if newer
  than its own, so a session never samples weights older than the ones it was created
  on, and each server moves it once its view applies the save. Every save's session is
  new, and engines keep no KV cache across samples, so sessions share no cached state.
  A sample keeps the adapter it started on, and its retry returns its request even after
  the session moved. Snapshot sessions never move. A session lives as long as its own
  save, 24h; files of superseded saves stay until then.
- Training saves: `save_weights` is a task. The trainer writes `weights.safetensors`,
  `optimizer.safetensors`, then `manifest.json` under
  `orgs/{org}/models/{model}/weights/{request}/g{generation}/`, and the owner records a
  `training` checkpoint as for sampler saves; training and sampler checkpoints are
  named apart. It answers with `tinker://{model}/weights/{name}`. A taken name fails
  the task unless the save sets `overwrite`, which replaces the row. `load_weights`
  takes `session_id` and `model_seq_id`, as `create_training_client_from_state*`
  sends it; Tinker 0.41 dropped loads into an existing model, so `model_id` and
  `seq_id` address none. It creates the model on the checkpoint's base and rank and
  records the checkpoint's files as the model's source; the first trainer to bind the
  model loads them, with or without the optimizer state, instead of initializing from
  the seed, so a later save over the name does not change it. As in Tinker 0.42, it
  also loads sampler and external weights checkpoints, as weights alone with a fresh
  optimizer (`Trainer.load_adapter`); asking for their optimizer state is 400.
  `weights_info` reports a checkpoint's base, rank, and `train_unembed` / `train_mlp` /
  `train_attn` flags. Samplers never read training
  checkpoints. A save's name holds at most 128 bytes and its `user_metadata` at most
  512 bytes of JSON, so its task and checkpoint rows stay inline (0009).
- External weights: `save_weights_external` is a task that writes the files of a
  sampler save under
  `orgs/{org}/models/{model}/external_weights/{request}/g{generation}/` and records a
  named `external` checkpoint, `tinker://{model}/external_weights/{name}`.
  `GET /training_runs/{model}/checkpoints/{kind}/{name}/external_weights_urls` of an
  external weights checkpoint answers with URLs signed for an hour to download
  `adapter_model.safetensors` and `adapter_config.json`. `tinker checkpoint download`
  of another kind loads it into a new model, exports that to a temporary checkpoint,
  renews its ttl with `PUT /training_runs/{model}/checkpoints/{kind}/{name}/ttl`, and
  deletes it.
  `external_weights_upload_start` checks the base, rank, LoRA layer selection, storage
  limit, and per-org unfinished upload limit (16), records an `uploads` row, and answers
  with a URL signed for an hour to put `adapter_model.safetensors` under
  `orgs/{org}/uploads/{upload}/`. `external_weights_upload_finish` checks the upload
  against the subset of `lora_modules` selected by the upload's layer flags that the
  trainer serving its base reports at registration, each module's path, layer group, and
  input and output sizes, and answers 503, which the SDK retries, while no trainer serves
  it. A file whose size cannot hold those modules' homogeneous BF16 or F32 `lora_A` and `lora_B` at the
  upload's rank plus an 8-byte length prefix and a 2-byte to 16 MiB safetensors header
  is 400 before anything reads it, and the storage limit is checked again against
  existing live checkpoints. Finish then copies the file under the model
  `{upload}:train:0`, so a later put cannot change it, checks that its safetensors
  header holds exactly the `base_model.model.<module>.lora_{A,B}.weight` tensors of
  those shapes (`(r, in)` / `(out, r)` for 2-D modules and `(num_experts, r, in)` /
  `(num_experts, out, r)` for 3-D packed MoE modules), writes the config with Tinker's
  `lora_alpha` 32 and the manifest, and
  in one statement deletes the upload row and records the model, ended at creation and
  with its checkpoint as its source, with its `external` checkpoint named `upload`. It
  answers with that checkpoint's path, and a retry answers the same. A copy that fails
  the check, or that another finish of the same upload beat, is deleted at once. No
  `create_model` or `load_weights` call returns the upload's model: loading a model's
  own checkpoint into it is 400.
  Signed URLs need an S3 store; `[object] public_endpoint` names the endpoint clients
  reach when it is not `endpoint`: an http or https URL without a query, fragment, or
  credentials, checked at startup, which names the bucket's host when the store's URL
  is virtual-hosted, as `endpoint` does. `age_encryption_recipients` is
  400, and `destination_project_id` is ignored, as Metrl has no projects.
  `POST /copy_weights` (`RestClient.copy_weights` / `ServiceClient.copy_weights`)
  zero-copy clones a live named checkpoint (`weights`, `sampler_weights`, or
  `external_weights`) into a new ended (read-only) model and checkpoint sharing the
  source's object prefix, keeping its kind, name, `size_bytes`, and `user_metadata`
  with an independent `ttl_seconds` (not inherited from the source). It targets either
  a synthetic standalone model (`destination_project_id`, whose synthetic `session_id` has
  no row in `sessions`) or a live session slot
  (`session_id` + `model_seq_id`), locks the source row `FOR KEY SHARE` so concurrent
  deletes or overwrites keep the shared prefix retained, and deduplicates retries
  across servers via `X-Idempotency-Key` in `weight_copies` (400 if parameters differ).
- Storage: all of an org's live checkpoints (named and unnamed, excluding auto
  checkpoints) count against its `orgs.max_storage_bytes`, set with
  `metrl-server org set-storage-limit --org <org> [--max-bytes <n>]` (none by default);
  copies sharing an object prefix are counted once in usage, quota checks, and session
  search totals.
  A save that would run while the org's other live checkpoints hold at least the limit
  fails as a user error before it writes anything, so the log moves past it; saves
  running at once may pass the limit together. A `save_weights` with `overwrite`
  excludes the checkpoint of that model, kind, and name that it replaces, so an org at
  its limit can overwrite an existing checkpoint without bypassing the limit for a new
  name. `DELETE /training_runs/{model}/checkpoints/{kind}/{name}`
  (`RestClient.delete_checkpoint`) deletes a named checkpoint of the caller's org, and
  `GET /billing/usage/checkpoints/current`
  (`AdminClient.get_current_checkpoint_storage_usage`) reports the org's live
  checkpoint count and bytes as one item, with no projects, owners, or rates.
- Retention: a task's result stays readable for `sweep.result_ttl` (1h) after its
  outcome is recorded (`tasks.completed_at`); then `retrieve_future` and retries of the
  seq answer 400. Every server tries to sweep every `sweep.interval` (10 min) under a
  Postgres advisory lock, and the one that takes it deletes, across every org: `servers`
  and `workers` rows dead for 10 minutes; auto checkpoints of ended models whose trainer
  dropped their state; expired tasks that the model's newest auto checkpoint covers or
  whose model ended and released its trainer; retired prefixes past `sweep.grace`, which
  deleted, overwritten, or expired checkpoints, finished or expired uploads, and a
  model's source at its first auto checkpoint leave behind, so a load, Bind, or finish
  that read the row just before still finds the files; every object under
  `orgs/` unchanged for `sweep.grace` (1h; at least 10 min, measured from before the
  sweep reads retained rows, well above the `UPLOAD_FRESH` upload/commit bound) that no
  row names; then sessions
  ended for over 10 minutes with their sampling sessions, checkpoints and uploads past
  `expires_at`, orphaned `sampler_clones` rows whose sampling session and checkpoint are
  both gone, ended released models past `sweep.result_ttl` whose session, tasks,
  auto checkpoints, and checkpoints are gone, and `weight_copies` idempotency rows past
  `sweep.result_ttl`, even when deleting objects failed, whose
  files go in the next sweep. An expired checkpoint reads as deleted before then:
  lookups, storage usage, and a new save of its name ignore it. Rows name task inputs,
  unexpired forward-backward outputs, checkpoint, retired-prefix, and auto checkpoint
  files, the source of a model with no auto checkpoint yet while a trainer may still
  bind it (its session is live, or its trainer has not dropped its state), the
  checkpoints sampling sessions were created on, and the files of unfinished uploads.
  Deletes reach every view through CDC. A request for a deleted task or model answers
  400 once its UUIDv7 is older than the TTL, and a submit at or below `applied` appends
  nothing, so a retry cannot leave a task no owner runs. Binding a trainer reads the
  newest auto checkpoint from Postgres, because the tasks before it may be gone. A live
  model that never reaches an auto checkpoint keeps its tasks and their inputs until it
  ends.

Not implemented yet:

- `stable_reinforce` and server-side custom losses (`create_custom_loss` / `loss_fn="custom"`),
  losses on output heads, and optimizers other than AdamW.
- Model placement by load; TLS to Postgres; and authenticated worker registration. A
  server restart loses the samples it holds.
- An org's `max_sampling_inflight` is split evenly over the live servers, so a balancer
  that spreads its samples unevenly can get it 429 below the limit.
- A sample retried on another server than the one that took it runs again under a new
  request id, since only the holder knows its seqs.
- An org may hold up to 16 unfinished uploads at once, and each holds whatever its
  client put, up to the object store's 5 GiB for one request, for an hour; none counts
  against the storage limit until it finishes, since its size is unknown before.
- Request ids carry the submitting server's wall clock, and a deleted task's expiry
  fallback checks it against the answering server's: clock skew between them can turn a
  400 for a swept request into a 404 for the skew window.
- `DELETE` of a checkpoint is not idempotent: a retry after a lost 204 gets 404.
- Training requests refused at submission, for a name's characters, a ttl, the size
  caps, or a body that does not parse, are not recorded as failed at once, so later
  seqs wait the 10-minute gap timeout before the owner skips them.
- Lease renewal rewrites and re-ranks every active model a server owns (about 350ms for
  13k models on one server, Operations); far more active models per server would outlast
  the 2s renewal timeout. Ended released models stay out of the scan via
  `models_active`.
- The worker gate has no shuttle test: its state changes under one mutex, and its one
  cross-thread race rests on tokio oneshot's close and send contract. A one-off stress
  run of 90k cancellations, not kept in the repository, found no leaked place and no
  call over the limit.
- An org with one call outstanding at a time, as each training model has, gets less
  than its weighted share against an org with many queued calls, since calls already
  let in run first.

The sections below describe the target architecture.

Local run from the repository root:

```sh
just setup
just db-reset           # Postgres with an empty schema
just dev                # server on 7580 (HTTP) and 7581 (gRPC)
just worker             # mock worker from config/worker.toml
just worker config/worker-mlx.toml   # or MLX on Qwen3-0.6B, on Apple silicon
just key local          # prints a new tml-… key for org "local"
just cluster            # instead of dev and worker: 3 servers and a mock worker in Docker
just cluster observability   # the same, with Grafana on 3000 showing its metrics and traces
```

Connect with `tinker.ServiceClient(base_url="http://127.0.0.1:7580", api_key=<key>)`
and create sampling or LoRA training clients with `base_model="mock"` (or
`"Qwen/Qwen3-0.6B"` on the MLX worker). With the MLX worker running, `just rl <key>`
runs `scripts/rl_loop.py`, the M2 acceptance: Qwen3-0.6B learns two-digit
multiplication by RL through the SDK, and it fails unless the reward on held-out
problems rises by 0.1. `just up`
creates the `metrl` bucket in the local RustFS. Local Postgres uses trust auth on
127.0.0.1; deployments pass credentials in `METRL_DATABASE_URL`.

`just cluster` builds the `server` and `worker` targets of the `Dockerfile` from the
checkout and starts the compose `cluster` profile: `metrl-server migrate`, three
servers, one mock worker, and Caddy on 127.0.0.1:7580, which sends requests to the
servers in turn and skips one whose `/api/v1/healthz` fails. It uses the Postgres and
bucket of `just up`, so `just key` works for it, and it takes the port `just dev` serves
on. `migrate` creates the schema only in a database without it, under an advisory lock,
so every start of every replica runs it. It stamps the sha256 of `schema.sql` on the
`orgs` table it created, so it needs no ownership of schema `public`; a database
stamped with another digest or none, as after the schema was edited, fails `migrate`
until `just db-reset`. `docker compose --profile cluster --profile observability down`
stops the cluster with Postgres and RustFS and keeps their data. The server image is
distroless (glibc and CA certificates, no shell) and the worker image Python slim with
the venv. Both run as uid 65532 with the default configs owned by root and write
nothing but the server's heap profiles, which compose gives a tmpfs on `/tmp`, so
compose runs them on a read-only root filesystem. Their health checks run
`metrl-server health` and `metrl-worker health`, which load the config as `serve` does
and ask its system port for `/live`. CI builds both images on `ubuntu-latest` and
runs them once; nothing is pushed.

`just test` runs the E2E suite: each test clones a migrated template database, uses its
own prefix in the local RustFS, and starts real server and worker processes. Training
tests download the `Qwen/Qwen3-0.6B` tokenizer from Hugging Face once. The recovery
acceptance kills the trainer at random seqs while two orgs train; every result must
match runs without kills bit for bit on the mock, and on MLX one org's loss curve must
match a run without kills within float noise. The multi-server acceptance runs two orgs
training and sampling through three servers and kills the server that owns one of
their models at random moments, starting another process at its address; every
result, samples included, must match runs without kills bit for bit. A seeded test's
failure report prints `METRL_TEST_SEED`, which repeats the run.

## Target topology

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

## Components

- server: Tinker HTTP API (7580), worker and peer gRPC (7581), system endpoints
  (7582). The only process that touches Postgres. Runs one actor per owned model.
- scheduler: pure `on_event(&mut State, now, Event) -> Vec<Effect>`. Actors execute
  effects; all I/O lives in the actor.
- worker: a Rust runtime (gRPC 7590, system 7591, object I/O, safetensors, fencing)
  hosting a Python engine. Engines only compute on tensors in memory.
- Postgres: control state (orgs, keys, models, tasks, checkpoints, workers, servers,
  sessions).
  Servers keep an in-memory view fed by CDC.
- object store: forward-backward inputs and outputs, checkpoints. Write-once; Postgres
  is the index.

## Repository

```diagram
crates/
  common/{config,error,proto,telemetry,types,utils}   shared by every crate
  scheduler   pure decisions            ◀── server
  meta        Postgres, schema, CDC     ◀── server, bin
  object      object keys, checkpoints  ◀── server, worker
  api         Tinker HTTP routes        ◀── bin
  server      actors, leases, peers     ◀── api, bin
  worker      worker gRPC runtime       ◀── bindings/python
  bin         metrl-server
  bindings/python   metrl-py → metrl._core
python/metrl/worker              Protocols, serve(), hf.py, metrl-worker
engines/{megatron,mlx,mock,sglang}  metrl.engines.<name>
proto/                           worker.proto, server.proto, peer.proto, tinker.proto
```

Crates are split by ownership boundary, not by layer: the scheduler is pure so it can be
tested by events alone, `meta` is the only Postgres client, and the worker side never
links the scheduler or Postgres. Protos live in one flat directory; each consuming crate
compiles what it needs with `tonic-prost-build` and the system `protoc`.

## Control plane

Each server process gets a random server ID and, per connection attempt, a temporary
logical replication slot `metrl_<server_id>_<attempt>`. The slot exports a snapshot;
the server scans the published tables in that snapshot, then streams binary pgoutput
from the slot. A transaction is applied to the view at its commit and acked after.
Temporary slots die with their connection, so a crashed server leaves no WAL behind;
after any stream error the server rebuilds the view from a new slot and scan. Writes go
to Postgres first and reach every server, including the writer, through CDC.

Each server also writes heartbeat logical messages (Postgres 17+) and reads its own
back, which proves the stream is live and caught up. Authenticated requests and
`/api/v1/healthz` return 503 once the view is not known to be recent. Replication
connections set Postgres timeouts so that a lost link never holds a slot or walsender
for long, and every setup step and pool checkout is bounded. The intervals and timeouts
are in decision 0002.

## Training path

1. The SDK assigns `seq_id` per model. Any server accepts the request, writes a
   forward-backward body as `input.pb` (other inputs stay in `tasks.input`), and
   inserts the task with `ON CONFLICT (model_id, seq) DO NOTHING`; a retry returns the
   existing `request_id`, and a retry with a different input gets 400. Forward-backward
   bodies are re-encoded with sorted maps, so retries compare byte for byte, and fields
   `proto/tinker.proto` lacks are dropped.
2. CDC delivers the task to the owning server's model actor.
3. The actor dispatches only `seq == applied + 1` as `Execute{seq, generation, keys}`.
4. The worker reads the input, runs the engine, writes `g{gen}/output.pb`, and replies.
   Repeating its last seq returns the kept response, which names the generation that
   ran it.
5. The owner commits the outcome and `applied`, conditioned on `models.generation`.
   Small results go in `tasks.outcome jsonb`; fwd/bwd outputs stay in `output.pb`.
6. `retrieve_future` is answered from any server's view, falling back to Postgres for
   a task the view has not caught up with. The SDK retries 408 and 5xx at once, so the
   server holds a pending or unavailable request for up to 25s before answering 408
   with `queue_state` or the error: a training request is retried on each view change,
   and a sample waits on the server that holds it. Shutdown answers held requests at
   once, so the HTTP drain does not wait for them.

Each time an owner sends a task to a trainer it records an attempt in `task_attempts`,
while the trainer runs the task: its generation, the worker, when it started and ended,
and what the trainer answered. `metrl-server task attempts --model <id> [--seq <n>]`
prints them, so a takeover shows as two attempts at one seq. Replays record none, an
attempt whose owner stopped waiting has no end, a failed record only logs, and sweeps
delete attempts with their task.

A missing seq that blocks later tasks for 10 minutes is recorded as a failed
placeholder task ("seq N was never received") and `applied` advances past it, so
waiting tasks run; a late submission of that seq answers 400. A failed task is a no-op
in the log: `applied` advances and replay skips it. The ordering rules are the pure
`scheduler::model` (decision 0005); the actor feeds it events and carries out its
effects.

## Sampling path

Sampling skips the task log. The receiving server picks a sampler by bounded-load
rendezvous hashing (adapter affinity, then session stickiness: keeping cold bursts pinned
to rank-1 with a `1.25×` slack over fair share under multi-tenant load, and tightening to
exact fair share once an adapter reaches the cluster-wide affinity floor of 16 or the
worker's `max_engine_calls` share so hot adapters spill evenly across replicas), and keeps
the result in memory (1h TTL, at most 16384 results
and 1024 per org on each server). The sample's request id names the server, so other
servers fetch payloads with peer `GetSampleResult` and cancel in-flight work with peer
`CancelSample` (followed by cooperative `WorkerService::CancelSample`), looking the
holder up in Postgres when their view does not have it; if the holder is gone
`GetSampleResult` returns 410 and the SDK resubmits. `retrieve_futures` routes to each
`(org, sampler, cloned_sampler_id)`'s rendezvous home server: holders replicate `Started`
to up to two remote ranked peers concurrently with worker execution (replication factor 3
alongside the holder, tolerating two simultaneous server failures), deliver `Finished` or
`Failed` to the first reachable ranked server, and keep backup `in_flight` entries live
until `retrieved_request_ids` drops them or the holder's periodic observe sweep batch-drops
them when read/cancelled samples expire after 60s. Failover hydrates via `ListTargetSamples`, probes remote
holders every second to emit `failed` for crashed holders, and re-hydrates on the next poll
after any empty non-zero timeout; acknowledged `retrieved_request_ids` (truncated to 4096
per poll) fan out `DropSamples` to free held payloads immediately. A holder
that starts shutting down tells
other servers at once that its unfinished samples are gone, and they answer 410. A sample
whose task ends without a result fails. Bases stay resident; LoRA adapters load lazily
from immutable paths into an LRU of `cached_adapters` (8).

## Ownership and recovery

A model has one owner server, held by a 10s lease renewed every 3s on Postgres `now()`:
the live server it ranks first for, which takes it over from a server that stops,
crashes, or ranks lower after a join.
Takeover—or re-acquiring models after a server fenced itself—increments
`models.generation`, the only fencing token: stale owners' and stopped actors' binds,
executes, and commits are rejected. The new owner binds the recorded worker; when that
worker is gone, another loads the newest auto checkpoint and replays the applied tasks
after it. A rebuild that outlasts the call timeout still runs to the end, and the
repeated `Bind` finds it done. A forward-backward pass whose output the object store
refuses still counts for replay, since its gradients are pending; its result reads as
failed. Recovery is semantically equivalent, not bit-exact.
Auto checkpoints run every 20 optimizer steps; the latest 2 are kept. A checkpoint that
outlasts the call timeout still runs to completion on the worker, and retries finish
any remaining uploads and record it without calling the engine again. Workers do not
save on SIGTERM.

A model ends with its session, finished or expired. Renewals report that a model's
session ended, and its owner signals the model's actor to stop starting tasks, wait for
any `Bind` in flight to finish and record its trainer (or record the trainer after its
RPC timeout), and then end the model; an owner that acquires an already-ended model
waits for its view to catch up to the lease first, as a new actor would. Ending locks
the model row, marks it `ended_at`, and fails its pending tasks as user errors in one
transaction. A task insert holds a key share lock on the row and checks the mark and
the session, so it either lands before the lock and is failed, or answers 410.
Completions, saves, and auto checkpoint records check the mark too, so a stopped
actor's late write is rejected. The owner then sends `Release` to the trainer the lock
read, whose engine `delete_model` drops the model's state, and clears `worker_id` if it
still names that trainer; renewals skip a model that ended without a trainer, so its
lease lapses and no server takes it again. A trainer recorded since, by a bind that
finished late, keeps the model taken until the next renewal releases it. A step that
fails runs again at the next renewal, by whichever server owns the model then.
Checkpoints outlive the session and keep their model's row until deleted or expired so
saves still load into new models, while sweeps reclaim auto checkpoints, expired tasks,
and ended models without checkpoints. Tasks still pending fail even when they were sent
before the finish. Tinker
does not document whether it runs them, so a save sent without awaiting it before
`close()` may leave a checkpoint on Tinker and leaves none here.

## Storage

| Data | Where |
|---|---|
| Control state, other tasks' inputs (`input jsonb`), small task results (`outcome jsonb`) | Postgres |
| Fwd/bwd inputs and outputs | `orgs/{org}/tasks/{model}/{seq:020}/{request}/…` |
| Checkpoints | `orgs/{org}/models/{model}/{weights,sampler_weights,external_weights,checkpoints/auto}/…` |
| External weights uploads, until finished | `orgs/{org}/uploads/{upload}/…` |
| Sample results | server memory |

Files are written first and `manifest.json` last; a checkpoint exists only when its
manifest exists and a Postgres row points to it. `tinker://` paths are logical and map to
objects through the `checkpoints` table. Objects no row names, such as the input of an
insert that lost to a retry, a fenced generation's output, the files of a save whose
name was taken or that was replaced, and trimmed auto checkpoints, are deleted by sweeps
once older than the grace period (Retention above).

## Workers and base models

A worker registers with any server; every server dials it. Registration reports the
worker's `max_engine_calls` gate limit (validated as a positive 32-bit integer and used
for bounded-load sampler spillover) and the bases of `worker.toml` (`name`, `revision`,
`arch`, `tokenizer_id`, `max_context_length`, `max_lora_rank`, `roles`, `lora_modules`),
each name at most
once; a base's optional `max_context_length` there lowers the engine's, and one of 0 or
above the engine's stops the worker at startup. Registered workers serve a name at one
revision, one `max_context_length`, one `max_lora_rank`, and one set of `lora_modules`,
so a task one trainer took replays on any other, a sample checked against the limit
runs on any sampler, and a rank or an upload one worker's base admitted loads on any
trainer. A worker that differs in any is rejected and keeps trying, so it joins once
the others leave; its registration still replaces a dead worker's on its address, so
that worker's models can move.
`get_server_capabilities` aggregates live workers: a sample whose prompt and
`max_tokens` exceed the base's `max_context_length` answers 400, as the sampler would
fail it, and a datum longer than it fails the forward-backward as a user error.
CreateModel returns 400 when no live trainer serves the base or the rank exceeds its
`max_lora_rank`. Models snapshot
`base_model` and `base_revision`. One process can hold both roles over a shared base, or
roles can run separately.

## Rust and Python

`metrl-py` exposes `metrl._core`. Python owns the event loop (uvloop); Rust async
functions are awaitable from Python and run on the pyo3-async-runtimes tokio runtime.
Tensors cross as `TensorData` through the buffer protocol. An engine package exports
`load(settings, bases, compute, cached_adapters)`, which gets its `[engine.<name>]`
table, the configured bases, the worker's one `ComputeThread`, and the size of its
sampler's adapter cache, and returns the loaded `Base` for each configured base plus a
`Trainer` and a `Sampler`. Their async methods follow Tinker names (`create_model`,
`forward`, `forward_backward`, `optim_step`, `save_weights_for_sampler`, `sample`),
plus `save_state` and `load_state` for training state in engine-specific tensors,
`load_adapter`, which loads a saved or uploaded adapter as a model's weights, and
`delete_model`, which drops a model's state once its session ends. They carry
`model_id` and run blocking device compute on the compute thread with
`await compute.run(fn)`, one call at a time; async samplers (SGLang) drive continuous
batching on the event loop, and `MegatronTrainer` offloads CPU-only `optim_step` and
CPU weight initialization, PEFT export, and checkpoint serialization onto dedicated
single-thread executors so another tenant's GPU pass overlaps host work. Engines return
tensors and adapter
metadata only; the worker's Rust runtime encodes and stores them. Each call takes a
`Context` first, whose `with ctx.span(name):` marks a phase of the call, such as loading
an adapter or computing, as a span in the call's trace.

## Tenancy and admission

The org is the isolation boundary: `org_id` on every tenant row and query,
`orgs/{org_id}/` on every key, 404 across orgs. Shared cluster rows (`workers`,
`servers`) have no `org_id`. The change stream and its scan bring every org's key
hashes, quotas, tasks, and checkpoints to every view, lease renewal and release update
every org's models a server owns or takes, sweeps read and delete every org's expired
rows and unnamed objects, and operator commands (`metrl-server key`, `task`) read
across orgs; no tenant reaches any of them. API keys are stored as sha256 hashes and
cached via CDC. `metrl-server key create --org <org>` creates one,
`key list [--org <org>]` prints their hashes, and `key revoke --hash <hash>` deletes
one, which servers refuse once the deletion reaches their views. The API key is
checked before a body is read. Requests are accepted then queued; 413 above 256 MiB
for `forward_backward` (with at most four concurrent zstd decompressions), 32 MiB for
`asample`, and 2 MiB elsewhere.

Quotas are columns of `orgs`, which every view follows, set with `metrl-server org
set-quotas --org <org> [--weight <n>] [--max-models <n>] [--max-pending-per-model <n>]
[--max-sampling-inflight <n>]`; an omitted flag takes its default. A request over a
quota fails early with 429 instead of queueing, as Tinker does:

- `max_models` (no limit by default): live (non-ended) models whose session is live.
  `create_model` checks it in its insert, a retry of an existing model passes, and
  ended read-only models (such as uploads and copied weights) do not count.
- `max_pending_per_model` (64): pending tasks of a model, except the seq it runs next.
  `parallel_fwdbwd_chunks` is off so a split call's chunks arrive in seq order.
- `max_sampling_inflight` (no limit): the org's unfinished samples, of which each live
  server runs its share, rounded up.

A pending training request answers 408 `paused_capacity` with a reason while no
registered worker trains its model's base revision, and `active` otherwise, also when
the reason cannot be looked up; `paused_rate_limit` is never sent. Over its storage
limit, an org's new saves fail as user errors and external uploads return 400 (Storage
above).

Workers are shared. Each runs at most `max_engine_calls` engine calls at once; the
others wait in one queue per org, and each place that frees goes to the next org by
smooth weighted round robin over `orgs.weight`, which servers send with every call.
The order is kept at the worker because every server sends calls to every worker and
only the worker sees them all; past `max_engine_calls`, the engine's compute thread
would serve them in arrival order. A sample cancelled while it waits gives up its
turn, and one cancelled once in the engine keeps its place until the engine returns,
since the engine runs it to the end; a training call runs to the end either way. A
training call holds a place only around each engine call, not while the worker reads
its input or writes outputs and checkpoints; a sample checks `Sampler.has_adapter` and
downloads an uncached adapter once across concurrent misses before taking a place,
holding the decoded weights only until those calls finish. Credit is bounded
by twice the total weight waiting, so an org owed by a heavy one that left does not
hold off an org that arrives, and an org that rejoins with one call at a time, its
debt forgotten each time, still gets no more than its share.

## Configuration

`config/server.toml` and `config/worker.toml`, overridden by `METRL_` environment
variables with `__` between nested keys (`METRL_HTTP_ADDR`, `METRL_ENGINE__NAME`).
Secrets come only from the environment. Rust validates its own keys; `[engine] name`
selects the engine package, which gets its `[engine.<name>]` table as is and validates
it.
Ports: server 7580 HTTP, 7581 gRPC, 7582 system; worker 7590 gRPC, 7591 system. System
ports are cluster-internal and unauthenticated. The server gRPC port (worker
registration and peers) is also cluster-internal and unauthenticated, and binds
loopback by default; other servers dial it at `peer_addr`, which defaults to
`grpc_addr` and is required when that is a wildcard address.

## Observability

Each process's system port serves Prometheus metrics at `/metrics`, `/live`, which
answers from when the port opens through the shutdown drain, and `/ready`, which answers
200 only while the process can do its work and 503 otherwise. A worker opens its port
once its engine has loaded, which may take minutes. A server is ready while its view is
fresh (which also proves Postgres answers) and a worker while a server accepted its
latest registration, which it retries every second after a failure; neither is ready
once shutdown starts. A server on Linux also serves `/debug/pprof/heap` there (see
Operations). A scrape drains histogram samples into buckets, and so does an upkeep task
every 5s, so they do not pile up while nothing scrapes. Labels are limited to `kind`,
`role`, and `status`; the names and label values are documented in
`crates/common/telemetry/src/metric.rs`. The server exports HTTP request counts and
durations by route (cancelled requests included), task submissions, queue and run
durations by task kind, replays, auto checkpoints, models owned (ended ones still being
released included), leases acquired (new or taken over), renewal durations and fences,
CDC lag, staleness, resyncs, samples in flight, sample durations, peer reads, admission
rejections by limit, and the byte gauges below. Gauges no request updates, such as CDC
lag and held samples, are sampled every 5s. Counters whose label values are known (all
but the HTTP ones) and the task-duration histograms are exported at 0 from startup,
since Prometheus counts no increase for a series that first appears at 1. The worker
exports engine calls in flight, gate waiting and wait durations, and engine-call
durations by status, each by `kind` (`sample` or `train`), its model slots: bound
models, and those a call is binding or releasing, the adapters its sampler loaded on
a cache miss, by `status`, and its registration attempts, by `status`. Both export
three tokio runtime gauges: workers, alive tasks, and global queue depth.

Both processes log to stdout through one `tracing` subscriber, filtered by `METRL_LOG`
in `EnvFilter` syntax (default `info`) and written as text or, with
`METRL_LOG_FORMAT=jsonl`, one JSON object per line; any other format fails startup. A
worker installs it before its engine loads and routes Python's `logging`, warnings
included, into it with target `python`, so `METRL_LOG=info,python=debug` turns up
Python's logs, the engine's and its libraries', and leaves Rust's at `info`. A filter
without a default level, such as `python=debug` alone, turns every other log off.

Spans are exported over OTLP gRPC in batches when `[telemetry] otlp_endpoint` is set
to a plain `http://` address (`METRL_TELEMETRY__OTLP_ENDPOINT`; empty exports none), on
servers and workers alike. `OTEL_BSP_SCHEDULE_DELAY`, `OTEL_BSP_MAX_QUEUE_SIZE`, and
`OTEL_BSP_MAX_EXPORT_BATCH_SIZE` tune the batches. A process exports the spans that
ended before it exits, waiting up to 5s; one still open then, such as a server's sample
running when it stops, is lost. While the collector is down, each batch logs one
warning and one error and is dropped. Each span carries `service.name`
(`metrl-server` or `metrl-worker`) and `service.instance.id` (the server or worker id).

A trace starts where a request enters: the API opens a server span per request, named
`METHOD route`, and samples every one, except health probes and paths no route matches.
Once the API key is checked, the span carries its org as `metrl.org_id`; metric labels
never do.
A caller's W3C `traceparent` is linked, not continued, so no client decides whether a
request is traced or under which trace id. Every span below follows its parent's
decision, so the background loops, whose spans last as long as their process, start no
trace. The `traceparent` crosses gRPC to workers and peers in metadata, and the server
that receives a task stores it in `tasks.trace_ctx`, so the owner's `task` span
continues the request's trace wherever the request entered; a retry of a taken seq
links to that trace. On the worker, each engine call is a span named after its
Protocol method, such as `Trainer.forward_backward`, with the engine's `ctx.span`
phases below it, and the download of an adapter below the worker call that started it.
Requests answered 5xx, tasks failed by the server, engine calls and phases that fail
other than by rejecting the request (a `ValueError`), and failed downloads read as
errors.

A span that may outlive the one it belongs under, such as a sample that runs on after
its request is answered, a worker call the server gave up on, or a phase an engine
keeps `ctx` for, follows that span's trace context instead of being its tracing child,
since a tracing parent stays open until its last child closes. With tracing off, log
lines inside a request still carry its `request` span's fields; those of such a span
carry only its own, such as `request_id` or `model_id` and `seq`.

`just cluster observability` adds the compose `observability` profile, for development
only: one `grafana/otel-lgtm` container with Grafana on 127.0.0.1:3000 and OTLP gRPC on
4317. Its Prometheus scrapes every server's and the worker's `/metrics` every 5s, the
cluster exports its spans to its Tempo, and Grafana opens on the Metrl dashboard,
provisioned from `config/grafana-dashboard.json`: requests, tasks, ownership, CDC,
sampling, the worker gate, the byte gauges, the tokio gauges, and recent request traces.
Grafana does not save a provisioned dashboard; to change it, edit it there and copy its
JSON model into the file.

## Operations

- CPU: binaries keep frame pointers and line tables; `just profile` records the server
  with samply on the `profiling` profile.
- Memory: the main in-memory holders (held samples, request bodies being handled, CDC
  backlog) export byte gauges. On Linux the server allocates with jemalloc, with heap
  profiling on, and its system port serves `/debug/pprof/heap`: a symbolized pprof
  profile of the sampled live allocations, which `go tool pprof` reads. Symbolizing
  takes about 30 MB more for up to a minute. `MALLOC_CONF` adds jemalloc options, such
  as `narenas:4`. The long run below chose jemalloc.
- Continuous profiling with eBPF is deployed with Kubernetes, not built into binaries.
- Benchmarks: `just bench` builds release binaries and runs the scenarios in
  `tests/bench.py` on real processes and the mock engine, each sized to about 300ms and
  reported as the median of 5 runs, after one to warm up, in integer milliseconds. It
  is not part of `check`. Results on an Apple M5 Pro with Postgres 18.7 in OrbStack, on
  2026-12-10, each the median of five passes. A single pass ran up to 44% slower, and
  one `gate_orgs` pass took 756ms:

| Scenario | What it times | ms |
|---|---|---|
| `train_round_trip` | 15 rounds of one model's forward_backward and optim_step (auto checkpoints included), one server | 304 |
| `task_delivery` | log-to-dispatch wait of 200 tasks sent one at a time through 3 servers, summed by the owner | 269 |
| `cross_server_sample` | 76 samples one at a time through 3 servers, most read from another server than the one that took them | 309 |
| `lease_renewal` | one renewal round of a server that owns 13,000 models | 352 |
| `gate_orgs` | 4 orgs × 2 models × 9 rounds at once, on a worker that runs one engine call at a time | 341 |

A renewal round grows faster than the models a server owns (204ms at 10,000, 392ms at
15,000), and a round past the 2s renewal timeout makes the server fence itself.

The long run drove the compose cluster, three servers and one mock worker, for an hour
on the same host: 2 orgs × 3 models, each round a forward_backward of 4 × 256 tokens,
an optim_step, and 8 samples, plus a new sampler every 15s, a save every 5 minutes,
and a new training client from the last save every 10. Sweeps ran every minute and
removed task results after 5. Each run made about 21,400 rounds and 171,000 samples
without an error. Server `RssAnon` in MB, the median over the three servers and five
minutes:

| Allocator | Start | 20 min | 40 min | 60 min | 10 min idle |
|---|---|---|---|---|---|
| glibc malloc | 3 | 40 | 75 | 100 | 103 |
| jemalloc | 10 | 48 | 53 | 62 | 52 |

The gauged total stayed near 1.9 MB, and heap profiles put the live heap at 9 to 20
MB. glibc's 21 to 23 arenas kept what was freed: at 58 minutes `malloc_stats` counted
about 20 MB in use, and at idle `malloc_trim` returned 46 of 105 MB. jemalloc returns
freed pages after 10s, so its RSS falls once load stops. What it keeps above the live
heap is fragmentation across its per-thread arenas; in a 20-minute run, `narenas:4`
held 18% and `narenas:1` 31% less than the default of four per CPU.
