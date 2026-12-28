-- Identifies this database to its object store so a second database pointed at
-- the same bucket or prefix refuses to start or sweep another cluster's files.
-- Not published.
CREATE TABLE cluster (
    singleton boolean PRIMARY KEY DEFAULT true CHECK (singleton),
    id uuid NOT NULL
);

CREATE TABLE orgs (
    -- Object keys start with `orgs/{id}/`, so an id must not reach outside its
    -- prefix.
    id text PRIMARY KEY CHECK (id ~ '^[A-Za-z0-9_-]+$'),
    -- Live checkpoints may hold this many bytes before saves fail; NULL has
    -- no limit.
    max_storage_bytes bigint CHECK (max_storage_bytes >= 0),
    -- The org's share of each worker's engine calls while orgs wait for them.
    weight integer NOT NULL DEFAULT 1 CHECK (weight > 0),
    -- Live (`ended_at IS NULL`) models whose session is live; creating one more
    -- answers 429. Ended read-only models (uploads, copies) do not count. NULL
    -- has no limit.
    max_models integer CHECK (max_models > 0),
    -- Pending tasks a model holds before submitting another answers 429.
    max_pending_per_model integer NOT NULL DEFAULT 64 CHECK (max_pending_per_model > 0),
    -- Samples the org runs at once across the servers, each server allowing
    -- its share; one more answers 429. NULL has no limit.
    max_sampling_inflight integer CHECK (max_sampling_inflight > 0),
    created_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE api_keys (
    -- sha256 of the key.
    key_hash bytea PRIMARY KEY CHECK (octet_length(key_hash) = 32),
    org_id text NOT NULL REFERENCES orgs (id),
    created_at timestamptz NOT NULL DEFAULT now()
);

-- Registered workers. Each worker re-registers every 10s, extending
-- `alive_until`, and unregisters on shutdown, so a row whose `alive_until`
-- passed belongs to a worker that is gone. Shared across orgs.
CREATE TABLE workers (
    id uuid PRIMARY KEY,
    addr text NOT NULL,
    bases jsonb NOT NULL,
    max_engine_calls integer NOT NULL CHECK (max_engine_calls > 0),
    alive_until timestamptz NOT NULL,
    registered_at timestamptz NOT NULL DEFAULT now()
);

-- Running servers. Each one records itself at startup, extends its row every
-- 10s, and deletes it on shutdown, so a row whose `alive_until` passed belongs
-- to a server that is gone. Models are placed on the live ones. Shared across
-- orgs.
CREATE TABLE servers (
    id uuid PRIMARY KEY,
    -- A 32-bit tag that the server's sample request ids carry, so any server
    -- can tell which one holds a sample. Unique among rows, so a new server
    -- draws another while a stopped one's row remains.
    tag bigint NOT NULL UNIQUE CHECK (tag >= 0 AND tag < 4294967296),
    -- The peer gRPC address other servers dial, as host:port.
    peer_addr text NOT NULL,
    alive_until timestamptz NOT NULL,
    started_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE models (
    -- `{session}:train:{model_seq_id}`, so a retried `create_model` or
    -- `load_weights` finds the model it created first.
    id text PRIMARY KEY,
    org_id text NOT NULL REFERENCES orgs (id),
    UNIQUE (id, org_id),
    -- The session in its id. The model counts toward the org's `max_models`
    -- while it has not ended and the session is live.
    session_id uuid NOT NULL,
    -- The call that created it, whose future answers with the model.
    request_id uuid NOT NULL UNIQUE,
    base text NOT NULL,
    base_revision text NOT NULL,
    arch text NOT NULL,
    tokenizer_id text NOT NULL,
    lora_rank integer NOT NULL CHECK (lora_rank > 0),
    train_mlp boolean NOT NULL DEFAULT true,
    train_attn boolean NOT NULL DEFAULT true,
    train_unembed boolean NOT NULL DEFAULT true,
    CHECK (train_mlp OR train_attn OR train_unembed),
    seed bigint NOT NULL,
    -- The checkpoint a model created by `load_weights` starts from: the path
    -- the request named, the files it named then, whether they are an adapter
    -- rather than a training state, and whether its optimizer state loads,
    -- which only a training state holds. A finished upload's model names its
    -- own checkpoint.
    source_path text,
    source_prefix text,
    source_adapter boolean,
    source_optimizer boolean,
    CHECK (
        (source_path IS NULL) = (source_prefix IS NULL)
        AND (source_path IS NULL) = (source_adapter IS NULL)
        AND (source_path IS NULL) = (source_optimizer IS NULL)
        AND NOT (source_adapter AND source_optimizer)
    ),
    -- Lease and fencing state, renewed every few seconds, so `models` is not
    -- published.
    owner_server uuid,
    lease_until timestamptz,
    generation bigint NOT NULL DEFAULT 0,
    -- The live server the model ranks first for, when that is not its owner;
    -- it takes the lease at its next renewal.
    handoff_to uuid,
    -- Every task up to this seq has run or failed.
    applied bigint NOT NULL DEFAULT 0,
    -- The trainer that holds the model's state, and the binding epoch within
    -- `generation` that recorded it (reset to 0 on a new generation). Cleared
    -- once the model ended and that trainer dropped its state.
    worker_id uuid,
    worker_epoch bigint NOT NULL DEFAULT 0 CHECK (worker_epoch >= 0),
    -- When its owner ended the model, after its session ended. It takes no
    -- more tasks, and no server takes it once its trainer dropped its state.
    ended_at timestamptz,
    user_metadata jsonb NOT NULL DEFAULT '{}'::jsonb,
    created_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE tasks (
    model_id text NOT NULL,
    seq bigint NOT NULL CHECK (seq > 0),
    request_id uuid NOT NULL UNIQUE,
    org_id text NOT NULL REFERENCES orgs (id),
    input jsonb NOT NULL,
    -- NULL while pending.
    outcome jsonb,
    created_at timestamptz NOT NULL DEFAULT now(),
    -- When the outcome was recorded; the result expires a while after.
    completed_at timestamptz,
    -- The W3C traceparent of the request that submitted the task, so its
    -- owner continues that trace; NULL when traces are not exported.
    trace_ctx text,
    CHECK ((outcome IS NULL) = (completed_at IS NULL)),
    PRIMARY KEY (model_id, seq),
    FOREIGN KEY (model_id, org_id) REFERENCES models (id, org_id)
);

-- Each time an owner sent a task to a trainer, which `metrl-server task
-- attempts` prints. A row without `ended_at` is one whose owner stopped waiting
-- for the trainer: it crashed, lost the model, or ended it. A trainer that
-- rebuilds a model replays applied tasks without attempts. Sweeps delete them
-- with their task. Servers never read them, so they are not published.
CREATE TABLE task_attempts (
    model_id text NOT NULL,
    seq bigint NOT NULL,
    FOREIGN KEY (model_id, seq) REFERENCES tasks (model_id, seq) ON DELETE CASCADE,
    id bigint GENERATED ALWAYS AS IDENTITY,
    PRIMARY KEY (model_id, seq, id),
    org_id text NOT NULL REFERENCES orgs (id),
    FOREIGN KEY (model_id, org_id) REFERENCES models (id, org_id),
    -- The owner's.
    generation bigint NOT NULL CHECK (generation > 0),
    worker_id uuid NOT NULL,
    started_at timestamptz NOT NULL DEFAULT now(),
    ended_at timestamptz,
    -- What the trainer answered: `done` with an outcome, `failed` with a
    -- failure, or `error` when the call failed, with its status in `error`.
    result text CHECK (result IN ('done', 'failed', 'error')),
    error text,
    CHECK ((ended_at IS NULL) = (result IS NULL)),
    CHECK ((result IS NOT DISTINCT FROM 'error') = (error IS NOT NULL))
);

CREATE TABLE checkpoints (
    -- The request id of the save that wrote it. An unnamed save's id is also
    -- the sampling session id it answers with.
    id uuid PRIMARY KEY,
    org_id text NOT NULL REFERENCES orgs (id),
    model_id text NOT NULL,
    FOREIGN KEY (model_id, org_id) REFERENCES models (id, org_id),
    -- 0 for an upload's, which no task saved.
    seq bigint NOT NULL CHECK (seq >= 0),
    -- `training` holds the trainer's state for `load_weights`; `sampler`
    -- holds an adapter that samplers load; `external` holds an adapter that
    -- clients download, exported or uploaded. `load_weights` reads every kind.
    kind text NOT NULL CHECK (kind IN ('training', 'sampler', 'external')),
    -- NULL for an unnamed save; NULLs never conflict.
    name text,
    UNIQUE (model_id, kind, name),
    -- An unnamed sampler save whose sampling session samples the model's
    -- newest inflight save instead, once it is newer.
    inflight boolean NOT NULL,
    CHECK (NOT inflight OR (kind = 'sampler' AND name IS NULL)),
    -- Object key prefix of the files, ending in `/`.
    prefix text NOT NULL,
    base text NOT NULL,
    base_revision text NOT NULL,
    lora_rank integer NOT NULL CHECK (lora_rank > 0),
    train_mlp boolean NOT NULL DEFAULT true,
    train_attn boolean NOT NULL DEFAULT true,
    train_unembed boolean NOT NULL DEFAULT true,
    CHECK (train_mlp OR train_attn OR train_unembed),
    size_bytes bigint NOT NULL CHECK (size_bytes >= 0),
    -- NULL never expires. Unnamed saves always expire within 24h.
    ttl_seconds bigint CHECK (ttl_seconds >= 3600),
    expires_at timestamptz,
    CHECK (
        name IS NOT NULL
        OR (ttl_seconds IS NOT NULL AND ttl_seconds <= 86400 AND expires_at IS NOT NULL)
    ),
    user_metadata jsonb NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now()
);

-- Object prefixes of deleted, overwritten, or expired checkpoints and finished
-- uploads, kept for `sweep.grace` so a load, sampling session, download, or
-- concurrent finish that resolved them just before still finds their files
-- while its own row commits. Only sweeps read and delete them, so they are not
-- published.
CREATE TABLE retired_prefixes (
    prefix text PRIMARY KEY,
    org_id text NOT NULL REFERENCES orgs (id),
    retired_at timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX retired_prefixes_retired_at ON retired_prefixes (retired_at);

-- External weights uploads that clients put files for and have not finished.
-- Finishing one deletes its row in the statement that creates its model and
-- checkpoint. Sweeps delete expired rows, and then the files no row names.
-- Servers read uploads from Postgres, so they are not published.
CREATE TABLE uploads (
    id uuid PRIMARY KEY,
    org_id text NOT NULL REFERENCES orgs (id),
    base text NOT NULL,
    lora_rank integer NOT NULL CHECK (lora_rank > 0),
    train_mlp boolean NOT NULL DEFAULT true,
    train_attn boolean NOT NULL DEFAULT true,
    train_unembed boolean NOT NULL DEFAULT true,
    CHECK (train_mlp OR train_attn OR train_unembed),
    -- Object key prefix the client puts the files under, ending in `/`.
    prefix text NOT NULL,
    -- When the signed URLs to put the files expire.
    expires_at timestamptz NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX uploads_org_expires ON uploads (org_id, expires_at);

-- Training states an owner saves on its own every few optimizer steps, so a
-- model whose trainer is gone resumes from one instead of replaying its whole
-- log. Only an owner reads them, so they are not published.
CREATE TABLE auto_checkpoints (
    model_id text NOT NULL,
    org_id text NOT NULL REFERENCES orgs (id),
    FOREIGN KEY (model_id, org_id) REFERENCES models (id, org_id),
    -- The last seq the state reflects.
    seq bigint NOT NULL CHECK (seq > 0),
    -- Object key prefix of the files, ending in `/`.
    prefix text NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (model_id, seq)
);

-- Tinker sessions. A session expires an hour after its last heartbeat; a
-- server keeps the heartbeats it answers in memory and extends their sessions
-- in batches. Servers read sessions from Postgres, so they are not published.
CREATE TABLE sessions (
    id uuid PRIMARY KEY,
    org_id text NOT NULL REFERENCES orgs (id),
    UNIQUE (id, org_id),
    expires_at timestamptz NOT NULL,
    tags text[] NOT NULL DEFAULT '{}',
    display_name text,
    user_metadata jsonb NOT NULL DEFAULT '{}'::jsonb,
    sdk_version text NOT NULL DEFAULT '',
    -- First-wins client-reported terminal reason from `POST /sessions/{id}/finish`.
    finish_reason text CHECK (finish_reason IN ('success', 'errored', 'interrupted')),
    finish_detail text,
    CHECK (finish_detail IS NULL OR finish_reason IS NOT NULL),
    created_at timestamptz NOT NULL DEFAULT now()
);

-- Counts an org's live sessions for its limit.
CREATE INDEX sessions_org_id ON sessions (org_id, expires_at);

-- Lists and searches an org's sessions newest first.
CREATE INDEX sessions_org_created ON sessions (org_id, created_at DESC, id DESC);

-- Sampling sessions, each created on a session and ending with it. Rows never
-- change, and servers read them from Postgres, so they are not published.
CREATE TABLE samplers (
    id uuid PRIMARY KEY,
    session_id uuid NOT NULL,
    org_id text NOT NULL,
    FOREIGN KEY (session_id, org_id) REFERENCES sessions (id, org_id) ON DELETE CASCADE,
    -- The session's `sampling_session_seq_id`, so a retry on any server finds
    -- the sampling session the first call created.
    seq bigint NOT NULL CHECK (seq >= 0),
    UNIQUE (session_id, seq),
    base text NOT NULL,
    base_revision text NOT NULL,
    -- The named sampler checkpoint it samples, as its path resolved when the
    -- sampling session was created. It keeps sampling these files after the
    -- name is deleted or replaced, so sweeps keep them. NULL for a bare base.
    checkpoint_id uuid,
    checkpoint_model text,
    checkpoint_name text,
    checkpoint_prefix text,
    CHECK (
        (checkpoint_id IS NULL) = (checkpoint_model IS NULL)
        AND (checkpoint_id IS NULL) = (checkpoint_name IS NULL)
        AND (checkpoint_id IS NULL) = (checkpoint_prefix IS NULL)
    ),
    created_at timestamptz NOT NULL DEFAULT now()
);

-- Counts an org's sampling sessions for its limit.
CREATE INDEX samplers_org_id ON samplers (org_id);

-- Client counters allocated by `join_sampling_session` across servers.
-- Neither samplers nor clones are published; sweeps drop rows whose
-- sampler and checkpoint are both gone.
CREATE TABLE sampler_clones (
    sampler_id uuid PRIMARY KEY,
    org_id text NOT NULL REFERENCES orgs (id),
    client_counter bigint NOT NULL CHECK (client_counter > 0)
);

-- Idempotency records for `POST /copy_weights`, keyed by the caller's
-- `X-Idempotency-Key` header so retries across servers return the same copy
-- without duplicating checkpoints. Only `copy_weights` and sweeps touch this
-- table, so it is not published.
CREATE TABLE weight_copies (
    org_id text NOT NULL REFERENCES orgs (id),
    idempotency_key text NOT NULL,
    source_path text NOT NULL,
    ttl_seconds bigint,
    session_id uuid,
    model_seq_id bigint,
    destination_project_id text,
    tinker_path text NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (org_id, idempotency_key)
);

CREATE INDEX weight_copies_created_at ON weight_copies (created_at);

-- Storage checks sum an org's checkpoints.
CREATE INDEX checkpoints_org_id ON checkpoints (org_id);

-- Lists and searches an org's named checkpoints newest first.
CREATE INDEX checkpoints_org_created ON checkpoints (org_id, created_at DESC, id DESC)
WHERE name IS NOT NULL;

-- Lists a model's named checkpoints and resolves its latest checkpoints.
CREATE INDEX checkpoints_model_created ON checkpoints (
    org_id, model_id, created_at DESC, seq DESC, id DESC
)
WHERE name IS NOT NULL;

-- Counts an org's models for its limit.
CREATE INDEX models_org_id ON models (org_id, session_id);

-- Lists an org's training runs newest first.
CREATE INDEX models_org_created ON models (org_id, created_at DESC, id DESC);

-- Lease renewals and retention scans touch only models still active or waiting
-- for their trainer to drop state, so ended models kept for checkpoints do not
-- slow them down.
CREATE INDEX models_active ON models (id)
WHERE ended_at IS NULL OR worker_id IS NOT NULL;

CREATE PUBLICATION metrl FOR TABLE orgs, api_keys, workers, servers, tasks, checkpoints;
