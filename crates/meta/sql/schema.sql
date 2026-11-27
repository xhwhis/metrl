CREATE TABLE orgs (
    -- Object keys start with `orgs/{id}/`, so an id must not reach outside its
    -- prefix.
    id text PRIMARY KEY CHECK (id ~ '^[A-Za-z0-9_-]+$'),
    -- Named checkpoints may hold this many bytes before saves fail; NULL has
    -- no limit.
    max_storage_bytes bigint CHECK (max_storage_bytes >= 0),
    -- The org's share of each worker's engine calls while orgs wait for them.
    weight integer NOT NULL DEFAULT 1 CHECK (weight > 0),
    -- Models whose session is live; creating one more answers 429. NULL has
    -- no limit.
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

CREATE TABLE workers (
    id uuid PRIMARY KEY,
    addr text NOT NULL,
    bases jsonb NOT NULL,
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
    -- while the session is live.
    session_id uuid NOT NULL,
    -- The call that created it, whose future answers with the model.
    request_id uuid NOT NULL UNIQUE,
    base text NOT NULL,
    base_revision text NOT NULL,
    arch text NOT NULL,
    tokenizer_id text NOT NULL,
    lora_rank integer NOT NULL CHECK (lora_rank > 0),
    seed bigint NOT NULL,
    -- The training checkpoint a model created by `load_weights` starts from:
    -- the path the request named, and the files it named then.
    source_path text,
    source_prefix text,
    source_optimizer boolean,
    CHECK (
        (source_path IS NULL) = (source_prefix IS NULL)
        AND (source_path IS NULL) = (source_optimizer IS NULL)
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
    -- The trainer that holds the model's state. Cleared once the model ended
    -- and that trainer dropped it.
    worker_id uuid,
    -- When its owner ended the model, after its session ended. It takes no
    -- more tasks, and no server takes it once its trainer dropped its state.
    ended_at timestamptz,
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

CREATE TABLE checkpoints (
    -- The request id of the save that wrote it. An unnamed save's id is also
    -- the sampling session id it answers with.
    id uuid PRIMARY KEY,
    org_id text NOT NULL REFERENCES orgs (id),
    model_id text NOT NULL,
    FOREIGN KEY (model_id, org_id) REFERENCES models (id, org_id),
    seq bigint NOT NULL CHECK (seq > 0),
    -- `training` holds the trainer's state for `load_weights`; `sampler`
    -- holds an adapter that samplers load.
    kind text NOT NULL CHECK (kind IN ('training', 'sampler')),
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
    size_bytes bigint NOT NULL CHECK (size_bytes >= 0),
    -- NULL never expires.
    ttl_seconds bigint CHECK (ttl_seconds >= 3600),
    expires_at timestamptz,
    user_metadata jsonb NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now()
);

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
    created_at timestamptz NOT NULL DEFAULT now()
);

-- Counts an org's live sessions for its limit.
CREATE INDEX sessions_org_id ON sessions (org_id, expires_at);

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

-- Counts an org's models for its limit.
CREATE INDEX models_org_id ON models (org_id, session_id);

CREATE PUBLICATION metrl FOR TABLE orgs, api_keys, workers, servers, tasks, checkpoints;
