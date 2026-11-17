CREATE TABLE orgs (
    -- Object keys start with `orgs/{id}/`, so an id must not reach outside its
    -- prefix.
    id text PRIMARY KEY CHECK (id ~ '^[A-Za-z0-9_-]+$'),
    -- Named checkpoints may hold this many bytes before saves fail; NULL has
    -- no limit.
    max_storage_bytes bigint CHECK (max_storage_bytes >= 0),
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

CREATE TABLE models (
    -- `{session}:train:{model_seq_id}`, so a retried `create_model` or
    -- `load_weights` finds the model it created first.
    id text PRIMARY KEY,
    org_id text NOT NULL REFERENCES orgs (id),
    UNIQUE (id, org_id),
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
    -- Every task up to this seq has run or failed.
    applied bigint NOT NULL DEFAULT 0,
    -- The trainer that holds the model's state.
    worker_id uuid,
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

CREATE PUBLICATION metrl FOR TABLE api_keys, workers, tasks, checkpoints;
