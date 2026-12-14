-- Records a save's outcome with the checkpoint of kind $13 it wrote, and
-- advances `applied`, all only for the owning generation. When another of the
-- model's checkpoints of that kind holds the name, replaces it if $14 is set
-- or it expired, which reads as deleted, and otherwise records the name-taken
-- outcome and no checkpoint. `owned` is false once a newer generation took the
-- model over or its owner ended it, and `name_taken` is true when this
-- recorded the name-taken outcome. A task that is already applied records
-- nothing.
WITH owner AS (
    SELECT applied, base, base_revision, lora_rank, train_mlp, train_attn, train_unembed FROM models
    WHERE id = $1 AND generation = $2 AND org_id = $6 AND ended_at IS NULL
    FOR NO KEY UPDATE
),
inserted AS (
    INSERT INTO checkpoints (
        id, org_id, model_id, seq, kind, name, inflight, prefix, base, base_revision,
        lora_rank, train_mlp, train_attn, train_unembed,
        size_bytes, ttl_seconds, expires_at, user_metadata
    )
    SELECT
        $7::uuid, $6::text, $1::text, $3::bigint, $13::text, $8::text, $15::boolean, $9::text,
        base, base_revision, lora_rank, train_mlp, train_attn, train_unembed,
        $10::bigint, $11::bigint,
        now() + make_interval(secs => $11::bigint), $12::jsonb
    FROM owner
    WHERE applied < $3
    ON CONFLICT (model_id, kind, name) DO UPDATE SET
        id = EXCLUDED.id, seq = EXCLUDED.seq, prefix = EXCLUDED.prefix,
        size_bytes = EXCLUDED.size_bytes, ttl_seconds = EXCLUDED.ttl_seconds,
        expires_at = EXCLUDED.expires_at, user_metadata = EXCLUDED.user_metadata,
        created_at = EXCLUDED.created_at
    WHERE $14::boolean OR checkpoints.expires_at <= now()
    RETURNING id, prefix, old.prefix AS replaced_prefix
),
retired AS (
    INSERT INTO retired_prefixes (prefix, org_id)
    SELECT replaced_prefix, $6::text FROM inserted
    WHERE replaced_prefix IS NOT NULL AND replaced_prefix <> prefix
    ON CONFLICT (prefix) DO UPDATE
        SET retired_at = GREATEST(retired_prefixes.retired_at, now())
),
recorded AS (
    UPDATE tasks
    SET
        outcome = CASE WHEN EXISTS (SELECT FROM inserted) THEN $4::jsonb ELSE $5::jsonb END,
        completed_at = now()
    WHERE model_id = $1 AND seq = $3 AND org_id = $6 AND outcome IS NULL
        AND EXISTS (SELECT FROM owner WHERE applied < $3)
    RETURNING seq
),
advanced AS (
    UPDATE models SET applied = $3
    WHERE id = $1 AND generation = $2 AND org_id = $6 AND applied < $3
        AND EXISTS (SELECT FROM recorded WHERE seq = $3)
)
SELECT
    EXISTS (SELECT FROM owner) AS owned,
    EXISTS (SELECT FROM recorded) AS recorded,
    EXISTS (SELECT FROM recorded) AND NOT EXISTS (SELECT FROM inserted) AS name_taken
