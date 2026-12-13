-- Records the auto checkpoint of seq $3 and keeps only it and the newest one
-- before it, all only for the owning generation. When this is the model's
-- first auto checkpoint and the model started from a checkpoint, retires
-- `source_prefix` for `sweep.grace` so an in-flight Bind that resolved `None`
-- just before still finds those files. `owned` is false once a newer
-- generation took the model over or its owner ended it.
WITH owner AS (
    SELECT id, source_prefix FROM models
    WHERE id = $1 AND generation = $2 AND org_id = $4 AND ended_at IS NULL
    FOR NO KEY UPDATE
),
had_auto AS (
    SELECT EXISTS (
        SELECT FROM auto_checkpoints
        WHERE model_id = $1 AND org_id = $4
    ) AS any
),
inserted AS (
    INSERT INTO auto_checkpoints (model_id, org_id, seq, prefix)
    SELECT $1::text, $4::text, $3::bigint, $5::text FROM owner
    ON CONFLICT (model_id, seq) DO NOTHING
    RETURNING seq
),
retired AS (
    INSERT INTO retired_prefixes (prefix, org_id)
    SELECT owner.source_prefix, $4::text
    FROM owner, had_auto
    WHERE owner.source_prefix IS NOT NULL
        AND NOT had_auto.any
        AND EXISTS (SELECT FROM inserted)
    ON CONFLICT (prefix) DO UPDATE
        SET retired_at = GREATEST(retired_prefixes.retired_at, now())
),
trimmed AS (
    DELETE FROM auto_checkpoints
    WHERE model_id = $1 AND org_id = $4 AND EXISTS (SELECT FROM owner)
        AND seq < (
            SELECT max(seq) FROM auto_checkpoints
            WHERE model_id = $1 AND org_id = $4 AND seq < $3
        )
)
SELECT EXISTS (SELECT FROM owner) AS owned
