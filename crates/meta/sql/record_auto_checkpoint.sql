-- Records the auto checkpoint of seq $3 and keeps only it and the newest one
-- before it, all only for the owning generation. `owned` is false once a newer
-- generation took the model over or its owner ended it.
WITH owner AS (
    SELECT id FROM models
    WHERE id = $1 AND generation = $2 AND org_id = $4 AND ended_at IS NULL
    FOR NO KEY UPDATE
),
inserted AS (
    INSERT INTO auto_checkpoints (model_id, org_id, seq, prefix)
    SELECT $1::text, $4::text, $3::bigint, $5::text FROM owner
    ON CONFLICT (model_id, seq) DO NOTHING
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
