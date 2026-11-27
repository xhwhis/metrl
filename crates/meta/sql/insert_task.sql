-- Appends a task to its model's log unless the seq is taken, the model has
-- applied it already, which means a sweep deleted the task that took it, or
-- the model ended or its session did. Returns whether it appended the task
-- and whether the model ended; no row when the model is not in the org. The
-- key share lock waits for an owner ending the model, which locks the row for
-- update, and is waited for by it, so a task appended before the model ended
-- is one the owner fails with the others pending then.
WITH model AS (
    SELECT
        applied,
        ended_at IS NOT NULL OR NOT EXISTS (
            SELECT FROM sessions s
            WHERE s.id = models.session_id AND s.org_id = models.org_id
                AND s.expires_at > now()
        ) AS ended
    FROM models
    WHERE id = $1 AND org_id = $4
    FOR KEY SHARE
),
appended AS (
    INSERT INTO tasks (model_id, seq, request_id, org_id, input, created_at, trace_ctx)
    SELECT $1::text, $2::bigint, $3::uuid, $4::text, $5::jsonb, $6::timestamptz, $7::text
    FROM model
    WHERE NOT ended AND applied < $2
    ON CONFLICT (model_id, seq) DO NOTHING
    RETURNING seq
)
SELECT
    EXISTS (SELECT FROM appended) AS appended,
    applied >= $2 AS applied,
    ended
FROM model
