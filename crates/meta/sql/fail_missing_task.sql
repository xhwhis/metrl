-- Records a timed-out missing seq as failed and advances `applied` to it, both
-- only for the owning generation while `applied` is right before it and no task
-- took the seq first. `owned` is false once a newer generation took the model
-- over or its owner ended it. `skipped` is true once the missing seq is applied
-- (by this call or an earlier retry of it), and false when a task already
-- entered the log at this seq.
WITH owner AS (
    SELECT applied FROM models
    WHERE id = $1 AND generation = $2 AND org_id = $5 AND ended_at IS NULL
    FOR NO KEY UPDATE
),
inserted AS (
    INSERT INTO tasks (model_id, seq, request_id, org_id, input, outcome, completed_at)
    SELECT $1::text, $3::bigint, $6::uuid, $5::text, $7::jsonb, $4::jsonb, now()
    FROM owner
    WHERE applied = $3 - 1
    ON CONFLICT (model_id, seq) DO NOTHING
    RETURNING seq
),
advanced AS (
    UPDATE models SET applied = $3
    WHERE id = $1 AND generation = $2 AND org_id = $5 AND applied = $3 - 1
        AND EXISTS (SELECT FROM inserted)
)
SELECT
    EXISTS (SELECT FROM owner) AS owned,
    EXISTS (SELECT FROM inserted)
        OR EXISTS (SELECT FROM owner WHERE applied >= $3) AS skipped
