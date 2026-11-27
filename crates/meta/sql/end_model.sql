-- Ends the model locked by `lock_model_to_end.sql` and records `$3` as the
-- outcome of each of its tasks still pending.
WITH failed AS (
    UPDATE tasks SET outcome = $3, completed_at = now()
    WHERE model_id = $1 AND org_id = $2 AND outcome IS NULL
)
UPDATE models SET ended_at = now()
WHERE id = $1 AND org_id = $2
