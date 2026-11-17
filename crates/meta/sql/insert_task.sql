-- Appends a task to its model's log unless the seq is taken, or the model has
-- applied it already, which means a sweep deleted the task that took it.
-- Nothing is appended when the model is not in the org.
INSERT INTO tasks (model_id, seq, request_id, org_id, input, created_at)
SELECT $1::text, $2::bigint, $3::uuid, $4::text, $5::jsonb, $6::timestamptz
FROM models
WHERE id = $1 AND org_id = $4 AND applied < $2
ON CONFLICT (model_id, seq) DO NOTHING
