-- Reads an existing `POST /copy_weights` idempotency record after a conflict
-- on `(org_id, idempotency_key)`.
SELECT
    source_path, ttl_seconds, session_id, model_seq_id,
    destination_project_id, tinker_path
FROM weight_copies
WHERE org_id = $1 AND idempotency_key = $2
