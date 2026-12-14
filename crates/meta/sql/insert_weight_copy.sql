-- Claims an `X-Idempotency-Key` for `POST /copy_weights` inside the copy
-- transaction. Inserts nothing when the key was already claimed by the org,
-- waiting for a concurrent writer to commit or roll back first.
INSERT INTO weight_copies (
    org_id, idempotency_key, source_path, ttl_seconds,
    session_id, model_seq_id, destination_project_id, tinker_path
)
VALUES ($1, $2, $3, $4, $5, $6, $7, $8)
ON CONFLICT (org_id, idempotency_key) DO NOTHING
