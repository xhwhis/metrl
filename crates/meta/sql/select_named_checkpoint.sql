-- An expired checkpoint reads as deleted before a sweep deletes it.
SELECT
    id, org_id, model_id, seq, kind, name, inflight, prefix, base, base_revision, lora_rank,
    expires_at
FROM checkpoints
WHERE model_id = $1 AND kind = $2 AND name = $3 AND org_id = $4
    AND (expires_at IS NULL OR expires_at > now())
