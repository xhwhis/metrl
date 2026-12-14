-- Live named checkpoints of one model in the org, newest first.
SELECT id, model_id, kind, name, base, size_bytes, user_metadata, created_at, expires_at
FROM checkpoints
WHERE model_id = $1
    AND org_id = $2
    AND name IS NOT NULL
    AND (expires_at IS NULL OR expires_at > now())
ORDER BY created_at DESC, seq DESC, id DESC
