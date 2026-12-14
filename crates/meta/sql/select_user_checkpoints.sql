-- One page of an org's live named checkpoints, newest first.
SELECT id, model_id, kind, name, base, size_bytes, user_metadata, created_at, expires_at
FROM checkpoints
WHERE org_id = $1
    AND name IS NOT NULL
    AND (expires_at IS NULL OR expires_at > now())
ORDER BY created_at DESC, id DESC
LIMIT $2::bigint OFFSET $3::bigint
