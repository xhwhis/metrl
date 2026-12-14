SELECT count(*)::bigint AS total
FROM checkpoints
WHERE org_id = $1
    AND name IS NOT NULL
    AND (expires_at IS NULL OR expires_at > now())
