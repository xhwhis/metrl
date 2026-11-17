-- Whether the org's named checkpoints hold at least its storage limit.
-- Expired ones stop counting before a sweep deletes them.
SELECT coalesce(
    (
        SELECT sum(size_bytes) FROM checkpoints
        WHERE org_id = o.id AND name IS NOT NULL
            AND (expires_at IS NULL OR expires_at > now())
    ),
    0
) >= o.max_storage_bytes AS full
FROM orgs o
WHERE o.id = $1 AND o.max_storage_bytes IS NOT NULL
