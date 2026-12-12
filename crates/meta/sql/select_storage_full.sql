-- Whether the org's live checkpoints hold at least its storage limit,
-- excluding a named checkpoint that this save is overwriting. Expired ones
-- stop counting before a sweep deletes them.
SELECT coalesce(
    (
        SELECT sum(size_bytes) FROM checkpoints
        WHERE org_id = o.id
            AND (expires_at IS NULL OR expires_at > now())
            AND (
                $2::text IS NULL
                OR (model_id, kind, name) IS DISTINCT FROM ($2, $3::text, $4::text)
            )
    ),
    0
) >= o.max_storage_bytes AS full
FROM orgs o
WHERE o.id = $1 AND o.max_storage_bytes IS NOT NULL
