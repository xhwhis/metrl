-- Whether the org's live checkpoints hold at least its storage limit,
-- deduplicated by object prefix (copies share storage with their source) and
-- excluding a named checkpoint that this save is overwriting. Expired ones
-- stop counting before a sweep deletes them.
SELECT coalesce(
    (
        SELECT sum(size_bytes) FROM (
            SELECT DISTINCT ON (prefix) prefix, size_bytes
            FROM checkpoints
            WHERE org_id = o.id
                AND (expires_at IS NULL OR expires_at > now())
                AND (
                    $2::text IS NULL
                    OR (model_id, kind, name) IS DISTINCT FROM ($2, $3::text, $4::text)
                )
        ) unique_prefixes
    ),
    0
) >= o.max_storage_bytes AS full
FROM orgs o
WHERE o.id = $1 AND o.max_storage_bytes IS NOT NULL
