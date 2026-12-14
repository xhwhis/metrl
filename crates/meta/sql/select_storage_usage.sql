-- The org's live checkpoints (named and unnamed) and the unique bytes they
-- hold; copies sharing an object prefix are counted once. Expired ones stop
-- counting before a sweep deletes them.
SELECT
    count(*)::bigint AS checkpoints,
    coalesce(sum(size_bytes) FILTER (WHERE first_for_prefix), 0)::bigint AS size_bytes
FROM (
    SELECT
        size_bytes,
        row_number() OVER (PARTITION BY prefix) = 1 AS first_for_prefix
    FROM checkpoints
    WHERE org_id = $1 AND (expires_at IS NULL OR expires_at > now())
) live
