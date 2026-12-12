-- The org's live checkpoints (named and unnamed) and the bytes they hold.
-- Expired ones stop counting before a sweep deletes them.
SELECT count(*) AS checkpoints, coalesce(sum(size_bytes), 0)::bigint AS size_bytes
FROM checkpoints
WHERE org_id = $1 AND (expires_at IS NULL OR expires_at > now())
