-- The org's named checkpoints and the bytes they hold. Unnamed sampler saves
-- back a sampling client only, as in Tinker, and do not count; expired ones
-- stop counting before a sweep deletes them.
SELECT count(*) AS checkpoints, coalesce(sum(size_bytes), 0)::bigint AS size_bytes
FROM checkpoints
WHERE org_id = $1 AND name IS NOT NULL AND (expires_at IS NULL OR expires_at > now())
