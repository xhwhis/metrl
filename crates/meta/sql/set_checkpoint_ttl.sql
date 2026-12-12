-- Sets the model's live checkpoint of the kind and name in the org to expire
-- $5 seconds from now, or never when $5 is NULL; an expired one already reads
-- as deleted.
UPDATE checkpoints
SET ttl_seconds = $5, expires_at = now() + make_interval(secs => $5::bigint)
WHERE model_id = $1 AND kind = $2 AND name = $3 AND org_id = $4
    AND (expires_at IS NULL OR expires_at > now())
