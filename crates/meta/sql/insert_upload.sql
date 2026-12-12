-- Records an upload of the org's whose signed URLs expire $6 seconds from now,
-- unless the org already holds $7 live unfinished uploads. Callers hold
-- `lock_org_quota` so concurrent starts serialize against the limit.
INSERT INTO uploads (id, org_id, base, lora_rank, prefix, expires_at)
SELECT $1, $2, $3, $4, $5, now() + make_interval(secs => $6)
WHERE (
    SELECT count(*) FROM uploads
    WHERE org_id = $2 AND expires_at > now()
) < $7::bigint
