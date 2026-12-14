-- Creates a session expiring `$3` seconds from now, unless the org already
-- holds `$4` live ones. Callers hold `lock_org_quota` so concurrent creates
-- serialize against the limit.
INSERT INTO sessions (id, org_id, expires_at, tags, display_name, user_metadata, sdk_version)
SELECT
    $1::uuid, $2::text, now() + make_interval(secs => $3::double precision),
    $5::text[], $6::text, $7::jsonb, $8::text
WHERE (SELECT count(*) FROM sessions WHERE org_id = $2 AND expires_at > now()) < $4::bigint
