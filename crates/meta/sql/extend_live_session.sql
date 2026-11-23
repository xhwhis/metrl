-- Extends the session to expire `$3` seconds from now, if it is the org's and
-- live, and returns it. A session that expired stays expired.
UPDATE sessions
SET expires_at = now() + make_interval(secs => $3::double precision)
WHERE id = $1 AND org_id = $2 AND expires_at > now()
RETURNING id
