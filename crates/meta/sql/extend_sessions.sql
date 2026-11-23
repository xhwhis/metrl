-- Extends the live sessions among `$1`, each of the org at the same position
-- in `$2`, to expire `$3` seconds from now, and returns them. An expired
-- session stays expired.
UPDATE sessions
SET expires_at = now() + make_interval(secs => $3::double precision)
WHERE (id, org_id) IN (SELECT * FROM unnest($1::uuid[], $2::text[]))
    AND expires_at > now()
RETURNING id
