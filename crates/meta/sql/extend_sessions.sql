-- Extends the live sessions among `$1`, each of the org at the same position
-- in `$2`, to expire `$3` seconds from now, and returns them. An expired
-- session stays expired.
UPDATE sessions
SET expires_at = now() + make_interval(secs => $3::double precision)
WHERE (id, org_id) IN (SELECT * FROM unnest($1::uuid[], $2::text[]))
    -- The time at the check, not at the statement's start, so an
    -- extension that waited for a finish on the row sees it ended.
    AND expires_at > clock_timestamp()
RETURNING id
