-- Extends the session to expire `$3` seconds from now if it is the org's and
-- live. Returns whether it was live, or no row when the org has no such
-- session. A session that ended stays ended.
WITH extended AS (
    UPDATE sessions
    SET expires_at = now() + make_interval(secs => $3::double precision)
    -- The time at the check, not at the statement's start, so an
    -- extension that waited for a finish on the row sees it ended.
    WHERE id = $1 AND org_id = $2 AND expires_at > clock_timestamp()
    RETURNING id
)
SELECT EXISTS (SELECT 1 FROM extended) AS live
FROM sessions
WHERE id = $1 AND org_id = $2
