-- Ends the session now, as an hour without heartbeats would, if it is the
-- org's, and returns it, also when it had ended already.
UPDATE sessions
SET expires_at = least(expires_at, now())
WHERE id = $1 AND org_id = $2
RETURNING id
