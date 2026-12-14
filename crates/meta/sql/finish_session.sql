-- Ends the session now, as an hour without heartbeats would, if it is the
-- org's, and returns it, also when it had ended already. A client-reported
-- finish reason is first-wins and never replaces an earlier one.
UPDATE sessions
SET
    expires_at = least(expires_at, now()),
    finish_reason = COALESCE(finish_reason, $3::text),
    finish_detail = CASE
        WHEN finish_reason IS NULL AND $3::text IS NOT NULL THEN $4::text
        ELSE finish_detail
    END
WHERE id = $1 AND org_id = $2
RETURNING id
