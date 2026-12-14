SELECT id, display_name, user_metadata
FROM sessions
WHERE id = $1 AND org_id = $2
