SELECT id
FROM models
WHERE session_id = $1 AND org_id = $2
ORDER BY created_at ASC, id ASC
