-- One page of an org's session ids, newest first.
SELECT id
FROM sessions
WHERE org_id = $1
ORDER BY created_at DESC, id DESC
LIMIT $2::bigint OFFSET $3::bigint
