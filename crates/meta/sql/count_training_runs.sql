SELECT count(*)::bigint AS total
FROM models
WHERE org_id = $1
