-- The keys of the org $1, or of every org when $1 is NULL.
SELECT key_hash, org_id, created_at FROM api_keys
WHERE $1::text IS NULL OR org_id = $1
ORDER BY org_id, created_at
