-- Sets the org's storage limit, creating the org if needed; NULL removes it.
INSERT INTO orgs (id, max_storage_bytes) VALUES ($1, $2)
ON CONFLICT (id) DO UPDATE SET max_storage_bytes = EXCLUDED.max_storage_bytes
