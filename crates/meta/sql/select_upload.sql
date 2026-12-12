-- The org's upload, unless its signed URLs expired.
SELECT base, lora_rank, prefix FROM uploads
WHERE id = $1 AND org_id = $2 AND expires_at > now()
