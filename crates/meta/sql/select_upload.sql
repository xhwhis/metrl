-- The org's upload, unless its signed URLs expired.
SELECT base, lora_rank, train_mlp, train_attn, train_unembed, prefix FROM uploads
WHERE id = $1 AND org_id = $2 AND expires_at > now()
