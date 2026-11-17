SELECT seq, prefix FROM auto_checkpoints
WHERE model_id = $1 AND org_id = $2
ORDER BY seq DESC
LIMIT 1
