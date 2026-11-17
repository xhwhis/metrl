-- Deletes the model's live checkpoint of the kind and name in the org; an
-- expired one already reads as deleted. Sweeps delete its files once no row
-- names them.
DELETE FROM checkpoints
WHERE model_id = $1 AND kind = $2 AND name = $3 AND org_id = $4
    AND (expires_at IS NULL OR expires_at > now())
