-- Records that `$4`, the ended model's trainer, dropped its state, only for
-- the owning generation and while it is still the model's trainer, so no
-- server takes the model again. A trainer recorded since keeps the model taken
-- until its owner releases that one too.
UPDATE models SET worker_id = NULL
WHERE id = $1 AND generation = $2 AND org_id = $3 AND ended_at IS NOT NULL
    AND worker_id = $4
