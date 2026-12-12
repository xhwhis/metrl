-- Deletes every org's auto checkpoints for models that ended and whose trainer
-- dropped their state; no trainer can bind or replay them again.
DELETE FROM auto_checkpoints a
USING models m
WHERE m.id = a.model_id AND m.org_id = a.org_id
    AND m.ended_at IS NOT NULL AND m.worker_id IS NULL
