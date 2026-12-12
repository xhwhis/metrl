-- Records that the owner of model $1 at generation $3 sent its task $2, of
-- org $4, to the trainer $5.
INSERT INTO task_attempts (model_id, seq, generation, org_id, worker_id)
VALUES ($1, $2, $3, $4, $5)
RETURNING id
