-- Records what the trainer answered the attempt $3 at the task $1/$2 of org $4
-- with: result $5 and, for `error`, the call's status $6.
UPDATE task_attempts SET ended_at = now(), result = $5, error = $6
WHERE model_id = $1 AND seq = $2 AND id = $3 AND org_id = $4
