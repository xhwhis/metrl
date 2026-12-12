-- The attempts at the model $1's tasks, or only at its task $2 when $2 is not
-- NULL, in the order they started.
SELECT seq, generation, worker_id, started_at, ended_at, result, error
FROM task_attempts
WHERE model_id = $1 AND ($2::bigint IS NULL OR seq = $2)
ORDER BY seq, id
