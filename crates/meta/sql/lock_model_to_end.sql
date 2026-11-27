-- Locks the model for its owning generation as the owner ends it, and returns
-- whether it ended already and the trainer that holds its state; no row once
-- a newer generation took it over. The update lock waits for every task
-- insert holding its key share lock, so `end_model.sql`, run next in the same
-- transaction, sees each task they appended, and makes later inserts wait and
-- then find the model ended.
SELECT ended_at IS NOT NULL AS ended, worker_id FROM models
WHERE id = $1 AND generation = $2 AND org_id = $3
FOR UPDATE
