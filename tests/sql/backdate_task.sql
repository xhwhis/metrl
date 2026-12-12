-- Moves a task's creation time back by `age` seconds so the 10-minute gap
-- timeout can be exercised without sleeping for 10 minutes.
UPDATE tasks SET created_at = now() - make_interval(secs => (:'age')::double precision)
WHERE model_id = :'model' AND seq = (:'seq')::bigint
