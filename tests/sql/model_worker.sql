-- The trainer recorded on `model`, or empty once released or never bound.
SELECT coalesce(worker_id::text, '') FROM models WHERE id = :'model'
