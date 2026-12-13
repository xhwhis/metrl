UPDATE models SET worker_id = $3, worker_epoch = $5
WHERE id = $1 AND generation = $2 AND org_id = $4 AND worker_epoch <= $5
