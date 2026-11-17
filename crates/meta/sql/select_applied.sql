-- The last seq the model applied: every task up to it has run or failed.
SELECT applied FROM models WHERE id = $1 AND org_id = $2
