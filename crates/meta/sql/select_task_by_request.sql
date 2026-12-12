SELECT
    model_id, seq, request_id, org_id, input, outcome,
    EXTRACT(EPOCH FROM now() - created_at)::double precision AS created_age,
    EXTRACT(EPOCH FROM now() - completed_at)::double precision AS completed_age,
    trace_ctx
FROM tasks
WHERE request_id = $1 AND org_id = $2
