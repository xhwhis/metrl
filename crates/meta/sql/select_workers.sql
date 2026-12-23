SELECT
    id,
    addr,
    bases,
    max_engine_calls,
    EXTRACT(EPOCH FROM alive_until - now())::double precision AS alive_for
FROM workers
