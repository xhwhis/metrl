SELECT
    id,
    addr,
    bases,
    EXTRACT(EPOCH FROM alive_until - now())::double precision AS alive_for
FROM workers
