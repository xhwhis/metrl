INSERT INTO workers (id, addr, bases, max_engine_calls, alive_until)
VALUES ($1, $2, $3, $4, now() + make_interval(secs => $5::double precision))
ON CONFLICT (id) DO UPDATE
SET addr = excluded.addr,
    bases = excluded.bases,
    max_engine_calls = excluded.max_engine_calls,
    alive_until = excluded.alive_until
