INSERT INTO workers (id, addr, bases, alive_until)
VALUES ($1, $2, $3, now() + make_interval(secs => $4::double precision))
ON CONFLICT (id) DO UPDATE
SET addr = excluded.addr, bases = excluded.bases, alive_until = excluded.alive_until
