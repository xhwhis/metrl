-- Moves a worker's liveness deadline back by `age` seconds so dead-worker
-- expiry and sweeps can be exercised without waiting for the TTL or grace.
UPDATE workers
SET alive_until = alive_until - make_interval(secs => (:'age')::double precision)
WHERE addr = :'addr'
