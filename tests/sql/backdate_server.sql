-- Moves a server's liveness deadline back by `age` seconds so dead-server
-- expiry and home failover can be exercised without waiting for `ALIVE_TTL`.
UPDATE servers
SET alive_until = alive_until - make_interval(secs => (:'age')::double precision)
WHERE peer_addr = :'peer_addr'
