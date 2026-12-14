-- Live servers' ids and peer addresses so failover tests can compute the
-- rendezvous ranking deterministically and kill an exact role (home vs holder).
SELECT id, peer_addr FROM servers WHERE alive_until > now() ORDER BY id
