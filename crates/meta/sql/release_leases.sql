-- Ends this server's leases now, as it stops. It stays their last owner and
-- renews no more, so the next owner is ranked among the other servers.
UPDATE models SET lease_until = now()
WHERE owner_server = $1 AND lease_until > now()
