-- Records a starting server alive for `$4` seconds. False when another row
-- holds the tag, so the server draws another.
INSERT INTO servers (id, tag, peer_addr, alive_until)
VALUES ($1, $2, $3, now() + make_interval(secs => $4::double precision))
ON CONFLICT (tag) DO NOTHING
