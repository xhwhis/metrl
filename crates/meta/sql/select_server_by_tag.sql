SELECT
    id,
    tag,
    peer_addr,
    EXTRACT(EPOCH FROM alive_until - now())::double precision AS alive_for
FROM servers
WHERE tag = $1
