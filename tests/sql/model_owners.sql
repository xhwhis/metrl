-- Each model whose lease runs, and the id and peer address of the server
-- holding it.
SELECT models.id, servers.id, servers.peer_addr FROM models
JOIN servers ON servers.id = models.owner_server
WHERE models.lease_until > now()
ORDER BY models.id
