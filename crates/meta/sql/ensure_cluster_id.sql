-- Records `$1` as this database's cluster id if none is stored yet, and
-- returns the stored id. `DO UPDATE` re-reads the committed row on a
-- concurrent startup race so every replica observes the same id.
INSERT INTO cluster (id)
VALUES ($1)
ON CONFLICT (singleton) DO UPDATE SET id = cluster.id
RETURNING id
