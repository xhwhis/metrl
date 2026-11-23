-- Deletes the rows of servers that stopped without deleting their own.
DELETE FROM servers WHERE alive_until <= now() - make_interval(secs => $1::double precision)
