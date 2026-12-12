-- Deletes the rows of workers that stopped without unregistering.
DELETE FROM workers WHERE alive_until <= now() - make_interval(secs => $1::double precision)
