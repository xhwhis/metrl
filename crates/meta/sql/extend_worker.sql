-- Keeps a re-registering worker alive `$5` seconds from now without rewriting
-- its `bases` JSONB when address, bases, and capacity did not change.
UPDATE workers
SET alive_until = now() + make_interval(secs => $5::double precision)
WHERE id = $1 AND addr = $2 AND bases = $3 AND max_engine_calls = $4
