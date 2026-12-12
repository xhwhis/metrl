-- Keeps a re-registering worker alive `$4` seconds from now without rewriting
-- its `bases` JSONB when neither address nor bases changed.
UPDATE workers
SET alive_until = now() + make_interval(secs => $4::double precision)
WHERE id = $1 AND addr = $2 AND bases = $3
