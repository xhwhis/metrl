-- Removes a worker's registration while its process lives on, as when servers
-- lose track of a worker that is unreachable for a while.
DELETE FROM workers WHERE addr = :'addr'
