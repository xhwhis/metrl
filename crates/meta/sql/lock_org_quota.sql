-- Taken until the transaction ends so concurrent creations of one kind for the
-- same org see each other's committed rows before checking their limit.
SELECT pg_advisory_xact_lock(hashtext($1), hashtext($2))
