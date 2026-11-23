-- Holds off every other `migrate` of this database until the transaction
-- ends, so of several that start on an empty database one creates the
-- schema and the others find it.
SELECT pg_advisory_xact_lock(hashtext('metrl_migrate'))
