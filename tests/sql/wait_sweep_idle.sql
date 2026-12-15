-- Waits until any in-flight sweep finishes and releases `metrl_sweep` so tests
-- do not backdate object mtimes under a sweep whose Postgres snapshot predates
-- the objects' committed rows.
SELECT pg_advisory_xact_lock(hashtext('metrl_sweep'))
