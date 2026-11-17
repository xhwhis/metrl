-- The lock a server holds while it sweeps. It belongs to the session, so it
-- lasts until the session ends.
SELECT pg_try_advisory_lock(hashtext('metrl_sweep')) AS locked
