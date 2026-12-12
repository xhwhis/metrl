-- Taken by each registration until its transaction ends, so two workers that
-- register one base name at different revisions or context lengths cannot
-- both pass the check.
SELECT pg_advisory_xact_lock(hashtext('metrl_worker_registration'))
