-- How many outcome commits wait on a row lock.
SELECT count(*) FROM pg_stat_activity
WHERE datname = current_database() AND wait_event_type = 'Lock'
    AND query LIKE '%UPDATE tasks SET outcome%'
