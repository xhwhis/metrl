-- Sets Postgres's server-side statement timeout on the dedicated sweep
-- connection so large retention deletes can run up to the sweep timeout
-- while normal pooled connections keep a shorter timeout.
SELECT set_config('statement_timeout', $1, false)
