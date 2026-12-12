-- Every org's tasks, with whether each result expired, $1 seconds after it was
-- recorded.
SELECT
    t.org_id, t.model_id, t.seq, t.request_id, t.outcome,
    t.completed_at IS NOT NULL
    AND t.completed_at < now() - make_interval(secs => $1) AS expired
FROM tasks t
