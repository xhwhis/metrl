-- Every org's tasks, with whether each result expired, $1 seconds after it was
-- recorded, and whether the model's newest auto checkpoint covers the task, so
-- no trainer replays it.
SELECT
    t.org_id, t.model_id, t.seq, t.request_id, t.outcome,
    t.completed_at IS NOT NULL
    AND t.completed_at < now() - make_interval(secs => $1) AS expired,
    t.seq <= coalesce(newest.seq, 0) AS covered
FROM tasks t
LEFT JOIN (
    SELECT model_id, org_id, max(seq) AS seq FROM auto_checkpoints
    GROUP BY model_id, org_id
) newest ON newest.model_id = t.model_id AND newest.org_id = t.org_id
