-- Deletes every org's tasks whose result expired, $1 seconds after it was
-- recorded, and that no trainer can replay: either the model's newest auto
-- checkpoint covers the task, or the model ended and its trainer dropped its
-- state. Pending tasks have no `completed_at` and stay.
DELETE FROM tasks t
USING models m
LEFT JOIN (
    SELECT model_id, org_id, max(seq) AS seq FROM auto_checkpoints
    GROUP BY model_id, org_id
) newest ON newest.model_id = m.id AND newest.org_id = m.org_id
WHERE m.id = t.model_id AND m.org_id = t.org_id
    AND t.completed_at < now() - make_interval(secs => $1)
    AND (
        t.seq <= newest.seq
        OR (m.ended_at IS NOT NULL AND m.worker_id IS NULL)
    )
