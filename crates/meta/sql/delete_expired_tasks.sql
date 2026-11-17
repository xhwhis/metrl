-- Deletes every org's tasks whose result expired, $1 seconds after it was
-- recorded, and that the model's newest auto checkpoint covers, so no trainer
-- replays them. Pending tasks have no `completed_at` and stay.
DELETE FROM tasks t
USING (
    SELECT model_id, org_id, max(seq) AS seq FROM auto_checkpoints
    GROUP BY model_id, org_id
) newest
WHERE newest.model_id = t.model_id AND newest.org_id = t.org_id
    AND t.seq <= newest.seq
    AND t.completed_at < now() - make_interval(secs => $1)
