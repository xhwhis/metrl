-- Deletes every org's models that ended at least $1 seconds ago, whose trainer
-- dropped their state, whose session is gone, and that no tasks, auto
-- checkpoints, or checkpoints still reference. Keeping a model for $1 seconds
-- past its end keeps its creation future readable for `result_ttl`, after
-- which the missing id answers 400 by its UUIDv7 age.
DELETE FROM models m
WHERE m.ended_at IS NOT NULL
    AND m.worker_id IS NULL
    AND m.ended_at < now() - make_interval(secs => $1)
    AND NOT EXISTS (
        SELECT FROM sessions s WHERE s.id = m.session_id AND s.org_id = m.org_id
    )
    AND NOT EXISTS (
        SELECT FROM tasks t WHERE t.model_id = m.id AND t.org_id = m.org_id
    )
    AND NOT EXISTS (
        SELECT FROM auto_checkpoints a WHERE a.model_id = m.id AND a.org_id = m.org_id
    )
    AND NOT EXISTS (
        SELECT FROM checkpoints c WHERE c.model_id = m.id AND c.org_id = m.org_id
    )
