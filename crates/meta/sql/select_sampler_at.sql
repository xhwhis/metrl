-- The sampling session a session created at a seq.
SELECT
    id, session_id, org_id, seq, base, base_revision,
    checkpoint_id, checkpoint_model, checkpoint_name, checkpoint_prefix
FROM samplers
WHERE session_id = $1 AND seq = $2 AND org_id = $3
