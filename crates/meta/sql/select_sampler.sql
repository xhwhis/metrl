-- A sampling session, while its session is live.
SELECT
    s.id, s.session_id, s.org_id, s.seq, s.base, s.base_revision,
    s.checkpoint_id, s.checkpoint_model, s.checkpoint_name, s.checkpoint_prefix
FROM samplers s
JOIN sessions p ON p.id = s.session_id
WHERE s.id = $1 AND s.org_id = $2 AND p.expires_at > now()
