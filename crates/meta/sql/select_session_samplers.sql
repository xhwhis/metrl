-- Sampling sessions belonging to session $1 of org $2: both explicit rows in
-- `samplers` and live unnamed sampler checkpoints whose id acts as a sampling
-- session id.
SELECT id
FROM (
    SELECT id, created_at
    FROM samplers
    WHERE session_id = $1 AND org_id = $2
    UNION ALL
    SELECT c.id, c.created_at
    FROM checkpoints c
    JOIN models m ON m.id = c.model_id AND m.org_id = c.org_id
    WHERE m.session_id = $1
        AND c.org_id = $2
        AND c.kind = 'sampler'
        AND c.name IS NULL
        AND (c.expires_at IS NULL OR c.expires_at > now())
) session_samplers
ORDER BY created_at ASC, id ASC
