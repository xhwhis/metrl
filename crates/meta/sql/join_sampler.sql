-- Allocates the next client_counter (starting at 1; 0 is the original client)
-- for a live sampling session or unexpired sampler checkpoint of `$2`. Returns
-- no row when the sampler does not exist, ended, or belongs to another org.
WITH live AS (
    SELECT s.id
    FROM samplers s
    JOIN sessions p ON p.id = s.session_id
    WHERE s.id = $1 AND s.org_id = $2 AND p.expires_at > now()
    UNION ALL
    SELECT c.id
    FROM checkpoints c
    WHERE c.id = $1 AND c.org_id = $2 AND c.kind = 'sampler'
        AND (c.expires_at IS NULL OR c.expires_at > now())
    LIMIT 1
)
INSERT INTO sampler_clones (sampler_id, org_id, client_counter)
SELECT id, $2, 1 FROM live
ON CONFLICT (sampler_id) DO UPDATE
    SET client_counter = sampler_clones.client_counter + 1
RETURNING client_counter
