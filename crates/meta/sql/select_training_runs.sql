-- One page of an org's training runs, newest first, each with its latest
-- request time and newest live named training and sampler checkpoints.
SELECT
    m.id,
    m.org_id,
    m.base,
    m.lora_rank,
    m.user_metadata,
    GREATEST(
        m.created_at,
        COALESCE(
            (SELECT max(t.created_at) FROM tasks t WHERE t.model_id = m.id AND t.org_id = m.org_id),
            m.created_at
        ),
        COALESCE(
            (
                SELECT max(c.created_at) FROM checkpoints c
                WHERE c.model_id = m.id AND c.org_id = m.org_id
            ),
            m.created_at
        )
    ) AS last_request_at,
    tc.id AS tc_id,
    tc.name AS tc_name,
    tc.base AS tc_base,
    tc.size_bytes AS tc_size_bytes,
    tc.user_metadata AS tc_user_metadata,
    tc.created_at AS tc_created_at,
    tc.expires_at AS tc_expires_at,
    sc.id AS sc_id,
    sc.name AS sc_name,
    sc.base AS sc_base,
    sc.size_bytes AS sc_size_bytes,
    sc.user_metadata AS sc_user_metadata,
    sc.created_at AS sc_created_at,
    sc.expires_at AS sc_expires_at
FROM models m
LEFT JOIN LATERAL (
    SELECT c.id, c.name, c.base, c.size_bytes, c.user_metadata, c.created_at, c.expires_at
    FROM checkpoints c
    WHERE c.model_id = m.id
        AND c.org_id = m.org_id
        AND c.kind = 'training'
        AND c.name IS NOT NULL
        AND (c.expires_at IS NULL OR c.expires_at > now())
    ORDER BY c.created_at DESC, c.seq DESC, c.id DESC
    LIMIT 1
) tc ON true
LEFT JOIN LATERAL (
    SELECT c.id, c.name, c.base, c.size_bytes, c.user_metadata, c.created_at, c.expires_at
    FROM checkpoints c
    WHERE c.model_id = m.id
        AND c.org_id = m.org_id
        AND c.kind = 'sampler'
        AND c.name IS NOT NULL
        AND (c.expires_at IS NULL OR c.expires_at > now())
    ORDER BY c.created_at DESC, c.seq DESC, c.id DESC
    LIMIT 1
) sc ON true
WHERE m.org_id = $1
ORDER BY m.created_at DESC, m.id DESC
LIMIT $2::bigint OFFSET $3::bigint
