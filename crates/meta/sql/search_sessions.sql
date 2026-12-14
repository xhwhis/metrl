-- Keyset-paginated search over an org's sessions, newest first, with live
-- named checkpoint counts and storage totals.
SELECT
    s.id,
    s.org_id,
    s.created_at,
    s.expires_at > now() AS active,
    s.finish_reason,
    s.finish_detail,
    s.display_name,
    s.user_metadata,
    ckpt.checkpoints_count,
    ckpt.checkpoint_storage_bytes
FROM sessions s
LEFT JOIN LATERAL (
    SELECT
        count(*)::bigint AS checkpoints_count,
        COALESCE(sum(c.size_bytes) FILTER (WHERE c.first_for_prefix), 0)::bigint
            AS checkpoint_storage_bytes
    FROM (
        SELECT
            c.size_bytes,
            row_number() OVER (PARTITION BY c.prefix) = 1 AS first_for_prefix
        FROM models m
        JOIN checkpoints c ON c.model_id = m.id AND c.org_id = m.org_id
        WHERE m.session_id = s.id
            AND m.org_id = s.org_id
            AND c.name IS NOT NULL
            AND (c.expires_at IS NULL OR c.expires_at > now())
    ) c
) ckpt ON true
WHERE s.org_id = $1
    AND (
        NOT $2::boolean
        OR ($3::uuid IS NOT NULL AND s.id = $3::uuid)
        OR (
            $4::text[] IS NOT NULL
            AND s.display_name IS NOT NULL
            AND NOT EXISTS (
                SELECT 1
                FROM unnest($4::text[]) AS pat
                WHERE s.display_name NOT ILIKE pat ESCAPE '\'
            )
        )
    )
    AND s.user_metadata @> $5::jsonb
    AND (
        NOT $6::boolean
        OR ($7::boolean AND s.finish_reason IS NULL AND s.expires_at > now())
        OR (s.finish_reason = ANY($8::text[]))
    )
    AND ($9::timestamptz IS NULL OR (s.created_at, s.id) < ($9::timestamptz, $10::uuid))
ORDER BY s.created_at DESC, s.id DESC
LIMIT $11::bigint
