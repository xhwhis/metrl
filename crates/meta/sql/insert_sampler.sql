-- Creates a sampling session unless its session already has one at the seq,
-- the session ended, or the org already holds `$11` on live sessions. Callers
-- hold `lock_org_quota` so concurrent creates serialize against the limit.
-- Returns whether the session is the org's and live.
WITH session AS (
    -- Key share lock keeps a concurrent sweep from deleting the session before
    -- the insert's foreign-key check runs.
    SELECT expires_at > now() AS live FROM sessions WHERE id = $2 AND org_id = $3
    FOR KEY SHARE
),
created AS (
    INSERT INTO samplers (
        id, session_id, org_id, seq, base, base_revision,
        checkpoint_id, checkpoint_model, checkpoint_name, checkpoint_prefix
    )
    SELECT
        $1::uuid, $2::uuid, $3::text, $4::bigint, $5::text, $6::text,
        $7::uuid, $8::text, $9::text, $10::text
    FROM session
    WHERE session.live AND (
        SELECT count(*) FROM samplers s
        JOIN sessions p ON p.id = s.session_id
        WHERE s.org_id = $3 AND p.expires_at > now()
    ) < $11::bigint
    ON CONFLICT (session_id, seq) DO NOTHING
)
SELECT EXISTS (SELECT FROM session WHERE live) AS live
