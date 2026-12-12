-- Creates a model unless a call with the same session and model_seq_id
-- already did, the session ended, or the org's models with a live session
-- reach its `max_models`. Callers hold `lock_org_quota` so concurrent creates
-- serialize against the limit. Returns whether the session is the org's and
-- live.
WITH session AS (
    SELECT expires_at > now() AS live FROM sessions WHERE id = $3 AND org_id = $2
),
created AS (
    INSERT INTO models (
        id, org_id, session_id, request_id, base, base_revision, arch, tokenizer_id,
        lora_rank, seed, source_path, source_prefix, source_adapter, source_optimizer
    )
    SELECT
        $1::text, $2::text, $3::uuid, $4::uuid, $5::text, $6::text, $7::text, $8::text,
        $9::integer, $10::bigint, $11::text, $12::text, $13::boolean, $14::boolean
    FROM orgs, session
    WHERE
        orgs.id = $2
        AND session.live
        AND (
            orgs.max_models IS NULL
            OR orgs.max_models > (
                SELECT count(*) FROM models
                JOIN sessions ON sessions.id = models.session_id
                WHERE models.org_id = $2 AND sessions.expires_at > now()
            )
        )
    ON CONFLICT (id) DO NOTHING
)
SELECT EXISTS (SELECT FROM session WHERE live) AS live
