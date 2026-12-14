-- Zero-copy clones the org's live named checkpoint ($2, $3, $4) into a new
-- ended (read-only) model $5 and checkpoint $9 sharing the source's object
-- prefix, with independent expiry $11 (NULL never expires). When $7 is true
-- (session-targeted copy), requires $6 to be a live session of the org.
-- `FOR KEY SHARE OF c` serializes against concurrent delete/overwrite so the
-- shared prefix stays continuously referenced in `checkpoints`.
WITH session_state AS (
    SELECT expires_at > now() AS live
    FROM sessions
    WHERE $7::boolean AND id = $6::uuid AND org_id = $1::text
),
session_ok AS (
    SELECT (NOT $7::boolean) OR EXISTS (SELECT FROM session_state WHERE live) AS ok
),
source AS (
    SELECT
        c.kind, c.name, c.prefix, c.base, c.base_revision,
        c.lora_rank, c.train_mlp, c.train_attn, c.train_unembed,
        c.size_bytes, c.user_metadata,
        m.arch, m.tokenizer_id
    FROM checkpoints c
    JOIN models m ON m.id = c.model_id AND m.org_id = c.org_id
    WHERE c.model_id = $2::text
        AND c.kind = $3::text
        AND c.name = $4::text
        AND c.org_id = $1::text
        AND (c.expires_at IS NULL OR c.expires_at > now())
        AND (SELECT ok FROM session_ok)
    FOR KEY SHARE OF c
),
model AS (
    INSERT INTO models (
        id, org_id, session_id, request_id, base, base_revision, arch, tokenizer_id,
        lora_rank, train_mlp, train_attn, train_unembed, seed,
        source_path, source_prefix, source_adapter, source_optimizer, ended_at
    )
    SELECT
        $5::text, $1::text, $6::uuid, $8::uuid, base, base_revision, arch, tokenizer_id,
        lora_rank, train_mlp, train_attn, train_unembed, 0,
        $10::text, prefix, kind <> 'training', false, now()
    FROM source
    ON CONFLICT (id) DO NOTHING
    RETURNING id
),
checkpoint AS (
    INSERT INTO checkpoints (
        id, org_id, model_id, seq, kind, name, inflight, prefix, base, base_revision,
        lora_rank, train_mlp, train_attn, train_unembed,
        size_bytes, ttl_seconds, expires_at, user_metadata
    )
    SELECT
        $9::uuid, $1::text, $5::text, 0, kind, name, false, prefix, base, base_revision,
        lora_rank, train_mlp, train_attn, train_unembed,
        size_bytes, $11::bigint,
        now() + make_interval(secs => $11::bigint), user_metadata
    FROM source
    WHERE EXISTS (SELECT FROM model)
    RETURNING id
)
SELECT
    EXISTS (SELECT FROM checkpoint) AS copied,
    EXISTS (SELECT FROM source) AS source_found,
    $7::boolean AND NOT EXISTS (SELECT FROM session_state) AS session_missing,
    $7::boolean AND EXISTS (SELECT FROM session_state WHERE NOT live) AS session_ended
