-- Turns the org's upload $1, unless it expired, into the model $2, which
-- ended at once and so takes no tasks, and its external weights checkpoint
-- named $3 with the $4 bytes under the prefix $5, on the base revision $6 of
-- architecture $7 and tokenizer $8. The model's request is $10 and its source
-- the checkpoint, at the path $11, so neither the upload's id nor a
-- `create_model` call finds it as a model another call created.
-- `finished` is false when the upload expired or another call finished it
-- first.
WITH upload AS (
    DELETE FROM uploads
    WHERE id = $1 AND org_id = $9 AND expires_at > now()
    RETURNING id, org_id, base, lora_rank, train_mlp, train_attn, train_unembed, prefix
),
retired AS (
    INSERT INTO retired_prefixes (prefix, org_id)
    SELECT prefix, org_id FROM upload
    ON CONFLICT (prefix) DO UPDATE
        SET retired_at = GREATEST(retired_prefixes.retired_at, now())
),
model AS (
    INSERT INTO models (
        id, org_id, session_id, request_id, base, base_revision, arch, tokenizer_id,
        lora_rank, train_mlp, train_attn, train_unembed, seed,
        source_path, source_prefix, source_adapter, source_optimizer, ended_at
    )
    SELECT
        $2::text, org_id, id, $10::uuid, base, $6::text, $7::text, $8::text,
        lora_rank, train_mlp, train_attn, train_unembed, 0,
        $11::text, $5::text, true, false, now()
    FROM upload
),
checkpoint AS (
    INSERT INTO checkpoints (
        id, org_id, model_id, seq, kind, name, inflight, prefix, base, base_revision,
        lora_rank, train_mlp, train_attn, train_unembed, size_bytes, user_metadata
    )
    SELECT
        id, org_id, $2::text, 0, 'external', $3::text, false, $5::text, base, $6::text,
        lora_rank, train_mlp, train_attn, train_unembed, $4::bigint, '{}'::jsonb
    FROM upload
    RETURNING id
)
SELECT EXISTS (SELECT FROM checkpoint) AS finished
