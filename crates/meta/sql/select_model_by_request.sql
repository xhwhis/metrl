SELECT
    id, org_id, request_id, base, base_revision, arch, tokenizer_id, lora_rank,
    train_mlp, train_attn, train_unembed, seed,
    source_path, source_prefix, source_adapter, source_optimizer, user_metadata
FROM models
WHERE request_id = $1 AND org_id = $2
