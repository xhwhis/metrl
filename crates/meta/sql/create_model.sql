-- Creates a model unless a call with the same session and model_seq_id
-- already did.
INSERT INTO models (
    id, org_id, request_id, base, base_revision, arch, tokenizer_id, lora_rank, seed,
    source_path, source_prefix, source_optimizer
)
VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12)
ON CONFLICT (id) DO NOTHING
