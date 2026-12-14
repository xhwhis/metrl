SELECT
    id, org_id, model_id, seq, kind, name, inflight, prefix, base, base_revision, lora_rank,
    train_mlp, train_attn, train_unembed,
    EXTRACT(EPOCH FROM expires_at - now())::double precision AS expires_in
FROM checkpoints
