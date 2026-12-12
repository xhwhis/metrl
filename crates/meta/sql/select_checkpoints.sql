SELECT
    id, org_id, model_id, seq, kind, name, inflight, prefix, base, base_revision, lora_rank,
    EXTRACT(EPOCH FROM expires_at - now())::double precision AS expires_in
FROM checkpoints
