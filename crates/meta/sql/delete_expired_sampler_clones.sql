-- Deletes client counters whose sampling session and checkpoint are both gone.
DELETE FROM sampler_clones sc
WHERE NOT EXISTS (SELECT 1 FROM samplers s WHERE s.id = sc.sampler_id)
    AND NOT EXISTS (SELECT 1 FROM checkpoints c WHERE c.id = sc.sampler_id)
