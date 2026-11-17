SELECT coalesce(string_agg(seq::text, ',' ORDER BY seq), '') FROM auto_checkpoints
WHERE model_id = :'model'
