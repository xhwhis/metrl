SELECT coalesce(string_agg(seq::text, ',' ORDER BY seq), '') FROM tasks
WHERE model_id = :'model'
