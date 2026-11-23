-- Every org's checkpoint files that rows still name: saves, expired or not,
-- auto checkpoints, the source of a model with no auto checkpoint yet, which a
-- trainer loads when it binds the model, and the saves sampling sessions were
-- created on, which they keep sampling once the name is deleted or replaced.
-- An expired save keeps its files until a sweep deletes its row, so a load
-- that resolved it just before it expired still finds them.
SELECT prefix FROM checkpoints
UNION
SELECT prefix FROM auto_checkpoints
UNION
SELECT source_prefix FROM models m
WHERE source_prefix IS NOT NULL
    AND NOT EXISTS (
        SELECT FROM auto_checkpoints a WHERE a.model_id = m.id AND a.org_id = m.org_id
    )
UNION
SELECT checkpoint_prefix FROM samplers WHERE checkpoint_prefix IS NOT NULL
