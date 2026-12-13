-- Every org's checkpoint files that rows still name: saves, expired or not,
-- retired prefixes still in their grace period (of deleted, overwritten, or
-- expired saves, of finished or expired uploads, and of a model's source once
-- its first auto checkpoint is recorded), auto checkpoints, the source of a model
-- with no auto checkpoint yet that a trainer may still bind, as `renew_leases`
-- takes it, the saves sampling sessions were created on, which they keep
-- sampling once the name is deleted or replaced, and the files of uploads not
-- finished yet, which finishing copies. An expired save keeps its files until
-- a sweep deletes its row and retires its prefix past `sweep.grace`, so a load
-- that resolved it just before it expired still finds them.
SELECT prefix FROM checkpoints
UNION
SELECT prefix FROM retired_prefixes
UNION
SELECT prefix FROM auto_checkpoints
UNION
SELECT source_prefix FROM models m
WHERE source_prefix IS NOT NULL
    AND (ended_at IS NULL OR worker_id IS NOT NULL)
    AND NOT EXISTS (
        SELECT FROM auto_checkpoints a WHERE a.model_id = m.id AND a.org_id = m.org_id
    )
UNION
SELECT checkpoint_prefix FROM samplers WHERE checkpoint_prefix IS NOT NULL
UNION
SELECT prefix FROM uploads
