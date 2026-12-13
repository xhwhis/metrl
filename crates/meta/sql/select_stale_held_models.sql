-- Returns the held `(model_id, generation, worker_epoch)` tuples on worker $1
-- that no longer belong to it: the model is gone, already ended, or moved to a
-- newer generation or same-generation binding epoch whose recorded trainer is
-- not $1.
SELECT held.model_id, held.generation, held.worker_epoch
FROM unnest($2::text[], $3::bigint[], $4::bigint[]) AS held(model_id, generation, worker_epoch)
LEFT JOIN models m ON m.id = held.model_id
WHERE m.id IS NULL
    OR m.ended_at IS NOT NULL
    OR (
        (
            m.generation > held.generation
            OR (m.generation = held.generation AND m.worker_epoch > held.worker_epoch)
        )
        AND m.worker_id IS DISTINCT FROM $1
    )
