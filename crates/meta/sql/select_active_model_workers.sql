-- Models currently recorded on a trainer (including ended models waiting for
-- their trainer to release GPU state), used by owners for least-loaded trainer
-- placement.
SELECT id, worker_id, generation
FROM models
WHERE worker_id IS NOT NULL
