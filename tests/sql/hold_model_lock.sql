-- Holds the row locks of the comma-separated models until this backend is
-- terminated, so their owner can run tasks on the trainer but cannot commit
-- the outcomes.
WITH locked AS MATERIALIZED (
    SELECT id FROM models WHERE id = ANY (string_to_array(:'models', ',')) FOR NO KEY UPDATE
)
-- The count reads every row, so every lock is taken before the sleep.
SELECT pg_sleep(60) FROM (SELECT count(*) FROM locked) AS held
