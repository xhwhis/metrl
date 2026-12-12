-- The ttl of the model's checkpoint of a kind and name, which the API sets
-- but has no route to read, and whether its expiry lies that ttl from now,
-- within the minute.
SELECT
    ttl_seconds,
    expires_at BETWEEN now() + make_interval(secs => ttl_seconds - 60)
        AND now() + make_interval(secs => ttl_seconds) AS expires
FROM checkpoints
WHERE model_id = :'model' AND kind = :'kind' AND name = :'name'
