-- Pushes the named checkpoint's expiry into the past, which the API cannot do:
-- it takes ttls of an hour or more.
UPDATE checkpoints SET expires_at = now() WHERE model_id = :'model' AND name = :'name'
