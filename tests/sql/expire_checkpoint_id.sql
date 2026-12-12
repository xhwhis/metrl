-- Pushes the checkpoint's expiry into the past by id (used for unnamed
-- sampler saves, which have no name).
UPDATE checkpoints SET expires_at = now() WHERE id = :'id'
