-- Deletes every org's checkpoints past their expiry.
DELETE FROM checkpoints WHERE expires_at <= now()
