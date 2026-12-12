-- Deletes every org's uploads whose signed URLs expired; their files go once
-- unchanged for the grace period, as no row names them.
DELETE FROM uploads WHERE expires_at <= now()
