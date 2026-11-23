-- Deletes every org's expired sessions, and their sampling sessions with them.
DELETE FROM sessions WHERE expires_at <= now()
