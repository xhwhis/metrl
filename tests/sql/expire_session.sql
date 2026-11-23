-- Ends the session now, as an hour without heartbeats would.
UPDATE sessions SET expires_at = now() WHERE id = :'session'
