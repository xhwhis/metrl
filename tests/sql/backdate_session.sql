-- Ends the session 11 minutes ago, past the 10 minutes sweeps keep ended
-- sessions, which the API cannot do: a finish ends it now.
UPDATE sessions SET expires_at = now() - interval '11 minutes' WHERE id = :'session'
