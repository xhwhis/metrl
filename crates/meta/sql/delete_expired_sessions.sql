-- Deletes every org's sessions that ended at least `$1` seconds ago, and their
-- sampling sessions with them. Keeping ended sessions for a while lets retried
-- finishes answer 200 and heartbeats answer 410 instead of 404.
DELETE FROM sessions WHERE expires_at <= now() - make_interval(secs => $1::double precision)
