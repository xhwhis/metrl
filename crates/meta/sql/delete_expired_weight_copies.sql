-- Deletes copy_weights idempotency records older than $1 seconds.
DELETE FROM weight_copies
WHERE created_at < now() - make_interval(secs => $1::double precision)
