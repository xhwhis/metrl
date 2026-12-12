-- Deletes every org's retired checkpoint prefixes that have outlived the
-- sweep grace period. Once dropped, the object sweep deletes their files
-- unless another row names them.
DELETE FROM retired_prefixes
WHERE retired_at <= now() - make_interval(secs => $1::double precision)
