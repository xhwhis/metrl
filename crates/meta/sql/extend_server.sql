-- Keeps this server alive `$2` seconds from now. Changes only `alive_until`,
-- whose new value every view needs to judge liveness.
UPDATE servers SET alive_until = now() + make_interval(secs => $2::double precision)
WHERE id = $1
