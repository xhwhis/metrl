-- Moves retired checkpoint prefixes back by `age` seconds so sweeps past the
-- grace period can be exercised without waiting ten minutes.
UPDATE retired_prefixes
SET retired_at = retired_at - make_interval(secs => (:'age')::double precision)
