-- Deletes every org's uploads whose signed URLs expired and keeps their
-- prefixes in `retired_prefixes` for the sweep grace period so an in-flight
-- finish that read the upload just before expiry still finds its files and
-- reports it expired rather than missing.
WITH deleted AS (
    DELETE FROM uploads
    WHERE expires_at <= now()
    RETURNING prefix, org_id
),
retired AS (
    INSERT INTO retired_prefixes (prefix, org_id)
    SELECT prefix, org_id FROM deleted
    ON CONFLICT (prefix) DO UPDATE
        SET retired_at = GREATEST(retired_prefixes.retired_at, now())
)
SELECT count(*) AS deleted FROM deleted
