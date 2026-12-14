-- Deletes every org's checkpoints past their expiry and keeps their prefixes in
-- `retired_prefixes` for the sweep grace period so in-flight loads, sampling
-- sessions, and signed external downloads still find their files.
WITH deleted AS (
    DELETE FROM checkpoints
    WHERE expires_at <= now()
    RETURNING prefix, org_id
),
retired AS (
    INSERT INTO retired_prefixes (prefix, org_id)
    SELECT DISTINCT prefix, org_id FROM deleted
    ON CONFLICT (prefix) DO UPDATE
        SET retired_at = GREATEST(retired_prefixes.retired_at, now())
)
SELECT count(*) AS deleted FROM deleted
