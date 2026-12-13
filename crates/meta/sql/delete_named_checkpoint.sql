-- Deletes the model's live checkpoint of the kind and name in the org and
-- keeps its prefix in `retired_prefixes` for a grace period; an expired one
-- already reads as deleted. Sweeps drop the retired prefix after the grace
-- period, then delete its files once no other row names them.
WITH deleted AS (
    DELETE FROM checkpoints
    WHERE model_id = $1 AND kind = $2 AND name = $3 AND org_id = $4
        AND (expires_at IS NULL OR expires_at > now())
    RETURNING prefix, org_id
),
retired AS (
    INSERT INTO retired_prefixes (prefix, org_id)
    SELECT prefix, org_id FROM deleted
    ON CONFLICT (prefix) DO UPDATE
        SET retired_at = GREATEST(retired_prefixes.retired_at, now())
)
SELECT EXISTS (SELECT FROM deleted) AS deleted
