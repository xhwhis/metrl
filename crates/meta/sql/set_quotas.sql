-- Sets every quota of the org, creating the org if needed; NULL removes a
-- limit.
INSERT INTO orgs (id, weight, max_models, max_pending_per_model, max_sampling_inflight)
VALUES ($1, $2, $3, $4, $5)
ON CONFLICT (id) DO UPDATE SET
    weight = EXCLUDED.weight,
    max_models = EXCLUDED.max_models,
    max_pending_per_model = EXCLUDED.max_pending_per_model,
    max_sampling_inflight = EXCLUDED.max_sampling_inflight
