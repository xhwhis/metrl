-- Names in the bases $2 that another live worker than $1 registered at another
-- revision, max_context_length, max_lora_rank, or lora_modules.
SELECT DISTINCT known ->> 'name' AS name
FROM workers w
CROSS JOIN LATERAL jsonb_array_elements(w.bases) AS known
CROSS JOIN LATERAL jsonb_array_elements($2::jsonb) AS registering
WHERE w.id <> $1
    AND w.alive_until > now()
    AND known ->> 'name' = registering ->> 'name'
    AND (
        known ->> 'revision' <> registering ->> 'revision'
        OR known -> 'max_context_length' <> registering -> 'max_context_length'
        OR known -> 'max_lora_rank' <> registering -> 'max_lora_rank'
        OR known -> 'lora_modules' <> registering -> 'lora_modules'
    )
ORDER BY name
