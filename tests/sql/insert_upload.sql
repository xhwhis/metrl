-- An upload of the org's under the prefix whose URLs expire :'ttl' seconds from
-- now, started outside the API, which signs no URLs for a local object store.
INSERT INTO uploads (id, org_id, base, lora_rank, prefix, expires_at)
VALUES (:'id', :'org', 'mock', 8, :'prefix', now() + make_interval(secs => :'ttl'))
