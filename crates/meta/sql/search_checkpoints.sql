-- Keyset-paginated search over an org's live named checkpoints, newest first.
SELECT id, model_id, kind, name, base, size_bytes, user_metadata, created_at, expires_at
FROM checkpoints
WHERE org_id = $1
    AND name IS NOT NULL
    AND (expires_at IS NULL OR expires_at > now())
    AND user_metadata @> $2::jsonb
    AND ($3::text IS NULL OR kind = $3::text)
    AND ($4::text[] IS NULL OR base = ANY($4::text[]))
    AND ($5::timestamptz IS NULL OR (created_at, id) < ($5::timestamptz, $6::uuid))
ORDER BY created_at DESC, id DESC
LIMIT $7::bigint
