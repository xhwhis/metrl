-- Extends this server's leases and takes over each lease handed to it, and
-- each free or expired one that it ranks first for (rendezvous hashing) among
-- the live servers other than the lease's last owner, which released it or
-- stopped renewing it. The last owner counts only when it is this server,
-- which renews now and so is running. A lease free for longer than one TTL
-- goes to any server, so a model does not wait on a ranked-first server that
-- stopped with its row still live. Taking a model over—or re-acquiring it
-- after this server fenced itself (`$3`)—starts a new generation, which fences
-- any writes still in flight from the previous owner or its stopped actors.
-- Each lease this server then holds is handed to the live server the model
-- ranks first for, when that is another; this server runs the model until that
-- one takes it, so a model handed to a server that never renews stays where it
-- is. A model that ended after its session did is taken only until its trainer
-- dropped its state.
-- `ended` tells the owner a model's session ended, so it ends the model.
WITH live AS (SELECT id FROM servers WHERE alive_until > now())
UPDATE models
SET
    owner_server = $1,
    lease_until = now() + make_interval(secs => $2),
    generation = CASE
        WHEN owner_server = $1 AND lease_until > now() AND NOT $3::boolean THEN generation
        ELSE generation + 1
    END,
    worker_epoch = CASE
        WHEN owner_server = $1 AND lease_until > now() AND NOT $3::boolean THEN worker_epoch
        ELSE 0
    END,
    handoff_to = nullif(
        (
            SELECT live.id FROM live
            ORDER BY sha256(convert_to(models.id || live.id::text, 'UTF8')) DESC
            LIMIT 1
        ),
        $1
    )
WHERE
    (ended_at IS NULL OR worker_id IS NOT NULL)
    AND (
        (owner_server = $1 AND lease_until > now())
        OR handoff_to = $1
        OR (
            (owner_server IS NULL OR lease_until <= now())
            AND (
                coalesce(lease_until, created_at) <= now() - make_interval(secs => $2)
                OR $1 = (
                    SELECT live.id FROM live
                    WHERE live.id IS DISTINCT FROM models.owner_server OR live.id = $1
                    ORDER BY sha256(convert_to(models.id || live.id::text, 'UTF8')) DESC
                    LIMIT 1
                )
            )
        )
    )
RETURNING
    id, org_id, base, base_revision, lora_rank, train_mlp, train_attn, train_unembed, seed,
    generation, worker_epoch, applied, worker_id, source_prefix, source_adapter, source_optimizer,
    ended_at IS NOT NULL OR NOT EXISTS (
        SELECT FROM sessions s
        WHERE s.id = models.session_id AND s.org_id = models.org_id AND s.expires_at > now()
    ) AS ended
