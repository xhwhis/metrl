-- Whether any schema ran, whether the one that ran is `$1`, the text of
-- `schema.sql`, and the digest `set_schema_digest.sql` stamps on it.
-- `schema.sql` is edited in place, so a digest that differs or is missing
-- reads as stale. The stamp is on a table `schema.sql` creates, which the
-- role that ran it owns.
SELECT
    to_regclass('orgs') IS NOT NULL AS applied,
    coalesce(obj_description(to_regclass('orgs'), 'pg_class') = digest.hex, false) AS current,
    digest.hex AS digest
FROM (SELECT encode(sha256(convert_to($1::text, 'UTF8')), 'hex') AS hex) AS digest
