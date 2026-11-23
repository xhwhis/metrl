-- Stamps `{digest}`, the sha256 of `schema.sql` in hex, on the schema
-- `schema.sql` just created, for `select_schema_applied.sql` to compare. It
-- goes on `orgs`, whose owner is the role that created it, so migrating
-- needs no ownership of schema `public`. COMMENT takes no parameters, so the
-- digest is formatted in.
COMMENT ON TABLE orgs IS '{digest}'
