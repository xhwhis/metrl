//! Checkpoints as Postgres holds them, for readers whose view may lag a save
//! that another server answered, and the storage they count against.

use std::time::Instant;

use error_stack::{Report, ResultExt};
use metrl_types::{CheckpointKind, ModelId, OrgId, RequestId};

use crate::view::{self, Checkpoint, Columns};
use crate::{MetaError, Store, store};

/// What an org's live checkpoints hold, named and unnamed alike.
#[derive(Clone, Copy, Debug)]
pub struct StorageUsage {
    pub checkpoints: u64,
    pub size_bytes: u64,
}

/// A named checkpoint that a save is overwriting, excluded when checking
/// whether the org's other checkpoints already fill its storage limit.
#[derive(Clone, Copy, Debug)]
pub struct ReplacedCheckpoint<'a> {
    pub model: ModelId,
    pub kind: CheckpointKind,
    pub name: &'a str,
}

impl Store {
    pub async fn checkpoint(
        &self, org: &OrgId, id: RequestId,
    ) -> Result<Option<Checkpoint>, Report<MetaError>> {
        let read_at = Instant::now();
        self.client()
            .await?
            .query_opt(
                include_str!("../../sql/select_checkpoint.sql"),
                &[&id.0, &org.0],
            )
            .await
            .change_context(MetaError::QUERY)?
            .as_ref()
            .map(|row| view::scanned_checkpoint(row, read_at))
            .transpose()
    }

    /// Bounded, because an owner reads it to dispatch a load.
    pub async fn named_checkpoint(
        &self, org: &OrgId, model: ModelId, kind: CheckpointKind, name: &str,
    ) -> Result<Option<Checkpoint>, Report<MetaError>> {
        let read_at = Instant::now();
        store::bounded(async {
            self.client()
                .await?
                .query_opt(
                    include_str!("../../sql/select_named_checkpoint.sql"),
                    &[&model.to_string(), &view::kind_text(kind), &name, &org.0],
                )
                .await
                .change_context(MetaError::QUERY)?
                .as_ref()
                .map(|row| view::scanned_checkpoint(row, read_at))
                .transpose()
        })
        .await
    }

    /// Deletes the model's named checkpoint of `kind` in the org and retains
    /// its prefix in `retired_prefixes` for a grace period. False when the org
    /// has no live one by that name.
    pub async fn delete_named_checkpoint(
        &self, org: &OrgId, model: ModelId, kind: CheckpointKind, name: &str,
    ) -> Result<bool, Report<MetaError>> {
        let row = self
            .client()
            .await?
            .query_one(
                include_str!("../../sql/delete_named_checkpoint.sql"),
                &[&model.to_string(), &view::kind_text(kind), &name, &org.0],
            )
            .await
            .change_context(MetaError::QUERY)?;
        Columns::get(&row, "deleted")
    }

    /// Sets the model's named checkpoint of `kind` in the org to expire
    /// `ttl_seconds` from now, or never. False when the org has no live one
    /// by that name.
    pub async fn set_checkpoint_ttl(
        &self, org: &OrgId, model: ModelId, kind: CheckpointKind, name: &str,
        ttl_seconds: Option<u64>,
    ) -> Result<bool, Report<MetaError>> {
        // Ttls are stored as bigint; the API bounds them.
        self.client()
            .await?
            .execute(
                include_str!("../../sql/set_checkpoint_ttl.sql"),
                &[
                    &model.to_string(),
                    &view::kind_text(kind),
                    &name,
                    &org.0,
                    &ttl_seconds.map(|ttl| ttl as i64),
                ],
            )
            .await
            .change_context(MetaError::QUERY)
            .map(|updated| updated > 0)
    }

    /// What the org's live checkpoints hold.
    pub async fn storage_usage(&self, org: &OrgId) -> Result<StorageUsage, Report<MetaError>> {
        // Counts and sizes are summed as bigint; the casts round-trip.
        let row = self
            .client()
            .await?
            .query_one(
                include_str!("../../sql/select_storage_usage.sql"),
                &[&org.0],
            )
            .await
            .change_context(MetaError::QUERY)?;
        Ok(StorageUsage {
            checkpoints: Columns::get::<i64>(&row, "checkpoints")? as u64,
            size_bytes: Columns::get::<i64>(&row, "size_bytes")? as u64,
        })
    }

    /// Whether the org's live checkpoints hold at least its storage limit,
    /// excluding `replacing` when a save overwrites an existing checkpoint.
    /// Bounded, because an owner reads it to dispatch a save.
    pub async fn storage_full(
        &self, org: &OrgId, replacing: Option<ReplacedCheckpoint<'_>>,
    ) -> Result<bool, Report<MetaError>> {
        let model = replacing.map(|checkpoint| checkpoint.model.to_string());
        let kind = replacing.map(|checkpoint| view::kind_text(checkpoint.kind));
        let name = replacing.map(|checkpoint| checkpoint.name);
        store::bounded(async {
            self.client()
                .await?
                .query_opt(
                    include_str!("../../sql/select_storage_full.sql"),
                    &[&org.0, &model, &kind, &name],
                )
                .await
                .change_context(MetaError::QUERY)?
                .map_or(Ok(false), |row| Columns::get(&row, "full"))
        })
        .await
    }

    /// Sets how many bytes the org's live checkpoints may hold, creating the
    /// org if needed; `None` removes the limit.
    pub async fn set_storage_limit(
        &self, org: &OrgId, max_bytes: Option<u64>,
    ) -> Result<(), Report<MetaError>> {
        // Sizes are stored as bigint; clap bounds the value.
        self.client()
            .await?
            .execute(
                include_str!("../../sql/set_storage_limit.sql"),
                &[&org.0, &max_bytes.map(|bytes| bytes as i64)],
            )
            .await
            .change_context(MetaError::QUERY)
            .map(|_| ())
    }
}
