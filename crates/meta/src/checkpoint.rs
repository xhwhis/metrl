//! Checkpoints as Postgres holds them, for readers whose view may lag a save
//! that another server answered, and the storage they count against.

use error_stack::{Report, ResultExt};
use metrl_types::{CheckpointKind, ModelId, OrgId, RequestId};

use crate::view::{self, Checkpoint, Columns};
use crate::{MetaError, Store, store};

/// What an org's named checkpoints hold. Unnamed sampler saves do not count.
#[derive(Clone, Copy, Debug)]
pub struct StorageUsage {
    pub checkpoints: u64,
    pub size_bytes: u64,
}

impl Store {
    pub async fn checkpoint(
        &self, org: &OrgId, id: RequestId,
    ) -> Result<Option<Checkpoint>, Report<MetaError>> {
        self.client()
            .await?
            .query_opt(
                include_str!("../sql/select_checkpoint.sql"),
                &[&id.0, &org.0],
            )
            .await
            .change_context(MetaError::Query)?
            .as_ref()
            .map(view::checkpoint)
            .transpose()
    }

    /// Bounded, because an owner reads it to dispatch a load.
    pub async fn named_checkpoint(
        &self, org: &OrgId, model: ModelId, kind: CheckpointKind, name: &str,
    ) -> Result<Option<Checkpoint>, Report<MetaError>> {
        store::bounded(async {
            self.client()
                .await?
                .query_opt(
                    include_str!("../sql/select_named_checkpoint.sql"),
                    &[&model.to_string(), &view::kind_text(kind), &name, &org.0],
                )
                .await
                .change_context(MetaError::Query)?
                .as_ref()
                .map(view::checkpoint)
                .transpose()
        })
        .await
    }

    /// Deletes the model's named checkpoint of `kind` in the org. False when
    /// the org has no live one by that name.
    pub async fn delete_named_checkpoint(
        &self, org: &OrgId, model: ModelId, kind: CheckpointKind, name: &str,
    ) -> Result<bool, Report<MetaError>> {
        self.client()
            .await?
            .execute(
                include_str!("../sql/delete_named_checkpoint.sql"),
                &[&model.to_string(), &view::kind_text(kind), &name, &org.0],
            )
            .await
            .change_context(MetaError::Query)
            .map(|deleted| deleted > 0)
    }

    /// What the org's named checkpoints hold.
    pub async fn storage_usage(&self, org: &OrgId) -> Result<StorageUsage, Report<MetaError>> {
        // Counts and sizes are summed as bigint; the casts round-trip.
        let row = self
            .client()
            .await?
            .query_one(include_str!("../sql/select_storage_usage.sql"), &[&org.0])
            .await
            .change_context(MetaError::Query)?;
        Ok(StorageUsage {
            checkpoints: Columns::get::<i64>(&row, "checkpoints")? as u64,
            size_bytes: Columns::get::<i64>(&row, "size_bytes")? as u64,
        })
    }

    /// Whether the org's named checkpoints hold at least its storage limit.
    /// Bounded, because an owner reads it to dispatch a save.
    pub async fn storage_full(&self, org: &OrgId) -> Result<bool, Report<MetaError>> {
        store::bounded(async {
            self.client()
                .await?
                .query_opt(include_str!("../sql/select_storage_full.sql"), &[&org.0])
                .await
                .change_context(MetaError::Query)?
                .map_or(Ok(false), |row| Columns::get(&row, "full"))
        })
        .await
    }

    /// Sets how many bytes the org's named checkpoints may hold, creating the
    /// org if needed; `None` removes the limit.
    pub async fn set_storage_limit(
        &self, org: &OrgId, max_bytes: Option<u64>,
    ) -> Result<(), Report<MetaError>> {
        // Sizes are stored as bigint; clap bounds the value.
        self.client()
            .await?
            .execute(
                include_str!("../sql/set_storage_limit.sql"),
                &[&org.0, &max_bytes.map(|bytes| bytes as i64)],
            )
            .await
            .change_context(MetaError::Query)
            .map(|_| ())
    }
}
