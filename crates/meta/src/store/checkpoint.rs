//! Checkpoints as Postgres holds them, for readers whose view may lag a save
//! that another server answered, and the storage they count against.

use std::collections::BTreeMap;
use std::time::{Instant, SystemTime};

use error_stack::{Report, ResultExt};
use metrl_types::{CheckpointKind, ModelId, OrgId, RequestId, SessionId};
use tokio_postgres::types::Json;

use crate::view::{self, Checkpoint, Columns};
use crate::{MetaError, Store, store};

/// A named checkpoint row returned by listing and search endpoints.
#[derive(Clone, Debug)]
pub struct CheckpointRecord {
    pub(crate) id: RequestId,
    pub model: ModelId,
    pub kind: CheckpointKind,
    pub name: String,
    pub base: String,
    pub size_bytes: u64,
    pub user_metadata: BTreeMap<String, String>,
    pub created_at: SystemTime,
    pub expires_at: Option<SystemTime>,
}

/// One offset-paginated page of live named checkpoints.
#[derive(Clone, Debug)]
pub struct CheckpointPage {
    pub checkpoints: Vec<CheckpointRecord>,
    pub total_count: u64,
}

/// Keyset pagination cursor for `POST /checkpoints/search`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CheckpointCursor {
    pub created_at: SystemTime,
    pub id: RequestId,
}

/// Filter parameters for `POST /checkpoints/search`.
#[derive(Clone, Debug)]
pub struct CheckpointSearchQuery {
    pub user_metadata: BTreeMap<String, String>,
    pub kind: Option<CheckpointKind>,
    pub base_models: Option<Vec<String>>,
    pub cursor: Option<CheckpointCursor>,
    pub limit: u32,
}

/// One keyset-paginated page returned by `POST /checkpoints/search`.
#[derive(Clone, Debug)]
pub struct CheckpointSearchPage {
    pub checkpoints: Vec<CheckpointRecord>,
    pub next_cursor: Option<CheckpointCursor>,
}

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

/// Destination of a `POST /copy_weights` call.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum CopyTarget {
    /// Session-owned copy into `{session}:train:{model_seq_id}`.
    Session {
        session: SessionId,
        model_seq_id: u64,
    },
    /// Project-owned copy into a standalone ended training run.
    Project(String),
}

/// Inputs to a zero-copy checkpoint clone.
pub struct CopyCheckpoint<'a> {
    pub source_path: &'a str,
    pub source_model: ModelId,
    pub source_kind: CheckpointKind,
    pub source_name: &'a str,
    pub target: &'a CopyTarget,
    pub dest_model: ModelId,
    pub dest_request: RequestId,
    pub dest_checkpoint: RequestId,
    pub dest_tinker_path: &'a str,
    pub ttl_seconds: Option<u64>,
    pub idempotency_key: Option<&'a str>,
}

/// Outcome of a zero-copy checkpoint clone.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum CopyOutcome {
    /// Created a new copy or replayed an identical idempotent retry.
    Copied(String),
    /// `idempotency_key` was already used with different request inputs.
    IdempotencyConflict,
    /// Target session does not exist in the org.
    SessionNotFound,
    /// Target session ended.
    SessionEnded,
    /// Source checkpoint does not exist in the org or expired.
    SourceNotFound,
    /// Target `(session_id, model_seq_id)` slot is already taken.
    ModelSlotTaken,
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

    /// Lists all live named checkpoints of one model in `org`, newest first.
    pub async fn list_model_checkpoints(
        &self, org: &OrgId, model: ModelId,
    ) -> Result<Vec<CheckpointRecord>, Report<MetaError>> {
        self.client()
            .await?
            .query(
                include_str!("../../sql/select_model_checkpoints.sql"),
                &[&model.to_string(), &org.0],
            )
            .await
            .change_context(MetaError::QUERY)?
            .iter()
            .map(checkpoint_record)
            .collect()
    }

    /// Lists one page of `org`'s live named checkpoints, newest first, along
    /// with the snapshot total count.
    pub async fn list_user_checkpoints(
        &self, org: &OrgId, limit: u32, offset: u64,
    ) -> Result<CheckpointPage, Report<MetaError>> {
        let mut client = self.client().await?;
        let transaction = store::read_snapshot(&mut client).await?;
        let count_row = transaction
            .query_one(include_str!("../../sql/count_checkpoints.sql"), &[&org.0])
            .await
            .change_context(MetaError::QUERY)?;
        let total_count = Columns::get::<i64>(&count_row, "total")? as u64;
        let checkpoints = transaction
            .query(
                include_str!("../../sql/select_user_checkpoints.sql"),
                &[&org.0, &i64::from(limit), &(offset as i64)],
            )
            .await
            .change_context(MetaError::QUERY)?
            .iter()
            .map(checkpoint_record)
            .collect::<Result<Vec<_>, _>>()?;
        transaction
            .commit()
            .await
            .change_context(MetaError::QUERY)?;
        Ok(CheckpointPage {
            checkpoints,
            total_count,
        })
    }

    /// Searches `org`'s live named checkpoints newest first with keyset
    /// pagination.
    pub async fn search_checkpoints(
        &self, org: &OrgId, query: &CheckpointSearchQuery,
    ) -> Result<CheckpointSearchPage, Report<MetaError>> {
        let kind = query.kind.map(view::kind_text);
        let base_models = query.base_models.as_deref();
        let cursor_at = query.cursor.map(|cursor| cursor.created_at);
        let cursor_id = query.cursor.map(|cursor| cursor.id.0);
        let limit_plus_one = i64::from(query.limit) + 1;
        let mut checkpoints = self
            .client()
            .await?
            .query(
                include_str!("../../sql/search_checkpoints.sql"),
                &[
                    &org.0,
                    &Json(&query.user_metadata),
                    &kind,
                    &base_models,
                    &cursor_at,
                    &cursor_id,
                    &limit_plus_one,
                ],
            )
            .await
            .change_context(MetaError::QUERY)?
            .iter()
            .map(checkpoint_record)
            .collect::<Result<Vec<_>, _>>()?;
        let next_cursor = store::trim_page(&mut checkpoints, query.limit).map(|last| {
            CheckpointCursor {
                created_at: last.created_at,
                id: last.id,
            }
        });
        Ok(CheckpointSearchPage {
            checkpoints,
            next_cursor,
        })
    }

    /// Zero-copy clones a live named checkpoint into a new ended model and
    /// checkpoint sharing the source's object prefix, with optional
    /// `X-Idempotency-Key` deduplication.
    pub async fn copy_checkpoint(
        &self, org: &OrgId, copy: &CopyCheckpoint<'_>,
    ) -> Result<CopyOutcome, Report<MetaError>> {
        let (target_session, target_seq, target_project, require_live_session) = match copy.target {
            CopyTarget::Session {
                session,
                model_seq_id,
            } => (Some(session.0), Some(*model_seq_id as i64), None, true),
            CopyTarget::Project(project) => (None, None, Some(project.as_str()), false),
        };
        let ttl = copy.ttl_seconds.map(|ttl| ttl as i64);
        let mut client = self.client().await?;
        let transaction = client
            .transaction()
            .await
            .change_context(MetaError::QUERY)?;
        if let Some(key) = copy.idempotency_key {
            let inserted = transaction
                .execute(
                    include_str!("../../sql/insert_weight_copy.sql"),
                    &[
                        &org.0,
                        &key,
                        &copy.source_path,
                        &ttl,
                        &target_session,
                        &target_seq,
                        &target_project,
                        &copy.dest_tinker_path,
                    ],
                )
                .await
                .change_context(MetaError::QUERY)?;
            if inserted == 0 {
                // Separate statement so Read Committed sees a concurrent
                // writer that committed while `INSERT ... ON CONFLICT` waited.
                let existing = transaction
                    .query_opt(
                        include_str!("../../sql/select_weight_copy.sql"),
                        &[&org.0, &key],
                    )
                    .await
                    .change_context(MetaError::QUERY)?;
                let Some(row) = existing else {
                    return Err(Report::new(MetaError::UNAVAILABLE)
                        .attach("idempotency key disappeared during retry"));
                };
                let existing_session: Option<_> = Columns::get(&row, "session_id")?;
                let same = Columns::get::<String>(&row, "source_path")? == copy.source_path
                    && Columns::get::<Option<i64>>(&row, "ttl_seconds")? == ttl
                    && existing_session == target_session
                    && Columns::get::<Option<i64>>(&row, "model_seq_id")? == target_seq
                    && Columns::get::<Option<String>>(&row, "destination_project_id")?.as_deref()
                        == target_project;
                return Ok(if same {
                    CopyOutcome::Copied(Columns::get(&row, "tinker_path")?)
                } else {
                    CopyOutcome::IdempotencyConflict
                });
            }
        }
        let row = transaction
            .query_one(
                include_str!("../../sql/copy_checkpoint.sql"),
                &[
                    &org.0,
                    &copy.source_model.to_string(),
                    &view::kind_text(copy.source_kind),
                    &copy.source_name,
                    &copy.dest_model.to_string(),
                    &copy.dest_model.session.0,
                    &require_live_session,
                    &copy.dest_request.0,
                    &copy.dest_checkpoint.0,
                    &copy.dest_tinker_path,
                    &ttl,
                ],
            )
            .await
            .change_context(MetaError::QUERY)?;
        let copied: bool = Columns::get(&row, "copied")?;
        if copied {
            transaction
                .commit()
                .await
                .change_context(MetaError::QUERY)?;
            return Ok(CopyOutcome::Copied(copy.dest_tinker_path.to_owned()));
        }
        // Dropping the transaction rolls back any claimed idempotency key so
        // failed calls never poison retries.
        if Columns::get::<bool>(&row, "session_missing")? {
            return Ok(CopyOutcome::SessionNotFound);
        }
        if Columns::get::<bool>(&row, "session_ended")? {
            return Ok(CopyOutcome::SessionEnded);
        }
        if !Columns::get::<bool>(&row, "source_found")? {
            return Ok(CopyOutcome::SourceNotFound);
        }
        Ok(CopyOutcome::ModelSlotTaken)
    }
}

fn checkpoint_record(row: &impl Columns) -> Result<CheckpointRecord, Report<MetaError>> {
    let kind: &str = row.get("kind")?;
    let Json(user_metadata): Json<BTreeMap<String, String>> = row.get("user_metadata")?;
    Ok(CheckpointRecord {
        id: RequestId(row.get("id")?),
        model: view::model_id(row, "model_id")?,
        kind: view::kind(kind)?,
        name: row.get("name")?,
        base: row.get("base")?,
        size_bytes: row.get::<i64>("size_bytes")? as u64,
        user_metadata,
        created_at: row.get("created_at")?,
        expires_at: row.get("expires_at")?,
    })
}
