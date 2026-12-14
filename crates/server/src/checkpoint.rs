//! Saved checkpoints: the `tinker://<model>/<kind>/<name>` paths that name
//! them, and lookups by id or path. Paths are logical; the `checkpoints`
//! table maps them to objects.

use error_stack::{Report, ResultExt};
use metrl_meta::{Checkpoint, CopyCheckpoint, CopyOutcome, CopyTarget, Store, View};
use metrl_types::{CheckpointKind, ModelId, OrgId, RequestId, SessionId};
use uuid::Uuid;

use crate::ServerError;
use crate::error::DATABASE;

const SCHEME: &str = "tinker://";

/// A named checkpoint as a path names it.
pub(crate) struct Path<'a> {
    pub(crate) model: ModelId,
    pub(crate) kind: CheckpointKind,
    pub(crate) name: &'a str,
}

pub(crate) fn format(model: ModelId, kind: CheckpointKind, name: &str) -> String {
    format!("{SCHEME}{model}/{}/{name}", kind.segment())
}

/// `None` unless `path` names a checkpoint.
pub(crate) fn parse(path: &str) -> Option<Path<'_>> {
    let mut parts = path.strip_prefix(SCHEME)?.split('/');
    let (Some(model), Some(kind), Some(name), None) =
        (parts.next(), parts.next(), parts.next(), parts.next())
    else {
        return None;
    };
    let model = model.parse().ok()?;
    let kind = [
        CheckpointKind::Training,
        CheckpointKind::Sampler,
        CheckpointKind::External,
    ]
    .into_iter()
    .find(|known| known.segment() == kind)?;
    (!name.is_empty()).then_some(Path { model, kind, name })
}

/// The checkpoint a save wrote. The view may lag a save that another server
/// answered from Postgres, so a miss there asks Postgres.
pub(crate) async fn by_id(
    view: &View, store: &Store, org: &OrgId, id: RequestId,
) -> Result<Option<Checkpoint>, Report<ServerError>> {
    if let Some(checkpoint) = view.checkpoint(org, id) {
        return Ok(Some(checkpoint));
    }
    store
        .checkpoint(org, id)
        .await
        .change_context(DATABASE)
        .attach(format!("checkpoint {}", id.0))
}

/// The checkpoint `path` names, from the view or, like [`by_id`], from
/// Postgres.
pub(crate) async fn by_path(
    view: &View, store: &Store, org: &OrgId, path: &Path<'_>,
) -> Result<Option<Checkpoint>, Report<ServerError>> {
    if let Some(checkpoint) = view.named_checkpoint(org, path.model, path.kind, path.name) {
        return Ok(Some(checkpoint));
    }
    store
        .named_checkpoint(org, path.model, path.kind, path.name)
        .await
        .change_context(DATABASE)
        .attach(format!("model {}, checkpoint {}", path.model, path.name))
}

/// Zero-copy clones a live named checkpoint into a new ended (read-only)
/// training run sharing the source's object prefix, with independent expiry
/// and optional `X-Idempotency-Key` deduplication.
pub(crate) async fn copy_weights(
    store: &Store, org: &OrgId, source_path: &str, target: &CopyTarget, ttl_seconds: Option<u64>,
    idempotency_key: Option<&str>,
) -> Result<String, Report<ServerError>> {
    let parsed = parse(source_path).ok_or_else(|| {
        Report::new(ServerError::invalid(
            "source_path must be tinker://<model_id>/{weights,sampler_weights,external_weights}/<name>",
        ))
    })?;
    let dest_checkpoint = RequestId(Uuid::now_v7());
    let dest_model = match target {
        CopyTarget::Session {
            session,
            model_seq_id,
        } => {
            if i64::try_from(*model_seq_id).is_err() {
                return Err(Report::new(ServerError::invalid(
                    "model_seq_id exceeds signed 64-bit integer limit",
                )));
            }
            ModelId {
                session: *session,
                index: *model_seq_id,
            }
        }
        CopyTarget::Project(_) => {
            ModelId {
                session: SessionId(dest_checkpoint.0),
                index: 0,
            }
        }
    };
    let dest_tinker_path = format(dest_model, parsed.kind, parsed.name);
    let request = CopyCheckpoint {
        source_path,
        source_model: parsed.model,
        source_kind: parsed.kind,
        source_name: parsed.name,
        target,
        dest_model,
        dest_request: RequestId(Uuid::now_v7()),
        dest_checkpoint,
        dest_tinker_path: &dest_tinker_path,
        ttl_seconds,
        idempotency_key,
    };
    match store
        .copy_checkpoint(org, &request)
        .await
        .change_context(DATABASE)
        .attach(format!("copy {source_path}"))?
    {
        CopyOutcome::Copied(path) => Ok(path),
        CopyOutcome::IdempotencyConflict => {
            Err(Report::new(ServerError::invalid(
                "copy_weights retry changed request",
            )))
        }
        CopyOutcome::SessionNotFound | CopyOutcome::SourceNotFound => {
            Err(Report::new(ServerError::not_found()))
        }
        CopyOutcome::SessionEnded => Err(Report::new(ServerError::session_ended())),
        CopyOutcome::ModelSlotTaken => {
            Err(Report::new(ServerError::invalid(
                "model_seq_id is already in use in this session",
            )))
        }
    }
}
