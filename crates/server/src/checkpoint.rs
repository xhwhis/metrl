//! Saved checkpoints: the `tinker://<model>/<kind>/<name>` paths that name
//! them, and lookups by id or path. Paths are logical; the `checkpoints`
//! table maps them to objects.

use error_stack::{Report, ResultExt};
use metrl_meta::{Checkpoint, Store, View};
use metrl_types::{CheckpointKind, ModelId, OrgId, RequestId};

use crate::ServerError;
use crate::error::DATABASE;

const SCHEME: &str = "tinker://";

/// A named checkpoint as a path names it.
pub(crate) struct Path<'a> {
    pub(crate) model: ModelId,
    pub(crate) kind: CheckpointKind,
    pub(crate) name: &'a str,
}

/// The path segment Tinker gives each kind.
fn segment(kind: CheckpointKind) -> &'static str {
    match kind {
        CheckpointKind::Training => "weights",
        CheckpointKind::Sampler => "sampler_weights",
        CheckpointKind::External => "external_weights",
    }
}

pub(crate) fn format(model: ModelId, kind: CheckpointKind, name: &str) -> String {
    format!("{SCHEME}{model}/{}/{name}", segment(kind))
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
    .find(|known| segment(*known) == kind)?;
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
