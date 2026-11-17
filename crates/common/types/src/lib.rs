//! Shared domain vocabulary: identifiers and kinds.

mod base;
mod checkpoint;
mod ids;
mod key;
mod model;
mod task;

pub use base::{Base, Role};
pub use checkpoint::CheckpointKind;
pub use ids::{ModelId, OrgId, RequestId, SamplerId, ServerId, SessionId, WorkerId};
pub use key::KeyHash;
pub use model::{Model, Source};
pub use task::{AdamParams, ErrorCategory, Generation, Outcome, Seq, TaskInput};
