use crate::{ModelId, OrgId, RequestId};

/// A low-rank adapter on a base, fixed at creation.
#[derive(Clone, Debug, PartialEq)]
pub struct Model {
    pub id: ModelId,
    pub org: OrgId,
    /// The `create_model` or `load_weights` call that created it, whose
    /// future answers with the model.
    pub request: RequestId,
    /// The base as the trainer reported it at creation.
    pub base: String,
    pub base_revision: String,
    pub arch: String,
    pub tokenizer_id: String,
    pub lora_rank: u32,
    pub seed: u64,
    /// The training checkpoint it was created from, if it was created by
    /// `load_weights`.
    pub source: Option<Source>,
}

/// The training checkpoint a model was created from. A trainer that binds
/// the model before any task has run loads it instead of initializing from
/// the seed.
#[derive(Clone, Debug, PartialEq)]
pub struct Source {
    /// The `tinker://` path the request named, so a retry compares equal.
    pub path: String,
    /// The object prefix of the checkpoint's files when the model was
    /// created; a later save that overwrites the name does not change it.
    pub prefix: String,
    /// Restores the optimizer state too; without it the optimizer starts
    /// fresh.
    pub optimizer: bool,
}
