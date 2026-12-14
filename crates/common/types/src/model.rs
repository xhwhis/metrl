use std::collections::BTreeMap;

use crate::{LoraLayers, ModelId, OrgId, RequestId};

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
    pub lora_layers: LoraLayers,
    pub seed: u64,
    /// The checkpoint it was created from, if it was created by
    /// `load_weights`.
    pub source: Option<Source>,
    /// User-provided key/value metadata attached at creation.
    pub user_metadata: BTreeMap<String, String>,
}

/// The checkpoint a model was created from. A trainer that binds the model
/// before any task has run loads it instead of initializing from the seed.
#[derive(Clone, Debug, PartialEq)]
pub struct Source {
    /// The `tinker://` path the request named, so a retry compares equal.
    pub path: String,
    /// The object prefix of the checkpoint's files when the model was
    /// created; a later save that overwrites the name does not change it.
    pub prefix: String,
    pub restore: Restore,
}

/// What a trainer loads from a checkpoint's files.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Restore {
    /// A training state, and its optimizer state when `optimizer`; without
    /// it the optimizer starts fresh.
    State { optimizer: bool },
    /// An adapter, as sampler and external weights saves write it: its
    /// weights alone, with a fresh optimizer.
    Adapter,
}
