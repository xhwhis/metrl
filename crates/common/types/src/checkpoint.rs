use serde::{Deserialize, Serialize};

/// What a checkpoint holds, named as Tinker names its checkpoint types.
#[derive(Clone, Copy, Debug, Deserialize, Eq, Hash, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum CheckpointKind {
    /// The trainer's weights and optimizer state, which `load_weights` reads
    /// back. Samplers cannot read it.
    Training,
    /// A low-rank adapter that samplers load, and `load_weights` reads back
    /// as weights alone.
    Sampler,
    /// A low-rank adapter exported for use outside Metrl, or uploaded from
    /// outside; clients download its files, and `load_weights` reads it
    /// back as weights alone.
    External,
}
