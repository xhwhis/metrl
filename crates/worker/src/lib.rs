//! Worker runtime: gRPC service, object I/O, and the engine seam.

mod adapter;
mod engine;
mod error;
mod gate;
mod runtime;
mod safetensors;
mod service;
mod state;
mod tinker;
#[allow(clippy::doc_markdown, clippy::trivially_copy_pass_by_ref)]
pub mod tinker_public;
mod training;

pub use engine::{
    Adapter, AdapterWeights, DType, Datum, ForwardBackward, ForwardBackwardOutput, Sampler, Tensor,
    Trainer, TrainingState,
};
pub use error::WorkerError;
pub use runtime::{Identity, Serving, serve};
