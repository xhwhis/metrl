//! Worker runtime: gRPC service, object I/O, and the engine seam.

mod adapter;
mod engine;
mod error;
mod gate;
mod runtime;
mod safetensors;
mod service;
mod state;
mod sync;
mod tensor;
mod tinker;
#[allow(
    clippy::allow_attributes_without_reason,
    clippy::doc_markdown,
    clippy::trivially_copy_pass_by_ref
)]
pub mod tinker_public;
mod training;

pub use adapter::Adapter;
pub use engine::{Sampler, Trainer};
pub use error::WorkerError;
pub use runtime::{Identity, Serving, serve};
pub use tensor::{
    AdapterWeights, DType, Datum, ForwardBackward, ForwardBackwardOutput, LossConfigValue,
    SampleOutput, SequenceRouting, Tensor, TrainingState,
};
