//! The seam between the worker runtime and the engine that computes. Trainer
//! data crosses it as plain tensors, decoded from and encoded to the Tinker
//! wire format by the runtime.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use error_stack::Report;
use metrl_proto::worker::{SampleRequest, SampleResponse};
use metrl_types::{AdamParams, LoraLayers, ModelId};

use crate::{
    Adapter, AdapterWeights, ForwardBackward, ForwardBackwardOutput, TrainingState, WorkerError,
};

pub trait Sampler: Send + Sync + 'static {
    /// Whether `key` is already loaded in the sampler's cache. Checked before
    /// taking a worker gate place so cache misses download outside the gate.
    fn has_adapter(&self, key: &str) -> bool;

    /// Samples `request` on its base, with `adapter` applied when it is set.
    /// `cancel` turns true when a server explicitly cancels the request; the
    /// engine may stop generating early and return cleanly.
    fn sample(
        &self, request: SampleRequest, adapter: Option<Adapter>, cancel: Arc<AtomicBool>,
    ) -> impl Future<Output = Result<SampleResponse, Report<WorkerError>>> + Send;
}

/// Holds each model's trainer state. Calls for one model never overlap.
pub trait Trainer: Send + Sync + 'static {
    /// Creates the model's fresh trainer state, replacing any it holds.
    fn create_model(
        &self, model: ModelId, base_model: &str, rank: u32, seed: u64, lora_layers: LoraLayers,
    ) -> impl Future<Output = Result<(), Report<WorkerError>>> + Send;

    fn forward_backward(
        &self, model: ModelId, request: ForwardBackward,
    ) -> impl Future<Output = Result<ForwardBackwardOutput, Report<WorkerError>>> + Send;

    /// Applies the gradients accumulated since the last step.
    fn optim_step(
        &self, model: ModelId, adam_params: AdamParams,
    ) -> impl Future<Output = Result<BTreeMap<String, f64>, Report<WorkerError>>> + Send;

    /// The model's current adapter weights, without optimizer state or
    /// gradients pending a step.
    fn save_weights_for_sampler(
        &self, model: ModelId,
    ) -> impl Future<Output = Result<AdapterWeights, Report<WorkerError>>> + Send;

    /// The model's weights and optimizer state, without gradients pending a
    /// step. `optimizer` is always set.
    fn save_state(
        &self, model: ModelId,
    ) -> impl Future<Output = Result<TrainingState, Report<WorkerError>>> + Send;

    /// Replaces the model's state with one `save_state` returned for the same
    /// engine and base, and drops gradients pending a step. Without
    /// `optimizer` the optimizer starts fresh.
    fn load_state(
        &self, model: ModelId, state: TrainingState,
    ) -> impl Future<Output = Result<(), Report<WorkerError>>> + Send;

    /// Replaces the model's weights with an adapter that
    /// `save_weights_for_sampler` returned for the same engine, base, and
    /// rank, or one uploaded in that layout; the optimizer starts fresh, and
    /// gradients pending a step are dropped.
    fn load_adapter(
        &self, model: ModelId, weights: AdapterWeights,
    ) -> impl Future<Output = Result<(), Report<WorkerError>>> + Send;

    /// Drops the model's state, if it holds any, as its session ended.
    fn delete_model(
        &self, model: ModelId,
    ) -> impl Future<Output = Result<(), Report<WorkerError>>> + Send;
}
