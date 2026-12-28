//! Plain tensor and training data types that cross the worker-engine seam.

use std::collections::BTreeMap;

use bytes::Bytes;
use error_stack::Report;

use crate::WorkerError;

/// A trainer's saved state, in tensors whose names and layout only its engine
/// knows.
#[derive(Clone, Debug)]
pub struct TrainingState {
    pub weights: BTreeMap<String, Tensor>,
    pub optimizer: Option<BTreeMap<String, Tensor>>,
}

/// A low-rank adapter in PEFT layout: `rank`, `alpha`, and `target_modules`
/// go to `adapter_config.json`, and the tensors to
/// `adapter_model.safetensors`.
#[derive(Clone, Debug)]
pub struct AdapterWeights {
    pub rank: u32,
    pub alpha: f64,
    pub target_modules: Vec<String>,
    pub tensors: BTreeMap<String, Tensor>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DType {
    Float32,
    BFloat16,
    Int16,
    Int64,
}

impl DType {
    pub fn size(self) -> usize {
        match self {
            Self::Float32 => 4,
            Self::BFloat16 | Self::Int16 => 2,
            Self::Int64 => 8,
        }
    }
}

/// A dense little-endian tensor whose data fills its shape.
#[derive(Clone, Debug)]
pub struct Tensor {
    data: Bytes,
    dtype: DType,
    shape: Vec<usize>,
}

impl Tensor {
    pub fn new(data: Bytes, dtype: DType, shape: Vec<usize>) -> Result<Self, Report<WorkerError>> {
        let bytes = shape
            .iter()
            .try_fold(dtype.size(), |bytes, dim| bytes.checked_mul(*dim));
        if bytes != Some(data.len()) {
            return Err(Report::new(WorkerError::invalid(format!(
                "{} bytes do not fill a {dtype:?} tensor of shape {shape:?}",
                data.len()
            ))));
        }
        Ok(Self { data, dtype, shape })
    }

    pub fn data(&self) -> &Bytes {
        &self.data
    }

    pub fn dtype(&self) -> DType {
        self.dtype
    }

    pub fn shape(&self) -> &[usize] {
        &self.shape
    }
}

/// Tinker `Datum`: the model input's tokens, the loss function's inputs, and
/// optional `[len(tokens), num_layers, topk]` `int16` `MoE` routed-expert
/// indices resolved from `model_input_spans`.
#[derive(Clone, Debug)]
pub struct Datum {
    pub tokens: Vec<i32>,
    pub loss_fn_inputs: BTreeMap<String, Tensor>,
    pub routed_experts: Option<Tensor>,
}

/// `MoE` routed-expert indices recorded for one sampled sequence: dense `int16`
/// tensor of shape `[total_tokens, num_layers, topk]` where every id is in
/// `[0, num_experts)`.
#[derive(Clone, Debug)]
pub struct SequenceRouting {
    pub num_experts: u16,
    pub experts: Tensor,
}

/// Output of `Sampler::sample`: the Tinker gRPC response plus optional
/// per-sequence `MoE` routing tensors uploaded directly to object storage.
#[derive(Clone, Debug)]
pub struct SampleOutput {
    pub response: metrl_proto::worker::SampleResponse,
    pub routing: Vec<Option<SequenceRouting>>,
}

/// A value in Tinker `ForwardBackwardInput.loss_fn_config`.
#[derive(Clone, Debug, PartialEq)]
pub enum LossConfigValue {
    Number(f64),
    Text(String),
}

/// Tinker `ForwardBackwardInput`.
#[derive(Clone, Debug)]
pub struct ForwardBackward {
    pub data: Vec<Datum>,
    pub loss_fn: String,
    pub loss_fn_config: BTreeMap<String, LossConfigValue>,
    /// Computes the outputs without accumulating gradients.
    pub forward_only: bool,
}

/// Tinker `ForwardBackwardOutput`: one output map per input datum.
#[derive(Clone, Debug)]
pub struct ForwardBackwardOutput {
    pub loss_fn_outputs: Vec<BTreeMap<String, Tensor>>,
    /// Each key is `name:reduction`, which tells the SDK how to combine it
    /// across chunks.
    pub metrics: BTreeMap<String, f64>,
}
