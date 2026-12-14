//! The `metrl._core` extension module.

mod base;
mod config;
mod engine;
mod logs;
mod runtime;
mod sampler;
mod tensor;
mod trainer;

use pyo3::prelude::*;

#[pymodule]
mod _core {
    #[pymodule_export]
    use crate::base::{Base, LoraModule};
    #[pymodule_export]
    use crate::config::{BaseConfig, Config};
    #[pymodule_export]
    use crate::engine::{Context, Phase};
    #[pymodule_export]
    use crate::logs::{init_telemetry, log};
    #[pymodule_export]
    use crate::runtime::{check_health, serve};
    #[pymodule_export]
    use crate::sampler::{
        Adapter, PromptAltTokens, SampleOptions, SampleResponse, SampledSequence, SamplingParams,
        TopkLogprobs,
    };
    #[pymodule_export]
    use crate::tensor::TensorData;
    #[pymodule_export]
    use crate::trainer::{
        AdamParams, AdapterWeights, Datum, ForwardBackwardOutput, LoraLayers, TrainingState,
    };
}
