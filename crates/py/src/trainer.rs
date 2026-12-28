use std::collections::BTreeMap;

use error_stack::Report;
use metrl_types::ModelId;
use metrl_worker::{LossConfigValue, WorkerError};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::engine::{Engine, engine_error};
use crate::tensor::TensorData;

/// Tinker `Datum`: the model input's tokens and the loss function's inputs.
#[pyclass(frozen, module = "metrl._core")]
pub(crate) struct Datum(metrl_worker::Datum);

#[pymethods]
impl Datum {
    #[getter]
    fn tokens(&self) -> Vec<i32> {
        self.0.tokens.clone()
    }

    #[getter]
    fn loss_fn_inputs(&self) -> BTreeMap<String, TensorData> {
        self.0
            .loss_fn_inputs
            .iter()
            .map(|(name, tensor)| (name.clone(), TensorData(tensor.clone())))
            .collect()
    }

    #[getter]
    fn routed_experts(&self) -> Option<TensorData> {
        self.0
            .routed_experts
            .as_ref()
            .map(|tensor| TensorData(tensor.clone()))
    }
}

/// What `Trainer.forward` and `Trainer.forward_backward` return: one output
/// map per input datum, each with the same fields (contiguous runs sharing
/// dtypes and trailing shapes batch into one `ArrayRecord`), and metrics keyed
/// `name:reduction`.
#[pyclass(frozen, module = "metrl._core")]
pub(crate) struct ForwardBackwardOutput(metrl_worker::ForwardBackwardOutput);

#[pymethods]
impl ForwardBackwardOutput {
    #[new]
    fn new(
        loss_fn_outputs: Vec<BTreeMap<String, Py<TensorData>>>, metrics: BTreeMap<String, f64>,
    ) -> Self {
        Self(metrl_worker::ForwardBackwardOutput {
            loss_fn_outputs: loss_fn_outputs
                .into_iter()
                .map(|fields| {
                    fields
                        .into_iter()
                        .map(|(name, tensor)| (name, tensor.get().0.clone()))
                        .collect()
                })
                .collect(),
            metrics,
        })
    }
}

/// Which module groups a model's low-rank adapter adapts.
#[pyclass(frozen, get_all, module = "metrl._core")]
pub(crate) struct LoraLayers {
    mlp: bool,
    attn: bool,
    unembed: bool,
}

#[pymethods]
impl LoraLayers {
    #[new]
    #[pyo3(signature = (*, mlp = true, attn = true, unembed = true))]
    fn new(mlp: bool, attn: bool, unembed: bool) -> PyResult<Self> {
        if !(mlp || attn || unembed) {
            return Err(PyValueError::new_err(
                "at least one of mlp, attn, or unembed must be true",
            ));
        }
        Ok(Self { mlp, attn, unembed })
    }
}

/// Tinker `AdamParams`.
#[pyclass(frozen, get_all, module = "metrl._core")]
pub(crate) struct AdamParams {
    learning_rate: f64,
    beta1: f64,
    beta2: f64,
    eps: f64,
    weight_decay: f64,
    grad_clip_norm: f64,
}

/// What `Trainer.save_weights_for_sampler` returns, and `Adapter.load` and
/// `Trainer.load_adapter` read back: a low-rank adapter in PEFT layout, with
/// tensors named as in `adapter_model.safetensors`.
#[pyclass(frozen, module = "metrl._core")]
pub(crate) struct AdapterWeights(pub(crate) metrl_worker::AdapterWeights);

#[pymethods]
impl AdapterWeights {
    #[new]
    #[pyo3(signature = (*, rank, alpha, target_modules, tensors))]
    fn new(
        rank: u32, alpha: f64, target_modules: Vec<String>,
        tensors: BTreeMap<String, Py<TensorData>>,
    ) -> Self {
        Self(metrl_worker::AdapterWeights {
            rank,
            alpha,
            target_modules,
            tensors: tensors
                .into_iter()
                .map(|(name, tensor)| (name, tensor.get().0.clone()))
                .collect(),
        })
    }

    #[getter]
    fn rank(&self) -> u32 {
        self.0.rank
    }

    #[getter]
    fn alpha(&self) -> f64 {
        self.0.alpha
    }

    #[getter]
    fn target_modules(&self) -> Vec<String> {
        self.0.target_modules.clone()
    }

    /// In name order.
    #[getter]
    fn tensors(&self) -> BTreeMap<String, TensorData> {
        self.0
            .tensors
            .iter()
            .map(|(name, tensor)| (name.clone(), TensorData(tensor.clone())))
            .collect()
    }
}

/// What `Trainer.save_state` returns and `Trainer.load_state` receives: the
/// model's weights and optimizer state, in tensors whose names and layout
/// only the engine knows. `optimizer` is `None` when the optimizer was not
/// loaded and must start fresh.
#[pyclass(frozen, module = "metrl._core")]
pub(crate) struct TrainingState(metrl_worker::TrainingState);

#[pymethods]
impl TrainingState {
    #[new]
    #[pyo3(signature = (*, weights, optimizer))]
    fn new(
        weights: BTreeMap<String, Py<TensorData>>,
        optimizer: Option<BTreeMap<String, Py<TensorData>>>,
    ) -> Self {
        let tensors = |tensors: BTreeMap<String, Py<TensorData>>| {
            tensors
                .into_iter()
                .map(|(name, tensor)| (name, tensor.get().0.clone()))
                .collect()
        };
        Self(metrl_worker::TrainingState {
            weights: tensors(weights),
            optimizer: optimizer.map(tensors),
        })
    }

    /// In name order.
    #[getter]
    fn weights(&self) -> BTreeMap<String, TensorData> {
        self.0
            .weights
            .iter()
            .map(|(name, tensor)| (name.clone(), TensorData(tensor.clone())))
            .collect()
    }

    /// In name order.
    #[getter]
    fn optimizer(&self) -> Option<BTreeMap<String, TensorData>> {
        self.0.optimizer.as_ref().map(|optimizer| {
            optimizer
                .iter()
                .map(|(name, tensor)| (name.clone(), TensorData(tensor.clone())))
                .collect()
        })
    }
}

pub(crate) struct PythonTrainer(pub(crate) Engine);

impl metrl_worker::Trainer for PythonTrainer {
    async fn create_model(
        &self, model: ModelId, base_model: &str, rank: u32, seed: u64,
        lora_layers: metrl_types::LoraLayers,
    ) -> Result<(), Report<WorkerError>> {
        self.0
            .call("create_model", |py, ctx| {
                let layers = LoraLayers {
                    mlp: lora_layers.mlp,
                    attn: lora_layers.attn,
                    unembed: lora_layers.unembed,
                };
                Ok((ctx, model.to_string(), base_model, rank, seed, layers)
                    .into_pyobject(py)?
                    .unbind())
            })
            .await
            .map(drop)
    }

    async fn forward_backward(
        &self, model: ModelId, request: metrl_worker::ForwardBackward,
    ) -> Result<metrl_worker::ForwardBackwardOutput, Report<WorkerError>> {
        let method = if request.forward_only {
            "forward"
        } else {
            "forward_backward"
        };
        let output = self
            .0
            .call(method, |py, ctx| {
                let data = request
                    .data
                    .into_iter()
                    .map(|datum| Py::new(py, Datum(datum)))
                    .collect::<PyResult<Vec<_>>>()?;
                let config = PyDict::new(py);
                for (key, value) in request.loss_fn_config {
                    match value {
                        LossConfigValue::Number(number) => config.set_item(key, number)?,
                        LossConfigValue::Text(text) => config.set_item(key, text)?,
                    }
                }
                Ok((ctx, model.to_string(), data, request.loss_fn, config)
                    .into_pyobject(py)?
                    .unbind())
            })
            .await?;
        Python::attach(|py| {
            output
                .bind(py)
                .cast::<ForwardBackwardOutput>()
                .map(|output| output.get().0.clone())
                .map_err(PyErr::from)
        })
        .map_err(engine_error)
    }

    async fn optim_step(
        &self, model: ModelId, adam_params: metrl_types::AdamParams,
    ) -> Result<BTreeMap<String, f64>, Report<WorkerError>> {
        let metrics = self
            .0
            .call("optim_step", |py, ctx| {
                let adam_params = AdamParams {
                    learning_rate: adam_params.learning_rate,
                    beta1: adam_params.beta1,
                    beta2: adam_params.beta2,
                    eps: adam_params.eps,
                    weight_decay: adam_params.weight_decay,
                    grad_clip_norm: adam_params.grad_clip_norm,
                };
                Ok((ctx, model.to_string(), adam_params)
                    .into_pyobject(py)?
                    .unbind())
            })
            .await?;
        Python::attach(|py| metrics.extract(py)).map_err(engine_error)
    }

    async fn save_weights_for_sampler(
        &self, model: ModelId,
    ) -> Result<metrl_worker::AdapterWeights, Report<WorkerError>> {
        let weights = self
            .0
            .call("save_weights_for_sampler", |py, ctx| {
                Ok((ctx, model.to_string()).into_pyobject(py)?.unbind())
            })
            .await?;
        Python::attach(|py| {
            weights
                .bind(py)
                .cast::<AdapterWeights>()
                .map(|weights| weights.get().0.clone())
                .map_err(PyErr::from)
        })
        .map_err(engine_error)
    }

    async fn save_state(
        &self, model: ModelId,
    ) -> Result<metrl_worker::TrainingState, Report<WorkerError>> {
        let state = self
            .0
            .call("save_state", |py, ctx| {
                Ok((ctx, model.to_string()).into_pyobject(py)?.unbind())
            })
            .await?;
        Python::attach(|py| {
            state
                .bind(py)
                .cast::<TrainingState>()
                .map(|state| state.get().0.clone())
                .map_err(PyErr::from)
        })
        .map_err(engine_error)
    }

    async fn load_state(
        &self, model: ModelId, state: metrl_worker::TrainingState,
    ) -> Result<(), Report<WorkerError>> {
        self.0
            .call("load_state", |py, ctx| {
                let state = Py::new(py, TrainingState(state))?;
                Ok((ctx, model.to_string(), state).into_pyobject(py)?.unbind())
            })
            .await
            .map(drop)
    }

    async fn load_adapter(
        &self, model: ModelId, weights: metrl_worker::AdapterWeights,
    ) -> Result<(), Report<WorkerError>> {
        self.0
            .call("load_adapter", |py, ctx| {
                let weights = Py::new(py, AdapterWeights(weights))?;
                Ok((ctx, model.to_string(), weights)
                    .into_pyobject(py)?
                    .unbind())
            })
            .await
            .map(drop)
    }

    async fn delete_model(&self, model: ModelId) -> Result<(), Report<WorkerError>> {
        self.0
            .call("delete_model", |py, ctx| {
                Ok((ctx, model.to_string()).into_pyobject(py)?.unbind())
            })
            .await
            .map(drop)
    }
}
