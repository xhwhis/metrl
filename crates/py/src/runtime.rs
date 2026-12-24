use std::convert::Infallible;
use std::num::NonZeroU32;

use metrl_proto::worker;
use metrl_types::{LoraModuleGroup, Role, WorkerId};
use pyo3::coroutine::CancelHandle;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::inspect::PyStaticExpr;
use pyo3::prelude::*;
use tokio_util::sync::CancellationToken;

use crate::base::Base;
use crate::config::Config;
use crate::engine::Engine;
use crate::sampler::PythonSampler;
use crate::trainer::PythonTrainer;

/// An engine's sampler, any object, which the stub types as the
/// `metrl.worker.Sampler` Protocol it must implement. A string annotation
/// would name a module the stub does not import, and type checkers would
/// ignore it.
pub(crate) struct SamplerObject(Py<PyAny>);

impl FromPyObject<'_, '_> for SamplerObject {
    type Error = Infallible;

    const INPUT_TYPE: PyStaticExpr = pyo3::type_hint_identifier!("metrl.worker", "Sampler");

    fn extract(object: Borrowed<'_, '_, PyAny>) -> Result<Self, Infallible> {
        Ok(Self(object.to_owned().unbind()))
    }
}

/// An engine's trainer, typed in the stub as `metrl.worker.Trainer`, as
/// [`SamplerObject`] is.
pub(crate) struct TrainerObject(Py<PyAny>);

impl FromPyObject<'_, '_> for TrainerObject {
    type Error = Infallible;

    const INPUT_TYPE: PyStaticExpr = pyo3::type_hint_identifier!("metrl.worker", "Trainer");

    fn extract(object: Borrowed<'_, '_, PyAny>) -> Result<Self, Infallible> {
        Ok(Self(object.to_owned().unbind()))
    }
}

/// Serves the worker gRPC API and keeps it registered until cancelled.
/// `bases` holds what the engine loaded for each configured base, in order.
#[pyfunction]
pub(crate) async fn serve(
    worker_id: String, config: Py<Config>, bases: Vec<Py<Base>>, sampler: SamplerObject,
    trainer: TrainerObject, #[pyo3(cancel_handle)] mut cancel: CancelHandle,
) -> PyResult<()> {
    use tracing::Instrument;
    let id = uuid::Uuid::parse_str(&worker_id)
        .map(WorkerId)
        .map_err(|error| PyValueError::new_err(format!("worker_id must be a UUID: {error}")))?;
    let config = config.get().0.clone();
    let bases = resolve_bases(&config.bases, &bases)?;
    // Installs the log subscriber, span exporter, and metrics recorder unless
    // `init_telemetry` did. Entered so its tasks and the exporter's channel
    // run on the worker's runtime.
    let telemetry = {
        let _enter = pyo3_async_runtimes::tokio::get_runtime().enter();
        metrl_telemetry::init("metrl-worker", &worker_id, &config.telemetry)
            .map_err(|report| PyRuntimeError::new_err(format!("{report:?}")))?
    };
    metrl_telemetry::metric::zero_worker_counters();
    let locals = Python::attach(pyo3_async_runtimes::tokio::get_current_locals)?;
    let identity = metrl_worker::Identity {
        id,
        advertise_addr: config.advertise_addr,
        servers: config.servers,
        bases,
    };
    let shutdown = CancellationToken::new();
    // Python may drop this coroutine without cancelling it, for example when
    // its loop closes; the detached worker must still unregister and stop.
    let _guard = shutdown.clone().drop_guard();
    let sampler = PythonSampler(Engine {
        protocol: "Sampler",
        object: sampler.0,
        locals: locals.clone(),
    });
    let trainer = PythonTrainer(Engine {
        protocol: "Trainer",
        object: trainer.0,
        locals,
    });
    let stop = shutdown.clone();
    // `worker` is a parentless internal span, which the entry sampler drops.
    // It closes before the flush, so were it ever sampled, the flush would
    // export it and a test would see it as a stray root.
    let mut worker = pyo3_async_runtimes::tokio::get_runtime().spawn(
        async move {
            let served = metrl_worker::serve(
                identity,
                metrl_worker::Serving {
                    grpc_addr: config.grpc_addr,
                    system_addr: config.system_addr,
                    system: telemetry.router.clone(),
                },
                &config.object,
                config.max_engine_calls,
                sampler,
                trainer,
                stop,
            )
            .instrument(tracing::info_span!(parent: None, "worker"))
            .await;
            telemetry.flush().await;
            served
        }
        .instrument(tracing::info_span!("telemetry_flush")),
    );
    // On Python cancellation, unregister, then stop serving, before
    // re-raising.
    let (served, cancelled) = tokio::select! {
        served = &mut worker => (served, None),
        exception = cancel.cancelled() => {
            shutdown.cancel();
            (worker.await, Some(exception))
        }
    };
    let served = served
        .map_err(|error| PyRuntimeError::new_err(error.to_string()))?
        .map_err(|report| PyRuntimeError::new_err(format!("{report:?}")));
    match cancelled {
        Some(exception) => {
            Err(Python::attach(|py| {
                PyErr::from_value(exception.into_bound(py))
            }))
        }
        None => served,
    }
}

/// Fails unless the worker `config` describes answers `/live` on its system
/// port; `metrl-worker health` runs it as the image's health check.
#[pyfunction]
pub(crate) fn check_health(config: &Bound<'_, Config>) -> PyResult<()> {
    let addr = config.get().0.system_addr;
    config
        .py()
        .detach(|| metrl_telemetry::probe(addr))
        .map_err(|report| PyRuntimeError::new_err(format!("{report:?}")))
}

/// The worker `Base` for each configured base, paired with what the engine
/// loaded for it in order. Fails if their counts or names do not line up, or
/// a configured context length exceeds the engine's.
fn resolve_bases(
    configured: &[metrl_config::BaseConfig], loaded: &[Py<Base>],
) -> PyResult<Vec<worker::Base>> {
    if loaded.len() != configured.len() {
        return Err(PyValueError::new_err(format!(
            "the engine loaded {} bases for {} configured",
            loaded.len(),
            configured.len()
        )));
    }
    configured
        .iter()
        .zip(loaded)
        .map(|(configured, loaded)| {
            let loaded = loaded.get();
            if loaded.name != configured.name {
                return Err(PyValueError::new_err(format!(
                    "the engine loaded base {:?} for configured base {:?}",
                    loaded.name, configured.name
                )));
            }
            let max_context_length = match configured.max_context_length.map(NonZeroU32::get) {
                Some(length) if length > loaded.max_context_length => {
                    return Err(PyValueError::new_err(format!(
                        "base {:?} sets max_context_length {length}, above the {} the engine \
                         supports",
                        configured.name, loaded.max_context_length
                    )));
                }
                Some(length) => length,
                None => loaded.max_context_length,
            };
            Ok(worker::Base {
                name: loaded.name.clone(),
                revision: loaded.revision.clone(),
                arch: loaded.arch.clone(),
                tokenizer_id: loaded.tokenizer_id.clone(),
                max_context_length,
                max_lora_rank: loaded.max_lora_rank,
                lora_modules: loaded
                    .lora_modules
                    .iter()
                    .map(|(path, module)| {
                        let group = match module.group {
                            LoraModuleGroup::Attn => worker::LoraModuleGroup::Attn as i32,
                            LoraModuleGroup::Mlp => worker::LoraModuleGroup::Mlp as i32,
                            LoraModuleGroup::Unembed => worker::LoraModuleGroup::Unembed as i32,
                        };
                        let module = worker::LoraModule {
                            input_dims: module.input_dims,
                            output_dims: module.output_dims,
                            group,
                            num_experts: module.num_experts,
                        };
                        (path.clone(), module)
                    })
                    .collect(),
                roles: configured
                    .roles
                    .iter()
                    .map(|role| {
                        match role {
                            Role::Trainer => worker::Role::Trainer as i32,
                            Role::Sampler => worker::Role::Sampler as i32,
                        }
                    })
                    .collect(),
            })
        })
        .collect()
}
