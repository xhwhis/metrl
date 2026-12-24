use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use pyo3::types::PyString;

use crate::config::Config;

/// Installs the worker's log subscriber, span exporter, and metrics recorder,
/// as `serve` does on its first call, so the engine's load logs too. Returns
/// the most verbose level any log keeps, as a Python logging level, for the
/// root logger: records below it would be dropped after crossing over.
#[pyfunction]
pub(crate) fn init_telemetry(worker_id: &str, config: &Bound<'_, Config>) -> PyResult<u32> {
    use tracing::level_filters::LevelFilter;
    // Entered so its tasks and the exporter's channel run on the worker's
    // runtime.
    let _enter = pyo3_async_runtimes::tokio::get_runtime().enter();
    metrl_telemetry::init("metrl-worker", worker_id, &config.get().0.telemetry)
        .map_err(|report| PyRuntimeError::new_err(format!("{report:?}")))?;
    Ok(match LevelFilter::current() {
        LevelFilter::OFF => 100,
        LevelFilter::ERROR => 40,
        LevelFilter::WARN => 30,
        LevelFilter::INFO => 20,
        LevelFilter::DEBUG => 10,
        LevelFilter::TRACE => 1,
    })
}

/// Logs a Python log record's message as an event of target `python`, at the
/// tracing level its Python `level` falls in, with the Python logger's name
/// as `logger`; `METRL_LOG=info,python=debug` lets through its debug records.
/// A message that is not valid UTF-8, such as one naming a file by
/// `os.fsdecode`, is logged with replacement characters. The GIL is released
/// while the line is written, since stdout may block.
#[pyfunction]
pub(crate) fn log(py: Python<'_>, level: u32, logger: &str, message: &Bound<'_, PyString>) {
    let message = message.to_string_lossy();
    py.detach(|| {
        match level {
            0..10 => tracing::trace!(target: "python", logger, "{message}"),
            10..20 => tracing::debug!(target: "python", logger, "{message}"),
            20..30 => tracing::info!(target: "python", logger, "{message}"),
            30..40 => tracing::warn!(target: "python", logger, "{message}"),
            _ => tracing::error!(target: "python", logger, "{message}"),
        }
    });
}
