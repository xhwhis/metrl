use error_stack::Report;
use metrl_error::ErrorKind;
use metrl_worker::WorkerError;
use pyo3::exceptions::{PyBaseException, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyTuple, PyType};
use pyo3_async_runtimes::TaskLocals;
use tokio_util::sync::CancellationToken;

/// A Python trainer or sampler whose coroutines run on the worker's event
/// loop.
pub(crate) struct Engine {
    /// The Protocol `object` implements, `Sampler` or `Trainer`, which names
    /// its calls' spans.
    pub(crate) protocol: &'static str,
    pub(crate) object: Py<PyAny>,
    pub(crate) locals: TaskLocals,
}

impl Engine {
    /// Awaits the engine's `method`, called with the arguments `args` builds
    /// around the call's [`Context`], in a span named after it, such as
    /// `Trainer.forward_backward`. The span reads as an error when the engine
    /// fails, not when it rejects a request the user got wrong, as the HTTP
    /// and task spans do.
    pub(crate) async fn call(
        &self, method: &'static str,
        args: impl FnOnce(Python<'_>, Context) -> PyResult<Py<PyTuple>> + Send,
    ) -> Result<Py<PyAny>, Report<WorkerError>> {
        self.call_cancellable(method, CancellationToken::new(), args)
            .await
    }

    /// Like [`Self::call`], wiring `cancel` into `Context::is_cancelled` and
    /// `Context::wait_cancelled`.
    pub(crate) async fn call_cancellable(
        &self, method: &'static str, cancel: CancellationToken,
        args: impl FnOnce(Python<'_>, Context) -> PyResult<Py<PyTuple>> + Send,
    ) -> Result<Py<PyAny>, Report<WorkerError>> {
        use tracing::Instrument;
        let span = tracing::info_span!(
            "engine",
            otel.name = %format_args!("{}.{method}", self.protocol),
            otel.status_code = tracing::field::Empty,
        );
        let called = async {
            // Taken inside the span, so the context names it. The engine may
            // keep `ctx` past the call; holding only the context, it cannot
            // hold the span open.
            let context = Context {
                trace: metrl_telemetry::trace::current(),
                cancel,
            };
            let future = Python::attach(|py| {
                let args = args(py, context)?;
                let coroutine = self.object.call_method1(py, method, args.bind(py))?;
                pyo3_async_runtimes::into_future_with_locals(&self.locals, coroutine.into_bound(py))
            })
            .map_err(engine_error)?;
            future.await.map_err(engine_error)
        }
        .instrument(span.clone())
        .await;
        if let Err(report) = &called
            && report.current_context().kind != ErrorKind::InvalidArgument
        {
            span.record("otel.status_code", "error");
        }
        called
    }
}

/// What every engine call carries first. `span(name)` times a phase of the
/// call, such as loading an adapter, in its trace; `is_cancelled()` and
/// `wait_cancelled()` report when a server explicitly cancels a sampling call.
#[pyclass(frozen, module = "metrl._core")]
pub(crate) struct Context {
    pub(crate) trace: metrl_telemetry::trace::Context,
    cancel: CancellationToken,
}

#[pymethods]
impl Context {
    /// A span for a phase of this call, open from now until the `with` block
    /// it is used in ends: `with ctx.span("compute"): ...`.
    fn span(&self, name: &str) -> Phase {
        let span = tracing::info_span!(
            parent: None,
            "phase",
            otel.name = name,
            otel.status_code = tracing::field::Empty,
        );
        metrl_telemetry::trace::follow(&span, &self.trace);
        Phase(Some(span))
    }

    /// True once a server explicitly cancelled this call; samplers check it
    /// between decode steps to stop early.
    fn is_cancelled(&self) -> bool {
        self.cancel.is_cancelled()
    }

    /// Completes once a server explicitly cancelled this call; async samplers
    /// await it alongside generation to abort in-flight work immediately.
    async fn wait_cancelled(&self) {
        self.cancel.clone().cancelled_owned().await;
    }
}

/// A phase of an engine call; leaving its `with` block ends it, marked as an
/// error when the block raised anything but a `ValueError`.
#[pyclass(module = "metrl._core")]
pub(crate) struct Phase(Option<tracing::Span>);

#[pymethods]
impl Phase {
    fn __enter__(slf: Py<Self>) -> Py<Self> {
        slf
    }

    // The stub cannot name `types.TracebackType`, which it does not import,
    // so the traceback is any object; only whether the block raised matters.
    #[pyo3(signature = (
        exc_type: "type[BaseException] | None",
        exc_value: "BaseException | None",
        traceback: "object",
    ))]
    fn __exit__(
        &mut self, exc_type: Option<&Bound<'_, PyType>>,
        exc_value: Option<&Bound<'_, PyBaseException>>, traceback: Option<&Bound<'_, PyAny>>,
    ) {
        let _ = (exc_value, traceback);
        // A `ValueError` is the user's, as for the call that holds the phase.
        if let Some(span) = self.0.take()
            && exc_type
                .is_some_and(|raised| !matches!(raised.is_subclass_of::<PyValueError>(), Ok(true)))
        {
            span.record("otel.status_code", "error");
        }
    }
}

/// An engine raises `ValueError` for a request it cannot run as given; any
/// other exception is the engine's own failure.
pub(crate) fn engine_error(error: PyErr) -> Report<WorkerError> {
    let invalid = Python::attach(|py| {
        error
            .is_instance_of::<PyValueError>(py)
            .then(|| error.value(py).to_string())
    });
    match invalid {
        Some(message) => Report::new(error).change_context(WorkerError::invalid(message)),
        None => Report::new(error).change_context(WorkerError::failed()),
    }
}
