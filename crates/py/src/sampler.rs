use error_stack::Report;
use metrl_proto::worker;
use metrl_worker::{DType, SampleOutput, SequenceRouting, WorkerError};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use tokio_util::sync::CancellationToken;

use crate::engine::{Engine, engine_error};
use crate::tensor::TensorData;
use crate::trainer::AdapterWeights;

/// Tinker `SamplingParams`. `seed` is `None` for a different draw on every
/// call. `stop` is `None` to keep the implicit end-of-sequence stop, and an
/// empty list to stop only at `max_tokens`.
#[pyclass(frozen, get_all, module = "metrl._core")]
pub(crate) struct SamplingParams {
    max_tokens: u32,
    seed: Option<u64>,
    temperature: f64,
    top_k: i32,
    top_p: f64,
    stop: Option<Stop>,
}

/// Extra prompt and sample logprob options for `Sampler.sample`.
#[pyclass(frozen, get_all, module = "metrl._core")]
pub(crate) struct SampleOptions {
    prompt_logprobs: bool,
    prompt_logprobs_last_n: Option<u32>,
    topk_prompt_logprobs: u32,
    topk_sample_logprobs: u32,
    /// Prompt logit row indices `i` (scoring prompt position `i + 1`) paired
    /// with `target_tokens`; empty when `target_prompt_logprobs` was omitted.
    target_rows: Vec<u32>,
    target_tokens: Vec<i32>,
    prompt_alt_tokens_k: u32,
}

/// Stop token ids or stop strings; a request never mixes them.
#[derive(Clone, IntoPyObject)]
pub(crate) enum Stop {
    Tokens(Vec<i32>),
    Strings(Vec<String>),
}

/// A saved low-rank adapter to sample with. Its files never change, so engines
/// may cache what `load` returns under `key`.
#[pyclass(frozen, module = "metrl._core")]
pub(crate) struct Adapter {
    adapter: metrl_worker::Adapter,
    /// The trace of the engine call that was given it, which a load joins.
    /// A load other calls share appears in this call's trace only.
    call: metrl_telemetry::trace::Context,
}

#[pymethods]
impl Adapter {
    #[getter]
    fn key(&self) -> &str {
        self.adapter.key()
    }

    /// Downloads and decodes the adapter, or returns weights already
    /// downloaded before the worker gate.
    async fn load(&self) -> PyResult<AdapterWeights> {
        use tracing::Instrument;
        if let Some(weights) = self.adapter.preloaded() {
            return Ok(AdapterWeights(weights));
        }
        let adapter = self.adapter.clone();
        let span = tracing::info_span!(
            parent: None,
            "download_adapter",
            key = adapter.key(),
            otel.status_code = tracing::field::Empty,
        );
        metrl_telemetry::trace::follow(&span, &self.call);
        let downloading = span.clone();
        // Object store clients need the Tokio runtime; dropping the handle
        // when Python cancels the call aborts the download.
        let loading = tokio_util::task::AbortOnDropHandle::new(
            pyo3_async_runtimes::tokio::get_runtime().spawn(
                async move {
                    let loaded = adapter.load().await;
                    if loaded.is_err() {
                        downloading.record("otel.status_code", "error");
                    }
                    loaded
                }
                .instrument(span),
            ),
        );
        loading
            .await
            .map_err(|error| PyRuntimeError::new_err(error.to_string()))?
            .map(AdapterWeights)
            .map_err(|report| PyRuntimeError::new_err(format!("{report:?}")))
    }
}

/// Dense `(length, k)` top-k token ids and logprobs; unscored positions hold
/// sentinel `(token_id=0, logprob=-99999.0)`.
#[pyclass(frozen, module = "metrl._core")]
pub(crate) struct TopkLogprobs(worker::TopkLogprobs);

#[pymethods]
impl TopkLogprobs {
    #[new]
    #[pyo3(signature = (*, token_ids, logprobs, k, length))]
    fn new(token_ids: Vec<i32>, logprobs: Vec<f32>, k: u32, length: u32) -> PyResult<Self> {
        let cells = (length as usize)
            .checked_mul(k as usize)
            .ok_or_else(|| PyValueError::new_err("topk shape overflows"))?;
        if token_ids.len() != cells || logprobs.len() != cells {
            return Err(PyValueError::new_err(format!(
                "topk_logprobs expects {cells} entries for ({length}, {k}), got {} ids and {} \
                 logprobs",
                token_ids.len(),
                logprobs.len()
            )));
        }
        Ok(Self(worker::TopkLogprobs {
            token_ids,
            logprobs,
            k,
            length,
        }))
    }
}

/// Dense `[len(prompt) - 1, k]` draws and their model logprobs at each prompt
/// position after the first.
#[pyclass(frozen, module = "metrl._core")]
pub(crate) struct PromptAltTokens(worker::PromptAltTokens);

#[pymethods]
impl PromptAltTokens {
    #[new]
    #[pyo3(signature = (*, tokens, logprobs, rows, k))]
    fn new(tokens: Vec<i64>, logprobs: Vec<f32>, rows: u32, k: u32) -> PyResult<Self> {
        let cells = (rows as usize)
            .checked_mul(k as usize)
            .ok_or_else(|| PyValueError::new_err("prompt_alt_tokens shape overflows"))?;
        if tokens.len() != cells || logprobs.len() != cells {
            return Err(PyValueError::new_err(format!(
                "prompt_alt_tokens expects {cells} entries for ({rows}, {k}), got {} tokens and \
                 {} logprobs",
                tokens.len(),
                logprobs.len()
            )));
        }
        Ok(Self(worker::PromptAltTokens {
            rows,
            k,
            tokens,
            logprobs,
        }))
    }
}

/// Tinker `SampledSequence`: the generated tokens, each one's logprob under
/// the distribution it was drawn from, why generation stopped (`"length"` or
/// `"stop"`), optional top-k logprobs per generated token, and optional
/// recorded `MoE` routed-expert indices for Rollout Routing Replay (R3).
#[pyclass(frozen, module = "metrl._core")]
pub(crate) struct SampledSequence {
    sequence: worker::SampledSequence,
    routing: Option<SequenceRouting>,
}

#[pymethods]
impl SampledSequence {
    #[new]
    #[pyo3(signature = (
        *,
        tokens,
        logprobs,
        stop_reason,
        topk_logprobs = None,
        routed_experts = None,
        num_experts = None,
    ))]
    fn new(
        tokens: Vec<i32>, logprobs: Vec<f32>, stop_reason: &str,
        topk_logprobs: Option<Py<TopkLogprobs>>, routed_experts: Option<Py<TensorData>>,
        num_experts: Option<u16>,
    ) -> PyResult<Self> {
        let stop_reason = match stop_reason {
            "length" => worker::StopReason::Length,
            "stop" => worker::StopReason::Stop,
            other => {
                return Err(PyValueError::new_err(format!(
                    "stop_reason must be \"length\" or \"stop\", not {other:?}"
                )));
            }
        };
        if logprobs.len() != tokens.len() {
            return Err(PyValueError::new_err(format!(
                "{} logprobs for {} tokens",
                logprobs.len(),
                tokens.len()
            )));
        }
        let routing = match (routed_experts, num_experts) {
            (None, None) => None,
            (Some(tensor), Some(experts)) if experts > 0 && i16::try_from(experts).is_ok() => {
                let inner = tensor.get().0.clone();
                if inner.dtype() != DType::Int16 || inner.shape().len() != 3 {
                    return Err(PyValueError::new_err(
                        "routed_experts must be a 3-D int16 TensorData [tokens, layers, topk]",
                    ));
                }
                Some(SequenceRouting {
                    num_experts: experts,
                    experts: inner,
                })
            }
            _ => {
                return Err(PyValueError::new_err(
                    "routed_experts and num_experts in [1, 32767] must be provided together",
                ));
            }
        };
        Ok(Self {
            sequence: worker::SampledSequence {
                tokens,
                logprobs,
                stop_reason: stop_reason as i32,
                topk_logprobs: topk_logprobs.map(|topk| topk.get().0.clone()),
            },
            routing,
        })
    }
}

/// What `Sampler.sample` returns: one sequence per requested sample and any
/// requested prompt logprobs, top-k prompt logprobs, target prompt logprobs
/// (aligned to `SampleOptions.target_rows`), and prompt alternative tokens.
#[pyclass(frozen, module = "metrl._core")]
pub(crate) struct SampleResponse {
    response: worker::SampleResponse,
    routing: Vec<Option<SequenceRouting>>,
    target_values: Option<Vec<f32>>,
}

#[pymethods]
impl SampleResponse {
    #[new]
    #[pyo3(signature = (
        sequences,
        prompt_logprobs = None,
        *,
        topk_prompt_logprobs = None,
        target_prompt_logprobs = None,
        prompt_alt_tokens = None,
    ))]
    fn new(
        sequences: Vec<Py<SampledSequence>>, prompt_logprobs: Option<Vec<Option<f32>>>,
        topk_prompt_logprobs: Option<Py<TopkLogprobs>>, target_prompt_logprobs: Option<Vec<f32>>,
        prompt_alt_tokens: Option<Py<PromptAltTokens>>,
    ) -> Self {
        let mut proto_sequences = Vec::with_capacity(sequences.len());
        let mut routing = Vec::with_capacity(sequences.len());
        for sequence in sequences {
            let inner = sequence.get();
            proto_sequences.push(inner.sequence.clone());
            routing.push(inner.routing.clone());
        }
        Self {
            response: worker::SampleResponse {
                sequences: proto_sequences,
                prompt_logprobs: prompt_logprobs
                    .unwrap_or_default()
                    .into_iter()
                    .map(|logprob| logprob.unwrap_or(f32::NAN))
                    .collect(),
                topk_prompt_logprobs: topk_prompt_logprobs.map(|topk| topk.get().0.clone()),
                target_prompt_logprobs: None,
                prompt_alt_tokens: prompt_alt_tokens.map(|alt| alt.get().0.clone()),
            },
            routing,
            target_values: target_prompt_logprobs,
        }
    }
}

struct TargetScatter {
    rows: u32,
    cols: u32,
    sparse: bool,
    total_len: usize,
    crow_indices: Vec<i64>,
    col_indices: Vec<i64>,
    /// Index into the final `values` vector for each scored `(row, token)`
    /// pair.
    positions: Vec<usize>,
}

impl TargetScatter {
    fn finish(
        self, scored: Option<Vec<f32>>,
    ) -> Result<worker::TargetPromptLogprobsResult, Report<WorkerError>> {
        let Some(scored) = scored else {
            return Err(Report::new(WorkerError::failed())
                .attach("engine omitted requested target_prompt_logprobs"));
        };
        if scored.len() != self.positions.len() {
            return Err(Report::new(WorkerError::failed()).attach(format!(
                "engine returned {} target_prompt_logprobs for {} cells",
                scored.len(),
                self.positions.len()
            )));
        }
        let mut values = vec![0.0_f32; self.total_len];
        for (pos, value) in self.positions.into_iter().zip(scored) {
            values[pos] = value;
        }
        Ok(worker::TargetPromptLogprobsResult {
            rows: self.rows,
            cols: self.cols,
            sparse: self.sparse,
            values,
            crow_indices: self.crow_indices,
            col_indices: self.col_indices,
        })
    }
}

struct PreparedTarget {
    rows: Vec<u32>,
    tokens: Vec<i32>,
    scatter: TargetScatter,
}

fn parse_target_token(token_id: i64) -> Result<i32, Report<WorkerError>> {
    i32::try_from(token_id)
        .ok()
        .filter(|&token| token >= 0)
        .ok_or_else(|| {
            Report::new(WorkerError::invalid(
                "target_prompt_logprobs token id out of range".to_owned(),
            ))
        })
}

fn prepare_target(
    target: worker::TargetPromptLogprobs, prompt_len: usize,
) -> Result<PreparedTarget, Report<WorkerError>> {
    use error_stack::ResultExt;
    let expected_rows = prompt_len.saturating_sub(1);
    if expected_rows == 0 || target.rows as usize != expected_rows || target.cols == 0 {
        return Err(Report::new(WorkerError::invalid(
            "target_prompt_logprobs shape must be [len(prompt) - 1, K] with K >= 1".to_owned(),
        )));
    }
    let mut target_rows = Vec::new();
    let mut target_tokens = Vec::new();
    let mut positions = Vec::new();
    let total_len = target.token_ids.len();
    if target.sparse {
        if target.crow_indices.len() != expected_rows + 1
            || target.col_indices.len() != total_len
            || target.crow_indices.first().copied() != Some(0)
            || target.crow_indices.last().copied() != Some(total_len as i64)
        {
            return Err(Report::new(WorkerError::invalid(
                "target_prompt_logprobs sparse CSR indices do not match shape".to_owned(),
            )));
        }
        let cols_i64 = i64::from(target.cols);
        if target
            .col_indices
            .iter()
            .any(|&col| col < 0 || col >= cols_i64)
        {
            return Err(Report::new(WorkerError::invalid(
                "target_prompt_logprobs col_indices out of bounds".to_owned(),
            )));
        }
        for (row, bounds) in target.crow_indices.windows(2).enumerate() {
            let start = usize::try_from(bounds[0]).change_context_lazy(|| {
                WorkerError::invalid("target_prompt_logprobs crow_indices negative".to_owned())
            })?;
            let end = usize::try_from(bounds[1]).change_context_lazy(|| {
                WorkerError::invalid("target_prompt_logprobs crow_indices negative".to_owned())
            })?;
            if start > end || end > total_len {
                return Err(Report::new(WorkerError::invalid(
                    "target_prompt_logprobs crow_indices out of bounds".to_owned(),
                )));
            }
            for (offset, &token_id) in target.token_ids[start..end].iter().enumerate() {
                if token_id == -1 {
                    continue;
                }
                target_rows.push(row as u32);
                target_tokens.push(parse_target_token(token_id)?);
                positions.push(start + offset);
            }
        }
    } else {
        let cols = target.cols as usize;
        if expected_rows.checked_mul(cols) != Some(total_len) {
            return Err(Report::new(WorkerError::invalid(
                "dense target_prompt_logprobs length does not match shape".to_owned(),
            )));
        }
        for (idx, &token_id) in target.token_ids.iter().enumerate() {
            if token_id == -1 {
                continue;
            }
            target_rows.push((idx / cols) as u32);
            target_tokens.push(parse_target_token(token_id)?);
            positions.push(idx);
        }
    }
    if positions.is_empty() {
        return Err(Report::new(WorkerError::invalid(
            "target_prompt_logprobs must contain at least one non-pad token".to_owned(),
        )));
    }
    let scatter = TargetScatter {
        rows: target.rows,
        cols: target.cols,
        sparse: target.sparse,
        total_len,
        crow_indices: target.crow_indices,
        col_indices: target.col_indices,
        positions,
    };
    Ok(PreparedTarget {
        rows: target_rows,
        tokens: target_tokens,
        scatter,
    })
}

pub(crate) struct PythonSampler(pub(crate) Engine);

impl metrl_worker::Sampler for PythonSampler {
    fn has_adapter(&self, key: &str) -> bool {
        Python::attach(|py| {
            match self
                .0
                .object
                .call_method1(py, "has_adapter", (key,))
                .and_then(|result| result.extract::<bool>(py))
            {
                Ok(cached) => cached,
                Err(error) => {
                    tracing::warn!(%error, key, "Sampler.has_adapter failed");
                    false
                }
            }
        })
    }

    async fn sample(
        &self, request: worker::SampleRequest, adapter: Option<metrl_worker::Adapter>,
        cancel: CancellationToken,
    ) -> Result<SampleOutput, Report<WorkerError>> {
        let (target_rows, target_tokens, scatter) = match request.target_prompt_logprobs {
            Some(target) => {
                let prepared = prepare_target(target, request.prompt.len())?;
                (prepared.rows, prepared.tokens, Some(prepared.scatter))
            }
            None => (Vec::new(), Vec::new(), None),
        };
        let options = SampleOptions {
            prompt_logprobs: request.prompt_logprobs,
            prompt_logprobs_last_n: request.prompt_logprobs_last_n,
            topk_prompt_logprobs: request.topk_prompt_logprobs,
            topk_sample_logprobs: request.topk_sample_logprobs,
            target_rows,
            target_tokens,
            prompt_alt_tokens_k: request.prompt_alt_tokens_k,
        };
        let response = self
            .0
            .call_cancellable("sample", cancel.clone(), |py, ctx| {
                let adapter = adapter.map(|adapter| {
                    Adapter {
                        adapter,
                        call: ctx.trace.clone(),
                    }
                });
                let params = SamplingParams {
                    max_tokens: request.max_tokens,
                    seed: request.seed,
                    temperature: request.temperature,
                    top_k: request.top_k,
                    top_p: request.top_p,
                    stop: request.stop.map(|stop| {
                        if stop.strings.is_empty() {
                            Stop::Tokens(stop.tokens)
                        } else {
                            Stop::Strings(stop.strings)
                        }
                    }),
                };
                Ok((
                    ctx,
                    request.model_id,
                    request.base_model,
                    adapter,
                    request.prompt,
                    request.num_samples,
                    params,
                    options,
                )
                    .into_pyobject(py)?
                    .unbind())
            })
            .await?;
        let (mut worker_response, routing, target_values) = Python::attach(|py| {
            response
                .bind(py)
                .cast::<SampleResponse>()
                .map(|response| {
                    let inner = response.get();
                    (
                        inner.response.clone(),
                        inner.routing.clone(),
                        inner.target_values.clone(),
                    )
                })
                .map_err(PyErr::from)
        })
        .map_err(engine_error)?;
        if let Some(scatter) = scatter {
            if !cancel.is_cancelled() {
                worker_response.target_prompt_logprobs = Some(scatter.finish(target_values)?);
            }
        } else if target_values.is_some() {
            return Err(Report::new(WorkerError::failed())
                .attach("engine returned unexpected target_prompt_logprobs"));
        }
        Ok(SampleOutput {
            response: worker_response,
            routing,
        })
    }
}
