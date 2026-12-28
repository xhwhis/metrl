use std::collections::HashMap;
use std::num::NonZeroUsize;
use std::sync::Arc;

use error_stack::Report;
use metrl_error::ErrorKind;
use metrl_proto::worker::worker_service_server::WorkerService;
use metrl_proto::worker::{
    self, BindRequest, BindResponse, CancelSampleRequest, CancelSampleResponse, CheckpointRequest,
    CheckpointResponse, DescribeRequest, DescribeResponse, ExecuteRequest, ExecuteResponse,
    ReleaseRequest, ReleaseResponse, SampleRequest, SampleResponse,
};
use metrl_types::{OrgId, RequestId, WorkerId};
use tokio_util::sync::CancellationToken;
use tonic::{Request, Response, Status};

use crate::adapter::Downloads;
use crate::gate::{self, Gate};
use crate::sync::Mutex;
use crate::training::{Training, routing};
use crate::{Adapter, SampleOutput, Sampler, Trainer, WorkerError};

pub(crate) struct Worker<S, T> {
    pub(crate) id: WorkerId,
    pub(crate) bases: Vec<worker::Base>,
    pub(crate) max_engine_calls: NonZeroUsize,
    pub(crate) sampler: Arc<S>,
    pub(crate) training: Arc<Training<T>>,
    pub(crate) object: metrl_object::Store,
    pub(crate) downloads: Downloads,
    pub(crate) gate: Arc<Gate>,
    /// Active sample calls keyed by `RequestId`, so `CancelSample` can signal
    /// cooperative early exit while queued, downloading, or running in the
    /// engine without dropping gate places.
    pub(crate) active_samples: Arc<Mutex<HashMap<RequestId, CancellationToken>>>,
}

struct ActiveSampleGuard {
    active: Arc<Mutex<HashMap<RequestId, CancellationToken>>>,
    request_id: Option<RequestId>,
}

impl Drop for ActiveSampleGuard {
    fn drop(&mut self) {
        if let Some(request_id) = self.request_id {
            self.active.lock().remove(&request_id);
        }
    }
}

/// Signals cooperative cancellation to the spawned engine task if the gRPC
/// `Sample` handler is dropped before the engine returns (for example on client
/// disconnect or server cancellation).
struct CancelOnDrop {
    cancel: CancellationToken,
    armed: bool,
}

impl CancelOnDrop {
    fn new(cancel: CancellationToken) -> Self {
        Self {
            cancel,
            armed: true,
        }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        if self.armed {
            self.cancel.cancel();
        }
    }
}

impl<S, T> Worker<S, T> {
    /// Rejects a request a server meant for a worker that used to listen at
    /// this address.
    fn addressed(&self, worker_id: &str) -> Result<(), Status> {
        if worker_id == self.id.0.to_string() {
            Ok(())
        } else {
            Err(Status::failed_precondition(
                "request is addressed to another worker",
            ))
        }
    }
}

impl<S: Sampler, T: Trainer> Worker<S, T> {
    /// Downloads any uncached adapter outside the gate, takes a gate place,
    /// and aborts cleanly if `cancel` was signalled while downloading or
    /// waiting.
    async fn acquire_sample_place(
        &self, adapter_prefix: &str, tenant: &worker::Tenant, cancel: &CancellationToken,
        span: &tracing::Span,
    ) -> Result<(gate::Place, Option<Adapter>), Status> {
        if adapter_prefix.is_empty() {
            let place = self.gate.enter(gate::Kind::Sample, tenant).await;
            if cancel.is_cancelled() {
                place.release();
                return Err(Status::cancelled("sample cancelled"));
            }
            return Ok((place, None));
        }
        let mut preloaded = if self.sampler.has_adapter(adapter_prefix) {
            None
        } else {
            Some(
                self.downloads
                    .get(&self.object, adapter_prefix)
                    .await
                    .map_err(|report| span.in_scope(|| status(&report)))?,
            )
        };
        if cancel.is_cancelled() {
            return Err(Status::cancelled("sample cancelled"));
        }
        // Taken here, so a call the server gives up on while it waits gives up
        // its turn.
        let mut place = self.gate.enter(gate::Kind::Sample, tenant).await;
        if cancel.is_cancelled() {
            place.release();
            return Err(Status::cancelled("sample cancelled"));
        }
        if preloaded.is_none() && !self.sampler.has_adapter(adapter_prefix) {
            place.release();
            preloaded = Some(
                self.downloads
                    .get(&self.object, adapter_prefix)
                    .await
                    .map_err(|report| span.in_scope(|| status(&report)))?,
            );
            if cancel.is_cancelled() {
                return Err(Status::cancelled("sample cancelled"));
            }
            place = self.gate.enter(gate::Kind::Sample, tenant).await;
            if cancel.is_cancelled() {
                place.release();
                return Err(Status::cancelled("sample cancelled"));
            }
        }
        Ok((
            place,
            Some(Adapter {
                prefix: adapter_prefix.to_owned(),
                object: self.object.clone(),
                preloaded,
            }),
        ))
    }
}

#[tonic::async_trait]
impl<S: Sampler, T: Trainer> WorkerService for Worker<S, T> {
    async fn describe(
        &self, _request: Request<DescribeRequest>,
    ) -> Result<Response<DescribeResponse>, Status> {
        let max_engine_calls = u32::try_from(self.max_engine_calls.get().min(i32::MAX as usize))
            .expect("i32::MAX fits in u32");
        Ok(Response::new(DescribeResponse {
            worker_id: self.id.0.to_string(),
            bases: self.bases.clone(),
            max_engine_calls,
        }))
    }

    async fn sample(
        &self, request: Request<SampleRequest>,
    ) -> Result<Response<SampleResponse>, Status> {
        use tracing::Instrument;
        let request = request.into_inner();
        self.addressed(&request.worker_id)?;
        let request_id = if request.request_id.is_empty() {
            None
        } else {
            Some(request.request_id.parse::<RequestId>().map_err(|error| {
                Status::invalid_argument(format!("invalid request_id: {error}"))
            })?)
        };
        // Register the cancel token before downloading adapters or waiting on
        // the gate so a `CancelSample` arriving in the queue aborts before
        // invoking the engine.
        let cancel = CancellationToken::new();
        let guard = ActiveSampleGuard {
            active: Arc::clone(&self.active_samples),
            request_id,
        };
        if let Some(id) = request_id {
            self.active_samples.lock().insert(id, cancel.clone());
        }
        let num_samples = request.num_samples as usize;
        let max_tokens = request.max_tokens as usize;
        // The server checks this too, against the workers it knew then.
        if let Some(base) = self
            .bases
            .iter()
            .find(|base| base.name == request.base_model)
        {
            if !base.roles().any(|role| role == worker::Role::Sampler) {
                return Err(Status::failed_precondition(
                    "worker does not sample the requested base",
                ));
            }
            if request.prompt.len().saturating_add(max_tokens) > base.max_context_length as usize {
                return Err(Status::invalid_argument(format!(
                    "the prompt and max_tokens exceed the base's max_context_length {}",
                    base.max_context_length
                )));
            }
        }
        let expected = ExpectedSample {
            num_samples,
            max_tokens,
            prompt_len: request.prompt.len(),
            prompt_logprobs: request.prompt_logprobs,
            topk_prompt: request.topk_prompt_logprobs,
            topk_sample: request.topk_sample_logprobs,
            target_len: request
                .target_prompt_logprobs
                .as_ref()
                .map(|target| target.token_ids.len()),
            alt_k: request.prompt_alt_tokens_k,
        };
        // Spawned spans may outlive the call the server gives up on, so they
        // follow its trace without holding its span open.
        let span = tracing::info_span!(parent: None, "sample", model_id = %request.model_id);
        metrl_telemetry::trace::follow(&span, &metrl_telemetry::trace::current());
        let tenant = gate::tenant(request.tenant.as_ref())
            .map_err(|report| span.in_scope(|| status(&report)))?;
        let org = OrgId(tenant.org_id.clone());
        let (place, adapter) = self
            .acquire_sample_place(&request.adapter, tenant, &cancel, &span)
            .await?;
        let sampler = Arc::clone(&self.sampler);
        let cancel_run = cancel.clone();
        let mut cancel_on_drop = CancelOnDrop::new(cancel.clone());
        // The engine runs until it returns or exits early on `cancel`, so the
        // call keeps its place until the engine returns.
        let result = tokio::spawn(
            async move {
                let _guard = guard;
                place
                    .finish(sampler.sample(request, adapter, cancel_run).await)
                    .map_err(|report| status(&report))
            }
            .instrument(span.clone()),
        )
        .await
        .map_err(|error| Status::internal(error.to_string()))?;
        cancel_on_drop.disarm();
        if cancel.is_cancelled() {
            return Err(Status::cancelled("sample cancelled"));
        }
        let SampleOutput { response, routing } = result?;
        if let Err(reason) = validate_sample_response(&expected, &response) {
            let report = Report::new(WorkerError::failed()).attach(reason);
            return Err(span.in_scope(|| status(&report)));
        }
        if !routing.is_empty() && routing.len() != response.sequences.len() {
            let report = Report::new(WorkerError::failed()).attach(format!(
                "engine returned {} routing entries for {} sequences",
                routing.len(),
                response.sequences.len()
            ));
            return Err(span.in_scope(|| status(&report)));
        }
        if let Some(req_id) = request_id
            && routing.iter().any(Option::is_some)
        {
            routing::upload_all(&self.object, &org, req_id, expected.prompt_len, routing)
                .instrument(span.clone())
                .await
                .map_err(|report| span.in_scope(|| status(&report)))?;
        }
        Ok(Response::new(response))
    }

    async fn cancel_sample(
        &self, request: Request<CancelSampleRequest>,
    ) -> Result<Response<CancelSampleResponse>, Status> {
        let request = request.into_inner();
        self.addressed(&request.worker_id)?;
        if let Ok(request_id) = request.request_id.parse::<RequestId>()
            && let Some(token) = self.active_samples.lock().get(&request_id)
        {
            token.cancel();
        }
        Ok(Response::new(CancelSampleResponse {}))
    }

    async fn bind(&self, request: Request<BindRequest>) -> Result<Response<BindResponse>, Status> {
        use tracing::Instrument;
        let request = request.into_inner();
        self.addressed(&request.worker_id)?;
        let Some(base) = self.bases.iter().find(|base| {
            base.name == request.base
                && base.revision == request.revision
                && base.roles().any(|role| role == worker::Role::Trainer)
        }) else {
            return Err(Status::failed_precondition(
                "worker does not serve the requested base revision",
            ));
        };
        let max_context_length = base.max_context_length;
        let span = tracing::info_span!(
            parent: None,
            "bind",
            model_id = %request.model_id,
            generation = request.generation
        );
        metrl_telemetry::trace::follow(&span, &metrl_telemetry::trace::current());
        let training = Arc::clone(&self.training);
        // Runs to completion even if the server gives up, so the engine never
        // sees a half-created model.
        tokio::spawn(
            async move {
                training
                    .bind(request, max_context_length)
                    .await
                    .map_err(|report| status(&report))
            }
            .instrument(span),
        )
        .await
        .map_err(|error| Status::internal(error.to_string()))?
        .map(|at| Response::new(BindResponse { at: at.0 }))
    }

    async fn execute(
        &self, request: Request<ExecuteRequest>,
    ) -> Result<Response<ExecuteResponse>, Status> {
        use tracing::Instrument;
        let request = request.into_inner();
        self.addressed(&request.worker_id)?;
        let span = tracing::info_span!(
            parent: None,
            "execute",
            model_id = %request.model_id,
            generation = request.generation,
            seq = request.seq
        );
        metrl_telemetry::trace::follow(&span, &metrl_telemetry::trace::current());
        let training = Arc::clone(&self.training);
        // Runs to completion even if the server gives up, so the engine never
        // sees a half-applied task and a retry finds its response.
        tokio::spawn(
            async move {
                training
                    .execute(request)
                    .await
                    .map_err(|report| status(&report))
            }
            .instrument(span),
        )
        .await
        .map_err(|error| Status::internal(error.to_string()))?
        .map(Response::new)
    }

    async fn stage_checkpoint(
        &self, request: Request<CheckpointRequest>,
    ) -> Result<Response<CheckpointResponse>, Status> {
        use tracing::Instrument;
        let request = request.into_inner();
        self.addressed(&request.worker_id)?;
        let span = tracing::info_span!(
            parent: None,
            "stage_checkpoint",
            model_id = %request.model_id,
            generation = request.generation,
            seq = request.seq
        );
        metrl_telemetry::trace::follow(&span, &metrl_telemetry::trace::current());
        let training = Arc::clone(&self.training);
        // Runs to completion even if the server gives up, so a retry finds the
        // staged snapshot without calling the engine again.
        tokio::spawn(
            async move {
                training
                    .stage_checkpoint(request)
                    .await
                    .map_err(|report| status(&report))
            }
            .instrument(span),
        )
        .await
        .map_err(|error| Status::internal(error.to_string()))?
        .map(|()| Response::new(CheckpointResponse {}))
    }

    async fn flush_checkpoint(
        &self, request: Request<CheckpointRequest>,
    ) -> Result<Response<CheckpointResponse>, Status> {
        use tracing::Instrument;
        let request = request.into_inner();
        self.addressed(&request.worker_id)?;
        let span = tracing::info_span!(
            parent: None,
            "flush_checkpoint",
            model_id = %request.model_id,
            generation = request.generation,
            seq = request.seq
        );
        metrl_telemetry::trace::follow(&span, &metrl_telemetry::trace::current());
        let training = Arc::clone(&self.training);
        // Runs to completion even if the server gives up, so retries past the
        // call timeout join the in-flight upload instead of restarting it.
        tokio::spawn(
            async move {
                training
                    .flush_checkpoint(request)
                    .await
                    .map_err(|report| status(&report))
            }
            .instrument(span),
        )
        .await
        .map_err(|error| Status::internal(error.to_string()))?
        .map(|()| Response::new(CheckpointResponse {}))
    }

    async fn release(
        &self, request: Request<ReleaseRequest>,
    ) -> Result<Response<ReleaseResponse>, Status> {
        use tracing::Instrument;
        let request = request.into_inner();
        self.addressed(&request.worker_id)?;
        let span = tracing::info_span!(parent: None, "release", model_id = %request.model_id);
        metrl_telemetry::trace::follow(&span, &metrl_telemetry::trace::current());
        let training = Arc::clone(&self.training);
        // Runs to completion even if the server gives up, so the slot never
        // keeps a state the engine dropped.
        tokio::spawn(
            async move {
                training
                    .release(request)
                    .await
                    .map_err(|report| status(&report))
            }
            .instrument(span),
        )
        .await
        .map_err(|error| Status::internal(error.to_string()))?
        .map(|()| Response::new(ReleaseResponse {}))
    }
}

/// The status a server sees for a failed call. The full report is logged
/// here, in the call's span, because the server only sees the status.
fn status(report: &Report<WorkerError>) -> Status {
    let error = report.current_context();
    if !matches!(error.kind, ErrorKind::Unavailable | ErrorKind::Internal) {
        tracing::debug!(error = ?report, "worker call rejected");
    }
    match error.kind {
        ErrorKind::InvalidArgument
        | ErrorKind::Expired
        | ErrorKind::PayloadTooLarge
        | ErrorKind::UnsupportedMediaType => Status::invalid_argument(error.to_string()),
        ErrorKind::Unauthorized => Status::unauthenticated(error.to_string()),
        ErrorKind::NotFound | ErrorKind::Gone => Status::not_found(error.to_string()),
        ErrorKind::Overloaded => Status::resource_exhausted(error.to_string()),
        ErrorKind::Fenced => Status::aborted(error.to_string()),
        ErrorKind::PreconditionFailed => Status::failed_precondition(error.to_string()),
        ErrorKind::Unavailable => {
            tracing::warn!(error = ?report, "worker call can be retried");
            Status::unavailable(error.to_string())
        }
        ErrorKind::Internal => {
            tracing::error!(error = ?report, "worker call failed");
            Status::internal(error.to_string())
        }
    }
}

struct ExpectedSample {
    num_samples: usize,
    max_tokens: usize,
    prompt_len: usize,
    prompt_logprobs: bool,
    topk_prompt: u32,
    topk_sample: u32,
    target_len: Option<usize>,
    alt_k: u32,
}

fn validate_topk(
    label: &str, topk: Option<&worker::TopkLogprobs>, length: usize, k: u32,
) -> Result<(), String> {
    if k == 0 {
        if topk.is_some() {
            return Err(format!("engine returned unexpected {label}"));
        }
        return Ok(());
    }
    let Some(topk) = topk else {
        return Err(format!("engine omitted requested {label}"));
    };
    let expected = length.saturating_mul(k as usize);
    if topk.length as usize != length
        || topk.k != k
        || topk.token_ids.len() != expected
        || topk.logprobs.len() != expected
    {
        return Err(format!(
            "engine returned malformed {label}: shape ({}, {}), {} ids, {} logprobs",
            topk.length,
            topk.k,
            topk.token_ids.len(),
            topk.logprobs.len()
        ));
    }
    Ok(())
}

fn validate_sample_response(
    expected: &ExpectedSample, response: &SampleResponse,
) -> Result<(), String> {
    if response.sequences.len() != expected.num_samples {
        return Err(format!(
            "engine returned {} sequences for {} samples",
            response.sequences.len(),
            expected.num_samples
        ));
    }
    let expected_prompt_lp = if expected.prompt_logprobs {
        expected.prompt_len
    } else {
        0
    };
    if response.prompt_logprobs.len() != expected_prompt_lp {
        return Err(format!(
            "engine returned {} prompt logprobs for {expected_prompt_lp}",
            response.prompt_logprobs.len()
        ));
    }
    for sequence in &response.sequences {
        if sequence.tokens.len() > expected.max_tokens
            || sequence.logprobs.len() != sequence.tokens.len()
        {
            return Err(format!(
                "engine returned sequence of {} tokens and {} logprobs for max_tokens {}",
                sequence.tokens.len(),
                sequence.logprobs.len(),
                expected.max_tokens
            ));
        }
        validate_topk(
            "topk_sample_logprobs",
            sequence.topk_logprobs.as_ref(),
            sequence.tokens.len(),
            expected.topk_sample,
        )?;
    }
    validate_topk(
        "topk_prompt_logprobs",
        response.topk_prompt_logprobs.as_ref(),
        expected.prompt_len,
        expected.topk_prompt,
    )?;
    match (
        expected.target_len,
        response.target_prompt_logprobs.as_ref(),
    ) {
        (None, None) => {}
        (Some(len), Some(target)) if target.values.len() == len => {}
        (Some(len), Some(target)) => {
            return Err(format!(
                "engine returned {} target_prompt_logprobs values for {len}",
                target.values.len()
            ));
        }
        (Some(_), None) => return Err("engine omitted requested target_prompt_logprobs".to_owned()),
        (None, Some(_)) => {
            return Err("engine returned unexpected target_prompt_logprobs".to_owned());
        }
    }
    match (expected.alt_k, response.prompt_alt_tokens.as_ref()) {
        (0, None) => {}
        (0, Some(_)) => return Err("engine returned unexpected prompt_alt_tokens".to_owned()),
        (_, None) => return Err("engine omitted requested prompt_alt_tokens".to_owned()),
        (k, Some(alt)) => {
            let rows = expected.prompt_len.saturating_sub(1);
            let cells = rows.saturating_mul(k as usize);
            if alt.rows as usize != rows
                || alt.k != k
                || alt.tokens.len() != cells
                || alt.logprobs.len() != cells
            {
                return Err(format!(
                    "engine returned malformed prompt_alt_tokens: shape ({}, {}), {} tokens, {} \
                     logprobs",
                    alt.rows,
                    alt.k,
                    alt.tokens.len(),
                    alt.logprobs.len()
                ));
            }
        }
    }
    Ok(())
}
