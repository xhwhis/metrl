use std::sync::Arc;

use error_stack::Report;
use metrl_error::ErrorKind;
use metrl_proto::worker::worker_service_server::WorkerService;
use metrl_proto::worker::{
    self, BindRequest, BindResponse, CheckpointRequest, CheckpointResponse, DescribeRequest,
    DescribeResponse, ExecuteRequest, ExecuteResponse, ReleaseRequest, ReleaseResponse,
    SampleRequest, SampleResponse,
};
use metrl_types::WorkerId;
use tonic::{Request, Response, Status};

use crate::adapter::Downloads;
use crate::gate::{self, Gate};
use crate::training::Training;
use crate::{Adapter, Sampler, Trainer, WorkerError};

pub(crate) struct Worker<S, T> {
    pub(crate) id: WorkerId,
    pub(crate) bases: Vec<worker::Base>,
    pub(crate) sampler: Arc<S>,
    pub(crate) training: Arc<Training<T>>,
    pub(crate) object: metrl_object::Store,
    pub(crate) downloads: Downloads,
    pub(crate) gate: Arc<Gate>,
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

#[tonic::async_trait]
impl<S: Sampler, T: Trainer> WorkerService for Worker<S, T> {
    async fn describe(
        &self, _request: Request<DescribeRequest>,
    ) -> Result<Response<DescribeResponse>, Status> {
        Ok(Response::new(DescribeResponse {
            worker_id: self.id.0.to_string(),
            bases: self.bases.clone(),
        }))
    }

    async fn sample(
        &self, request: Request<SampleRequest>,
    ) -> Result<Response<SampleResponse>, Status> {
        use tracing::Instrument;
        let request = request.into_inner();
        self.addressed(&request.worker_id)?;
        let num_samples = request.num_samples as usize;
        let max_tokens = request.max_tokens as usize;
        // The server checks this too, against the workers it knew then.
        if let Some(base) = self
            .bases
            .iter()
            .find(|base| base.name == request.base_model)
            && request.prompt.len() + max_tokens > base.max_context_length as usize
        {
            return Err(Status::invalid_argument(format!(
                "the prompt and max_tokens exceed the base's max_context_length {}",
                base.max_context_length
            )));
        }
        let prompt_logprobs = if request.prompt_logprobs {
            request.prompt.len()
        } else {
            0
        };
        // Spawned spans may outlive the call the server gives up on, so they
        // follow its trace without holding its span open.
        let span = tracing::info_span!(parent: None, "sample", model_id = %request.model_id);
        metrl_telemetry::trace::follow(&span, &metrl_telemetry::trace::current());
        let tenant = gate::tenant(request.tenant.as_ref())
            .map_err(|report| span.in_scope(|| status(&report)))?;
        // Download an uncached adapter before taking a gate place so a slow
        // download, or a burst of misses waiting on it, never stalls other
        // orgs' calls. If the cache evicted a previously cached adapter while
        // this call waited for a place, release the place, download outside the
        // gate, and re-enter once with the preloaded weights so thrashing
        // cannot bounce a request indefinitely.
        let (place, adapter) = if request.adapter.is_empty() {
            (self.gate.enter(gate::Kind::Sample, tenant).await, None)
        } else {
            let mut preloaded = if self.sampler.has_adapter(&request.adapter) {
                None
            } else {
                Some(
                    self.downloads
                        .get(&self.object, &request.adapter)
                        .await
                        .map_err(|report| span.in_scope(|| status(&report)))?,
                )
            };
            // Taken here, so a call the server gives up on while it waits
            // gives up its turn.
            let mut place = self.gate.enter(gate::Kind::Sample, tenant).await;
            if preloaded.is_none() && !self.sampler.has_adapter(&request.adapter) {
                place.release();
                preloaded = Some(
                    self.downloads
                        .get(&self.object, &request.adapter)
                        .await
                        .map_err(|report| span.in_scope(|| status(&report)))?,
                );
                place = self.gate.enter(gate::Kind::Sample, tenant).await;
            }
            (
                place,
                Some(Adapter {
                    prefix: request.adapter.clone(),
                    object: self.object.clone(),
                    preloaded,
                }),
            )
        };
        let sampler = Arc::clone(&self.sampler);
        // The engine runs a call to the end even if the server gives up, so
        // the call keeps its place until the engine returns.
        let response = tokio::spawn(
            async move {
                place
                    .finish(sampler.sample(request, adapter).await)
                    .map_err(|report| status(&report))
            }
            .instrument(span.clone()),
        )
        .await
        .map_err(|error| Status::internal(error.to_string()))??;
        if response.sequences.len() != num_samples
            || response
                .sequences
                .iter()
                .any(|sequence| sequence.tokens.len() > max_tokens)
            || response.prompt_logprobs.len() != prompt_logprobs
        {
            let report = Report::new(WorkerError::failed()).attach(format!(
                "engine returned {} sequences and {} prompt logprobs for {num_samples} samples of \
                 at most {max_tokens} tokens and {prompt_logprobs} prompt logprobs",
                response.sequences.len(),
                response.prompt_logprobs.len()
            ));
            return Err(span.in_scope(|| status(&report)));
        }
        Ok(Response::new(response))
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

    async fn checkpoint(
        &self, request: Request<CheckpointRequest>,
    ) -> Result<Response<CheckpointResponse>, Status> {
        use tracing::Instrument;
        let request = request.into_inner();
        self.addressed(&request.worker_id)?;
        let span = tracing::info_span!(
            parent: None,
            "checkpoint",
            model_id = %request.model_id,
            generation = request.generation,
            seq = request.seq
        );
        metrl_telemetry::trace::follow(&span, &metrl_telemetry::trace::current());
        let training = Arc::clone(&self.training);
        // Runs to completion even if the server gives up, so the files are
        // never written while a later task changes the state.
        tokio::spawn(
            async move {
                training
                    .checkpoint(request)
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
        ErrorKind::InvalidArgument | ErrorKind::Expired => {
            Status::invalid_argument(error.to_string())
        }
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
