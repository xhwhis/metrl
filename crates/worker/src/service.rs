use std::sync::Arc;

use error_stack::Report;
use metrl_proto::worker::worker_service_server::WorkerService;
use metrl_proto::worker::{
    self, BindRequest, BindResponse, CheckpointRequest, CheckpointResponse, DescribeRequest,
    DescribeResponse, ExecuteRequest, ExecuteResponse, ReleaseRequest, ReleaseResponse,
    SampleRequest, SampleResponse,
};
use metrl_types::WorkerId;
use tonic::{Request, Response, Status};

use crate::gate::{self, Gate};
use crate::training::Training;
use crate::{Adapter, Sampler, Trainer, WorkerError};

pub(crate) struct Worker<S, T> {
    pub(crate) id: WorkerId,
    pub(crate) bases: Vec<worker::Base>,
    pub(crate) sampler: Arc<S>,
    pub(crate) training: Arc<Training<T>>,
    pub(crate) object: metrl_object::Store,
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
        let prompt_logprobs = if request.prompt_logprobs {
            request.prompt.len()
        } else {
            0
        };
        let adapter = (!request.adapter.is_empty()).then(|| {
            Adapter {
                prefix: request.adapter.clone(),
                object: self.object.clone(),
            }
        });
        let tenant = gate::tenant(request.tenant.as_ref()).map_err(|report| status(&report))?;
        // Taken here, so a call the server gives up on while it waits gives up
        // its turn.
        let place = self.gate.enter(gate::Kind::Sample, tenant).await;
        // Spawned spans may outlive the call the server gives up on, so they
        // follow its trace without holding its span open.
        let span = tracing::info_span!(parent: None, "sample", model_id = %request.model_id);
        metrl_telemetry::trace::follow(&span, &metrl_telemetry::trace::current());
        let sampler = Arc::clone(&self.sampler);
        // The engine runs a call to the end even if the server gives up, so
        // the call keeps its place until the engine returns.
        let response = tokio::spawn(
            async move { place.finish(sampler.sample(request, adapter).await) }.instrument(span),
        )
        .await
        .map_err(|error| Status::internal(error.to_string()))?
        .map_err(|report| status(&report))?;
        if response.sequences.len() != num_samples
            || response
                .sequences
                .iter()
                .any(|sequence| sequence.tokens.len() > max_tokens)
            || response.prompt_logprobs.len() != prompt_logprobs
        {
            let report = Report::new(WorkerError::Failed).attach(format!(
                "engine returned {} sequences and {} prompt logprobs for {num_samples} samples of \
                 at most {max_tokens} tokens and {prompt_logprobs} prompt logprobs",
                response.sequences.len(),
                response.prompt_logprobs.len()
            ));
            return Err(status(&report));
        }
        Ok(Response::new(response))
    }

    async fn bind(&self, request: Request<BindRequest>) -> Result<Response<BindResponse>, Status> {
        use tracing::Instrument;
        let request = request.into_inner();
        self.addressed(&request.worker_id)?;
        if !self.bases.iter().any(|base| {
            base.name == request.base
                && base.revision == request.revision
                && base.roles().any(|role| role == worker::Role::Trainer)
        }) {
            return Err(Status::failed_precondition(
                "worker does not serve the requested base revision",
            ));
        }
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
        tokio::spawn(async move { training.bind(request).await }.instrument(span))
            .await
            .map_err(|error| Status::internal(error.to_string()))?
            .map(|at| Response::new(BindResponse { at: at.0 }))
            .map_err(|report| status(&report))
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
        tokio::spawn(async move { training.execute(request).await }.instrument(span))
            .await
            .map_err(|error| Status::internal(error.to_string()))?
            .map(Response::new)
            .map_err(|report| status(&report))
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
        tokio::spawn(async move { training.checkpoint(request).await }.instrument(span))
            .await
            .map_err(|error| Status::internal(error.to_string()))?
            .map(|()| Response::new(CheckpointResponse {}))
            .map_err(|report| status(&report))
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
        tokio::spawn(async move { training.release(request).await }.instrument(span))
            .await
            .map_err(|error| Status::internal(error.to_string()))?
            .map(|()| Response::new(ReleaseResponse {}))
            .map_err(|report| status(&report))
    }
}

/// The status a server sees for a failed call. The full report is logged
/// here, because the server only sees the status.
fn status(report: &Report<WorkerError>) -> Status {
    let error = report.current_context();
    match error {
        WorkerError::Invalid(message) => Status::invalid_argument(message.clone()),
        WorkerError::Superseded => Status::aborted(error.to_string()),
        WorkerError::Unbound => Status::failed_precondition(error.to_string()),
        WorkerError::Unavailable => {
            tracing::warn!(error = ?report, "worker call can be retried");
            Status::unavailable(error.to_string())
        }
        WorkerError::Failed => {
            tracing::error!(error = ?report, "worker call failed");
            Status::internal(error.to_string())
        }
    }
}
