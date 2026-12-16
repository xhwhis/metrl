//! Peer gRPC server handling cross-server sample reads, cancellations, and
//! `retrieve_futures` coordination.

use std::time::Duration;

use error_stack::Report;
use metrl_error::ErrorKind;
use metrl_proto::peer::peer_service_server::{PeerService, PeerServiceServer};
use metrl_proto::peer::{
    self, CancelSampleRequest, CancelSampleResponse, DropSamplesRequest, DropSamplesResponse,
    GetSampleResultRequest, GetSampleResultResponse, ListTargetSamplesRequest,
    ListTargetSamplesResponse, NotifySampleRequest, NotifySampleResponse, RetrieveFuturesRequest,
    RetrieveFuturesResponse, get_sample_result_response, notify_sample_request, target_sample,
};
use metrl_types::{ErrorCategory, OrgId, RequestId, SamplerId};
use tokio_util::sync::CancellationToken;
use tonic::{Request, Response, Status};
use uuid::Uuid;

use super::futures::{CompletionState, DropScope, ListScope, SampleEvent};
use super::held::{FuturesTarget, SampleResult, TargetSampleState};
use super::peer::MAX_WAIT;
use super::service::Sampling;
use crate::ServerError;

/// Answers other servers for the samples `sampling` holds and coordinates
/// `retrieve_futures`, ending waits once `shutdown` starts so the gRPC drain
/// does not wait on them.
pub fn peer_service(sampling: Sampling, shutdown: CancellationToken) -> PeerServiceServer<Service> {
    PeerServiceServer::new(Service { sampling, shutdown })
        .max_decoding_message_size(metrl_proto::MAX_MESSAGE_BYTES)
        .max_encoding_message_size(metrl_proto::MAX_MESSAGE_BYTES)
}

pub struct Service {
    sampling: Sampling,
    shutdown: CancellationToken,
}

#[tonic::async_trait]
impl PeerService for Service {
    async fn get_sample_result(
        &self, request: Request<GetSampleResultRequest>,
    ) -> Result<Response<GetSampleResultResponse>, Status> {
        let request = request.into_inner();
        let id = parse_request_id(&request.request_id)?;
        let wait = Duration::from_millis(u64::from(request.wait_ms)).min(MAX_WAIT);
        let org = OrgId(request.org_id);
        let allow_metadata_only = request.allow_metadata_only;
        let result = tokio::select! {
            // A sample that has finished is still read during shutdown.
            biased;
            result = self.sampling.local_sample(&org, id, wait, allow_metadata_only) => result,
            // Its samples end with this process.
            () = self.shutdown.cancelled() => Err(Report::new(ServerError::gone())),
        };
        let result = match result {
            Ok(SampleResult::Pending) => {
                get_sample_result_response::Result::Pending(peer::Pending {})
            }
            Ok(SampleResult::CompleteMetadata { payload_size }) => {
                get_sample_result_response::Result::Metadata(peer::CompleteMetadata {
                    payload_size,
                })
            }
            Ok(SampleResult::Complete(sample)) => {
                get_sample_result_response::Result::Complete(*sample)
            }
            Ok(SampleResult::Failed { category, message }) => {
                get_sample_result_response::Result::Failed(peer::Failed {
                    user_error: category == ErrorCategory::User,
                    message,
                })
            }
            Err(report) if report.current_context().kind == ErrorKind::Gone => {
                get_sample_result_response::Result::Gone(peer::Gone {})
            }
            Err(report) => {
                return Err(Status::not_found(report.current_context().to_string()));
            }
        };
        Ok(Response::new(GetSampleResultResponse {
            result: Some(result),
        }))
    }

    async fn cancel_sample(
        &self, request: Request<CancelSampleRequest>,
    ) -> Result<Response<CancelSampleResponse>, Status> {
        let request = request.into_inner();
        let id = parse_request_id(&request.request_id)?;
        let org = OrgId(request.org_id);
        self.sampling
            .local_cancel(&org, id)
            .await
            .map_err(|report| Status::not_found(report.current_context().to_string()))?;
        Ok(Response::new(CancelSampleResponse {}))
    }

    async fn notify_sample(
        &self, request: Request<NotifySampleRequest>,
    ) -> Result<Response<NotifySampleResponse>, Status> {
        let request = request.into_inner();
        let target = parse_target(request.target)?;
        let id = parse_request_id(&request.request_id)?;
        let event = match request.event {
            Some(notify_sample_request::Event::Started(_)) => SampleEvent::Started,
            Some(notify_sample_request::Event::Finished(finished)) => {
                SampleEvent::Finished {
                    payload_size: finished.payload_size,
                }
            }
            Some(notify_sample_request::Event::Failed(_)) => SampleEvent::Failed,
            None => return Err(Status::invalid_argument("missing sample event")),
        };
        let accepted = self.sampling.local_notify(
            &target,
            id,
            request.holder_tag,
            request.expected_tag,
            event,
        );
        Ok(Response::new(NotifySampleResponse {
            wrong_tag: !accepted,
        }))
    }

    async fn retrieve_futures(
        &self, request: Request<RetrieveFuturesRequest>,
    ) -> Result<Response<RetrieveFuturesResponse>, Status> {
        let request = request.into_inner();
        let target = parse_target(request.target)?;
        let wait = Duration::from_millis(u64::from(request.wait_ms)).min(MAX_WAIT);
        let retrieved = request
            .retrieved_request_ids
            .iter()
            .map(|id| parse_request_id(id))
            .collect::<Result<Vec<_>, _>>()?;
        let batch = self
            .sampling
            .local_retrieve_futures(
                &target,
                request.prev_cursor,
                wait,
                &retrieved,
                &self.shutdown,
            )
            .await;
        let completions = batch
            .completions
            .into_iter()
            .map(|item| {
                let request_id = item.id.0.to_string();
                match item.state {
                    CompletionState::Finished { payload_size } => {
                        peer::FutureCompletion {
                            request_id,
                            finished: true,
                            payload_size: Some(payload_size),
                        }
                    }
                    CompletionState::Failed => {
                        peer::FutureCompletion {
                            request_id,
                            finished: false,
                            payload_size: None,
                        }
                    }
                }
            })
            .collect();
        Ok(Response::new(RetrieveFuturesResponse {
            completions,
            cursor: batch.cursor,
        }))
    }

    async fn list_target_samples(
        &self, request: Request<ListTargetSamplesRequest>,
    ) -> Result<Response<ListTargetSamplesResponse>, Status> {
        let request = request.into_inner();
        let target = parse_target(request.target)?;
        let scope = if request.include_backups {
            ListScope::HeldAndBackups
        } else {
            ListScope::HeldOnly
        };
        let Some(samples) = self
            .sampling
            .local_list_target(&target, request.expected_tag, scope)
        else {
            return Ok(Response::new(ListTargetSamplesResponse {
                wrong_tag: true,
                samples: Vec::new(),
            }));
        };
        let samples = samples
            .into_iter()
            .map(|sample| {
                let state = match sample.state {
                    TargetSampleState::Pending => target_sample::State::Pending(peer::Pending {}),
                    TargetSampleState::Finished { payload_size } => {
                        target_sample::State::Finished(peer::SampleFinished { payload_size })
                    }
                    TargetSampleState::Failed => {
                        target_sample::State::Failed(peer::SampleFailed {})
                    }
                };
                peer::TargetSample {
                    request_id: sample.id.0.to_string(),
                    holder_tag: sample.holder_tag,
                    state: Some(state),
                }
            })
            .collect();
        Ok(Response::new(ListTargetSamplesResponse {
            wrong_tag: false,
            samples,
        }))
    }

    async fn drop_samples(
        &self, request: Request<DropSamplesRequest>,
    ) -> Result<Response<DropSamplesResponse>, Status> {
        let request = request.into_inner();
        let target = parse_target(request.target)?;
        let ids = request
            .request_ids
            .iter()
            .map(|id| parse_request_id(id))
            .collect::<Result<Vec<_>, _>>()?;
        let scope = if request.clear_events {
            DropScope::Acked
        } else {
            DropScope::InFlightOnly
        };
        self.sampling.local_drop_samples(&target, &ids, scope);
        Ok(Response::new(DropSamplesResponse {}))
    }
}

fn parse_request_id(raw: &str) -> Result<RequestId, Status> {
    Uuid::parse_str(raw)
        .map(RequestId)
        .map_err(|error| Status::invalid_argument(format!("request_id is not a UUID: {error}")))
}

fn parse_target(target: Option<peer::FuturesTarget>) -> Result<FuturesTarget, Status> {
    let target = target.ok_or_else(|| Status::invalid_argument("missing futures target"))?;
    let sampler = Uuid::parse_str(&target.sampling_session_id)
        .map(SamplerId)
        .map_err(|error| {
            Status::invalid_argument(format!("sampling_session_id is not a UUID: {error}"))
        })?;
    Ok(FuturesTarget {
        org: OrgId(target.org_id),
        sampler,
        clone_id: target.cloned_sampler_id,
    })
}
