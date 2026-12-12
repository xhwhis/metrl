//! Peer gRPC client and server for reading held sample results from the server
//! that accepted them.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

use error_stack::{Report, ResultExt};
use metrl_error::ErrorKind;
use metrl_meta::{Server, View};
use metrl_proto::peer::peer_service_client::PeerServiceClient;
use metrl_proto::peer::peer_service_server::{PeerService, PeerServiceServer};
use metrl_proto::peer::{
    self, GetSampleResultRequest, GetSampleResultResponse, get_sample_result_response,
};
use metrl_telemetry::trace::Propagate;
use metrl_types::{ErrorCategory, OrgId, RequestId};
use parking_lot::Mutex;
use tokio_util::sync::CancellationToken;
use tonic::transport::{Channel, Endpoint};
use tonic::{Request, Response, Status};
use uuid::Uuid;

use super::held::{Held, SampleResult};
use crate::ServerError;

/// The longest wait one peer call holds the holder for.
const MAX_WAIT: Duration = Duration::from_secs(25);

/// Clients to other servers' peer services, one channel per address.
#[derive(Clone)]
pub(super) struct Peers {
    /// Names the servers whose channels stay open.
    view: View,
    channels: Arc<Mutex<HashMap<String, Channel>>>,
}

impl Peers {
    pub(super) fn new(view: View) -> Self {
        Self {
            view,
            channels: Arc::default(),
        }
    }

    /// The sample `holder` holds, once it finishes or `wait` passes there.
    pub(super) async fn sample_result(
        &self, holder: &Server, org: &OrgId, id: RequestId, wait: Duration,
    ) -> Result<SampleResult, Report<ServerError>> {
        // A holder that missed its renewals has stopped or is about to be
        // replaced; its samples are lost either way.
        if !holder.alive() {
            return Err(Report::new(ServerError::gone()));
        }
        let wait = wait.min(MAX_WAIT);
        let request = GetSampleResultRequest {
            org_id: org.0.clone(),
            request_id: id.0.to_string(),
            wait_ms: wait.as_millis() as u32,
        };
        let channel = self.channel(&holder.peer_addr)?;
        let mut call = Request::new(request);
        call.set_timeout(wait + Duration::from_secs(5));
        let attach = || format!("sample {} on server {}", id.0, holder.id.0);
        let response = match PeerServiceClient::with_interceptor(channel, Propagate)
            .get_sample_result(call)
            .await
        {
            Ok(response) => response.into_inner(),
            Err(status) if status.code() == tonic::Code::NotFound => {
                return Err(Report::new(ServerError::not_found()).attach(attach()));
            }
            // A server listens from before it records its row until it stops,
            // so a holder whose address refuses is gone while its row lives on.
            Err(status) if refused(&status) => {
                return Err(Report::new(ServerError::gone())
                    .attach(status.to_string())
                    .attach(attach()));
            }
            // Asked again while its row still says it is alive, the holder
            // answers or its row lapses, and then the sample is gone.
            Err(status) => {
                return Err(
                    Report::new(ServerError::unavailable("peer server unavailable"))
                        .attach(status.to_string())
                        .attach(attach()),
                );
            }
        };
        match response.result {
            Some(get_sample_result_response::Result::Pending(_)) => Ok(SampleResult::Pending),
            Some(get_sample_result_response::Result::Complete(sample)) => {
                Ok(SampleResult::Complete(sample))
            }
            Some(get_sample_result_response::Result::Failed(failed)) => {
                Ok(SampleResult::Failed {
                    category: if failed.user_error {
                        ErrorCategory::User
                    } else {
                        ErrorCategory::Server
                    },
                    message: failed.message,
                })
            }
            Some(get_sample_result_response::Result::Gone(_)) => {
                Err(Report::new(ServerError::gone()))
            }
            None => {
                Err(
                    Report::new(ServerError::internal("peer answered without a result"))
                        .attach(attach()),
                )
            }
        }
    }

    fn channel(&self, addr: &str) -> Result<Channel, Report<ServerError>> {
        let mut channels = self.channels.lock();
        if let Some(channel) = channels.get(addr) {
            return Ok(channel.clone());
        }
        let channel = Endpoint::from_shared(format!("http://{addr}"))
            .change_context_lazy(|| ServerError::internal("a peer address is not host:port"))
            .attach_with(|| format!("peer address {addr}"))?
            .connect_timeout(Duration::from_secs(3))
            .connect_lazy();
        // A new address comes with a new server, so the channels of servers
        // that left go then.
        let known: Vec<String> = self
            .view
            .servers()
            .into_iter()
            .map(|server| server.peer_addr)
            .collect();
        channels.retain(|addr, _| known.contains(addr));
        channels.insert(addr.to_owned(), channel.clone());
        drop(channels);
        Ok(channel)
    }
}

/// Whether the call failed because nothing listens at the address.
fn refused(status: &Status) -> bool {
    use std::error::Error;
    std::iter::successors(status.source(), |&error| error.source()).any(|error| {
        error
            .downcast_ref::<std::io::Error>()
            .is_some_and(|error| error.kind() == std::io::ErrorKind::ConnectionRefused)
    })
}

/// Answers other servers for the samples this one holds, and ends their
/// waits once `shutdown` starts, so the gRPC drain does not wait on them.
pub(super) fn service(held: Held, shutdown: CancellationToken) -> PeerServiceServer<Service> {
    PeerServiceServer::new(Service { held, shutdown })
}

pub struct Service {
    held: Held,
    shutdown: CancellationToken,
}

#[tonic::async_trait]
impl PeerService for Service {
    async fn get_sample_result(
        &self, request: Request<GetSampleResultRequest>,
    ) -> Result<Response<GetSampleResultResponse>, Status> {
        let request = request.into_inner();
        let id = Uuid::parse_str(&request.request_id)
            .map(RequestId)
            .map_err(|error| {
                Status::invalid_argument(format!("request_id is not a UUID: {error}"))
            })?;
        let wait = Duration::from_millis(u64::from(request.wait_ms)).min(MAX_WAIT);
        let org = OrgId(request.org_id);
        let result = tokio::select! {
            // A sample that has finished is still read during shutdown.
            biased;
            result = self.held.local(&org, id, wait) => result,
            // Its samples end with this process.
            () = self.shutdown.cancelled() => Err(Report::new(ServerError::gone())),
        };
        let result = match result {
            Ok(SampleResult::Pending) => {
                get_sample_result_response::Result::Pending(peer::Pending {})
            }
            Ok(SampleResult::Complete(sample)) => {
                get_sample_result_response::Result::Complete(sample)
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
}
