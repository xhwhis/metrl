//! Servers fetch samples from the server that holds them, and record
//! themselves in `servers` so the others know where to ask.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, SystemTime};

use error_stack::{Report, ResultExt};
use metrl_meta::{Server, Store, View};
use metrl_proto::peer::peer_service_client::PeerServiceClient;
use metrl_proto::peer::peer_service_server::{PeerService, PeerServiceServer};
use metrl_proto::peer::{
    self, GetSampleResultRequest, GetSampleResultResponse, get_sample_result_response,
};
use metrl_telemetry::trace::Propagate;
use metrl_types::{ErrorCategory, OrgId, RequestId, ServerId};
use parking_lot::Mutex;
use tokio_util::sync::CancellationToken;
use tonic::transport::{Channel, Endpoint};
use tonic::{Request, Response, Status};
use uuid::Uuid;

use crate::error::DATABASE;
use crate::{SampleResult, Sampling, ServerError};

/// How long a server's row says it is alive after each renewal.
const ALIVE_TTL: Duration = Duration::from_secs(30);

/// Between renewals. Every view applies each one, so they stay rare.
const RENEW_EVERY: Duration = Duration::from_secs(10);

/// The longest wait one peer call holds the holder for.
const MAX_WAIT: Duration = Duration::from_secs(25);

/// Clients to other servers' peer services, one channel per address.
#[derive(Clone)]
pub(crate) struct Peers {
    /// Names the servers whose channels stay open.
    view: View,
    channels: Arc<Mutex<HashMap<String, Channel>>>,
}

impl Peers {
    pub(crate) fn new(view: View) -> Self {
        Self {
            view,
            channels: Arc::default(),
        }
    }

    /// The sample `holder` holds, once it finishes or `wait` passes there.
    pub(crate) async fn sample_result(
        &self, holder: &Server, org: &OrgId, id: RequestId, wait: Duration,
    ) -> Result<SampleResult, Report<ServerError>> {
        // A holder that missed its renewals has stopped or is about to be
        // replaced; its samples are lost either way.
        if holder.alive_until <= SystemTime::now() {
            return Err(Report::new(ServerError::Gone));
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
                return Err(Report::new(ServerError::NotFound).attach(attach()));
            }
            // A server listens from before it records its row until it stops,
            // so a holder whose address refuses is gone while its row lives on.
            Err(status) if refused(&status) => {
                return Err(Report::new(ServerError::Gone)
                    .attach(status.to_string())
                    .attach(attach()));
            }
            // Asked again while its row still says it is alive, the holder
            // answers or its row lapses, and then the sample is gone.
            Err(status) => {
                return Err(
                    Report::new(ServerError::Unavailable("peer server unavailable"))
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
                Err(Report::new(ServerError::Gone))
            }
            None => {
                Err(
                    Report::new(ServerError::Internal("peer answered without a result"))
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
            .change_context(ServerError::Internal("a peer address is not host:port"))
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
pub fn peer_service(sampling: Sampling, shutdown: CancellationToken) -> PeerServiceServer<Service> {
    PeerServiceServer::new(Service { sampling, shutdown })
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
            result = self.sampling.local(&org, id, wait) => result,
            // Its samples end with this process.
            () = self.shutdown.cancelled() => Err(Report::new(ServerError::Gone)),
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
            Err(report) if matches!(report.current_context(), ServerError::Gone) => {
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

/// Records this server in `servers` under a tag no other row holds, with
/// its peer address, and returns the tag.
pub async fn join(
    store: &Store, server: ServerId, peer_addr: &str,
) -> Result<u32, Report<ServerError>> {
    // Rows outlive their servers only until a sweep, so a few draws find a
    // free tag among 2^32.
    for _ in 0..8 {
        let tag = random_tag()?;
        let inserted = store
            .insert_server(server, tag, peer_addr, ALIVE_TTL)
            .await
            .change_context(DATABASE)
            .attach_with(|| format!("server {}", server.0))?;
        if inserted {
            return Ok(tag);
        }
    }
    Err(Report::new(ServerError::Internal(
        "no free server tag after 8 draws",
    )))
}

fn random_tag() -> Result<u32, Report<ServerError>> {
    let mut bytes = [0_u8; 4];
    getrandom::fill(&mut bytes).map_err(|error| {
        Report::new(ServerError::Internal("cannot draw a server tag")).attach(error.to_string())
    })?;
    Ok(u32::from_be_bytes(bytes))
}

/// Keeps this server's row alive until `shutdown`, then deletes it, so other
/// servers answer 410 for its samples at once instead of after its row
/// lapses. A row a sweep took for a dead server's is recorded again.
pub async fn stay(
    store: Store, server: ServerId, tag: u32, peer_addr: String, shutdown: CancellationToken,
) {
    loop {
        tokio::select! {
            () = shutdown.cancelled() => break,
            () = tokio::time::sleep(RENEW_EVERY) => {}
        }
        let renewed = match store.extend_server(server, ALIVE_TTL).await {
            Ok(true) => Ok(()),
            Ok(false) => {
                // Another server cannot hold the tag while this process does,
                // unless it drew it in the gap; then this one's samples would
                // be asked of it, so the insert reports that.
                store
                    .insert_server(server, tag, &peer_addr, ALIVE_TTL)
                    .await
                    .map(|inserted| {
                        if !inserted {
                            tracing::error!(tag, "another server took this server's tag");
                        }
                    })
            }
            Err(report) => Err(report),
        };
        if let Err(report) = renewed {
            tracing::warn!(error = ?report, "cannot renew this server's row");
        }
    }
    if let Err(report) = store.delete_server(server).await {
        tracing::warn!(error = ?report, "cannot delete this server's row");
    }
}
