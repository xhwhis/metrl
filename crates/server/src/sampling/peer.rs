//! Peer gRPC client for cross-server sample reads, cancellation, and
//! `retrieve_futures` home coordination.

use std::collections::hash_map::Entry;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::Duration;

use error_stack::Report;
use metrl_meta::{Server, View};
use metrl_proto::peer::peer_service_client::PeerServiceClient;
use metrl_proto::peer::{
    self, CancelSampleRequest, DropSamplesRequest, GetSampleResultRequest,
    ListTargetSamplesRequest, NotifySampleRequest, RetrieveFuturesRequest,
    get_sample_result_response, notify_sample_request, target_sample,
};
use metrl_telemetry::trace::Propagate;
use metrl_types::{ErrorCategory, OrgId, RequestId};
use parking_lot::Mutex;
use tonic::Status;
use tonic::transport::{Channel, Endpoint};
use uuid::Uuid;

use super::futures::{
    CompletionState, DropScope, FutureCompletion, FuturesBatch, ListScope, SampleEvent,
};
use super::held::{FuturesTarget, SampleResult, TargetSample, TargetSampleState};
use crate::ServerError;

/// The longest wait one peer call holds the holder or home server for.
pub(super) const MAX_WAIT: Duration = Duration::from_secs(25);

/// Short timeout for fire-and-forget peer coordination RPCs (`NotifySample`,
/// `ListTargetSamples`, `DropSamples`, `CancelSample`).
const COORD_TIMEOUT: Duration = Duration::from_secs(3);

/// Result of a `ListTargetSamples` probe on a peer.
pub(super) enum ListedTarget {
    /// Server answered with matching tag (or no tag check requested).
    Live(Vec<TargetSample>),
    /// Another process now listens at the peer's address.
    WrongTag,
}

/// Live servers deduplicated by `peer_addr`, keeping the newest live process
/// listening at each address, plus the tags of dead or superseded rows.
pub(super) struct ActivePeers {
    pub(super) live: Vec<Server>,
    pub(super) dead_tags: HashSet<u32>,
}

impl ActivePeers {
    /// Whether `holder` is dead or superseded by a newer server at the same
    /// `peer_addr`.
    pub(super) fn is_dead(&self, holder: &Server) -> bool {
        !holder.alive()
            || self.dead_tags.contains(&holder.tag)
            || self
                .live
                .iter()
                .any(|live| live.peer_addr == holder.peer_addr && live.id != holder.id)
    }
}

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

    /// Deduplicates alive servers by `peer_addr` so a replacement server that
    /// binds the same address never shares rankings with its dead predecessor
    /// before the predecessor's lease lapses.
    pub(super) fn active(&self) -> ActivePeers {
        let mut by_addr: HashMap<String, Server> = HashMap::new();
        let mut dead_tags = HashSet::new();
        for server in self.view.servers() {
            if !server.alive() {
                dead_tags.insert(server.tag);
                continue;
            }
            match by_addr.entry(server.peer_addr.clone()) {
                Entry::Vacant(slot) => {
                    slot.insert(server);
                }
                Entry::Occupied(mut slot) => {
                    if (server.alive_until(), server.id.0)
                        > (slot.get().alive_until(), slot.get().id.0)
                    {
                        dead_tags.insert(slot.get().tag);
                        slot.insert(server);
                    } else {
                        dead_tags.insert(server.tag);
                    }
                }
            }
        }
        ActivePeers {
            live: by_addr.into_values().collect(),
            dead_tags,
        }
    }

    /// Ranks live servers by rendezvous hash for `target`, descending. Every
    /// server with the same view agrees on the order without coordinating.
    /// Keep the hash input order in sync with `_rank_server_indices` in
    /// `tests/test_sampling_futures.py`.
    pub(super) fn rank(&self, target: &FuturesTarget) -> Vec<Server> {
        use sha2::Digest;
        let mut servers = self.active().live;
        servers.sort_by(|a, b| {
            let key = |server: &Server| -> [u8; 32] {
                sha2::Sha256::new()
                    .chain_update(target.org.0.as_bytes())
                    .chain_update(target.sampler.0.as_bytes())
                    .chain_update(target.clone_id.to_be_bytes())
                    .chain_update(server.id.0.as_bytes())
                    .finalize()
                    .into()
            };
            key(b).cmp(&key(a))
        });
        servers
    }

    /// The sample `holder` holds, once it finishes or `wait` passes there.
    pub(super) async fn sample_result(
        &self, holder: &Server, org: &OrgId, id: RequestId, wait: Duration,
        allow_metadata_only: bool,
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
            allow_metadata_only,
        };
        let channel = self.channel(&holder.peer_addr)?;
        let mut call = tonic::Request::new(request);
        call.set_timeout(wait + Duration::from_secs(5));
        let attach = || format!("sample {} on server {}", id.0, holder.id.0);
        let response = match peer_client(channel).get_sample_result(call).await {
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
                Ok(SampleResult::Complete(Box::new(sample)))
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
            Some(get_sample_result_response::Result::Metadata(meta)) => {
                Ok(SampleResult::CompleteMetadata {
                    payload_size: meta.payload_size,
                })
            }
            None => {
                Err(
                    Report::new(ServerError::internal("peer answered without a result"))
                        .attach(attach()),
                )
            }
        }
    }

    /// Cancels a sample held by `holder`. Returns `Ok(())` when cancelled,
    /// already finished, or gone; `NotFound` for an unknown/cross-org live
    /// sample.
    pub(super) async fn cancel_sample(
        &self, holder: &Server, org: &OrgId, id: RequestId,
    ) -> Result<(), Report<ServerError>> {
        if !holder.alive() {
            return Ok(());
        }
        let channel = self.channel(&holder.peer_addr)?;
        let mut call = tonic::Request::new(CancelSampleRequest {
            org_id: org.0.clone(),
            request_id: id.0.to_string(),
        });
        call.set_timeout(COORD_TIMEOUT);
        let attach = || format!("cancel sample {} on server {}", id.0, holder.id.0);
        match peer_client(channel).cancel_sample(call).await {
            Ok(_) => Ok(()),
            Err(status) if status.code() == tonic::Code::NotFound => {
                Err(Report::new(ServerError::not_found()).attach(attach()))
            }
            Err(status) if refused(&status) => Ok(()),
            Err(status) => {
                Err(
                    Report::new(ServerError::unavailable("peer server unavailable"))
                        .attach(status.to_string())
                        .attach(attach()),
                )
            }
        }
    }

    /// Delivers a sample lifecycle notification to `peer`. Returns `Gone` when
    /// `peer`'s address refuses connections so callers can fall over to the
    /// next ranked server immediately.
    pub(super) async fn notify_sample(
        &self, peer: &Server, target: &FuturesTarget, id: RequestId, holder_tag: u32,
        event: SampleEvent,
    ) -> Result<(), Report<ServerError>> {
        fail::fail_point!("notify_sample_drop", |_| {
            Err(Report::new(ServerError::unavailable(
                "injected notify_sample drop",
            )))
        });
        let channel = self.channel(&peer.peer_addr)?;
        let event = match event {
            SampleEvent::Started => notify_sample_request::Event::Started(peer::SampleStarted {}),
            SampleEvent::Finished { payload_size } => {
                notify_sample_request::Event::Finished(peer::SampleFinished { payload_size })
            }
            SampleEvent::Failed => notify_sample_request::Event::Failed(peer::SampleFailed {}),
        };
        let mut call = tonic::Request::new(NotifySampleRequest {
            target: Some(proto_target(target)),
            request_id: id.0.to_string(),
            holder_tag,
            event: Some(event),
            expected_tag: Some(peer.tag),
        });
        call.set_timeout(COORD_TIMEOUT);
        match peer_client(channel).notify_sample(call).await {
            Ok(response) if response.get_ref().wrong_tag => Err(Report::new(ServerError::gone())),
            Ok(_) => Ok(()),
            Err(status) if refused(&status) => Err(Report::new(ServerError::gone())),
            Err(status) => {
                Err(Report::new(ServerError::unavailable("peer notify failed"))
                    .attach(status.to_string()))
            }
        }
    }

    /// Forwards a `retrieve_futures` poll to `home`. Returns `Gone` on
    /// connection refused so the caller can fail over to the next ranked home.
    pub(super) async fn retrieve_futures(
        &self, home: &Server, target: &FuturesTarget, prev_cursor: u64, wait: Duration,
        retrieved: &[RequestId],
    ) -> Result<FuturesBatch, Report<ServerError>> {
        use error_stack::ResultExt;
        let wait = wait.min(MAX_WAIT);
        let channel = self.channel(&home.peer_addr)?;
        let mut call = tonic::Request::new(RetrieveFuturesRequest {
            target: Some(proto_target(target)),
            prev_cursor,
            wait_ms: wait.as_millis() as u32,
            retrieved_request_ids: retrieved.iter().map(|id| id.0.to_string()).collect(),
        });
        call.set_timeout(wait + Duration::from_secs(5));
        let response = match peer_client(channel).retrieve_futures(call).await {
            Ok(response) => response.into_inner(),
            Err(status) if refused(&status) => return Err(Report::new(ServerError::gone())),
            Err(status) => {
                return Err(
                    Report::new(ServerError::unavailable("peer retrieve_futures failed"))
                        .attach(status.to_string()),
                );
            }
        };
        let completions = response
            .completions
            .into_iter()
            .map(|item| {
                let id = Uuid::parse_str(&item.request_id)
                    .map(RequestId)
                    .change_context_lazy(|| ServerError::internal("peer returned invalid uuid"))?;
                let state = if item.finished {
                    let payload_size = item.payload_size.ok_or_else(|| {
                        Report::new(ServerError::internal(
                            "peer returned finished completion without payload_size",
                        ))
                    })?;
                    CompletionState::Finished { payload_size }
                } else {
                    CompletionState::Failed
                };
                Ok(FutureCompletion { id, state })
            })
            .collect::<Result<Vec<_>, Report<ServerError>>>()?;
        Ok(FuturesBatch {
            completions,
            cursor: response.cursor,
        })
    }

    /// Queries `peer` for its live/backup samples of `target`, optionally
    /// verifying that `peer` still holds `expected_tag`.
    pub(super) async fn list_target_samples(
        &self, peer: &Server, target: &FuturesTarget, expected_tag: Option<u32>, scope: ListScope,
    ) -> Result<ListedTarget, Report<ServerError>> {
        let channel = self.channel(&peer.peer_addr)?;
        let mut call = tonic::Request::new(ListTargetSamplesRequest {
            target: Some(proto_target(target)),
            expected_tag,
            include_backups: matches!(scope, ListScope::HeldAndBackups),
        });
        call.set_timeout(COORD_TIMEOUT);
        let response = match peer_client(channel).list_target_samples(call).await {
            Ok(response) => response.into_inner(),
            Err(status) if refused(&status) => return Err(Report::new(ServerError::gone())),
            Err(status) => {
                return Err(Report::new(ServerError::unavailable(
                    "peer list_target_samples failed",
                ))
                .attach(status.to_string()));
            }
        };
        if response.wrong_tag {
            return Ok(ListedTarget::WrongTag);
        }
        let samples = response
            .samples
            .into_iter()
            .filter_map(|sample| {
                let id = Uuid::parse_str(&sample.request_id).ok().map(RequestId)?;
                let state = match sample.state? {
                    target_sample::State::Pending(_) => TargetSampleState::Pending,
                    target_sample::State::Finished(finished) => {
                        TargetSampleState::Finished {
                            payload_size: finished.payload_size,
                        }
                    }
                    target_sample::State::Failed(_) => TargetSampleState::Failed,
                };
                Some(TargetSample {
                    id,
                    holder_tag: sample.holder_tag,
                    state,
                })
            })
            .collect();
        Ok(ListedTarget::Live(samples))
    }

    /// Asks `peer` to drop retrieved sample payloads and backup entries.
    /// Returns `Gone` when `peer` refuses connections so backup callers can
    /// fall over to the next ranked peer.
    pub(super) async fn drop_samples(
        &self, peer: &Server, target: &FuturesTarget, ids: &[RequestId], scope: DropScope,
    ) -> Result<(), Report<ServerError>> {
        if ids.is_empty() {
            return Ok(());
        }
        let channel = self.channel(&peer.peer_addr)?;
        let mut call = tonic::Request::new(DropSamplesRequest {
            target: Some(proto_target(target)),
            request_ids: ids.iter().map(|id| id.0.to_string()).collect(),
            clear_events: matches!(scope, DropScope::Acked),
        });
        call.set_timeout(COORD_TIMEOUT);
        match peer_client(channel).drop_samples(call).await {
            Ok(_) => Ok(()),
            Err(status) if refused(&status) => Err(Report::new(ServerError::gone())),
            Err(status) => {
                tracing::debug!(%status, server_id = %peer.id.0, "peer DropSamples failed");
                Ok(())
            }
        }
    }

    fn channel(&self, addr: &str) -> Result<Channel, Report<ServerError>> {
        use error_stack::ResultExt;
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

fn peer_client(
    channel: Channel,
) -> PeerServiceClient<tonic::service::interceptor::InterceptedService<Channel, Propagate>> {
    PeerServiceClient::with_interceptor(channel, Propagate)
        .max_decoding_message_size(metrl_proto::MAX_MESSAGE_BYTES)
        .max_encoding_message_size(metrl_proto::MAX_MESSAGE_BYTES)
}

fn proto_target(target: &FuturesTarget) -> peer::FuturesTarget {
    peer::FuturesTarget {
        org_id: target.org.0.clone(),
        sampling_session_id: target.sampler.0.to_string(),
        cloned_sampler_id: target.clone_id,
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
