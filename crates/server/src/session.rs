//! Tinker sessions, which every server reads from Postgres. Heartbeats stay
//! in memory and extend their sessions in batches, so only a heartbeat for a
//! session a server does not hold in memory costs a write of its own.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;
use std::time::{Duration, Instant};

use error_stack::{Report, ResultExt};
use metrl_meta::{
    NewSession, SessionInfo, SessionSearchPage, SessionSearchQuery, SessionState, Store,
};
use metrl_telemetry::metric;
use metrl_types::{FinishReason, OrgId, SessionId};
use parking_lot::Mutex;
use uuid::Uuid;

use crate::ServerError;
use crate::error::DATABASE;

/// Metadata persisted when creating a session.
#[derive(Clone, Debug, Default)]
pub struct NewSessionMeta {
    pub tags: Vec<String>,
    pub display_name: Option<String>,
    pub user_metadata: BTreeMap<String, String>,
    pub sdk_version: String,
}

/// How long a session lives after its last heartbeat.
const SESSION_TTL: Duration = Duration::from_secs(3600);

/// How often heartbeats extend their sessions. The SDK sends one every 10s.
const EXTEND_EVERY: Duration = Duration::from_secs(30);

/// How long a session stays in memory without a heartbeat here. Far longer
/// than [`EXTEND_EVERY`], so that behind a balancer that spreads a client's
/// heartbeats over many servers, each server still extends the session in
/// batches instead of with each heartbeat.
const FORGET_AFTER: Duration = Duration::from_secs(300);

/// How long after this server last extended a session it answers for the
/// session from memory, which then has more than 5 minutes left. Past that,
/// as when extensions keep failing, a heartbeat extends it in Postgres.
const ANSWER_FROM_MEMORY: Duration = Duration::from_mins(55);

/// Live sessions one org may hold.
const MAX_SESSIONS_PER_ORG: u32 = 1024;

#[derive(Clone)]
pub struct Sessions {
    store: Store,
    beats: Arc<Mutex<HashMap<SessionId, Beat>>>,
}

/// A live session this server answered a heartbeat for.
struct Beat {
    org: OrgId,
    /// The last heartbeat this server answered for it.
    seen: Instant,
    /// When this server last started an extension of it that succeeded.
    extended: Instant,
}

impl Sessions {
    pub fn new(store: Store) -> Self {
        Self {
            store,
            beats: Arc::default(),
        }
    }

    pub async fn create(
        &self, org: &OrgId, meta: &NewSessionMeta,
    ) -> Result<SessionId, Report<ServerError>> {
        let id = SessionId(Uuid::now_v7());
        let created = self
            .store
            .create_session(&NewSession {
                id,
                org,
                ttl: SESSION_TTL,
                max: MAX_SESSIONS_PER_ORG,
                tags: &meta.tags,
                display_name: meta.display_name.as_deref(),
                user_metadata: &meta.user_metadata,
                sdk_version: &meta.sdk_version,
            })
            .await
            .change_context(DATABASE)?;
        created.then_some(id).ok_or_else(|| {
            metrics::counter!(metric::ADMISSION_REJECTED_TOTAL, "kind" => "max_sessions")
                .increment(1);
            Report::new(ServerError::capacity(
                "the org holds its limit of live sessions",
            ))
        })
    }

    /// Fails unless the session is the org's and live, which it stays while
    /// heartbeats reach any server and until it finishes. One not in memory,
    /// or extended here too long ago, is extended in Postgres at once.
    pub async fn heartbeat(&self, org: &OrgId, id: SessionId) -> Result<(), Report<ServerError>> {
        let now = Instant::now();
        if let Some(beat) = self.beats.lock().get_mut(&id) {
            if beat.org != *org {
                return Err(Report::new(ServerError::not_found()));
            }
            if now.duration_since(beat.extended) < ANSWER_FROM_MEMORY {
                beat.seen = now;
                return Ok(());
            }
        }
        let state = self
            .store
            .extend_live_session(org, id, SESSION_TTL)
            .await
            .change_context(DATABASE)
            .attach(format!("session {}", id.0))?;
        let ended = match state {
            SessionState::Live => None,
            SessionState::Ended => Some(ServerError::session_ended()),
            SessionState::Unknown => Some(ServerError::not_found()),
        };
        if let Some(error) = ended {
            self.beats.lock().remove(&id);
            return Err(Report::new(error));
        }
        self.beats.lock().insert(
            id,
            Beat {
                org: org.clone(),
                seen: now,
                extended: now,
            },
        );
        Ok(())
    }

    /// Ends the org's session now, as an hour without heartbeats would; one
    /// that ended already stays so. Another server holding the session in
    /// memory answers for it as live until it forgets it, within
    /// [`FORGET_AFTER`], since sessions are not published.
    pub async fn finish(
        &self, org: &OrgId, id: SessionId, reason: Option<FinishReason>, detail: Option<&str>,
    ) -> Result<(), Report<ServerError>> {
        let found = self
            .store
            .finish_session(org, id, reason, detail)
            .await
            .change_context(DATABASE)
            .attach(format!("session {}", id.0))?;
        if !found {
            return Err(Report::new(ServerError::not_found()));
        }
        self.beats.lock().remove(&id);
        Ok(())
    }

    pub async fn list(
        &self, org: &OrgId, limit: u32, offset: u64,
    ) -> Result<Vec<SessionId>, Report<ServerError>> {
        self.store
            .list_sessions(org, limit, offset)
            .await
            .change_context(DATABASE)
            .attach(format!("org {}", org.0))
    }

    pub async fn get(
        &self, org: &OrgId, id: SessionId,
    ) -> Result<SessionInfo, Report<ServerError>> {
        self.store
            .session_info(org, id)
            .await
            .change_context(DATABASE)
            .attach(format!("session {}", id.0))?
            .ok_or_else(|| Report::new(ServerError::not_found()))
    }

    pub async fn search(
        &self, org: &OrgId, query: &SessionSearchQuery,
    ) -> Result<SessionSearchPage, Report<ServerError>> {
        self.store
            .search_sessions(org, query)
            .await
            .change_context(DATABASE)
            .attach(format!("org {}", org.0))
    }

    /// Extends the sessions heartbeated here since this server last extended
    /// them, every [`EXTEND_EVERY`]. Never returns.
    pub async fn keep_alive(self) {
        loop {
            tokio::time::sleep(EXTEND_EVERY).await;
            // Before the statement, so a session's expiry is never later than
            // this server takes it to be.
            let started = Instant::now();
            let pending: HashMap<SessionId, OrgId> = {
                let mut beats = self.beats.lock();
                beats.retain(|_, beat| started.duration_since(beat.seen) < FORGET_AFTER);
                beats
                    .iter()
                    .filter(|(_, beat)| beat.seen > beat.extended)
                    .map(|(id, beat)| (*id, beat.org.clone()))
                    .collect()
            };
            if pending.is_empty() {
                continue;
            }
            match self.store.extend_sessions(&pending, SESSION_TTL).await {
                Ok(extended) => {
                    let extended: HashSet<SessionId> = extended.into_iter().collect();
                    let mut beats = self.beats.lock();
                    for id in pending.keys() {
                        if !extended.contains(id) {
                            // Expired, so its next heartbeat fails.
                            beats.remove(id);
                        } else if let Some(beat) = beats.get_mut(id) {
                            beat.extended = beat.extended.max(started);
                        }
                    }
                    drop(beats);
                }
                // Tried again next round; once [`ANSWER_FROM_MEMORY`] passes,
                // heartbeats extend their sessions themselves.
                Err(report) => tracing::warn!(error = ?report, "cannot extend sessions"),
            }
        }
    }
}
