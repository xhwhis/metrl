//! Tinker sessions and the sampling sessions created on them. Neither is
//! published: every server reads them from Postgres.

use std::collections::{BTreeMap, HashMap};
use std::time::{Duration, SystemTime};

use error_stack::{Report, ResultExt};
use metrl_types::{FinishReason, ModelId, OrgId, RequestId, SamplerId, SessionId};
use tokio_postgres::types::Json;

use crate::view::{self, Columns};
use crate::{MetaError, Store, store};

/// Parameters to create a session.
pub struct NewSession<'a> {
    pub id: SessionId,
    pub org: &'a OrgId,
    pub ttl: Duration,
    pub max: u32,
    pub tags: &'a [String],
    pub display_name: Option<&'a str>,
    pub user_metadata: &'a BTreeMap<String, String>,
    pub sdk_version: &'a str,
}

/// Status of a session as `POST /sessions/search` reports it.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum SessionStatus {
    Active,
    ClientFinished {
        reason: FinishReason,
        detail: Option<String>,
    },
}

/// Details returned by `GET /sessions/{session_id}`.
#[derive(Clone, Debug)]
pub struct SessionInfo {
    pub training_run_ids: Vec<ModelId>,
    pub sampler_ids: Vec<SamplerId>,
    pub user_metadata: BTreeMap<String, String>,
    pub display_name: Option<String>,
}

/// Keyset pagination cursor for `POST /sessions/search`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SessionCursor {
    pub created_at: SystemTime,
    pub session_id: SessionId,
}

/// Status filter compiled from `SessionSearchRequest.statuses`.
#[derive(Clone, Debug)]
pub struct SessionStatusFilter {
    pub active: bool,
    pub finish_reasons: Vec<FinishReason>,
}

/// Filter parameters for `POST /sessions/search`.
#[derive(Clone, Debug)]
pub struct SessionSearchQuery {
    /// Whether `session_id` or `display_patterns` must match (OR when both
    /// are present).
    pub require_id_or_name: bool,
    pub session_id: Option<SessionId>,
    pub display_patterns: Option<Vec<String>>,
    pub user_metadata: BTreeMap<String, String>,
    pub status_filter: Option<SessionStatusFilter>,
    pub cursor: Option<SessionCursor>,
    pub limit: u32,
}

/// One session row returned by `POST /sessions/search`.
#[derive(Clone, Debug)]
pub struct SessionSummary {
    pub session_id: SessionId,
    pub org: OrgId,
    pub created_at: SystemTime,
    pub status: Option<SessionStatus>,
    pub checkpoints_count: u64,
    pub checkpoint_storage_bytes: u64,
    pub display_name: Option<String>,
    pub user_metadata: BTreeMap<String, String>,
}

/// One page returned by `POST /sessions/search`.
#[derive(Clone, Debug)]
pub struct SessionSearchPage {
    pub sessions: Vec<SessionSummary>,
    pub next_cursor: Option<SessionCursor>,
}

/// A sampling session.
#[derive(Clone, Debug)]
pub struct Sampler {
    pub id: SamplerId,
    pub org: OrgId,
    pub session: SessionId,
    /// The session's `sampling_session_seq_id`, below 2^63: seqs are stored
    /// as bigint.
    pub seq: u64,
    pub base: String,
    pub base_revision: String,
    /// `None` for a bare base.
    pub checkpoint: Option<SampledCheckpoint>,
}

/// The named sampler checkpoint a sampling session samples, as its path
/// resolved when the sampling session was created.
#[derive(Clone, Debug)]
pub struct SampledCheckpoint {
    pub id: RequestId,
    pub model: ModelId,
    pub name: String,
    /// Object prefix of the checkpoint's files, ending in `/`.
    pub prefix: String,
}

/// A session as a heartbeat finds it.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SessionState {
    /// Live, and extended by the heartbeat.
    Live,
    /// Expired or finished, until a sweep deletes it.
    Ended,
    /// Not the org's, or deleted.
    Unknown,
}

impl Store {
    /// Creates a session that expires `ttl` from now. False when the org
    /// already holds `max` live sessions.
    pub async fn create_session(
        &self, session: &NewSession<'_>,
    ) -> Result<bool, Report<MetaError>> {
        let mut client = self.client().await?;
        let transaction = client
            .transaction()
            .await
            .change_context(MetaError::QUERY)?;
        transaction
            .execute(
                include_str!("../../sql/lock_org_quota.sql"),
                &[&"metrl_org_sessions", &session.org.0],
            )
            .await
            .change_context(MetaError::QUERY)?;
        let inserted = transaction
            .execute(
                include_str!("../../sql/insert_session.sql"),
                &[
                    &session.id.0,
                    &session.org.0,
                    &session.ttl.as_secs_f64(),
                    &i64::from(session.max),
                    &session.tags,
                    &session.display_name,
                    &Json(session.user_metadata),
                    &session.sdk_version,
                ],
            )
            .await
            .change_context(MetaError::QUERY)?;
        transaction
            .commit()
            .await
            .change_context(MetaError::QUERY)?;
        Ok(inserted > 0)
    }

    /// Extends the session to expire `ttl` from now if it is the org's and
    /// live.
    pub async fn extend_live_session(
        &self, org: &OrgId, id: SessionId, ttl: Duration,
    ) -> Result<SessionState, Report<MetaError>> {
        let row = self
            .client()
            .await?
            .query_opt(
                include_str!("../../sql/extend_live_session.sql"),
                &[&id.0, &org.0, &ttl.as_secs_f64()],
            )
            .await
            .change_context(MetaError::QUERY)?;
        let Some(row) = row else {
            return Ok(SessionState::Unknown);
        };
        Ok(if Columns::get(&row, "live")? {
            SessionState::Live
        } else {
            SessionState::Ended
        })
    }

    /// Ends the session now if it is the org's, recording `reason` and
    /// `detail` on the first finish that supplies a reason. False when the
    /// org has no such session; a session that had ended already is the org's
    /// too.
    pub async fn finish_session(
        &self, org: &OrgId, id: SessionId, reason: Option<FinishReason>, detail: Option<&str>,
    ) -> Result<bool, Report<MetaError>> {
        let reason = reason.map(FinishReason::as_str);
        self.client()
            .await?
            .query_opt(
                include_str!("../../sql/finish_session.sql"),
                &[&id.0, &org.0, &reason, &detail],
            )
            .await
            .change_context(MetaError::QUERY)
            .map(|row| row.is_some())
    }

    /// Lists the org's sessions newest first.
    pub async fn list_sessions(
        &self, org: &OrgId, limit: u32, offset: u64,
    ) -> Result<Vec<SessionId>, Report<MetaError>> {
        self.client()
            .await?
            .query(
                include_str!("../../sql/select_sessions.sql"),
                &[&org.0, &i64::from(limit), &(offset as i64)],
            )
            .await
            .change_context(MetaError::QUERY)?
            .iter()
            .map(|row| Columns::get(row, "id").map(SessionId))
            .collect()
    }

    /// Returns one session of `org` with its training run ids and sampler ids.
    pub async fn session_info(
        &self, org: &OrgId, id: SessionId,
    ) -> Result<Option<SessionInfo>, Report<MetaError>> {
        let mut client = self.client().await?;
        let transaction = store::read_snapshot(&mut client).await?;
        let Some(row) = transaction
            .query_opt(
                include_str!("../../sql/select_session.sql"),
                &[&id.0, &org.0],
            )
            .await
            .change_context(MetaError::QUERY)?
        else {
            return Ok(None);
        };
        let display_name: Option<String> = Columns::get(&row, "display_name")?;
        let Json(user_metadata): Json<BTreeMap<String, String>> =
            Columns::get(&row, "user_metadata")?;
        let training_run_ids = transaction
            .query(
                include_str!("../../sql/select_session_models.sql"),
                &[&id.0, &org.0],
            )
            .await
            .change_context(MetaError::QUERY)?
            .iter()
            .map(|row| view::model_id(row, "id"))
            .collect::<Result<Vec<_>, _>>()?;
        let sampler_ids = transaction
            .query(
                include_str!("../../sql/select_session_samplers.sql"),
                &[&id.0, &org.0],
            )
            .await
            .change_context(MetaError::QUERY)?
            .iter()
            .map(|row| Columns::get(row, "id").map(SamplerId))
            .collect::<Result<Vec<_>, _>>()?;
        transaction
            .commit()
            .await
            .change_context(MetaError::QUERY)?;
        Ok(Some(SessionInfo {
            training_run_ids,
            sampler_ids,
            user_metadata,
            display_name,
        }))
    }

    /// Searches an org's sessions newest first with keyset pagination.
    pub async fn search_sessions(
        &self, org: &OrgId, query: &SessionSearchQuery,
    ) -> Result<SessionSearchPage, Report<MetaError>> {
        let match_id = query.session_id.map(|id| id.0);
        let patterns = query.display_patterns.as_deref();
        let (filter_status, match_active, finish_reasons) = match &query.status_filter {
            None => (false, false, Vec::new()),
            Some(filter) => {
                (
                    true,
                    filter.active,
                    filter
                        .finish_reasons
                        .iter()
                        .map(|reason| reason.as_str())
                        .collect(),
                )
            }
        };
        let cursor_at = query.cursor.map(|cursor| cursor.created_at);
        let cursor_id = query.cursor.map(|cursor| cursor.session_id.0);
        let limit_plus_one = i64::from(query.limit) + 1;
        let mut sessions = self
            .client()
            .await?
            .query(
                include_str!("../../sql/search_sessions.sql"),
                &[
                    &org.0,
                    &query.require_id_or_name,
                    &match_id,
                    &patterns,
                    &Json(&query.user_metadata),
                    &filter_status,
                    &match_active,
                    &finish_reasons,
                    &cursor_at,
                    &cursor_id,
                    &limit_plus_one,
                ],
            )
            .await
            .change_context(MetaError::QUERY)?
            .iter()
            .map(session_summary)
            .collect::<Result<Vec<_>, _>>()?;
        let next_cursor = store::trim_page(&mut sessions, query.limit).map(|last| {
            SessionCursor {
                created_at: last.created_at,
                session_id: last.session_id,
            }
        });
        Ok(SessionSearchPage {
            sessions,
            next_cursor,
        })
    }

    /// Extends each live session among `sessions`, of the org it maps to, to
    /// expire `ttl` from now. Returns the sessions it extended. Bounded, so a
    /// frozen link cannot stall every later round.
    pub async fn extend_sessions(
        &self, sessions: &HashMap<SessionId, OrgId>, ttl: Duration,
    ) -> Result<Vec<SessionId>, Report<MetaError>> {
        let (ids, orgs): (Vec<_>, Vec<_>) = sessions
            .iter()
            .map(|(id, org)| (id.0, org.0.as_str()))
            .unzip();
        store::bounded(async {
            self.client()
                .await?
                .query(
                    include_str!("../../sql/extend_sessions.sql"),
                    &[&ids, &orgs, &ttl.as_secs_f64()],
                )
                .await
                .change_context(MetaError::QUERY)?
                .iter()
                .map(|row| Columns::get(row, "id").map(SessionId))
                .collect()
        })
        .await
    }

    /// Creates the sampling session unless its session already has one at
    /// its seq, the session ended, or the org already holds `max` on live
    /// sessions. Returns whether the session is the org's and live.
    pub async fn create_sampler(
        &self, sampler: &Sampler, max: u32,
    ) -> Result<bool, Report<MetaError>> {
        let checkpoint = sampler.checkpoint.as_ref();
        let mut client = self.client().await?;
        let transaction = client
            .transaction()
            .await
            .change_context(MetaError::QUERY)?;
        transaction
            .execute(
                include_str!("../../sql/lock_org_quota.sql"),
                &[&"metrl_org_samplers", &sampler.org.0],
            )
            .await
            .change_context(MetaError::QUERY)?;
        let row = transaction
            .query_one(
                include_str!("../../sql/insert_sampler.sql"),
                &[
                    &sampler.id.0,
                    &sampler.session.0,
                    &sampler.org.0,
                    &(sampler.seq as i64),
                    &sampler.base,
                    &sampler.base_revision,
                    &checkpoint.map(|checkpoint| checkpoint.id.0),
                    &checkpoint.map(|checkpoint| checkpoint.model.to_string()),
                    &checkpoint.map(|checkpoint| &checkpoint.name),
                    &checkpoint.map(|checkpoint| &checkpoint.prefix),
                    &i64::from(max),
                ],
            )
            .await
            .change_context(MetaError::QUERY)?;
        let live: bool = Columns::get(&row, "live")?;
        transaction
            .commit()
            .await
            .change_context(MetaError::QUERY)?;
        Ok(live)
    }

    /// The sampling session the session created at `seq`, which is below
    /// 2^63.
    pub async fn sampler_at(
        &self, org: &OrgId, session: SessionId, seq: u64,
    ) -> Result<Option<Sampler>, Report<MetaError>> {
        self.client()
            .await?
            .query_opt(
                include_str!("../../sql/select_sampler_at.sql"),
                &[&session.0, &(seq as i64), &org.0],
            )
            .await
            .change_context(MetaError::QUERY)?
            .as_ref()
            .map(sampler)
            .transpose()
    }

    /// The sampling session, while its session is live.
    pub async fn sampler(
        &self, org: &OrgId, id: SamplerId,
    ) -> Result<Option<Sampler>, Report<MetaError>> {
        self.client()
            .await?
            .query_opt(
                include_str!("../../sql/select_sampler.sql"),
                &[&id.0, &org.0],
            )
            .await
            .change_context(MetaError::QUERY)?
            .as_ref()
            .map(sampler)
            .transpose()
    }

    /// Allocates the next `client_counter` (>= 1) for a live sampling session
    /// or unexpired sampler checkpoint of `org`. Returns `None` when none
    /// matches.
    pub async fn join_sampler(
        &self, org: &OrgId, id: SamplerId,
    ) -> Result<Option<u64>, Report<MetaError>> {
        let Some(row) = self
            .client()
            .await?
            .query_opt(include_str!("../../sql/join_sampler.sql"), &[&id.0, &org.0])
            .await
            .change_context(MetaError::QUERY)?
        else {
            return Ok(None);
        };
        Ok(Some(Columns::get::<i64>(&row, "client_counter")? as u64))
    }
}

// Seqs are stored as nonnegative bigint; the cast round-trips.
fn sampler(row: &impl Columns) -> Result<Sampler, Report<MetaError>> {
    let checkpoint = match (
        row.get("checkpoint_id")?,
        row.get::<Option<&str>>("checkpoint_model")?,
        row.get("checkpoint_name")?,
        row.get("checkpoint_prefix")?,
    ) {
        (Some(id), Some(_), Some(name), Some(prefix)) => {
            Some(SampledCheckpoint {
                id: RequestId(id),
                model: view::model_id(row, "checkpoint_model")?,
                name,
                prefix,
            })
        }
        _ => None,
    };
    Ok(Sampler {
        id: SamplerId(row.get("id")?),
        org: OrgId(row.get("org_id")?),
        session: SessionId(row.get("session_id")?),
        seq: row.get::<i64>("seq")? as u64,
        base: row.get("base")?,
        base_revision: row.get("base_revision")?,
        checkpoint,
    })
}

fn parse_finish_reason(text: &str) -> Result<FinishReason, Report<MetaError>> {
    FinishReason::parse(text).ok_or_else(|| {
        Report::new(MetaError::QUERY).attach(format!("session finish reason {text}"))
    })
}

fn session_summary(row: &impl Columns) -> Result<SessionSummary, Report<MetaError>> {
    let active: bool = row.get("active")?;
    let finish_reason: Option<String> = row.get("finish_reason")?;
    let finish_detail: Option<String> = row.get("finish_detail")?;
    let status = match finish_reason {
        Some(reason) => {
            Some(SessionStatus::ClientFinished {
                reason: parse_finish_reason(&reason)?,
                detail: finish_detail,
            })
        }
        None if active => Some(SessionStatus::Active),
        None => None,
    };
    let Json(user_metadata): Json<BTreeMap<String, String>> = row.get("user_metadata")?;
    Ok(SessionSummary {
        session_id: SessionId(row.get("id")?),
        org: OrgId(row.get("org_id")?),
        created_at: row.get("created_at")?,
        status,
        checkpoints_count: row.get::<i64>("checkpoints_count")? as u64,
        checkpoint_storage_bytes: row.get::<i64>("checkpoint_storage_bytes")? as u64,
        display_name: row.get("display_name")?,
        user_metadata,
    })
}
