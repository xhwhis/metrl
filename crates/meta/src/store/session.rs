//! Tinker sessions and the sampling sessions created on them. Neither is
//! published: every server reads them from Postgres.

use std::collections::HashMap;
use std::time::Duration;

use error_stack::{Report, ResultExt};
use metrl_types::{ModelId, OrgId, RequestId, SamplerId, SessionId};

use crate::view::{self, Columns};
use crate::{MetaError, Store, store};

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
        &self, id: SessionId, org: &OrgId, ttl: Duration, max: u32,
    ) -> Result<bool, Report<MetaError>> {
        let mut client = self.client().await?;
        let transaction = client
            .transaction()
            .await
            .change_context(MetaError::QUERY)?;
        transaction
            .execute(
                include_str!("../../sql/lock_org_quota.sql"),
                &[&"metrl_org_sessions", &org.0],
            )
            .await
            .change_context(MetaError::QUERY)?;
        let inserted = transaction
            .execute(
                include_str!("../../sql/insert_session.sql"),
                &[&id.0, &org.0, &ttl.as_secs_f64(), &i64::from(max)],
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

    /// Ends the session now if it is the org's. False when the org has no
    /// such session; a session that had ended already is the org's too.
    pub async fn finish_session(
        &self, org: &OrgId, id: SessionId,
    ) -> Result<bool, Report<MetaError>> {
        self.client()
            .await?
            .query_opt(
                include_str!("../../sql/finish_session.sql"),
                &[&id.0, &org.0],
            )
            .await
            .change_context(MetaError::QUERY)
            .map(|row| row.is_some())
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
