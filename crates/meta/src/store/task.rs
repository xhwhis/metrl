//! Appending tasks to a model's log, reading them back before the change
//! stream delivers them, and recording execution attempts. Outcomes are
//! written in [`super::lease`].

use std::time::{Instant, SystemTime};

use error_stack::{Report, ResultExt};
use metrl_types::{Generation, ModelId, OrgId, RequestId, Seq, TaskInput, WorkerId};
use tokio_postgres::types::Json;

use crate::view::{self, Columns, Task};
use crate::{Lease, MetaError, Store, store};

/// A pending task being appended to its model's log.
pub struct NewTask<'a> {
    pub model: ModelId,
    pub seq: Seq,
    pub request: RequestId,
    pub org: &'a OrgId,
    pub input: &'a TaskInput,
    pub trace_ctx: Option<&'a str>,
}

/// What appending a task came to.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Append {
    Appended,
    /// The seq is taken, or the model applied it already.
    Taken,
    /// The model ended, or its session did.
    Ended,
}

/// Identifies an attempt that [`Store::start_attempt`] recorded.
#[derive(Clone, Copy, Debug)]
pub struct AttemptId(i64);

/// What a trainer answered an attempt with.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Answer {
    /// An outcome other than a failure.
    Done,
    /// A failure outcome.
    Failed,
    /// The call failed, with this status.
    Error(String),
}

/// An attempt at a task, as recorded.
#[derive(Clone, Debug)]
pub struct Attempt {
    pub seq: Seq,
    /// The owner's.
    pub generation: Generation,
    pub worker: WorkerId,
    pub started_at: SystemTime,
    pub ended_at: Option<SystemTime>,
    /// `None` when the owner stopped waiting for the trainer.
    pub answer: Option<Answer>,
}

impl Store {
    /// Appends a pending task to its model's log.
    pub async fn insert_task(&self, task: &NewTask<'_>) -> Result<Append, Report<MetaError>> {
        let row = self
            .client()
            .await?
            .query_opt(
                include_str!("../../sql/insert_task.sql"),
                &[
                    &task.model.to_string(),
                    &(task.seq.0 as i64),
                    &task.request.0,
                    &task.org.0,
                    &Json(task.input),
                    &task.trace_ctx,
                ],
            )
            .await
            .change_context(MetaError::QUERY)?;
        // No row when the model is not in the org, which nothing appends to.
        let Some(row) = row else {
            return Ok(Append::Taken);
        };
        Ok(
            match (
                Columns::get::<bool>(&row, "appended")?,
                Columns::get::<bool>(&row, "applied")?,
                Columns::get::<bool>(&row, "ended")?,
            ) {
                (true, ..) => Append::Appended,
                (false, false, true) => Append::Ended,
                // Already applied before the model ended, so a retry whose
                // task a sweep deleted answers 400 Expired rather than 410.
                (false, true, _) | (false, false, false) => Append::Taken,
            },
        )
    }

    pub async fn task(
        &self, org: &OrgId, model: ModelId, seq: Seq,
    ) -> Result<Option<Task>, Report<MetaError>> {
        let read_at = Instant::now();
        self.client()
            .await?
            .query_opt(
                include_str!("../../sql/select_task.sql"),
                &[&model.to_string(), &(seq.0 as i64), &org.0],
            )
            .await
            .change_context(MetaError::QUERY)?
            .as_ref()
            .map(|row| view::scanned_task(row, read_at))
            .transpose()
    }

    pub async fn task_by_request(
        &self, org: &OrgId, request: RequestId,
    ) -> Result<Option<Task>, Report<MetaError>> {
        let read_at = Instant::now();
        self.client()
            .await?
            .query_opt(
                include_str!("../../sql/select_task_by_request.sql"),
                &[&request.0, &org.0],
            )
            .await
            .change_context(MetaError::QUERY)?
            .as_ref()
            .map(|row| view::scanned_task(row, read_at))
            .transpose()
    }

    /// Records that the lease's owner is sending its task `seq` to `worker`.
    pub async fn start_attempt(
        &self, lease: &Lease, seq: Seq, worker: WorkerId,
    ) -> Result<AttemptId, Report<MetaError>> {
        store::bounded(async {
            let row = self
                .client()
                .await?
                .query_one(
                    include_str!("../../sql/insert_task_attempt.sql"),
                    &[
                        &lease.model.to_string(),
                        &(seq.0 as i64),
                        &(lease.generation.0 as i64),
                        &lease.org().0,
                        &worker.0,
                    ],
                )
                .await
                .change_context(MetaError::QUERY)?;
            Columns::get(&row, "id").map(AttemptId)
        })
        .await
    }

    /// Records what the trainer answered the attempt `id` at the lease's task
    /// `seq` with.
    pub async fn end_attempt(
        &self, lease: &Lease, seq: Seq, id: AttemptId, answer: &Answer,
    ) -> Result<(), Report<MetaError>> {
        let (result, error) = match answer {
            Answer::Done => ("done", None),
            Answer::Failed => ("failed", None),
            Answer::Error(status) => ("error", Some(status.as_str())),
        };
        store::bounded(async {
            self.client()
                .await?
                .execute(
                    include_str!("../../sql/end_task_attempt.sql"),
                    &[
                        &lease.model.to_string(),
                        &(seq.0 as i64),
                        &id.0,
                        &lease.org().0,
                        &result,
                        &error,
                    ],
                )
                .await
                .change_context(MetaError::QUERY)
                .map(|_| ())
        })
        .await
    }

    /// The attempts at the model's tasks, or only at `seq`, in the order they
    /// started.
    pub async fn attempts(
        &self, model: ModelId, seq: Option<Seq>,
    ) -> Result<Vec<Attempt>, Report<MetaError>> {
        let rows = self
            .client()
            .await?
            .query(
                include_str!("../../sql/select_task_attempts.sql"),
                &[&model.to_string(), &seq.map(|seq| seq.0 as i64)],
            )
            .await
            .change_context(MetaError::QUERY)?;
        rows.iter()
            .map(|row| {
                let answer = match Columns::get::<Option<&str>>(row, "result")? {
                    None => None,
                    Some("done") => Some(Answer::Done),
                    Some("failed") => Some(Answer::Failed),
                    Some(_) => Some(Answer::Error(Columns::get(row, "error")?)),
                };
                Ok(Attempt {
                    seq: Seq(Columns::get::<i64>(row, "seq")? as u64),
                    generation: Generation(Columns::get::<i64>(row, "generation")? as u64),
                    worker: WorkerId(Columns::get(row, "worker_id")?),
                    started_at: Columns::get(row, "started_at")?,
                    ended_at: Columns::get(row, "ended_at")?,
                    answer,
                })
            })
            .collect()
    }
}
