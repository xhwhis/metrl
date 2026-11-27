//! Appending tasks to a model's log and reading them back before the change
//! stream delivers them. Outcomes are written in [`crate::lease`].

use error_stack::{Report, ResultExt};
use metrl_types::{ModelId, OrgId, RequestId, Seq};
use tokio_postgres::types::Json;

use crate::view::{self, Columns, Task};
use crate::{MetaError, Store};

/// What appending a task came to.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Append {
    Appended,
    /// The seq is taken, or the model applied it already.
    Taken,
    /// The model ended, or its session did.
    Ended,
}

impl Store {
    /// Appends a pending task to its model's log.
    pub async fn insert_task(&self, task: &Task) -> Result<Append, Report<MetaError>> {
        let row = self
            .client()
            .await?
            .query_opt(
                include_str!("../sql/insert_task.sql"),
                &[
                    &task.model.to_string(),
                    &(task.seq.0 as i64),
                    &task.request.0,
                    &task.org.0,
                    &Json(&task.input),
                    &task.created_at,
                    &task.trace_ctx,
                ],
            )
            .await
            .change_context(MetaError::Query)?;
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
        self.client()
            .await?
            .query_opt(
                include_str!("../sql/select_task.sql"),
                &[&model.to_string(), &(seq.0 as i64), &org.0],
            )
            .await
            .change_context(MetaError::Query)?
            .as_ref()
            .map(view::task)
            .transpose()
    }

    pub async fn task_by_request(
        &self, org: &OrgId, request: RequestId,
    ) -> Result<Option<Task>, Report<MetaError>> {
        self.client()
            .await?
            .query_opt(
                include_str!("../sql/select_task_by_request.sql"),
                &[&request.0, &org.0],
            )
            .await
            .change_context(MetaError::Query)?
            .as_ref()
            .map(view::task)
            .transpose()
    }
}
