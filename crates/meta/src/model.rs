//! Models as created through the API. Lease and fencing state is in
//! [`crate::lease`].

use error_stack::{Report, ResultExt};
use metrl_types::{Model, ModelId, OrgId, RequestId, Source};

use crate::view::{self, Columns};
use crate::{MetaError, Store};

/// What creating a model came to.
pub enum Created {
    /// The model that holds the id: this call's, or an earlier call's.
    Model(Box<Model>),
    /// No model of the org holds the id, and the org's models with a live
    /// session reach its `max_models`.
    AtLimit,
    /// No model of the org holds the id, and its session ended.
    SessionEnded,
}

impl Store {
    /// Creates the model unless a call with the same id already did.
    pub async fn create_model(&self, model: &Model) -> Result<Created, Report<MetaError>> {
        let client = self.client().await?;
        let id = model.id.to_string();
        let source = model.source.as_ref();
        let row = client
            .query_one(
                include_str!("../sql/create_model.sql"),
                &[
                    &id,
                    &model.org.0,
                    &model.id.session.0,
                    &model.request.0,
                    &model.base,
                    &model.base_revision,
                    &model.arch,
                    &model.tokenizer_id,
                    &(model.lora_rank as i32),
                    &(model.seed as i64),
                    &source.map(|source| &source.path),
                    &source.map(|source| &source.prefix),
                    &source.map(|source| source.optimizer),
                ],
            )
            .await
            .change_context(MetaError::Query)?;
        let live: bool = Columns::get(&row, "live")?;
        // A separate statement, so its snapshot includes a concurrent insert
        // that the conflict waited for.
        let created = client
            .query_opt(
                include_str!("../sql/select_model.sql"),
                &[&id, &model.org.0],
            )
            .await
            .change_context(MetaError::Query)?
            .as_ref()
            .map(self::model)
            .transpose()?;
        Ok(match created {
            Some(model) => Created::Model(Box::new(model)),
            None if live => Created::AtLimit,
            None => Created::SessionEnded,
        })
    }

    pub async fn model(
        &self, org: &OrgId, id: ModelId,
    ) -> Result<Option<Model>, Report<MetaError>> {
        self.client()
            .await?
            .query_opt(
                include_str!("../sql/select_model.sql"),
                &[&id.to_string(), &org.0],
            )
            .await
            .change_context(MetaError::Query)?
            .as_ref()
            .map(model)
            .transpose()
    }

    /// The model that the `create_model` or `load_weights` call `request`
    /// created.
    pub async fn model_by_request(
        &self, org: &OrgId, request: RequestId,
    ) -> Result<Option<Model>, Report<MetaError>> {
        self.client()
            .await?
            .query_opt(
                include_str!("../sql/select_model_by_request.sql"),
                &[&request.0, &org.0],
            )
            .await
            .change_context(MetaError::Query)?
            .as_ref()
            .map(model)
            .transpose()
    }
}

// Ranks and seeds are stored as signed integers; the casts round-trip.
fn model(row: &impl Columns) -> Result<Model, Report<MetaError>> {
    let source = match (
        row.get("source_path")?,
        row.get("source_prefix")?,
        row.get("source_optimizer")?,
    ) {
        (Some(path), Some(prefix), Some(optimizer)) => {
            Some(Source {
                path,
                prefix,
                optimizer,
            })
        }
        _ => None,
    };
    Ok(Model {
        id: view::model_id(row, "id")?,
        org: OrgId(row.get("org_id")?),
        request: RequestId(row.get("request_id")?),
        base: row.get("base")?,
        base_revision: row.get("base_revision")?,
        arch: row.get("arch")?,
        tokenizer_id: row.get("tokenizer_id")?,
        lora_rank: row.get::<i32>("lora_rank")? as u32,
        seed: row.get::<i64>("seed")? as u64,
        source,
    })
}
