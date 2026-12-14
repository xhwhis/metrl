//! External weights uploads: started with signed URLs to put files to, and
//! finished into a model that holds the uploaded checkpoint.

use std::time::Duration;

use error_stack::{Report, ResultExt};
use metrl_types::{Base, LoraLayers, ModelId, OrgId, RequestId, UploadId};

use crate::view::{self, Columns};
use crate::{MetaError, Store};

/// An upload started and not finished.
#[derive(Clone, Debug)]
pub struct Upload {
    pub base: String,
    pub lora_rank: u32,
    pub lora_layers: LoraLayers,
    /// Where the client puts the files, ending in `/`.
    pub prefix: String,
}

/// The model and checkpoint a finished upload becomes.
pub struct Finished<'a> {
    pub model: ModelId,
    /// The model's request, which no call answers.
    pub request: RequestId,
    pub name: &'a str,
    /// The checkpoint's `tinker://` path, which the model names as its
    /// source.
    pub path: &'a str,
    /// Where the checkpoint's files are, ending in `/`.
    pub prefix: &'a str,
    pub size_bytes: u64,
    /// The base as a trainer serves it now.
    pub base: &'a Base,
}

impl Store {
    /// Records an upload whose signed URLs expire after `ttl`. False when the
    /// org already holds `max` live unfinished uploads.
    pub async fn insert_upload(
        &self, org: &OrgId, id: UploadId, upload: &Upload, ttl: Duration, max: u32,
    ) -> Result<bool, Report<MetaError>> {
        let mut client = self.client().await?;
        let transaction = client
            .transaction()
            .await
            .change_context(MetaError::QUERY)?;
        transaction
            .execute(
                include_str!("../../sql/lock_org_quota.sql"),
                &[&"metrl_org_uploads", &org.0],
            )
            .await
            .change_context(MetaError::QUERY)?;
        // Ranks are stored as integer; the API bounds them.
        let inserted = transaction
            .execute(
                include_str!("../../sql/insert_upload.sql"),
                &[
                    &id.0,
                    &org.0,
                    &upload.base,
                    &(upload.lora_rank as i32),
                    &upload.prefix,
                    &ttl.as_secs_f64(),
                    &i64::from(max),
                    &upload.lora_layers.mlp,
                    &upload.lora_layers.attn,
                    &upload.lora_layers.unembed,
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

    /// The org's upload, unless it expired or was finished.
    pub async fn upload(
        &self, org: &OrgId, id: UploadId,
    ) -> Result<Option<Upload>, Report<MetaError>> {
        self.client()
            .await?
            .query_opt(
                include_str!("../../sql/select_upload.sql"),
                &[&id.0, &org.0],
            )
            .await
            .change_context(MetaError::QUERY)?
            .map(|row| {
                Ok(Upload {
                    base: Columns::get(&row, "base")?,
                    lora_rank: Columns::get::<i32>(&row, "lora_rank")? as u32,
                    lora_layers: view::lora_layers(&row)?,
                    prefix: Columns::get(&row, "prefix")?,
                })
            })
            .transpose()
    }

    /// Turns the upload into its model and checkpoint. False when it expired
    /// or another call finished it first.
    pub async fn finish_upload(
        &self, org: &OrgId, id: UploadId, finished: &Finished<'_>,
    ) -> Result<bool, Report<MetaError>> {
        // Sizes are stored as bigint; the cast round-trips.
        let row = self
            .client()
            .await?
            .query_one(
                include_str!("../../sql/finish_upload.sql"),
                &[
                    &id.0,
                    &finished.model.to_string(),
                    &finished.name,
                    &(finished.size_bytes as i64),
                    &finished.prefix,
                    &finished.base.revision,
                    &finished.base.arch,
                    &finished.base.tokenizer_id,
                    &org.0,
                    &finished.request.0,
                    &finished.path,
                ],
            )
            .await
            .change_context(MetaError::QUERY)?;
        Columns::get(&row, "finished")
    }
}
