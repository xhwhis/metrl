//! External weights: download URLs for exported or uploaded adapters, and
//! uploads.

use axum::Json;
use axum::extract::State;
use metrl_server::{SignedUrls, Started, Training};
use metrl_types::UploadId;
use serde::Deserialize;
use serde_json::{Value, json};

use crate::error::ApiError;
use crate::extract::{ApiJson, ApiPath, Org};
use crate::training::{CheckpointPath, LoraConfig};

/// Signed download URLs for the files of an external weights checkpoint,
/// keyed by their path relative to the checkpoint.
pub(crate) async fn urls(
    Org(org): Org, State(training): State<Training>, ApiPath(path): ApiPath<CheckpointPath>,
) -> Result<Json<Value>, ApiError> {
    let SignedUrls { urls, expires } = training.external_urls(&org, &path.tinker_path()).await?;
    Ok(Json(json!({
        "urls": urls,
        "expires": format!("{expires:.0}"),
    })))
}

#[derive(Deserialize)]
pub(crate) struct UploadStart {
    base_model: String,
    lora_config: LoraConfig,
}

/// Starts an upload; Metrl has no projects, so `destination_project_id` is
/// ignored.
pub(crate) async fn upload_start(
    Org(org): Org, State(training): State<Training>, ApiJson(request): ApiJson<UploadStart>,
) -> Result<Json<Value>, ApiError> {
    let lora_layers = request.lora_config.layers()?;
    let Started {
        id,
        urls: SignedUrls { urls, expires },
    } = training
        .start_upload(
            &org,
            &request.base_model,
            request.lora_config.rank,
            lora_layers,
        )
        .await?;
    // A presigned PUT needs no headers.
    let urls: serde_json::Map<String, Value> = urls
        .into_iter()
        .map(|(name, url)| (name, json!({"url": url, "headers": {}})))
        .collect();
    Ok(Json(json!({
        "upload_id": id,
        "urls_v2": urls,
        "expires": format!("{expires:.0}"),
    })))
}

#[derive(Deserialize)]
pub(crate) struct UploadFinish {
    upload_id: UploadId,
}

pub(crate) async fn upload_finish(
    Org(org): Org, State(training): State<Training>, ApiJson(request): ApiJson<UploadFinish>,
) -> Result<Json<Value>, ApiError> {
    let path = training.finish_upload(&org, request.upload_id).await?;
    Ok(Json(json!({"tinker_path": path})))
}
