use std::collections::BTreeMap;

use axum::Json;
use axum::body::Bytes;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use error_stack::{Report, ResultExt};
use metrl_server::{NewModel, ServerError, Sessions, Training, TrainingResult, WeightsInfo};
use metrl_types::{AdamParams, ModelId, Seq, SessionId, TaskInput};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::error::ApiError;
use crate::extract::{ApiJson, ApiPath, Org};

#[derive(Deserialize)]
pub(crate) struct CreateModel {
    session_id: SessionId,
    model_seq_id: u64,
    base_model: String,
    lora_config: Option<LoraConfig>,
    optimizer_config: Option<OptimizerConfig>,
}

#[derive(Deserialize)]
struct LoraConfig {
    rank: u32,
    seed: Option<u64>,
    train_unembed: Option<bool>,
    train_mlp: Option<bool>,
    train_attn: Option<bool>,
}

#[derive(Deserialize)]
struct OptimizerConfig {
    #[serde(rename = "type")]
    kind: String,
}

pub(crate) async fn create_model(
    Org(org): Org, State(sessions): State<Sessions>, State(training): State<Training>,
    ApiJson(request): ApiJson<CreateModel>,
) -> Result<Json<Value>, ApiError> {
    let lora = request.lora_config.ok_or_else(|| {
        Report::new(ServerError::Invalid(
            "lora_config is required; full fine-tuning is not implemented",
        ))
    })?;
    // The trainer adapts every layer; a narrower request cannot run as given.
    if [lora.train_unembed, lora.train_mlp, lora.train_attn].contains(&Some(false)) {
        return Err(Report::new(ServerError::Invalid(
            "train_unembed, train_mlp, and train_attn must be true",
        ))
        .into());
    }
    if request
        .optimizer_config
        .is_some_and(|optimizer| optimizer.kind != "adamw")
    {
        return Err(Report::new(ServerError::Invalid(
            "only the adamw optimizer is supported",
        ))
        .into());
    }
    let id = ModelId {
        session: request.session_id,
        index: request.model_seq_id,
    };
    let new = NewModel::Created {
        base: request.base_model,
        lora_rank: lora.rank,
        seed: lora.seed,
    };
    let model = training.create_model(&org, &sessions, id, new).await?;
    // The model is created before this returns, so its future is done.
    Ok(Json(
        json!({"request_id": model.request, "model_id": model.id}),
    ))
}

#[derive(Deserialize)]
pub(crate) struct GetInfo {
    model_id: ModelId,
}

pub(crate) async fn get_info(
    Org(org): Org, State(training): State<Training>, ApiJson(request): ApiJson<GetInfo>,
) -> Result<Json<Value>, ApiError> {
    let model = training.model(&org, request.model_id).await?;
    Ok(Json(json!({
        "type": "get_info",
        "model_id": model.id,
        "model_data": {
            "arch": model.arch, "model_name": model.base, "tokenizer_id": model.tokenizer_id,
        },
        "optimizer_config": {"type": "adamw"},
        "is_lora": true,
        "lora_rank": model.lora_rank,
        "model_name": model.base,
    })))
}

/// Forward and forward-backward share this route; the body is a Tinker
/// `ForwardBackwardRequest` whose `forward_only` tells them apart.
pub(crate) async fn forward_backward(
    Org(org): Org, State(training): State<Training>, body: Bytes,
) -> Result<Json<Value>, ApiError> {
    use prost::Message;
    let request = crate::tinker_public::ForwardBackwardRequest::decode(body).change_context(
        ServerError::Invalid("body is not a Tinker ForwardBackwardRequest"),
    )?;
    let model: ModelId = request
        .model_id
        .parse()
        .change_context(ServerError::Invalid("model_id is not a model id"))?;
    let seq = u64::try_from(request.seq_id)
        .change_context(ServerError::Invalid("seq_id must be at least 1"))?;
    // Re-encoded so that a retry compares equal however its client ordered
    // the maps.
    let input = Bytes::from(request.encode_to_vec());
    let id = training
        .submit(
            &org,
            model,
            Seq(seq),
            TaskInput::ForwardBackward,
            Some(input),
        )
        .await?;
    Ok(Json(json!({"request_id": id, "model_id": model})))
}

#[derive(Deserialize)]
pub(crate) struct OptimStep {
    model_id: ModelId,
    seq_id: Option<u64>,
    adam_params: Option<AdamParams>,
}

pub(crate) async fn optim_step(
    Org(org): Org, State(training): State<Training>, ApiJson(request): ApiJson<OptimStep>,
) -> Result<Json<Value>, ApiError> {
    let params = request.adam_params.ok_or_else(|| {
        Report::new(ServerError::Invalid(
            "adam_params is required; other optimizers are not supported",
        ))
    })?;
    let seq = request
        .seq_id
        .ok_or_else(|| Report::new(ServerError::Invalid("seq_id is required")))?;
    let id = training
        .submit(
            &org,
            request.model_id,
            Seq(seq),
            TaskInput::OptimStep(params),
            None,
        )
        .await?;
    Ok(Json(
        json!({"request_id": id, "model_id": request.model_id}),
    ))
}

/// The longest ttl Tinker accepts: ten years.
const MAX_TTL_SECONDS: u64 = 10 * 365 * 24 * 3600;

/// How long an unnamed sampler save lasts without a ttl. Tinker treats such
/// saves as backing one sampling client, so they must not pile up forever;
/// RL loops make one per step.
const UNNAMED_TTL_SECONDS: u64 = 24 * 3600;

#[derive(Deserialize)]
pub(crate) struct SaveWeightsForSampler {
    model_id: ModelId,
    seq_id: Option<u64>,
    /// The checkpoint's name; unnamed saves send `sampling_session_seq_id`.
    path: Option<String>,
    sampling_session_seq_id: Option<u64>,
    kind: Option<String>,
    ttl_seconds: Option<u64>,
    user_metadata: Option<BTreeMap<String, String>>,
}

pub(crate) async fn save_weights_for_sampler(
    Org(org): Org, State(training): State<Training>,
    ApiJson(request): ApiJson<SaveWeightsForSampler>,
) -> Result<Json<Value>, ApiError> {
    let inflight = match request.kind.as_deref() {
        None | Some("snapshot") => false,
        Some("inflight") => true,
        Some(_) => {
            return Err(
                Report::new(ServerError::Invalid("kind must be snapshot or inflight")).into(),
            );
        }
    };
    if inflight && request.path.is_some() {
        return Err(Report::new(ServerError::Invalid(
            "inflight saves are unnamed; set sampling_session_seq_id instead of path",
        ))
        .into());
    }
    let seq = request
        .seq_id
        .ok_or_else(|| Report::new(ServerError::Invalid("seq_id is required")))?;
    if request.path.is_some() == request.sampling_session_seq_id.is_some() {
        return Err(Report::new(ServerError::Invalid(
            "exactly one of path and sampling_session_seq_id must be set",
        ))
        .into());
    }
    if let Some(name) = &request.path {
        check_name(name)?;
    }
    check_ttl(request.ttl_seconds)?;
    let user_metadata = request.user_metadata.unwrap_or_default();
    check_metadata(&user_metadata)?;
    let ttl_seconds = match &request.path {
        Some(_) => request.ttl_seconds,
        None => request.ttl_seconds.or(Some(UNNAMED_TTL_SECONDS)),
    };
    let input = TaskInput::SaveWeightsForSampler {
        name: request.path,
        sampling_session_seq_id: request.sampling_session_seq_id,
        inflight,
        ttl_seconds,
        user_metadata,
    };
    let id = training
        .submit(&org, request.model_id, Seq(seq), input, None)
        .await?;
    Ok(Json(
        json!({"request_id": id, "model_id": request.model_id}),
    ))
}

/// A save's name and `user_metadata` live in its task's input and in its
/// checkpoint row, and a load's name in its task's input. A row Postgres
/// moves out of line, past about 2 KB, streams those columns as unchanged
/// when its outcome is recorded, which the view cannot apply, so every server
/// would rescan. At these limits an input stays under 1 KB of jsonb even
/// uncompressed; many tiny metadata pairs take the most, about 1.65 bytes per
/// byte of JSON.
const MAX_NAME_BYTES: usize = 128;
const MAX_METADATA_BYTES: usize = 512;

/// A checkpoint's name ends its `tinker://` path, so it cannot hold a `/`.
fn check_name(name: &str) -> Result<(), Report<ServerError>> {
    let valid = !name.is_empty()
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'));
    if !valid {
        return Err(Report::new(ServerError::Invalid(
            "path may only hold ASCII letters, digits, '-', '_', and '.'",
        )));
    }
    if name.len() > MAX_NAME_BYTES {
        return Err(Report::new(ServerError::Invalid(
            "path may hold at most 128 bytes",
        )));
    }
    Ok(())
}

fn check_metadata(metadata: &BTreeMap<String, String>) -> Result<(), Report<ServerError>> {
    let bytes = serde_json::to_vec(metadata)
        .expect("a map of strings always serializes")
        .len();
    if bytes > MAX_METADATA_BYTES {
        return Err(Report::new(ServerError::Invalid(
            "user_metadata may hold at most 512 bytes of JSON",
        ))
        .attach(format!("{bytes} bytes")));
    }
    Ok(())
}

/// Below the table's check, a ttl would fail the commit forever.
fn check_ttl(ttl_seconds: Option<u64>) -> Result<(), Report<ServerError>> {
    if ttl_seconds.is_some_and(|ttl| !(3600..=MAX_TTL_SECONDS).contains(&ttl)) {
        return Err(Report::new(ServerError::Invalid(
            "ttl_seconds must be between 3600 and ten years",
        )));
    }
    Ok(())
}

#[derive(Deserialize)]
pub(crate) struct SaveWeights {
    model_id: ModelId,
    seq_id: Option<u64>,
    /// The checkpoint's name.
    path: Option<String>,
    ttl_seconds: Option<u64>,
    #[serde(default)]
    overwrite: bool,
    user_metadata: Option<BTreeMap<String, String>>,
}

pub(crate) async fn save_weights(
    Org(org): Org, State(training): State<Training>, ApiJson(request): ApiJson<SaveWeights>,
) -> Result<Json<Value>, ApiError> {
    let seq = request
        .seq_id
        .ok_or_else(|| Report::new(ServerError::Invalid("seq_id is required")))?;
    let name = request
        .path
        .ok_or_else(|| Report::new(ServerError::Invalid("path is required")))?;
    check_name(&name)?;
    check_ttl(request.ttl_seconds)?;
    let user_metadata = request.user_metadata.unwrap_or_default();
    check_metadata(&user_metadata)?;
    let input = TaskInput::SaveWeights {
        name,
        overwrite: request.overwrite,
        ttl_seconds: request.ttl_seconds,
        user_metadata,
    };
    let id = training
        .submit(&org, request.model_id, Seq(seq), input, None)
        .await?;
    Ok(Json(
        json!({"request_id": id, "model_id": request.model_id}),
    ))
}

#[derive(Deserialize)]
pub(crate) struct LoadWeights {
    model_id: Option<ModelId>,
    seq_id: Option<u64>,
    session_id: Option<SessionId>,
    model_seq_id: Option<u64>,
    base_model: Option<String>,
    path: String,
    optimizer: bool,
    optimizer_config: Option<OptimizerConfig>,
    weights_access_token: Option<String>,
}

/// Loads a training checkpoint. Addressed by `model_id` and `seq_id`, it is
/// one of an existing model's tasks; addressed by `session_id` and
/// `model_seq_id`, it creates the model `{session_id}:train:{model_seq_id}`
/// from the checkpoint, on its base and rank.
pub(crate) async fn load_weights(
    Org(org): Org, State(sessions): State<Sessions>, State(training): State<Training>,
    ApiJson(request): ApiJson<LoadWeights>,
) -> Result<Json<Value>, ApiError> {
    if request.weights_access_token.is_some() {
        return Err(Report::new(ServerError::Invalid(
            "weights_access_token is not supported; load checkpoints of your own org",
        ))
        .into());
    }
    if request
        .optimizer_config
        .is_some_and(|optimizer| optimizer.kind != "adamw")
    {
        return Err(Report::new(ServerError::Invalid(
            "only the adamw optimizer is supported",
        ))
        .into());
    }
    let (request_id, model) = match (
        request.model_id,
        request.seq_id,
        request.session_id,
        request.model_seq_id,
    ) {
        (Some(model), Some(seq), None, None) => {
            // The load's task input holds the path's name; a longer one than
            // a save takes names no checkpoint anyway.
            let name = request.path.rsplit('/').next().unwrap_or_default();
            if name.len() > MAX_NAME_BYTES {
                return Err(Report::new(ServerError::Invalid(
                    "path may name a checkpoint of at most 128 bytes",
                ))
                .into());
            }
            let id = training
                .load_weights(&org, model, Seq(seq), &request.path, request.optimizer)
                .await?;
            (id, model)
        }
        (None, None, Some(session), Some(index)) => {
            let new = NewModel::Loaded {
                path: request.path,
                optimizer: request.optimizer,
                base: request.base_model,
            };
            let id = ModelId { session, index };
            let model = training.create_model(&org, &sessions, id, new).await?;
            // The model is created before this returns, so its future is done.
            (model.request, model.id)
        }
        _ => {
            return Err(Report::new(ServerError::Invalid(
                "set model_id and seq_id, or session_id and model_seq_id",
            ))
            .into());
        }
    };
    Ok(Json(json!({"request_id": request_id, "model_id": model})))
}

#[derive(Deserialize)]
pub(crate) struct GetWeightsInfo {
    tinker_path: String,
}

pub(crate) async fn weights_info(
    Org(org): Org, State(training): State<Training>, ApiJson(request): ApiJson<GetWeightsInfo>,
) -> Result<Json<Value>, ApiError> {
    let WeightsInfo { base, lora_rank } = training.weights_info(&org, &request.tinker_path).await?;
    // Models adapt every layer with AdamW; see `create_model`.
    Ok(Json(json!({
        "base_model": base,
        "optimizer_config": {"type": "adamw"},
        "is_lora": true,
        "lora_rank": lora_rank,
        "train_unembed": true,
        "train_mlp": true,
        "train_attn": true,
    })))
}

#[derive(Deserialize)]
pub(crate) struct CheckpointPath {
    model_id: ModelId,
    kind: String,
    name: String,
}

/// Tinker addresses a checkpoint by its model and the last two segments of
/// its `tinker://` path.
pub(crate) async fn delete_checkpoint(
    Org(org): Org, State(training): State<Training>, ApiPath(path): ApiPath<CheckpointPath>,
) -> Result<StatusCode, ApiError> {
    let path = format!("tinker://{}/{}/{}", path.model_id, path.kind, path.name);
    training.delete_checkpoint(&org, &path).await?;
    Ok(StatusCode::NO_CONTENT)
}

/// Storage of the org's named checkpoints. Metrl has no projects or owners,
/// so one item covers the org, and it has no storage rate.
pub(crate) async fn checkpoint_storage_usage(
    Org(org): Org, State(training): State<Training>,
) -> Result<Json<Value>, ApiError> {
    let usage = training.storage_usage(&org).await?;
    Ok(Json(json!({
        "effective_rate_usd_per_gigabyte_month": null,
        "data": [{
            "checkpoint_count": usage.checkpoints,
            "size_bytes": usage.size_bytes,
            // Tinker bills storage in decimal gigabytes.
            "size_gigabytes": usage.size_bytes as f64 / 1e9,
        }],
    })))
}

/// The answer for a finished training request, or `None` while it is pending.
pub(crate) fn response(result: TrainingResult) -> Option<Response> {
    let response = match result {
        TrainingResult::Pending => return None,
        TrainingResult::Created(model) => {
            Json(json!({"model_id": model, "type": "create_model"})).into_response()
        }
        TrainingResult::ForwardBackward(output) => {
            ([("content-type", "application/x-protobuf")], output).into_response()
        }
        TrainingResult::OptimStep(metrics) => Json(json!({"metrics": metrics})).into_response(),
        TrainingResult::SamplerPath(path) => {
            Json(json!({"path": path, "type": "save_weights_for_sampler"})).into_response()
        }
        TrainingResult::SamplingSession(id) => {
            Json(json!({"sampling_session_id": id, "type": "save_weights_for_sampler"}))
                .into_response()
        }
        TrainingResult::WeightsPath(path) => {
            Json(json!({"path": path, "type": "save_weights"})).into_response()
        }
        TrainingResult::Loaded { path, model } => {
            Json(json!({"path": path, "model_id": model, "type": "load_weights"})).into_response()
        }
        TrainingResult::Failed { category, message } => {
            Json(json!({"error": message, "category": category})).into_response()
        }
    };
    Some(response)
}
