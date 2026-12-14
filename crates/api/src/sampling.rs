use std::collections::BTreeMap;

use axum::Json;
use axum::extract::State;
use axum::response::{IntoResponse, Response};
use error_stack::Report;
use metrl_proto::worker::{self, SampleRequest};
use metrl_server::{NewSessionMeta, SampleResult, Sampling, ServerError, Sessions};
use metrl_types::{FinishReason, Role, SamplerId, SessionId};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::error::ApiError;
use crate::extract::{
    ApiJson, ApiPath, MAX_ENTITY_METADATA_BYTES, OptionalApiJson, Org, check_metadata_limit,
};
use crate::tinker_public;

/// Stops one request may name; each one costs a check per generated token.
const MAX_STOPS: usize = 64;

/// Larger `/asample` request bodies get 413; raised above Axum's 2 MiB default
/// so dense `target_prompt_logprobs` matrices up to `MAX_DENSE_TARGET_CELLS`
/// fit.
pub(crate) const MAX_BODY: usize = 32 << 20;

/// Maximum tags a session may carry and maximum bytes per tag.
const MAX_SESSION_TAGS: usize = 32;
const MAX_TAG_BYTES: usize = 128;
const MAX_DISPLAY_NAME_BYTES: usize = 256;
const MAX_SDK_VERSION_BYTES: usize = 128;
const MAX_FINISH_DETAIL_BYTES: usize = 1024;

/// Maximum top-k or alternative-token width per position.
const MAX_TOPK: u32 = 1024;

/// Maximum prompt-side or sample-side logprob/draw cells (`len(prompt) * k`,
/// `num_samples * max_tokens * topk_sample_logprobs`, or scored target
/// entries) in one request.
const MAX_PROMPT_CELLS: usize = 1_000_000;

/// Maximum total cells (including `-1` pads) in a dense
/// `target_prompt_logprobs` matrix.
const MAX_DENSE_TARGET_CELLS: usize = 2_000_000;

/// With `parallel_fwdbwd_chunks` the SDK sends a split call's first chunk
/// last, so 64 later chunks waiting for it would leave it rejected by the
/// pending limit forever.
pub(crate) async fn config(_: Org) -> Json<Value> {
    Json(json!({
        "use_pyqwest_transport": false,
        "parallel_fwdbwd_chunks": false,
        "proto_compress_fwdbwd": true,
        "sample_use_retrieve_futures": true,
        "sample_join_sampling_session": true,
    }))
}

/// Enables explicit `cancel_future` on abandoned sampling futures.
pub(crate) async fn dynamic_config(_: Org) -> Json<Value> {
    Json(json!({"sample_cancel_enabled": true}))
}

#[derive(Default, Deserialize)]
pub(crate) struct CreateSession {
    #[serde(default)]
    tags: Vec<String>,
    user_metadata: Option<BTreeMap<String, String>>,
    #[serde(default)]
    sdk_version: String,
    display_name: Option<String>,
}

pub(crate) async fn create_session(
    Org(org): Org, State(sessions): State<Sessions>,
    OptionalApiJson(request): OptionalApiJson<CreateSession>,
) -> Result<Json<Value>, ApiError> {
    if request.tags.len() > MAX_SESSION_TAGS
        || request.tags.iter().any(|tag| tag.len() > MAX_TAG_BYTES)
    {
        return Err(Report::new(ServerError::invalid(
            "tags may hold at most 32 entries of at most 128 bytes each",
        ))
        .into());
    }
    if request.sdk_version.len() > MAX_SDK_VERSION_BYTES {
        return Err(Report::new(ServerError::invalid(
            "sdk_version may hold at most 128 bytes",
        ))
        .into());
    }
    let display_name = request.display_name.filter(|name| !name.is_empty());
    if display_name
        .as_ref()
        .is_some_and(|name| name.len() > MAX_DISPLAY_NAME_BYTES)
    {
        return Err(Report::new(ServerError::invalid(
            "display_name may hold at most 256 bytes",
        ))
        .into());
    }
    let user_metadata = request.user_metadata.unwrap_or_default();
    check_metadata_limit(&user_metadata, MAX_ENTITY_METADATA_BYTES)?;
    let meta = NewSessionMeta {
        tags: request.tags,
        display_name,
        user_metadata,
        sdk_version: request.sdk_version,
    };
    let id = sessions.create(&org, &meta).await?;
    Ok(Json(json!({"session_id": id, "type": "create_session"})))
}

#[derive(Deserialize)]
pub(crate) struct Heartbeat {
    session_id: SessionId,
}

pub(crate) async fn heartbeat(
    Org(org): Org, State(sessions): State<Sessions>, ApiJson(request): ApiJson<Heartbeat>,
) -> Result<Json<Value>, ApiError> {
    sessions.heartbeat(&org, request.session_id).await?;
    Ok(Json(json!({"type": "session_heartbeat"})))
}

#[derive(Default, Deserialize)]
pub(crate) struct FinishSession {
    reason: Option<FinishReasonBody>,
    detail: Option<String>,
}

#[derive(Deserialize)]
struct FinishReasonBody {
    #[serde(rename = "type")]
    kind: String,
}

/// `ServiceClient.close` finishes its session and records its first-wins
/// client finish reason and detail.
pub(crate) async fn finish_session(
    Org(org): Org, State(sessions): State<Sessions>, ApiPath(id): ApiPath<SessionId>,
    OptionalApiJson(request): OptionalApiJson<FinishSession>,
) -> Result<Json<Value>, ApiError> {
    let reason = match request.reason {
        None => None,
        Some(body) => {
            Some(FinishReason::parse(&body.kind).ok_or_else(|| {
                Report::new(ServerError::invalid(
                    "finish reason type must be success, errored, or interrupted",
                ))
            })?)
        }
    };
    if reason.is_none() && request.detail.is_some() {
        return Err(Report::new(ServerError::invalid(
            "finish detail requires a finish reason",
        ))
        .into());
    }
    if request
        .detail
        .as_ref()
        .is_some_and(|detail| detail.len() > MAX_FINISH_DETAIL_BYTES)
    {
        return Err(Report::new(ServerError::invalid(
            "finish detail may hold at most 1024 bytes",
        ))
        .into());
    }
    sessions
        .finish(&org, id, reason, request.detail.as_deref())
        .await?;
    Ok(Json(json!({})))
}

#[derive(Deserialize)]
pub(crate) struct CreateSampler {
    session_id: SessionId,
    sampling_session_seq_id: u64,
    base_model: Option<String>,
    model_path: Option<String>,
}

pub(crate) async fn create_sampler(
    Org(org): Org, State(service): State<Sampling>, ApiJson(request): ApiJson<CreateSampler>,
) -> Result<Json<Value>, ApiError> {
    // The checkpoint names its base, so `base_model` is ignored with a path.
    let id = if let Some(path) = request.model_path {
        service
            .create_checkpoint_sampler(
                &org,
                request.session_id,
                request.sampling_session_seq_id,
                &path,
            )
            .await?
    } else {
        let base = request
            .base_model
            .ok_or_else(|| Report::new(ServerError::invalid("base_model is required")))?;
        service
            .create_sampler(
                &org,
                request.session_id,
                request.sampling_session_seq_id,
                &base,
            )
            .await?
    };
    Ok(Json(
        json!({"sampling_session_id": id, "type": "create_sampling_session"}),
    ))
}

#[derive(Deserialize)]
pub(crate) struct JoinSampler {
    sampling_session_id: SamplerId,
}

pub(crate) async fn join_sampler(
    Org(org): Org, State(service): State<Sampling>, ApiJson(request): ApiJson<JoinSampler>,
) -> Result<Json<Value>, ApiError> {
    let client_counter = service
        .join_sampler(&org, request.sampling_session_id)
        .await?;
    Ok(Json(json!({
        "type": "join_sampling_session",
        "client_counter": client_counter,
    })))
}

pub(crate) async fn sampler(
    Org(org): Org, State(service): State<Sampling>, ApiPath(id): ApiPath<String>,
) -> Result<Json<Value>, ApiError> {
    use error_stack::ResultExt;
    let sampler = uuid::Uuid::parse_str(&id)
        .map(SamplerId)
        .change_context_lazy(|| ServerError::invalid("sampler_id must be a UUID"))?;
    let sampler = service.sampler(&org, sampler).await?;
    Ok(Json(json!({
        "sampler_id": id, "base_model": sampler.base, "model_path": sampler.model_path,
    })))
}

pub(crate) async fn capabilities(_: Org, State(service): State<Sampling>) -> Json<Value> {
    let models: Vec<_> = service
        .bases()
        .into_iter()
        .map(|base| {
            json!({
                "model_name": base.name, "max_context_length": base.max_context_length,
                "trainable": base.roles.contains(&Role::Trainer),
                "sampleable": base.roles.contains(&Role::Sampler),
            })
        })
        .collect();
    Json(json!({"supported_models": models}))
}

#[derive(Deserialize)]
pub(crate) struct Sample {
    sampling_session_id: SamplerId,
    seq_id: u64,
    /// Tinker's defaults fill fields left out or null.
    num_samples: Option<u32>,
    prompt: Prompt,
    sampling_params: Params,
    prompt_logprobs: Option<bool>,
    topk_prompt_logprobs: Option<u32>,
    topk_sample_logprobs: Option<u32>,
    target_prompt_logprobs: Option<TargetPromptLogprobsJson>,
    prompt_alt_tokens_k: Option<u32>,
    prompt_logprobs_last_n: Option<u32>,
    record_stability_info: Option<bool>,
}

#[derive(Deserialize)]
struct TargetPromptLogprobsJson {
    data: Vec<i64>,
    dtype: String,
    shape: Option<Vec<usize>>,
    sparse_crow_indices: Option<Vec<i64>>,
    sparse_col_indices: Option<Vec<i64>>,
}

#[derive(Deserialize)]
struct Prompt {
    chunks: Vec<Chunk>,
}

#[derive(Deserialize)]
#[serde(tag = "type")]
enum Chunk {
    #[serde(rename = "encoded_text")]
    EncodedText { tokens: Vec<i32> },
}

#[derive(Deserialize)]
struct Params {
    max_tokens: Option<u32>,
    seed: Option<u64>,
    stop: Option<Stop>,
    temperature: Option<f64>,
    top_k: Option<i32>,
    top_p: Option<f64>,
}

/// Tinker's `stop`: a string, strings, or token ids.
#[derive(Deserialize)]
#[serde(untagged)]
enum Stop {
    String(String),
    Strings(Vec<String>),
    Tokens(Vec<i32>),
}

impl Stop {
    fn into_proto(self) -> worker::Stop {
        match self {
            Self::String(string) => {
                worker::Stop {
                    tokens: Vec::new(),
                    strings: vec![string],
                }
            }
            Self::Strings(strings) => {
                worker::Stop {
                    tokens: Vec::new(),
                    strings,
                }
            }
            Self::Tokens(tokens) => {
                worker::Stop {
                    tokens,
                    strings: Vec::new(),
                }
            }
        }
    }
}

struct BuiltSample {
    sampler: SamplerId,
    seq: u64,
    request: SampleRequest,
    max_tokens: Option<u32>,
}

pub(crate) async fn sample(
    Org(org): Org, State(service): State<Sampling>, ApiJson(request): ApiJson<Sample>,
) -> Result<Json<Value>, ApiError> {
    let BuiltSample {
        sampler,
        seq,
        request,
        max_tokens,
    } = build_sample_request(request)?;
    let num_samples = request.num_samples;
    let id = service
        .sample(&org, sampler, seq, request, max_tokens)
        .await?;
    let sequence_ids: Vec<_> = (0..num_samples).map(|i| format!("{}-{i}", id.0)).collect();
    Ok(Json(
        json!({"request_id": id, "sample_sequence_ids": sequence_ids}),
    ))
}

fn parse_stop(stop: Option<Stop>) -> Result<Option<worker::Stop>, Report<ServerError>> {
    let stop = stop.map(Stop::into_proto);
    if stop.as_ref().is_some_and(|stop| {
        stop.tokens.len() + stop.strings.len() > MAX_STOPS
            || stop.tokens.iter().any(|&t| t < 0)
            || stop.strings.iter().any(String::is_empty)
    }) {
        return Err(Report::new(ServerError::invalid(
            "stop must be at most 64 non-empty strings or nonnegative token ids",
        )));
    }
    Ok(stop)
}

fn check_logprob_limits(
    prompt_len: usize, num_samples: u32, max_tokens: Option<u32>, topk_prompt: u32,
    topk_sample: u32, alt_tokens_k: u32,
) -> Result<(), Report<ServerError>> {
    if topk_prompt > MAX_TOPK
        || topk_sample > MAX_TOPK
        || alt_tokens_k > MAX_TOPK
        || prompt_len.saturating_mul(topk_prompt as usize) > MAX_PROMPT_CELLS
        || max_tokens.is_some_and(|max| {
            (num_samples as usize)
                .saturating_mul(max as usize)
                .saturating_mul(topk_sample as usize)
                > MAX_PROMPT_CELLS
        })
        || prompt_len.saturating_mul(alt_tokens_k as usize) > MAX_PROMPT_CELLS
    {
        return Err(Report::new(ServerError::invalid(
            "top-k or prompt_alt_tokens_k exceeds sampling limits",
        )));
    }
    Ok(())
}

fn build_sample_request(request: Sample) -> Result<BuiltSample, Report<ServerError>> {
    let prompt: Vec<_> = request
        .prompt
        .chunks
        .into_iter()
        .flat_map(|chunk| {
            match chunk {
                Chunk::EncodedText { tokens } => tokens,
            }
        })
        .collect();
    let params = request.sampling_params;
    let num_samples = request.num_samples.unwrap_or(1);
    let max_tokens = params.max_tokens;
    let temperature = params.temperature.unwrap_or(1.0);
    let top_k = params.top_k.unwrap_or(-1);
    let top_p = params.top_p.unwrap_or(1.0);
    if num_samples == 0
        || num_samples > 16
        || max_tokens == Some(0)
        || prompt.is_empty()
        || prompt.iter().any(|&t| t < 0)
        || !temperature.is_finite()
        || temperature < 0.0
        || top_k == 0
        || top_k < -1
        || top_p <= 0.0
        || top_p > 1.0
    {
        return Err(Report::new(ServerError::invalid(
            "invalid sampling limits or parameters",
        )));
    }
    let stop = parse_stop(params.stop)?;
    if request.record_stability_info == Some(true) {
        return Err(Report::new(ServerError::invalid(
            "record_stability_info is not implemented yet",
        )));
    }
    let prompt_logprobs = request.prompt_logprobs.unwrap_or(false);
    let prompt_logprobs_last_n = request.prompt_logprobs_last_n;
    if let Some(last_n) = prompt_logprobs_last_n
        && (!prompt_logprobs || last_n == 0 || (last_n as usize) >= prompt.len())
    {
        return Err(Report::new(ServerError::invalid(
            "prompt_logprobs_last_n requires prompt_logprobs=true and 1 <= n <= len(prompt) - 1",
        )));
    }
    let topk_prompt_logprobs = request.topk_prompt_logprobs.unwrap_or(0);
    let topk_sample_logprobs = request.topk_sample_logprobs.unwrap_or(0);
    let prompt_alt_tokens_k = request.prompt_alt_tokens_k.unwrap_or(0);
    check_logprob_limits(
        prompt.len(),
        num_samples,
        max_tokens,
        topk_prompt_logprobs,
        topk_sample_logprobs,
        prompt_alt_tokens_k,
    )?;
    let target_prompt_logprobs = request
        .target_prompt_logprobs
        .map(|target| parse_target_prompt_logprobs(target, prompt.len()))
        .transpose()?;
    Ok(BuiltSample {
        sampler: request.sampling_session_id,
        seq: request.seq_id,
        request: SampleRequest {
            model_id: String::new(),
            base_model: String::new(),
            prompt,
            num_samples,
            max_tokens: max_tokens.unwrap_or(0),
            seed: params.seed,
            worker_id: String::new(),
            adapter: String::new(),
            temperature,
            top_k,
            top_p,
            stop,
            prompt_logprobs,
            tenant: None,
            topk_prompt_logprobs,
            topk_sample_logprobs,
            prompt_logprobs_last_n,
            target_prompt_logprobs,
            prompt_alt_tokens_k,
            request_id: String::new(),
        },
        max_tokens,
    })
}

fn parse_target_prompt_logprobs(
    target: TargetPromptLogprobsJson, prompt_len: usize,
) -> Result<worker::TargetPromptLogprobs, Report<ServerError>> {
    use error_stack::ResultExt;
    if target.dtype != "int64" {
        return Err(Report::new(ServerError::invalid(
            "target_prompt_logprobs dtype must be int64",
        )));
    }
    let expected_rows = prompt_len.saturating_sub(1);
    let (rows, cols) = match target.shape.as_deref() {
        Some([rows, cols]) if *rows >= 1 && *rows == expected_rows && *cols >= 1 => (*rows, *cols),
        _ => {
            return Err(Report::new(ServerError::invalid(
                "target_prompt_logprobs shape must be [len(prompt) - 1, K] with K >= 1",
            )));
        }
    };
    let rows_u32 = u32::try_from(rows)
        .change_context_lazy(|| ServerError::invalid("target_prompt_logprobs rows exceed limit"))?;
    let cols_u32 = u32::try_from(cols)
        .change_context_lazy(|| ServerError::invalid("target_prompt_logprobs cols exceed limit"))?;
    let mut scored = 0_usize;
    for &token in &target.data {
        if token == -1 {
            continue;
        }
        if token < 0 || token > i64::from(i32::MAX) {
            return Err(Report::new(ServerError::invalid(
                "target_prompt_logprobs token ids must be -1 or nonnegative 32-bit integers",
            )));
        }
        scored += 1;
    }
    if scored == 0 || scored > MAX_PROMPT_CELLS {
        return Err(Report::new(ServerError::invalid(
            "target_prompt_logprobs must request between 1 and 1_000_000 token logprobs",
        )));
    }
    match (target.sparse_crow_indices, target.sparse_col_indices) {
        (Some(crow_indices), Some(col_indices)) => {
            let valid_crow = target.data.len() <= MAX_PROMPT_CELLS
                && crow_indices.len() == rows + 1
                && crow_indices[0] == 0
                && crow_indices.windows(2).all(|pair| pair[0] <= pair[1])
                && usize::try_from(crow_indices[rows]).ok() == Some(target.data.len());
            let valid_col = valid_crow
                && col_indices.len() == target.data.len()
                && crow_indices.windows(2).all(|bounds| {
                    let row = &col_indices[bounds[0] as usize..bounds[1] as usize];
                    row.iter().all(|&col| col >= 0 && (col as usize) < cols)
                        && row.windows(2).all(|pair| pair[0] < pair[1])
                });
            if !valid_col {
                return Err(Report::new(ServerError::invalid(
                    "invalid sparse CSR indices on target_prompt_logprobs",
                )));
            }
            Ok(worker::TargetPromptLogprobs {
                rows: rows_u32,
                cols: cols_u32,
                sparse: true,
                token_ids: target.data,
                crow_indices,
                col_indices,
            })
        }
        (None, None) => {
            if rows.checked_mul(cols) != Some(target.data.len())
                || target.data.len() > MAX_DENSE_TARGET_CELLS
            {
                return Err(Report::new(ServerError::invalid(
                    "dense target_prompt_logprobs length does not match shape",
                )));
            }
            Ok(worker::TargetPromptLogprobs {
                rows: rows_u32,
                cols: cols_u32,
                sparse: false,
                token_ids: target.data,
                crow_indices: Vec::new(),
                col_indices: Vec::new(),
            })
        }
        _ => {
            Err(Report::new(ServerError::invalid(
                "sparse_crow_indices and sparse_col_indices must be set together",
            )))
        }
    }
}

fn encode_topk(topk: worker::TopkLogprobs) -> tinker_public::TopkLogprobs {
    tinker_public::TopkLogprobs {
        token_ids: topk
            .token_ids
            .into_iter()
            .flat_map(i32::to_le_bytes)
            .collect(),
        logprobs: topk
            .logprobs
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect(),
        k: topk.k,
        length: topk.length,
    }
}

fn encode_target_result(target: worker::TargetPromptLogprobsResult) -> tinker_public::Tensor {
    let values: Vec<u8> = target
        .values
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    let encoding = if target.sparse {
        tinker_public::tensor::Encoding::SparseCsr(tinker_public::SparseCsr {
            values,
            crow_indices: target
                .crow_indices
                .into_iter()
                .flat_map(i64::to_le_bytes)
                .collect(),
            col_indices: target
                .col_indices
                .into_iter()
                .flat_map(i64::to_le_bytes)
                .collect(),
        })
    } else {
        tinker_public::tensor::Encoding::Dense(values)
    };
    tinker_public::Tensor {
        encoding: Some(encoding),
        dtype: tinker_public::DType::DtypeFloat32 as i32,
        shape: vec![i64::from(target.rows), i64::from(target.cols)],
    }
}

fn encode_prompt_alt(alt: worker::PromptAltTokens) -> tinker_public::PromptAltTokens {
    let shape = vec![i64::from(alt.rows), i64::from(alt.k)];
    let tokens = tinker_public::Tensor {
        encoding: Some(tinker_public::tensor::Encoding::Dense(
            alt.tokens.into_iter().flat_map(i64::to_le_bytes).collect(),
        )),
        dtype: tinker_public::DType::DtypeInt64 as i32,
        shape: shape.clone(),
    };
    let logprobs = tinker_public::Tensor {
        encoding: Some(tinker_public::tensor::Encoding::Dense(
            alt.logprobs
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect(),
        )),
        dtype: tinker_public::DType::DtypeFloat32 as i32,
        shape,
    };
    tinker_public::PromptAltTokens {
        tokens: Some(tokens),
        logprobs: Some(logprobs),
    }
}

/// The answer for a sample, or `None` while it is pending.
pub(crate) fn response(result: SampleResult) -> Option<Response> {
    use prost::Message;
    match result {
        SampleResult::Pending => None,
        SampleResult::CompleteMetadata { payload_size } => {
            Some(
                Json(json!({
                    "status": "complete_metadata",
                    "response_payload_size": payload_size,
                }))
                .into_response(),
            )
        }
        SampleResult::Failed { category, message } => {
            Some(Json(json!({"error": message, "category": category})).into_response())
        }
        SampleResult::Complete(result) => {
            let result = *result;
            let prompt_logprobs = (!result.prompt_logprobs.is_empty()).then(|| {
                result
                    .prompt_logprobs
                    .into_iter()
                    .flat_map(f32::to_le_bytes)
                    .collect()
            });
            let result = tinker_public::SampleResponse {
                sequences: result
                    .sequences
                    .into_iter()
                    .map(|sequence| {
                        let stop_reason = match sequence.stop_reason() {
                            worker::StopReason::Stop => tinker_public::StopReason::Stop,
                            worker::StopReason::Length => tinker_public::StopReason::Length,
                        };
                        tinker_public::SampledSequence {
                            stop_reason: stop_reason as i32,
                            tokens: sequence
                                .tokens
                                .into_iter()
                                .flat_map(i32::to_le_bytes)
                                .collect(),
                            logprobs: Some(
                                sequence
                                    .logprobs
                                    .into_iter()
                                    .flat_map(f32::to_le_bytes)
                                    .collect(),
                            ),
                            topk_sampled_logprobs: sequence.topk_logprobs.map(encode_topk),
                            ..Default::default()
                        }
                    })
                    .collect(),
                prompt_logprobs,
                topk_prompt_logprobs: result.topk_prompt_logprobs.map(encode_topk),
                target_prompt_logprobs: result.target_prompt_logprobs.map(encode_target_result),
                prompt_alt_tokens: result.prompt_alt_tokens.map(encode_prompt_alt),
                ..Default::default()
            };
            Some(
                (
                    [("content-type", "application/x-protobuf")],
                    result.encode_to_vec(),
                )
                    .into_response(),
            )
        }
    }
}
