use axum::Json;
use axum::extract::State;
use axum::response::{IntoResponse, Response};
use error_stack::Report;
use metrl_proto::worker::{self, SampleRequest};
use metrl_server::{SampleResult, Sampling, ServerError, Sessions};
use metrl_types::{Role, SamplerId, SessionId};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::error::ApiError;
use crate::extract::{ApiJson, ApiPath, Org};

/// With `parallel_fwdbwd_chunks` the SDK sends a split call's first chunk
/// last, so 64 later chunks waiting for it would leave it rejected by the
/// pending limit forever.
pub(crate) async fn config(_: Org) -> Json<Value> {
    Json(json!({"use_pyqwest_transport": false, "parallel_fwdbwd_chunks": false}))
}

/// Metrl serves no `cancel_future`, so the SDK's defaults hold; answering
/// spares every client a 404 at creation and every refresh after.
pub(crate) async fn dynamic_config(_: Org) -> Json<Value> {
    Json(json!({}))
}

pub(crate) async fn create_session(
    Org(org): Org, State(sessions): State<Sessions>,
) -> Result<Json<Value>, ApiError> {
    let id = sessions.create(&org).await?;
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

/// `ServiceClient.close` finishes its session. The reason and detail it sends
/// are not kept, since Metrl reports no session status.
pub(crate) async fn finish_session(
    Org(org): Org, State(sessions): State<Sessions>, ApiPath(id): ApiPath<SessionId>,
) -> Result<Json<Value>, ApiError> {
    sessions.finish(&org, id).await?;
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
    target_prompt_logprobs: Option<Value>,
    prompt_alt_tokens_k: Option<u32>,
    prompt_logprobs_last_n: Option<u32>,
    record_stability_info: Option<bool>,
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

/// Stops one request may name; each one costs a check per generated token.
const MAX_STOPS: usize = 64;

pub(crate) async fn sample(
    Org(org): Org, State(service): State<Sampling>, ApiJson(request): ApiJson<Sample>,
) -> Result<Json<Value>, ApiError> {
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
    let max_tokens = params.max_tokens.unwrap_or(16);
    let temperature = params.temperature.unwrap_or(1.0);
    let top_k = params.top_k.unwrap_or(-1);
    let top_p = params.top_p.unwrap_or(1.0);
    if num_samples == 0
        || num_samples > 16
        || max_tokens == 0
        || max_tokens > 256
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
        ))
        .into());
    }
    let stop = params.stop.map(Stop::into_proto);
    if stop.as_ref().is_some_and(|stop| {
        stop.tokens.len() + stop.strings.len() > MAX_STOPS
            || stop.tokens.iter().any(|&t| t < 0)
            || stop.strings.iter().any(String::is_empty)
    }) {
        return Err(Report::new(ServerError::invalid(
            "stop must be at most 64 non-empty strings or nonnegative token ids",
        ))
        .into());
    }
    if request.topk_prompt_logprobs.is_some_and(|k| k > 0)
        || request.topk_sample_logprobs.is_some_and(|k| k > 0)
        || request.target_prompt_logprobs.is_some()
        || request.prompt_alt_tokens_k.is_some_and(|k| k > 0)
        || request.prompt_logprobs_last_n.is_some()
        || request.record_stability_info == Some(true)
    {
        return Err(Report::new(ServerError::invalid(
            "this sampling option is not implemented yet",
        ))
        .into());
    }
    let id = service
        .sample(
            &org,
            request.sampling_session_id,
            request.seq_id,
            SampleRequest {
                model_id: String::new(),
                base_model: String::new(),
                prompt,
                num_samples,
                max_tokens,
                seed: params.seed,
                worker_id: String::new(),
                adapter: String::new(),
                temperature,
                top_k,
                top_p,
                stop,
                prompt_logprobs: request.prompt_logprobs.unwrap_or(false),
                tenant: None,
            },
        )
        .await?;
    let sequence_ids: Vec<_> = (0..num_samples).map(|i| format!("{}-{i}", id.0)).collect();
    Ok(Json(
        json!({"request_id": id, "sample_sequence_ids": sequence_ids}),
    ))
}

/// The answer for a sample, or `None` while it is pending.
pub(crate) fn response(result: SampleResult) -> Option<Response> {
    use prost::Message;
    match result {
        SampleResult::Pending => None,
        SampleResult::Failed { category, message } => {
            Some(Json(json!({"error": message, "category": category})).into_response())
        }
        SampleResult::Complete(result) => {
            let prompt_logprobs = (!result.prompt_logprobs.is_empty()).then(|| {
                result
                    .prompt_logprobs
                    .into_iter()
                    .flat_map(f32::to_le_bytes)
                    .collect()
            });
            let result = crate::tinker_public::SampleResponse {
                sequences: result
                    .sequences
                    .into_iter()
                    .map(|sequence| {
                        let stop_reason = match sequence.stop_reason() {
                            worker::StopReason::Stop => crate::tinker_public::StopReason::Stop,
                            worker::StopReason::Length => crate::tinker_public::StopReason::Length,
                        };
                        crate::tinker_public::SampledSequence {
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
                            ..Default::default()
                        }
                    })
                    .collect(),
                prompt_logprobs,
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
