//! Tinker `RestClient` listing, lookup, and search endpoints for training runs,
//! checkpoints, and sessions.

use std::collections::BTreeMap;
use std::time::{Duration, SystemTime};

use axum::Json;
use axum::extract::State;
use error_stack::{Report, ResultExt};
use jiff::Timestamp;
use metrl_server::{
    CheckpointCursor, CheckpointRecord, CheckpointSearchQuery, ServerError, SessionCursor,
    SessionSearchQuery, SessionStatus, SessionStatusFilter, SessionSummary, Sessions, Training,
    TrainingRunRecord,
};
use metrl_types::{CheckpointKind, FinishReason, ModelId, OrgId, RequestId, SessionId};
use serde::Deserialize;
use serde_json::{Value, json};
use uuid::Uuid;

use crate::error::ApiError;
use crate::extract::{
    ApiJson, ApiPath, ApiQuery, MAX_ENTITY_METADATA_BYTES, Org, check_metadata_limit,
};

const DEFAULT_RUNS_LIMIT: u32 = 20;
const DEFAULT_CHECKPOINTS_LIMIT: u32 = 100;
const DEFAULT_SESSIONS_LIMIT: u32 = 20;
const DEFAULT_SEARCH_LIMIT: u32 = 50;
const MAX_LIST_LIMIT: u32 = 1000;
const MAX_SEARCH_LIMIT: u32 = 200;
const MAX_OFFSET: u64 = i64::MAX as u64;
const MAX_DISPLAY_NAME_QUERY_BYTES: usize = 256;
const MAX_DISPLAY_NAME_WORDS: usize = 16;
const MAX_OWNER_URNS: usize = 10;
const MAX_BASE_MODELS: usize = 100;

/// Upper bound on cursor timestamps (`9999-12-31T23:59:59Z`) so out-of-range
/// values answer 400 instead of failing in Postgres.
const MAX_CURSOR_EPOCH_SECONDS: i64 = 253_402_300_799;

#[derive(Deserialize)]
pub(crate) struct AccessScopeQuery {
    access_scope: Option<String>,
}

/// Pagination for `GET /training_runs` and `GET /sessions`. `project_id` is
/// ignored because Metrl scopes resources by org with no projects.
#[derive(Deserialize)]
pub(crate) struct ScopedPageQuery {
    limit: Option<u32>,
    offset: Option<u64>,
    access_scope: Option<String>,
}

#[derive(Deserialize)]
pub(crate) struct PageQuery {
    limit: Option<u32>,
    offset: Option<u64>,
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum SearchOwner {
    Own,
    Accessible,
    User { owner_urns: Vec<String> },
}

#[derive(Deserialize)]
struct CheckpointCursorBody {
    last_created_at: String,
    last_checkpoint_uuid: RequestId,
}

/// Request body for `POST /checkpoints/search`. `project_ids` is ignored
/// because Metrl has no projects.
#[derive(Deserialize)]
pub(crate) struct CheckpointSearchBody {
    #[serde(default)]
    user_metadata: BTreeMap<String, String>,
    checkpoint_type: Option<CheckpointKind>,
    owner: Option<SearchOwner>,
    base_models: Option<Vec<String>>,
    limit: Option<u32>,
    cursor: Option<CheckpointCursorBody>,
}

#[derive(Deserialize)]
struct SessionCursorBody {
    last_created_at: String,
    last_session_id: SessionId,
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum SessionStatusQueryBody {
    Active,
    Cancelled,
    Failed,
    ClientFinished { reasons: Option<Vec<String>> },
}

/// Request body for `POST /sessions/search`. `project_ids` is ignored because
/// Metrl has no projects.
#[derive(Deserialize)]
pub(crate) struct SessionSearchBody {
    session_id: Option<String>,
    #[serde(default)]
    user_metadata: BTreeMap<String, String>,
    display_name: Option<String>,
    owner: Option<SearchOwner>,
    statuses: Option<Vec<SessionStatusQueryBody>>,
    limit: Option<u32>,
    cursor: Option<SessionCursorBody>,
}

pub(crate) async fn list_training_runs(
    Org(org): Org, State(training): State<Training>, ApiQuery(query): ApiQuery<ScopedPageQuery>,
) -> Result<Json<Value>, ApiError> {
    check_access_scope(query.access_scope.as_deref())?;
    let limit = check_limit(query.limit.unwrap_or(DEFAULT_RUNS_LIMIT), MAX_LIST_LIMIT)?;
    let offset = check_offset(query.offset.unwrap_or(0))?;
    let page = training.list_training_runs(&org, limit, offset).await?;
    let training_runs = page
        .runs
        .iter()
        .map(training_run_json)
        .collect::<Result<Vec<_>, _>>()?;
    Ok(Json(json!({
        "training_runs": training_runs,
        "cursor": {
            "offset": offset,
            "limit": limit,
            "total_count": page.total_count,
        },
    })))
}

pub(crate) async fn get_training_run(
    Org(org): Org, State(training): State<Training>, ApiPath(id): ApiPath<ModelId>,
    ApiQuery(query): ApiQuery<AccessScopeQuery>,
) -> Result<Json<Value>, ApiError> {
    check_access_scope(query.access_scope.as_deref())?;
    let run = training.training_run(&org, id).await?;
    Ok(Json(training_run_json(&run)?))
}

pub(crate) async fn list_model_checkpoints(
    Org(org): Org, State(training): State<Training>, ApiPath(id): ApiPath<ModelId>,
) -> Result<Json<Value>, ApiError> {
    let checkpoints = training
        .list_model_checkpoints(&org, id)
        .await?
        .iter()
        .map(checkpoint_json)
        .collect::<Result<Vec<_>, _>>()?;
    Ok(Json(json!({
        "checkpoints": checkpoints,
        "cursor": Value::Null,
    })))
}

pub(crate) async fn list_user_checkpoints(
    Org(org): Org, State(training): State<Training>, ApiQuery(query): ApiQuery<PageQuery>,
) -> Result<Json<Value>, ApiError> {
    let limit = check_limit(
        query.limit.unwrap_or(DEFAULT_CHECKPOINTS_LIMIT),
        MAX_LIST_LIMIT,
    )?;
    let offset = check_offset(query.offset.unwrap_or(0))?;
    let page = training.list_user_checkpoints(&org, limit, offset).await?;
    let checkpoints = page
        .checkpoints
        .iter()
        .map(checkpoint_json)
        .collect::<Result<Vec<_>, _>>()?;
    Ok(Json(json!({
        "checkpoints": checkpoints,
        "cursor": {
            "offset": offset,
            "limit": limit,
            "total_count": page.total_count,
        },
    })))
}

pub(crate) async fn search_checkpoints(
    Org(org): Org, State(training): State<Training>,
    ApiJson(request): ApiJson<CheckpointSearchBody>,
) -> Result<Json<Value>, ApiError> {
    let limit = check_limit(
        request.limit.unwrap_or(DEFAULT_SEARCH_LIMIT),
        MAX_SEARCH_LIMIT,
    )?;
    check_metadata_limit(&request.user_metadata, MAX_ENTITY_METADATA_BYTES)?;
    if request
        .base_models
        .as_ref()
        .is_some_and(|models| models.len() > MAX_BASE_MODELS)
    {
        return Err(Report::new(ServerError::invalid(
            "base_models may list at most 100 models",
        ))
        .into());
    }
    let cursor = request
        .cursor
        .map(|cursor| {
            Ok::<_, Report<ServerError>>(CheckpointCursor {
                created_at: parse_cursor_timestamp(&cursor.last_created_at)?,
                id: cursor.last_checkpoint_uuid,
            })
        })
        .transpose()?;
    if !owner_matches_org(request.owner, &org)?
        || request.base_models.as_ref().is_some_and(Vec::is_empty)
    {
        return Ok(Json(json!({"checkpoints": [], "next_cursor": Value::Null})));
    }
    let query = CheckpointSearchQuery {
        user_metadata: request.user_metadata,
        kind: request.checkpoint_type,
        base_models: request.base_models,
        cursor,
        limit,
    };
    let page = training.search_checkpoints(&org, &query).await?;
    let checkpoints = page
        .checkpoints
        .iter()
        .map(checkpoint_json)
        .collect::<Result<Vec<_>, _>>()?;
    let next_cursor = page
        .next_cursor
        .map(|cursor| {
            Ok::<_, Report<ServerError>>(json!({
                "last_created_at": format_timestamp(cursor.created_at)?,
                "last_checkpoint_uuid": cursor.id,
            }))
        })
        .transpose()?;
    Ok(Json(json!({
        "checkpoints": checkpoints,
        "next_cursor": next_cursor,
    })))
}

pub(crate) async fn list_sessions(
    Org(org): Org, State(sessions): State<Sessions>, ApiQuery(query): ApiQuery<ScopedPageQuery>,
) -> Result<Json<Value>, ApiError> {
    check_access_scope(query.access_scope.as_deref())?;
    let limit = check_limit(
        query.limit.unwrap_or(DEFAULT_SESSIONS_LIMIT),
        MAX_LIST_LIMIT,
    )?;
    let offset = check_offset(query.offset.unwrap_or(0))?;
    let ids = sessions.list(&org, limit, offset).await?;
    Ok(Json(json!({"sessions": ids})))
}

pub(crate) async fn get_session(
    Org(org): Org, State(sessions): State<Sessions>, ApiPath(id): ApiPath<SessionId>,
    ApiQuery(query): ApiQuery<AccessScopeQuery>,
) -> Result<Json<Value>, ApiError> {
    check_access_scope(query.access_scope.as_deref())?;
    let info = sessions.get(&org, id).await?;
    let user_metadata = (!info.user_metadata.is_empty()).then_some(&info.user_metadata);
    Ok(Json(json!({
        "training_run_ids": info.training_run_ids,
        "sampler_ids": info.sampler_ids,
        "user_metadata": user_metadata,
        "display_name": info.display_name,
    })))
}

pub(crate) async fn search_sessions(
    Org(org): Org, State(sessions): State<Sessions>, ApiJson(request): ApiJson<SessionSearchBody>,
) -> Result<Json<Value>, ApiError> {
    let limit = check_limit(
        request.limit.unwrap_or(DEFAULT_SEARCH_LIMIT),
        MAX_SEARCH_LIMIT,
    )?;
    check_metadata_limit(&request.user_metadata, MAX_ENTITY_METADATA_BYTES)?;
    let display_patterns = request
        .display_name
        .as_deref()
        .map(parse_display_name_patterns)
        .transpose()?;
    if request.session_id.as_deref().is_some_and(str::is_empty) {
        return Err(Report::new(ServerError::invalid("session_id must not be empty")).into());
    }
    let parsed_session_id = request
        .session_id
        .as_deref()
        .and_then(|raw| Uuid::parse_str(raw).ok())
        .map(SessionId);
    let require_id_or_name = request.session_id.is_some() || display_patterns.is_some();
    let status_filter = request.statuses.map(parse_statuses).transpose()?;
    let cursor = request
        .cursor
        .map(|cursor| {
            Ok::<_, Report<ServerError>>(SessionCursor {
                created_at: parse_cursor_timestamp(&cursor.last_created_at)?,
                session_id: cursor.last_session_id,
            })
        })
        .transpose()?;
    if !owner_matches_org(request.owner, &org)?
        || (require_id_or_name && parsed_session_id.is_none() && display_patterns.is_none())
    {
        return Ok(Json(json!({"sessions": [], "next_cursor": Value::Null})));
    }
    let query = SessionSearchQuery {
        require_id_or_name,
        session_id: parsed_session_id,
        display_patterns,
        user_metadata: request.user_metadata,
        status_filter,
        cursor,
        limit,
    };
    let page = sessions.search(&org, &query).await?;
    let summaries = page
        .sessions
        .iter()
        .map(session_summary_json)
        .collect::<Result<Vec<_>, _>>()?;
    let next_cursor = page
        .next_cursor
        .map(|cursor| {
            Ok::<_, Report<ServerError>>(json!({
                "last_created_at": format_timestamp(cursor.created_at)?,
                "last_session_id": cursor.session_id,
            }))
        })
        .transpose()?;
    Ok(Json(json!({
        "sessions": summaries,
        "next_cursor": next_cursor,
    })))
}

fn check_access_scope(scope: Option<&str>) -> Result<(), Report<ServerError>> {
    match scope {
        None | Some("owned" | "accessible") => Ok(()),
        Some(_) => {
            Err(Report::new(ServerError::invalid(
                "access_scope must be owned or accessible",
            )))
        }
    }
}

fn check_limit(limit: u32, max: u32) -> Result<u32, Report<ServerError>> {
    if !(1..=max).contains(&limit) {
        return Err(Report::new(ServerError::invalid("limit is out of range"))
            .attach(format!("limit {limit} (1..={max})")));
    }
    Ok(limit)
}

fn check_offset(offset: u64) -> Result<u64, Report<ServerError>> {
    if offset > MAX_OFFSET {
        return Err(Report::new(ServerError::invalid("offset exceeds limit")));
    }
    Ok(offset)
}

fn owner_matches_org(owner: Option<SearchOwner>, org: &OrgId) -> Result<bool, Report<ServerError>> {
    match owner {
        None | Some(SearchOwner::Own | SearchOwner::Accessible) => Ok(true),
        Some(SearchOwner::User { owner_urns }) => {
            if owner_urns.is_empty()
                || owner_urns.len() > MAX_OWNER_URNS
                || owner_urns.iter().any(String::is_empty)
            {
                return Err(Report::new(ServerError::invalid(
                    "owner_urns must contain between 1 and 10 non-empty entries",
                )));
            }
            Ok(owner_urns.iter().any(|urn| urn == &org.0))
        }
    }
}

fn parse_display_name_patterns(raw: &str) -> Result<Vec<String>, Report<ServerError>> {
    if raw.len() > MAX_DISPLAY_NAME_QUERY_BYTES {
        return Err(Report::new(ServerError::invalid(
            "display_name query may hold at most 256 bytes",
        )));
    }
    let patterns: Vec<String> = raw.split_whitespace().map(escape_ilike_word).collect();
    if patterns.is_empty() || patterns.len() > MAX_DISPLAY_NAME_WORDS {
        return Err(Report::new(ServerError::invalid(
            "display_name query must contain between 1 and 16 words",
        )));
    }
    Ok(patterns)
}

fn escape_ilike_word(word: &str) -> String {
    let mut out = String::with_capacity(word.len() + 2);
    out.push('%');
    for ch in word.chars() {
        if matches!(ch, '\\' | '%' | '_') {
            out.push('\\');
        }
        out.push(ch);
    }
    out.push('%');
    out
}

fn parse_statuses(
    statuses: Vec<SessionStatusQueryBody>,
) -> Result<SessionStatusFilter, Report<ServerError>> {
    if statuses.is_empty() {
        return Err(Report::new(ServerError::invalid(
            "statuses must contain at least one entry",
        )));
    }
    let mut active = false;
    let mut finish_reasons = Vec::new();
    let mut push_reason = |reason: FinishReason| {
        if !finish_reasons.contains(&reason) {
            finish_reasons.push(reason);
        }
    };
    for status in statuses {
        match status {
            SessionStatusQueryBody::Active => active = true,
            SessionStatusQueryBody::Cancelled | SessionStatusQueryBody::Failed => {}
            SessionStatusQueryBody::ClientFinished { reasons: None } => {
                push_reason(FinishReason::Success);
                push_reason(FinishReason::Errored);
                push_reason(FinishReason::Interrupted);
            }
            SessionStatusQueryBody::ClientFinished {
                reasons: Some(reasons),
            } => {
                if reasons.is_empty() {
                    return Err(Report::new(ServerError::invalid(
                        "client_finished reasons must not be empty",
                    )));
                }
                for reason in reasons {
                    let parsed = FinishReason::parse(&reason).ok_or_else(|| {
                        Report::new(ServerError::invalid(
                            "client_finished reason must be success, errored, or interrupted",
                        ))
                    })?;
                    push_reason(parsed);
                }
            }
        }
    }
    Ok(SessionStatusFilter {
        active,
        finish_reasons,
    })
}

fn format_timestamp(time: SystemTime) -> Result<String, Report<ServerError>> {
    Timestamp::try_from(time)
        .map(|ts| ts.to_string())
        .change_context_lazy(|| ServerError::internal("timestamp out of range"))
}

fn parse_cursor_timestamp(raw: &str) -> Result<SystemTime, Report<ServerError>> {
    let ts: Timestamp = raw.parse().change_context_lazy(|| {
        ServerError::invalid("cursor last_created_at must be an RFC 3339 timestamp with timezone")
    })?;
    if ts < Timestamp::UNIX_EPOCH || ts.as_second() > MAX_CURSOR_EPOCH_SECONDS {
        return Err(Report::new(ServerError::invalid(
            "cursor last_created_at is out of range",
        )));
    }
    let duration = Duration::new(ts.as_second() as u64, ts.subsec_nanosecond() as u32);
    SystemTime::UNIX_EPOCH.checked_add(duration).ok_or_else(|| {
        Report::new(ServerError::invalid(
            "cursor last_created_at is out of range",
        ))
    })
}

fn checkpoint_json(record: &CheckpointRecord) -> Result<Value, Report<ServerError>> {
    let segment = record.kind.segment();
    let checkpoint_id = format!("{segment}/{}", record.name);
    let tinker_path = format!("tinker://{}/{segment}/{}", record.model, record.name);
    let time = format_timestamp(record.created_at)?;
    let expires_at = record.expires_at.map(format_timestamp).transpose()?;
    let user_metadata = (!record.user_metadata.is_empty()).then_some(&record.user_metadata);
    Ok(json!({
        "checkpoint_id": checkpoint_id,
        "checkpoint_type": record.kind.as_str(),
        "time": time,
        "tinker_path": tinker_path,
        "size_bytes": record.size_bytes,
        "public": false,
        "user_metadata": user_metadata,
        "expires_at": expires_at,
        "base_model": record.base,
    }))
}

fn training_run_json(run: &TrainingRunRecord) -> Result<Value, Report<ServerError>> {
    let last_request_time = format_timestamp(run.last_request_at)?;
    let last_checkpoint = run
        .last_checkpoint
        .as_ref()
        .map(checkpoint_json)
        .transpose()?;
    let last_sampler_checkpoint = run
        .last_sampler_checkpoint
        .as_ref()
        .map(checkpoint_json)
        .transpose()?;
    let user_metadata = (!run.user_metadata.is_empty()).then_some(&run.user_metadata);
    Ok(json!({
        "training_run_id": run.id,
        "base_model": run.base,
        "model_owner": run.org.0,
        "is_lora": true,
        "corrupted": false,
        "lora_rank": run.lora_rank,
        "last_request_time": last_request_time,
        "last_checkpoint": last_checkpoint,
        "last_sampler_checkpoint": last_sampler_checkpoint,
        "user_metadata": user_metadata,
    }))
}

fn session_status_json(status: &SessionStatus) -> Value {
    match status {
        SessionStatus::Active => json!({"type": "active"}),
        SessionStatus::ClientFinished { reason, detail } => {
            json!({
                "type": "client_finished",
                "reason": {"type": reason.as_str()},
                "detail": detail,
            })
        }
    }
}

fn session_summary_json(summary: &SessionSummary) -> Result<Value, Report<ServerError>> {
    let created_at = format_timestamp(summary.created_at)?;
    let status = summary.status.as_ref().map(session_status_json);
    let user_metadata = (!summary.user_metadata.is_empty()).then_some(&summary.user_metadata);
    Ok(json!({
        "session_id": summary.session_id,
        "created_at": created_at,
        "owner": summary.org.0,
        "project_id": "",
        "status": status,
        "checkpoints_count": summary.checkpoints_count,
        "display_name": summary.display_name,
        "user_metadata": user_metadata,
        "checkpoint_storage_bytes": summary.checkpoint_storage_bytes,
    }))
}

#[cfg(test)]
mod tests {
    use super::{escape_ilike_word, format_timestamp, parse_cursor_timestamp};

    #[test]
    fn ilike_escape_quotes_wildcards_and_backslash() {
        assert_eq!(escape_ilike_word(r"run_100%\a"), r"%run\_100\%\\a%");
    }

    #[test]
    fn cursor_timestamp_round_trips_microseconds_and_rejects_naive_or_out_of_range() {
        let raw = "2026-12-13T10:20:30.123456Z";
        let parsed = parse_cursor_timestamp(raw).expect("valid RFC 3339 timestamp");
        assert_eq!(format_timestamp(parsed).expect("format timestamp"), raw);
        assert!(parse_cursor_timestamp("2026-12-13T10:20:30").is_err());
        assert!(parse_cursor_timestamp("1969-12-31T23:59:59Z").is_err());
        assert!(parse_cursor_timestamp("+10000-01-01T00:00:00Z").is_err());
    }
}
