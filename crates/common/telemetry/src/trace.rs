//! W3C trace context across HTTP, gRPC, and the task log. While traces are
//! not exported no span has a context, so these carry nothing.
//!
//! A span that may outlive the one it belongs under, such as one spawned to
//! finish after its request is answered or one an engine may keep, takes no
//! tracing parent: a tracing parent stays open until its last child closes,
//! so a long child would hold back its whole trace. It is created with
//! `parent: None` and [`follow`]s the trace context of the span it belongs
//! under instead.

use std::collections::HashMap;

use axum::http::{self, HeaderMap, Method, StatusCode};
use metrl_types::OrgId;
pub use opentelemetry::Context;
use opentelemetry::propagation::{Extractor, TextMapPropagator};
use opentelemetry::trace::TraceContextExt;
use opentelemetry_sdk::propagation::TraceContextPropagator;
use opentelemetry_semantic_conventions as semconv;
use tracing_opentelemetry::OpenTelemetrySpanExt;

const TRACEPARENT: &str = "traceparent";

/// The trace context of the span being run.
pub fn current() -> Context {
    Context::current()
}

/// The current span's W3C `traceparent`, which a task keeps so its owner
/// continues the submitter's trace. `None` while traces are not exported.
pub fn traceparent() -> Option<String> {
    let mut carrier = HashMap::new();
    TraceContextPropagator::new().inject_context(&current(), &mut carrier);
    carrier.remove(TRACEPARENT)
}

/// Makes `span`, which must not have been entered yet, continue the trace at
/// `parent`. A span that may outlive the one it belongs under is created with
/// `parent: None` first, so it has no tracing parent to hold open.
pub fn follow(span: &tracing::Span, parent: &Context) {
    // Fails only when no OpenTelemetry layer sees the span.
    span.set_parent(parent.clone()).ok();
}

/// Makes `span`, which must not have been entered yet, continue the trace
/// that a W3C `traceparent` names.
pub fn set_parent(span: &tracing::Span, traceparent: &str) {
    let carrier = HashMap::from([(TRACEPARENT.to_owned(), traceparent.to_owned())]);
    if let Some(parent) = remote(&carrier) {
        follow(span, &parent);
    }
}

/// Links `span` to the span a W3C `traceparent` names, such as the request
/// that submitted a task this request retries.
pub fn link(span: &tracing::Span, traceparent: &str) {
    let carrier = HashMap::from([(TRACEPARENT.to_owned(), traceparent.to_owned())]);
    if let Some(linked) = remote(&carrier) {
        span.add_link(linked.span().span_context().clone());
    }
}

/// A server span for an HTTP request, starting a trace of its own. A caller's
/// `traceparent` is linked rather than continued, so no client decides whether
/// a request is traced or under which trace id.
pub fn http_span(method: &Method, route: &str, headers: &HeaderMap) -> tracing::Span {
    let span = tracing::info_span!(
        parent: None,
        "request",
        otel.name = %format_args!("{method} {route}"),
        otel.kind = "server",
        otel.status_code = tracing::field::Empty,
    );
    span.set_attribute(
        semconv::trace::HTTP_REQUEST_METHOD,
        method.as_str().to_owned(),
    );
    span.set_attribute(semconv::trace::HTTP_ROUTE, route.to_owned());
    if let Some(linked) = remote(&Headers(headers)) {
        span.add_link(linked.span().span_context().clone());
    }
    span
}

/// Records the response status on an HTTP server span, marking 5xx responses
/// as errors.
pub fn record_http_status(span: &tracing::Span, status: StatusCode) {
    span.set_attribute(
        semconv::trace::HTTP_RESPONSE_STATUS_CODE,
        i64::from(status.as_u16()),
    );
    if status.is_server_error() {
        span.record("otel.status_code", "error");
    }
}

/// Records on the current span, an HTTP request's once its API key is
/// checked, the org the key belongs to as `metrl.org_id`.
pub fn record_org(org: &OrgId) {
    tracing::Span::current().set_attribute("metrl.org_id", org.0.clone());
}

/// A span for a gRPC request that continues the caller's trace. A request
/// without `traceparent` gets none, so calls from processes that do not
/// trace, such as worker registrations, start no trace.
pub fn grpc_span(request: &http::Request<()>) -> tracing::Span {
    let Some(parent) = remote(&Headers(request.headers())) else {
        return tracing::Span::none();
    };
    let span = tracing::info_span!(
        "grpc",
        otel.name = request.uri().path(),
        otel.kind = "server"
    );
    follow(&span, &parent);
    span
}

/// Adds the current span's `traceparent` to each gRPC request it intercepts,
/// so the callee continues the trace.
#[derive(Clone, Copy)]
pub struct Propagate;

impl tonic::service::Interceptor for Propagate {
    fn call(
        &mut self, mut request: tonic::Request<()>,
    ) -> Result<tonic::Request<()>, tonic::Status> {
        // A `traceparent` is hex and dashes, so it is always valid ASCII.
        if let Some(value) = traceparent().and_then(|traceparent| traceparent.parse().ok()) {
            request.metadata_mut().insert(TRACEPARENT, value);
        }
        Ok(request)
    }
}

/// The remote span `carrier` names, as a parent context.
fn remote(carrier: &dyn Extractor) -> Option<Context> {
    let parent = TraceContextPropagator::new().extract(carrier);
    parent.span().span_context().is_valid().then_some(parent)
}

struct Headers<'a>(&'a HeaderMap);

impl Extractor for Headers<'_> {
    fn get(&self, key: &str) -> Option<&str> {
        self.0.get(key).and_then(|value| value.to_str().ok())
    }

    fn keys(&self) -> Vec<&str> {
        self.0.keys().map(http::HeaderName::as_str).collect()
    }
}
