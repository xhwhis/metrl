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

use axum::http::{self, HeaderMap};
pub use opentelemetry::Context;
use opentelemetry::propagation::{Extractor, TextMapPropagator};
use opentelemetry::trace::TraceContextExt;
use opentelemetry_sdk::propagation::TraceContextPropagator;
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

/// Links `span` to the caller's span that `headers` name in `traceparent`,
/// if they name one. A request entering the cluster is linked to its caller
/// rather than continuing its trace, so no client decides whether a request
/// is traced or under which trace id.
pub fn link_from_headers(span: &tracing::Span, headers: &HeaderMap) {
    if let Some(linked) = remote(&Headers(headers)) {
        span.add_link(linked.span().span_context().clone());
    }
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
