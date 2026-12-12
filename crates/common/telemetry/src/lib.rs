//! Logging, metrics, traces, and the system endpoints served on the system
//! port.
//!
//! [`init`] installs the log subscriber, the span exporter when traces are
//! exported, and a Prometheus recorder, spawns the upkeep that drains
//! histograms and the sampler that reports the tokio runtime, and returns the
//! router for `/metrics` and `/live`; [`ready`] adds a process's `/ready`.
//! Metric names are Prometheus-style and labels are limited to `kind`, `role`,
//! and `status`, as the metric constants in [`metric`] spell out. [`trace`]
//! carries trace context between processes. [`probe`] asks a system port for
//! `/live`, for container health checks.

mod error;
mod health;
pub mod metric;
mod setup;
pub mod trace;

pub use error::TelemetryError;
pub use health::probe;
pub use setup::{Telemetry, init, ready};
