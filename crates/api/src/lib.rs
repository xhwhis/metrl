//! Tinker-compatible HTTP API.

mod error;
mod external;
mod extract;
mod futures;
mod rest;
mod sampling;
mod service;
#[allow(
    clippy::allow_attributes_without_reason,
    clippy::doc_markdown,
    clippy::trivially_copy_pass_by_ref
)]
pub mod tinker_public;
mod training;

pub use service::router;
