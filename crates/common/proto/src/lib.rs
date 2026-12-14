//! Internal gRPC protocols between servers and workers, generated from
//! `proto/`.

/// Maximum encoded gRPC message size for worker and peer sampling RPCs, sized
/// above Tonic's 4 MiB default so worst-case combined prompt/sample top-k,
/// target logprobs, alt tokens, and long completions fit in one response.
pub const MAX_MESSAGE_BYTES: usize = 64 << 20;

#[allow(
    unused_qualifications,
    clippy::allow_attributes_without_reason,
    clippy::clone_on_ref_ptr,
    clippy::default_trait_access,
    clippy::doc_markdown,
    clippy::too_many_lines,
    clippy::trivially_copy_pass_by_ref
)]
pub mod worker {
    tonic::include_proto!("metrl.worker");
}

#[allow(
    unused_qualifications,
    clippy::allow_attributes_without_reason,
    clippy::clone_on_ref_ptr,
    clippy::default_trait_access,
    clippy::doc_markdown,
    clippy::too_many_lines,
    clippy::trivially_copy_pass_by_ref
)]
pub mod server {
    tonic::include_proto!("metrl.server");
}

#[allow(
    unused_qualifications,
    clippy::allow_attributes_without_reason,
    clippy::clone_on_ref_ptr,
    clippy::default_trait_access,
    clippy::doc_markdown,
    clippy::struct_field_names,
    clippy::too_many_lines,
    clippy::trivially_copy_pass_by_ref
)]
pub mod peer {
    tonic::include_proto!("metrl.peer");
}
