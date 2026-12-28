//! Every key starts with `orgs/{org}/`. The zero-padded seq keeps a model's
//! tasks in log order when listed.

use metrl_types::{Generation, ModelId, OrgId, RequestId, Seq, UploadId};

/// The task's request body, written once by the server that accepted it.
pub fn task_input(org: &OrgId, model: ModelId, seq: Seq, request: RequestId) -> String {
    format!(
        "orgs/{}/tasks/{}/{:020}/{}/input.pb",
        org.0, model, seq.0, request.0
    )
}

/// Resolved `MoE` routing snapshot for a task that references provenance
/// spans, retained alongside [`task_input`] until an auto checkpoint covers
/// `seq` so trainer crash replay survives expiration of
/// `orgs/{org}/routing/{sequence_id}.bin`.
pub fn task_routing(org: &OrgId, model: ModelId, seq: Seq, request: RequestId) -> String {
    format!(
        "orgs/{}/tasks/{}/{:020}/{}/routing.bin",
        org.0, model, seq.0, request.0
    )
}

/// Derives the sibling [`task_routing`] key from a [`task_input`] key.
pub fn task_routing_for_input(input_key: &str) -> Option<String> {
    input_key
        .strip_suffix("/input.pb")
        .map(|prefix| format!("{prefix}/routing.bin"))
}

/// The task's forward-backward output. Each generation writes its own, so a
/// fenced owner never overwrites the output its successor recorded.
pub fn task_output(
    org: &OrgId, model: ModelId, seq: Seq, request: RequestId, generation: Generation,
) -> String {
    format!(
        "orgs/{}/tasks/{}/{:020}/{}/g{}/output.pb",
        org.0, model, seq.0, request.0, generation.0
    )
}

/// The prefix of a `save_weights_for_sampler` call's adapter files. Each
/// generation writes its own, so a fenced owner never overwrites the files its
/// successor recorded.
pub fn sampler_weights(
    org: &OrgId, model: ModelId, request: RequestId, generation: Generation,
) -> String {
    format!(
        "orgs/{}/models/{}/sampler_weights/{}/g{}/",
        org.0, model, request.0, generation.0
    )
}

/// The prefix of a `save_weights` call's training state files. Each
/// generation writes its own, like [`sampler_weights`].
pub fn weights(org: &OrgId, model: ModelId, request: RequestId, generation: Generation) -> String {
    format!(
        "orgs/{}/models/{}/weights/{}/g{}/",
        org.0, model, request.0, generation.0
    )
}

/// The prefix of a `save_weights_external` call's adapter files. Each
/// generation writes its own, like [`sampler_weights`].
pub fn external_weights(
    org: &OrgId, model: ModelId, request: RequestId, generation: Generation,
) -> String {
    format!(
        "orgs/{}/models/{}/external_weights/{}/g{}/",
        org.0, model, request.0, generation.0
    )
}

/// Where clients put an upload's files. Finishing the upload copies them to
/// [`uploaded`], so a put after it cannot change the checkpoint.
pub fn upload(org: &OrgId, upload: UploadId) -> String {
    format!("orgs/{}/uploads/{}/", org.0, upload.0)
}

/// The prefix that the `external_weights_upload_finish` call `request`
/// copies an upload's files to, under the model the upload becomes. Each call
/// copies to its own, so a call that loses a race to another never changes
/// the files of the checkpoint the other recorded.
pub fn uploaded(org: &OrgId, model: ModelId, request: RequestId) -> String {
    format!(
        "orgs/{}/models/{}/external_weights/upload/{}/",
        org.0, model, request.0
    )
}

/// The prefix of the auto checkpoint taken after `seq`. Each generation
/// writes its own, so a fenced owner never overwrites one its successor
/// recorded.
pub fn auto_checkpoint(org: &OrgId, model: ModelId, seq: Seq, generation: Generation) -> String {
    format!(
        "orgs/{}/models/{}/checkpoints/auto/{:020}/g{}/",
        org.0, model, seq.0, generation.0
    )
}

/// Recorded `MoE` routed-expert indices for sampled sequence `sequence_id`
/// (`"{request_id}-{sample_index}"`), written by sampler workers and read by
/// trainer workers resolving `Datum` provenance spans. Unreferenced by
/// Postgres, so sweeps delete it once older than `sweep.grace`.
pub fn routing(org: &OrgId, sequence_id: &str) -> String {
    format!("orgs/{}/routing/{sequence_id}.bin", org.0)
}
