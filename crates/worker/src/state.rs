//! A saved training state: the engine's weights and optimizer tensors, which
//! only a trainer on the same engine and base reads back. A checkpoint is
//! complete only once its `manifest.json` exists, so that file is written last.

use bytes::Bytes;
use error_stack::Report;
use metrl_error::ErrorKind;
use serde_json::json;

use crate::adapter::File;
use crate::{TrainingState, WorkerError, safetensors};

const WEIGHTS: &str = "weights.safetensors";
const OPTIMIZER: &str = "optimizer.safetensors";
const MANIFEST: &str = "manifest.json";

/// The state's files in the order they must be written. Takes `state` by value
/// so `weights` drops before encoding `optimizer`, trimming peak host memory.
pub(crate) fn files(
    mut state: TrainingState, base: &str,
) -> Result<Vec<File>, Report<WorkerError>> {
    let optimizer = state.optimizer.take().ok_or_else(|| {
        Report::new(WorkerError::failed()).attach("engine saved a state without its optimizer")
    })?;
    let manifest = json!({
        "base": base,
        "files": [WEIGHTS, OPTIMIZER],
    });
    let weights_body = safetensors::encode(&state.weights);
    drop(state.weights);
    let optimizer_body = safetensors::encode(&optimizer);
    drop(optimizer);
    Ok(vec![
        File {
            name: WEIGHTS,
            body: weights_body,
        },
        File {
            name: OPTIMIZER,
            body: optimizer_body,
        },
        File {
            name: MANIFEST,
            body: Bytes::from(manifest.to_string()),
        },
    ])
}

/// A file of a checkpoint that a bind starts from. Its row is committed only
/// after every file was written, so a missing file is a failure, not a save
/// still in progress. `Unavailable` only for an object store failure that a
/// retry may get past; a missing or forbidden file is `Failed`, so it cannot
/// block the model behind retries.
pub(crate) async fn fetch(
    object: &metrl_object::Store, key: String,
) -> Result<Bytes, Report<WorkerError>> {
    object.get(&key).await.map_err(|report| {
        let context = match report.current_context().kind {
            ErrorKind::Internal => WorkerError::failed(),
            _ => WorkerError::unavailable(),
        };
        report.change_context(context)
    })
}

/// The state saved under `prefix`, without its optimizer unless `optimizer`,
/// failing as [`fetch`] does.
pub(crate) async fn load(
    object: &metrl_object::Store, prefix: &str, optimizer: bool,
) -> Result<TrainingState, Report<WorkerError>> {
    use error_stack::ResultExt;
    let get = |name: &str| fetch(object, format!("{prefix}{name}"));
    let decode = |file: Bytes, name: &str| {
        safetensors::decode(&file).attach_with(|| format!("decode {prefix}{name}"))
    };
    if optimizer {
        let (weights, optimizer) = tokio::try_join!(get(WEIGHTS), get(OPTIMIZER))?;
        Ok(TrainingState {
            weights: decode(weights, WEIGHTS)?,
            optimizer: Some(decode(optimizer, OPTIMIZER)?),
        })
    } else {
        Ok(TrainingState {
            weights: decode(get(WEIGHTS).await?, WEIGHTS)?,
            optimizer: None,
        })
    }
}
