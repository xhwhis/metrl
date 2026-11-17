//! A saved adapter in PEFT layout, as samplers load it. A checkpoint is
//! complete only once its `manifest.json` exists, so that file is written last.

use bytes::Bytes;
use error_stack::Report;
use serde::Deserialize;
use serde_json::json;

use crate::{AdapterWeights, WorkerError, safetensors};

const MODEL: &str = "adapter_model.safetensors";
const CONFIG: &str = "adapter_config.json";
const MANIFEST: &str = "manifest.json";

/// One file of a saved checkpoint, named relative to its prefix.
pub(crate) struct File {
    pub(crate) name: &'static str,
    pub(crate) body: Bytes,
}

/// The adapter's files in the order they must be written.
pub(crate) fn files(
    weights: &AdapterWeights, base: &str,
) -> Result<Vec<File>, Report<WorkerError>> {
    // JSON has no NaN or infinity.
    if !weights.alpha.is_finite() {
        return Err(Report::new(WorkerError::Failed)
            .attach(format!("engine returned lora alpha {}", weights.alpha)));
    }
    let config = json!({
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "base_model_name_or_path": base,
        "r": weights.rank,
        "lora_alpha": weights.alpha,
        "target_modules": weights.target_modules,
        "bias": "none",
    });
    let manifest = json!({
        "base": base,
        "lora_rank": weights.rank,
        "alpha": weights.alpha,
        "files": [MODEL, CONFIG],
    });
    Ok(vec![
        File {
            name: MODEL,
            body: safetensors::encode(&weights.tensors),
        },
        File {
            name: CONFIG,
            body: Bytes::from(config.to_string()),
        },
        File {
            name: MANIFEST,
            body: Bytes::from(manifest.to_string()),
        },
    ])
}

#[derive(Deserialize)]
struct Config {
    r: u32,
    lora_alpha: f64,
    target_modules: Vec<String>,
}

/// The adapter saved under `prefix`. Its checkpoint row is committed only
/// after every file was written, so a missing or unreadable file is a failure,
/// not a save still in progress.
pub(crate) async fn load(
    object: &metrl_object::Store, prefix: &str,
) -> Result<AdapterWeights, Report<WorkerError>> {
    use error_stack::ResultExt;
    let get = |name: &str| {
        let key = format!("{prefix}{name}");
        async move { object.get(&key).await.change_context(WorkerError::Failed) }
    };
    let (model, config) = tokio::try_join!(get(MODEL), get(CONFIG))?;
    let config: Config = serde_json::from_slice(&config)
        .change_context(WorkerError::Failed)
        .attach_with(|| format!("parse {prefix}{CONFIG}"))?;
    let tensors = safetensors::decode(&model).attach_with(|| format!("decode {prefix}{MODEL}"))?;
    Ok(AdapterWeights {
        rank: config.r,
        alpha: config.lora_alpha,
        target_modules: config.target_modules,
        tensors,
    })
}
