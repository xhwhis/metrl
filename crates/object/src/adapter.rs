//! The files of an adapter checkpoint, as sampler and external weights saves
//! write them and finished uploads hold: the tensors in PEFT layout, PEFT's
//! config, and the manifest, written last, so a checkpoint is complete only
//! once it exists.

use serde_json::json;

/// The tensors, named as PEFT names them.
pub const ADAPTER_MODEL: &str = "adapter_model.safetensors";
pub const ADAPTER_CONFIG: &str = "adapter_config.json";
pub const MANIFEST: &str = "manifest.json";

/// PEFT's config for an adapter of `rank` on `base` that scales by
/// `alpha / rank`.
pub fn adapter_config(base: &str, rank: u32, alpha: f64, target_modules: &[String]) -> String {
    json!({
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "base_model_name_or_path": base,
        "r": rank,
        "lora_alpha": alpha,
        "target_modules": target_modules,
        "bias": "none",
    })
    .to_string()
}

/// The manifest of the same adapter.
pub fn adapter_manifest(base: &str, rank: u32, alpha: f64) -> String {
    json!({
        "base": base,
        "lora_rank": rank,
        "alpha": alpha,
        "files": [ADAPTER_MODEL, ADAPTER_CONFIG],
    })
    .to_string()
}
