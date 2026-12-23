use std::collections::BTreeMap;
use std::sync::Arc;

use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Deserialize, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    Trainer,
    Sampler,
}

/// Which part of the base model a low-rank module adapts, matching Tinker's
/// `train_attn`, `train_mlp`, and `train_unembed` toggles.
#[derive(Clone, Copy, Debug, Deserialize, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum LoraModuleGroup {
    Attn,
    Mlp,
    Unembed,
}

/// Which module groups a model's low-rank adapter adapts.
#[derive(Clone, Copy, Debug, Deserialize, Eq, Hash, PartialEq, Serialize)]
pub struct LoraLayers {
    pub mlp: bool,
    pub attn: bool,
    pub unembed: bool,
}

impl LoraLayers {
    pub const ALL: Self = Self {
        mlp: true,
        attn: true,
        unembed: true,
    };

    pub const fn any(self) -> bool {
        self.mlp || self.attn || self.unembed
    }

    const fn includes(self, group: LoraModuleGroup) -> bool {
        match group {
            LoraModuleGroup::Attn => self.attn,
            LoraModuleGroup::Mlp => self.mlp,
            LoraModuleGroup::Unembed => self.unembed,
        }
    }
}

/// A base model as loaded by a worker.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct Base {
    pub name: String,
    pub revision: String,
    pub arch: String,
    pub tokenizer_id: String,
    pub max_context_length: u32,
    pub max_lora_rank: u32,
    pub roles: Vec<Role>,
    /// The modules an adapter on this base adapts, by the path PEFT names
    /// them by, such as `model.layers.0.self_attn.q_proj`. Shared, as every
    /// copy of a worker's bases holds the same.
    pub lora_modules: Arc<BTreeMap<String, LoraModule>>,
}

impl Base {
    /// Subset of `lora_modules` enabled by `layers`.
    pub fn lora_modules_for(&self, layers: LoraLayers) -> BTreeMap<String, LoraModule> {
        self.lora_modules
            .iter()
            .filter(|(_, module)| layers.includes(module.group))
            .map(|(path, module)| (path.clone(), *module))
            .collect()
    }
}

/// The input and output sizes, layer group, and optional packed-expert count
/// of a module that low-rank adapters adapt: an adapter of rank `r` holds
/// `lora_A` of shape `(r, input)` and `lora_B` of shape `(output, r)` when
/// `num_experts == 0`, or `(num_experts, r, input)` and
/// `(num_experts, output, r)` for a 3-D packed `MoE` expert projection.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct LoraModule {
    pub input_dims: u32,
    pub output_dims: u32,
    pub group: LoraModuleGroup,
    pub num_experts: u32,
}
