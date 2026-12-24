use std::collections::BTreeMap;

use metrl_types::LoraModuleGroup;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// Input/output dimensions, layer group (`"attn"`, `"mlp"`, or `"unembed"`),
/// and optional packed-expert count (`0` for 2-D dense modules, positive for
/// 3-D packed `MoE` expert projections) of a module a low-rank adapter adapts.
#[pyclass(frozen, module = "metrl._core")]
pub(crate) struct LoraModule {
    inner: metrl_types::LoraModule,
}

#[pymethods]
impl LoraModule {
    #[new]
    #[pyo3(signature = (input_dims, output_dims, group, *, num_experts = 0))]
    fn new(input_dims: u32, output_dims: u32, group: &str, num_experts: u32) -> PyResult<Self> {
        if input_dims == 0 || output_dims == 0 {
            return Err(PyValueError::new_err(
                "lora module input_dims and output_dims must be positive",
            ));
        }
        let group = match group {
            "attn" => LoraModuleGroup::Attn,
            "mlp" => LoraModuleGroup::Mlp,
            "unembed" => LoraModuleGroup::Unembed,
            _ => {
                return Err(PyValueError::new_err(
                    "lora module group must be 'attn', 'mlp', or 'unembed'",
                ));
            }
        };
        Ok(Self {
            inner: metrl_types::LoraModule {
                input_dims,
                output_dims,
                group,
                num_experts,
            },
        })
    }

    #[getter]
    fn input_dims(&self) -> u32 {
        self.inner.input_dims
    }

    #[getter]
    fn output_dims(&self) -> u32 {
        self.inner.output_dims
    }

    #[getter]
    fn group(&self) -> &'static str {
        match self.inner.group {
            LoraModuleGroup::Attn => "attn",
            LoraModuleGroup::Mlp => "mlp",
            LoraModuleGroup::Unembed => "unembed",
        }
    }

    #[getter]
    fn num_experts(&self) -> u32 {
        self.inner.num_experts
    }
}

/// A base as the engine loaded it. An engine returns one for each configured
/// base; the worker reports them to servers.
#[pyclass(frozen, module = "metrl._core")]
pub(crate) struct Base {
    #[pyo3(get)]
    pub(crate) name: String,
    #[pyo3(get)]
    pub(crate) revision: String,
    #[pyo3(get)]
    pub(crate) arch: String,
    #[pyo3(get)]
    pub(crate) tokenizer_id: String,
    #[pyo3(get)]
    pub(crate) max_context_length: u32,
    #[pyo3(get)]
    pub(crate) max_lora_rank: u32,
    /// Each adapted module's dimensions and layer group, by its PEFT path.
    pub(crate) lora_modules: BTreeMap<String, metrl_types::LoraModule>,
}

#[pymethods]
impl Base {
    /// `revision` identifies the loaded weights; servers reject a different
    /// revision for a name another worker already serves. `lora_modules`
    /// maps the path PEFT names each module an adapter adapts by, such as
    /// `model.layers.0.self_attn.q_proj`, to its [`LoraModule`] descriptor, so
    /// servers check uploaded adapters against them.
    #[new]
    #[pyo3(signature = (
        *, name, revision, arch, tokenizer_id, max_context_length, max_lora_rank, lora_modules
    ))]
    fn new(
        name: String, revision: String, arch: String, tokenizer_id: String,
        max_context_length: u32, max_lora_rank: u32,
        lora_modules: BTreeMap<String, Py<LoraModule>>,
    ) -> PyResult<Self> {
        if max_context_length == 0 {
            return Err(PyValueError::new_err("max_context_length must be positive"));
        }
        if lora_modules.is_empty() || lora_modules.keys().any(String::is_empty) {
            return Err(PyValueError::new_err(
                "lora_modules must name modules of positive sizes",
            ));
        }
        let lora_modules = lora_modules
            .into_iter()
            .map(|(path, module)| (path, module.get().inner))
            .collect();
        Ok(Self {
            name,
            revision,
            arch,
            tokenizer_id,
            max_context_length,
            max_lora_rank,
            lora_modules,
        })
    }

    /// Each adapted module's dimensions and layer group, by its PEFT path.
    #[getter]
    fn lora_modules(&self) -> BTreeMap<String, LoraModule> {
        self.lora_modules
            .iter()
            .map(|(path, module)| (path.clone(), LoraModule { inner: *module }))
            .collect()
    }
}
