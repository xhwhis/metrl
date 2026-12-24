//! External weights: signed URLs to download an adapter exported by
//! `save_weights_external` or uploaded from outside, and uploads, which
//! clients put to signed URLs and finish into a checkpoint that
//! `load_weights` reads.

use std::collections::{BTreeMap, BTreeSet};
use std::time::{Duration, Instant};

use bytes::Bytes;
use error_stack::{Report, ResultExt};
use jiff::Timestamp;
use metrl_error::ErrorKind;
use metrl_meta::{Finished, Upload};
use metrl_object::{ADAPTER_CONFIG, ADAPTER_MODEL, MANIFEST, Method};
use metrl_telemetry::metric;
use metrl_types::{
    Base, CheckpointKind, LoraLayers, LoraModule, ModelId, OrgId, RequestId, Role, SessionId,
    UploadId,
};
use safetensors::Dtype;
use safetensors::tensor::Metadata;
use uuid::Uuid;

use crate::error::DATABASE;
use crate::{ServerError, Training, checkpoint, training};

/// How long signed URLs last, and with them an upload.
const URL_TTL: Duration = Duration::from_secs(3600);

/// Unfinished uploads one org may hold at once. Each can hold up to the object
/// store's 5 GiB single-request limit until it finishes or expires.
const MAX_UPLOADS_PER_ORG: u32 = 16;

/// Tinker scales a low-rank update by 32 / rank, and uploads come in its
/// layout.
const TINKER_LORA_ALPHA: f64 = 32.0;

/// The name of the checkpoint a finished upload becomes.
const UPLOADED: &str = "upload";

/// Larger safetensors headers are refused. Adapters of every layer of the
/// largest bases name a few thousand tensors, about 1 MB of header.
const MAX_HEADER_BYTES: u64 = 16 << 20;

/// Why an upload whose tensors do not fit the base is refused.
const UNFIT: &str = "adapter_model.safetensors must hold homogeneous BF16 or F32 lora_A and \
                     lora_B tensors of matching rank and shape for every module the base adapts, \
                     and nothing else";

/// Signed URLs by file name, and when they expire.
pub struct SignedUrls {
    pub urls: BTreeMap<String, String>,
    pub expires: Timestamp,
}

/// An upload started, and where to put its files.
pub struct Started {
    pub id: UploadId,
    pub urls: SignedUrls,
}

fn upload_fresh() -> Duration {
    // Chaos tests shorten the freshness window so staging crosses it in seconds
    // instead of waiting minutes.
    fail::fail_point!("upload_fresh_ms", |arg| {
        arg.and_then(|value| value.parse().ok())
            .map_or(metrl_config::UPLOAD_FRESH, Duration::from_millis)
    });
    metrl_config::UPLOAD_FRESH
}

fn upload_stage_delay() -> Option<Duration> {
    // Chaos tests hold staged files open before `finish_upload.sql` so two
    // callers race or one caller ages past `upload_fresh()`.
    fail::fail_point!("upload_stage_delay_ms", |arg| {
        arg.and_then(|value| value.parse().ok())
            .map(Duration::from_millis)
    });
    None
}

/// An upload copied to its checkpoint prefix, checked, and paired with its
/// config and manifest, ready to record.
struct Staged {
    prefix: String,
    size_bytes: u64,
}

impl Training {
    /// Signed URLs to download the files of the external weights checkpoint
    /// `path` names: the adapter in PEFT layout. Another org's checkpoint is
    /// not found.
    pub async fn external_urls(
        &self, org: &OrgId, path: &str,
    ) -> Result<SignedUrls, Report<ServerError>> {
        self.signs()?;
        let parsed = checkpoint::parse(path)
            .filter(|parsed| parsed.kind == CheckpointKind::External)
            .ok_or_else(|| {
                Report::new(ServerError::invalid(
                    "checkpoint must be external_weights/<name> of a model",
                ))
            })?;
        let checkpoint = checkpoint::by_path(&self.view, &self.store, org, &parsed)
            .await?
            .ok_or_else(|| Report::new(ServerError::not_found()))?;
        // Before signing, so every URL outlasts it.
        let expires = Timestamp::now() + URL_TTL;
        let mut urls = BTreeMap::new();
        for file in [ADAPTER_MODEL, ADAPTER_CONFIG] {
            let url = self
                .object
                .signed_url(
                    Method::GET,
                    &format!("{}{file}", checkpoint.prefix),
                    URL_TTL,
                )
                .await
                .map_err(training::object_store)?;
            urls.insert(file.to_owned(), url.to_string());
        }
        Ok(SignedUrls { urls, expires })
    }

    /// Starts an upload of an adapter of `lora_rank` on `base` adapting
    /// `lora_layers`, which a registered trainer must serve: the signed URL to
    /// put `adapter_model.safetensors` to.
    pub async fn start_upload(
        &self, org: &OrgId, base: &str, lora_rank: u32, lora_layers: LoraLayers,
    ) -> Result<Started, Report<ServerError>> {
        self.signs()?;
        self.trained_base(base, lora_rank, lora_layers)?;
        // As for a named save, which this becomes, before anything is written.
        self.check_storage(org).await?;
        let id = UploadId(Uuid::now_v7());
        let prefix = metrl_object::upload(org, id);
        let expires = Timestamp::now() + URL_TTL;
        let url = self
            .object
            .signed_url(Method::PUT, &format!("{prefix}{ADAPTER_MODEL}"), URL_TTL)
            .await
            .map_err(training::object_store)?;
        let upload = Upload {
            base: base.to_owned(),
            lora_rank,
            lora_layers,
            prefix,
        };
        let inserted = self
            .store
            .insert_upload(org, id, &upload, URL_TTL, MAX_UPLOADS_PER_ORG)
            .await
            .change_context(DATABASE)
            .attach(format!("upload {}", id.0))?;
        if !inserted {
            metrics::counter!(metric::ADMISSION_REJECTED_TOTAL, "kind" => "max_uploads")
                .increment(1);
            return Err(Report::new(ServerError::capacity(
                "the org holds its limit of unfinished uploads",
            )));
        }
        let urls = BTreeMap::from([(ADAPTER_MODEL.to_owned(), url.to_string())]);
        Ok(Started {
            id,
            urls: SignedUrls { urls, expires },
        })
    }

    /// Checks the upload's adapter against the modules the base adapts and
    /// records it as the external weights checkpoint of a new model, which
    /// takes no tasks. Returns its `tinker://` path; a retry returns the same
    /// one.
    pub async fn finish_upload(
        &self, org: &OrgId, id: UploadId,
    ) -> Result<String, Report<ServerError>> {
        let model = ModelId {
            session: SessionId(id.0),
            index: 0,
        };
        let path = checkpoint::format(model, CheckpointKind::External, UPLOADED);
        // Read before the checkpoint: a finish deletes the row in the
        // transaction that records the checkpoint, so once the row is gone a
        // finished upload's checkpoint shows.
        let upload = self
            .store
            .upload(org, id)
            .await
            .change_context(DATABASE)
            .attach(format!("upload {}", id.0))?;
        let Some(upload) = upload else {
            return if self.upload_finished(org, model).await? {
                Ok(path)
            } else {
                Err(Report::new(ServerError::not_found()))
            };
        };
        // The trainer that serves the base now tells what loads; while none
        // is registered, as across a restart, the SDK retries.
        let base = self
            .workers
            .base(&upload.base, Role::Trainer)
            .ok_or_else(|| {
                Report::new(ServerError::unavailable(
                    "no registered trainer serves the upload's base",
                ))
                .attach(format!("base {}", upload.base))
            })?;
        if upload.lora_rank > base.max_lora_rank {
            return Err(Report::new(ServerError::invalid(
                "lora rank must be between 1 and the base's max_lora_rank",
            ))
            .attach(format!("max_lora_rank {}", base.max_lora_rank)));
        }
        let Some(Staged { prefix, size_bytes }) =
            self.stage_upload(org, id, model, &upload, &base).await?
        else {
            return Ok(path);
        };
        let new = Finished {
            model,
            request: RequestId(Uuid::now_v7()),
            name: UPLOADED,
            path: &path,
            prefix: &prefix,
            size_bytes,
            base: &base,
        };
        let recorded = self
            .store
            .finish_upload(org, id, &new)
            .await
            .change_context(DATABASE)
            .attach(format!("upload {}", id.0))?;
        if recorded {
            return Ok(path);
        }
        // Another call finished it first, or it expired; no row names these.
        self.discard(&prefix, &[ADAPTER_MODEL, ADAPTER_CONFIG, MANIFEST])
            .await;
        if self.upload_finished(org, model).await? {
            return Ok(path);
        }
        Err(Report::new(ServerError::not_found()).attach(format!("upload {} expired", id.0)))
    }

    /// Checks storage, copies the uploaded adapter to a fresh prefix, validates
    /// its safetensors contents, and writes its PEFT config and manifest.
    /// Returns `Ok(None)` if a concurrent call already finished the upload.
    async fn stage_upload(
        &self, org: &OrgId, id: UploadId, model: ModelId, upload: &Upload, base: &Base,
    ) -> Result<Option<Staged>, Report<ServerError>> {
        let uploaded = format!("{}{ADAPTER_MODEL}", upload.prefix);
        let Some(size) = self
            .object
            .size(&uploaded)
            .await
            .map_err(training::object_store)?
        else {
            if self.upload_finished(org, model).await? {
                return Ok(None);
            }
            if self.upload_expired(org, id).await? {
                return Err(Report::new(ServerError::not_found())
                    .attach(format!("upload {} expired", id.0)));
            }
            return Err(Report::new(ServerError::invalid(
                "adapter_model.safetensors was not uploaded",
            )));
        };
        let modules = base.lora_modules_for(upload.lora_layers);
        if modules.is_empty() {
            return Err(Report::new(ServerError::invalid(
                "selected LoRA layers match no modules on this base",
            )));
        }
        // Refused before it is copied, and checked again on the copy, which a
        // put since may have changed.
        check_size(size, &modules, upload.lora_rank)?;
        // As for a named save, which this becomes; the upload's size was not
        // known when it started.
        if let Err(report) = self.check_storage(org).await {
            if report.current_context().kind == ErrorKind::InvalidArgument
                && self.upload_finished(org, model).await?
            {
                return Ok(None);
            }
            return Err(report);
        }
        // Copied before it is checked, so a put after the check cannot change
        // what it checked.
        let started = Instant::now();
        let prefix = metrl_object::uploaded(org, model, RequestId(Uuid::now_v7()));
        let copied = format!("{prefix}{ADAPTER_MODEL}");
        if let Err(report) = self
            .object
            .copy(&uploaded, &copied)
            .await
            .map_err(training::object_store)
        {
            if report.current_context().kind == ErrorKind::Internal {
                if self.upload_finished(org, model).await? {
                    return Ok(None);
                }
                if self.upload_expired(org, id).await? {
                    return Err(Report::new(ServerError::not_found())
                        .attach(format!("upload {} expired", id.0)));
                }
            }
            return Err(report);
        }
        let size = match self
            .check_adapter(&copied, upload.lora_rank, &modules)
            .await
        {
            Ok(size) => size,
            Err(report) => {
                self.discard(&prefix, &[ADAPTER_MODEL]).await;
                return Err(report);
            }
        };
        let size_bytes = size
            + self
                .write_config(&prefix, &base.name, &modules, upload.lora_rank)
                .await?;
        if let Some(delay) = upload_stage_delay() {
            tokio::time::sleep(delay).await;
        }
        // Never commit a checkpoint whose staged files may have aged past
        // `sweep.grace` during slow copies or retries.
        if started.elapsed() >= upload_fresh() {
            self.discard(&prefix, &[ADAPTER_MODEL, ADAPTER_CONFIG, MANIFEST])
                .await;
            return Err(Report::new(ServerError::unavailable(
                "upload staging outlasted freshness window",
            ))
            .attach(format!("upload {}", id.0)));
        }
        Ok(Some(Staged { prefix, size_bytes }))
    }

    /// Whether the unfinished upload row has expired or been swept since
    /// `finish_upload` first read it.
    async fn upload_expired(&self, org: &OrgId, id: UploadId) -> Result<bool, Report<ServerError>> {
        let upload = self
            .store
            .upload(org, id)
            .await
            .change_context(DATABASE)
            .attach(format!("upload {}", id.0))?;
        Ok(upload.is_none())
    }

    /// Whether a finish recorded the checkpoint of the upload that becomes
    /// `model`. Its id is the upload's, which alone could name any save of the
    /// org's, as every save's checkpoint takes its request's id.
    async fn upload_finished(
        &self, org: &OrgId, model: ModelId,
    ) -> Result<bool, Report<ServerError>> {
        let id = RequestId(model.session.0);
        let checkpoint = checkpoint::by_id(&self.view, &self.store, org, id).await?;
        Ok(checkpoint.is_some_and(|checkpoint| {
            checkpoint.model == model
                && checkpoint.kind == CheckpointKind::External
                && checkpoint.name.as_deref() == Some(UPLOADED)
        }))
    }

    /// Exports and uploads go through signed URLs, which only S3 stores sign.
    fn signs(&self) -> Result<(), Report<ServerError>> {
        if self.object.signs() {
            Ok(())
        } else {
            Err(Report::new(ServerError::internal(
                "external weights need an S3 object store, which signs URLs",
            )))
        }
    }

    /// Refuses a save into an org whose checkpoints hold its storage limit.
    async fn check_storage(&self, org: &OrgId) -> Result<(), Report<ServerError>> {
        if self
            .store
            .storage_full(org, None)
            .await
            .change_context(DATABASE)
            .attach(format!("org {}", org.0))?
        {
            return Err(Report::new(ServerError::invalid(
                "the org's checkpoints hold its storage limit; delete some to upload more",
            )));
        }
        Ok(())
    }

    /// Checks that the file at `key` is a safetensors file of homogeneous BF16
    /// or F32 `lora_A` and `lora_B` of rank `rank` for every module of
    /// `modules` and nothing else, in PEFT layout. Returns its size.
    async fn check_adapter(
        &self, key: &str, rank: u32, modules: &BTreeMap<String, LoraModule>,
    ) -> Result<u64, Report<ServerError>> {
        let not_safetensors = || {
            Report::new(ServerError::invalid(
                "adapter_model.safetensors is not a safetensors file",
            ))
        };
        let size = self
            .object
            .size(key)
            .await
            .map_err(training::object_store)?
            .ok_or_else(|| Report::new(ServerError::internal("copied upload is missing")))?;
        check_size(size, modules, rank)?;
        let length = self
            .object
            .get_range(key, 0..8)
            .await
            .map_err(training::object_store)?;
        let length = u64::from_le_bytes(length.as_ref().try_into().map_err(
            |error: std::array::TryFromSliceError| not_safetensors().attach(error.to_string()),
        )?);
        // `check_size` left room for more than the length.
        if length == 0 || length > MAX_HEADER_BYTES || length > size - 8 {
            return Err(not_safetensors().attach(format!("header of {length} bytes")));
        }
        let header = self
            .object
            .get_range(key, 8..8 + length)
            .await
            .map_err(training::object_store)?;
        check_header(&header, size, rank, modules)?;
        Ok(size)
    }

    /// Writes the PEFT config, in Tinker's layout, and then the manifest of
    /// the checked adapter of `rank` on `base_name` under `prefix`. Returns
    /// their size.
    async fn write_config(
        &self, prefix: &str, base_name: &str, modules: &BTreeMap<String, LoraModule>, rank: u32,
    ) -> Result<u64, Report<ServerError>> {
        let target_modules: BTreeSet<String> = modules
            .keys()
            .map(|path| path.rsplit('.').next().unwrap_or(path).to_owned())
            .collect();
        let target_modules: Vec<String> = target_modules.into_iter().collect();
        let config =
            metrl_object::adapter_config(base_name, rank, TINKER_LORA_ALPHA, &target_modules);
        let manifest = metrl_object::adapter_manifest(base_name, rank, TINKER_LORA_ALPHA);
        let size = config.len() as u64 + manifest.len() as u64;
        for (file, body) in [(ADAPTER_CONFIG, config), (MANIFEST, manifest)] {
            self.object
                .put(&format!("{prefix}{file}"), Bytes::from(body))
                .await
                .map_err(training::object_store)?;
        }
        Ok(size)
    }

    /// Deletes files no row names, which sweeps would delete only after the
    /// grace period.
    async fn discard(&self, prefix: &str, files: &[&str]) {
        for file in files {
            let key = format!("{prefix}{file}");
            if let Err(error) = self.object.delete(&key).await {
                tracing::warn!(?error, "cannot delete an upload's unused copy");
            }
        }
    }
}

/// Checks a safetensors header and total file `size` against the expected
/// homogeneous BF16 or F32 `lora_A` and `lora_B` tensors for `modules` at
/// `rank`.
fn check_header(
    header: &[u8], size: u64, rank: u32, modules: &BTreeMap<String, LoraModule>,
) -> Result<(), Report<ServerError>> {
    let not_safetensors = || {
        Report::new(ServerError::invalid(
            "adapter_model.safetensors is not a safetensors file",
        ))
    };
    let metadata: Metadata = serde_json::from_slice(header)
        .map_err(|error| not_safetensors().attach(error.to_string()))?;
    let tensors = metadata.tensors();
    let rank = rank as usize;
    let mut expected_dtype: Option<Dtype> = None;
    for (path, module) in modules {
        let input = module.input_dims as usize;
        let output = module.output_dims as usize;
        let (ndim, a_shape, b_shape) = if module.num_experts > 0 {
            let experts = module.num_experts as usize;
            (3, [experts, rank, input], [experts, output, rank])
        } else {
            (2, [rank, input, 0], [output, rank, 0])
        };
        for (suffix, shape) in [("lora_A", &a_shape[..ndim]), ("lora_B", &b_shape[..ndim])] {
            let name = format!("base_model.model.{path}.{suffix}.weight");
            let Some(info) = tensors.get(&name) else {
                return Err(Report::new(ServerError::invalid(UNFIT))
                    .attach(format!("missing {name} of shape {shape:?}")));
            };
            if !matches!(info.dtype, Dtype::BF16 | Dtype::F32) {
                return Err(Report::new(ServerError::invalid(UNFIT)).attach(format!(
                    "{name} has dtype {:?}, expected BF16 or F32",
                    info.dtype
                )));
            }
            let dtype = *expected_dtype.get_or_insert(info.dtype);
            if info.dtype != dtype || info.shape != shape {
                return Err(Report::new(ServerError::invalid(UNFIT))
                    .attach(format!("{name} must be {dtype:?} of shape {shape:?}")));
            }
        }
    }
    if tensors.len() != 2 * modules.len() {
        return Err(Report::new(ServerError::invalid(UNFIT)).attach(format!(
            "{} tensors, not {}",
            tensors.len(),
            2 * modules.len()
        )));
    }
    // Safetensors checked that the tensors' offsets tile their data.
    let header_len = header.len() as u64;
    if size.checked_sub(8 + header_len) != Some(metadata.data_len() as u64) {
        return Err(not_safetensors().attach("tensor data does not fill the file"));
    }
    Ok(())
}

/// The tensors' size follows from the base and rank (homogeneous BF16 or F32),
/// so a file of another size is refused before anything reads it, or a trainer
/// loads it.
fn check_size(
    size: u64, modules: &BTreeMap<String, LoraModule>, rank: u32,
) -> Result<(), Report<ServerError>> {
    let elems: u128 = modules
        .values()
        .map(|module| {
            let experts = u128::from(module.num_experts.max(1));
            experts
                * u128::from(rank)
                * (u128::from(module.input_dims) + u128::from(module.output_dims))
        })
        .sum();
    // The shortest header, `{}`, takes 2 bytes.
    let fits = |elem_bytes: u128| {
        u128::from(size)
            .checked_sub(8 + elem_bytes * elems)
            .is_some_and(|header| (2..=u128::from(MAX_HEADER_BYTES)).contains(&header))
    };
    if fits(2) || fits(4) {
        Ok(())
    } else {
        Err(Report::new(ServerError::invalid(UNFIT)).attach(format!(
            "{size} bytes, expected {} (BF16) or {} (F32) bytes of tensors",
            2 * elems,
            4 * elems
        )))
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use metrl_types::{LoraModule, LoraModuleGroup};
    use safetensors::Dtype;
    use safetensors::tensor::TensorView;

    use super::{check_header, check_size};

    struct TensorSpec {
        name: String,
        dtype: Dtype,
        shape: Vec<usize>,
    }

    fn build_safetensors(specs: &[TensorSpec]) -> (Vec<u8>, u64) {
        let buffers: Vec<Vec<u8>> = specs
            .iter()
            .map(|spec| {
                let elems: usize = spec.shape.iter().product();
                vec![0u8; elems * (spec.dtype.bitsize() / 8)]
            })
            .collect();
        let views: Vec<(&str, TensorView<'_>)> = specs
            .iter()
            .zip(&buffers)
            .map(|(spec, buf)| {
                let view = TensorView::new(spec.dtype, spec.shape.clone(), buf)
                    .expect("test tensor buffer length matches dtype * shape");
                (spec.name.as_str(), view)
            })
            .collect();
        let bytes = safetensors::serialize(views, None).expect("test safetensors serializes");
        let header_len = u64::from_le_bytes(
            bytes[..8]
                .try_into()
                .expect("serialized safetensors starts with 8-byte header length"),
        ) as usize;
        (bytes[8..8 + header_len].to_vec(), bytes.len() as u64)
    }

    fn moe_modules() -> BTreeMap<String, LoraModule> {
        BTreeMap::from([
            (
                "model.layers.0.self_attn.q_proj".to_owned(),
                LoraModule {
                    input_dims: 64,
                    output_dims: 80,
                    group: LoraModuleGroup::Attn,
                    num_experts: 0,
                },
            ),
            (
                "model.layers.0.mlp.experts.gate_up_proj".to_owned(),
                LoraModule {
                    input_dims: 64,
                    output_dims: 96,
                    group: LoraModuleGroup::Mlp,
                    num_experts: 4,
                },
            ),
            (
                "model.layers.0.mlp.experts.down_proj".to_owned(),
                LoraModule {
                    input_dims: 48,
                    output_dims: 64,
                    group: LoraModuleGroup::Mlp,
                    num_experts: 4,
                },
            ),
        ])
    }

    fn valid_specs(
        modules: &BTreeMap<String, LoraModule>, rank: usize, dtype: Dtype,
    ) -> Vec<TensorSpec> {
        let mut specs = Vec::new();
        for (path, module) in modules {
            let input = module.input_dims as usize;
            let output = module.output_dims as usize;
            let (a_shape, b_shape) = if module.num_experts > 0 {
                let experts = module.num_experts as usize;
                (vec![experts, rank, input], vec![experts, output, rank])
            } else {
                (vec![rank, input], vec![output, rank])
            };
            specs.push(TensorSpec {
                name: format!("base_model.model.{path}.lora_A.weight"),
                dtype,
                shape: a_shape,
            });
            specs.push(TensorSpec {
                name: format!("base_model.model.{path}.lora_B.weight"),
                dtype,
                shape: b_shape,
            });
        }
        specs
    }

    fn override_shape(
        modules: &BTreeMap<String, LoraModule>, rank: usize, dtype: Dtype, suffix: &str,
        shape: Vec<usize>,
    ) -> (Vec<u8>, u64) {
        let mut specs = valid_specs(modules, rank, dtype);
        specs
            .iter_mut()
            .find(|spec| spec.name.ends_with(suffix))
            .expect("target tensor exists in valid adapter specs")
            .shape = shape;
        build_safetensors(&specs)
    }

    // Catches 3-D packed MoE upload validation regressions: expert count
    // sizing in `check_size`, homogeneous BF16 and F32 acceptance, 2-D vs 3-D
    // rank/shape mismatches, same-byte-size axis transpositions (`[E, in, r]`
    // vs `[E, r, in]`), 3-D tensor on a 2-D module, mixed or unsupported
    // dtypes, extra tensors, and trailing-byte length mismatches.
    #[test]
    fn check_moe_adapter_size_and_header() {
        let modules = moe_modules();
        let rank = 4u32;

        for dtype in [Dtype::BF16, Dtype::F32] {
            let valid = valid_specs(&modules, rank as usize, dtype);
            let (header, size) = build_safetensors(&valid);
            assert!(
                check_size(size, &modules, rank).is_ok(),
                "valid mixed 2-D + 3-D MoE {dtype:?} adapter size must pass"
            );
            assert!(
                check_header(&header, size, rank, &modules).is_ok(),
                "valid mixed 2-D + 3-D MoE {dtype:?} adapter header must pass"
            );

            // Trailing bytes break file-size parity even with a valid header.
            assert!(
                check_header(&header, size + 4, rank, &modules).is_err(),
                "header check must reject trailing bytes past {dtype:?} tensor data"
            );
        }

        // On BF16 adapters, under-sized tensors drop below the 2-byte floor in
        // `check_size`; on larger bases (> 16 MiB tensors), sizes in the gap
        // between BF16 + MAX_HEADER_BYTES and F32 also fail `check_size`.
        let shape_cases: &[(&str, Vec<usize>, bool, &str)] = &[
            (
                "gate_up_proj.lora_A.weight",
                vec![4, 64, 4],
                true,
                "transposed 3-D MoE lora_A axes",
            ),
            (
                "down_proj.lora_B.weight",
                vec![64, 4],
                false,
                "2-D tensor where 3-D MoE is expected",
            ),
            (
                "gate_up_proj.lora_B.weight",
                vec![2, 96, 4],
                false,
                "far fewer experts than base num_experts",
            ),
            (
                "gate_up_proj.lora_B.weight",
                vec![3, 96, 4],
                true,
                "one fewer expert than base num_experts (masked by header in check_size)",
            ),
            (
                "gate_up_proj.lora_B.weight",
                vec![5, 96, 4],
                true,
                "extra experts beyond base num_experts",
            ),
            (
                "q_proj.lora_A.weight",
                vec![1, 4, 64],
                true,
                "3-D tensor for a 2-D module",
            ),
        ];
        for (suffix, shape, bf16_size_ok, label) in shape_cases {
            let (case_header, case_size) =
                override_shape(&modules, rank as usize, Dtype::BF16, suffix, shape.clone());
            assert_eq!(
                check_size(case_size, &modules, rank).is_ok(),
                *bf16_size_ok,
                "unexpected BF16 check_size outcome for {label}"
            );
            assert!(
                check_header(&case_header, case_size, rank, &modules).is_err(),
                "header check must reject BF16 {label}"
            );
            let (f32_header, f32_size) =
                override_shape(&modules, rank as usize, Dtype::F32, suffix, shape.clone());
            assert!(
                check_header(&f32_header, f32_size, rank, &modules).is_err(),
                "header check must reject F32 {label}"
            );
        }

        // Unexpected extra tensor alongside a complete adapter.
        let mut extra = valid_specs(&modules, rank as usize, Dtype::BF16);
        extra.push(TensorSpec {
            name: "base_model.model.extra.weight".to_owned(),
            dtype: Dtype::BF16,
            shape: vec![1],
        });
        let (x_header, x_size) = build_safetensors(&extra);
        assert!(
            check_header(&x_header, x_size, rank, &modules).is_err(),
            "header check must reject unexpected extra tensors"
        );
    }

    // Catches dtype and large-file size-window regressions: accepting mixed
    // BF16+F32 uploads, accepting unsupported F16 uploads, or letting sizes
    // between the BF16 and F32 windows pass `check_size`.
    #[test]
    fn check_adapter_dtype_and_size_bounds() {
        let modules = moe_modules();
        let rank = 4u32;

        // Mixed BF16 + F32 adapter must be rejected.
        let mut mixed_dtype = valid_specs(&modules, rank as usize, Dtype::F32);
        mixed_dtype
            .iter_mut()
            .find(|s| s.name.ends_with("down_proj.lora_A.weight"))
            .expect("down_proj.lora_A exists")
            .dtype = Dtype::BF16;
        let (m_header, m_size) = build_safetensors(&mixed_dtype);
        assert!(
            check_header(&m_header, m_size, rank, &modules).is_err(),
            "header check must reject mixed F32 and BF16 adapter"
        );

        // Unsupported F16 dtype must be rejected even when homogeneous.
        let f16_specs = valid_specs(&modules, rank as usize, Dtype::F16);
        let (f16_header, f16_size) = build_safetensors(&f16_specs);
        assert!(
            check_header(&f16_header, f16_size, rank, &modules).is_err(),
            "header check must reject F16 adapter"
        );

        // Large-base check_size gap: reject sizes below BF16, between
        // BF16 + MAX_HEADER_BYTES and F32, and above F32 + MAX_HEADER_BYTES.
        let large = BTreeMap::from([(
            "model.layers.0.mlp.experts.gate_up_proj".to_owned(),
            LoraModule {
                input_dims: 4096,
                output_dims: 4096,
                group: LoraModuleGroup::Mlp,
                num_experts: 256,
            },
        )]);
        let large_elems = 256_u64 * 16 * (4096 + 4096);
        let bf16_data = 2 * large_elems;
        let f32_data = 4 * large_elems;
        assert!(
            check_size(bf16_data + 8 + 64, &large, 16).is_ok(),
            "BF16 size must pass"
        );
        assert!(
            check_size(f32_data + 8 + 64, &large, 16).is_ok(),
            "F32 size must pass"
        );
        assert!(
            check_size(bf16_data, &large, 16).is_err(),
            "below BF16 size must fail"
        );
        assert!(
            check_size(bf16_data + 8 + super::MAX_HEADER_BYTES + 1, &large, 16).is_err(),
            "size in gap between BF16 and F32 windows must fail"
        );
        assert!(
            check_size(f32_data + 8 + super::MAX_HEADER_BYTES + 1, &large, 16).is_err(),
            "size above F32 window must fail"
        );
    }
}
