//! Tinker wire format of forward-backward inputs and outputs.

use std::collections::{BTreeMap, HashMap};

use bytes::Bytes;
use error_stack::Report;

use crate::tinker_public::{self, chunk, provenance_span, tensor};
use crate::{
    DType, Datum, ForwardBackward, ForwardBackwardOutput, LossConfigValue, Tensor, WorkerError,
};

/// Maximum byte length of a provenance `sequence_id` embedded as one object
/// store key segment.
const MAX_SEQUENCE_ID_LEN: usize = 128;

/// One run in `Datum.model_input_spans` referencing either prompt or sampled
/// positions of a previously sampled sequence.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) enum ProvenanceSpan {
    Prompt {
        sequence_id: String,
        offset: usize,
        length: usize,
    },
    Sampled {
        sequence_id: String,
        offset: usize,
        length: usize,
    },
}

impl ProvenanceSpan {
    pub(crate) fn sequence_id(&self) -> &str {
        match self {
            Self::Prompt { sequence_id, .. } | Self::Sampled { sequence_id, .. } => sequence_id,
        }
    }
}

/// Ensures `sequence_id` is safe to embed as a single object key segment under
/// `orgs/{org_id}/routing/`.
pub(crate) fn validate_sequence_id(sequence_id: &str) -> Result<(), Report<WorkerError>> {
    if sequence_id.is_empty()
        || sequence_id.len() > MAX_SEQUENCE_ID_LEN
        || !sequence_id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
    {
        return Err(Report::new(WorkerError::invalid(format!(
            "invalid provenance sequence_id {sequence_id:?}"
        ))));
    }
    Ok(())
}

/// Decoded Tinker `ForwardBackwardRequest` plus per-datum provenance spans
/// resolved from object storage before calling the training engine.
pub(crate) struct DecodedForwardBackward {
    pub(crate) request: ForwardBackward,
    pub(crate) model_input_spans: Vec<Vec<ProvenanceSpan>>,
}

/// The SDK names the output class by this tag.
const OUTPUT_TYPE: &str = "ArrayRecord";

/// Maximum dense size a sparse CSR input tensor may expand to, matching the
/// HTTP body cap so a tiny crafted CSR cannot allocate unbounded memory.
const MAX_SPARSE_DENSE_BYTES: usize = 256 << 20;

/// Decodes the Tinker `ForwardBackwardRequest` a server stored as a task's
/// input. Rejects inputs this worker cannot run as given rather than ignoring
/// part of them, and data longer than `max_context_length` tokens.
pub(crate) fn decode(
    input: &[u8], max_context_length: u32,
) -> Result<DecodedForwardBackward, Report<WorkerError>> {
    use error_stack::ResultExt;
    use prost::Message;
    let request =
        tinker_public::ForwardBackwardRequest::decode(input).change_context_lazy(|| {
            WorkerError::invalid("forward-backward input is not a Tinker request".to_owned())
        })?;
    if !request.head_losses.is_empty() {
        return Err(Report::new(WorkerError::invalid(
            "head_losses are not supported".to_owned(),
        )));
    }
    // Tinker leaves it out only for a request that trains output heads alone.
    let Some(loss_fn) = request.loss_fn else {
        return Err(Report::new(WorkerError::invalid(
            "loss_fn is required".to_owned(),
        )));
    };
    let loss_fn_config = decode_loss_config(request.loss_fn_config, request.loss_fn_config_v2)?;
    let mut sparse_budget = MAX_SPARSE_DENSE_BYTES;
    let mut data = Vec::with_capacity(request.data.len());
    let mut model_input_spans = Vec::with_capacity(request.data.len());
    for (index, datum) in request.data.into_iter().enumerate() {
        let (decoded, spans) = self::datum(index, datum, max_context_length, &mut sparse_budget)?;
        data.push(decoded);
        model_input_spans.push(spans);
    }
    Ok(DecodedForwardBackward {
        request: ForwardBackward {
            data,
            loss_fn,
            loss_fn_config,
            forward_only: request.forward_only,
        },
        model_input_spans,
    })
}

/// Decodes `loss_fn_config` and `loss_fn_config_v2`. The SDK dual-writes
/// numbers to both maps and puts strings only in v2; v2 wins on overlap.
fn decode_loss_config(
    legacy: HashMap<String, f64>, v2: HashMap<String, tinker_public::LossConfigValue>,
) -> Result<BTreeMap<String, LossConfigValue>, Report<WorkerError>> {
    let mut config = BTreeMap::new();
    for (key, value) in legacy {
        if !value.is_finite() {
            return Err(Report::new(WorkerError::invalid(format!(
                "loss_fn_config[{key}]: value must be finite"
            ))));
        }
        config.insert(key, LossConfigValue::Number(value));
    }
    for (key, entry) in v2 {
        let value = match entry.value {
            Some(tinker_public::loss_config_value::Value::Number(number)) => {
                if !number.is_finite() {
                    return Err(Report::new(WorkerError::invalid(format!(
                        "loss_fn_config[{key}]: value must be finite"
                    ))));
                }
                LossConfigValue::Number(number)
            }
            Some(tinker_public::loss_config_value::Value::Text(text)) => {
                LossConfigValue::Text(text)
            }
            None => {
                return Err(Report::new(WorkerError::invalid(format!(
                    "loss_fn_config[{key}]: missing value"
                ))));
            }
        };
        config.insert(key, value);
    }
    Ok(config)
}

fn decode_spans(
    datum_index: usize, field: &str, raw: Vec<tinker_public::ProvenanceSpan>, expected_len: usize,
    max_spans: usize,
) -> Result<Vec<ProvenanceSpan>, Report<WorkerError>> {
    use error_stack::ResultExt;
    if raw.len() > max_spans {
        return Err(Report::new(WorkerError::invalid(format!(
            "data[{datum_index}].{field}: {} provenance spans exceed limit {max_spans}",
            raw.len()
        ))));
    }
    let mut spans = Vec::with_capacity(raw.len());
    let mut covered = 0_usize;
    for entry in raw {
        let parsed = match entry.span {
            Some(provenance_span::Span::PromptTokens(span)) => {
                validate_sequence_id(&span.sequence_id)?;
                let offset = usize::try_from(span.offset).change_context_lazy(|| {
                    WorkerError::invalid(format!(
                        "data[{datum_index}].{field}: provenance offset must be non-negative"
                    ))
                })?;
                let length = usize::try_from(span.length).change_context_lazy(|| {
                    WorkerError::invalid(format!(
                        "data[{datum_index}].{field}: provenance length must be non-negative"
                    ))
                })?;
                covered = covered.checked_add(length).ok_or_else(|| {
                    Report::new(WorkerError::invalid(format!(
                        "data[{datum_index}].{field}: provenance span lengths overflow"
                    )))
                })?;
                (length > 0).then_some(ProvenanceSpan::Prompt {
                    sequence_id: span.sequence_id,
                    offset,
                    length,
                })
            }
            Some(provenance_span::Span::SampledTokens(span)) => {
                validate_sequence_id(&span.sequence_id)?;
                let offset = usize::try_from(span.offset).change_context_lazy(|| {
                    WorkerError::invalid(format!(
                        "data[{datum_index}].{field}: provenance offset must be non-negative"
                    ))
                })?;
                let length = usize::try_from(span.length).change_context_lazy(|| {
                    WorkerError::invalid(format!(
                        "data[{datum_index}].{field}: provenance length must be non-negative"
                    ))
                })?;
                covered = covered.checked_add(length).ok_or_else(|| {
                    Report::new(WorkerError::invalid(format!(
                        "data[{datum_index}].{field}: provenance span lengths overflow"
                    )))
                })?;
                (length > 0).then_some(ProvenanceSpan::Sampled {
                    sequence_id: span.sequence_id,
                    offset,
                    length,
                })
            }
            None => {
                return Err(Report::new(WorkerError::invalid(format!(
                    "data[{datum_index}].{field}: provenance span is missing kind"
                ))));
            }
        };
        if let Some(span) = parsed {
            spans.push(span);
        }
    }
    if covered != expected_len {
        return Err(Report::new(WorkerError::invalid(format!(
            "data[{datum_index}].{field}: provenance spans cover {covered} positions, expected \
             {expected_len}"
        ))));
    }
    Ok(spans)
}

fn datum(
    index: usize, datum: tinker_public::Datum, max_context_length: u32, sparse_budget: &mut usize,
) -> Result<(Datum, Vec<ProvenanceSpan>), Report<WorkerError>> {
    if datum.model_input_spans.is_empty() != datum.loss_fn_input_spans.is_empty() {
        return Err(Report::new(WorkerError::invalid(format!(
            "data[{index}]: model_input_spans and loss_fn_input_spans must be set together"
        ))));
    }
    if !datum.head_loss_fn_inputs.is_empty() {
        return Err(Report::new(WorkerError::invalid(format!(
            "data[{index}]: head_loss_fn_inputs are not supported"
        ))));
    }
    // Checked before allocating tokens or decoding loss inputs, which copy
    // them.
    let mut total = 0_usize;
    for chunk in &datum.model_input {
        match &chunk.chunk {
            Some(chunk::Chunk::EncodedText(text)) => {
                if !text.tokens.len().is_multiple_of(4) {
                    return Err(Report::new(WorkerError::invalid(format!(
                        "data[{index}].model_input: tokens are not int32"
                    ))));
                }
                total = total.saturating_add(text.tokens.len() / 4);
            }
            Some(
                chunk::Chunk::Image(_) | chunk::Chunk::Dmel(_) | chunk::Chunk::ImageAssetPointer(_),
            )
            | None => {
                return Err(Report::new(WorkerError::invalid(format!(
                    "data[{index}].model_input: only encoded text is supported"
                ))));
            }
        }
    }
    if total > max_context_length as usize {
        return Err(Report::new(WorkerError::invalid(format!(
            "data[{index}].model_input holds {total} tokens, above the base's max_context_length \
             {max_context_length}"
        ))));
    }
    let mut tokens = Vec::with_capacity(total);
    for chunk in datum.model_input {
        let Some(chunk::Chunk::EncodedText(text)) = chunk.chunk else {
            unreachable!("every chunk was checked to be encoded text");
        };
        let (bytes, []) = text.tokens.as_chunks::<4>() else {
            unreachable!("every chunk length was checked to be a multiple of 4");
        };
        tokens.extend(bytes.iter().copied().map(i32::from_le_bytes));
    }
    let loss_fn_inputs: BTreeMap<String, Tensor> = datum
        .loss_fn_inputs
        .into_iter()
        .map(|(name, tensor)| {
            self::tensor(tensor, sparse_budget)
                .map(|tensor| (name.clone(), tensor))
                .map_err(|report| {
                    let message = format!(
                        "data[{index}].loss_fn_inputs[{name}]: {}",
                        report.current_context()
                    );
                    report.change_context(WorkerError::invalid(message))
                })
        })
        .collect::<Result<_, _>>()?;
    let model_input_spans = if datum.model_input_spans.is_empty() {
        Vec::new()
    } else {
        let max_spans = (max_context_length as usize).max(1);
        let spans = decode_spans(
            index,
            "model_input_spans",
            datum.model_input_spans,
            total,
            max_spans,
        )?;
        let loss_len = loss_fn_inputs
            .get("target_tokens")
            .and_then(|tensor| tensor.shape().first().copied())
            .unwrap_or(total);
        decode_spans(
            index,
            "loss_fn_input_spans",
            datum.loss_fn_input_spans,
            loss_len,
            max_spans,
        )?;
        spans
    };
    Ok((
        Datum {
            tokens,
            loss_fn_inputs,
            routed_experts: None,
        },
        model_input_spans,
    ))
}

fn tensor(
    tensor: tinker_public::Tensor, sparse_budget: &mut usize,
) -> Result<Tensor, Report<WorkerError>> {
    use error_stack::ResultExt;
    let dtype = match tensor.dtype() {
        tinker_public::DType::DtypeFloat32 => DType::Float32,
        tinker_public::DType::DtypeInt64 => DType::Int64,
        other => {
            return Err(Report::new(WorkerError::invalid(format!(
                "dtype {other:?} is not supported"
            ))));
        }
    };
    let shape = tensor
        .shape
        .iter()
        .map(|dim| usize::try_from(*dim))
        .collect::<Result<Vec<_>, _>>()
        .change_context_lazy(|| WorkerError::invalid("shape is negative".to_owned()))?;
    match tensor.encoding {
        Some(tensor::Encoding::Dense(data)) => {
            // The SDK leaves the shape out of one-dimensional tensors.
            let shape = if shape.is_empty() {
                vec![data.len() / dtype.size()]
            } else {
                shape
            };
            Tensor::new(Bytes::from(data), dtype, shape)
        }
        Some(tensor::Encoding::SparseCsr(csr)) => {
            decode_sparse_csr(&csr, dtype, shape, sparse_budget)
        }
        None => {
            Err(Report::new(WorkerError::invalid(
                "tensor encoding is missing".to_owned(),
            )))
        }
    }
}

/// Densifies a Tinker 2-D `SparseCsr` tensor with zero in unlisted entries,
/// matching `TensorData.from_torch_sparse` with its default `pad_value = 0`.
fn decode_sparse_csr(
    csr: &tinker_public::SparseCsr, dtype: DType, shape: Vec<usize>, sparse_budget: &mut usize,
) -> Result<Tensor, Report<WorkerError>> {
    use error_stack::ResultExt;
    let [rows, cols] = shape.as_slice() else {
        return Err(Report::new(WorkerError::invalid(
            "sparse CSR tensor must be 2-dimensional".to_owned(),
        )));
    };
    let (rows, cols) = (*rows, *cols);
    let elem = dtype.size();
    let Some((dense_bytes, remaining)) = rows
        .checked_mul(cols)
        .and_then(|elems| elems.checked_mul(elem))
        .and_then(|bytes| sparse_budget.checked_sub(bytes).map(|rem| (bytes, rem)))
    else {
        return Err(Report::new(WorkerError::invalid(
            "sparse CSR dense size exceeds limit".to_owned(),
        )));
    };
    let (crow_chunks, crow_rem) = csr.crow_indices.as_chunks::<8>();
    if !crow_rem.is_empty() || rows.checked_add(1) != Some(crow_chunks.len()) {
        return Err(Report::new(WorkerError::invalid(
            "sparse CSR crow_indices length does not match rows + 1".to_owned(),
        )));
    }
    let (col_chunks, col_rem) = csr.col_indices.as_chunks::<8>();
    if !col_rem.is_empty() {
        return Err(Report::new(WorkerError::invalid(
            "sparse CSR col_indices are not int64".to_owned(),
        )));
    }
    let nnz = col_chunks.len();
    if csr.values.len() != nnz.saturating_mul(elem) {
        return Err(Report::new(WorkerError::invalid(
            "sparse CSR values length does not match col_indices".to_owned(),
        )));
    }
    let crow: Vec<usize> = crow_chunks
        .iter()
        .map(|bytes| usize::try_from(i64::from_le_bytes(*bytes)))
        .collect::<Result<_, _>>()
        .change_context_lazy(|| {
            WorkerError::invalid("sparse CSR crow_indices negative".to_owned())
        })?;
    if crow[0] != 0 || crow[rows] != nnz || crow.windows(2).any(|w| w[0] > w[1]) {
        return Err(Report::new(WorkerError::invalid(
            "sparse CSR crow_indices must start at 0, be non-decreasing, and end at nnz".to_owned(),
        )));
    }
    *sparse_budget = remaining;
    // Zero bytes represent 0i64 and 0.0f32 alike.
    let mut dense = vec![0_u8; dense_bytes];
    for (row, bounds) in crow.windows(2).enumerate() {
        let mut prev_col: Option<usize> = None;
        for (offset, col_bytes) in col_chunks[bounds[0]..bounds[1]].iter().enumerate() {
            let col =
                usize::try_from(i64::from_le_bytes(*col_bytes)).change_context_lazy(|| {
                    WorkerError::invalid("sparse CSR column index negative".to_owned())
                })?;
            if col >= cols || prev_col.is_some_and(|prev| col <= prev) {
                return Err(Report::new(WorkerError::invalid(
                    "sparse CSR col_indices must be strictly increasing within each row".to_owned(),
                )));
            }
            prev_col = Some(col);
            let src = (bounds[0] + offset) * elem;
            let dst = (row * cols + col) * elem;
            dense[dst..dst + elem].copy_from_slice(&csr.values[src..src + elem]);
        }
    }
    Tensor::new(Bytes::from(dense), dtype, shape)
}

/// Encodes `output` as a Tinker `ForwardBackwardOutput`. Every datum must have
/// the same field names; contiguous runs whose fields share dtypes and trailing
/// shapes batch into one `ArrayRecord`, so variable-K 2-D outputs emit one
/// rectangular record per run.
pub(crate) fn encode(output: ForwardBackwardOutput) -> Result<Bytes, Report<WorkerError>> {
    use prost::Message;
    let invalid = |reason: String| {
        Report::new(WorkerError::failed()).attach(format!("engine output cannot batch: {reason}"))
    };
    if let Some(key) = output
        .metrics
        .keys()
        .find(|key| key.split(':').count() != 2)
    {
        return Err(invalid(format!("metric {key} is not name:reduction")));
    }
    let names: Vec<String> = output
        .loss_fn_outputs
        .first()
        .map_or_else(Vec::new, |first| first.keys().cloned().collect());
    if let Some(index) = output
        .loss_fn_outputs
        .iter()
        .position(|fields| !fields.keys().eq(names.iter()))
    {
        return Err(invalid(format!(
            "datum {index} has other fields than datum 0"
        )));
    }
    let records = output
        .loss_fn_outputs
        .chunk_by(|left, right| same_layout(&names, left, right))
        .map(|chunk| array_record(&names, chunk))
        .collect::<Result<Vec<_>, _>>()?;
    let encoded = tinker_public::ForwardBackwardOutput {
        loss_fn_output_type: OUTPUT_TYPE.to_owned(),
        loss_fn_outputs: records,
        metrics: output.metrics.into_iter().collect(),
        // Requests with head losses fail before an engine runs them.
        head_outputs: Vec::new(),
    };
    Ok(Bytes::from(encoded.encode_to_vec()))
}

fn same_layout(
    names: &[String], left: &BTreeMap<String, Tensor>, right: &BTreeMap<String, Tensor>,
) -> bool {
    names.iter().all(|name| {
        let (a, b) = (&left[name], &right[name]);
        // A scalar and a 1-D tensor both have an empty trailing shape.
        a.dtype() == b.dtype()
            && a.shape().get(1..).unwrap_or_default() == b.shape().get(1..).unwrap_or_default()
    })
}

fn array_record(
    names: &[String], chunk: &[BTreeMap<String, Tensor>],
) -> Result<tinker_public::ArrayRecord, Report<WorkerError>> {
    let fields = names
        .iter()
        .map(|name| {
            let tensors: Vec<&Tensor> = chunk.iter().map(|fields| &fields[name]).collect();
            let first = tensors[0];
            let trailing = first.shape().get(1..).unwrap_or_default();
            let offsets = tensors.iter().scan(0_i64, |offset, tensor| {
                *offset += tensor.data().len() as i64;
                Some(*offset)
            });
            let dtype = match first.dtype() {
                DType::Float32 => tinker_public::DType::DtypeFloat32,
                DType::Int64 => tinker_public::DType::DtypeInt64,
                DType::BFloat16 | DType::Int16 => {
                    return Err(Report::new(WorkerError::failed()).attach(format!(
                        "engine output cannot batch: field {name} uses unsupported dtype {:?}",
                        first.dtype()
                    )));
                }
            };
            let batched = tinker_public::BatchedTensor {
                data: tensors
                    .iter()
                    .flat_map(|tensor| tensor.data().iter())
                    .copied()
                    .collect(),
                offsets: std::iter::once(0)
                    .chain(offsets)
                    .flat_map(i64::to_le_bytes)
                    .collect(),
                dtype: dtype as i32,
                trailing_shape: trailing.iter().map(|dim| *dim as i64).collect(),
            };
            Ok((name.clone(), batched))
        })
        .collect::<Result<_, _>>()?;
    Ok(tinker_public::ArrayRecord {
        type_tag: OUTPUT_TYPE.to_owned(),
        fields,
        num_datums: chunk.len() as i64,
    })
}

#[cfg(test)]
mod tests {
    use prost::Message;

    use super::*;

    #[test]
    fn encodes_scalar_outputs_as_batched_values() {
        let scalar = |value: f32| {
            Tensor::new(
                Bytes::from(value.to_le_bytes().to_vec()),
                DType::Float32,
                Vec::new(),
            )
            .expect("one float fills a scalar tensor")
        };
        let output = ForwardBackwardOutput {
            loss_fn_outputs: vec![
                BTreeMap::from([(String::from("loss"), scalar(1.0))]),
                BTreeMap::from([(String::from("loss"), scalar(2.0))]),
            ],
            metrics: BTreeMap::new(),
        };

        let encoded = encode(output).expect("scalar fields are valid batched outputs");
        let decoded = tinker_public::ForwardBackwardOutput::decode(encoded)
            .expect("encoded output is valid Tinker protobuf");
        let field = &decoded.loss_fn_outputs[0].fields["loss"];
        assert!(
            field.trailing_shape.is_empty(),
            "scalar outputs have no trailing dimensions"
        );
        assert_eq!(decoded.loss_fn_outputs[0].num_datums, 2);
        assert_eq!(field.data, [0, 0, 128, 63, 0, 0, 0, 64]);
        assert_eq!(
            field.offsets,
            [
                0, 0, 0, 0, 0, 0, 0, 0, 4, 0, 0, 0, 0, 0, 0, 0, 8, 0, 0, 0, 0, 0, 0, 0
            ]
        );
    }

    // Catches chunk decoding breaking across multiple encoded_text chunks or
    // failing to reject misaligned / over-context inputs.
    #[test]
    fn decodes_multi_chunk_tokens_and_rejects_oversized_or_misaligned_inputs() {
        let encoded_chunk = |tokens: &[i32]| {
            tinker_public::Chunk {
                chunk: Some(chunk::Chunk::EncodedText(tinker_public::EncodedTextChunk {
                    tokens: tokens.iter().flat_map(|t| t.to_le_bytes()).collect(),
                })),
            }
        };
        let request = tinker_public::ForwardBackwardRequest {
            model_id: "01960000-0000-7000-8000-000000000010:train:0".to_owned(),
            seq_id: 1,
            data: vec![tinker_public::Datum {
                model_input: vec![encoded_chunk(&[1, 2]), encoded_chunk(&[3, 4, 5])],
                ..Default::default()
            }],
            loss_fn: Some("cross_entropy".to_owned()),
            ..Default::default()
        };
        let bytes = request.encode_to_vec();
        let decoded = decode(&bytes, 5).expect("5 tokens fit max_context_length 5");
        assert_eq!(decoded.request.data[0].tokens, [1, 2, 3, 4, 5]);
        assert!(
            decode(&bytes, 4).is_err(),
            "5 tokens must be rejected when max_context_length is 4"
        );
        let misaligned = tinker_public::ForwardBackwardRequest {
            data: vec![tinker_public::Datum {
                model_input: vec![tinker_public::Chunk {
                    chunk: Some(chunk::Chunk::EncodedText(tinker_public::EncodedTextChunk {
                        tokens: vec![1, 2, 3],
                    })),
                }],
                ..Default::default()
            }],
            loss_fn: Some("cross_entropy".to_owned()),
            ..Default::default()
        };
        assert!(
            decode(&misaligned.encode_to_vec(), 16).is_err(),
            "non-4-byte token chunk must be rejected"
        );
    }

    // Catches loss_fn_config / loss_fn_config_v2 merge bugs, v2 precedence
    // inversions, or accepting NaN/Inf/unset values.
    #[test]
    fn decodes_loss_fn_config_with_v2_precedence_and_rejects_invalid_values() {
        let mut request = tinker_public::ForwardBackwardRequest {
            loss_fn: Some("ppo".to_owned()),
            loss_fn_config: HashMap::from([
                ("clip_low_threshold".to_owned(), 0.7),
                ("legacy_only".to_owned(), 1.5),
            ]),
            loss_fn_config_v2: HashMap::from([
                (
                    "clip_low_threshold".to_owned(),
                    tinker_public::LossConfigValue {
                        value: Some(tinker_public::loss_config_value::Value::Number(0.9)),
                    },
                ),
                (
                    "tag".to_owned(),
                    tinker_public::LossConfigValue {
                        value: Some(tinker_public::loss_config_value::Value::Text(
                            "custom".to_owned(),
                        )),
                    },
                ),
            ]),
            ..Default::default()
        };
        let decoded = decode(&request.encode_to_vec(), 16).expect("valid loss_fn_config");
        assert_eq!(
            decoded.request.loss_fn_config,
            BTreeMap::from([
                (
                    "clip_low_threshold".to_owned(),
                    LossConfigValue::Number(0.9)
                ),
                ("legacy_only".to_owned(), LossConfigValue::Number(1.5)),
                ("tag".to_owned(), LossConfigValue::Text("custom".to_owned())),
            ]),
            "v2 entries must override legacy entries and keep legacy-only keys"
        );

        request.loss_fn_config_v2.insert(
            "bad".to_owned(),
            tinker_public::LossConfigValue {
                value: Some(tinker_public::loss_config_value::Value::Number(f64::NAN)),
            },
        );
        assert!(
            decode(&request.encode_to_vec(), 16).is_err(),
            "non-finite config number must be rejected"
        );

        request.loss_fn_config_v2.insert(
            "bad".to_owned(),
            tinker_public::LossConfigValue { value: None },
        );
        assert!(
            decode(&request.encode_to_vec(), 16).is_err(),
            "missing LossConfigValue oneof must be rejected"
        );
    }

    // Catches SparseCsr densification indexing bugs, pad-zero errors, or
    // malformed CSR inputs bypassing bounds and OOM checks.
    #[test]
    fn decodes_sparse_csr_tensors_and_rejects_malformed_csr() {
        let i64_bytes = |vals: &[i64]| vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let f32_bytes = |vals: &[f32]| vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let make_csr = |shape: Vec<i64>, crow: &[i64], col: &[i64], vals: &[f32]| {
            tinker_public::Tensor {
                encoding: Some(tensor::Encoding::SparseCsr(tinker_public::SparseCsr {
                    values: f32_bytes(vals),
                    crow_indices: i64_bytes(crow),
                    col_indices: i64_bytes(col),
                })),
                dtype: tinker_public::DType::DtypeFloat32 as i32,
                shape,
            }
        };

        // 3x2 matrix: [[0.25, 0.75], [0.0, 0.0], [0.0, 1.0]]
        let valid = make_csr(vec![3, 2], &[0, 2, 2, 3], &[0, 1, 1], &[0.25, 0.75, 1.0]);
        let mut budget = MAX_SPARSE_DENSE_BYTES;
        let dense = tensor(valid, &mut budget).expect("valid sparse CSR densifies");
        assert_eq!(dense.shape(), &[3, 2], "dense shape matches CSR shape");
        let floats: Vec<f32> = dense
            .data()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        assert_eq!(
            floats,
            [0.25, 0.75, 0.0, 0.0, 0.0, 1.0],
            "unlisted CSR entries must densify to 0.0"
        );

        let dup_col = make_csr(vec![2, 2], &[0, 2, 2], &[1, 1], &[0.5, 0.5]);
        assert!(
            tensor(dup_col, &mut budget).is_err(),
            "duplicate column index in a row must be rejected"
        );
        let oob_col = make_csr(vec![1, 2], &[0, 1], &[2], &[1.0]);
        assert!(
            tensor(oob_col, &mut budget).is_err(),
            "out-of-bounds column index must be rejected"
        );
        let huge = make_csr(vec![100_000, 100_000], &[0], &[], &[]);
        assert!(
            tensor(huge, &mut budget).is_err(),
            "sparse CSR expanding above MAX_SPARSE_DENSE_BYTES must be rejected"
        );

        // Two tensors that individually fit a 32-byte budget must fail when
        // combined across one request so multi-tensor CSR cannot OOM.
        let mut tight = 32;
        let small = make_csr(vec![2, 3], &[0, 0, 0], &[], &[]);
        tensor(small.clone(), &mut tight).expect("first 24-byte CSR fits 32-byte budget");
        assert!(
            tensor(small, &mut tight).is_err(),
            "second 24-byte CSR must exhaust the shared 32-byte request budget"
        );
    }

    // Catches batched output encoding breaking when datums carry different
    // trailing shapes (e.g. variable-K 2-D cross_entropy outputs).
    #[test]
    fn encodes_variable_trailing_shapes_as_multiple_array_records() {
        let mat = |rows: usize, cols: usize, vals: &[f32]| {
            Tensor::new(
                Bytes::from(
                    vals.iter()
                        .flat_map(|v| v.to_le_bytes())
                        .collect::<Vec<_>>(),
                ),
                DType::Float32,
                vec![rows, cols],
            )
            .expect("values fill 2-D tensor")
        };
        let output = ForwardBackwardOutput {
            loss_fn_outputs: vec![
                BTreeMap::from([(String::from("logprobs"), mat(2, 2, &[1.0, 2.0, 3.0, 4.0]))]),
                BTreeMap::from([(String::from("logprobs"), mat(1, 2, &[5.0, 6.0]))]),
                BTreeMap::from([(String::from("logprobs"), mat(1, 3, &[7.0, 8.0, 9.0]))]),
            ],
            metrics: BTreeMap::from([(String::from("loss:sum"), 1.0)]),
        };
        let encoded = encode(output).expect("variable-K outputs encode across records");
        let decoded = tinker_public::ForwardBackwardOutput::decode(encoded)
            .expect("encoded output is valid Tinker protobuf");
        assert_eq!(
            decoded.loss_fn_outputs.len(),
            2,
            "adjacent same-K datums must batch together while different K starts a new record"
        );
        assert_eq!(decoded.loss_fn_outputs[0].num_datums, 2);
        assert_eq!(
            decoded.loss_fn_outputs[0].fields["logprobs"].trailing_shape,
            [2]
        );
        assert_eq!(decoded.loss_fn_outputs[1].num_datums, 1);
        assert_eq!(
            decoded.loss_fn_outputs[1].fields["logprobs"].trailing_shape,
            [3]
        );
    }
}
