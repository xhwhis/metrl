//! Rollout Routing Replay (R3) codec, provenance resolution, and tenant-scoped
//! object store I/O for `MoE` expert indices.
//!
//! Each sampled sequence's routed experts are stored under
//! `orgs/{org_id}/routing/{sequence_id}.bin` with a 20-byte little-endian
//! header (`MRR1`) followed by dense `[total_tokens, num_layers, topk]` `int16`
//! expert ids. When a training task references provenance spans, its resolved
//! batch snapshot (`MRB1`) is also persisted beside `input.pb` as `routing.bin`
//! so trainer crash replay survives expiration of `orgs/{org_id}/routing/`.

use std::collections::{BTreeSet, HashMap};

use bytes::{BufMut, Bytes, BytesMut};
use error_stack::{Report, ResultExt};
use metrl_error::ErrorKind;
use metrl_types::{OrgId, RequestId};
use tokio::task::JoinSet;

use crate::tinker::ProvenanceSpan;
use crate::{DType, Datum, SequenceRouting, Tensor, WorkerError};

const MAGIC: &[u8; 4] = b"MRR1";
const HEADER_LEN: usize = 20;
const BATCH_MAGIC: &[u8; 4] = b"MRB1";
const MAX_CONCURRENT_IO: usize = 16;

#[derive(Clone, Debug, Eq, PartialEq)]
struct RoutingShape {
    num_layers: usize,
    topk: usize,
    num_experts: u16,
}

#[derive(Clone, Debug)]
struct RecordedRouting {
    prompt_len: usize,
    total_tokens: usize,
    shape: RoutingShape,
    /// Dense little-endian `i16` rows of shape `[total_tokens, num_layers,
    /// topk]`.
    data: Bytes,
}

impl RecordedRouting {
    fn row_bytes(&self) -> usize {
        self.shape.num_layers * self.shape.topk * DType::Int16.size()
    }
}

fn map_object_error(report: Report<metrl_object::ObjectError>) -> Report<WorkerError> {
    if report.current_context().kind == ErrorKind::Internal {
        report.change_context(WorkerError::failed())
    } else {
        report.change_context(WorkerError::unavailable())
    }
}

fn valid_header_dims(
    prompt_len: usize, total_tokens: usize, num_layers: usize, topk: usize, num_experts: u16,
) -> bool {
    prompt_len > 0
        && total_tokens > 0
        && total_tokens >= prompt_len - 1
        && num_layers > 0
        && topk > 0
        && num_experts > 0
        && i16::try_from(num_experts).is_ok()
}

/// Encodes one sequence's routed experts into the `MRR1` wire format.
fn encode(prompt_len: usize, routing: &SequenceRouting) -> Result<Bytes, Report<WorkerError>> {
    if routing.experts.dtype() != DType::Int16 {
        return Err(Report::new(WorkerError::failed()).attach(format!(
            "routed_experts must be int16, got {:?}",
            routing.experts.dtype()
        )));
    }
    let [total_tokens, num_layers, topk] = routing.experts.shape() else {
        return Err(Report::new(WorkerError::failed()).attach(format!(
            "routed_experts must be 3-D [tokens, layers, topk], got {:?}",
            routing.experts.shape()
        )));
    };
    let (total_tokens, num_layers, topk) = (*total_tokens, *num_layers, *topk);
    if !valid_header_dims(
        prompt_len,
        total_tokens,
        num_layers,
        topk,
        routing.num_experts,
    ) {
        return Err(Report::new(WorkerError::failed()).attach(format!(
            "invalid routed_experts metadata: total_tokens={total_tokens}, \
             prompt_len={prompt_len}, layers={num_layers}, topk={topk}, \
             num_experts={}",
            routing.num_experts
        )));
    }
    let prompt_u32 = u32::try_from(prompt_len)
        .change_context_lazy(WorkerError::failed)
        .attach("prompt_len exceeds u32")?;
    let total_u32 = u32::try_from(total_tokens)
        .change_context_lazy(WorkerError::failed)
        .attach("total_tokens exceeds u32")?;
    let layers_u16 = u16::try_from(num_layers)
        .change_context_lazy(WorkerError::failed)
        .attach("num_layers exceeds u16")?;
    let topk_u16 = u16::try_from(topk)
        .change_context_lazy(WorkerError::failed)
        .attach("topk exceeds u16")?;
    validate_expert_ids(routing.experts.data(), routing.num_experts)
        .map_err(|msg| Report::new(WorkerError::failed()).attach(msg))?;

    let mut out = BytesMut::with_capacity(HEADER_LEN + routing.experts.data().len());
    out.put_slice(MAGIC);
    out.put_u32_le(prompt_u32);
    out.put_u32_le(total_u32);
    out.put_u16_le(layers_u16);
    out.put_u16_le(topk_u16);
    out.put_u16_le(routing.num_experts);
    out.put_u16_le(0);
    out.put_slice(routing.experts.data());
    Ok(out.freeze())
}

/// Decodes and validates an `MRR1` payload read from object storage.
fn decode(bytes: &Bytes) -> Result<RecordedRouting, Report<WorkerError>> {
    if bytes.len() < HEADER_LEN || &bytes[..4] != MAGIC {
        return Err(Report::new(WorkerError::failed()).attach("corrupt routing replay object"));
    }
    let prompt_len = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]) as usize;
    let total_tokens = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
    let num_layers = u16::from_le_bytes([bytes[12], bytes[13]]) as usize;
    let topk = u16::from_le_bytes([bytes[14], bytes[15]]) as usize;
    let num_experts = u16::from_le_bytes([bytes[16], bytes[17]]);
    if !valid_header_dims(prompt_len, total_tokens, num_layers, topk, num_experts) {
        return Err(
            Report::new(WorkerError::failed()).attach("corrupt routing replay header dimensions")
        );
    }
    let expected_body = total_tokens
        .checked_mul(num_layers)
        .and_then(|n| n.checked_mul(topk))
        .and_then(|n| n.checked_mul(DType::Int16.size()))
        .ok_or_else(|| {
            Report::new(WorkerError::failed()).attach("routing replay payload size overflows")
        })?;
    let body = bytes.slice(HEADER_LEN..);
    if body.len() != expected_body {
        return Err(Report::new(WorkerError::failed()).attach(format!(
            "routing replay payload length {} does not match header ({expected_body} bytes)",
            body.len()
        )));
    }
    validate_expert_ids(&body, num_experts)
        .map_err(|msg| Report::new(WorkerError::failed()).attach(msg))?;
    Ok(RecordedRouting {
        prompt_len,
        total_tokens,
        shape: RoutingShape {
            num_layers,
            topk,
            num_experts,
        },
        data: body,
    })
}

fn validate_expert_ids(data: &[u8], num_experts: u16) -> Result<(), String> {
    let limit = i32::from(num_experts);
    let (chunks, rem) = data.as_chunks::<2>();
    if !rem.is_empty() {
        return Err("routed_experts bytes are not aligned to int16".to_owned());
    }
    for &bytes in chunks {
        let id = i32::from(i16::from_le_bytes(bytes));
        if id < 0 || id >= limit {
            return Err(format!(
                "routed_experts id {id} out of range [0, {num_experts})"
            ));
        }
    }
    Ok(())
}

/// Encodes a batch's resolved per-datum `routed_experts` tensors into an
/// `MRB1` task snapshot retained alongside `input.pb` for crash replay.
fn encode_batch_snapshot(datums: &[Datum]) -> Result<Bytes, Report<WorkerError>> {
    let count = u32::try_from(datums.len())
        .change_context_lazy(WorkerError::failed)
        .attach("datum count exceeds u32")?;
    let body_bytes: usize = datums
        .iter()
        .map(|d| d.routed_experts.as_ref().map_or(1, |t| 9 + t.data().len()))
        .sum();
    let mut out = BytesMut::with_capacity(8 + body_bytes);
    out.put_slice(BATCH_MAGIC);
    out.put_u32_le(count);
    for datum in datums {
        let Some(tensor) = &datum.routed_experts else {
            out.put_u8(0);
            continue;
        };
        let [tokens, layers, topk] = tensor.shape() else {
            return Err(
                Report::new(WorkerError::failed()).attach("resolved routing tensor must be 3-D")
            );
        };
        let tokens_u32 = u32::try_from(*tokens)
            .change_context_lazy(WorkerError::failed)
            .attach("datum routing tokens exceed u32")?;
        let layers_u16 = u16::try_from(*layers)
            .change_context_lazy(WorkerError::failed)
            .attach("datum routing layers exceed u16")?;
        let topk_u16 = u16::try_from(*topk)
            .change_context_lazy(WorkerError::failed)
            .attach("datum routing topk exceeds u16")?;
        out.put_u8(1);
        out.put_u32_le(tokens_u32);
        out.put_u16_le(layers_u16);
        out.put_u16_le(topk_u16);
        out.put_slice(tensor.data());
    }
    Ok(out.freeze())
}

/// Decodes a task-retained `MRB1` routing snapshot back onto `datums`.
fn decode_batch_snapshot(bytes: &Bytes, datums: &mut [Datum]) -> Result<(), Report<WorkerError>> {
    if bytes.len() < 8 || &bytes[..4] != BATCH_MAGIC {
        return Err(
            Report::new(WorkerError::failed()).attach("corrupt task routing snapshot header")
        );
    }
    let count = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]) as usize;
    if count != datums.len() {
        return Err(Report::new(WorkerError::failed()).attach(format!(
            "task routing snapshot datum count {count} does not match request ({})",
            datums.len()
        )));
    }
    let mut cursor = 8_usize;
    for datum in datums.iter_mut() {
        let flag = *bytes.get(cursor).ok_or_else(|| {
            Report::new(WorkerError::failed()).attach("truncated task routing snapshot")
        })?;
        cursor += 1;
        match flag {
            0 => datum.routed_experts = None,
            1 => {
                let header_end = cursor + 8;
                if header_end > bytes.len() {
                    return Err(Report::new(WorkerError::failed())
                        .attach("truncated task routing snapshot entry"));
                }
                let tokens = u32::from_le_bytes([
                    bytes[cursor],
                    bytes[cursor + 1],
                    bytes[cursor + 2],
                    bytes[cursor + 3],
                ]) as usize;
                let layers = u16::from_le_bytes([bytes[cursor + 4], bytes[cursor + 5]]) as usize;
                let topk = u16::from_le_bytes([bytes[cursor + 6], bytes[cursor + 7]]) as usize;
                cursor = header_end;
                if tokens != datum.tokens.len() || layers == 0 || topk == 0 {
                    return Err(Report::new(WorkerError::failed())
                        .attach("task routing snapshot entry shape mismatch"));
                }
                let byte_len = tokens
                    .checked_mul(layers)
                    .and_then(|n| n.checked_mul(topk))
                    .and_then(|n| n.checked_mul(DType::Int16.size()))
                    .ok_or_else(|| {
                        Report::new(WorkerError::failed())
                            .attach("task routing snapshot size overflows")
                    })?;
                let data_end = cursor.checked_add(byte_len).ok_or_else(|| {
                    Report::new(WorkerError::failed())
                        .attach("task routing snapshot offset overflows")
                })?;
                if data_end > bytes.len() {
                    return Err(Report::new(WorkerError::failed())
                        .attach("truncated task routing snapshot payload"));
                }
                let slice = bytes.slice(cursor..data_end);
                cursor = data_end;
                datum.routed_experts = Some(Tensor::new(
                    slice,
                    DType::Int16,
                    vec![tokens, layers, topk],
                )?);
            }
            _ => {
                return Err(Report::new(WorkerError::failed())
                    .attach("corrupt task routing snapshot entry flag"));
            }
        }
    }
    if cursor != bytes.len() {
        return Err(
            Report::new(WorkerError::failed()).attach("trailing bytes in task routing snapshot")
        );
    }
    Ok(())
}

/// Uploads all recorded sequence routing tensors for one `Sample` call to the
/// tenant-scoped object store with bounded concurrency.
pub(crate) async fn upload_all(
    object: &metrl_object::Store, org: &OrgId, request_id: RequestId, prompt_len: usize,
    routing: Vec<Option<SequenceRouting>>,
) -> Result<(), Report<WorkerError>> {
    use tracing::Instrument;
    let mut uploads = JoinSet::new();
    for (index, maybe) in routing.into_iter().enumerate() {
        let Some(seq_routing) = maybe else {
            continue;
        };
        let encoded = encode(prompt_len, &seq_routing)?;
        let sequence_id = format!("{}-{index}", request_id.0);
        let key = metrl_object::routing(org, &sequence_id);
        let store = object.clone();
        uploads.spawn(
            async move { store.put(&key, encoded).await.map_err(map_object_error) }
                .instrument(tracing::Span::current()),
        );
        if uploads.len() >= MAX_CONCURRENT_IO
            && let Some(joined) = uploads.join_next().await
        {
            joined
                .change_context_lazy(WorkerError::failed)
                .attach("routing upload task panicked")??;
        }
    }
    while let Some(joined) = uploads.join_next().await {
        joined
            .change_context_lazy(WorkerError::failed)
            .attach("routing upload task panicked")??;
    }
    Ok(())
}

/// Resolves provenance routing for a `ForwardBackward` task. Uses the
/// task-retained `routing.bin` snapshot when present (guaranteeing crash
/// replay survives expiration of `orgs/{org_id}/routing/{sequence_id}.bin`),
/// otherwise fetches sequence routing objects and persists the snapshot beside
/// `input.pb` before the engine runs.
pub(crate) async fn resolve_for_task(
    object: &metrl_object::Store, org: &OrgId, input_key: &str, replay: bool, datums: &mut [Datum],
    spans_by_datum: &[Vec<ProvenanceSpan>],
) -> Result<(), Report<WorkerError>> {
    if spans_by_datum.iter().all(Vec::is_empty) {
        return Ok(());
    }
    let snapshot_key = metrl_object::task_routing_for_input(input_key);
    if let Some(key) = &snapshot_key
        && let Some(bytes) = object.get_optional(key).await.map_err(map_object_error)?
    {
        return decode_batch_snapshot(&bytes, datums);
    }
    resolve_all(object, org, datums, spans_by_datum).await?;
    if !replay && let Some(key) = snapshot_key {
        let snapshot = encode_batch_snapshot(datums)?;
        object.put(&key, snapshot).await.map_err(map_object_error)?;
    }
    Ok(())
}

/// Downloads referenced routing objects for all `model_input_spans` in a batch
/// with bounded concurrency and attaches each datum's assembled
/// `[len(tokens), num_layers, topk]` `int16` tensor. Missing objects fail with
/// `InvalidArgument`; transient store errors fail with `Unavailable`.
async fn resolve_all(
    object: &metrl_object::Store, org: &OrgId, datums: &mut [Datum],
    spans_by_datum: &[Vec<ProvenanceSpan>],
) -> Result<(), Report<WorkerError>> {
    use tracing::Instrument;
    let unique: BTreeSet<&str> = spans_by_datum
        .iter()
        .flat_map(|spans| spans.iter().map(ProvenanceSpan::sequence_id))
        .collect();
    if unique.is_empty() {
        return Ok(());
    }
    let mut fetches = JoinSet::new();
    let mut records: HashMap<String, RecordedRouting> = HashMap::new();
    for sequence_id in unique {
        let key = metrl_object::routing(org, sequence_id);
        let seq = sequence_id.to_owned();
        let store = object.clone();
        fetches.spawn(
            async move {
                let bytes = store.get_optional(&key).await.map_err(map_object_error)?;
                Ok::<(String, Option<Bytes>), Report<WorkerError>>((seq, bytes))
            }
            .instrument(tracing::Span::current()),
        );
        if fetches.len() >= MAX_CONCURRENT_IO
            && let Some(joined) = fetches.join_next().await
        {
            let (seq, maybe_bytes) = joined
                .change_context_lazy(WorkerError::failed)
                .attach("routing fetch task panicked")??;
            if let Some(bytes) = maybe_bytes {
                records.insert(seq, decode(&bytes)?);
            }
        }
    }
    while let Some(joined) = fetches.join_next().await {
        let (seq, maybe_bytes) = joined
            .change_context_lazy(WorkerError::failed)
            .attach("routing fetch task panicked")??;
        if let Some(bytes) = maybe_bytes {
            records.insert(seq, decode(&bytes)?);
        }
    }
    for (index, (datum, spans)) in datums.iter_mut().zip(spans_by_datum).enumerate() {
        if spans.is_empty() {
            continue;
        }
        datum.routed_experts = Some(assemble(index, datum.tokens.len(), spans, &records)?);
    }
    Ok(())
}

fn assemble(
    datum_index: usize, tokens_len: usize, spans: &[ProvenanceSpan],
    records: &HashMap<String, RecordedRouting>,
) -> Result<Tensor, Report<WorkerError>> {
    let mut expected_shape: Option<RoutingShape> = None;
    let mut slices: Vec<(&RecordedRouting, usize, usize)> = Vec::with_capacity(spans.len());
    for span in spans {
        let seq_id = span.sequence_id();
        let Some(record) = records.get(seq_id) else {
            return Err(Report::new(WorkerError::invalid(format!(
                "data[{datum_index}]: routing replay data for sequence {seq_id} not found"
            ))));
        };
        if let Some(prev) = &expected_shape {
            if prev != &record.shape {
                return Err(Report::new(WorkerError::invalid(format!(
                    "data[{datum_index}]: provenance spans reference incompatible MoE routing \
                     shapes ({prev:?} vs {:?})",
                    record.shape
                ))));
            }
        } else {
            expected_shape = Some(record.shape.clone());
        }
        let (start, end) = match span {
            ProvenanceSpan::Prompt { offset, length, .. } => {
                let end = offset.checked_add(*length).ok_or_else(|| {
                    Report::new(WorkerError::invalid(format!(
                        "data[{datum_index}]: prompt provenance span overflows"
                    )))
                })?;
                let prompt_available = record.prompt_len.min(record.total_tokens);
                if end > prompt_available {
                    return Err(Report::new(WorkerError::invalid(format!(
                        "data[{datum_index}]: prompt provenance span [{offset}, {end}) exceeds \
                         sequence {seq_id} recorded prompt length {prompt_available}"
                    ))));
                }
                (*offset, end)
            }
            ProvenanceSpan::Sampled { offset, length, .. } => {
                let start = record.prompt_len.checked_add(*offset).ok_or_else(|| {
                    Report::new(WorkerError::invalid(format!(
                        "data[{datum_index}]: sampled provenance span overflows"
                    )))
                })?;
                let end = start.checked_add(*length).ok_or_else(|| {
                    Report::new(WorkerError::invalid(format!(
                        "data[{datum_index}]: sampled provenance span overflows"
                    )))
                })?;
                if end > record.total_tokens {
                    let sampled_available = record.total_tokens.saturating_sub(record.prompt_len);
                    return Err(Report::new(WorkerError::invalid(format!(
                        "data[{datum_index}]: sampled provenance span [{offset}, {}) exceeds \
                         sequence {seq_id} recorded sampled length {sampled_available}",
                        offset.saturating_add(*length)
                    ))));
                }
                (start, end)
            }
        };
        slices.push((record, start, end));
    }
    let Some(shape) = expected_shape else {
        return Err(Report::new(WorkerError::invalid(format!(
            "data[{datum_index}]: model_input_spans is empty"
        ))));
    };
    let row_bytes = shape.num_layers * shape.topk * DType::Int16.size();
    let total_bytes = tokens_len.checked_mul(row_bytes).ok_or_else(|| {
        Report::new(WorkerError::failed()).attach("assembled routing replay buffer size overflows")
    })?;
    let mut out = BytesMut::with_capacity(total_bytes);
    for (record, start, end) in slices {
        let rb = record.row_bytes();
        out.put_slice(&record.data[start * rb..end * rb]);
    }
    Tensor::new(
        out.freeze(),
        DType::Int16,
        vec![tokens_len, shape.num_layers, shape.topk],
    )
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;

    fn routing_tensor(rows: &[&[i16]], num_layers: usize, topk: usize) -> Tensor {
        let bytes: Vec<u8> = rows
            .iter()
            .flat_map(|row| row.iter().flat_map(|v| v.to_le_bytes()))
            .collect();
        Tensor::new(
            Bytes::from(bytes),
            DType::Int16,
            vec![rows.len(), num_layers, topk],
        )
        .expect("valid routing tensor")
    }

    // Catches MRR1/MRB1 codec bugs, prompt vs sampled offset misalignment,
    // invalid header metadata, and out-of-bounds span or path-traversal
    // sequence_id bypasses.
    #[test]
    fn roundtrips_mrr1_and_assembles_prompt_and_sampled_spans() {
        let seq = SequenceRouting {
            num_experts: 8,
            experts: routing_tensor(&[&[0, 1], &[2, 3], &[4, 5], &[6, 7]], 1, 2),
        };
        assert!(
            encode(0, &seq).is_err(),
            "zero prompt_len must be rejected by MRR1 encoder"
        );
        let overflow_experts = SequenceRouting {
            num_experts: (i16::MAX as u16) + 1,
            experts: routing_tensor(&[&[0, 1]], 1, 2),
        };
        assert!(
            encode(1, &overflow_experts).is_err(),
            "num_experts above i16::MAX must be rejected by MRR1 encoder"
        );
        let encoded = encode(2, &seq).expect("encode valid MRR1 payload");
        let decoded = decode(&encoded).expect("decode valid MRR1 payload");
        assert_eq!(decoded.prompt_len, 2);
        assert_eq!(decoded.total_tokens, 4);

        let records = HashMap::from([("req-0".to_owned(), decoded)]);
        let spans = vec![
            ProvenanceSpan::Prompt {
                sequence_id: "req-0".to_owned(),
                offset: 1,
                length: 1,
            },
            ProvenanceSpan::Sampled {
                sequence_id: "req-0".to_owned(),
                offset: 0,
                length: 2,
            },
        ];
        let assembled = assemble(0, 3, &spans, &records).expect("assemble stitched spans");
        assert_eq!(assembled.shape(), &[3, 1, 2]);
        let vals: Vec<i16> = assembled
            .data()
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| i16::from_le_bytes(*b))
            .collect();
        assert_eq!(
            vals,
            [2, 3, 4, 5, 6, 7],
            "prompt[1] followed by sampled[0..2] must select rows 1, 2, 3"
        );

        let oob_prompt = vec![ProvenanceSpan::Prompt {
            sequence_id: "req-0".to_owned(),
            offset: 1,
            length: 2,
        }];
        assert!(
            assemble(0, 2, &oob_prompt, &records).is_err(),
            "prompt span past prompt_len must be rejected"
        );
        let oob_sampled = vec![ProvenanceSpan::Sampled {
            sequence_id: "req-0".to_owned(),
            offset: 1,
            length: 2,
        }];
        assert!(
            assemble(0, 2, &oob_sampled, &records).is_err(),
            "sampled span past total_tokens must be rejected"
        );
        assert!(
            crate::tinker::validate_sequence_id("../other-org/req-0").is_err(),
            "sequence_id with path separators must be rejected"
        );
        assert!(
            crate::tinker::validate_sequence_id("01960000-0000-7000-8000-000000000001-0").is_ok(),
            "canonical UUID-index sequence_id must be accepted"
        );
    }

    // Catches MRB1 task snapshot framing/truncation bugs on mixed R3 + plain
    // batches used during trainer crash replay and max_tokens=0 prompt bounds.
    #[test]
    fn roundtrips_mrb1_task_snapshot_and_prompt_only_bounds() {
        let routing = routing_tensor(&[&[2, 3], &[4, 5], &[6, 7]], 1, 2);
        let mut batch = vec![
            Datum {
                tokens: vec![10, 20, 30],
                loss_fn_inputs: BTreeMap::new(),
                routed_experts: Some(routing.clone()),
            },
            Datum {
                tokens: vec![40, 50],
                loss_fn_inputs: BTreeMap::new(),
                routed_experts: None,
            },
        ];
        let snap = encode_batch_snapshot(&batch).expect("encode MRB1 batch snapshot");
        batch[0].routed_experts = None;
        decode_batch_snapshot(&snap, &mut batch).expect("decode MRB1 batch snapshot");
        assert_eq!(
            batch[0]
                .routed_experts
                .as_ref()
                .expect("restored routing tensor")
                .data(),
            routing.data(),
            "MRB1 snapshot must preserve replayed routing bytes"
        );
        assert!(
            batch[1].routed_experts.is_none(),
            "MRB1 snapshot must keep plain datums unannotated"
        );
        assert!(
            decode_batch_snapshot(&snap.slice(..snap.len() - 1), &mut batch).is_err(),
            "truncated MRB1 snapshot must be rejected"
        );

        let prompt_only = SequenceRouting {
            num_experts: 8,
            experts: routing_tensor(&[&[1, 2], &[3, 4]], 1, 2),
        };
        let decoded_po =
            decode(&encode(3, &prompt_only).expect("encode max_tokens=0")).expect("decode");
        let po_records = HashMap::from([("po-0".to_owned(), decoded_po)]);
        let span = |length| {
            vec![ProvenanceSpan::Prompt {
                sequence_id: "po-0".to_owned(),
                offset: 0,
                length,
            }]
        };
        assert!(
            assemble(0, 2, &span(2), &po_records).is_ok(),
            "prompt[0..prompt_len-1] must succeed for max_tokens=0 sequences"
        );
        assert!(
            assemble(0, 3, &span(3), &po_records).is_err(),
            "unpredicted final prompt token must be rejected when max_tokens=0"
        );
    }
}
