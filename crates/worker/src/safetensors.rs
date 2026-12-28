//! The safetensors file format, which saved adapters and training states use.

use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap};

use bytes::Bytes;
use error_stack::Report;
use safetensors::{Dtype, SafeTensors, View};

use crate::{DType, Tensor, WorkerError};

struct TensorRef<'a>(&'a Tensor);

impl View for TensorRef<'_> {
    fn dtype(&self) -> Dtype {
        match self.0.dtype() {
            DType::Float32 => Dtype::F32,
            DType::BFloat16 => Dtype::BF16,
            DType::Int16 => Dtype::I16,
            DType::Int64 => Dtype::I64,
        }
    }

    fn shape(&self) -> &[usize] {
        self.0.shape()
    }

    fn data(&self) -> Cow<'_, [u8]> {
        Cow::Borrowed(self.0.data())
    }

    fn data_len(&self) -> usize {
        self.0.data().len()
    }
}

/// Encodes `tensors` in the safetensors format with `{"format": "pt"}`
/// metadata.
pub(crate) fn encode(tensors: &BTreeMap<String, Tensor>) -> Bytes {
    let metadata = HashMap::from([("format".to_owned(), "pt".to_owned())]);
    let bytes = safetensors::serialize(
        tensors
            .iter()
            .map(|(name, tensor)| (name.as_str(), TensorRef(tensor))),
        Some(metadata),
    )
    .expect("every Tensor was validated on construction and fits in a safetensors header");
    Bytes::from(bytes)
}

/// Each tensor's data is a slice of `file`, not a copy.
pub(crate) fn decode(file: &Bytes) -> Result<BTreeMap<String, Tensor>, Report<WorkerError>> {
    use error_stack::ResultExt;
    let parsed = SafeTensors::deserialize(file).change_context(WorkerError::failed())?;
    parsed
        .iter()
        .map(|(name, view)| {
            let dtype = match view.dtype() {
                Dtype::F32 => DType::Float32,
                Dtype::BF16 => DType::BFloat16,
                Dtype::I16 => DType::Int16,
                Dtype::I64 => DType::Int64,
                other => {
                    return Err(Report::new(WorkerError::failed())
                        .attach(format!("tensor {name} has dtype {other:?}")));
                }
            };
            // `view.data()` borrows from `file`, so `slice_ref` stays
            // zero-copy.
            let tensor = Tensor::new(file.slice_ref(view.data()), dtype, view.shape().to_vec())
                .change_context(WorkerError::failed())
                .attach_with(|| format!("tensor {name}"))?;
            Ok((name.to_owned(), tensor))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use serde_json::{Value, json};

    use super::*;

    /// Samplers load the file with a safetensors reader; a wrong offset or an
    /// unaligned data section would load the wrong weights or none.
    #[test]
    fn safetensors_reader_finds_every_tensor() {
        let tensor = |byte: u8, dtype: DType, shape: Vec<usize>| {
            let len = shape.iter().product::<usize>() * dtype.size();
            let data = Bytes::from(vec![byte; len]);
            Tensor::new(data, dtype, shape).expect("element size times shape fills the tensor")
        };
        let tensors = BTreeMap::from([
            (
                "c.lora_A.weight".to_owned(),
                tensor(3, DType::BFloat16, vec![3, 5]),
            ),
            (
                "b.lora_B.weight".to_owned(),
                tensor(1, DType::Int64, vec![3, 2]),
            ),
            (
                "a.lora_A.weight".to_owned(),
                tensor(2, DType::Float32, vec![2, 1]),
            ),
        ]);
        let file = encode(&tensors);
        let (length, rest) = file.split_at(8);
        let length = u64::from_le_bytes(length.try_into().expect("the prefix is 8 bytes"));
        let length = usize::try_from(length).expect("the header fits in memory");
        assert_eq!(length % 8, 0, "the tensor data must start 8-byte aligned");
        let (header, data) = rest.split_at(length);
        let header: Value = serde_json::from_slice(header).expect("the header is JSON");
        assert_eq!(
            header["__metadata__"]["format"], "pt",
            "saved safetensors must keep the pt format metadata"
        );
        let mut total = 0;
        for (name, tensor) in &tensors {
            let entry = &header[name.as_str()];
            let offset = |index: usize| {
                let offset = entry["data_offsets"][index]
                    .as_u64()
                    .expect("offsets are integers");
                usize::try_from(offset).expect("offsets fit in memory")
            };
            assert_eq!(
                data.get(offset(0)..offset(1)),
                Some(tensor.data().as_ref()),
                "{name} must point at its own bytes"
            );
            let expected_dtype = match tensor.dtype() {
                DType::Float32 => "F32",
                DType::BFloat16 => "BF16",
                DType::Int16 => "I16",
                DType::Int64 => "I64",
            };
            assert_eq!(entry["dtype"], expected_dtype, "{name} must keep its dtype");
            assert_eq!(
                entry["shape"],
                json!(tensor.shape()),
                "{name} must keep its shape"
            );
            total += tensor.data().len();
        }
        assert_eq!(
            total,
            data.len(),
            "the data must hold the tensors and nothing else"
        );
        let decoded = decode(&file).expect("the file was just encoded");
        assert_eq!(
            decoded.keys().collect::<Vec<_>>(),
            tensors.keys().collect::<Vec<_>>(),
            "decoding must find every tensor and no metadata"
        );
        for (name, tensor) in &tensors {
            let loaded = &decoded[name];
            assert_eq!(
                (loaded.data(), loaded.dtype(), loaded.shape()),
                (tensor.data(), tensor.dtype(), tensor.shape()),
                "{name} must load as it was saved"
            );
        }
    }
}
