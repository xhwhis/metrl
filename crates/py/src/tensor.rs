use std::ffi::c_int;
use std::{mem, ptr};

use bytes::Bytes;
use metrl_worker::{DType, Tensor};
use pyo3::exceptions::{PyMemoryError, PyValueError};
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::pybacked::PyBackedBytes;
use pyo3::types::PyMemoryView;

fn parse_dtype(dtype: &str) -> PyResult<DType> {
    match dtype {
        "float32" => Ok(DType::Float32),
        "bfloat16" => Ok(DType::BFloat16),
        "int16" => Ok(DType::Int16),
        "int64" => Ok(DType::Int64),
        other => Err(PyValueError::new_err(format!("unsupported dtype {other}"))),
    }
}

/// Heap-pinned Python buffer export released with the GIL held on drop.
struct RawBuffer<'py> {
    _py: Python<'py>,
    // Heap-allocated so the `Py_buffer` address never moves between
    // `PyObject_GetBuffer` and `PyBuffer_Release`.
    view: Box<ffi::Py_buffer>,
}

impl<'py> RawBuffer<'py> {
    fn acquire(py: Python<'py>, obj: &Bound<'py, PyMemoryView>, flags: c_int) -> PyResult<Self> {
        let mut view = Box::new(mem::MaybeUninit::<ffi::Py_buffer>::zeroed());
        // SAFETY: `obj` is a valid Python object and `view` points to aligned,
        // heap-pinned zeroed storage for `Py_buffer`.
        let rc = unsafe { ffi::PyObject_GetBuffer(obj.as_ptr(), view.as_mut_ptr(), flags) };
        if rc != 0 {
            return Err(PyErr::fetch(py));
        }
        // SAFETY: `PyObject_GetBuffer` returned 0, initializing `view` in place
        // on the heap; `Box::assume_init` preserves its address until `Drop`
        // releases it via `PyBuffer_Release`.
        let view = unsafe { view.assume_init() };
        Ok(Self { _py: py, view })
    }

    fn len(&self) -> usize {
        usize::try_from(self.view.len).expect("CPython buffer length is non-negative")
    }

    fn ptr(&self) -> usize {
        self.view.buf as usize
    }
}

impl Drop for RawBuffer<'_> {
    fn drop(&mut self) {
        // SAFETY: `_py: Python<'_>` guarantees the GIL is held while `Self`
        // drops, and `&raw mut *self.view` is the exact heap address passed to
        // `PyObject_GetBuffer`.
        unsafe { ffi::PyBuffer_Release(&raw mut *self.view) };
    }
}

/// A dense little-endian tensor. Its bytes are shared with Rust through the
/// buffer protocol, for example `memoryview(tensor).cast("f")`. Explicit bulk
/// copies use `from_buffer` and `copy_into`.
#[pyclass(frozen, module = "metrl._core")]
pub(crate) struct TensorData(pub(crate) Tensor);

#[pymethods]
impl TensorData {
    /// `dtype` is `"float32"`, `"bfloat16"`, `"int16"`, or `"int64"`.
    #[new]
    fn new(data: PyBackedBytes, dtype: &str, shape: Vec<usize>) -> PyResult<Self> {
        let dtype = parse_dtype(dtype)?;
        Tensor::new(Bytes::from_owner(data), dtype, shape)
            .map(Self)
            .map_err(|report| PyValueError::new_err(report.current_context().to_string()))
    }

    /// Copies a C-contiguous buffer into a new `TensorData`, releasing the GIL
    /// around the copy so other Python threads keep running.
    ///
    /// Callers must ensure no other thread mutates `data` while `from_buffer`
    /// runs, because `PyObject_GetBuffer` prevents resizing or deallocation but
    /// does not lock out concurrent writes after the GIL is released.
    #[staticmethod]
    fn from_buffer(
        py: Python<'_>, data: &Bound<'_, PyMemoryView>, dtype: &str, shape: Vec<usize>,
    ) -> PyResult<Self> {
        let dtype = parse_dtype(dtype)?;
        let buf = RawBuffer::acquire(py, data, ffi::PyBUF_SIMPLE)?;
        let len = buf.len();
        let expected = shape
            .iter()
            .try_fold(dtype.size(), |bytes, dim| bytes.checked_mul(*dim));
        if expected != Some(len) {
            return Err(PyValueError::new_err(format!(
                "{len} bytes do not fill a {dtype:?} tensor of shape {shape:?}"
            )));
        }
        let copied = if len == 0 {
            Bytes::new()
        } else {
            let src_ptr = buf.ptr();
            py.detach(|| {
                let mut out = Vec::<u8>::new();
                out.try_reserve_exact(len)?;
                // SAFETY: `buf` stays alive on the heap until dropped after
                // `detach`, pinning `len` C-contiguous readable bytes at
                // `src_ptr`; `out` has `len` bytes of non-overlapping writable
                // capacity; callers guarantee no concurrent mutation of `data`
                // while the GIL is released.
                unsafe {
                    ptr::copy_nonoverlapping(src_ptr as *const u8, out.as_mut_ptr(), len);
                    out.set_len(len);
                }
                Ok::<Bytes, std::collections::TryReserveError>(Bytes::from(out))
            })
            .map_err(|err| {
                PyMemoryError::new_err(format!("failed to allocate {len} bytes: {err}"))
            })?
        };
        drop(buf);
        Tensor::new(copied, dtype, shape)
            .map(Self)
            .map_err(|report| PyValueError::new_err(report.current_context().to_string()))
    }

    #[getter]
    fn dtype(&self) -> &'static str {
        match self.0.dtype() {
            DType::Float32 => "float32",
            DType::BFloat16 => "bfloat16",
            DType::Int16 => "int16",
            DType::Int64 => "int64",
        }
    }

    #[getter]
    fn shape(&self) -> Vec<usize> {
        self.0.shape().to_vec()
    }

    /// The bytes, as a read-only memoryview.
    fn view<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyMemoryView>> {
        PyMemoryView::from(slf.as_any())
    }

    /// Copies this tensor's bytes into a writable C-contiguous buffer,
    /// releasing the GIL around the copy.
    ///
    /// Callers must ensure no other thread reads or mutates `dst` while
    /// `copy_into` runs, because `PyObject_GetBuffer` prevents resizing or
    /// deallocation but does not lock out concurrent access after the GIL is
    /// released.
    fn copy_into(&self, py: Python<'_>, dst: &Bound<'_, PyMemoryView>) -> PyResult<()> {
        let buf = RawBuffer::acquire(py, dst, ffi::PyBUF_WRITABLE)?;
        let src = self.0.data();
        if buf.len() != src.len() {
            return Err(PyValueError::new_err(format!(
                "destination buffer has {} bytes, expected {}",
                buf.len(),
                src.len()
            )));
        }
        let dst_ptr = buf.ptr();
        let len = src.len();
        let src_ptr = src.as_ptr() as usize;
        if len > 0 {
            py.detach(|| {
                // SAFETY: `self.0` owns immutable `Bytes` of `len` bytes, `buf`
                // pins `len` writable C-contiguous bytes on the heap until
                // dropped after `detach`, `ptr::copy` tolerates aliasing, and
                // callers guarantee no concurrent access to `dst` while the GIL
                // is released.
                unsafe {
                    ptr::copy(src_ptr as *const u8, dst_ptr as *mut u8, len);
                }
            });
        }
        drop(buf);
        Ok(())
    }

    unsafe fn __getbuffer__(
        slf: &Bound<'_, Self>, view: *mut ffi::Py_buffer, flags: c_int,
    ) -> PyResult<()> {
        let data = slf.get().0.data();
        // SAFETY: the buffer keeps `slf` alive, and `Bytes` never moves or
        // mutates its data while a reference to it exists. The view is
        // read-only, so the cast to a mutable pointer is never written
        // through.
        let filled = unsafe {
            ffi::PyBuffer_FillInfo(
                view,
                slf.as_ptr(),
                data.as_ptr().cast_mut().cast(),
                data.len() as ffi::Py_ssize_t,
                1,
                flags,
            )
        };
        if filled == 0 {
            Ok(())
        } else {
            Err(PyErr::fetch(slf.py()))
        }
    }
}
