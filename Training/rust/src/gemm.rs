use pyo3::{exceptions::PyRuntimeError, prelude::*};

extern "C" {
    fn cublasHgemm(
        handle: usize,
        trans_a: i32,
        trans_b: i32,
        m: i32,
        n: i32,
        k: i32,
        alpha: *const u16,
        a: usize,
        lda: i32,
        b: usize,
        ldb: i32,
        beta: *const u16,
        c: usize,
        ldc: i32,
    ) -> i32;
}

// PyTorch's Pascal path promotes GEMM accumulation to float even when
// allow_fp16_accumulation is enabled. Request native P100 half2 math directly.
#[pyfunction]
pub fn hgemm<'py>(
    py: Python<'py>,
    left: Bound<'py, PyAny>,
    right: Bound<'py, PyAny>,
    ta: bool,
    tb: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let torch = py.import("torch")?;
    let cuda = torch.getattr("cuda")?;
    let device = cuda.call_method0("current_device")?.extract::<i32>()?;
    let shape = |t: &Bound<PyAny>| -> PyResult<(i32, i32)> {
        if !t.getattr("dtype")?.is(&torch.getattr("float16")?)
            || t.call_method0("get_device")?.extract::<i32>()? != device
            || !t.call_method0("is_contiguous")?.is_truthy()?
        {
            return Err(PyRuntimeError::new_err(
                "expected contiguous local half matrix",
            ));
        }
        t.call_method0("size")?.extract()
    };
    let (ar, ac) = shape(&left)?;
    let (br, bc) = shape(&right)?;
    let (m, k) = if ta { (ac, ar) } else { (ar, ac) };
    let (width, n) = if tb { (bc, br) } else { (br, bc) };
    if k != width {
        return Err(PyRuntimeError::new_err("incompatible matrix shapes"));
    }
    let out = left.call_method1("new_empty", ((m, n),))?;
    let handle = cuda
        .call_method0("current_blas_handle")?
        .extract::<usize>()?;
    // Row-major A B equals column-major B^T A^T in the same storage.
    // PyTorch supplies the handle bound to the current capture stream.
    let status = unsafe {
        cublasHgemm(
            handle,
            tb as i32,
            ta as i32,
            n,
            m,
            k,
            &0x3c00,
            super::ptr(right.clone())?,
            bc,
            super::ptr(left.clone())?,
            ac,
            &0,
            super::ptr(out.clone())?,
            n,
        )
    };
    if status != 0 {
        return Err(PyRuntimeError::new_err(format!(
            "cuBLAS HGEMM status {status}"
        )));
    }
    Ok(out)
}
