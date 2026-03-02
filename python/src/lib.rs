use pyo3::buffer::{Element, PyBuffer};
use pyo3::exceptions::{PyImportError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyByteArray, PyModule};
use rayon::ThreadPoolBuilder;

use warp_rs::{
    Affine2D, GridSpec, Pixel, ProjTransform, RasterView, Resample, WorkingType,
    reproject as core_reproject,
};

#[pyfunction]
#[pyo3(signature = (
    data,
    src_affine,
    dst_affine,
    dst_width,
    dst_height,
    *,
    src_crs = None,
    dst_crs = None,
    resample = "nearest",
    src_nodata = None,
    working = "auto",
    num_threads = None,
))]
fn reproject(
    py: Python<'_>,
    data: &Bound<'_, PyAny>,
    src_affine: [f64; 6],
    dst_affine: [f64; 6],
    dst_width: usize,
    dst_height: usize,
    src_crs: Option<&str>,
    dst_crs: Option<&str>,
    resample: &str,
    src_nodata: Option<f64>,
    working: &str,
    num_threads: Option<usize>,
) -> PyResult<Py<PyAny>> {
    let resample = parse_resample(resample)?;
    let working = parse_working_type(working)?;
    let src_affine = affine_from_array(src_affine);
    let dst_affine = affine_from_array(dst_affine);

    if let Some(result) = try_reproject_dtype::<f32>(
        py,
        data,
        src_affine,
        dst_affine,
        dst_width,
        dst_height,
        src_crs,
        dst_crs,
        resample,
        src_nodata,
        working,
        num_threads,
    )? {
        return Ok(result);
    }
    if let Some(result) = try_reproject_dtype::<f64>(
        py,
        data,
        src_affine,
        dst_affine,
        dst_width,
        dst_height,
        src_crs,
        dst_crs,
        resample,
        src_nodata,
        working,
        num_threads,
    )? {
        return Ok(result);
    }
    if let Some(result) = try_reproject_dtype::<u8>(
        py,
        data,
        src_affine,
        dst_affine,
        dst_width,
        dst_height,
        src_crs,
        dst_crs,
        resample,
        src_nodata,
        working,
        num_threads,
    )? {
        return Ok(result);
    }
    if let Some(result) = try_reproject_dtype::<i8>(
        py,
        data,
        src_affine,
        dst_affine,
        dst_width,
        dst_height,
        src_crs,
        dst_crs,
        resample,
        src_nodata,
        working,
        num_threads,
    )? {
        return Ok(result);
    }
    if let Some(result) = try_reproject_dtype::<u16>(
        py,
        data,
        src_affine,
        dst_affine,
        dst_width,
        dst_height,
        src_crs,
        dst_crs,
        resample,
        src_nodata,
        working,
        num_threads,
    )? {
        return Ok(result);
    }
    if let Some(result) = try_reproject_dtype::<i16>(
        py,
        data,
        src_affine,
        dst_affine,
        dst_width,
        dst_height,
        src_crs,
        dst_crs,
        resample,
        src_nodata,
        working,
        num_threads,
    )? {
        return Ok(result);
    }
    if let Some(result) = try_reproject_dtype::<u32>(
        py,
        data,
        src_affine,
        dst_affine,
        dst_width,
        dst_height,
        src_crs,
        dst_crs,
        resample,
        src_nodata,
        working,
        num_threads,
    )? {
        return Ok(result);
    }
    if let Some(result) = try_reproject_dtype::<i32>(
        py,
        data,
        src_affine,
        dst_affine,
        dst_width,
        dst_height,
        src_crs,
        dst_crs,
        resample,
        src_nodata,
        working,
        num_threads,
    )? {
        return Ok(result);
    }
    if let Some(result) = try_reproject_dtype::<u64>(
        py,
        data,
        src_affine,
        dst_affine,
        dst_width,
        dst_height,
        src_crs,
        dst_crs,
        resample,
        src_nodata,
        working,
        num_threads,
    )? {
        return Ok(result);
    }
    if let Some(result) = try_reproject_dtype::<i64>(
        py,
        data,
        src_affine,
        dst_affine,
        dst_width,
        dst_height,
        src_crs,
        dst_crs,
        resample,
        src_nodata,
        working,
        num_threads,
    )? {
        return Ok(result);
    }
    Err(PyTypeError::new_err(
        "unsupported input dtype; expected one of: u8, i8, u16, i16, u32, i32, u64, i64, f32, f64",
    ))
}

#[allow(clippy::too_many_arguments)]
fn try_reproject_dtype<T: Pixel + Element>(
    py: Python<'_>,
    data: &Bound<'_, PyAny>,
    src_affine: Affine2D,
    dst_affine: Affine2D,
    dst_width: usize,
    dst_height: usize,
    src_crs: Option<&str>,
    dst_crs: Option<&str>,
    resample: Resample,
    src_nodata: Option<f64>,
    working: WorkingType,
    num_threads: Option<usize>,
) -> PyResult<Option<Py<PyAny>>> {
    let Ok(buffer) = PyBuffer::<T>::get(data) else {
        return Ok(None);
    };

    if buffer.dimensions() != 3 {
        return Err(PyValueError::new_err(
            "expected a 3D array in (bands, height, width) order",
        ));
    }
    let shape = buffer.shape();
    let bands = shape[0];
    let src_height = shape[1];
    let src_width = shape[2];

    let src_data = buffer.to_vec(py)?;
    let src_view = RasterView::try_new_planar(&src_data, src_width, src_height, bands)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;

    let src_grid = GridSpec::new(src_width, src_height, src_affine);
    let dst_grid = GridSpec::new(dst_width, dst_height, dst_affine);
    let src_nodata = src_nodata.map(T::from_f64);

    let out = py
        .detach(|| {
            run_with_optional_threads(num_threads, || match (src_crs, dst_crs) {
                (Some(src_crs), Some(dst_crs)) => {
                    let dst_to_src = ProjTransform::new_known_crs(dst_crs, src_crs)
                        .map_err(|e| e.to_string())?;
                    core_reproject(
                        src_view,
                        &src_grid,
                        &dst_grid,
                        resample,
                        &dst_to_src,
                        src_nodata,
                        Some(working),
                    )
                    .map_err(|e| e.to_string())
                }
                (None, None) => core_reproject(
                    src_view,
                    &src_grid,
                    &dst_grid,
                    resample,
                    &warp_rs::IdentityTransform,
                    src_nodata,
                    Some(working),
                )
                .map_err(|e| e.to_string()),
                _ => Err("either pass both src_crs and dst_crs, or neither".to_string()),
            })
        })
        .map_err(PyValueError::new_err)?;

    let np = PyModule::import(py, "numpy")
        .map_err(|_| PyImportError::new_err("numpy is required for Python bindings"))?;
    let dtype = np.getattr("dtype")?.call1((numpy_dtype_name::<T>(),))?;

    let raw = as_bytes(out.data());
    let byte_array = PyByteArray::new_with(py, raw.len(), |dst| {
        dst.copy_from_slice(raw);
        Ok(())
    })?;
    let array = np.getattr("frombuffer")?.call1((byte_array, dtype))?;
    let reshaped = array.call_method1("reshape", ((out.bands(), out.height(), out.width()),))?;

    Ok(Some(reshaped.unbind()))
}

fn run_with_optional_threads<R, F>(num_threads: Option<usize>, f: F) -> Result<R, String>
where
    F: FnOnce() -> Result<R, String> + Send,
    R: Send,
{
    match num_threads {
        Some(0) => Err("num_threads must be >= 1".to_string()),
        Some(n) => {
            let pool = ThreadPoolBuilder::new()
                .num_threads(n)
                .build()
                .map_err(|e| format!("failed to build rayon thread pool: {e}"))?;
            pool.install(f)
        }
        None => f(),
    }
}

fn parse_resample(name: &str) -> PyResult<Resample> {
    match name.to_ascii_lowercase().as_str() {
        "nearest" | "near" => Ok(Resample::Nearest),
        "bilinear" => Ok(Resample::Bilinear),
        "cubic" => Ok(Resample::Cubic),
        "average" | "avg" => Ok(Resample::Average),
        "sum" => Ok(Resample::Sum),
        _ => Err(PyValueError::new_err(format!(
            "unsupported resample method `{name}`; expected one of: nearest, bilinear, cubic, average, sum"
        ))),
    }
}

fn parse_working_type(name: &str) -> PyResult<WorkingType> {
    match name.to_ascii_lowercase().as_str() {
        "auto" => Ok(WorkingType::Auto),
        "f32" | "float32" => Ok(WorkingType::F32),
        "f64" | "float64" => Ok(WorkingType::F64),
        _ => Err(PyValueError::new_err(format!(
            "unsupported working type `{name}`; expected one of: auto, f32, f64"
        ))),
    }
}

fn affine_from_array(values: [f64; 6]) -> Affine2D {
    Affine2D::new(
        values[0], values[1], values[2], values[3], values[4], values[5],
    )
}

fn numpy_dtype_name<T: Pixel>() -> &'static str {
    match T::DTYPE {
        warp_rs::DType::U8 => "uint8",
        warp_rs::DType::I8 => "int8",
        warp_rs::DType::U16 => "uint16",
        warp_rs::DType::I16 => "int16",
        warp_rs::DType::U32 => "uint32",
        warp_rs::DType::I32 => "int32",
        warp_rs::DType::U64 => "uint64",
        warp_rs::DType::I64 => "int64",
        warp_rs::DType::F32 => "float32",
        warp_rs::DType::F64 => "float64",
        warp_rs::DType::Bool => "bool",
    }
}

fn as_bytes<T>(values: &[T]) -> &[u8] {
    // Primitive pixel types are plain-old-data and can be viewed as bytes.
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast(), std::mem::size_of_val(values)) }
}

#[pymodule]
fn _warp_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(reproject, m)?)?;
    Ok(())
}
