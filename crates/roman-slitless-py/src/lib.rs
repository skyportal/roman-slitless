#![allow(
    clippy::needless_range_loop,
    clippy::neg_cmp_op_on_partial_ord,
    clippy::type_complexity
)]

mod phase2;

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::Path;

use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2, PyReadwriteArray2,
    PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use roman_slitless_core::field_combine;
use roman_slitless_core::field_extract::{self, CompactSource};
use roman_slitless_core::field_imaging;
use roman_slitless_core::field_lines::{self, CompSpec};
use roman_slitless_core::gdps::{self, OpticalModel};
use roman_slitless_core::geometry;
use roman_slitless_core::ramp;
use roman_slitless_core::stats;

/// Run a Rust closure without holding the GIL, converting validation `Err(String)` into
/// `ValueError` and catching any unexpected Rust panic as `RuntimeError` (so Python's
/// `except Exception` catches it cleanly instead of receiving PyO3's `PanicException`).
pub(crate) fn run_guarded<T, F>(py: Python<'_>, f: F) -> PyResult<T>
where
    T: Send,
    F: FnOnce() -> Result<T, String> + Send,
{
    let res = py.allow_threads(|| catch_unwind(AssertUnwindSafe(f)));
    match res {
        Ok(Ok(val)) => Ok(val),
        Ok(Err(msg)) => Err(PyValueError::new_err(msg)),
        Err(payload) => {
            let msg = if let Some(s) = payload.downcast_ref::<&str>() {
                (*s).to_string()
            } else if let Some(s) = payload.downcast_ref::<String>() {
                s.clone()
            } else {
                "unexpected Rust panic".to_string()
            };
            Err(PyRuntimeError::new_err(format!(
                "internal error in _core: {msg}"
            )))
        }
    }
}

/// Synchronous panic-guard helper (when a mutable numpy borrow prevents releasing the GIL).
pub(crate) fn run_guarded_sync<T, F>(f: F) -> PyResult<T>
where
    F: FnOnce() -> Result<T, String>,
{
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(val)) => Ok(val),
        Ok(Err(msg)) => Err(PyValueError::new_err(msg)),
        Err(payload) => {
            let msg = if let Some(s) = payload.downcast_ref::<&str>() {
                (*s).to_string()
            } else if let Some(s) = payload.downcast_ref::<String>() {
                s.clone()
            } else {
                "unexpected Rust panic".to_string()
            };
            Err(PyRuntimeError::new_err(format!(
                "internal error in _core: {msg}"
            )))
        }
    }
}

#[pyfunction]
fn core_version() -> &'static str {
    roman_slitless_core::version()
}

// ============================================================================
// GDPS Optical Model & Pointing
// ============================================================================

#[pyfunction]
fn gdps_wfi_cen_pointing(
    py: Python<'_>,
    ra_v1: f64,
    dec_v1: f64,
    pa_v3: f64,
    k: f64,
) -> PyResult<(f64, f64, f64)> {
    run_guarded(py, || Ok(gdps::wfi_cen_pointing(ra_v1, dec_v1, pa_v3, k)))
}

#[pyfunction]
fn gdps_sky_to_field<'py>(
    py: Python<'py>,
    ra: PyReadonlyArray1<'py, f64>,
    dec: PyReadonlyArray1<'py, f64>,
    ra0: f64,
    dec0: f64,
    pa0: f64,
    k: f64,
) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>)> {
    let ra_s = ra.as_slice()?;
    let dec_s = dec.as_slice()?;
    if ra_s.len() != dec_s.len() {
        return Err(PyValueError::new_err(format!(
            "ra ({}) and dec ({}) must have the same length",
            ra_s.len(),
            dec_s.len()
        )));
    }
    let (xf, yf) = run_guarded(py, || {
        Ok(gdps::sky_to_field(ra_s, dec_s, ra0, dec0, pa0, k))
    })?;
    Ok((xf.into_pyarray(py), yf.into_pyarray(py)))
}

#[pyfunction]
fn gdps_field_to_sky<'py>(
    py: Python<'py>,
    xf: PyReadonlyArray1<'py, f64>,
    yf: PyReadonlyArray1<'py, f64>,
    ra0: f64,
    dec0: f64,
    pa0: f64,
    k: f64,
) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>)> {
    let xf_s = xf.as_slice()?;
    let yf_s = yf.as_slice()?;
    if xf_s.len() != yf_s.len() {
        return Err(PyValueError::new_err(format!(
            "xf ({}) and yf ({}) must have the same length",
            xf_s.len(),
            yf_s.len()
        )));
    }
    let (ra, dec) = run_guarded(py, || Ok(gdps::field_to_sky(xf_s, yf_s, ra0, dec0, pa0, k)))?;
    Ok((ra.into_pyarray(py), dec.into_pyarray(py)))
}

#[pyclass(name = "RustOpticalModel")]
struct PyOpticalModel {
    inner: OpticalModel,
}

#[pymethods]
impl PyOpticalModel {
    #[new]
    fn new(path: &str) -> PyResult<Self> {
        let inner = run_guarded_sync(|| OpticalModel::from_yaml_file(Path::new(path)))?;
        Ok(Self { inner })
    }

    fn set_distortion_from(&mut self, other: &PyOpticalModel) {
        self.inner.distortion = other.inner.distortion.clone();
    }

    #[allow(clippy::too_many_arguments)]
    fn trace<'py>(
        &self,
        py: Python<'py>,
        xf: PyReadonlyArray1<'py, f64>,
        yf: PyReadonlyArray1<'py, f64>,
        sca: i32,
        wl_um: PyReadonlyArray1<'py, f64>,
        order: &str,
        offset: Option<(Vec<f64>, Vec<f64>)>,
    ) -> PyResult<(Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<f64>>)> {
        let xf_s = xf.as_slice()?;
        let yf_s = yf.as_slice()?;
        let wl_s = wl_um.as_slice()?;
        if xf_s.len() != yf_s.len() {
            return Err(PyValueError::new_err(format!(
                "xf ({}) and yf ({}) must have the same length",
                xf_s.len(),
                yf_s.len()
            )));
        }
        let n_src = xf_s.len();
        let n_wl = wl_s.len();
        let off_arr = match offset {
            Some((ox, oy)) if ox.len() == 6 && oy.len() == 6 => {
                let ax: [f64; 6] = ox.try_into().unwrap();
                let ay: [f64; 6] = oy.try_into().unwrap();
                Some((ax, ay))
            }
            Some(_) => {
                return Err(PyValueError::new_err(
                    "offset must be two 6-element sequences",
                ))
            }
            None => None,
        };
        let (x_flat, y_flat) = run_guarded(py, || {
            self.inner.trace(xf_s, yf_s, sca, wl_s, order, off_arr)
        })?;
        let x2 = ndarray::Array2::from_shape_vec((n_src, n_wl), x_flat)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let y2 = ndarray::Array2::from_shape_vec((n_src, n_wl), y_flat)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok((x2.into_pyarray(py), y2.into_pyarray(py)))
    }

    fn zeroth_source<'py>(
        &self,
        py: Python<'py>,
        xs: PyReadonlyArray1<'py, f64>,
        ys: PyReadonlyArray1<'py, f64>,
        sca: i32,
    ) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>)> {
        let xs_s = xs.as_slice()?;
        let ys_s = ys.as_slice()?;
        if xs_s.len() != ys_s.len() {
            return Err(PyValueError::new_err(format!(
                "xs ({}) and ys ({}) must have the same length",
                xs_s.len(),
                ys_s.len()
            )));
        }
        let (xf, yf) = run_guarded(py, || self.inner.zeroth_source(xs_s, ys_s, sca))?;
        Ok((xf.into_pyarray(py), yf.into_pyarray(py)))
    }
}

// ============================================================================
// Field Extraction (Phase 1)
// ============================================================================

#[pyfunction]
fn field_box_frac<'py>(
    py: Python<'py>,
    xr: PyReadonlyArray1<'py, f64>,
    half: i32,
    sigma: f64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    if half < 0 || !(sigma > 0.0) {
        return Err(PyValueError::new_err(
            "half must be >= 0 and sigma must be positive",
        ));
    }
    let xr_s = xr.as_slice()?;
    let bf = run_guarded(py, || {
        Ok(CompactSource::new(0, xr_s.to_vec(), half, sigma).box_frac)
    })?;
    Ok(bf.into_pyarray(py))
}

#[pyfunction]
fn field_paint_f32<'py>(
    mut img: PyReadwriteArray2<'py, f32>,
    row0: i32,
    xr: PyReadonlyArray1<'py, f64>,
    half: i32,
    sigma: f64,
    s_counts: PyReadonlyArray1<'py, f64>,
    sign: f64,
) -> PyResult<()> {
    let shape = img.shape().to_vec();
    let (ny, nx) = (shape[0], shape[1]);
    let xr_s = xr.as_slice()?;
    let sc_s = s_counts.as_slice()?;
    if xr_s.len() != sc_s.len() {
        return Err(PyValueError::new_err("xr and S must have the same length"));
    }
    if half < 0 || !(sigma > 0.0) {
        return Err(PyValueError::new_err(
            "half must be >= 0 and sigma must be positive",
        ));
    }
    let img_s = img
        .as_slice_mut()
        .map_err(|_| PyValueError::new_err("img must be C-contiguous"))?;
    let src = CompactSource {
        row0,
        xr: xr_s.to_vec(),
        half,
        sigma,
        box_frac: Vec::new(),
    };
    run_guarded_sync(|| {
        field_extract::paint_f32(img_s, ny, nx, &src, sc_s, sign);
        Ok(())
    })
}

#[pyfunction]
fn field_paint_f64<'py>(
    mut img: PyReadwriteArray2<'py, f64>,
    row0: i32,
    xr: PyReadonlyArray1<'py, f64>,
    half: i32,
    sigma: f64,
    s_counts: PyReadonlyArray1<'py, f64>,
    sign: f64,
) -> PyResult<()> {
    let shape = img.shape().to_vec();
    let (ny, nx) = (shape[0], shape[1]);
    let xr_s = xr.as_slice()?;
    let sc_s = s_counts.as_slice()?;
    if xr_s.len() != sc_s.len() {
        return Err(PyValueError::new_err("xr and S must have the same length"));
    }
    if half < 0 || !(sigma > 0.0) {
        return Err(PyValueError::new_err(
            "half must be >= 0 and sigma must be positive",
        ));
    }
    let img_s = img
        .as_slice_mut()
        .map_err(|_| PyValueError::new_err("img must be C-contiguous"))?;
    let src = CompactSource {
        row0,
        xr: xr_s.to_vec(),
        half,
        sigma,
        box_frac: Vec::new(),
    };
    run_guarded_sync(|| {
        field_extract::paint_f64(img_s, ny, nx, &src, sc_s, sign);
        Ok(())
    })
}

#[pyfunction]
fn field_smooth_counts<'py>(
    py: Python<'py>,
    c: PyReadonlyArray1<'py, f64>,
    box_frac: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let c_s = c.as_slice()?;
    let bf_s = box_frac.as_slice()?;
    if c_s.len() != bf_s.len() {
        return Err(PyValueError::new_err(
            "c and box_frac must have the same length",
        ));
    }
    let out = run_guarded(py, || Ok(field_extract::smooth_counts(c_s, bf_s)))?;
    Ok(out.into_pyarray(py))
}

#[pyfunction]
fn field_model_counts<'py>(
    py: Python<'py>,
    c: PyReadonlyArray1<'py, f64>,
    box_frac: PyReadonlyArray1<'py, f64>,
    phot: PyReadonlyArray1<'py, f64>,
    cap: f64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let c_s = c.as_slice()?;
    let bf_s = box_frac.as_slice()?;
    let p_s = phot.as_slice()?;
    if c_s.len() != bf_s.len() || c_s.len() != p_s.len() {
        return Err(PyValueError::new_err(
            "c, box_frac, and phot must have the same length",
        ));
    }
    let out = run_guarded(py, || Ok(field_extract::model_counts(c_s, bf_s, p_s, cap)))?;
    Ok(out.into_pyarray(py))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn field_crowding_f32<'py>(
    py: Python<'py>,
    model: PyReadonlyArray2<'py, f32>,
    row0s: Vec<i32>,
    xrs: Vec<PyReadonlyArray1<'py, f64>>,
    halves: Vec<i32>,
    sigmas: Vec<f64>,
    box_fracs: Vec<PyReadonlyArray1<'py, f64>>,
    s_list: Vec<PyReadonlyArray1<'py, f64>>,
) -> PyResult<f64> {
    let shape = model.shape();
    let (ny, nx) = (shape[0], shape[1]);
    let m_s = model.as_slice()?;
    let n = row0s.len();
    if xrs.len() != n
        || halves.len() != n
        || sigmas.len() != n
        || box_fracs.len() != n
        || s_list.len() != n
    {
        return Err(PyValueError::new_err("mismatched source list lengths"));
    }
    let mut srcs = Vec::with_capacity(n);
    let mut s_vecs = Vec::with_capacity(n);
    for i in 0..n {
        let xr_s = xrs[i].as_slice()?;
        let bf_s = box_fracs[i].as_slice()?;
        let sv_s = s_list[i].as_slice()?;
        if xr_s.len() != bf_s.len() || xr_s.len() != sv_s.len() {
            return Err(PyValueError::new_err("per-source array length mismatch"));
        }
        srcs.push(CompactSource {
            row0: row0s[i],
            xr: xr_s.to_vec(),
            half: halves[i],
            sigma: sigmas[i],
            box_frac: bf_s.to_vec(),
        });
        s_vecs.push(sv_s.to_vec());
    }
    run_guarded(py, || {
        Ok(field_extract::crowding_f32(m_s, ny, nx, &srcs, &s_vecs))
    })
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn field_crowding_f64<'py>(
    py: Python<'py>,
    model: PyReadonlyArray2<'py, f64>,
    row0s: Vec<i32>,
    xrs: Vec<PyReadonlyArray1<'py, f64>>,
    halves: Vec<i32>,
    sigmas: Vec<f64>,
    box_fracs: Vec<PyReadonlyArray1<'py, f64>>,
    s_list: Vec<PyReadonlyArray1<'py, f64>>,
) -> PyResult<f64> {
    let shape = model.shape();
    let (ny, nx) = (shape[0], shape[1]);
    let m_s = model.as_slice()?;
    let n = row0s.len();
    if xrs.len() != n
        || halves.len() != n
        || sigmas.len() != n
        || box_fracs.len() != n
        || s_list.len() != n
    {
        return Err(PyValueError::new_err("mismatched source list lengths"));
    }
    let mut srcs = Vec::with_capacity(n);
    let mut s_vecs = Vec::with_capacity(n);
    for i in 0..n {
        let xr_s = xrs[i].as_slice()?;
        let bf_s = box_fracs[i].as_slice()?;
        let sv_s = s_list[i].as_slice()?;
        if xr_s.len() != bf_s.len() || xr_s.len() != sv_s.len() {
            return Err(PyValueError::new_err("per-source array length mismatch"));
        }
        srcs.push(CompactSource {
            row0: row0s[i],
            xr: xr_s.to_vec(),
            half: halves[i],
            sigma: sigmas[i],
            box_frac: bf_s.to_vec(),
        });
        s_vecs.push(sv_s.to_vec());
    }
    run_guarded(py, || {
        Ok(field_extract::crowding_f64(m_s, ny, nx, &srcs, &s_vecs))
    })
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn field_box_extract<'py>(
    py: Python<'py>,
    img: PyReadonlyArray2<'py, f32>,
    e2: PyReadonlyArray2<'py, f32>,
    row0: i32,
    xr: PyReadonlyArray1<'py, f64>,
    half: i32,
    sigma: f64,
    box_frac: PyReadonlyArray1<'py, f64>,
    model: Option<PyReadonlyArray2<'py, f32>>,
    s_own: Option<PyReadonlyArray1<'py, f64>>,
    bright: Option<PyReadonlyArray2<'py, f32>>,
    contam_sigma: f64,
    net_bright: bool,
) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>)> {
    let shape = img.shape();
    let (ny, nx) = (shape[0], shape[1]);
    if e2.shape() != shape {
        return Err(PyValueError::new_err("img and e2 must have the same shape"));
    }
    let img_s = img.as_slice()?;
    let e2_s = e2.as_slice()?;
    let xr_s = xr.as_slice()?;
    let bf_s = box_frac.as_slice()?;
    if xr_s.len() != bf_s.len() {
        return Err(PyValueError::new_err(
            "xr and box_frac must have the same length",
        ));
    }
    if half < 0 || !(sigma > 0.0) {
        return Err(PyValueError::new_err(
            "half must be >= 0 and sigma must be positive",
        ));
    }
    let m_s = match &model {
        Some(m) => {
            if m.shape() != shape {
                return Err(PyValueError::new_err("model shape must match img"));
            }
            Some(m.as_slice()?)
        }
        None => None,
    };
    let s_s = match &s_own {
        Some(s) => {
            let sl = s.as_slice()?;
            if sl.len() != xr_s.len() {
                return Err(PyValueError::new_err("S length must match xr"));
            }
            Some(sl)
        }
        None => None,
    };
    let b_s = match &bright {
        Some(b) => {
            if b.shape() != shape {
                return Err(PyValueError::new_err("bright shape must match img"));
            }
            Some(b.as_slice()?)
        }
        None => None,
    };
    let src = CompactSource {
        row0,
        xr: xr_s.to_vec(),
        half,
        sigma,
        box_frac: bf_s.to_vec(),
    };
    let (c, v) = run_guarded(py, || {
        Ok(field_extract::box_extract_one(
            img_s,
            e2_s,
            ny,
            nx,
            &src,
            m_s,
            s_s,
            b_s,
            contam_sigma,
            net_bright,
            false,
        ))
    })?;
    Ok((c.into_pyarray(py), v.into_pyarray(py)))
}

#[pyfunction]
fn field_smoothed_excess<'py>(
    py: Python<'py>,
    d: PyReadonlyArray2<'py, f32>,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let shape = d.shape();
    let (ny, nx) = (shape[0], shape[1]);
    if ny < 64 || nx < 64 {
        return Err(PyValueError::new_err(
            "smoothed_excess requires an array of at least 64x64 pixels",
        ));
    }
    let d_s = d.as_slice()?;
    let out = run_guarded(py, || Ok(field_extract::smoothed_excess(d_s, ny, nx)))?;
    let arr = ndarray::Array2::from_shape_vec((ny, nx), out)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(arr.into_pyarray(py))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn field_mask_zeroth_all<'py>(
    py: Python<'py>,
    ny: usize,
    nx: usize,
    zx: PyReadonlyArray2<'py, f64>,
    zy: PyReadonlyArray2<'py, f64>,
    sigma: PyReadonlyArray1<'py, f64>,
    mag_z: PyReadonlyArray1<'py, f64>,
    zmag_mask: f64,
) -> PyResult<Bound<'py, PyArray2<bool>>> {
    if zx.shape() != zy.shape() {
        return Err(PyValueError::new_err("zx and zy must have the same shape"));
    }
    let (n_src, n_z) = (zx.shape()[0], zx.shape()[1]);
    let zx_s = zx.as_slice()?;
    let zy_s = zy.as_slice()?;
    let sig_s = sigma.as_slice()?;
    let mag_s = mag_z.as_slice()?;
    if sig_s.len() != n_src || mag_s.len() != n_src {
        return Err(PyValueError::new_err(
            "sigma and mag_z lengths must match zx rows",
        ));
    }
    let mask = run_guarded(py, || {
        let mut m = vec![0_u8; ny * nx];
        field_extract::mask_zeroth_all(&mut m, ny, nx, zx_s, zy_s, n_z, sig_s, mag_s, zmag_mask);
        Ok(m.into_iter().map(|v| v != 0).collect::<Vec<bool>>())
    })?;
    let arr = ndarray::Array2::from_shape_vec((ny, nx), mask)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(arr.into_pyarray(py))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn field_multipass_extract<'py>(
    py: Python<'py>,
    d: PyReadonlyArray2<'py, f32>,
    e2: PyReadonlyArray2<'py, f32>,
    bright: PyReadonlyArray2<'py, f32>,
    zmask: Option<PyReadonlyArray2<'py, bool>>,
    row0s: Vec<i32>,
    xrs: Vec<PyReadonlyArray1<'py, f64>>,
    halves: Vec<i32>,
    sigmas: Vec<f64>,
    s_phots: Vec<PyReadonlyArray1<'py, f64>>,
    return_model: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let shape = d.shape();
    let (ny, nx) = (shape[0], shape[1]);
    if e2.shape() != shape || bright.shape() != shape {
        return Err(PyValueError::new_err(
            "d, e2, and bright must have the same shape",
        ));
    }
    let d_s = d.as_slice()?;
    let e2_s = e2.as_slice()?;
    let b_s = bright.as_slice()?;
    let zm_vec: Option<Vec<u8>> = match &zmask {
        Some(z) => {
            if z.shape() != shape {
                return Err(PyValueError::new_err("zmask shape must match d"));
            }
            Some(z.as_slice()?.iter().map(|&v| u8::from(v)).collect())
        }
        None => None,
    };

    let n_src = row0s.len();
    if xrs.len() != n_src
        || halves.len() != n_src
        || sigmas.len() != n_src
        || s_phots.len() != n_src
    {
        return Err(PyValueError::new_err("mismatched source list lengths"));
    }
    let mut xr_vecs = Vec::with_capacity(n_src);
    let mut phot_vecs = Vec::with_capacity(n_src);
    for i in 0..n_src {
        let xr_i = xrs[i].as_slice()?;
        let sp_i = s_phots[i].as_slice()?;
        if xr_i.len() != sp_i.len() {
            return Err(PyValueError::new_err(
                "each source's xr and s_phot must have the same length",
            ));
        }
        if halves[i] < 0 || !(sigmas[i] > 0.0) {
            return Err(PyValueError::new_err(
                "half must be >= 0 and sigma must be positive",
            ));
        }
        xr_vecs.push(xr_i.to_vec());
        phot_vecs.push(sp_i.to_vec());
    }

    let res = run_guarded(py, || {
        let srcs: Vec<CompactSource> = (0..n_src)
            .map(|i| CompactSource::new(row0s[i], xr_vecs[i].clone(), halves[i], sigmas[i]))
            .collect();
        Ok(field_extract::multipass_extract(
            d_s,
            e2_s,
            b_s,
            zm_vec.as_deref(),
            ny,
            nx,
            &srcs,
            &phot_vecs,
            return_model,
        ))
    })?;

    let out = PyDict::new(py);
    out.set_item("counts", res.counts.into_pyarray(py))?;
    out.set_item("var", res.var.into_pyarray(py))?;
    out.set_item("overlap", res.overlap.into_pyarray(py))?;
    out.set_item("zeroth", res.zeroth_flags.into_pyarray(py))?;
    out.set_item("crowding", res.crowding)?;
    out.set_item("crowded", res.crowded)?;
    if return_model {
        let arr = ndarray::Array2::from_shape_vec((ny, nx), res.model)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        out.set_item("model", arr.into_pyarray(py))?;
    }
    Ok(out)
}

// ============================================================================
// Field Combine (Phase 1)
// ============================================================================

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn field_frame_spectrum<'py>(
    py: Python<'py>,
    row0: i64,
    counts: PyReadonlyArray1<'py, f64>,
    var: PyReadonlyArray1<'py, f64>,
    ty: PyReadonlyArray1<'py, f64>,
    lam_um: PyReadonlyArray1<'py, f64>,
    wl_t: PyReadonlyArray1<'py, f64>,
    sens_t: PyReadonlyArray1<'py, f64>,
    step_t: PyReadonlyArray1<'py, f64>,
    row_shift: f64,
    grid: PyReadonlyArray1<'py, f64>,
) -> PyResult<
    Option<(
        Bound<'py, PyArray1<f64>>,
        Bound<'py, PyArray1<f64>>,
        Bound<'py, PyArray1<f64>>,
    )>,
> {
    let c_s = counts.as_slice()?;
    let v_s = var.as_slice()?;
    let ty_s = ty.as_slice()?;
    let lam_s = lam_um.as_slice()?;
    let wl_s = wl_t.as_slice()?;
    let sens_s = sens_t.as_slice()?;
    let step_s = step_t.as_slice()?;
    let g_s = grid.as_slice()?;
    if c_s.len() != v_s.len() {
        return Err(PyValueError::new_err(
            "counts and var must have the same length",
        ));
    }
    if ty_s.len() != lam_s.len() {
        return Err(PyValueError::new_err(
            "ty and lam_um must have the same length",
        ));
    }
    if wl_s.len() != sens_s.len() || wl_s.len() != step_s.len() {
        return Err(PyValueError::new_err(
            "wl_t, sens_t, and step_t must have the same length",
        ));
    }
    let res = run_guarded(py, || {
        Ok(field_combine::frame_spectrum(
            row0, c_s, v_s, ty_s, lam_s, wl_s, sens_s, step_s, row_shift, g_s,
        ))
    })?;
    Ok(res.map(|(f, e, l)| (f.into_pyarray(py), e.into_pyarray(py), l.into_pyarray(py))))
}

#[pyfunction]
fn field_on_grid<'py>(
    py: Python<'py>,
    lam: PyReadonlyArray1<'py, f64>,
    v: PyReadonlyArray1<'py, f64>,
    grid: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let l_s = lam.as_slice()?;
    let v_s = v.as_slice()?;
    let g_s = grid.as_slice()?;
    if l_s.len() != v_s.len() {
        return Err(PyValueError::new_err("lam and v must have the same length"));
    }
    let out = run_guarded(py, || Ok(field_combine::on_grid(l_s, v_s, g_s)))?;
    Ok(out.into_pyarray(py))
}

#[pyfunction]
fn field_stack<'py>(
    py: Python<'py>,
    f: PyReadonlyArray2<'py, f64>,
    e: PyReadonlyArray2<'py, f64>,
) -> PyResult<(
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<u64>>,
)> {
    let shape = f.shape();
    if e.shape() != shape {
        return Err(PyValueError::new_err("F and E must have the same shape"));
    }
    let (nf, ng) = (shape[0], shape[1]);
    let f_s = f.as_slice()?;
    let e_s = e.as_slice()?;
    let (fl, er, nexp) = run_guarded(py, || Ok(field_combine::stack(f_s, e_s, nf, ng)))?;
    Ok((
        fl.into_pyarray(py),
        er.into_pyarray(py),
        nexp.into_pyarray(py),
    ))
}

// ============================================================================
// Field Lines (Phase 1)
// ============================================================================

#[pyfunction]
fn lines_running_median<'py>(
    py: Python<'py>,
    f: PyReadonlyArray1<'py, f64>,
    width: usize,
    min_periods: usize,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let f_s = f.as_slice()?;
    let out = run_guarded(py, || Ok(stats::rolling_median(f_s, width, min_periods)))?;
    Ok(out.into_pyarray(py))
}

#[pyfunction]
fn lines_matched_filter<'py>(
    py: Python<'py>,
    f: PyReadonlyArray1<'py, f64>,
    e: PyReadonlyArray1<'py, f64>,
    sigma: f64,
) -> PyResult<(
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
)> {
    let f_s = f.as_slice()?;
    let e_s = e.as_slice()?;
    if f_s.len() != e_s.len() {
        return Err(PyValueError::new_err("f and e must have the same length"));
    }
    if !(sigma > 0.0) {
        return Err(PyValueError::new_err("sigma must be positive"));
    }
    let (a, ae, snr) = run_guarded(py, || Ok(field_lines::matched_filter(f_s, e_s, sigma)))?;
    Ok((
        a.into_pyarray(py),
        ae.into_pyarray(py),
        snr.into_pyarray(py),
    ))
}

#[pyfunction]
fn lines_fit_line<'py>(
    py: Python<'py>,
    grid: PyReadonlyArray1<'py, f64>,
    f: PyReadonlyArray1<'py, f64>,
    e: PyReadonlyArray1<'py, f64>,
    lam: f64,
    comps: Vec<CompSpec>,
    sigma_max: f64,
) -> PyResult<
    Option<(
        Bound<'py, PyArray2<f64>>,
        Bound<'py, numpy::PyArray3<f64>>,
        Bound<'py, PyArray1<f64>>,
        Bound<'py, PyArray1<f64>>,
    )>,
> {
    let grid_s = grid.as_slice()?;
    let f_s = f.as_slice()?;
    let e_s = e.as_slice()?;
    if grid_s.len() != f_s.len() || grid_s.len() != e_s.len() {
        return Err(PyValueError::new_err(
            "grid, f, and e must have the same length",
        ));
    }
    if grid_s.len() < 2 {
        return Ok(None);
    }
    if comps.is_empty() {
        return Err(PyValueError::new_err("comps must not be empty"));
    }
    let res = run_guarded(py, || {
        Ok(field_lines::fit_line(
            grid_s, f_s, e_s, lam, &comps, sigma_max,
        ))
    })?;
    match res {
        None => Ok(None),
        Some(lf) => {
            let nk = lf.wt.len();
            let np = lf.n_param;
            let p_flat: Vec<f64> = lf.p.into_iter().flatten().collect();
            let cov_flat: Vec<f64> = lf.cov.into_iter().flatten().collect();
            let p2 = ndarray::Array2::from_shape_vec((nk, np), p_flat)
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
            let cov3 = ndarray::Array3::from_shape_vec((nk, np, np), cov_flat)
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
            Ok(Some((
                p2.into_pyarray(py),
                cov3.into_pyarray(py),
                lf.wt.into_pyarray(py),
                lf.sig.into_pyarray(py),
            )))
        }
    }
}

#[pyfunction]
fn lines_box_fraction(py: Python<'_>, n: i32, re_q: i32, half: i32) -> PyResult<f64> {
    if n <= 0 || re_q < 0 || half < 0 {
        return Err(PyValueError::new_err(
            "n must be positive and re_q, half must be non-negative",
        ));
    }
    run_guarded(py, || Ok(field_lines::box_fraction(n, re_q, half)))
}

#[pyfunction]
fn lines_find_lines<'py>(
    py: Python<'py>,
    grid: PyReadonlyArray1<'py, f64>,
    f: PyReadonlyArray1<'py, f64>,
    e: PyReadonlyArray1<'py, f64>,
    sigma: f64,
) -> PyResult<(Bound<'py, PyList>, Option<Bound<'py, PyArray1<f64>>>)> {
    let g_s = grid.as_slice()?;
    let f_s = f.as_slice()?;
    let e_s = e.as_slice()?;
    if g_s.len() != f_s.len() || g_s.len() != e_s.len() {
        return Err(PyValueError::new_err(
            "grid, f, and e must have the same length",
        ));
    }
    if !(sigma > 0.0) {
        return Err(PyValueError::new_err("sigma must be positive"));
    }
    if g_s.len() < 2 {
        return Ok((PyList::empty(py), None));
    }
    let (peaks, snr) = run_guarded(py, || Ok(field_lines::find_lines(g_s, f_s, e_s, sigma)))?;
    let plist = PyList::empty(py);
    for p in peaks {
        let d = PyDict::new(py);
        d.set_item("i", p.i)?;
        d.set_item("lam", p.lam)?;
        d.set_item("snr", p.snr)?;
        d.set_item("a", p.a)?;
        d.set_item("a_err", p.a_err)?;
        d.set_item("cont", p.cont)?;
        d.set_item("err_scale", p.err_scale)?;
        plist.append(d)?;
    }
    Ok((plist, snr.map(|v| v.into_pyarray(py))))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn lines_find_all<'py>(
    py: Python<'py>,
    grid: PyReadonlyArray1<'py, f64>,
    flux: PyReadonlyArray2<'py, f32>,
    err: PyReadonlyArray2<'py, f32>,
    nexp: PyReadonlyArray2<'py, u8>,
    zeroth: PyReadonlyArray2<'py, bool>,
    overlap: PyReadonlyArray2<'py, f32>,
    half: PyReadonlyArray1<'py, u8>,
    shape_r: PyReadonlyArray1<'py, f64>,
    is_dev: Vec<bool>,
    z_phot: PyReadonlyArray1<'py, f64>,
    z_lo: PyReadonlyArray1<'py, f64>,
    z_hi: PyReadonlyArray1<'py, f64>,
    sign: f64,
) -> PyResult<(Bound<'py, PyDict>, Bound<'py, PyDict>)> {
    let grid_s = grid.as_slice()?;
    let shape = flux.shape();
    let (n_src, n_grid) = (shape[0], shape[1]);
    if grid_s.len() != n_grid
        || err.shape() != shape
        || nexp.shape() != shape
        || zeroth.shape() != shape
        || overlap.shape() != shape
    {
        return Err(PyValueError::new_err(
            "flux, err, nexp, zeroth, overlap shapes must match (n_src, len(grid))",
        ));
    }
    let flux_s = flux.as_slice()?;
    let err_s = err.as_slice()?;
    let nexp_s = nexp.as_slice()?;
    let zeroth_u8: Vec<u8> = zeroth.as_slice()?.iter().map(|&b| u8::from(b)).collect();
    let overlap_s = overlap.as_slice()?;
    let half_s = half.as_slice()?;
    let shape_r_s = shape_r.as_slice()?;
    let zp_s = z_phot.as_slice()?;
    let zlo_s = z_lo.as_slice()?;
    let zhi_s = z_hi.as_slice()?;
    if half_s.len() != n_src
        || shape_r_s.len() != n_src
        || is_dev.len() != n_src
        || zp_s.len() != n_src
        || zlo_s.len() != n_src
        || zhi_s.len() != n_src
    {
        return Err(PyValueError::new_err(
            "per-source metadata lengths must match flux rows",
        ));
    }

    let (lines, objs) = run_guarded(py, || {
        Ok(field_lines::find_all_spectra(
            grid_s, flux_s, err_s, nexp_s, &zeroth_u8, overlap_s, half_s, shape_r_s, &is_dev, zp_s,
            zlo_s, zhi_s, sign,
        ))
    })?;

    // Pack line candidates as column-oriented dict for fast DataFrame construction
    let nl = lines.len();
    let mut l_src_idx = Vec::with_capacity(nl);
    let mut l_lam = Vec::with_capacity(nl);
    let mut l_snr = Vec::with_capacity(nl);
    let mut l_flux = Vec::with_capacity(nl);
    let mut l_flux_err = Vec::with_capacity(nl);
    let mut l_sigma_fit = Vec::with_capacity(nl);
    let mut l_cont = Vec::with_capacity(nl);
    let mut l_ew_obs = Vec::with_capacity(nl);
    let mut l_zeroth = Vec::with_capacity(nl);
    let mut l_overlap = Vec::with_capacity(nl);
    let mut l_nexp = Vec::with_capacity(nl);
    let mut l_err_scale = Vec::with_capacity(nl);
    for c in lines {
        l_src_idx.push(c.src_idx as i64);
        l_lam.push(c.lam);
        l_snr.push(c.snr);
        l_flux.push(c.flux);
        l_flux_err.push(c.flux_err);
        l_sigma_fit.push(c.sigma_fit);
        l_cont.push(c.cont);
        l_ew_obs.push(c.ew_obs);
        l_zeroth.push(c.zeroth);
        l_overlap.push(c.overlap);
        l_nexp.push(c.nexp as i64);
        l_err_scale.push(c.err_scale);
    }
    let ldict = PyDict::new(py);
    ldict.set_item("src_idx", l_src_idx.into_pyarray(py))?;
    ldict.set_item("lam", l_lam.into_pyarray(py))?;
    ldict.set_item("snr", l_snr.into_pyarray(py))?;
    ldict.set_item("flux", l_flux.into_pyarray(py))?;
    ldict.set_item("flux_err", l_flux_err.into_pyarray(py))?;
    ldict.set_item("sigma_fit", l_sigma_fit.into_pyarray(py))?;
    ldict.set_item("cont", l_cont.into_pyarray(py))?;
    ldict.set_item("ew_obs", l_ew_obs.into_pyarray(py))?;
    ldict.set_item("zeroth", l_zeroth.into_pyarray(py))?;
    ldict.set_item("overlap", l_overlap.into_pyarray(py))?;
    ldict.set_item("nexp", l_nexp.into_pyarray(py))?;
    ldict.set_item("err_scale", l_err_scale.into_pyarray(py))?;

    // Pack object summaries
    let no = objs.len();
    let any_peaks = objs.iter().any(|o| o.has_peaks);
    let any_ha = objs.iter().any(|o| o.has_ha_split);
    let mut sigma_nm = Vec::with_capacity(no);
    let mut lam_min = Vec::with_capacity(no);
    let mut lam_max = Vec::with_capacity(no);
    let mut cover_nm = Vec::with_capacity(no);
    let mut nexp_med = Vec::with_capacity(no);
    let mut n_lines = Vec::with_capacity(no);
    let mut apcor = Vec::with_capacity(no);
    let mut z_cols: [Vec<f64>; 6] = Default::default();
    let mut best_line: Vec<Option<&str>> = Vec::with_capacity(no);
    let mut z_best = Vec::with_capacity(no);
    let mut n_match = Vec::with_capacity(no);
    let mut z_conf: Vec<Option<&str>> = Vec::with_capacity(no);
    let mut l1_lam = Vec::with_capacity(no);
    let mut l1_snr = Vec::with_capacity(no);
    let mut l1_flux = Vec::with_capacity(no);
    let mut l1_flux_err = Vec::with_capacity(no);
    let mut l1_sigma = Vec::with_capacity(no);
    let mut ha_flux = Vec::with_capacity(no);
    let mut ha_flux_err = Vec::with_capacity(no);
    let mut nii_flux = Vec::with_capacity(no);
    let mut nii_flux_err = Vec::with_capacity(no);

    for o in objs {
        sigma_nm.push(o.sigma_nm);
        lam_min.push(o.lam_min);
        lam_max.push(o.lam_max);
        cover_nm.push(o.cover_nm as i64);
        nexp_med.push(o.nexp_med);
        n_lines.push(o.n_lines as i64);
        apcor.push(o.apcor);
        if any_peaks {
            for k in 0..6 {
                z_cols[k].push(o.z_by_primary[k]);
            }
            best_line.push(if o.has_peaks { Some(o.best_line) } else { None });
            z_best.push(o.z_best);
            n_match.push(if o.has_peaks {
                o.n_match as f64
            } else {
                f64::NAN
            });
            z_conf.push(if o.has_peaks { Some(o.z_conf) } else { None });
            l1_lam.push(o.l1_lam);
            l1_snr.push(o.l1_snr);
            l1_flux.push(o.l1_flux);
            l1_flux_err.push(o.l1_flux_err);
            l1_sigma.push(o.l1_sigma);
        }
        if any_ha {
            ha_flux.push(o.ha_flux);
            ha_flux_err.push(o.ha_flux_err);
            nii_flux.push(o.nii_flux);
            nii_flux_err.push(o.nii_flux_err);
        }
    }

    let odict = PyDict::new(py);
    odict.set_item("sigma_nm", sigma_nm.into_pyarray(py))?;
    odict.set_item("lam_min", lam_min.into_pyarray(py))?;
    odict.set_item("lam_max", lam_max.into_pyarray(py))?;
    odict.set_item("cover_nm", cover_nm.into_pyarray(py))?;
    odict.set_item("nexp_med", nexp_med.into_pyarray(py))?;
    odict.set_item("n_lines", n_lines.into_pyarray(py))?;
    odict.set_item("apcor", apcor.into_pyarray(py))?;
    if any_peaks {
        for (k, name) in field_lines::PRIMARY.iter().enumerate() {
            odict.set_item(format!("z_{name}"), z_cols[k].clone().into_pyarray(py))?;
        }
        odict.set_item("best_line", best_line)?;
        odict.set_item("z_best", z_best.into_pyarray(py))?;
        odict.set_item("n_match", n_match.into_pyarray(py))?;
        odict.set_item("z_conf", z_conf)?;
        odict.set_item("l1_lam", l1_lam.into_pyarray(py))?;
        odict.set_item("l1_snr", l1_snr.into_pyarray(py))?;
        odict.set_item("l1_flux", l1_flux.into_pyarray(py))?;
        odict.set_item("l1_flux_err", l1_flux_err.into_pyarray(py))?;
        odict.set_item("l1_sigma", l1_sigma.into_pyarray(py))?;
    }
    if any_ha {
        odict.set_item("ha_flux", ha_flux.into_pyarray(py))?;
        odict.set_item("ha_flux_err", ha_flux_err.into_pyarray(py))?;
        odict.set_item("nii_flux", nii_flux.into_pyarray(py))?;
        odict.set_item("nii_flux_err", nii_flux_err.into_pyarray(py))?;
    }

    Ok((ldict, odict))
}

fn export_constants(m: &Bound<'_, PyModule>) -> PyResult<()> {
    // GDPS
    m.add("GDPS_ZEROTH_UM", gdps::ZEROTH_UM)?;
    m.add("GDPS_WFI_CEN_V2_REF", gdps::WFI_CEN_V2_REF)?;
    m.add("GDPS_WFI_CEN_V3_REF", gdps::WFI_CEN_V3_REF)?;
    m.add("GDPS_WFI_CEN_V3_IDL_Y_ANGLE", gdps::WFI_CEN_V3_IDL_Y_ANGLE)?;

    // Field extract
    m.add("FIELD_PHOT_CAP", field_extract::PHOT_CAP)?;
    m.add("FIELD_CROWDED_OVERLAP", field_extract::CROWDED_OVERLAP)?;
    m.add("FIELD_CROWDED_PHOT_CAP", field_extract::CROWDED_PHOT_CAP)?;
    m.add(
        "FIELD_CROWDED_CONTAM_SIGMA",
        field_extract::CROWDED_CONTAM_SIGMA,
    )?;
    m.add("FIELD_CROWDED_NPASS", field_extract::CROWDED_NPASS)?;
    m.add("FIELD_BRIGHT_T", field_extract::BRIGHT_T)?;
    m.add("FIELD_SIDE_TOL", field_extract::SIDE_TOL)?;
    m.add("FIELD_OWN_WING", field_extract::OWN_WING)?;
    m.add("FIELD_SIDE_SIGMA", field_extract::SIDE_SIGMA)?;
    m.add("FIELD_CONTAM_SIGMA", field_extract::CONTAM_SIGMA)?;
    m.add("FIELD_MIN_PROFILE", field_extract::MIN_PROFILE)?;
    m.add("FIELD_NPASS", field_extract::NPASS)?;
    m.add("FIELD_SMOOTH_ROWS", field_extract::SMOOTH_ROWS)?;
    m.add(
        "FIELD_SIDE",
        (field_extract::SIDE_LO, field_extract::SIDE_HI),
    )?;
    m.add(
        "FIELD_ZEROTH_PAD",
        (field_extract::ZEROTH_PAD_X, field_extract::ZEROTH_PAD_Y),
    )?;

    // Field lines
    m.add("LINES_PIX", field_lines::PIX)?;
    m.add("LINES_APCOR", field_lines::apcor())?;
    m.add("LINES_APCOR_HALF", field_lines::APCOR_HALF)?;
    m.add("LINES_PSF_SIGMA_PX", field_lines::PSF_SIGMA_PX)?;
    m.add(
        "LINES_SERSIC_BN",
        vec![
            (1_i32, field_lines::SERSIC_BN_1),
            (4_i32, field_lines::SERSIC_BN_4),
        ],
    )?;
    m.add("LINES_SNR_MIN", field_lines::SNR_MIN)?;
    m.add("LINES_EDGE", (field_lines::EDGE_LO, field_lines::EDGE_HI))?;
    m.add("LINES_WAVELENGTHS", field_lines::LINES.to_vec())?;
    m.add("LINES_PRIMARY", field_lines::PRIMARY.to_vec())?;
    m.add("LINES_PHOTZ_TOL", field_lines::PHOTZ_TOL)?;
    m.add("LINES_CONT_NM", field_lines::CONT_NM)?;
    m.add("LINES_FLUX_CGS", field_lines::FLUX_CGS)?;
    m.add("LINES_SIGMA_MIN", field_lines::SIGMA_MIN)?;
    m.add("LINES_SIGMA_MAX", field_lines::SIGMA_MAX)?;
    m.add("LINES_NSIGMA", field_lines::NSIGMA)?;
    m.add("LINES_SHIFTS", field_lines::SHIFTS.to_vec())?;
    m.add("LINES_MIN_FIT_POINTS", field_lines::MIN_FIT_POINTS)?;
    m.add("LINES_NII_RATIO", field_lines::NII_RATIO)?;

    // Field combine
    m.add("COMBINE_TO_CGS", field_combine::TO_CGS)?;
    m.add("COMBINE_MIN_SENS", field_combine::MIN_SENS)?;
    m.add("COMBINE_MAX_GAP", field_combine::MAX_GAP)?;
    m.add("COMBINE_MIN_POINTS", field_combine::MIN_POINTS)?;

    // Field imaging
    m.add("IMAGING_MIN_TIE", field_imaging::MIN_TIE)?;
    m.add("IMAGING_MIN_AFFINE", field_imaging::MIN_AFFINE)?;

    // Geometry
    m.add("GEOM_BAND", geometry::BAND)?;

    // Ramp
    m.add("RAMP_FRAME_TIME", ramp::FRAME_TIME)?;
    m.add("RAMP_SATURATION", ramp::SATURATION)?;
    m.add("RAMP_GAIN", ramp::GAIN)?;
    m.add("RAMP_NPIX", ramp::NPIX)?;
    m.add("RAMP_NREF", ramp::NREF)?;
    m.add("RAMP_CHAN", ramp::CHAN)?;
    m.add("RAMP_DO_NOT_USE", ramp::DO_NOT_USE)?;
    m.add("RAMP_SATURATED", ramp::SATURATED)?;
    m.add("RAMP_JUMP_DET", ramp::JUMP_DET)?;

    Ok(())
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    export_constants(m)?;
    m.add_function(wrap_pyfunction!(core_version, m)?)?;
    // GDPS
    m.add_class::<PyOpticalModel>()?;
    m.add_function(wrap_pyfunction!(gdps_wfi_cen_pointing, m)?)?;
    m.add_function(wrap_pyfunction!(gdps_sky_to_field, m)?)?;
    m.add_function(wrap_pyfunction!(gdps_field_to_sky, m)?)?;
    // Field extract
    m.add_function(wrap_pyfunction!(field_box_frac, m)?)?;
    m.add_function(wrap_pyfunction!(field_paint_f32, m)?)?;
    m.add_function(wrap_pyfunction!(field_paint_f64, m)?)?;
    m.add_function(wrap_pyfunction!(field_smooth_counts, m)?)?;
    m.add_function(wrap_pyfunction!(field_model_counts, m)?)?;
    m.add_function(wrap_pyfunction!(field_crowding_f32, m)?)?;
    m.add_function(wrap_pyfunction!(field_crowding_f64, m)?)?;
    m.add_function(wrap_pyfunction!(field_box_extract, m)?)?;
    m.add_function(wrap_pyfunction!(field_smoothed_excess, m)?)?;
    m.add_function(wrap_pyfunction!(field_mask_zeroth_all, m)?)?;
    m.add_function(wrap_pyfunction!(field_multipass_extract, m)?)?;
    // Field combine
    m.add_function(wrap_pyfunction!(field_frame_spectrum, m)?)?;
    m.add_function(wrap_pyfunction!(field_on_grid, m)?)?;
    m.add_function(wrap_pyfunction!(field_stack, m)?)?;
    // Field lines
    m.add_function(wrap_pyfunction!(lines_running_median, m)?)?;
    m.add_function(wrap_pyfunction!(lines_matched_filter, m)?)?;
    m.add_function(wrap_pyfunction!(lines_fit_line, m)?)?;
    m.add_function(wrap_pyfunction!(lines_box_fraction, m)?)?;
    m.add_function(wrap_pyfunction!(lines_find_lines, m)?)?;
    m.add_function(wrap_pyfunction!(lines_find_all, m)?)?;
    phase2::register(m)?;
    Ok(())
}
