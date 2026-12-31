mod phase2;

use std::path::Path;

use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2, PyReadwriteArray2,
    PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use roman_slitless_core::field_combine;
use roman_slitless_core::field_extract::{self, CompactSource};
use roman_slitless_core::field_lines::{self, CompSpec};
use roman_slitless_core::gdps::{self, OpticalModel};
use roman_slitless_core::stats;

#[pyfunction]
fn core_version() -> &'static str {
    roman_slitless_core::version()
}

// ============================================================================
// GDPS Optical Model & Pointing
// ============================================================================

#[pyfunction]
fn gdps_wfi_cen_pointing(ra_v1: f64, dec_v1: f64, pa_v3: f64, k: f64) -> (f64, f64, f64) {
    gdps::wfi_cen_pointing(ra_v1, dec_v1, pa_v3, k)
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
    let (xf, yf) = py.allow_threads(|| gdps::sky_to_field(ra_s, dec_s, ra0, dec0, pa0, k));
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
    let (ra, dec) = py.allow_threads(|| gdps::field_to_sky(xf_s, yf_s, ra0, dec0, pa0, k));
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
        let inner = OpticalModel::from_yaml_file(Path::new(path))
            .map_err(PyValueError::new_err)?;
        Ok(Self { inner })
    }

    fn set_distortion_from(&mut self, other: &PyOpticalModel) {
        self.inner.distortion = other.inner.distortion.clone();
    }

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
        let n_src = xf_s.len();
        let n_wl = wl_s.len();
        let off_arr = match offset {
            Some((ox, oy)) if ox.len() == 6 && oy.len() == 6 => {
                let ax: [f64; 6] = ox.try_into().unwrap();
                let ay: [f64; 6] = oy.try_into().unwrap();
                Some((ax, ay))
            }
            Some(_) => return Err(PyValueError::new_err("offset must be two 6-element sequences")),
            None => None,
        };
        let (x_flat, y_flat) = py
            .allow_threads(|| self.inner.trace(xf_s, yf_s, sca, wl_s, order, off_arr))
            .map_err(PyValueError::new_err)?;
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
        let (xf, yf) = py
            .allow_threads(|| self.inner.zeroth_source(xs_s, ys_s, sca))
            .map_err(PyValueError::new_err)?;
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
    let xr_s = xr.as_slice()?;
    let bf = py.allow_threads(|| CompactSource::new(0, xr_s.to_vec(), half, sigma).box_frac);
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
    let img_s = img
        .as_slice_mut()
        .map_err(|_| PyValueError::new_err("img must be C-contiguous"))?;
    let src = CompactSource {
        row0,
        xr: xr.as_slice()?.to_vec(),
        half,
        sigma,
        box_frac: Vec::new(),
    };
    field_extract::paint_f32(img_s, ny, nx, &src, s_counts.as_slice()?, sign);
    Ok(())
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
    let img_s = img
        .as_slice_mut()
        .map_err(|_| PyValueError::new_err("img must be C-contiguous"))?;
    let src = CompactSource {
        row0,
        xr: xr.as_slice()?.to_vec(),
        half,
        sigma,
        box_frac: Vec::new(),
    };
    field_extract::paint_f64(img_s, ny, nx, &src, s_counts.as_slice()?, sign);
    Ok(())
}

#[pyfunction]
fn field_smooth_counts<'py>(
    py: Python<'py>,
    c: PyReadonlyArray1<'py, f64>,
    box_frac: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let out = field_extract::smooth_counts(c.as_slice()?, box_frac.as_slice()?);
    Ok(out.into_pyarray(py))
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
    let img_s = img.as_slice()?;
    let e2_s = e2.as_slice()?;
    let m_s = match &model {
        Some(m) => Some(m.as_slice()?),
        None => None,
    };
    let s_s = match &s_own {
        Some(s) => Some(s.as_slice()?),
        None => None,
    };
    let b_s = match &bright {
        Some(b) => Some(b.as_slice()?),
        None => None,
    };
    let src = CompactSource {
        row0,
        xr: xr.as_slice()?.to_vec(),
        half,
        sigma,
        box_frac: box_frac.as_slice()?.to_vec(),
    };
    let (c, v) = py.allow_threads(|| {
        field_extract::box_extract_one(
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
        )
    });
    Ok((c.into_pyarray(py), v.into_pyarray(py)))
}

#[pyfunction]
fn field_smoothed_excess<'py>(
    py: Python<'py>,
    d: PyReadonlyArray2<'py, f32>,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let shape = d.shape();
    let (ny, nx) = (shape[0], shape[1]);
    let d_s = d.as_slice()?;
    let out = py.allow_threads(|| field_extract::smoothed_excess(d_s, ny, nx));
    let arr = ndarray::Array2::from_shape_vec((ny, nx), out)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(arr.into_pyarray(py))
}

#[pyfunction]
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
    let n_z = zx.shape()[1];
    let zx_s = zx.as_slice()?;
    let zy_s = zy.as_slice()?;
    let sig_s = sigma.as_slice()?;
    let mag_s = mag_z.as_slice()?;
    let mask = py.allow_threads(|| {
        let mut m = vec![0_u8; ny * nx];
        field_extract::mask_zeroth_all(&mut m, ny, nx, zx_s, zy_s, n_z, sig_s, mag_s, zmag_mask);
        m.into_iter().map(|v| v != 0).collect::<Vec<bool>>()
    });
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
    let d_s = d.as_slice()?;
    let e2_s = e2.as_slice()?;
    let b_s = bright.as_slice()?;
    let zm_vec: Option<Vec<u8>> = match &zmask {
        Some(z) => Some(z.as_slice()?.iter().map(|&v| u8::from(v)).collect()),
        None => None,
    };

    let n_src = row0s.len();
    let mut xr_vecs = Vec::with_capacity(n_src);
    let mut phot_vecs = Vec::with_capacity(n_src);
    for i in 0..n_src {
        xr_vecs.push(xrs[i].as_slice()?.to_vec());
        phot_vecs.push(s_phots[i].as_slice()?.to_vec());
    }

    let res = py.allow_threads(|| {
        let srcs: Vec<CompactSource> = (0..n_src)
            .map(|i| CompactSource::new(row0s[i], xr_vecs[i].clone(), halves[i], sigmas[i]))
            .collect();
        field_extract::multipass_extract(
            d_s,
            e2_s,
            b_s,
            zm_vec.as_deref(),
            ny,
            nx,
            &srcs,
            &phot_vecs,
            return_model,
        )
    });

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
    let res = field_combine::frame_spectrum(
        row0,
        counts.as_slice()?,
        var.as_slice()?,
        ty.as_slice()?,
        lam_um.as_slice()?,
        wl_t.as_slice()?,
        sens_t.as_slice()?,
        step_t.as_slice()?,
        row_shift,
        grid.as_slice()?,
    );
    Ok(res.map(|(f, e, l)| (f.into_pyarray(py), e.into_pyarray(py), l.into_pyarray(py))))
}

#[pyfunction]
fn field_on_grid<'py>(
    py: Python<'py>,
    lam: PyReadonlyArray1<'py, f64>,
    v: PyReadonlyArray1<'py, f64>,
    grid: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let out = field_combine::on_grid(lam.as_slice()?, v.as_slice()?, grid.as_slice()?);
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
    let (nf, ng) = (shape[0], shape[1]);
    let f_s = f.as_slice()?;
    let e_s = e.as_slice()?;
    let (fl, er, nexp) = py.allow_threads(|| field_combine::stack(f_s, e_s, nf, ng));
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
    let out = stats::rolling_median(f.as_slice()?, width, min_periods);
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
    let (a, ae, snr) = field_lines::matched_filter(f.as_slice()?, e.as_slice()?, sigma);
    Ok((a.into_pyarray(py), ae.into_pyarray(py), snr.into_pyarray(py)))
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
    let res = py.allow_threads(|| field_lines::fit_line(grid_s, f_s, e_s, lam, &comps, sigma_max));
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
fn lines_box_fraction(n: i32, re_q: i32, half: i32) -> f64 {
    field_lines::box_fraction(n, re_q, half)
}

#[pyfunction]
fn lines_find_lines<'py>(
    py: Python<'py>,
    grid: PyReadonlyArray1<'py, f64>,
    f: PyReadonlyArray1<'py, f64>,
    e: PyReadonlyArray1<'py, f64>,
    sigma: f64,
) -> PyResult<(Bound<'py, PyList>, Option<Bound<'py, PyArray1<f64>>>)> {
    let (peaks, snr) = field_lines::find_lines(grid.as_slice()?, f.as_slice()?, e.as_slice()?, sigma);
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

    let (lines, objs) = py.allow_threads(|| {
        field_lines::find_all_spectra(
            grid_s,
            flux_s,
            err_s,
            nexp_s,
            &zeroth_u8,
            overlap_s,
            half_s,
            shape_r_s,
            &is_dev,
            zp_s,
            zlo_s,
            zhi_s,
            sign,
        )
    });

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
            n_match.push(if o.has_peaks { o.n_match as f64 } else { f64::NAN });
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

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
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
