use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3,
    PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use roman_slitless_core::{extract, field_imaging, geometry, ramp};

use crate::run_guarded;

// ============================================================================
// Ramp (Phase 2)
// ============================================================================

#[pyfunction]
fn ramp_ols_slope<'py>(
    py: Python<'py>,
    v: PyReadonlyArray3<'py, f32>,
    t: PyReadonlyArray1<'py, f64>,
    ok: Option<PyReadonlyArray3<'py, bool>>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let shape = v.shape();
    let (nr, ny, nx) = (shape[0], shape[1], shape[2]);
    let v_s = v.as_slice()?;
    let t_s = t.as_slice()?;
    if t_s.len() != nr || nr < 2 {
        return Err(PyValueError::new_err(format!(
            "need >= 2 resultants and one time per resultant ({nr} resultants, {} times)",
            t_s.len()
        )));
    }
    let ok_vec: Option<Vec<u8>> = match &ok {
        Some(m) => {
            if m.shape() != shape {
                return Err(PyValueError::new_err("ok shape must match v"));
            }
            Some(m.as_slice()?.iter().map(|&b| u8::from(b)).collect())
        }
        None => None,
    };
    let out = run_guarded(py, || {
        Ok(ramp::ols_slope_f32(v_s, ok_vec.as_deref(), nr, ny, nx, t_s))
    })?;
    let arr = ndarray::Array2::from_shape_vec((ny, nx), out)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(arr.into_pyarray(py))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn ramp_jump_slope<'py>(
    py: Python<'py>,
    v: PyReadonlyArray3<'py, f32>,
    t: PyReadonlyArray1<'py, f64>,
    ok: Option<PyReadonlyArray3<'py, bool>>,
    nsig: f64,
    read_noise: Option<f64>,
) -> PyResult<(Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<i16>>)> {
    let shape = v.shape();
    let (nr, ny, nx) = (shape[0], shape[1], shape[2]);
    let v_s = v.as_slice()?;
    let t_s = t.as_slice()?;
    if t_s.len() != nr || nr < 2 {
        return Err(PyValueError::new_err(format!(
            "need >= 2 resultants and one time per resultant ({nr} resultants, {} times)",
            t_s.len()
        )));
    }
    let ok_vec: Option<Vec<u8>> = match &ok {
        Some(m) => {
            if m.shape() != shape {
                return Err(PyValueError::new_err("ok shape must match v"));
            }
            Some(m.as_slice()?.iter().map(|&b| u8::from(b)).collect())
        }
        None => None,
    };
    let (r, nj) = run_guarded(py, || {
        Ok(ramp::jump_slope_f32(
            v_s,
            ok_vec.as_deref(),
            nr,
            ny,
            nx,
            0,
            nx,
            t_s,
            nsig,
            read_noise,
        ))
    })?;
    let r2 = ndarray::Array2::from_shape_vec((ny, nx), r)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let j2 = ndarray::Array2::from_shape_vec((ny, nx), nj)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok((r2.into_pyarray(py), j2.into_pyarray(py)))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn ramp_rate_image<'py>(
    py: Python<'py>,
    cube: PyReadonlyArray3<'py, f32>,
    y0: usize,
    t: PyReadonlyArray1<'py, f64>,
    do_refpix: bool,
    do_rows: bool,
    do_channels: bool,
    do_jumps: bool,
    source_mask: Option<PyReadonlyArray2<'py, bool>>,
    c0: usize,
    c1: usize,
    saturation: f64,
    nsig: f64,
    read_noise: Option<f64>,
    gain: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let shape = cube.shape();
    let (nr, ny, nx) = (shape[0], shape[1], shape[2]);
    let cube_s = cube.as_slice()?;
    let t_s = t.as_slice()?;
    if t_s.len() != nr || nr < 2 {
        return Err(PyValueError::new_err(format!(
            "need >= 2 resultants and one time per resultant ({nr} resultants, {} times)",
            t_s.len()
        )));
    }
    if c0 > c1 || c1 > nx {
        return Err(PyValueError::new_err(format!(
            "columns ({c0}, {c1}) outside 0..{nx}"
        )));
    }
    if (do_refpix || do_channels) && !nx.is_multiple_of(ramp::CHAN) {
        return Err(PyValueError::new_err(format!(
            "rows must be full width (a multiple of {} columns), got {nx}",
            ramp::CHAN
        )));
    }
    let sm_vec: Option<Vec<u8>> = match &source_mask {
        Some(m) => {
            if m.shape() != [ny, nx] {
                return Err(PyValueError::new_err(
                    "source_mask shape must match (ny, nx)",
                ));
            }
            Some(m.as_slice()?.iter().map(|&b| u8::from(b)).collect())
        }
        None => None,
    };
    let res = run_guarded(py, || {
        Ok(ramp::rate_image(
            cube_s,
            nr,
            ny,
            nx,
            y0,
            t_s,
            do_refpix,
            do_rows,
            do_channels,
            do_jumps,
            sm_vec.as_deref(),
            c0,
            c1,
            saturation,
            nsig,
            read_noise,
            gain,
        ))
    })?;
    let nw = c1 - c0;
    let out = PyDict::new(py);
    out.set_item(
        "rate",
        ndarray::Array2::from_shape_vec((ny, nw), res.rate)
            .map_err(|e| PyValueError::new_err(e.to_string()))?
            .into_pyarray(py),
    )?;
    out.set_item(
        "err",
        ndarray::Array2::from_shape_vec((ny, nw), res.err)
            .map_err(|e| PyValueError::new_err(e.to_string()))?
            .into_pyarray(py),
    )?;
    out.set_item(
        "dq",
        ndarray::Array2::from_shape_vec((ny, nw), res.dq)
            .map_err(|e| PyValueError::new_err(e.to_string()))?
            .into_pyarray(py),
    )?;
    out.set_item("read_noise", res.read_noise)?;
    if let Some(m) = res.mask {
        let mb: Vec<bool> = m.into_iter().map(|v| v != 0).collect();
        out.set_item(
            "mask",
            ndarray::Array2::from_shape_vec((ny, nw), mb)
                .map_err(|e| PyValueError::new_err(e.to_string()))?
                .into_pyarray(py),
        )?;
    } else {
        out.set_item("mask", py.None())?;
    }
    Ok(out)
}

// ============================================================================
// Geometry (Phase 2)
// ============================================================================

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn geom_seed_dx<'py>(
    py: Python<'py>,
    d: PyReadonlyArray2<'py, f64>,
    xs: PyReadonlyArray1<'py, f64>,
    ys: PyReadonlyArray1<'py, f64>,
    el_rows: (f64, f64),
    x0: i32,
    slopes: PyReadonlyArray1<'py, f64>,
    centre: Option<PyReadonlyArray1<'py, f64>>,
    windows: Option<PyReadonlyArray2<'py, f64>>,
    search: (i32, i32),
) -> PyResult<Option<(f64, f64)>> {
    let shape = d.shape();
    let (ny, nx) = (shape[0], shape[1]);
    let d_s = d.as_slice()?;
    let xs_s = xs.as_slice()?;
    let ys_s = ys.as_slice()?;
    if xs_s.len() != ys_s.len() {
        return Err(PyValueError::new_err("xs and ys must have the same length"));
    }
    if search.0 > search.1 {
        return Err(PyValueError::new_err("search lo must be <= hi"));
    }
    let sl_s = slopes.as_slice()?;
    let c_s = match &centre {
        Some(c) => {
            let s = c.as_slice()?;
            if s.len() != xs_s.len() {
                return Err(PyValueError::new_err("centre length must match xs"));
            }
            Some(s)
        }
        None => None,
    };
    let win_vec: Option<Vec<(f64, f64)>> = match &windows {
        Some(w) => {
            if w.shape() != [xs_s.len(), 2] {
                return Err(PyValueError::new_err("windows shape must be (len(xs), 2)"));
            }
            let s = w.as_slice()?;
            Some(s.chunks_exact(2).map(|p| (p[0], p[1])).collect())
        }
        None => None,
    };
    run_guarded(py, || {
        Ok(geometry::seed_dx(
            d_s,
            ny,
            nx,
            xs_s,
            ys_s,
            el_rows,
            x0,
            sl_s,
            c_s,
            win_vec.as_deref(),
            search,
        ))
    })
}

#[pyfunction]
fn geom_trace_line<'py>(
    py: Python<'py>,
    d: PyReadonlyArray2<'py, f64>,
    xc: f64,
    r_start: i32,
    r_end: i32,
    half: i32,
    nsig: f64,
) -> PyResult<Option<(f64, f64)>> {
    if half < 0 {
        return Err(PyValueError::new_err("half must be >= 0"));
    }
    let shape = d.shape();
    let (ny, nx) = (shape[0], shape[1]);
    let d_s = d.as_slice()?;
    run_guarded(py, || {
        Ok(geometry::trace_line(
            d_s, ny, nx, xc, r_start, r_end, half, nsig,
        ))
    })
}

#[pyfunction]
fn geom_box_profile<'py>(
    py: Python<'py>,
    d: PyReadonlyArray2<'py, f64>,
    c0: f64,
    c1: f64,
    rows: PyReadonlyArray1<'py, i32>,
    half: i32,
    side: (i32, i32),
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    if half < 0 || side.0 > side.1 {
        return Err(PyValueError::new_err("invalid half or side bounds"));
    }
    let shape = d.shape();
    let (ny, nx) = (shape[0], shape[1]);
    let d_s = d.as_slice()?;
    let r_s = rows.as_slice()?;
    let out = run_guarded(py, || {
        Ok(geometry::box_profile(
            d_s,
            ny,
            nx,
            (c0, c1),
            r_s,
            half,
            side,
        ))
    })?;
    Ok(out.into_pyarray(py))
}

#[pyfunction]
fn geom_edge_crossings<'py>(
    py: Python<'py>,
    prof: PyReadonlyArray1<'py, f64>,
    rows: PyReadonlyArray1<'py, f64>,
    smooth: usize,
    plateau: (usize, usize),
) -> PyResult<(f64, f64)> {
    let p_s = prof.as_slice()?;
    let r_s = rows.as_slice()?;
    if p_s.len() != r_s.len() {
        return Err(PyValueError::new_err(
            "prof and rows must have the same length",
        ));
    }
    run_guarded(py, || {
        Ok(geometry::edge_crossings(p_s, r_s, smooth, plateau))
    })
}

#[pyfunction]
fn geom_isolation<'py>(
    py: Python<'py>,
    d: PyReadonlyArray2<'py, f64>,
    c0: f64,
    c1: f64,
    rows: PyReadonlyArray1<'py, i32>,
) -> PyResult<f64> {
    let shape = d.shape();
    let (ny, nx) = (shape[0], shape[1]);
    let d_s = d.as_slice()?;
    let r_s = rows.as_slice()?;
    run_guarded(py, || Ok(geometry::isolation(d_s, ny, nx, (c0, c1), r_s)))
}

#[pyfunction]
fn geom_plane_fit<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    y: PyReadonlyArray1<'py, f64>,
    v: PyReadonlyArray1<'py, f64>,
    clip: f64,
    min_n: usize,
) -> PyResult<(Bound<'py, PyArray1<f64>>, f64, usize)> {
    let x_s = x.as_slice()?;
    let y_s = y.as_slice()?;
    let v_s = v.as_slice()?;
    if x_s.len() != y_s.len() || x_s.len() != v_s.len() {
        return Err(PyValueError::new_err(
            "x, y, and v must have the same length",
        ));
    }
    let (c, rms, n) = run_guarded(py, || Ok(geometry::plane_fit(x_s, y_s, v_s, clip, min_n)))?;
    Ok((c.to_vec().into_pyarray(py), rms, n))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn geom_measure_stars<'py>(
    py: Python<'py>,
    d: PyReadonlyArray2<'py, f64>,
    xs: PyReadonlyArray1<'py, f64>,
    ys: PyReadonlyArray1<'py, f64>,
    mags: PyReadonlyArray1<'py, f64>,
    dx_pred: PyReadonlyArray1<'py, f64>,
    el_rows: (f64, f64),
    blue_up: bool,
    el_box: i32,
    el_smooth: usize,
    el_plateau: (usize, usize),
    isolation_mag: f64,
    windows: Option<PyReadonlyArray2<'py, f64>>,
) -> PyResult<Bound<'py, PyDict>> {
    let shape = d.shape();
    let (ny, nx) = (shape[0], shape[1]);
    let d_s = d.as_slice()?;
    let xs_s = xs.as_slice()?;
    let ys_s = ys.as_slice()?;
    let m_s = mags.as_slice()?;
    let dx_s = dx_pred.as_slice()?;
    let n = xs_s.len();
    if ys_s.len() != n || m_s.len() != n || dx_s.len() != n {
        return Err(PyValueError::new_err(
            "xs, ys, mags, and dx_pred must have the same length",
        ));
    }
    let win_vec: Option<Vec<(f64, f64)>> = match &windows {
        Some(w) => {
            if w.shape() != [n, 2] {
                return Err(PyValueError::new_err("windows shape must be (len(xs), 2)"));
            }
            let s = w.as_slice()?;
            Some(s.chunks_exact(2).map(|p| (p[0], p[1])).collect())
        }
        None => None,
    };
    let rows = run_guarded(py, || {
        Ok(geometry::measure_stars(
            d_s,
            ny,
            nx,
            xs_s,
            ys_s,
            m_s,
            dx_s,
            el_rows,
            blue_up,
            el_box,
            el_smooth,
            el_plateau,
            isolation_mag,
            win_vec.as_deref(),
        ))
    })?;
    let nr = rows.len();
    let mut index = Vec::with_capacity(nr);
    let mut x = Vec::with_capacity(nr);
    let mut y = Vec::with_capacity(nr);
    let mut mag = Vec::with_capacity(nr);
    let mut dx = Vec::with_capacity(nr);
    let mut tilt = Vec::with_capacity(nr);
    let mut blue = Vec::with_capacity(nr);
    let mut red = Vec::with_capacity(nr);
    let mut length = Vec::with_capacity(nr);
    let mut flux = Vec::with_capacity(nr);
    let mut iso = Vec::with_capacity(nr);
    let mut crowded = Vec::with_capacity(nr);
    for r in rows {
        index.push(r.index as i64);
        x.push(r.x);
        y.push(r.y);
        mag.push(r.mag);
        dx.push(r.dx);
        tilt.push(r.tilt);
        blue.push(r.blue);
        red.push(r.red);
        length.push(r.length);
        flux.push(r.flux);
        iso.push(r.isolation);
        crowded.push(r.crowded);
    }
    let out = PyDict::new(py);
    out.set_item("index", index.into_pyarray(py))?;
    out.set_item("x", x.into_pyarray(py))?;
    out.set_item("y", y.into_pyarray(py))?;
    out.set_item("mag", mag.into_pyarray(py))?;
    out.set_item("dx", dx.into_pyarray(py))?;
    out.set_item("tilt", tilt.into_pyarray(py))?;
    out.set_item("blue", blue.into_pyarray(py))?;
    out.set_item("red", red.into_pyarray(py))?;
    out.set_item("length", length.into_pyarray(py))?;
    out.set_item("flux", flux.into_pyarray(py))?;
    out.set_item("isolation", iso.into_pyarray(py))?;
    out.set_item("crowded", crowded.into_pyarray(py))?;
    Ok(out)
}

// ============================================================================
// Single-Target Extraction (Phase 2)
// ============================================================================

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn extract_cross_profile<'py>(
    py: Python<'py>,
    d: PyReadonlyArray2<'py, f64>,
    grid: PyReadonlyArray1<'py, f64>,
    star_x: PyReadonlyArray1<'py, f64>,
    star_y: PyReadonlyArray1<'py, f64>,
    star_dx: PyReadonlyArray1<'py, f64>,
    star_tilt: PyReadonlyArray1<'py, f64>,
    star_blue: PyReadonlyArray1<'py, f64>,
    star_red: PyReadonlyArray1<'py, f64>,
    nbands: usize,
    el_box: i32,
) -> PyResult<(Option<Bound<'py, PyArray2<f64>>>, usize)> {
    if nbands == 0 || el_box < 0 {
        return Err(PyValueError::new_err(
            "nbands must be > 0 and el_box must be >= 0",
        ));
    }
    let shape = d.shape();
    let (ny, nx) = (shape[0], shape[1]);
    let d_s = d.as_slice()?;
    let g_s = grid.as_slice()?;
    let sx_s = star_x.as_slice()?;
    let sy_s = star_y.as_slice()?;
    let sdx_s = star_dx.as_slice()?;
    let st_s = star_tilt.as_slice()?;
    let sb_s = star_blue.as_slice()?;
    let sr_s = star_red.as_slice()?;
    let ns = sx_s.len();
    if sy_s.len() != ns
        || sdx_s.len() != ns
        || st_s.len() != ns
        || sb_s.len() != ns
        || sr_s.len() != ns
    {
        return Err(PyValueError::new_err(
            "star arrays must all have the same length",
        ));
    }
    let ng = g_s.len();
    let (flat, nstars) = run_guarded(py, || {
        Ok(extract::build_cross_profile(
            d_s, ny, nx, g_s, sx_s, sy_s, sdx_s, st_s, sb_s, sr_s, nbands, el_box,
        ))
    })?;
    if nstars == 0 {
        return Ok((None, 0));
    }
    let arr = ndarray::Array2::from_shape_vec((nbands, ng), flat)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok((Some(arr.into_pyarray(py)), nstars))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn extract_rows_core<'py>(
    py: Python<'py>,
    sci: PyReadonlyArray2<'py, f64>,
    err: PyReadonlyArray2<'py, f64>,
    good: PyReadonlyArray2<'py, bool>,
    x0: i32,
    y0: i32,
    x_direct: f64,
    y_direct: f64,
    dx: f64,
    shift: f64,
    tilt: f64,
    y_blue: f64,
    y_red: f64,
    rows: PyReadonlyArray1<'py, i32>,
    grid: PyReadonlyArray1<'py, f64>,
    centres: PyReadonlyArray1<'py, f64>,
    profiles: PyReadonlyArray2<'py, f64>,
    host_x: Option<PyReadonlyArray1<'py, f64>>,
    host_p: Option<PyReadonlyArray1<'py, f64>>,
    with_host: bool,
    with_linear: bool,
    win_lo: i32,
    win_hi: i32,
    neg_clip: Option<f64>,
) -> PyResult<Bound<'py, PyDict>> {
    let shape = sci.shape();
    let (ny, nx) = (shape[0], shape[1]);
    if err.shape() != shape || good.shape() != shape {
        return Err(PyValueError::new_err(
            "sci, err, and good must have the same shape",
        ));
    }
    if win_lo > win_hi {
        return Err(PyValueError::new_err("win_lo must be <= win_hi"));
    }
    let sci_s = sci.as_slice()?;
    let err_s = err.as_slice()?;
    let good_u8: Vec<u8> = good.as_slice()?.iter().map(|&b| u8::from(b)).collect();
    let rows_s = rows.as_slice()?;
    let grid_s = grid.as_slice()?;
    let cen_s = centres.as_slice()?;
    if profiles.shape() != [cen_s.len(), grid_s.len()] || cen_s.is_empty() {
        return Err(PyValueError::new_err(
            "profiles shape must match (len(centres), len(grid))",
        ));
    }
    let prof_s = profiles.as_slice()?;
    let host_pair = match (&host_x, &host_p) {
        (Some(hx), Some(hp)) => {
            let hxs = hx.as_slice()?;
            let hps = hp.as_slice()?;
            if hxs.len() != hps.len() {
                return Err(PyValueError::new_err(
                    "host_x and host_p must have the same length",
                ));
            }
            Some((hxs, hps))
        }
        _ => None,
    };

    let recs = run_guarded(py, || {
        Ok(extract::extract_rows(
            sci_s,
            err_s,
            &good_u8,
            ny,
            nx,
            x0,
            y0,
            x_direct,
            y_direct,
            dx,
            shift,
            tilt,
            y_blue,
            y_red,
            rows_s,
            grid_s,
            cen_s,
            prof_s,
            host_pair,
            with_host,
            with_linear,
            win_lo,
            win_hi,
            neg_clip,
        ))
    })?;

    let n = recs.len();
    let mut row = Vec::with_capacity(n);
    let mut xc = Vec::with_capacity(n);
    let mut counts = Vec::with_capacity(n);
    let mut counts_err = Vec::with_capacity(n);
    let mut chi2r = Vec::with_capacity(n);
    let mut host_amp = Vec::with_capacity(n);
    let mut frac = Vec::with_capacity(n);
    let mut nclip = Vec::with_capacity(n);
    for r in recs {
        row.push(r.row_abs as i64);
        xc.push(r.xc_abs);
        counts.push(r.counts);
        counts_err.push(r.counts_err);
        chi2r.push(r.chi2r);
        host_amp.push(r.host_amp);
        frac.push(r.frac);
        nclip.push(r.nclip as i64);
    }
    let out = PyDict::new(py);
    out.set_item("row", row.into_pyarray(py))?;
    out.set_item("xc", xc.into_pyarray(py))?;
    out.set_item("counts", counts.into_pyarray(py))?;
    out.set_item("counts_err", counts_err.into_pyarray(py))?;
    out.set_item("chi2r", chi2r.into_pyarray(py))?;
    out.set_item("host", host_amp.into_pyarray(py))?;
    out.set_item("frac", frac.into_pyarray(py))?;
    out.set_item("nclip", nclip.into_pyarray(py))?;
    Ok(out)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn extract_null_fluxes<'py>(
    py: Python<'py>,
    sci: PyReadonlyArray2<'py, f64>,
    err: PyReadonlyArray2<'py, f64>,
    good: PyReadonlyArray2<'py, bool>,
    x_direct: f64,
    y_direct: f64,
    dx: f64,
    shift: f64,
    tilt: f64,
    use_rows: PyReadonlyArray1<'py, i32>,
    use_fracs: PyReadonlyArray1<'py, f64>,
    use_chi2r: PyReadonlyArray1<'py, f64>,
    grid: PyReadonlyArray1<'py, f64>,
    centres: PyReadonlyArray1<'py, f64>,
    profiles: PyReadonlyArray2<'py, f64>,
    host_x: Option<PyReadonlyArray1<'py, f64>>,
    host_p: Option<PyReadonlyArray1<'py, f64>>,
    with_host: bool,
    with_linear: bool,
    win_lo: i32,
    win_hi: i32,
    offsets: PyReadonlyArray1<'py, f64>,
) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>)> {
    let shape = sci.shape();
    let nx = shape[1];
    if err.shape() != shape || good.shape() != shape {
        return Err(PyValueError::new_err(
            "sci, err, and good must have the same shape",
        ));
    }
    if win_lo > win_hi {
        return Err(PyValueError::new_err("win_lo must be <= win_hi"));
    }
    let sci_s = sci.as_slice()?;
    let err_s = err.as_slice()?;
    let good_u8: Vec<u8> = good.as_slice()?.iter().map(|&b| u8::from(b)).collect();
    let ur = use_rows.as_slice()?;
    let uf = use_fracs.as_slice()?;
    let uc = use_chi2r.as_slice()?;
    if ur.len() != uf.len() || ur.len() != uc.len() {
        return Err(PyValueError::new_err(
            "use_rows, use_fracs, and use_chi2r must have the same length",
        ));
    }
    let g_s = grid.as_slice()?;
    let c_s = centres.as_slice()?;
    if profiles.shape() != [c_s.len(), g_s.len()] || c_s.is_empty() {
        return Err(PyValueError::new_err(
            "profiles shape must match (len(centres), len(grid))",
        ));
    }
    let p_s = profiles.as_slice()?;
    let off_s = offsets.as_slice()?;
    let host_pair = match (&host_x, &host_p) {
        (Some(hx), Some(hp)) => {
            let hxs = hx.as_slice()?;
            let hps = hp.as_slice()?;
            if hxs.len() != hps.len() {
                return Err(PyValueError::new_err(
                    "host_x and host_p must have the same length",
                ));
            }
            Some((hxs, hps))
        }
        _ => None,
    };
    let (fl, er) = run_guarded(py, || {
        Ok(extract::null_fluxes(
            sci_s,
            err_s,
            &good_u8,
            nx,
            x_direct,
            y_direct,
            dx,
            shift,
            tilt,
            ur,
            uf,
            uc,
            g_s,
            c_s,
            p_s,
            host_pair,
            with_host,
            with_linear,
            win_lo,
            win_hi,
            off_s,
        ))
    })?;
    Ok((fl.into_pyarray(py), er.into_pyarray(py)))
}

// ============================================================================
// Field Imaging & Polygon (Phase 2)
// ============================================================================

#[pyfunction]
fn imaging_tangent<'py>(
    py: Python<'py>,
    ra: PyReadonlyArray1<'py, f64>,
    dec: PyReadonlyArray1<'py, f64>,
    ra0: f64,
    dec0: f64,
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
    let (x, y) = run_guarded(py, || Ok(field_imaging::tangent(ra_s, dec_s, ra0, dec0)))?;
    Ok((x.into_pyarray(py), y.into_pyarray(py)))
}

#[pyfunction]
fn imaging_untangent<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    y: PyReadonlyArray1<'py, f64>,
    ra0: f64,
    dec0: f64,
) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>)> {
    let x_s = x.as_slice()?;
    let y_s = y.as_slice()?;
    if x_s.len() != y_s.len() {
        return Err(PyValueError::new_err(format!(
            "x ({}) and y ({}) must have the same length",
            x_s.len(),
            y_s.len()
        )));
    }
    let (ra, dec) = run_guarded(py, || Ok(field_imaging::untangent(x_s, y_s, ra0, dec0)))?;
    Ok((ra.into_pyarray(py), dec.into_pyarray(py)))
}

#[pyfunction]
fn imaging_inside_polygon<'py>(
    py: Python<'py>,
    vx: PyReadonlyArray1<'py, f64>,
    vy: PyReadonlyArray1<'py, f64>,
    ra: PyReadonlyArray1<'py, f64>,
    dec: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyArray1<bool>>> {
    let vx_s = vx.as_slice()?;
    let vy_s = vy.as_slice()?;
    let ra_s = ra.as_slice()?;
    let dec_s = dec.as_slice()?;
    if vx_s.len() != vy_s.len() || ra_s.len() != dec_s.len() {
        return Err(PyValueError::new_err(
            "vertex and coordinate arrays must have matching lengths",
        ));
    }
    let out = run_guarded(py, || {
        Ok(field_imaging::inside_polygon(vx_s, vy_s, ra_s, dec_s))
    })?;
    Ok(out.into_pyarray(py))
}

#[pyfunction]
fn imaging_gaia_tie<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    y: PyReadonlyArray1<'py, f64>,
    gx: PyReadonlyArray1<'py, f64>,
    gy: PyReadonlyArray1<'py, f64>,
    radius: f64,
) -> PyResult<
    Option<(
        Bound<'py, PyArray2<f64>>,
        Bound<'py, PyArray1<f64>>,
        usize,
        f64,
    )>,
> {
    let xs = x.as_slice()?;
    let ys = y.as_slice()?;
    let gxs = gx.as_slice()?;
    let gys = gy.as_slice()?;
    if xs.len() != ys.len() || gxs.len() != gys.len() {
        return Err(PyValueError::new_err(
            "coordinate pairs must have matching lengths",
        ));
    }
    if !(radius > 0.0) {
        return Err(PyValueError::new_err("radius must be positive"));
    }
    let res = run_guarded(py, || Ok(field_imaging::gaia_tie(xs, ys, gxs, gys, radius)))?;
    match res {
        None => Ok(None),
        Some((a, t, n, rms)) => {
            let a2 = ndarray::Array2::from_shape_vec((2, 2), a.to_vec())
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
            Ok(Some((
                a2.into_pyarray(py),
                t.to_vec().into_pyarray(py),
                n,
                rms,
            )))
        }
    }
}

#[pyfunction]
fn imaging_group<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    y: PyReadonlyArray1<'py, f64>,
    snr: PyReadonlyArray1<'py, f64>,
    r50: PyReadonlyArray1<'py, f64>,
    link_lo: f64,
    link_hi: f64,
) -> PyResult<Bound<'py, PyArray1<i64>>> {
    let xs = x.as_slice()?;
    let ys = y.as_slice()?;
    let ss = snr.as_slice()?;
    let rs = r50.as_slice()?;
    let out = run_guarded(py, || {
        field_imaging::group_detections(xs, ys, ss, rs, link_lo, link_hi)
    })?;
    Ok(out.into_pyarray(py))
}

#[pyfunction]
fn imaging_match<'py>(
    py: Python<'py>,
    ra1: PyReadonlyArray1<'py, f64>,
    dec1: PyReadonlyArray1<'py, f64>,
    ra2: PyReadonlyArray1<'py, f64>,
    dec2: PyReadonlyArray1<'py, f64>,
    radius: f64,
) -> PyResult<(Bound<'py, PyArray1<i64>>, Bound<'py, PyArray1<i64>>)> {
    let (r1, d1, r2, d2) = (
        ra1.as_slice()?,
        dec1.as_slice()?,
        ra2.as_slice()?,
        dec2.as_slice()?,
    );
    let (i, j) = run_guarded(py, || field_imaging::match_mutual(r1, d1, r2, d2, radius))?;
    Ok((i.into_pyarray(py), j.into_pyarray(py)))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn imaging_fragments<'py>(
    py: Python<'py>,
    ra: PyReadonlyArray1<'py, f64>,
    dec: PyReadonlyArray1<'py, f64>,
    mag_grism: PyReadonlyArray1<'py, f64>,
    shape_r: PyReadonlyArray1<'py, f64>,
    gaia_id: PyReadonlyArray1<'py, i64>,
    k_factor: f64,
    min_reach: f64,
) -> PyResult<Bound<'py, PyArray1<bool>>> {
    let (r, d, m, sr, g) = (
        ra.as_slice()?,
        dec.as_slice()?,
        mag_grism.as_slice()?,
        shape_r.as_slice()?,
        gaia_id.as_slice()?,
    );
    let n = r.len();
    if d.len() != n || m.len() != n || sr.len() != n || g.len() != n {
        return Err(PyValueError::new_err(
            "source arrays must all have the same length",
        ));
    }
    let out = run_guarded(py, || {
        Ok(field_imaging::fragments(
            r, d, m, sr, g, k_factor, min_reach,
        ))
    })?;
    Ok(out.into_pyarray(py))
}

#[pyfunction]
fn imaging_near_bright_star<'py>(
    py: Python<'py>,
    src_ra: PyReadonlyArray1<'py, f64>,
    src_dec: PyReadonlyArray1<'py, f64>,
    gaia_ra: PyReadonlyArray1<'py, f64>,
    gaia_dec: PyReadonlyArray1<'py, f64>,
    gaia_mag: PyReadonlyArray1<'py, f64>,
    star_g: f64,
) -> PyResult<Bound<'py, PyArray1<bool>>> {
    let (sr, sd, gr, gd, gm) = (
        src_ra.as_slice()?,
        src_dec.as_slice()?,
        gaia_ra.as_slice()?,
        gaia_dec.as_slice()?,
        gaia_mag.as_slice()?,
    );
    if sr.len() != sd.len() || gr.len() != gd.len() || gr.len() != gm.len() {
        return Err(PyValueError::new_err(
            "source and gaia arrays must have matching lengths",
        ));
    }
    let out = run_guarded(py, || {
        Ok(field_imaging::near_bright_star(sr, sd, gr, gd, gm, star_g))
    })?;
    Ok(out.into_pyarray(py))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    // Ramp
    m.add_function(wrap_pyfunction!(ramp_ols_slope, m)?)?;
    m.add_function(wrap_pyfunction!(ramp_jump_slope, m)?)?;
    m.add_function(wrap_pyfunction!(ramp_rate_image, m)?)?;
    // Geometry
    m.add_function(wrap_pyfunction!(geom_seed_dx, m)?)?;
    m.add_function(wrap_pyfunction!(geom_trace_line, m)?)?;
    m.add_function(wrap_pyfunction!(geom_box_profile, m)?)?;
    m.add_function(wrap_pyfunction!(geom_edge_crossings, m)?)?;
    m.add_function(wrap_pyfunction!(geom_isolation, m)?)?;
    m.add_function(wrap_pyfunction!(geom_plane_fit, m)?)?;
    m.add_function(wrap_pyfunction!(geom_measure_stars, m)?)?;
    // Extract
    m.add_function(wrap_pyfunction!(extract_cross_profile, m)?)?;
    m.add_function(wrap_pyfunction!(extract_rows_core, m)?)?;
    m.add_function(wrap_pyfunction!(extract_null_fluxes, m)?)?;
    // Imaging
    m.add_function(wrap_pyfunction!(imaging_tangent, m)?)?;
    m.add_function(wrap_pyfunction!(imaging_untangent, m)?)?;
    m.add_function(wrap_pyfunction!(imaging_inside_polygon, m)?)?;
    m.add_function(wrap_pyfunction!(imaging_gaia_tie, m)?)?;
    m.add_function(wrap_pyfunction!(imaging_group, m)?)?;
    m.add_function(wrap_pyfunction!(imaging_match, m)?)?;
    m.add_function(wrap_pyfunction!(imaging_fragments, m)?)?;
    m.add_function(wrap_pyfunction!(imaging_near_bright_star, m)?)?;
    Ok(())
}
