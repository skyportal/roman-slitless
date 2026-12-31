//! Resampling per-frame grism spectra onto a 1 nm grid and inverse-variance stacking.

use crate::stats::{gradient_1d, interp1d_clamped, interp1d_scalar, median_in_place};

pub const TO_CGS: f64 = 100.0 * 1e19;
pub const MIN_SENS: f64 = 0.05;
pub const MAX_GAP: f64 = 1.5;
pub const MIN_POINTS: usize = 50;

/// Resample one frame's per-row counts and variance onto `grid` (`combine.frame_spectrum`).
/// Returns `None` when fewer than `MIN_POINTS` valid rows exist.
#[allow(clippy::too_many_arguments)]
pub fn frame_spectrum(
    row0: i64,
    counts: &[f64],
    var: &[f64],
    ty: &[f64],
    lam_um: &[f64],
    wl_t: &[f64],
    sens_t: &[f64],
    step_t: &[f64],
    row_shift: f64,
    grid: &[f64],
) -> Option<(Vec<f64>, Vec<f64>, Vec<f64>)> {
    let n = counts.len();
    let lam_nm_nodes: Vec<f64> = lam_um.iter().map(|&w| w * 1000.0).collect();
    let sens_max = sens_t.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let sens_floor = MIN_SENS * sens_max;

    // Interpolate rows -> lam
    let mut lam = vec![f64::NAN; n];
    for k in 0..n {
        let r = (row0 + k as i64) as f64 - row_shift;
        lam[k] = interp1d_scalar(r, ty, &lam_nm_nodes, f64::NAN, f64::NAN);
    }
    let dlam = gradient_1d(&lam);

    let mut pairs: Vec<(f64, f64, f64)> = Vec::with_capacity(n);
    for k in 0..n {
        let lk = lam[k];
        if !lk.is_finite() {
            continue;
        }
        let s_raw = interp1d_scalar(lk, wl_t, sens_t, f64::NAN, f64::NAN);
        let st = interp1d_clamped(lk, wl_t, step_t);
        let sens = s_raw * dlam[k] / st;
        if !(sens > sens_floor) {
            continue;
        }
        let fl = counts[k] / sens * TO_CGS;
        let er = var[k].sqrt() / sens * TO_CGS;
        if fl.is_finite() && er.is_finite() {
            pairs.push((lk, fl, er));
        }
    }

    if pairs.len() < MIN_POINTS {
        return None;
    }
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));

    let lo_lam: Vec<f64> = pairs.iter().map(|p| p.0).collect();
    let lo_fl: Vec<f64> = pairs.iter().map(|p| p.1).collect();
    let lo_er: Vec<f64> = pairs.iter().map(|p| p.2).collect();

    let ng = grid.len();
    let mut f_out = vec![f64::NAN; ng];
    let mut e_out = vec![f64::NAN; ng];
    let l_first = lo_lam[0];
    let l_last = lo_lam[lo_lam.len() - 1];

    for i in 0..ng {
        let g = grid[i];
        if g < l_first || g > l_last {
            continue;
        }
        let j = lo_lam
            .partition_point(|&v| v < g)
            .clamp(1, lo_lam.len() - 1);
        let gap = (g - lo_lam[j - 1]).abs().min((lo_lam[j] - g).abs());
        if gap <= MAX_GAP {
            f_out[i] = interp1d_clamped(g, &lo_lam, &lo_fl);
            e_out[i] = interp1d_clamped(g, &lo_lam, &lo_er);
        }
    }

    Some((f_out, e_out, lam))
}

/// Resample a row vector onto `grid` (`combine._on_grid`).
pub fn on_grid(lam: &[f64], v: &[f64], grid: &[f64]) -> Vec<f64> {
    let mut pairs: Vec<(f64, f64)> = lam
        .iter()
        .zip(v)
        .filter(|&(l, _)| l.is_finite())
        .map(|(&l, &val)| (l, val))
        .collect();
    if pairs.is_empty() {
        return vec![0.0; grid.len()];
    }
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
    let lx: Vec<f64> = pairs.iter().map(|p| p.0).collect();
    let lv: Vec<f64> = pairs.iter().map(|p| p.1).collect();
    grid.iter()
        .map(|&g| interp1d_scalar(g, &lx, &lv, 0.0, 0.0))
        .collect()
}

/// Inverse-variance stack over `n_frames` x `n_grid` arrays (`combine.stack`).
/// With 3+ frames, drops single-frame outliers > max(5*E, 0.3*|med|).
pub fn stack(
    f: &[f64],
    e: &[f64],
    n_frames: usize,
    n_grid: usize,
) -> (Vec<f64>, Vec<f64>, Vec<u64>) {
    let mut flux = vec![f64::NAN; n_grid];
    let mut err = vec![f64::NAN; n_grid];
    let mut nexp = vec![0_u64; n_grid];
    let mut med_buf = Vec::with_capacity(n_frames);

    for g in 0..n_grid {
        let mut w_col = vec![0.0_f64; n_frames];
        let mut n_pos = 0_usize;
        med_buf.clear();
        for fr in 0..n_frames {
            let fv = f[fr * n_grid + g];
            let ev = e[fr * n_grid + g];
            if fv.is_finite() && ev.is_finite() && ev > 0.0 {
                w_col[fr] = 1.0 / (ev * ev);
                n_pos += 1;
                med_buf.push(fv);
            }
        }
        if n_frames >= 3 && n_pos >= 3 {
            let med = median_in_place(&mut med_buf);
            for fr in 0..n_frames {
                if w_col[fr] > 0.0 {
                    let fv = f[fr * n_grid + g];
                    let ev = e[fr * n_grid + g];
                    if (fv - med).abs() > (5.0 * ev).max(0.3 * med.abs()) {
                        w_col[fr] = 0.0;
                    }
                }
            }
        }
        let mut ws = 0.0;
        let mut wf = 0.0;
        let mut cnt = 0_u64;
        for fr in 0..n_frames {
            if w_col[fr] > 0.0 {
                ws += w_col[fr];
                wf += f[fr * n_grid + g] * w_col[fr];
                cnt += 1;
            }
        }
        if ws > 0.0 {
            flux[g] = wf / ws;
            err[g] = 1.0 / ws.sqrt();
        }
        nexp[g] = cnt;
    }

    (flux, err, nexp)
}
