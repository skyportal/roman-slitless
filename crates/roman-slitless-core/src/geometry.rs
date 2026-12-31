//! Trace geometry from field stars (`geometry.py` core).

use nalgebra::DMatrix;
use rayon::prelude::*;

use crate::stats::{lstsq, median_in_place, nan_median};

pub const BAND: usize = 25;

/// 1D median filter with scipy `mode="reflect"`.
fn median_filter_1d_reflect(x: &[f64], width: usize) -> Vec<f64> {
    let n = x.len();
    if n == 0 || width <= 1 {
        return x.to_vec();
    }
    let half = (width / 2) as isize;
    let n_i = n as isize;
    let reflect = |mut idx: isize| -> usize {
        if n_i <= 1 {
            return 0;
        }
        while idx < 0 || idx >= n_i {
            if idx < 0 {
                idx = -idx - 1;
            }
            if idx >= n_i {
                idx = 2 * n_i - 1 - idx;
            }
        }
        idx as usize
    };
    let mut out = vec![0.0_f64; n];
    let mut buf = Vec::with_capacity(width);
    for i in 0..n {
        buf.clear();
        for d in 0..width {
            buf.push(x[reflect(i as isize + d as isize - half)]);
        }
        out[i] = median_in_place(&mut buf);
    }
    out
}

/// Linear polyfit `y = c0 * x + c1`.
fn polyfit_line(x: &[f64], y: &[f64]) -> (f64, f64) {
    let n = x.len() as f64;
    let xm = x.iter().sum::<f64>() / n;
    let ym = y.iter().sum::<f64>() / n;
    let mut num = 0.0;
    let mut den = 0.0;
    for (&xi, &yi) in x.iter().zip(y) {
        let dx = xi - xm;
        num += dx * (yi - ym);
        den += dx * dx;
    }
    let c0 = num / den;
    let c1 = ym - c0 * xm;
    (c0, c1)
}

/// Column profile for one star (`geometry._column_profile`).
#[allow(clippy::too_many_arguments)]
fn column_profile(
    d: &[f64],
    ny: usize,
    nx: usize,
    x: f64,
    y: f64,
    w0: f64,
    w1: f64,
    centre: f64,
    lo: i32,
    hi: i32,
) -> Option<Vec<f64>> {
    if !(w0 + w1 + centre).is_finite() {
        return None;
    }
    let r0 = ((y as i32) + (w0 as i32)).max(0) as usize;
    let r1 = ((y as i32) + (w1 as i32)).min(ny as i32).max(0) as usize;
    if r1 <= r0 || ((r1 - r0) as f64) < 0.5 * (w1 - w0) {
        return None;
    }
    let base_col = (x + centre).round() as i32;
    let ncols = (hi - lo + 1) as usize;
    let mut inside_cols = Vec::with_capacity(ncols);
    let mut inside_pos = Vec::with_capacity(ncols);
    for k in 0..ncols {
        let c = base_col + lo + k as i32;
        if c >= 0 && c < nx as i32 {
            inside_cols.push(c as usize);
            inside_pos.push(k);
        }
    }
    if (inside_cols.len() as f64) < 0.5 * (ncols as f64) {
        return None;
    }
    let nrows = r1 - r0;
    let nin = inside_cols.len();
    let mut row_meds = vec![f64::NAN; nrows];
    let mut row_buf = Vec::with_capacity(nin);
    for (ri, r) in (r0..r1).enumerate() {
        row_buf.clear();
        let off = r * nx;
        for &c in &inside_cols {
            let v = d[off + c];
            if v.is_finite() {
                row_buf.push(v);
            }
        }
        row_meds[ri] = median_in_place(&mut row_buf);
    }

    let mut p = vec![f64::NAN; ncols];
    let mut col_buf = Vec::with_capacity(nrows);
    for (ci, &c) in inside_cols.iter().enumerate() {
        col_buf.clear();
        for (ri, r) in (r0..r1).enumerate() {
            let v = d[r * nx + c] - row_meds[ri];
            if v.is_finite() {
                col_buf.push(v);
            }
        }
        p[inside_pos[ci]] = median_in_place(&mut col_buf);
    }

    let p_med = nan_median(&p);
    let mut dev: Vec<f64> = p
        .iter()
        .filter(|v| v.is_finite())
        .map(|&v| (v - p_med).abs())
        .collect();
    let mad = 1.4826 * median_in_place(&mut dev);
    if !mad.is_finite() || mad <= 0.0 {
        return None;
    }
    for v in &mut p {
        *v = (*v - p_med) / mad;
    }
    Some(p)
}

/// Seed trace x-offset line `a + b * (x_abs - 2044.5)` (`geometry.seed_dx`).
#[allow(clippy::too_many_arguments)]
pub fn seed_dx(
    d: &[f64],
    ny: usize,
    nx: usize,
    xs: &[f64],
    ys: &[f64],
    el_rows: (f64, f64),
    x0: i32,
    slopes: &[f64],
    centre: Option<&[f64]>,
    windows: Option<&[(f64, f64)]>,
    search: (i32, i32),
) -> Option<(f64, f64)> {
    let (lo, hi) = search;
    let ncols = (hi - lo + 1) as usize;
    let mut profs: Vec<Vec<f64>> = Vec::new();
    let mut xa: Vec<f64> = Vec::new();

    for k in 0..xs.len() {
        let c = centre.map_or(0.0, |a| a[k]);
        let (w0, w1) = windows.map_or(el_rows, |w| w[k]);
        if let Some(mut p) = column_profile(d, ny, nx, xs[k], ys[k], w0, w1, c, lo, hi) {
            for v in &mut p {
                *v = if v.is_finite() {
                    v.clamp(0.0, 20.0)
                } else {
                    0.0
                };
            }
            profs.push(p);
            xa.push(xs[k] + x0 as f64 - 2044.5);
        }
    }
    if profs.len() < 3 {
        return None;
    }

    let mut best_score = f64::NEG_INFINITY;
    let mut best_a = 0.0;
    let mut best_b = 0.0;

    for &b in slopes {
        let mut best_k_score = f64::NEG_INFINITY;
        let mut best_k = 0_usize;
        for off_idx in 0..ncols {
            let off = (lo + off_idx as i32) as f64;
            let mut sc = 0.0;
            for (s, &xai) in xa.iter().enumerate() {
                let idx = (off + b * xai).round() as i32 - lo;
                if idx >= 0 && (idx as usize) < ncols {
                    sc += profs[s][idx as usize];
                }
            }
            if sc > best_k_score {
                best_k_score = sc;
                best_k = off_idx;
            }
        }
        if best_k_score > best_score {
            best_score = best_k_score;
            best_a = (lo + best_k as i32) as f64;
            best_b = b;
        }
    }
    Some((best_a, best_b))
}

/// Linear fit `x = c0 * row + c1` to the centroid of a trace near `xc` (`geometry.trace_line`).
#[allow(clippy::too_many_arguments)]
pub fn trace_line(
    d: &[f64],
    ny: usize,
    nx: usize,
    xc: f64,
    r_start: i32,
    r_end: i32,
    half: i32,
    nsig: f64,
) -> Option<(f64, f64)> {
    let lo = (xc.round() as i32) - half;
    let hi = (xc.round() as i32) + half + 1;
    if lo < 0 || hi > nx as i32 {
        return None;
    }
    let lo_u = lo as usize;
    let width = (hi - lo) as usize;
    let y_start = r_start.max(0) as usize;
    let y_stop = (r_end.min(ny as i32)).saturating_sub(BAND as i32).max(0) as usize;

    let mut pts_y = Vec::new();
    let mut pts_x = Vec::new();
    let mut col_buf = Vec::with_capacity(BAND);
    let mut pr = vec![0.0_f64; width];

    let mut ya = y_start;
    while ya < y_stop {
        let mut n_fin = 0_usize;
        for c in 0..width {
            col_buf.clear();
            for r in ya..ya + BAND {
                let v = d[r * nx + lo_u + c];
                if v.is_finite() {
                    col_buf.push(v);
                }
            }
            let m = median_in_place(&mut col_buf);
            if m.is_finite() {
                n_fin += 1;
            }
            pr[c] = m;
        }
        if n_fin >= half as usize {
            let pmed = nan_median(&pr);
            for v in &mut pr {
                let s = *v - pmed;
                *v = if s.is_finite() { s } else { 0.0 };
            }
            let mut imax = 0_usize;
            for c in 1..width {
                if pr[c] > pr[imax] {
                    imax = c;
                }
            }
            let mut med_all = pr.clone();
            let pm = median_in_place(&mut med_all);
            for v in &mut med_all {
                *v = (*v - pm).abs();
            }
            let mad = 1.4826 * median_in_place(&mut med_all);
            if imax >= 2 && imax < width - 2 && pr[imax] > nsig * mad.max(1e-6) {
                let mut sw = 0.0;
                let mut sx = 0.0;
                for k in 0..5 {
                    let s = pr[imax - 2 + k].max(0.0);
                    sw += s;
                    sx += (k as f64) * s;
                }
                pts_y.push(ya as f64 + (BAND as f64) / 2.0);
                pts_x.push((lo_u + imax - 2) as f64 + sx / sw);
            }
        }
        ya += BAND;
    }

    if pts_y.len() < 4 {
        return None;
    }
    let med_x = median_in_place(&mut pts_x.clone());
    let mut ky = Vec::new();
    let mut kx = Vec::new();
    for (&py, &px) in pts_y.iter().zip(&pts_x) {
        if (px - med_x).abs() < 3.0 {
            ky.push(py);
            kx.push(px);
        }
    }
    if ky.len() < 4 {
        return None;
    }
    let mut c = polyfit_line(&ky, &kx);
    for _ in 0..3 {
        ky.clear();
        kx.clear();
        for (&py, &px) in pts_y.iter().zip(&pts_x) {
            if (px - (c.0 * py + c.1)).abs() < 1.0 {
                ky.push(py);
                kx.push(px);
            }
        }
        if ky.len() < 4 {
            return None;
        }
        c = polyfit_line(&ky, &kx);
    }
    Some(c)
}

/// Counts per row in a +-half box minus median of side bands (`geometry.box_profile`).
pub fn box_profile(
    d: &[f64],
    ny: usize,
    nx: usize,
    line: (f64, f64),
    rows: &[i32],
    half: i32,
    side: (i32, i32),
) -> Vec<f64> {
    let mut out = vec![f64::NAN; rows.len()];
    let mut sbuf = Vec::with_capacity((2 * (side.1 - side.0)) as usize);
    for (k, &r) in rows.iter().enumerate() {
        let x = (line.0 * (r as f64) + line.1).round() as i32;
        if r < 0 || r >= ny as i32 || x - side.1 < 0 || x + side.1 + 1 > nx as i32 {
            continue;
        }
        let off = (r as usize) * nx;
        sbuf.clear();
        for c in (x - side.1)..(x - side.0) {
            let v = d[off + c as usize];
            if v.is_finite() {
                sbuf.push(v);
            }
        }
        for c in (x + side.0 + 1)..(x + side.1 + 1) {
            let v = d[off + c as usize];
            if v.is_finite() {
                sbuf.push(v);
            }
        }
        let bg = median_in_place(&mut sbuf);
        let mut s = 0.0;
        for c in (x - half)..=(x + half) {
            let v = d[off + c as usize];
            if v.is_finite() {
                s += v;
            }
        }
        out[k] = s - ((2 * half + 1) as f64) * bg;
    }
    out
}

/// Half-plateau edge crossings `(top, bot)` (`geometry.edge_crossings`).
pub fn edge_crossings(
    prof: &[f64],
    rows: &[f64],
    smooth: usize,
    plateau: (usize, usize),
) -> (f64, f64) {
    let clean: Vec<f64> = prof
        .iter()
        .map(|&v| if v.is_finite() { v } else { 0.0 })
        .collect();
    let pr = median_filter_1d_reflect(&clean, smooth);
    let max_p = pr.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if !(max_p > 0.0) {
        return (f64::NAN, f64::NAN);
    }
    let thresh = 0.2 * max_p;
    let mut bot = usize::MAX;
    let mut top = 0_usize;
    for (i, &v) in pr.iter().enumerate() {
        if v > thresh {
            if bot == usize::MAX {
                bot = i;
            }
            top = i;
        }
    }
    if bot == usize::MAX {
        return (f64::NAN, f64::NAN);
    }
    let (a, b) = plateau;
    let n = pr.len() as isize;

    let cross = |i_from: isize, step: isize, plat: f64| -> f64 {
        if !plat.is_finite() || plat <= 0.0 {
            return f64::NAN;
        }
        let mut i = i_from;
        while i >= 0 && i < n && (i - step) >= 0 && (i - step) < n {
            let iu = i as usize;
            if pr[iu] < 0.5 * plat {
                let ju = (i - step) as usize;
                if pr[ju] == pr[iu] {
                    return rows[iu];
                }
                return rows[ju]
                    + (pr[ju] - 0.5 * plat) / (pr[ju] - pr[iu]) * (rows[iu] - rows[ju]);
            }
            i += step;
        }
        f64::NAN
    };

    let yt = if top < pr.len().saturating_sub(3) {
        let p0 = top.saturating_sub(b);
        let p1 = top.saturating_sub(a).max(1).min(pr.len());
        let plat = if p0 < p1 {
            median_in_place(&mut pr[p0..p1].to_vec())
        } else {
            f64::NAN
        };
        cross(top as isize - a as isize, 1, plat)
    } else {
        f64::NAN
    };

    let yb = if bot > 2 {
        let p0 = (bot + a).min(pr.len());
        let p1 = (bot + b).min(pr.len());
        let plat = if p0 < p1 {
            median_in_place(&mut pr[p0..p1].to_vec())
        } else {
            f64::NAN
        };
        cross((bot + a) as isize, -1, plat)
    } else {
        f64::NAN
    };

    (yt, yb)
}

/// Isolation ratio: brightest side column (10-16 px out) over trace peak (`geometry.isolation`).
pub fn isolation(d: &[f64], ny: usize, nx: usize, line: (f64, f64), rows: &[i32]) -> f64 {
    let mut valid_r = Vec::new();
    let mut valid_x = Vec::new();
    for &r in rows {
        if r >= 0 && r < ny as i32 {
            let xt = (line.0 * (r as f64) + line.1).round() as i32;
            if xt - 16 >= 0 && xt + 17 <= nx as i32 {
                valid_r.push(r as usize);
                valid_x.push(xt as usize);
            }
        }
    }
    if valid_r.len() < 10 {
        return f64::NAN;
    }
    let mut side = [0.0_f64; 33];
    let mut buf = Vec::with_capacity(valid_r.len());
    for (ci, du) in (-16_isize..=16).enumerate() {
        buf.clear();
        for (&r, &xt) in valid_r.iter().zip(&valid_x) {
            let v = d[r * nx + (xt as isize + du) as usize];
            if v.is_finite() {
                buf.push(v);
            }
        }
        side[ci] = median_in_place(&mut buf);
    }
    let mut edges: Vec<f64> = side[..4]
        .iter()
        .chain(side[29..].iter())
        .copied()
        .filter(|v| v.is_finite())
        .collect();
    let bg = median_in_place(&mut edges);
    for v in &mut side {
        *v -= bg;
    }
    let peak = side[13..20]
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold(f64::NEG_INFINITY, f64::max);
    if !(peak > 0.0) {
        return f64::NAN;
    }
    let side_max = side[..7]
        .iter()
        .chain(side[26..].iter())
        .copied()
        .filter(|v| v.is_finite())
        .fold(f64::NEG_INFINITY, f64::max);
    side_max / peak
}

/// Clipped least-squares plane `v = a + b*(x - 2044.5) + c*(y - 2044.5)` (`geometry._plane`).
pub fn plane_fit(
    x: &[f64],
    y: &[f64],
    v: &[f64],
    clip: f64,
    min_n: usize,
) -> ([f64; 3], f64, usize) {
    let mut fx = Vec::new();
    let mut fy = Vec::new();
    let mut fv = Vec::new();
    for i in 0..v.len() {
        if v[i].is_finite() {
            fx.push(x[i]);
            fy.push(y[i]);
            fv.push(v[i]);
        }
    }
    let n = fv.len();
    if n == 0 {
        return ([f64::NAN, 0.0, 0.0], f64::NAN, 0);
    }
    if n < min_n {
        let med = median_in_place(&mut fv.clone());
        let std = if n > 1 {
            let m = fv.iter().sum::<f64>() / (n as f64);
            (fv.iter().map(|&val| (val - m).powi(2)).sum::<f64>() / (n as f64)).sqrt()
        } else {
            f64::NAN
        };
        return ([med, 0.0, 0.0], std, n);
    }
    let mut keep = vec![true; n];
    let mut c = [0.0_f64; 3];
    let mut r = vec![0.0_f64; n];
    for _ in 0..4 {
        let nk = keep.iter().filter(|&&k| k).count();
        let mut a = DMatrix::zeros(nk, 3);
        let mut rhs = Vec::with_capacity(nk);
        let mut row = 0;
        for i in 0..n {
            if keep[i] {
                a[(row, 0)] = 1.0;
                a[(row, 1)] = fx[i] - 2044.5;
                a[(row, 2)] = fy[i] - 2044.5;
                rhs.push(fv[i]);
                row += 1;
            }
        }
        let sol = lstsq(&a, &rhs);
        c = [sol[0], sol[1], sol[2]];
        let mut rk_abs = Vec::with_capacity(nk);
        for i in 0..n {
            r[i] = fv[i] - (c[0] + c[1] * (fx[i] - 2044.5) + c[2] * (fy[i] - 2044.5));
            if keep[i] {
                rk_abs.push(r[i].abs());
            }
        }
        let rms = 1.4826 * median_in_place(&mut rk_abs);
        let thresh = clip * rms.max(1e-3);
        let new_keep: Vec<bool> = r.iter().map(|&ri| ri.abs() < thresh).collect();
        let n_new = new_keep.iter().filter(|&&k| k).count();
        if n_new < min_n || new_keep == keep {
            break;
        }
        keep = new_keep;
    }
    let kept: Vec<f64> = (0..n).filter(|&i| keep[i]).map(|i| r[i]).collect();
    let nk = kept.len();
    let mean = kept.iter().sum::<f64>() / (nk as f64);
    let std = (kept.iter().map(|&ri| (ri - mean).powi(2)).sum::<f64>() / (nk as f64)).sqrt();
    (c, std, nk)
}

#[derive(Clone, Debug)]
pub struct StarMeasure {
    pub index: usize,
    pub x: f64,
    pub y: f64,
    pub mag: f64,
    pub dx: f64,
    pub tilt: f64,
    pub blue: f64,
    pub red: f64,
    pub length: f64,
    pub flux: f64,
    pub isolation: f64,
    pub crowded: bool,
}

/// Parallel star trace measurement (`geometry._measure`).
#[allow(clippy::too_many_arguments)]
pub fn measure_stars(
    d: &[f64],
    ny: usize,
    nx: usize,
    xs: &[f64],
    ys: &[f64],
    mags: &[f64],
    dx_pred: &[f64],
    el_rows: (f64, f64),
    blue_up: bool,
    el_box: i32,
    el_smooth: usize,
    el_plateau: (usize, usize),
    isolation_mag: f64,
    windows: Option<&[(f64, f64)]>,
) -> Vec<StarMeasure> {
    let rows_len = el_rows.1 - el_rows.0;
    (0..xs.len())
        .into_par_iter()
        .filter_map(|k| {
            let x = xs[k];
            let y = ys[k];
            let m = mags[k];
            let dxp = dx_pred[k];
            let (w0, w1) = windows.map_or(el_rows, |w| w[k]);
            if !(w0 + w1 + dxp).is_finite() {
                return None;
            }
            let r0 = ((y as i32) + (w0 as i32)).max(0);
            let r1 = ((y as i32) + (w1 as i32)).min(ny as i32);
            if ((r1 - r0) as f64) < 0.6 * (w1 - w0)
                || !(20.0 <= x + dxp && x + dxp < (nx as f64) - 20.0)
            {
                return None;
            }
            let mut crowded = false;
            if m.is_finite() {
                let mut cnt = 0_usize;
                for j in 0..xs.len() {
                    if (xs[j] - x).abs() < 25.0
                        && (ys[j] - y).abs() < rows_len
                        && mags[j] < m + isolation_mag
                    {
                        cnt += 1;
                        if cnt > 1 {
                            crowded = true;
                            break;
                        }
                    }
                }
            }
            let line = trace_line(d, ny, nx, x + dxp, r0, r1, 8, 6.0)?;
            let rows: Vec<i32> = (r0..r1).collect();
            let rows_f: Vec<f64> = rows.iter().map(|&r| r as f64).collect();
            let prof = box_profile(d, ny, nx, line, &rows, el_box, (8, 16));
            let (top, bot) = edge_crossings(&prof, &rows_f, el_smooth, el_plateau);
            let (blue, red) = if blue_up { (top, bot) } else { (bot, top) };
            let flux: f64 = prof.iter().copied().filter(|v| v.is_finite()).sum();
            let iso = isolation(d, ny, nx, line, &rows);
            Some(StarMeasure {
                index: k,
                x,
                y,
                mag: m,
                dx: line.0 * y + line.1 - x,
                tilt: line.0,
                blue: blue - y,
                red: red - y,
                length: (top - bot).abs(),
                flux,
                isolation: iso,
                crowded,
            })
        })
        .collect()
}
