//! Count-rate images from Roman WFI L1 ramps (`ramp.py` core).
//!
//! Single-pass L1-cache-friendly per-pixel jump detection & OLS ramp fitting, parallelized
//! across rows with `rayon` — avoiding multi-hundred-MB float64 temporary cube allocations.

use rayon::prelude::*;

use crate::stats::{median_filter_1d_nearest, median_in_place, robust_std};

pub const FRAME_TIME: f64 = 5.14116;
pub const SATURATION: f64 = 25000.0;
pub const GAIN: f64 = 1.8;
pub const NPIX: usize = 4096;
pub const NREF: usize = 4;
pub const CHAN: usize = 128;

pub const DO_NOT_USE: u32 = 1;
pub const SATURATED: u32 = 2;
pub const JUMP_DET: u32 = 4;

#[inline]
pub fn is_ref_row(y: usize) -> bool {
    !(NREF..NPIX - NREF).contains(&y)
}

/// Per-pixel OLS slope over `(nr, ny, nx)` float32 cube with optional `ok` mask (`nr, ny, nx`).
pub fn ols_slope_f32(
    v: &[f32],
    ok: Option<&[u8]>,
    nr: usize,
    ny: usize,
    nx: usize,
    t: &[f64],
) -> Vec<f64> {
    let mut out = vec![f64::NAN; ny * nx];
    let t_mean: f64 = t.iter().sum::<f64>() / (nr as f64);
    let tc: Vec<f64> = t.iter().map(|&ti| ti - t_mean).collect();
    let tc2: f64 = tc.iter().map(|&c| c * c).sum();
    let plane_sz = ny * nx;

    out.par_chunks_mut(nx).enumerate().for_each(|(y, row_out)| {
        let row_base = y * nx;
        match ok {
            None => {
                for x in 0..nx {
                    let mut num = 0.0;
                    for r in 0..nr {
                        num += tc[r] * (v[r * plane_sz + row_base + x] as f64);
                    }
                    row_out[x] = num / tc2;
                }
            }
            Some(ok_m) => {
                for x in 0..nx {
                    let mut n = 0_usize;
                    let mut st = 0.0;
                    let mut sv = 0.0;
                    for r in 0..nr {
                        let idx = r * plane_sz + row_base + x;
                        if ok_m[idx] != 0 {
                            n += 1;
                            st += t[r];
                            sv += v[idx] as f64;
                        }
                    }
                    if n < 2 {
                        row_out[x] = f64::NAN;
                        continue;
                    }
                    let nf = n as f64;
                    let tm = st / nf;
                    let vm = sv / nf;
                    let mut num = 0.0;
                    let mut den = 0.0;
                    for r in 0..nr {
                        let idx = r * plane_sz + row_base + x;
                        if ok_m[idx] != 0 {
                            let dt = t[r] - tm;
                            num += dt * ((v[idx] as f64) - vm);
                            den += dt * dt;
                        }
                    }
                    row_out[x] = if den > 0.0 { num / den } else { num };
                }
            }
        }
    });

    out
}

/// Single-pass per-pixel 2-iteration MAD cosmic-ray jump detection + OLS slope on `(nr, ny, nx)` f32 cube.
/// Supports restricting output to columns `c0..c1`.
#[allow(clippy::too_many_arguments)]
pub fn jump_slope_f32(
    v: &[f32],
    ok: Option<&[u8]>,
    nr: usize,
    ny: usize,
    nx: usize,
    c0: usize,
    c1: usize,
    t: &[f64],
    nsig: f64,
    read_noise: Option<f64>,
) -> (Vec<f64>, Vec<i16>) {
    let nw = c1 - c0;
    let plane_sz = ny * nx;
    let nd = nr - 1;
    let dt: Vec<f64> = (0..nd).map(|k| t[k + 1] - t[k]).collect();
    let floor: Vec<f64> = match read_noise {
        Some(rn) => dt
            .iter()
            .map(|&d| std::f64::consts::SQRT_2 * rn / d)
            .collect(),
        None => vec![0.0; nd],
    };

    let mut rate = vec![f64::NAN; ny * nw];
    let mut njump = vec![0_i16; ny * nw];

    rate.par_chunks_mut(nw)
        .zip(njump.par_chunks_mut(nw))
        .enumerate()
        .for_each(|(y, (r_row, j_row))| {
            let row_base = y * nx;
            let mut vr = vec![0.0_f64; nr];
            let mut okr = vec![true; nr];
            let mut d = vec![0.0_f64; nd];
            let mut okd = vec![false; nd];
            let mut bad = vec![false; nd];
            let mut buf = Vec::with_capacity(nd);
            let mut fixed = vec![0.0_f64; nr];

            for ix in 0..nw {
                let x = c0 + ix;
                for r in 0..nr {
                    let idx = r * plane_sz + row_base + x;
                    vr[r] = v[idx] as f64;
                    okr[r] = ok.is_none_or(|m| m[idx] != 0);
                }
                for k in 0..nd {
                    d[k] = (vr[k + 1] - vr[k]) / dt[k];
                    okd[k] = okr[k] && okr[k + 1];
                    bad[k] = false;
                }

                let mut med = f64::NAN;
                for _ in 0..2 {
                    buf.clear();
                    for k in 0..nd {
                        if okd[k] && !bad[k] && d[k].is_finite() {
                            buf.push(d[k]);
                        }
                    }
                    med = median_in_place(&mut buf);
                    buf.clear();
                    for k in 0..nd {
                        if okd[k] && !bad[k] && d[k].is_finite() {
                            buf.push((d[k] - med).abs());
                        }
                    }
                    let mad = 1.4826 * median_in_place(&mut buf);
                    for k in 0..nd {
                        let thresh = nsig * mad.max(floor[k]);
                        bad[k] = okd[k] && (d[k] - med).abs() > thresh;
                    }
                }

                fixed[0] = vr[0];
                let mut nj = 0_i16;
                for k in 0..nd {
                    if bad[k] {
                        nj += 1;
                    }
                    let dk = if bad[k] { med } else { d[k] };
                    fixed[k + 1] = fixed[k] + dk * dt[k];
                }
                j_row[ix] = nj;

                // OLS slope of fixed vs t over okr
                let mut n = 0_usize;
                let mut st = 0.0;
                let mut sv = 0.0;
                for r in 0..nr {
                    if okr[r] {
                        n += 1;
                        st += t[r];
                        sv += fixed[r];
                    }
                }
                if n < 2 {
                    r_row[ix] = f64::NAN;
                } else {
                    let nf = n as f64;
                    let tm = st / nf;
                    let vm = sv / nf;
                    let mut num = 0.0;
                    let mut den = 0.0;
                    for r in 0..nr {
                        if okr[r] {
                            let dti = t[r] - tm;
                            num += dti * (fixed[r] - vm);
                            den += dti * dti;
                        }
                    }
                    r_row[ix] = if den > 0.0 { num / den } else { num };
                }
            }
        });

    (rate, njump)
}

/// Detrend a `(nr, m)` series in time (subtract per-column straight-line OLS fit in `t`).
fn detrend_in_place(vals: &mut [f64], nr: usize, m: usize, t: &[f64]) {
    let t_mean: f64 = t.iter().sum::<f64>() / (nr as f64);
    let tc: Vec<f64> = t.iter().map(|&ti| ti - t_mean).collect();
    let tc2: f64 = tc.iter().map(|&c| c * c).sum();
    for j in 0..m {
        let mut v_mean = 0.0;
        for r in 0..nr {
            v_mean += vals[r * m + j];
        }
        v_mean /= nr as f64;
        let mut num = 0.0;
        for r in 0..nr {
            num += tc[r] * (vals[r * m + j] - v_mean);
        }
        let slope = if tc2 > 0.0 { num / tc2 } else { 0.0 };
        for r in 0..nr {
            vals[r * m + j] -= v_mean + slope * tc[r];
        }
    }
}

/// 1D uniform filter with `mode="nearest"` (matching `scipy.ndimage.uniform_filter1d`).
fn uniform_filter1d_nearest(x: &[f64], size: usize) -> Vec<f64> {
    let n = x.len();
    if n == 0 || size <= 1 {
        return x.to_vec();
    }
    let half = size / 2;
    let inv = 1.0 / (size as f64);
    let mut out = vec![0.0_f64; n];
    for i in 0..n {
        let mut s = 0.0;
        for d in 0..size {
            let idx = (i as isize + d as isize - half as isize).clamp(0, (n - 1) as isize) as usize;
            s += x[idx];
        }
        out[i] = s * inv;
    }
    out
}

/// In-place reference-pixel correction (`ramp.refpix`).
pub fn refpix_in_place(
    v: &mut [f32],
    nr: usize,
    ny: usize,
    nx: usize,
    y0: usize,
    t: &[f64],
    side_window: usize,
) {
    let nchan = nx / CHAN;
    let plane_sz = ny * nx;
    let ref_rows: Vec<usize> = (0..ny).filter(|&y| is_ref_row(y0 + y)).collect();

    for par in 0..2 {
        let mut off = vec![0.0_f64; nr * nchan];
        if !ref_rows.is_empty() {
            for r in 0..nr {
                for ch in 0..nchan {
                    let mut s = 0.0;
                    let mut cnt = 0_usize;
                    let c_base = ch * CHAN;
                    for &y in &ref_rows {
                        let base = r * plane_sz + y * nx + c_base;
                        let mut k = par;
                        while k < CHAN {
                            s += v[base + k] as f64;
                            cnt += 1;
                            k += 2;
                        }
                    }
                    off[r * nchan + ch] = s / (cnt as f64);
                }
            }
        } else {
            off.par_chunks_mut(nchan)
                .enumerate()
                .for_each(|(r, off_r)| {
                    let mut buf = Vec::with_capacity(ny * (CHAN / 2));
                    for ch in 0..nchan {
                        buf.clear();
                        let c_base = ch * CHAN;
                        for y in 0..ny {
                            let base = r * plane_sz + y * nx + c_base;
                            let mut k = par;
                            while k < CHAN {
                                let val = v[base + k] as f64;
                                if val.is_finite() {
                                    buf.push(val);
                                }
                                k += 2;
                            }
                        }
                        off_r[ch] = median_in_place(&mut buf);
                    }
                });
            detrend_in_place(&mut off, nr, nchan, t);
        }

        v.par_chunks_mut(plane_sz)
            .enumerate()
            .for_each(|(r, plane)| {
                for y in 0..ny {
                    let row = &mut plane[y * nx..(y + 1) * nx];
                    for ch in 0..nchan {
                        let o = off[r * nchan + ch] as f32;
                        let c_base = ch * CHAN;
                        let mut k = par;
                        while k < CHAN {
                            row[c_base + k] -= o;
                            k += 2;
                        }
                    }
                }
            });
    }

    // Side reference columns (left 4 + right 4), smoothed along rows with uniform_filter1d
    v.par_chunks_mut(plane_sz).for_each(|plane| {
        let mut side = vec![0.0_f64; ny];
        for y in 0..ny {
            let row = &plane[y * nx..(y + 1) * nx];
            let mut s = 0.0;
            for k in 0..NREF {
                s += row[k] as f64 + row[nx - NREF + k] as f64;
            }
            side[y] = s / ((2 * NREF) as f64);
        }
        let sm = uniform_filter1d_nearest(&side, side_window);
        for y in 0..ny {
            let o = sm[y] as f32;
            let row = &mut plane[y * nx..(y + 1) * nx];
            for val in row.iter_mut() {
                *val -= o;
            }
        }
    });
}

/// Subtract detrended per-read row median of unmasked pixels (`ramp.remove_common_mode`).
pub fn remove_common_mode_in_place(
    v: &mut [f32],
    mask: &[u8],
    nr: usize,
    ny: usize,
    nx: usize,
    t: &[f64],
    per_channel: bool,
) {
    let plane_sz = ny * nx;
    if per_channel {
        let nchan = nx / CHAN;
        let m = ny * nchan;
        let mut med = vec![0.0_f64; nr * m];
        med.par_chunks_mut(m).enumerate().for_each(|(r, med_r)| {
            let plane = &v[r * plane_sz..(r + 1) * plane_sz];
            let mut buf = Vec::with_capacity(CHAN);
            for y in 0..ny {
                let row = &plane[y * nx..(y + 1) * nx];
                let mrow = &mask[y * nx..(y + 1) * nx];
                for ch in 0..nchan {
                    buf.clear();
                    let c0 = ch * CHAN;
                    for k in 0..CHAN {
                        if mrow[c0 + k] == 0 {
                            let val = row[c0 + k] as f64;
                            if val.is_finite() {
                                buf.push(val);
                            }
                        }
                    }
                    let mv = median_in_place(&mut buf);
                    med_r[y * nchan + ch] = if mv.is_finite() { mv } else { 0.0 };
                }
            }
        });
        detrend_in_place(&mut med, nr, m, t);
        v.par_chunks_mut(plane_sz)
            .enumerate()
            .for_each(|(r, plane)| {
                let med_r = &med[r * m..(r + 1) * m];
                for y in 0..ny {
                    let row = &mut plane[y * nx..(y + 1) * nx];
                    for ch in 0..nchan {
                        let o = med_r[y * nchan + ch] as f32;
                        let c0 = ch * CHAN;
                        for k in 0..CHAN {
                            row[c0 + k] -= o;
                        }
                    }
                }
            });
    } else {
        let mut med = vec![0.0_f64; nr * ny];
        med.par_chunks_mut(ny).enumerate().for_each(|(r, med_r)| {
            let plane = &v[r * plane_sz..(r + 1) * plane_sz];
            let mut buf = Vec::with_capacity(nx);
            for y in 0..ny {
                buf.clear();
                let row = &plane[y * nx..(y + 1) * nx];
                let mrow = &mask[y * nx..(y + 1) * nx];
                for x in 0..nx {
                    if mrow[x] == 0 {
                        let val = row[x] as f64;
                        if val.is_finite() {
                            buf.push(val);
                        }
                    }
                }
                let mv = median_in_place(&mut buf);
                med_r[y] = if mv.is_finite() { mv } else { 0.0 };
            }
        });
        detrend_in_place(&mut med, nr, ny, t);
        v.par_chunks_mut(plane_sz)
            .enumerate()
            .for_each(|(r, plane)| {
                let med_r = &med[r * ny..(r + 1) * ny];
                for y in 0..ny {
                    let o = med_r[y] as f32;
                    let row = &mut plane[y * nx..(y + 1) * nx];
                    for val in row.iter_mut() {
                        *val -= o;
                    }
                }
            });
    }
}

/// Source mask (`ramp.mask_sources`): 3x3 box smooth, 1D horizontal median subtraction, 4-conn dilation.
pub fn mask_sources(
    rate: &[f64],
    ny: usize,
    nx: usize,
    y0: usize,
    nsig: f64,
    grow: usize,
    width: usize,
) -> Vec<u8> {
    let mut finite_vals: Vec<f64> = rate.iter().copied().filter(|v| v.is_finite()).collect();
    let fill = median_in_place(&mut finite_vals);
    let r: Vec<f64> = rate
        .iter()
        .map(|&v| if v.is_finite() { v } else { fill })
        .collect();

    // 3x3 uniform filter with mode="nearest"
    let mut sm = vec![0.0_f64; ny * nx];
    sm.par_chunks_mut(nx).enumerate().for_each(|(y, sm_row)| {
        let ym = y.saturating_sub(1);
        let yp = (y + 1).min(ny - 1);
        for x in 0..nx {
            let xm = x.saturating_sub(1);
            let xp = (x + 1).min(nx - 1);
            let s = r[ym * nx + xm]
                + r[ym * nx + x]
                + r[ym * nx + xp]
                + r[y * nx + xm]
                + r[y * nx + x]
                + r[y * nx + xp]
                + r[yp * nx + xm]
                + r[yp * nx + x]
                + r[yp * nx + xp];
            sm_row[x] = s / 9.0;
        }
    });

    // Horizontal median filter (size=(1, width), mode="nearest")
    let mut res = vec![0.0_f64; ny * nx];
    res.par_chunks_mut(nx).enumerate().for_each(|(y, res_row)| {
        let row = &sm[y * nx..(y + 1) * nx];
        let med = median_filter_1d_nearest(row, width);
        for x in 0..nx {
            res_row[x] = row[x] - med[x];
        }
    });

    // Robust std on non-reference pixels
    let mut sci_res = Vec::with_capacity(ny * nx);
    for y in 0..ny {
        if is_ref_row(y0 + y) {
            continue;
        }
        for x in NREF..(nx.saturating_sub(NREF)) {
            sci_res.push(res[y * nx + x]);
        }
    }
    let thresh = nsig * robust_std(&sci_res);

    let mut cur: Vec<u8> = res.iter().map(|&v| u8::from(v > thresh)).collect();
    let mut next = vec![0_u8; ny * nx];
    // 4-connected binary dilation `grow` times (matches scipy.ndimage.binary_dilation default)
    for _ in 0..grow {
        next.par_chunks_mut(nx)
            .enumerate()
            .for_each(|(y, nxt_row)| {
                for x in 0..nx {
                    let mut hit = cur[y * nx + x] != 0;
                    if !hit && y > 0 && cur[(y - 1) * nx + x] != 0 {
                        hit = true;
                    }
                    if !hit && y + 1 < ny && cur[(y + 1) * nx + x] != 0 {
                        hit = true;
                    }
                    if !hit && x > 0 && cur[y * nx + x - 1] != 0 {
                        hit = true;
                    }
                    if !hit && x + 1 < nx && cur[y * nx + x + 1] != 0 {
                        hit = true;
                    }
                    nxt_row[x] = u8::from(hit);
                }
            });
        std::mem::swap(&mut cur, &mut next);
    }

    // OR with bad | ref
    for y in 0..ny {
        let rrow = is_ref_row(y0 + y);
        for x in 0..nx {
            let idx = y * nx + x;
            if rrow || x < NREF || x >= nx - NREF || !rate[idx].is_finite() {
                cur[idx] = 1;
            }
        }
    }
    cur
}

/// Per-row median of unmasked pixels minus its running median over `window` rows (`ramp.row_term`).
pub fn row_term(rate: &[f64], mask: &[u8], ny: usize, nx: usize, window: usize) -> Vec<f64> {
    let mut rm: Vec<f64> = (0..ny)
        .into_par_iter()
        .map(|y| {
            let mut buf = Vec::with_capacity(nx);
            let off = y * nx;
            for x in 0..nx {
                if mask[off + x] == 0 && rate[off + x].is_finite() {
                    buf.push(rate[off + x]);
                }
            }
            median_in_place(&mut buf)
        })
        .collect();

    let mut fin: Vec<f64> = rm.iter().copied().filter(|v| v.is_finite()).collect();
    let fill = median_in_place(&mut fin);
    if !fill.is_finite() {
        return vec![0.0; ny];
    }
    for v in &mut rm {
        if !v.is_finite() {
            *v = fill;
        }
    }
    let sm = median_filter_1d_nearest(&rm, window);
    rm.into_iter().zip(sm).map(|(a, b)| a - b).collect()
}

/// Per-channel `row_term` (`ramp.channel_terms`).
pub fn channel_terms(
    rate: &[f64],
    mask: &[u8],
    ny: usize,
    nw: usize,
    c0: usize,
    window: usize,
    min_cols: usize,
) -> Vec<f64> {
    let mut out = vec![0.0_f64; ny * nw];
    let mut lo = (c0 / CHAN) * CHAN;
    while lo < c0 + nw {
        let a = lo.max(c0) - c0;
        let b = (lo + CHAN).min(c0 + nw) - c0;
        if b - a >= min_cols {
            let sub_w = b - a;
            let mut sub_r = vec![0.0_f64; ny * sub_w];
            let mut sub_m = vec![0_u8; ny * sub_w];
            for y in 0..ny {
                sub_r[y * sub_w..(y + 1) * sub_w].copy_from_slice(&rate[y * nw + a..y * nw + b]);
                sub_m[y * sub_w..(y + 1) * sub_w].copy_from_slice(&mask[y * nw + a..y * nw + b]);
            }
            let rt = row_term(&sub_r, &sub_m, ny, sub_w, window);
            for y in 0..ny {
                for x in a..b {
                    out[y * nw + x] = rt[y];
                }
            }
        }
        lo += CHAN;
    }
    out
}

pub fn read_noise_from_refcols(v: &[f32], nr: usize, ny: usize, nx: usize, y0: usize) -> f64 {
    let plane_sz = ny * nx;
    let mut diffs = Vec::new();
    for r in 0..nr - 1 {
        let p0 = &v[r * plane_sz..(r + 1) * plane_sz];
        let p1 = &v[(r + 1) * plane_sz..(r + 2) * plane_sz];
        for y in 0..ny {
            if is_ref_row(y0 + y) {
                continue;
            }
            let off = y * nx;
            for k in 0..NREF {
                diffs.push((p1[off + k] - p0[off + k]) as f64);
                diffs.push((p1[off + nx - NREF + k] - p0[off + nx - NREF + k]) as f64);
            }
        }
    }
    robust_std(&diffs) / std::f64::consts::SQRT_2
}

pub struct RateImageOut {
    pub rate: Vec<f64>,
    pub err: Vec<f64>,
    pub dq: Vec<u32>,
    pub read_noise: f64,
    pub mask: Option<Vec<u8>>,
}

/// Complete L1 ramp reduction (`ramp.rate_image`).
#[allow(clippy::too_many_arguments)]
pub fn rate_image(
    cube: &[f32], // (nr, ny, nx)
    nr: usize,
    ny: usize,
    nx: usize,
    y0: usize,
    t: &[f64],
    do_refpix: bool,
    do_rows: bool,
    do_channels: bool,
    do_jumps: bool,
    source_mask: Option<&[u8]>,
    c0: usize,
    c1: usize,
    saturation: f64,
    nsig: f64,
    read_noise: Option<f64>,
    gain: f64,
) -> RateImageOut {
    let plane_sz = ny * nx;
    let nw = c1 - c0;

    // Saturation mask: True for reads before first read >= saturation
    let mut ok = vec![0_u8; nr * plane_sz];
    for y in 0..ny {
        for x in 0..nx {
            let mut good = true;
            for r in 0..nr {
                let idx = r * plane_sz + y * nx + x;
                if (cube[idx] as f64) >= saturation {
                    good = false;
                }
                ok[idx] = u8::from(good);
            }
        }
    }

    // Bias subtract first resultant
    let mut v = cube.to_vec();
    let v0 = cube[..plane_sz].to_vec();
    v.par_chunks_mut(plane_sz).for_each(|plane| {
        for i in 0..plane_sz {
            plane[i] -= v0[i];
        }
    });

    if do_refpix {
        refpix_in_place(&mut v, nr, ny, nx, y0, t, 11);
    }

    let mut ref_m = vec![0_u8; plane_sz];
    for y in 0..ny {
        let rrow = is_ref_row(y0 + y);
        for x in 0..nx {
            if rrow || x < NREF || x >= nx - NREF {
                ref_m[y * nx + x] = 1;
            }
        }
    }

    let full = if do_rows || (source_mask.is_none() && do_channels) {
        if do_jumps {
            Some(jump_slope_f32(&v, Some(&ok), nr, ny, nx, 0, nx, t, nsig, Some(3.0)).0)
        } else {
            Some(ols_slope_f32(&v, Some(&ok), nr, ny, nx, t))
        }
    } else {
        None
    };

    let mask: Option<Vec<u8>> = if let Some(sm) = source_mask {
        Some(
            sm.iter()
                .zip(&ref_m)
                .map(|(&a, &b)| u8::from(a != 0 || b != 0))
                .collect(),
        )
    } else {
        full.as_ref()
            .map(|f_arr| mask_sources(f_arr, ny, nx, y0, 3.0, 4, 41))
    };

    if do_rows {
        remove_common_mode_in_place(&mut v, mask.as_ref().unwrap(), nr, ny, nx, t, false);
    }
    if do_channels {
        remove_common_mode_in_place(&mut v, mask.as_ref().unwrap(), nr, ny, nx, t, true);
    }

    let rn = read_noise.unwrap_or_else(|| read_noise_from_refcols(&v, nr, ny, nx, y0));

    let (mut rate, njump) = if do_jumps {
        jump_slope_f32(&v, Some(&ok), nr, ny, nx, c0, c1, t, nsig, Some(rn))
    } else {
        let full_r = ols_slope_f32(&v, Some(&ok), nr, ny, nx, t);
        let mut sub_r = vec![0.0_f64; ny * nw];
        for y in 0..ny {
            sub_r[y * nw..(y + 1) * nw].copy_from_slice(&full_r[y * nx + c0..y * nx + c1]);
        }
        (sub_r, vec![0_i16; ny * nw])
    };

    let mw: Option<Vec<u8>> = mask.as_ref().map(|m| {
        let mut sub = vec![0_u8; ny * nw];
        for y in 0..ny {
            sub[y * nw..(y + 1) * nw].copy_from_slice(&m[y * nx + c0..y * nx + c1]);
        }
        sub
    });

    if do_rows {
        let rt = row_term(full.as_ref().unwrap(), mask.as_ref().unwrap(), ny, nx, 31);
        for y in 0..ny {
            let rty = rt[y];
            for ix in 0..nw {
                rate[y * nw + ix] -= rty;
            }
        }
    }
    if do_channels {
        let ct = channel_terms(&rate, mw.as_ref().unwrap(), ny, nw, c0, 31, 40);
        for i in 0..rate.len() {
            rate[i] -= ct[i];
        }
    }

    let mut dts: Vec<f64> = (0..nr - 1).map(|k| t[k + 1] - t[k]).collect();
    let dt_med = median_in_place(&mut dts);

    let mut err = vec![f64::NAN; ny * nw];
    let mut dq = vec![0_u32; ny * nw];
    for y in 0..ny {
        for ix in 0..nw {
            let x = c0 + ix;
            let mut n_ok = 0_usize;
            for r in 0..nr {
                if ok[r * plane_sz + y * nx + x] != 0 {
                    n_ok += 1;
                }
            }
            let idx = y * nw + ix;
            let mut flag = 0_u32;
            if n_ok < nr {
                flag |= SATURATED;
            }
            if n_ok < 2 {
                flag |= DO_NOT_USE;
                rate[idx] = f64::NAN;
            } else {
                let nf = n_ok as f64;
                let f = if rate[idx].is_finite() {
                    rate[idx].max(0.0) * gain
                } else {
                    0.0
                };
                let var = 6.0 * f * (nf * nf + 1.0) / (5.0 * nf * (nf * nf - 1.0) * dt_med)
                    + 12.0 * (rn * gain).powi(2) / (nf * (nf * nf - 1.0) * dt_med * dt_med);
                err[idx] = var.sqrt() / gain;
            }
            if njump[idx] > 0 {
                flag |= JUMP_DET;
            }
            if ref_m[y * nx + x] != 0 {
                flag |= DO_NOT_USE;
            }
            dq[idx] = flag;
        }
    }

    RateImageOut {
        rate,
        err,
        dq,
        read_noise: rn,
        mask: mw,
    }
}
