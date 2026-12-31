//! Per-row optimal extraction, trace refinement, host locking, and Frisch-Waugh null tests (`extract.py`).

use nalgebra::DMatrix;
use rayon::prelude::*;

use crate::stats::{interp1d_clamped, interp1d_scalar, median_in_place, wls};

/// Evaluate cross-profile at fraction `frac` and offsets `u`.
fn sample_cross_profile(
    grid: &[f64],
    centres: &[f64],
    profiles: &[f64], // nbands x ngrid
    frac: f64,
    u: &[f64],
) -> Vec<f64> {
    let nb = centres.len();
    let ng = grid.len();
    let prof_at: Vec<f64> = if nb == 1 {
        profiles[..ng].to_vec()
    } else {
        let f = frac.clamp(centres[0], centres[nb - 1]);
        let k = centres
            .partition_point(|&c| c < f)
            .saturating_sub(1)
            .min(nb - 2);
        let w = (f - centres[k]) / (centres[k + 1] - centres[k]);
        let p0 = &profiles[k * ng..(k + 1) * ng];
        let p1 = &profiles[(k + 1) * ng..(k + 2) * ng];
        (0..ng).map(|i| (1.0 - w) * p0[i] + w * p1[i]).collect()
    };
    u.iter()
        .map(|&ui| interp1d_scalar(ui, grid, &prof_at, 0.0, 0.0))
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn build_design(
    u: &[f64],
    frac: f64,
    grid: &[f64],
    centres: &[f64],
    profiles: &[f64],
    host: Option<(&[f64], &[f64])>,
    with_host: bool,
    with_linear: bool,
) -> DMatrix<f64> {
    let p_col = sample_cross_profile(grid, centres, profiles, frac, u);
    let has_h = host.is_some() && with_host;
    let ncol = 2 + usize::from(has_h) + usize::from(with_linear);
    let nrow = u.len();
    let mut a = DMatrix::zeros(nrow, ncol);
    for r in 0..nrow {
        let mut c = 0;
        a[(r, c)] = p_col[r];
        c += 1;
        if let Some((hx, hp)) = host {
            if with_host {
                a[(r, c)] = interp1d_scalar(u[r], hx, hp, 0.0, 0.0);
                c += 1;
            }
        }
        a[(r, c)] = 1.0;
        c += 1;
        if with_linear {
            a[(r, c)] = u[r] / 10.0;
        }
    }
    a
}

/// Build stacked de-tilted cross-dispersion profiles in `nbands` bands (`extract.cross_profile`).
#[allow(clippy::too_many_arguments)]
pub fn build_cross_profile(
    d: &[f64],
    ny: usize,
    nx: usize,
    grid: &[f64],
    star_x: &[f64],
    star_y: &[f64],
    star_dx: &[f64],
    star_tilt: &[f64],
    star_blue: &[f64],
    star_red: &[f64],
    nbands: usize,
    el_box: i32,
) -> (Vec<f64>, usize) {
    let ng = grid.len();
    let unit_box = |p: &mut [f64]| {
        let mut s = 0.0;
        for b in -el_box..=el_box {
            s += interp1d_clamped(b as f64, grid, p);
        }
        for v in p.iter_mut() {
            *v /= s;
        }
    };

    let mut per_star: Vec<Vec<Vec<f64>>> = Vec::new();
    let mut sbuf = Vec::with_capacity(16);
    let mut u_cols = [0.0_f64; 33];
    let mut vals = [0.0_f64; 33];

    for i in 0..star_x.len() {
        let yb = star_y[i] + star_blue[i];
        let yr = star_y[i] + star_red[i];
        let r0 = yb.min(yr).ceil() as i32;
        let r1 = yb.max(yr).floor() as i32;
        let mut acc_sum = vec![vec![0.0_f64; ng]; nbands];
        let mut acc_cnt = vec![vec![0_usize; ng]; nbands];
        let mut band_rows = vec![0_usize; nbands];

        for r in r0..=r1 {
            if r < 0 || r >= ny as i32 {
                continue;
            }
            let xc = star_x[i] + star_dx[i] + star_tilt[i] * ((r as f64) - star_y[i]);
            let xi = xc.floor() as i32;
            if xi - 16 < 0 || xi + 17 > nx as i32 {
                continue;
            }
            let off = (r as usize) * nx;
            sbuf.clear();
            for c in (xi - 16)..(xi - 8) {
                let v = d[off + c as usize];
                if v.is_finite() {
                    sbuf.push(v);
                }
            }
            for c in (xi + 9)..(xi + 17) {
                let v = d[off + c as usize];
                if v.is_finite() {
                    sbuf.push(v);
                }
            }
            let bg = median_in_place(&mut sbuf);
            for k in 0..33 {
                let col = (xi - 16 + k as i32) as f64;
                u_cols[k] = col - xc;
                vals[k] = d[off + (xi - 16 + k as i32) as usize] - bg;
            }
            let frac = ((r as f64) - yb) / (yr - yb);
            let b_idx =
                ((frac * (nbands as f64)) as isize).clamp(0, (nbands - 1) as isize) as usize;
            band_rows[b_idx] += 1;
            for g in 0..ng {
                let v = interp1d_clamped(grid[g], &u_cols, &vals);
                if v.is_finite() {
                    acc_sum[b_idx][g] += v;
                    acc_cnt[b_idx][g] += 1;
                }
            }
        }
        if band_rows.iter().all(|&c| c > 0) {
            let mut bands_out = Vec::with_capacity(nbands);
            for b in 0..nbands {
                let mut mean: Vec<f64> = (0..ng)
                    .map(|g| {
                        if acc_cnt[b][g] > 0 {
                            acc_sum[b][g] / (acc_cnt[b][g] as f64)
                        } else {
                            f64::NAN
                        }
                    })
                    .collect();
                unit_box(&mut mean);
                bands_out.push(mean);
            }
            per_star.push(bands_out);
        }
    }

    let nstars = per_star.len();
    if nstars == 0 {
        return (Vec::new(), 0);
    }
    let mut prof_flat = Vec::with_capacity(nbands * ng);
    let mut buf = Vec::with_capacity(nstars);
    for b in 0..nbands {
        let mut med = vec![0.0_f64; ng];
        for g in 0..ng {
            buf.clear();
            for s in 0..nstars {
                let v = per_star[s][b][g];
                if v.is_finite() {
                    buf.push(v);
                }
            }
            med[g] = median_in_place(&mut buf);
        }
        unit_box(&mut med);
        prof_flat.extend_from_slice(&med);
    }
    (prof_flat, nstars)
}

pub struct ExtractedRow {
    pub row_abs: i32,
    pub xc_abs: f64,
    pub counts: f64,
    pub counts_err: f64,
    pub chi2r: f64,
    pub host_amp: f64,
    pub frac: f64,
    pub nclip: i32,
}

/// Per-row weighted least squares extraction (`extract.extract_rows`).
#[allow(clippy::too_many_arguments)]
pub fn extract_rows(
    sci: &[f64],
    err: &[f64],
    good: &[u8],
    ny: usize,
    nx: usize,
    x0: i32,
    y0: i32,
    x_direct: f64,
    y_direct: f64,
    dx: f64,
    shift: f64,
    tilt: f64,
    y_blue: f64,
    y_red: f64,
    rows: &[i32],
    grid: &[f64],
    centres: &[f64],
    profiles: &[f64],
    host: Option<(&[f64], &[f64])>,
    with_host: bool,
    with_linear: bool,
    win_lo: i32,
    win_hi: i32,
    neg_clip: Option<f64>,
) -> Vec<ExtractedRow> {
    let has_h = host.is_some() && with_host;
    let ncols = (win_hi - win_lo + 1) as usize;
    let span_y = y_red - y_blue;

    rows.par_iter()
        .map(|&r| {
            let frac = ((r as f64) - y_blue) / span_y;
            let mut rec = ExtractedRow {
                row_abs: r + y0,
                xc_abs: f64::NAN,
                counts: f64::NAN,
                counts_err: f64::NAN,
                chi2r: f64::NAN,
                host_amp: f64::NAN,
                frac,
                nclip: 0,
            };
            let xc = x_direct + dx + shift + tilt * ((r as f64) - y_direct);
            let c0 = (xc.round() as i32) + win_lo;
            let c1 = (xc.round() as i32) + win_hi;
            if r < 0 || r >= ny as i32 || c0 < 0 || c1 >= nx as i32 {
                return rec;
            }
            let off = (r as usize) * nx;
            let u: Vec<f64> = (c0..=c1).map(|c| (c as f64) - xc).collect();
            let a_full = build_design(
                &u,
                frac,
                grid,
                centres,
                profiles,
                host,
                with_host,
                with_linear,
            );
            let nparam = a_full.ncols();
            let min_ok = 12_usize.max(nparam + 4);

            let mut ok = vec![false; ncols];
            let mut nok = 0_usize;
            for k in 0..ncols {
                let col = (c0 + k as i32) as usize;
                let row_fin = (0..nparam).all(|j| a_full[(k, j)].is_finite());
                if good[off + col] != 0 && row_fin {
                    ok[k] = true;
                    nok += 1;
                } else if u[k].abs() < 2.5 {
                    return rec;
                }
            }
            if nok < min_ok {
                return rec;
            }

            let solve_subset = |mask: &[bool]| -> (Vec<f64>, DMatrix<f64>, f64, usize) {
                let cnt = mask.iter().filter(|&&b| b).count();
                let mut a_sub = DMatrix::zeros(cnt, nparam);
                let mut d_sub = Vec::with_capacity(cnt);
                let mut e_sub = Vec::with_capacity(cnt);
                let mut row_i = 0;
                for k in 0..ncols {
                    if mask[k] {
                        let col = (c0 + k as i32) as usize;
                        for j in 0..nparam {
                            a_sub[(row_i, j)] = a_full[(k, j)];
                        }
                        d_sub.push(sci[off + col]);
                        e_sub.push(err[off + col]);
                        row_i += 1;
                    }
                }
                let (cf, cov, chi2) = wls(&a_sub, &d_sub, &e_sub);
                (cf, cov, chi2, cnt)
            };

            let (mut cf, mut cov, mut chi2, mut cnt) = solve_subset(&ok);
            let mut chi2r = chi2 / (cnt.saturating_sub(nparam).max(1) as f64);

            if let Some(nc) = neg_clip {
                let mut z = vec![0.0_f64; ncols];
                let mut z_abs_ok = Vec::with_capacity(cnt);
                for k in 0..ncols {
                    let col = (c0 + k as i32) as usize;
                    let mut pred = 0.0;
                    for j in 0..nparam {
                        pred += a_full[(k, j)] * cf[j];
                    }
                    z[k] = (sci[off + col] - pred) / err[off + col];
                    if ok[k] && z[k].is_finite() {
                        z_abs_ok.push(z[k].abs());
                    }
                }
                let scale = (1.4826 * median_in_place(&mut z_abs_ok)).max(1.0);
                let mut n_low = 0_usize;
                let mut new_ok = ok.clone();
                for k in 0..ncols {
                    if ok[k] && (z[k] / scale) < -nc {
                        new_ok[k] = false;
                        n_low += 1;
                    }
                }
                if n_low > 0 && cnt - n_low >= min_ok {
                    rec.nclip = n_low as i32;
                    let res = solve_subset(&new_ok);
                    cf = res.0;
                    cov = res.1;
                    chi2 = res.2;
                    cnt = res.3;
                    chi2r = chi2 / (cnt.saturating_sub(nparam).max(1) as f64);
                }
            }

            rec.xc_abs = xc + x0 as f64;
            rec.counts = cf[0];
            rec.counts_err = (cov[(0, 0)] * chi2r.max(1.0)).sqrt();
            rec.chi2r = chi2r;
            if has_h {
                rec.host_amp = cf[1];
            }
            rec
        })
        .collect()
}

/// Frisch-Waugh null-position fluxes and errors (`extract.null_fluxes`).
#[allow(clippy::too_many_arguments)]
pub fn null_fluxes(
    sci: &[f64],
    err: &[f64],
    good: &[u8],
    nx: usize,
    x_direct: f64,
    y_direct: f64,
    dx: f64,
    shift: f64,
    tilt: f64,
    use_rows: &[i32],
    use_fracs: &[f64],
    use_chi2r: &[f64],
    grid: &[f64],
    centres: &[f64],
    profiles: &[f64],
    host: Option<(&[f64], &[f64])>,
    with_host: bool,
    with_linear: bool,
    win_lo: i32,
    win_hi: i32,
    offsets: &[f64],
) -> (Vec<f64>, Vec<f64>) {
    let n_off = offsets.len();
    let ncols = (win_hi - win_lo + 1) as usize;
    let mut flux = vec![0.0_f64; n_off];
    let mut var = vec![0.0_f64; n_off];

    for idx in 0..use_rows.len() {
        let r = use_rows[idx];
        let frac = use_fracs[idx];
        let chi2r = use_chi2r[idx];
        let xc = x_direct + dx + shift + tilt * ((r as f64) - y_direct);
        let c0 = (xc.round() as i32) + win_lo;
        let off = (r as usize) * nx;
        let u: Vec<f64> = (0..ncols).map(|k| ((c0 + k as i32) as f64) - xc).collect();
        let a_full = build_design(
            &u,
            frac,
            grid,
            centres,
            profiles,
            host,
            with_host,
            with_linear,
        );
        let nparam = a_full.ncols();

        let ok_idx: Vec<usize> = (0..ncols)
            .filter(|&k| good[off + (c0 + k as i32) as usize] != 0)
            .collect();
        let nok = ok_idx.len();
        if nok == 0 {
            continue;
        }
        let mut a = DMatrix::zeros(nok, nparam);
        let mut d = vec![0.0_f64; nok];
        let mut inv_e = vec![0.0_f64; nok];
        for (ri, &k) in ok_idx.iter().enumerate() {
            let col = (c0 + k as i32) as usize;
            let ie = 1.0 / err[off + col];
            inv_e[ri] = ie;
            d[ri] = sci[off + col] * ie;
            for j in 0..nparam {
                a[(ri, j)] = a_full[(k, j)] * ie;
            }
        }
        let q = a.qr().q();
        let d_vec = nalgebra::DVector::from_column_slice(&d);
        let d_resid = &d_vec - &q * (q.transpose() * &d_vec);

        let mut t_mat = DMatrix::zeros(nok, n_off);
        for (oi, &o) in offsets.iter().enumerate() {
            let u_shift: Vec<f64> = ok_idx.iter().map(|&k| u[k] - o).collect();
            let p_col = sample_cross_profile(grid, centres, profiles, frac, &u_shift);
            for ri in 0..nok {
                t_mat[(ri, oi)] = p_col[ri] * inv_e[ri];
            }
        }
        let t_resid = &t_mat - &q * (q.transpose() * &t_mat);
        for oi in 0..n_off {
            let mut w = 0.0;
            let mut num = 0.0;
            for ri in 0..nok {
                let tv = t_resid[(ri, oi)];
                w += tv * tv;
                num += tv * d_resid[ri];
            }
            if w > 1e-12 {
                flux[oi] += num / w;
                var[oi] += chi2r.max(1.0) / w;
            }
        }
    }

    let err_out: Vec<f64> = var.into_iter().map(f64::sqrt).collect();
    (flux, err_out)
}
