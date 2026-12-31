//! Emission-line detection, grid-marginalized Gaussian fitting, and redshift matching.

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

use nalgebra::{DMatrix, DVector};
use rayon::prelude::*;

use crate::stats::{median_in_place, pinv, rolling_median};

pub const PIX: f64 = 0.11;
pub const APCOR_HALF: i32 = 3;
pub const PSF_SIGMA_PX: f64 = 0.6;
pub const SERSIC_BN_1: f64 = 1.678;
pub const SERSIC_BN_4: f64 = 7.669;
pub const SNR_MIN: f64 = 3.5;
pub const EDGE_LO: f64 = 1012.0;
pub const EDGE_HI: f64 = 1895.0;
pub const PHOTZ_TOL: f64 = 0.1;
pub const CONT_NM: usize = 61;
pub const FLUX_CGS: f64 = 10e-19;
pub const SIGMA_MIN: f64 = 0.8;
pub const SIGMA_MAX: f64 = 10.0;
pub const NSIGMA: usize = 14;
pub const MIN_FIT_POINTS: usize = 20;
pub const NII_RATIO: f64 = 2.94;

pub const SHIFTS: [f64; 17] = [
    -2.0, -1.75, -1.5, -1.25, -1.0, -0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75,
    2.0,
];

pub const LINES: [(&str, f64); 12] = [
    ("Ha", 656.46),
    ("NII", 658.52),
    ("SII", 672.4),
    ("Hb", 486.27),
    ("OIII", 500.82),
    ("OIII4959", 496.03),
    ("OII", 372.8),
    ("HeI", 1083.3),
    ("Pab", 1282.2),
    ("Pag", 1094.1),
    ("SIII", 953.3),
    ("SIII9069", 906.9),
];

pub const PRIMARY: [&str; 6] = ["Ha", "OIII", "OII", "Pab", "SIII", "HeI"];

pub type CompSpec = (f64, usize, f64);

pub const SINGLE_COMP: [CompSpec; 1] = [(1.0, 0, 1.0)];
pub const HA_COMPLEX: [CompSpec; 5] = [
    (656.46, 0, 1.0),
    (658.52, 1, 1.0),
    (654.99, 1, 1.0 / NII_RATIO),
    (671.83, 2, 1.0),
    (673.27, 2, 1.0),
];
pub const OIII_COMPLEX: [CompSpec; 3] =
    [(500.82, 0, 1.0), (496.03, 0, 1.0 / 2.98), (486.27, 1, 1.0)];

#[inline]
pub fn apcor() -> f64 {
    10.0_f64.powf(0.4 * 0.11)
}

#[inline]
pub fn line_sigma(shape_r: f64) -> f64 {
    let r = if shape_r.is_finite() { shape_r } else { 0.0 };
    1.2_f64.hypot(0.6 * r / PIX)
}

/// 1D Gaussian matched filter matching `lines.matched_filter`.
pub fn matched_filter(f: &[f64], e: &[f64], sigma: f64) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let n = f.len();
    let h = (3.0 * sigma).ceil() as isize;
    let klen = (2 * h + 1) as usize;
    let mut k = vec![0.0_f64; klen];
    let mut ksum = 0.0;
    for i in 0..klen {
        let u = (i as isize - h) as f64;
        let v = (-0.5 * (u / sigma).powi(2)).exp();
        k[i] = v;
        ksum += v;
    }
    for v in &mut k {
        *v /= ksum;
    }
    let k2: Vec<f64> = k.iter().map(|&v| v * v).collect();

    let mut a_out = vec![f64::NAN; n];
    let mut ae_out = vec![f64::NAN; n];
    let mut snr_out = vec![f64::NAN; n];

    // Precompute ok, ivar, f_ivar
    let mut ok = vec![0.0_f64; n];
    let mut ivar = vec![0.0_f64; n];
    let mut f_ivar = vec![0.0_f64; n];
    for i in 0..n {
        if f[i].is_finite() && e[i].is_finite() && e[i] > 0.0 {
            let iv = 1.0 / (e[i] * e[i]);
            ok[i] = 1.0;
            ivar[i] = iv;
            f_ivar[i] = f[i] * iv;
        }
    }

    // Same-mode convolution (symmetric kernel)
    let n_i = n as isize;
    for i in 0..n {
        let mut num = 0.0;
        let mut den = 0.0;
        let mut cover = 0.0;
        let j0 = (i as isize - h).max(0) as usize;
        let j1 = (i as isize + h).min(n_i - 1) as usize;
        for j in j0..=j1 {
            let ki = (j as isize - i as isize + h) as usize;
            num += f_ivar[j] * k[ki];
            den += ivar[j] * k2[ki];
            cover += ok[j] * k[ki];
        }
        if cover >= 0.7 && den > 0.0 {
            let sden = den.sqrt();
            a_out[i] = num / den;
            ae_out[i] = 1.0 / sden;
            snr_out[i] = num / sden;
        }
    }

    (a_out, ae_out, snr_out)
}

pub struct LineFit {
    pub p: Vec<Vec<f64>>,   // n_grid x n_param
    pub cov: Vec<Vec<f64>>, // n_grid x (n_param * n_param) row-major
    pub n_param: usize,
    pub wt: Vec<f64>,
    pub sig: Vec<f64>,
}

/// Grid-marginalized pixel-integrated Gaussian(s) + linear continuum fit (`lines.fit_line`).
pub fn fit_line(
    grid: &[f64],
    f: &[f64],
    e: &[f64],
    lam: f64,
    comps: &[CompSpec],
    sigma_max: f64,
) -> Option<LineFit> {
    let base_lam = comps[0].0;
    let ratios: Vec<f64> = comps.iter().map(|c| c.0 / base_lam).collect();
    let groups: Vec<usize> = comps.iter().map(|c| c.1).collect();
    let weights: Vec<f64> = comps.iter().map(|c| c.2).collect();
    let ng = groups.iter().copied().max().unwrap_or(0) + 1;
    let n_param = ng + 2;

    let r_min = ratios.iter().copied().fold(f64::INFINITY, f64::min);
    let r_max = ratios.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let half = 3.0 * sigma_max + 10.0;
    let lo_w = lam * r_min - half;
    let hi_w = lam * r_max + half;

    let mut x = Vec::new();
    let mut y = Vec::new();
    let mut iv = Vec::new();
    for i in 0..grid.len() {
        let g = grid[i];
        if g >= lo_w && g <= hi_w && f[i].is_finite() && e[i].is_finite() && e[i] > 0.0 {
            x.push(g);
            y.push(f[i]);
            iv.push(1.0 / (e[i] * e[i]));
        }
    }
    let nx = x.len();
    if nx < MIN_FIT_POINTS {
        return None;
    }
    let dx = grid[1] - grid[0];
    let half_dx = 0.5 * dx;
    let inv_dx = 1.0 / dx;

    // geomspace(SIGMA_MIN, sigma_max, NSIGMA)
    let log_min = SIGMA_MIN.ln();
    let log_max = sigma_max.ln();
    let mut sig_vals = [0.0_f64; NSIGMA];
    for i in 0..NSIGMA {
        let frac = (i as f64) / ((NSIGMA - 1) as f64);
        sig_vals[i] = (log_min + frac * (log_max - log_min)).exp();
    }

    let n_grid = SHIFTS.len() * NSIGMA;
    let mut p_all = Vec::with_capacity(n_grid);
    let mut cov_all = Vec::with_capacity(n_grid);
    let mut chi2_all = Vec::with_capacity(n_grid);
    let mut sig_out = Vec::with_capacity(n_grid);

    let x_norm: Vec<f64> = x.iter().map(|&xi| (xi - lam) / half).collect();
    let mut a_mat = vec![0.0_f64; nx * n_param];

    for &shift in &SHIFTS {
        let lam_s = lam + shift;
        for &sig in &sig_vals {
            let inv_q = 1.0 / (std::f64::consts::SQRT_2 * sig);

            // Fill A (nx x n_param)
            for ix in 0..nx {
                let row_base = ix * n_param;
                for g_idx in 0..ng {
                    a_mat[row_base + g_idx] = 0.0;
                }
                for c_idx in 0..comps.len() {
                    let d = x[ix] - lam_s * ratios[c_idx];
                    let val = 0.5
                        * (libm::erf((d + half_dx) * inv_q) - libm::erf((d - half_dx) * inv_q))
                        * inv_dx
                        * weights[c_idx];
                    a_mat[row_base + groups[c_idx]] += val;
                }
                a_mat[row_base + ng] = 1.0;
                a_mat[row_base + ng + 1] = x_norm[ix];
            }

            // Form normal matrix AtWA (n_param x n_param) and AtWy (n_param)
            let mut atwa = DMatrix::zeros(n_param, n_param);
            let mut atwy = DVector::zeros(n_param);
            for ix in 0..nx {
                let w = iv[ix];
                let yi = y[ix];
                let row_base = ix * n_param;
                for i in 0..n_param {
                    let awi = a_mat[row_base + i] * w;
                    atwy[i] += awi * yi;
                    for j in i..n_param {
                        let v = awi * a_mat[row_base + j];
                        atwa[(i, j)] += v;
                    }
                }
            }
            for i in 0..n_param {
                for j in 0..i {
                    atwa[(i, j)] = atwa[(j, i)];
                }
            }

            let cov_mat = pinv(&atwa);
            let p_vec = &cov_mat * &atwy;

            let mut chi2 = 0.0;
            for ix in 0..nx {
                let row_base = ix * n_param;
                let mut pred = 0.0;
                for i in 0..n_param {
                    pred += a_mat[row_base + i] * p_vec[i];
                }
                let r = y[ix] - pred;
                chi2 += r * r * iv[ix];
            }

            let mut cov_flat = vec![0.0_f64; n_param * n_param];
            for i in 0..n_param {
                for j in 0..n_param {
                    cov_flat[i * n_param + j] = cov_mat[(i, j)];
                }
            }
            p_all.push(p_vec.as_slice().to_vec());
            cov_all.push(cov_flat);
            chi2_all.push(chi2);
            sig_out.push(sig);
        }
    }

    let cmin = chi2_all.iter().copied().fold(f64::INFINITY, f64::min);
    let mut wt: Vec<f64> = chi2_all
        .iter()
        .map(|&c| (-0.5 * (c - cmin)).exp())
        .collect();
    let wsum: f64 = wt.iter().sum();
    for w in &mut wt {
        *w /= wsum;
    }

    Some(LineFit {
        p: p_all,
        cov: cov_all,
        n_param,
        wt,
        sig: sig_out,
    })
}

pub fn marginal(fit: &LineFit, c: &[f64]) -> (f64, f64) {
    let n = c.len();
    let mut m = 0.0;
    let mut second = 0.0;
    for k in 0..fit.wt.len() {
        let mut v = 0.0;
        for i in 0..n {
            v += fit.p[k][i] * c[i];
        }
        let mut var = 0.0;
        let cov_k = &fit.cov[k];
        for i in 0..n {
            for j in 0..n {
                var += c[i] * cov_k[i * fit.n_param + j] * c[j];
            }
        }
        let w = fit.wt[k];
        m += w * v;
        second += w * (var + v * v);
    }
    (m, (second - m * m).max(0.0).sqrt())
}

pub fn fit_width(fit: &LineFit) -> f64 {
    let s: f64 = fit
        .wt
        .iter()
        .zip(&fit.sig)
        .map(|(&w, &sig)| w * sig.ln())
        .sum();
    s.exp()
}

type BoxFractionCache = OnceLock<Mutex<HashMap<(i32, i32, i32), f64>>>;

/// Share of a circular Sersic-n galaxy's light in a 2*half+1 pixel box (cached).
pub fn box_fraction(n: i32, re_q: i32, half: i32) -> f64 {
    static CACHE: BoxFractionCache = OnceLock::new();
    let map = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(&val) = map.lock().unwrap().get(&(n, re_q, half)) {
        return val;
    }

    let sub = 3_i32;
    let size = 40.0_f64.max(8.0 * (re_q as f64) / 4.0);
    let m = (size * (sub as f64)).round() as i32;
    let len = (2 * m + 1) as usize;
    let u: Vec<f64> = (-m..=m).map(|i| (i as f64) / (sub as f64)).collect();

    let prof: Vec<f64> = if re_q == 0 {
        u.iter()
            .map(|&ui| (-0.5 * (ui / PSF_SIGMA_PX).powi(2)).exp())
            .collect()
    } else {
        let bn = if n == 4 { 7.669 } else { 1.678 };
        let re = (re_q as f64) / 4.0;
        let inv_n = 1.0 / (n as f64);
        let mut raw = vec![0.0_f64; len];
        for (ix, &ux) in u.iter().enumerate() {
            let mut s = 0.0;
            for &uy in &u {
                let r = ux.hypot(uy);
                s += (-bn * ((r / re).powf(inv_n) - 1.0)).exp();
            }
            raw[ix] = s;
        }
        // Convolve with PSF kernel where |u| <= 5 * PSF_SIGMA_PX
        let kern: Vec<f64> = u
            .iter()
            .filter(|&&ui| ui.abs() <= 5.0 * PSF_SIGMA_PX)
            .map(|&ui| (-0.5 * (ui / PSF_SIGMA_PX).powi(2)).exp())
            .collect();
        let kh = (kern.len() / 2) as isize;
        let mut conv = vec![0.0_f64; len];
        for i in 0..len {
            let mut acc = 0.0;
            for (ki, &kv) in kern.iter().enumerate() {
                let j = i as isize + ki as isize - kh;
                if j >= 0 && (j as usize) < len {
                    acc += raw[j as usize] * kv;
                }
            }
            conv[i] = acc;
        }
        conv
    };

    let bound = (half as f64) + 0.5;
    let total: f64 = prof.iter().sum();
    let inside: f64 = prof
        .iter()
        .zip(&u)
        .filter(|&(_, &ui)| ui.abs() < bound)
        .map(|(&p, _)| p)
        .sum();
    let res = inside / total;
    map.lock().unwrap().insert((n, re_q, half), res);
    res
}

pub fn aperture_correction(shape_r: f64, is_dev: bool, half: i32) -> f64 {
    let r = if shape_r.is_finite() { shape_r } else { 0.0 };
    let re_q = ((4.0 * r / PIX).round() as i32).clamp(0, 80);
    let n = if is_dev { 4 } else { 1 };
    apcor() * box_fraction(1, 0, APCOR_HALF) / box_fraction(n, re_q, half)
}

#[derive(Clone, Debug)]
pub struct Peak {
    pub i: usize,
    pub lam: f64,
    pub snr: f64,
    pub a: f64,
    pub a_err: f64,
    pub cont: f64,
    pub err_scale: f64,
}

/// Detect emission-line peaks above `SNR_MIN` (`lines.find_lines`).
pub fn find_lines(grid: &[f64], f: &[f64], e: &[f64], sigma: f64) -> (Vec<Peak>, Option<Vec<f64>>) {
    let n = f.len();
    let cont = rolling_median(f, CONT_NM, 20);
    let mut r = vec![f64::NAN; n];
    let mut z = Vec::with_capacity(n);
    for i in 0..n {
        let ri = f[i] - cont[i];
        r[i] = ri;
        if ri.is_finite() && e[i].is_finite() && e[i] > 0.0 {
            z.push(ri / e[i]);
        }
    }
    if z.len() < 100 {
        return (Vec::new(), None);
    }
    let z_med = median_in_place(&mut z);
    for v in &mut z {
        *v = (*v - z_med).abs();
    }
    let scale = (1.4826 * median_in_place(&mut z)).max(1.0);
    let e_scaled: Vec<f64> = e.iter().map(|&ei| ei * scale).collect();
    let (a, ae, snr) = matched_filter(&r, &e_scaled, sigma);

    let sep = (2.0 * sigma).round().max(2.0) as usize;
    let miss: Vec<usize> = (0..n)
        .filter(|&i| !f[i].is_finite() && grid[i] >= EDGE_LO - 10.0 && grid[i] <= EDGE_HI + 10.0)
        .collect();
    let gap: Vec<f64> = if miss.is_empty() {
        vec![f64::INFINITY; n]
    } else {
        (0..n)
            .map(|i| {
                let pos = miss.partition_point(|&m| m < i);
                let mut g = f64::INFINITY;
                if pos < miss.len() {
                    g = g.min((miss[pos] as f64 - i as f64).abs());
                }
                if pos > 0 {
                    g = g.min((i as f64 - miss[pos - 1] as f64).abs());
                }
                g
            })
            .collect()
    };

    // Centered rolling sum of finite r over CONT_NM
    let half_l = CONT_NM / 2;
    let half_r = CONT_NM - 1 - half_l;
    let mut prefix = vec![0_usize; n + 1];
    for i in 0..n {
        prefix[i + 1] = prefix[i] + usize::from(r[i].is_finite());
    }

    let mut peaks = Vec::new();
    let dgrid = grid[1] - grid[0];
    for i in 0..n {
        let si = if snr[i].is_finite() {
            snr[i]
        } else {
            f64::NEG_INFINITY
        };
        if si <= SNR_MIN {
            continue;
        }
        if !(EDGE_LO <= grid[i] && grid[i] <= EDGE_HI) {
            continue;
        }
        let lo = i.saturating_sub(sep);
        let hi = (i + sep + 1).min(n);
        let mut local_max = f64::NEG_INFINITY;
        for &sv in &snr[lo..hi] {
            let v = if sv.is_finite() {
                sv
            } else {
                f64::NEG_INFINITY
            };
            if v > local_max {
                local_max = v;
            }
        }
        if si < local_max {
            continue;
        }
        let nvalid = prefix[(i + half_r + 1).min(n)] - prefix[i.saturating_sub(half_l)];
        if gap[i] < 2.0 * sigma + 4.0 || nvalid < 40 {
            continue;
        }
        let mut d = 0.0;
        if i > 0 && i + 1 < n && snr[i - 1].is_finite() && snr[i + 1].is_finite() {
            let den = snr[i - 1] - 2.0 * si + snr[i + 1];
            if den < 0.0 {
                d = 0.5 * (snr[i - 1] - snr[i + 1]) / den;
            }
        }
        peaks.push(Peak {
            i,
            lam: grid[i] + d * dgrid,
            snr: si,
            a: a[i],
            a_err: ae[i],
            cont: cont[i],
            err_scale: scale,
        });
    }

    (peaks, Some(snr))
}

#[derive(Clone, Debug)]
pub struct RedshiftResult {
    pub z_by_primary: [f64; 6],
    pub best_line: &'static str,
    pub z_best: f64,
    pub n_match: usize,
    pub z_conf: &'static str,
}

pub fn redshifts(
    lams: &[f64],
    snrs: &[f64],
    sigma: f64,
    z_phot: f64,
    z_lo: f64,
    z_hi: f64,
) -> RedshiftResult {
    let mut order: Vec<usize> = (0..lams.len()).collect();
    order.sort_by(|&a, &b| snrs[b].total_cmp(&snrs[a]));
    let l1 = lams[order[0]];
    let others: Vec<f64> = order[1..].iter().map(|&i| lams[i]).collect();
    let tol = 4.0_f64.max(2.0 * sigma);

    let mut z_by_primary = [f64::NAN; 6];
    type BestHypothesis = ((bool, bool, usize, f64), &'static str, f64, usize, bool);
    let mut best: Option<BestHypothesis> = None;

    for (pi, &h) in PRIMARY.iter().enumerate() {
        let rest_h = LINES.iter().find(|&&(name, _)| name == h).unwrap().1;
        let z = l1 / rest_h - 1.0;
        if z < 0.0 {
            continue;
        }
        z_by_primary[pi] = z;
        let mut n_match = 0_usize;
        for &o in &others {
            if LINES
                .iter()
                .any(|&(k, v)| k != h && (v * (1.0 + z) - o).abs() < tol)
            {
                n_match += 1;
            }
        }
        let (ok, dz) = if z_phot.is_finite() {
            let lo = z_lo.min(z_phot) - PHOTZ_TOL * (1.0 + z_phot);
            let mut hi = z_hi.max(z_phot) + PHOTZ_TOL * (1.0 + z_phot);
            if z_phot > 1.2 {
                hi = f64::INFINITY;
            }
            (lo <= z && z <= hi, (z - z_phot).abs() / (1.0 + z_phot))
        } else {
            (false, f64::INFINITY)
        };
        let key = (n_match > 0, ok, n_match, -dz);
        let better = match best {
            None => true,
            Some((bk, _, _, _, _)) => {
                (key.0, key.1, key.2) > (bk.0, bk.1, bk.2)
                    || ((key.0, key.1, key.2) == (bk.0, bk.1, bk.2) && key.3 > bk.3)
            }
        };
        if better {
            best = Some((key, h, z, n_match, ok));
        }
    }

    let (_, best_line, z_best, n_match, ok) =
        best.unwrap_or(((false, false, 0, f64::NEG_INFINITY), "", f64::NAN, 0, false));
    let z_conf = if n_match > 0 {
        "multi"
    } else if ok {
        "photz"
    } else {
        "none"
    };

    RedshiftResult {
        z_by_primary,
        best_line,
        z_best,
        n_match,
        z_conf,
    }
}

#[derive(Clone, Debug)]
pub struct LineCandidateOut {
    pub src_idx: usize,
    pub lam: f64,
    pub snr: f64,
    pub flux: f64,
    pub flux_err: f64,
    pub sigma_fit: f64,
    pub cont: f64,
    pub ew_obs: f64,
    pub zeroth: bool,
    pub overlap: f64,
    pub nexp: u8,
    pub err_scale: f64,
}

#[derive(Clone, Debug)]
pub struct ObjectSummaryOut {
    pub sigma_nm: f64,
    pub lam_min: f64,
    pub lam_max: f64,
    pub cover_nm: usize,
    pub nexp_med: f64,
    pub n_lines: usize,
    pub apcor: f64,
    pub has_peaks: bool,
    pub z_by_primary: [f64; 6],
    pub best_line: &'static str,
    pub z_best: f64,
    pub n_match: usize,
    pub z_conf: &'static str,
    pub l1_lam: f64,
    pub l1_snr: f64,
    pub l1_flux: f64,
    pub l1_flux_err: f64,
    pub l1_sigma: f64,
    pub has_ha_split: bool,
    pub ha_flux: f64,
    pub ha_flux_err: f64,
    pub nii_flux: f64,
    pub nii_flux_err: f64,
}

/// Parallel emission-line search & complex fitting over all spectra in a field.
#[allow(clippy::too_many_arguments)]
pub fn find_all_spectra(
    grid: &[f64],
    flux: &[f32],    // n_src x n_grid
    err: &[f32],     // n_src x n_grid
    nexp: &[u8],     // n_src x n_grid
    zeroth: &[u8],   // n_src x n_grid
    overlap: &[f32], // n_src x n_grid
    half: &[u8],     // n_src
    shape_r: &[f64], // n_src
    is_dev: &[bool], // n_src
    z_phot: &[f64],  // n_src
    z_lo: &[f64],    // n_src
    z_hi: &[f64],    // n_src
    sign: f64,
) -> (Vec<LineCandidateOut>, Vec<ObjectSummaryOut>) {
    let n_src = half.len();
    let ng = grid.len();

    let per_src: Vec<(Vec<LineCandidateOut>, ObjectSummaryOut)> = (0..n_src)
        .into_par_iter()
        .map(|i| {
            let off = i * ng;
            let f: Vec<f64> = flux[off..off + ng]
                .iter()
                .map(|&v| sign * (v as f64))
                .collect();
            let e: Vec<f64> = err[off..off + ng].iter().map(|&v| v as f64).collect();
            let nx_row = &nexp[off..off + ng];
            let z_row = &zeroth[off..off + ng];
            let ov_row = &overlap[off..off + ng];

            let sigma = line_sigma(shape_r[i]);
            let mut lam_min = f64::INFINITY;
            let mut lam_max = f64::NEG_INFINITY;
            let mut cover_nm = 0_usize;
            let mut nexp_cov = Vec::with_capacity(ng);
            for j in 0..ng {
                if f[j].is_finite() {
                    cover_nm += 1;
                    if grid[j] < lam_min {
                        lam_min = grid[j];
                    }
                    if grid[j] > lam_max {
                        lam_max = grid[j];
                    }
                    nexp_cov.push(nx_row[j] as f64);
                }
            }
            if cover_nm == 0 {
                lam_min = f64::NAN;
                lam_max = f64::NAN;
            }
            let nexp_med = if cover_nm > 0 {
                median_in_place(&mut nexp_cov)
            } else {
                0.0
            };

            let (peaks, _) = find_lines(grid, &f, &e, sigma);
            let ap = aperture_correction(shape_r[i], is_dev[i], half[i] as i32);
            let to_cgs = FLUX_CGS * ap;
            let sigma_max = SIGMA_MAX.max(2.0 * sigma);

            let mut mine = Vec::with_capacity(peaks.len());
            for p in &peaks {
                let j = p.i;
                let w_lo = j.saturating_sub((2.0 * sigma) as usize + 1);
                let w_hi = (j + (2.0 * sigma) as usize + 2).min(ng);
                let e_s: Vec<f64> = e.iter().map(|&v| v * p.err_scale).collect();
                let fit = fit_line(grid, &f, &e_s, p.lam, &SINGLE_COMP, sigma_max);
                let (a, a_err, cont, sig_fit) = if let Some(ref fl) = fit {
                    let (av, ae) = marginal(fl, &[1.0]);
                    let (cv, _) = marginal(fl, &[0.0, 1.0]);
                    (av, ae, cv, fit_width(fl))
                } else {
                    (f64::NAN, f64::NAN, f64::NAN, f64::NAN)
                };
                let z_hit = z_row[w_lo..w_hi].iter().any(|&v| v != 0);
                let ov_max = ov_row[w_lo..w_hi]
                    .iter()
                    .copied()
                    .fold(f32::NEG_INFINITY, f32::max) as f64;
                mine.push(LineCandidateOut {
                    src_idx: i,
                    lam: p.lam,
                    snr: p.snr,
                    flux: a * to_cgs,
                    flux_err: a_err * to_cgs,
                    sigma_fit: sig_fit,
                    cont,
                    ew_obs: if cont > 0.0 { a / cont } else { f64::NAN },
                    zeroth: z_hit,
                    overlap: ov_max,
                    nexp: nx_row[j],
                    err_scale: p.err_scale,
                });
            }

            let mut obj = ObjectSummaryOut {
                sigma_nm: sigma,
                lam_min,
                lam_max,
                cover_nm,
                nexp_med,
                n_lines: peaks.len(),
                apcor: ap,
                has_peaks: !peaks.is_empty(),
                z_by_primary: [f64::NAN; 6],
                best_line: "",
                z_best: f64::NAN,
                n_match: 0,
                z_conf: "",
                l1_lam: f64::NAN,
                l1_snr: f64::NAN,
                l1_flux: f64::NAN,
                l1_flux_err: f64::NAN,
                l1_sigma: f64::NAN,
                has_ha_split: false,
                ha_flux: f64::NAN,
                ha_flux_err: f64::NAN,
                nii_flux: f64::NAN,
                nii_flux_err: f64::NAN,
            };

            if !peaks.is_empty() {
                let p_lams: Vec<f64> = peaks.iter().map(|p| p.lam).collect();
                let p_snrs: Vec<f64> = peaks.iter().map(|p| p.snr).collect();
                let zr = redshifts(&p_lams, &p_snrs, sigma, z_phot[i], z_lo[i], z_hi[i]);
                obj.z_by_primary = zr.z_by_primary;
                obj.best_line = zr.best_line;
                obj.z_best = zr.z_best;
                obj.n_match = zr.n_match;
                obj.z_conf = zr.z_conf;

                let mut k_top = 0_usize;
                for k in 1..peaks.len() {
                    if peaks[k].snr > peaks[k_top].snr {
                        k_top = k;
                    }
                }
                let top = &peaks[k_top];
                obj.l1_lam = top.lam;
                obj.l1_snr = top.snr;
                obj.l1_flux = mine[k_top].flux;
                obj.l1_flux_err = mine[k_top].flux_err;
                obj.l1_sigma = mine[k_top].sigma_fit;

                if zr.best_line == "Ha" || zr.best_line == "OIII" {
                    let comps: &[CompSpec] = if zr.best_line == "Ha" {
                        &HA_COMPLEX
                    } else {
                        &OIII_COMPLEX
                    };
                    let e_s: Vec<f64> = e.iter().map(|&v| v * top.err_scale).collect();
                    if let Some(cfit) = fit_line(grid, &f, &e_s, top.lam, comps, sigma_max) {
                        obj.l1_sigma = fit_width(&cfit);
                        if zr.best_line == "Ha" {
                            let nii = 1.0 + 1.0 / NII_RATIO;
                            let (l1v, l1e) = marginal(&cfit, &[1.0, nii]);
                            let (hav, hae) = marginal(&cfit, &[1.0]);
                            let (nv, ne) = marginal(&cfit, &[0.0, nii]);
                            obj.l1_flux = l1v * to_cgs;
                            obj.l1_flux_err = l1e * to_cgs;
                            obj.has_ha_split = true;
                            obj.ha_flux = hav * to_cgs;
                            obj.ha_flux_err = hae * to_cgs;
                            obj.nii_flux = nv * to_cgs;
                            obj.nii_flux_err = ne * to_cgs;
                        } else {
                            let (l1v, l1e) = marginal(&cfit, &[1.0]);
                            obj.l1_flux = l1v * to_cgs;
                            obj.l1_flux_err = l1e * to_cgs;
                        }
                    }
                }
            }

            (mine, obj)
        })
        .collect();

    let mut all_lines = Vec::new();
    let mut all_objs = Vec::with_capacity(n_src);
    for (mut l, o) in per_src {
        all_lines.append(&mut l);
        all_objs.push(o);
    }
    (all_lines, all_objs)
}
