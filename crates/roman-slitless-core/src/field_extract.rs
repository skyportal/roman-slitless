//! Streaming, parallel whole-field grism contamination modeling and box extraction.
//!
//! Avoids materializing 2D profile/index arrays per source (cutting memory 5-10x in crowded
//! fields) and computes `d - M + own` read-only during extraction so all sources run in parallel.

use rayon::prelude::*;

use crate::stats::{interp1d_clamped, median_in_place, nan_median, rolling_median};

pub const PHOT_CAP: f64 = 4.0;
pub const CROWDED_OVERLAP: f64 = 30.0;
pub const CROWDED_PHOT_CAP: f64 = 1.0;
pub const CROWDED_CONTAM_SIGMA: f64 = 10.0;
pub const CROWDED_NPASS: usize = 5;
pub const BRIGHT_T: f64 = 0.04;
pub const SIDE_TOL: f64 = 0.02;
pub const OWN_WING: f64 = 0.05;
pub const SIDE_SIGMA: f64 = 5.0;
pub const CONTAM_SIGMA: f64 = 2.0;
pub const MIN_PROFILE: f64 = 0.75;
pub const NPASS: usize = 3;
pub const SMOOTH_ROWS: usize = 41;
pub const SIDE_LO: i32 = 3;
pub const SIDE_HI: i32 = 11;
pub const ZEROTH_PAD_X: i32 = 2;
pub const ZEROTH_PAD_Y: i32 = 8;

const INV_SQRT2: f64 = std::f64::consts::FRAC_1_SQRT_2;

/// Pixel-integrated core + wing cross-dispersion profile (unit total) at offset `u` from trace.
#[inline]
pub fn profile_at(sigma: f64, u: f64) -> f64 {
    let s1 = sigma * std::f64::consts::SQRT_2;
    let s2 = sigma.hypot(4.0) * std::f64::consts::SQRT_2;
    let g1 = 0.5 * (libm::erf((u + 0.5) / s1) - libm::erf((u - 0.5) / s1));
    let g2 = 0.5 * (libm::erf((u + 0.5) / s2) - libm::erf((u - 0.5) / s2));
    0.88 * g1 + 0.12 * g2
}

#[inline]
fn fast_erf(x: f64) -> f64 {
    if x >= 6.0 {
        1.0
    } else if x <= -6.0 {
        -1.0
    } else {
        libm::erf(x)
    }
}

/// Evaluate `profile_at_inv` for contiguous offsets `u0, u0 + 1, ..., u0 + n - 1` into `out`,
/// reusing adjacent bin edges (2x fewer erf evaluations, exact to f64 precision).
#[inline]
fn eval_profile_contiguous(inv_s1: f64, inv_s2: f64, u0: f64, n: usize, out: &mut [f64]) {
    let mut e1_prev = fast_erf((u0 - 0.5) * inv_s1);
    let mut e2_prev = fast_erf((u0 - 0.5) * inv_s2);
    for k in 0..n {
        let right = u0 + (k as f64) + 0.5;
        let e1_next = fast_erf(right * inv_s1);
        let e2_next = fast_erf(right * inv_s2);
        out[k] = 0.44 * (e1_next - e1_prev) + 0.06 * (e2_next - e2_prev);
        e1_prev = e1_next;
        e2_prev = e2_next;
    }
}

/// Compact representation of a single source's first-order trace (~4 KB instead of ~1 MB).
#[derive(Clone, Debug)]
pub struct CompactSource {
    pub row0: i32,
    pub xr: Vec<f64>,
    pub half: i32,
    pub sigma: f64,
    pub box_frac: Vec<f64>,
}

impl CompactSource {
    pub fn new(row0: i32, xr: Vec<f64>, half: i32, sigma: f64) -> Self {
        let inv_s1 = INV_SQRT2 / sigma;
        let inv_s2 = INV_SQRT2 / sigma.hypot(4.0);
        let h_f = half as f64;
        // Integral of profile over [-half - 0.5, +half + 0.5] telescopes directly to the two outer edges!
        let box_frac: Vec<f64> = xr
            .iter()
            .map(|&x| {
                let d = (x.round() as i32) as f64 - x;
                let lo = d - h_f - 0.5;
                let hi = d + h_f + 0.5;
                0.44 * (fast_erf(hi * inv_s1) - fast_erf(lo * inv_s1))
                    + 0.06 * (fast_erf(hi * inv_s2) - fast_erf(lo * inv_s2))
            })
            .collect();
        Self {
            row0,
            xr,
            half,
            sigma,
            box_frac,
        }
    }

    #[inline]
    pub fn model_half(&self) -> i32 {
        (3.0 * self.sigma.hypot(4.0)).ceil() as i32
    }

    #[inline]
    pub fn row_inb(&self, r_idx: usize, nx: usize) -> bool {
        let xc = self.xr[r_idx].round() as i32;
        let span = self.half + SIDE_HI;
        xc - span >= 0 && xc + span < nx as i32
    }
}

/// Paint (`sign = 1.0`) or erase (`sign = -1.0`) one source's model `s_counts` into `img` (ny x nx).
pub fn paint_f32(
    img: &mut [f32],
    ny: usize,
    nx: usize,
    src: &CompactSource,
    s_counts: &[f64],
    sign: f64,
) {
    let h = src.model_half();
    let inv_s1 = INV_SQRT2 / src.sigma;
    let inv_s2 = INV_SQRT2 / src.sigma.hypot(4.0);
    let nx_i = nx as i32;
    let ny_i = ny as i32;
    let mut pbuf = vec![0.0_f64; (2 * h + 1) as usize];
    for (k, &x) in src.xr.iter().enumerate() {
        let r = src.row0 + k as i32;
        if r < 0 || r >= ny_i {
            continue;
        }
        let sc = sign * s_counts[k];
        if sc == 0.0 || !sc.is_finite() {
            continue;
        }
        let xc = x.round() as i32;
        let c0 = (xc - h).max(0);
        let c1 = (xc + h).min(nx_i - 1);
        if c0 > c1 {
            continue;
        }
        let n = (c1 - c0 + 1) as usize;
        eval_profile_contiguous(inv_s1, inv_s2, (c0 as f64) - x, n, &mut pbuf[..n]);
        let row_off = (r as usize) * nx + (c0 as usize);
        for i in 0..n {
            img[row_off + i] += (sc * pbuf[i]) as f32;
        }
    }
}

pub fn paint_f64(
    img: &mut [f64],
    ny: usize,
    nx: usize,
    src: &CompactSource,
    s_counts: &[f64],
    sign: f64,
) {
    let h = src.model_half();
    let inv_s1 = INV_SQRT2 / src.sigma;
    let inv_s2 = INV_SQRT2 / src.sigma.hypot(4.0);
    let nx_i = nx as i32;
    let ny_i = ny as i32;
    let mut pbuf = vec![0.0_f64; (2 * h + 1) as usize];
    for (k, &x) in src.xr.iter().enumerate() {
        let r = src.row0 + k as i32;
        if r < 0 || r >= ny_i {
            continue;
        }
        let sc = sign * s_counts[k];
        if sc == 0.0 {
            continue;
        }
        let xc = x.round() as i32;
        let c0 = (xc - h).max(0);
        let c1 = (xc + h).min(nx_i - 1);
        if c0 > c1 {
            continue;
        }
        let n = (c1 - c0 + 1) as usize;
        eval_profile_contiguous(inv_s1, inv_s2, (c0 as f64) - x, n, &mut pbuf[..n]);
        let row_off = (r as usize) * nx + (c0 as usize);
        for i in 0..n {
            img[row_off + i] += sc * pbuf[i];
        }
    }
}

/// Running median of `c / box_frac` over `SMOOTH_ROWS` (min_periods=8), gaps linearly filled, >= 0.
pub fn smooth_counts(c: &[f64], box_frac: &[f64]) -> Vec<f64> {
    let n = c.len();
    let ratio: Vec<f64> = c.iter().zip(box_frac).map(|(&ci, &bf)| ci / bf).collect();
    let rolled = rolling_median(&ratio, SMOOTH_ROWS, 8);
    let mut ok_x = Vec::new();
    let mut ok_y = Vec::new();
    for (i, &v) in rolled.iter().enumerate() {
        if v.is_finite() {
            ok_x.push(i as f64);
            ok_y.push(v);
        }
    }
    if ok_x.len() < 2 {
        return vec![0.0; n];
    }
    (0..n)
        .map(|i| interp1d_clamped(i as f64, &ok_x, &ok_y).max(0.0))
        .collect()
}

pub fn model_counts(c: &[f64], box_frac: &[f64], phot: &[f64], cap: f64) -> Vec<f64> {
    let n = c.len();
    if n == 0 {
        return Vec::new();
    }
    let fin = c.iter().filter(|v| v.is_finite()).count();
    if (fin as f64) / (n as f64) < 0.3 {
        return phot.to_vec();
    }
    let sm = smooth_counts(c, box_frac);
    sm.into_iter()
        .zip(phot)
        .map(|(s, &p)| s.min(cap * p + 1e-3))
        .collect()
}

/// Box extraction of one source.
/// If `subtract_model` is true, `img` is the raw frame `d` and this computes `d - M + S*p` on the fly
/// (read-only on `img` and `model`), enabling full `rayon` parallelism across all sources.
/// If `subtract_model` is false, `img` is already `R` (matching standalone Python `box_extract(R, ...)`).
#[allow(clippy::too_many_arguments)]
pub fn box_extract_one(
    img: &[f32],
    e2: &[f32],
    ny: usize,
    nx: usize,
    src: &CompactSource,
    model: Option<&[f32]>,
    s_own: Option<&[f64]>,
    bright: Option<&[f32]>,
    contam_sigma: f64,
    net_bright: bool,
    subtract_model: bool,
) -> (Vec<f64>, Vec<f64>) {
    let n = src.xr.len();
    let mut c_out = vec![f64::NAN; n];
    let mut v_out = vec![f64::NAN; n];
    let ny_i = ny as i32;

    let inv_s1 = INV_SQRT2 / src.sigma;
    let inv_s2 = INV_SQRT2 / src.sigma.hypot(4.0);

    // Collect in-bounds row indices
    let inb_rows: Vec<usize> = (0..n)
        .filter(|&k| {
            let r = src.row0 + k as i32;
            r >= 0 && r < ny_i && src.row_inb(k, nx)
        })
        .collect();
    if inb_rows.is_empty() {
        return (c_out, v_out);
    }

    let m = inb_rows.len();
    let mut diff_lr = vec![f64::NAN; m];
    let mut se_arr = vec![f64::NAN; m];
    let mut ngood_arr = vec![0_usize; m];
    let mut nside_arr = vec![0_usize; m];
    let mut pg_arr = vec![0.0_f64; m];
    let mut cc_arr = vec![f64::NAN; m];
    let mut vv_arr = vec![f64::NAN; m];

    let n_side_half = (SIDE_HI - SIDE_LO + 1) as usize; // 9
    let mut sd_all = Vec::with_capacity(2 * n_side_half);
    let mut sd_left = Vec::with_capacity(n_side_half);
    let mut sd_right = Vec::with_capacity(n_side_half);
    let mut eside_vals = Vec::with_capacity(2 * n_side_half);
    let n_box = (2 * src.half + 1) as usize;
    let mut pbox_buf = vec![0.0_f64; n_box];
    let mut pside_buf = vec![0.0_f64; n_side_half];

    for (idx, &k) in inb_rows.iter().enumerate() {
        let r = (src.row0 + k as i32) as usize;
        let row_off = r * nx;
        let xr = src.xr[k];
        let xc = xr.round() as i32;
        let s_row = s_own.map_or(0.0, |s| s[k]);

        // Precompute box profile values (telescoping erf) and max_pbox for bright threshold
        eval_profile_contiguous(
            inv_s1,
            inv_s2,
            ((xc - src.half) as f64) - xr,
            n_box,
            &mut pbox_buf,
        );
        let mut max_pbox = 0.0_f64;
        for &p in &pbox_buf {
            if p > max_pbox {
                max_pbox = p;
            }
        }
        let bright_thresh = BRIGHT_T.max(OWN_WING * s_row * max_pbox);

        // Box pixels
        let mut sum_box = 0.0_f64;
        let mut sum_ebox = 0.0_f64;
        let mut sum_pg = 0.0_f64;
        let mut ngood = 0_usize;

        for (bi, dx) in (-src.half..=src.half).enumerate() {
            let col = (xc + dx) as usize;
            let p = pbox_buf[bi];
            let raw_img = img[row_off + col] as f64;
            let eb = e2[row_off + col] as f64;

            let mut val = if subtract_model {
                if let Some(m_arr) = model {
                    raw_img - m_arr[row_off + col] as f64 + s_row * p
                } else {
                    raw_img
                }
            } else {
                raw_img
            };

            if let Some(m_arr) = model {
                let ob = m_arr[row_off + col] as f64 - s_row * p;
                if ob > contam_sigma * eb.sqrt() {
                    val = f64::NAN;
                } else if let Some(b_arr) = bright {
                    let mut bb = b_arr[row_off + col] as f64;
                    if net_bright {
                        bb -= ob;
                    }
                    if bb > bright_thresh && s_row * p < 0.5 * bb {
                        val = f64::NAN;
                    }
                }
            }

            if val.is_finite() {
                ngood += 1;
                sum_box += val;
                sum_ebox += eb;
                sum_pg += p;
            }
        }

        // Side pixels: left = [-half - SIDE_HI ..= -half - SIDE_LO], right = [half + SIDE_LO ..= half + SIDE_HI]
        sd_all.clear();
        sd_left.clear();
        sd_right.clear();
        eside_vals.clear();

        for side_idx in 0..2 {
            let (d0, d1) = if side_idx == 0 {
                (-src.half - SIDE_HI, -src.half - SIDE_LO)
            } else {
                (src.half + SIDE_LO, src.half + SIDE_HI)
            };
            if model.is_some() {
                eval_profile_contiguous(
                    inv_s1,
                    inv_s2,
                    ((xc + d0) as f64) - xr,
                    n_side_half,
                    &mut pside_buf,
                );
            }
            for (si, dx) in (d0..=d1).enumerate() {
                let col = (xc + dx) as usize;
                let p = if model.is_some() { pside_buf[si] } else { 0.0 };
                let raw_img = img[row_off + col] as f64;
                let es = e2[row_off + col] as f64;
                if es.is_finite() {
                    eside_vals.push(es);
                }

                let mut val = if subtract_model {
                    if let Some(m_arr) = model {
                        raw_img - m_arr[row_off + col] as f64 + s_row * p
                    } else {
                        raw_img
                    }
                } else {
                    raw_img
                };

                if let Some(m_arr) = model {
                    let os = m_arr[row_off + col] as f64 - s_row * p;
                    if os > contam_sigma * es.sqrt() {
                        val = f64::NAN;
                    } else {
                        val -= s_row * p;
                        if let Some(b_arr) = bright {
                            let mut bs = b_arr[row_off + col] as f64;
                            if net_bright {
                                bs -= os;
                            }
                            if bs > bright_thresh && s_row * p < 0.5 * bs {
                                val = f64::NAN;
                            }
                        }
                    }
                }

                if val.is_finite() {
                    sd_all.push(val);
                    if side_idx == 0 {
                        sd_left.push(val);
                    } else {
                        sd_right.push(val);
                    }
                }
            }
        }

        let nside = sd_all.len();
        let nl = sd_left.len();
        let nr = sd_right.len();
        let bg = median_in_place(&mut sd_all);
        let left_med = median_in_place(&mut sd_left);
        let right_med = median_in_place(&mut sd_right);
        let e_side = median_in_place(&mut eside_vals);

        let se =
            1.25 * e_side.sqrt() * (1.0 / (nl.max(1) as f64) + 1.0 / (nr.max(1) as f64)).sqrt();
        let pg = sum_pg / src.box_frac[k];
        let ng_f = ngood as f64;
        let cc = (sum_box - ng_f * bg) / pg;
        let vv = (sum_ebox + ng_f * ng_f * 1.57 * e_side / (nside.max(1) as f64)) / (pg * pg);

        diff_lr[idx] = left_med - right_med;
        se_arr[idx] = se;
        ngood_arr[idx] = ngood;
        nside_arr[idx] = nside;
        pg_arr[idx] = pg;
        cc_arr[idx] = cc;
        vv_arr[idx] = vv;
    }

    let lr = rolling_median(&diff_lr, 15, 5);
    let side_factor = SIDE_SIGMA / (15.0_f64 / 1.57).sqrt();

    for (idx, &k) in inb_rows.iter().enumerate() {
        let mut side_ok = !(lr[idx].abs() > side_factor * se_arr[idx]);
        if let Some(s_arr) = s_own {
            if (lr[idx].abs() * (ngood_arr[idx] as f64)) < SIDE_TOL * s_arr[k] * src.box_frac[k] {
                side_ok = true;
            }
        }
        if pg_arr[idx] >= MIN_PROFILE && nside_arr[idx] >= 6 && side_ok {
            c_out[k] = cc_arr[idx];
            v_out[k] = vv_arr[idx];
        }
    }

    (c_out, v_out)
}

/// Box sum of `img` for one source (NaN where out-of-bounds).
pub fn box_sum_f32(img: &[f32], ny: usize, nx: usize, src: &CompactSource) -> Vec<f64> {
    let n = src.xr.len();
    let ny_i = ny as i32;
    let mut out = vec![f64::NAN; n];
    for (k, &xr) in src.xr.iter().enumerate() {
        let r = src.row0 + k as i32;
        if r < 0 || r >= ny_i || !src.row_inb(k, nx) {
            continue;
        }
        let row_off = (r as usize) * nx;
        let xc = xr.round() as i32;
        let mut s = 0.0_f64;
        for dx in -src.half..=src.half {
            s += img[row_off + (xc + dx) as usize] as f64;
        }
        out[k] = s;
    }
    out
}

/// Box sum of `img` for one source (NaN where out-of-bounds).
pub fn box_sum_f64(img: &[f64], ny: usize, nx: usize, src: &CompactSource) -> Vec<f64> {
    let n = src.xr.len();
    let ny_i = ny as i32;
    let mut out = vec![f64::NAN; n];
    for (k, &xr) in src.xr.iter().enumerate() {
        let r = src.row0 + k as i32;
        if r < 0 || r >= ny_i || !src.row_inb(k, nx) {
            continue;
        }
        let row_off = (r as usize) * nx;
        let xc = xr.round() as i32;
        let mut s = 0.0_f64;
        for dx in -src.half..=src.half {
            s += img[row_off + (xc + dx) as usize];
        }
        out[k] = s;
    }
    out
}

/// Crowding metric on float64 model array.
pub fn crowding_f64(
    model: &[f64],
    ny: usize,
    nx: usize,
    srcs: &[CompactSource],
    s_list: &[Vec<f64>],
) -> f64 {
    let per_src: Vec<f64> = srcs
        .par_iter()
        .zip(s_list.par_iter())
        .map(|(src, s_counts)| {
            let bs = box_sum_f64(model, ny, nx, src);
            let mut ratios: Vec<f64> = bs
                .iter()
                .enumerate()
                .filter_map(|(k, &b)| {
                    let own = s_counts[k] * src.box_frac[k];
                    let v = (b - own) / own.max(1e-3);
                    if v.is_finite() {
                        Some(v)
                    } else {
                        None
                    }
                })
                .collect();
            median_in_place(&mut ratios)
        })
        .collect();
    let m = nan_median(&per_src);
    if m.is_finite() {
        m
    } else {
        0.0
    }
}

/// Crowding metric: median over sources of median((box_sum(M) - own) / max(own, 1e-3)).
pub fn crowding_f32(
    model: &[f32],
    ny: usize,
    nx: usize,
    srcs: &[CompactSource],
    s_list: &[Vec<f64>],
) -> f64 {
    let per_src: Vec<f64> = srcs
        .par_iter()
        .zip(s_list.par_iter())
        .map(|(src, s_counts)| {
            let bs = box_sum_f32(model, ny, nx, src);
            let mut ratios: Vec<f64> = bs
                .iter()
                .enumerate()
                .filter_map(|(k, &b)| {
                    let own = s_counts[k] * src.box_frac[k];
                    let v = (b - own) / own.max(1e-3);
                    if v.is_finite() {
                        Some(v)
                    } else {
                        None
                    }
                })
                .collect();
            median_in_place(&mut ratios)
        })
        .collect();
    let m = nan_median(&per_src);
    if m.is_finite() {
        m
    } else {
        0.0
    }
}

/// Coarse 64x64 sky subtraction + 31-row vertical median filter (`mode="reflect"`).
pub fn smoothed_excess(d: &[f32], ny: usize, nx: usize) -> Vec<f32> {
    let blk = 64_usize;
    let by = ny / blk;
    let bx = nx / blk;
    let mut sky = vec![f64::NAN; by * bx];
    let mut vals = Vec::with_capacity(blk * blk);
    for iy in 0..by {
        for ix in 0..bx {
            vals.clear();
            for dy in 0..blk {
                let row_off = (iy * blk + dy) * nx + ix * blk;
                for dx in 0..blk {
                    let v = d[row_off + dx] as f64;
                    if v.is_finite() {
                        vals.push(v);
                    }
                }
            }
            sky[iy * bx + ix] = median_in_place(&mut vals);
        }
    }
    let sky_med = nan_median(&sky);
    for v in &mut sky {
        if !v.is_finite() {
            *v = sky_med;
        }
    }

    // Bilinear zoom matching scipy.ndimage.zoom(..., order=1)
    let mut x = vec![0.0_f64; ny * nx];
    let sy_scale = if ny > 1 && by > 1 {
        ((by - 1) as f64) / ((ny - 1) as f64)
    } else {
        0.0
    };
    let sx_scale = if nx > 1 && bx > 1 {
        ((bx - 1) as f64) / ((nx - 1) as f64)
    } else {
        0.0
    };

    x.par_chunks_mut(nx).enumerate().for_each(|(r, x_row)| {
        let fy = (r as f64) * sy_scale;
        let y0 = (fy.floor() as usize).min(by.saturating_sub(1));
        let y1 = (y0 + 1).min(by.saturating_sub(1));
        let wy = fy - y0 as f64;
        let d_off = r * nx;
        for c in 0..nx {
            let fx = (c as f64) * sx_scale;
            let x0 = (fx.floor() as usize).min(bx.saturating_sub(1));
            let x1 = (x0 + 1).min(bx.saturating_sub(1));
            let wx = fx - x0 as f64;
            let s00 = sky[y0 * bx + x0];
            let s01 = sky[y0 * bx + x1];
            let s10 = sky[y1 * bx + x0];
            let s11 = sky[y1 * bx + x1];
            let sky_val =
                (1.0 - wy) * ((1.0 - wx) * s00 + wx * s01) + wy * ((1.0 - wx) * s10 + wx * s11);
            let dv = d[d_off + c] as f64;
            let diff = dv - sky_val;
            x_row[c] = if diff.is_finite() { diff } else { 0.0 };
        }
    });

    // Vertical 31-row median filter with scipy reflect mode, parallel over columns in tiles
    let mut out = vec![0.0_f32; ny * nx];
    let half = 15_isize;
    let ny_i = ny as isize;
    let reflect = |mut idx: isize| -> usize {
        if ny_i <= 1 {
            return 0;
        }
        while idx < 0 || idx >= ny_i {
            if idx < 0 {
                idx = -idx - 1;
            }
            if idx >= ny_i {
                idx = 2 * ny_i - 1 - idx;
            }
        }
        idx as usize
    };

    // Transpose-free parallel over row blocks (each output row reads 31 input rows)
    out.par_chunks_mut(nx).enumerate().for_each(|(r, out_row)| {
        let mut r_indices = [0_usize; 31];
        for (j, slot) in r_indices.iter_mut().enumerate() {
            *slot = reflect(r as isize + j as isize - half);
        }
        let mut buf = [0.0_f64; 31];
        for c in 0..nx {
            for j in 0..31 {
                buf[j] = x[r_indices[j] * nx + c];
            }
            out_row[c] = median_in_place(&mut buf) as f32;
        }
    });

    out
}

/// Mask zeroth-order streaks into boolean mask `mask` (ny x nx).
#[allow(clippy::too_many_arguments)]
pub fn mask_zeroth_all(
    mask: &mut [u8],
    ny: usize,
    nx: usize,
    zx: &[f64], // flattened (n_src, n_z)
    zy: &[f64],
    n_z: usize,
    sigma: &[f64],
    mag_z: &[f64],
    zmag_mask: f64,
) {
    let n_src = sigma.len();
    let nx_i = nx as i32;
    let ny_i = ny as i32;
    let mut pairs: Vec<(f64, f64)> = Vec::with_capacity(n_z);

    for j in 0..n_src {
        let mag = mag_z[j];
        if !mag.is_finite() || mag >= zmag_mask {
            continue;
        }
        let zx_j = &zx[j * n_z..(j + 1) * n_z];
        let zy_j = &zy[j * n_z..(j + 1) * n_z];
        if !zx_j.iter().all(|v| v.is_finite()) || !zy_j.iter().all(|v| v.is_finite()) {
            continue;
        }
        let grow = (20.0 - mag).max(0.0);
        let pad_x = ZEROTH_PAD_X + (2.0 * grow) as i32;
        let pad_y = ZEROTH_PAD_Y + (3.0 * grow) as i32;
        let zy_min = zy_j.iter().copied().fold(f64::INFINITY, f64::min);
        let zy_max = zy_j.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let y0 = ((zy_min.floor() as i32) - pad_y).max(0);
        let y1 = ((zy_max.ceil() as i32) + pad_y).min(ny_i - 1);
        if y0 > y1 {
            continue;
        }
        pairs.clear();
        for k in 0..n_z {
            pairs.push((zy_j[k], zx_j[k]));
        }
        pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
        let py: Vec<f64> = pairs.iter().map(|p| p.0).collect();
        let px: Vec<f64> = pairs.iter().map(|p| p.1).collect();
        let h = (2.5 * sigma[j]).ceil() as i32 + pad_x;
        for r in y0..=y1 {
            let xr = interp1d_clamped(r as f64, &py, &px);
            let xc = xr.round() as i32;
            let c0 = (xc - h).max(0);
            let c1 = (xc + h).min(nx_i - 1);
            let row_off = (r as usize) * nx;
            for c in c0..=c1 {
                mask[row_off + c as usize] = 1;
            }
        }
    }
}

pub struct MultiPassResult {
    pub counts: Vec<f32>,
    pub var: Vec<f32>,
    pub overlap: Vec<f32>,
    pub zeroth_flags: Vec<u8>,
    pub model: Vec<f32>,
    pub crowding: f64,
    pub crowded: bool,
}

/// Complete multi-pass contamination extraction loop for a grism frame.
/// Runs initial extraction + `NPASS - 1` (or `CROWDED_NPASS - 1` if crowded) iterative passes in parallel.
#[allow(clippy::too_many_arguments)]
pub fn multipass_extract(
    d: &[f32],
    e2: &[f32],
    bright: &[f32],
    zmask: Option<&[u8]>,
    ny: usize,
    nx: usize,
    srcs: &[CompactSource],
    s_phot: &[Vec<f64>],
    return_model: bool,
) -> MultiPassResult {
    let n_src = srcs.len();

    // Pass 0: raw box extraction in parallel
    let mut cv: Vec<(Vec<f64>, Vec<f64>)> = srcs
        .par_iter()
        .map(|s| {
            box_extract_one(
                d,
                e2,
                ny,
                nx,
                s,
                None,
                None,
                None,
                CONTAM_SIGMA,
                true,
                false,
            )
        })
        .collect();

    let mut cap = PHOT_CAP;
    let mut contam = CONTAM_SIGMA;
    let mut npass = NPASS;
    let mut net = true;
    let mut crowd_val: Option<f64> = None;
    let mut model = vec![0.0_f32; ny * nx];
    let mut s_models: Vec<Vec<f64>> = Vec::new();

    let mut pass = 0_usize;
    while pass < npass - 1 {
        s_models = (0..n_src)
            .into_par_iter()
            .map(|i| model_counts(&cv[i].0, &srcs[i].box_frac, &s_phot[i], cap))
            .collect();

        model.fill(0.0);
        for i in 0..n_src {
            paint_f32(&mut model, ny, nx, &srcs[i], &s_models[i], 1.0);
        }

        if crowd_val.is_none() {
            let cr = crowding_f32(&model, ny, nx, srcs, &s_models);
            crowd_val = Some(cr);
            if cr > CROWDED_OVERLAP {
                cap = CROWDED_PHOT_CAP;
                contam = CROWDED_CONTAM_SIGMA;
                npass = CROWDED_NPASS;
                net = false;
                continue;
            }
        }

        // Parallel read-only re-extraction using d - M + own!
        cv = (0..n_src)
            .into_par_iter()
            .map(|i| {
                box_extract_one(
                    d,
                    e2,
                    ny,
                    nx,
                    &srcs[i],
                    Some(&model),
                    Some(&s_models[i]),
                    Some(bright),
                    contam,
                    net,
                    true,
                )
            })
            .collect();
        pass += 1;
    }

    // Final concatenated outputs
    let total_rows: usize = srcs.iter().map(|s| s.xr.len()).sum();
    let mut counts_flat = Vec::with_capacity(total_rows);
    let mut var_flat = Vec::with_capacity(total_rows);
    let mut overlap_flat = Vec::with_capacity(total_rows);
    let mut zeroth_flat = Vec::with_capacity(total_rows);

    let per_src_extra: Vec<(Vec<f32>, Vec<u8>)> = (0..n_src)
        .into_par_iter()
        .map(|i| {
            let src = &srcs[i];
            let nrow = src.xr.len();
            let bs = box_sum_f32(&model, ny, nx, src);
            let mut ov = Vec::with_capacity(nrow);
            for k in 0..nrow {
                let own = s_models[i][k] * src.box_frac[k];
                ov.push(((bs[k] - own) / own.max(1e-3)) as f32);
            }
            let mut zf = vec![0_u8; nrow];
            if let Some(zm) = zmask {
                let ny_i = ny as i32;
                for k in 0..nrow {
                    let r = src.row0 + k as i32;
                    if r < 0 || r >= ny_i || !src.row_inb(k, nx) {
                        continue;
                    }
                    let row_off = (r as usize) * nx;
                    let xc = src.xr[k].round() as i32;
                    let mut hit = false;
                    for dx in -src.half..=src.half {
                        if zm[row_off + (xc + dx) as usize] != 0 {
                            hit = true;
                            break;
                        }
                    }
                    if !hit {
                        for dx in (-src.half - SIDE_HI)..=(-src.half - SIDE_LO) {
                            if zm[row_off + (xc + dx) as usize] != 0 {
                                hit = true;
                                break;
                            }
                        }
                    }
                    if !hit {
                        for dx in (src.half + SIDE_LO)..=(src.half + SIDE_HI) {
                            if zm[row_off + (xc + dx) as usize] != 0 {
                                hit = true;
                                break;
                            }
                        }
                    }
                    if hit {
                        zf[k] = 1;
                    }
                }
            }
            (ov, zf)
        })
        .collect();

    for i in 0..n_src {
        counts_flat.extend(cv[i].0.iter().map(|&v| v as f32));
        var_flat.extend(cv[i].1.iter().map(|&v| v as f32));
        overlap_flat.extend_from_slice(&per_src_extra[i].0);
        zeroth_flat.extend_from_slice(&per_src_extra[i].1);
    }

    let cr = crowd_val.unwrap_or(0.0);
    MultiPassResult {
        counts: counts_flat,
        var: var_flat,
        overlap: overlap_flat,
        zeroth_flags: zeroth_flat,
        model: if return_model { model } else { Vec::new() },
        crowding: cr,
        crowded: cr > CROWDED_OVERLAP,
    }
}
