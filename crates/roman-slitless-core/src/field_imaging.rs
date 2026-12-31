//! Roman L2 imaging catalog astrometry tie, grouping, matching, fragment pruning, and polygon tests.

use nalgebra::DMatrix;
use rayon::prelude::*;

use crate::kdtree::KdTree2D;
use crate::stats::{lstsq, median_in_place};

pub const MIN_TIE: usize = 5;
pub const MIN_AFFINE: usize = 20;

/// Gnomonic projection about `(ra0, dec0)` in arcsec.
pub fn tangent(ra: &[f64], dec: &[f64], ra0: f64, dec0: f64) -> (Vec<f64>, Vec<f64>) {
    let a0 = ra0.to_radians();
    let d0 = dec0.to_radians();
    let sd0 = d0.sin();
    let cd0 = d0.cos();
    let n = ra.len();
    let mut x = vec![0.0_f64; n];
    let mut y = vec![0.0_f64; n];
    for i in 0..n {
        let a = ra[i].to_radians();
        let d = dec[i].to_radians();
        let sd = d.sin();
        let cd = d.cos();
        let da = a - a0;
        let cda = da.cos();
        let c = sd0 * sd + cd0 * cd * cda;
        x[i] = (cd * da.sin() / c).to_degrees() * 3600.0;
        y[i] = ((cd0 * sd - sd0 * cd * cda) / c).to_degrees() * 3600.0;
    }
    (x, y)
}

/// Inverse of `tangent`: `(ra, dec)` in degrees from arcsec offsets.
pub fn untangent(x: &[f64], y: &[f64], ra0: f64, dec0: f64) -> (Vec<f64>, Vec<f64>) {
    let a0 = ra0.to_radians();
    let d0 = dec0.to_radians();
    let sd0 = d0.sin();
    let cd0 = d0.cos();
    let n = x.len();
    let mut ra = vec![0.0_f64; n];
    let mut dec = vec![0.0_f64; n];
    for i in 0..n {
        let xr = (x[i] / 3600.0).to_radians();
        let yr = (y[i] / 3600.0).to_radians();
        let rho = xr.hypot(yr);
        let c = rho.atan();
        let sc = c.sin();
        let cc = c.cos();
        let d_term = if rho > 0.0 { yr * sc * cd0 / rho } else { 0.0 };
        let d = (cc * sd0 + d_term).clamp(-1.0, 1.0).asin();
        let a = a0 + (xr * sc).atan2(rho * cd0 * cc - yr * sd0 * sc);
        ra[i] = a.to_degrees().rem_euclid(360.0);
        dec[i] = d.to_degrees();
    }
    (ra, dec)
}

/// Vectorised point-in-polygon test in tangent plane at polygon centre (`catalog.inside`).
pub fn inside_polygon(vx_deg: &[f64], vy_deg: &[f64], ra: &[f64], dec: &[f64]) -> Vec<bool> {
    let nv = vx_deg.len();
    if nv == 0 {
        return vec![false; ra.len()];
    }
    let ra0: f64 = vx_deg.iter().sum::<f64>() / (nv as f64);
    let dec0: f64 = vy_deg.iter().sum::<f64>() / (nv as f64);
    let cosd = dec0.to_radians().cos();
    let vx: Vec<f64> = vx_deg
        .iter()
        .map(|&a| ((a - ra0 + 180.0).rem_euclid(360.0) - 180.0) * cosd)
        .collect();
    let vy: Vec<f64> = vy_deg.iter().map(|&d| d - dec0).collect();

    let mut out = vec![false; ra.len()];
    for k in 0..ra.len() {
        let px = ((ra[k] - ra0 + 180.0).rem_euclid(360.0) - 180.0) * cosd;
        let py = dec[k] - dec0;
        let mut inside = false;
        for i in 0..nv {
            let j = if i == 0 { nv - 1 } else { i - 1 };
            if (vy[i] > py) != (vy[j] > py) {
                let xint = vx[i] + (py - vy[i]) * (vx[j] - vx[i]) / (vy[j] - vy[i]);
                if px < xint {
                    inside = !inside;
                }
            }
        }
        out[k] = inside;
    }
    out
}

/// Affine Gaia astrometric tie (`imaging.gaia_tie`).
/// Returns `Some(([a00, a01, a10, a11], [tx, ty], n_match, rms))`.
pub fn gaia_tie(
    x: &[f64],
    y: &[f64],
    gx: &[f64],
    gy: &[f64],
    radius: f64,
) -> Option<([f64; 4], [f64; 2], usize, f64)> {
    if x.len() < MIN_TIE || gx.len() < MIN_TIE {
        return None;
    }
    let tree = KdTree2D::build(gx, gy);
    let mut dx = Vec::new();
    let mut dy = Vec::new();
    let mut nb = Vec::new();
    for i in 0..x.len() {
        nb.clear();
        tree.query_ball_into(x[i], y[i], radius, &mut nb);
        for &j in &nb {
            dx.push(gx[j] - x[i]);
            dy.push(gy[j] - y[i]);
        }
    }
    if dx.len() < MIN_TIE {
        return None;
    }

    let b = if radius <= 10.0 { 0.25 } else { 1.0 };
    let n_half = (radius / b).ceil() as usize;
    let nbins = 2 * n_half;
    let lo = -(n_half as f64) * b;
    let span = 2.0 * (n_half as f64) * b;
    let mut hist = vec![0_usize; nbins * nbins];
    for k in 0..dx.len() {
        let fx = (dx[k] - lo) / span * (nbins as f64);
        let fy = (dy[k] - lo) / span * (nbins as f64);
        if fx >= 0.0 && fx <= nbins as f64 && fy >= 0.0 && fy <= nbins as f64 {
            let ix = (fx.floor() as usize).min(nbins - 1);
            let iy = (fy.floor() as usize).min(nbins - 1);
            hist[ix * nbins + iy] += 1;
        }
    }
    let mut best_k = 0_usize;
    for k in 1..hist.len() {
        if hist[k] > hist[best_k] {
            best_k = k;
        }
    }
    let ix_max = best_k / nbins;
    let iy_max = best_k % nbins;
    let cx = lo + (ix_max as f64 + 0.5) * b;
    let cy = lo + (iy_max as f64 + 0.5) * b;

    let mut sel_dx = Vec::new();
    let mut sel_dy = Vec::new();
    for k in 0..dx.len() {
        if (dx[k] - cx).hypot(dy[k] - cy) < 2.0 * b {
            sel_dx.push(dx[k]);
            sel_dy.push(dy[k]);
        }
    }
    if sel_dx.len() < MIN_TIE {
        return None;
    }

    let mut a = [1.0, 0.0, 0.0, 1.0]; // row-major 2x2
    let mut t = [median_in_place(&mut sel_dx), median_in_place(&mut sel_dy)];

    let mut src_x = Vec::new();
    let mut src_y = Vec::new();
    let mut dst_x = Vec::new();
    let mut dst_y = Vec::new();

    for &r in &[1.0_f64, 0.3, 0.3] {
        src_x.clear();
        src_y.clear();
        dst_x.clear();
        dst_y.clear();
        for i in 0..x.len() {
            let px = a[0] * x[i] + a[1] * y[i] + t[0];
            let py = a[2] * x[i] + a[3] * y[i] + t[1];
            if let Some((j, _)) = tree.nearest_within(px, py, r) {
                src_x.push(x[i]);
                src_y.push(y[i]);
                dst_x.push(gx[j]);
                dst_y.push(gy[j]);
            }
        }
        let nok = src_x.len();
        if nok < MIN_TIE {
            return None;
        }
        if nok >= MIN_AFFINE {
            let mut mat = DMatrix::zeros(nok, 3);
            for i in 0..nok {
                mat[(i, 0)] = src_x[i];
                mat[(i, 1)] = src_y[i];
                mat[(i, 2)] = 1.0;
            }
            let mx = lstsq(&mat, &dst_x);
            let my = lstsq(&mat, &dst_y);
            a = [mx[0], mx[1], my[0], my[1]];
            t = [mx[2], my[2]];
        } else {
            let mut ddx: Vec<f64> = (0..nok).map(|i| dst_x[i] - src_x[i]).collect();
            let mut ddy: Vec<f64> = (0..nok).map(|i| dst_y[i] - src_y[i]).collect();
            a = [1.0, 0.0, 0.0, 1.0];
            t = [median_in_place(&mut ddx), median_in_place(&mut ddy)];
        }
    }

    let nok = src_x.len();
    let rx: Vec<f64> = (0..nok)
        .map(|i| a[0] * src_x[i] + a[1] * src_y[i] + t[0] - dst_x[i])
        .collect();
    let ry: Vec<f64> = (0..nok)
        .map(|i| a[2] * src_x[i] + a[3] * src_y[i] + t[1] - dst_y[i])
        .collect();
    let mrx = median_in_place(&mut rx.clone());
    let mry = median_in_place(&mut ry.clone());
    let mut dists: Vec<f64> = (0..nok).map(|i| (rx[i] - mrx).hypot(ry[i] - mry)).collect();
    let rms = 1.4826 * median_in_place(&mut dists);
    Some((a, t, nok, rms))
}

/// Greedy highest-S/N clustering (`imaging.group`).
/// Rejects non-finite positions (matching `scipy.spatial.cKDTree`).
pub fn group_detections(
    x: &[f64],
    y: &[f64],
    snr: &[f64],
    r50: &[f64],
    link_lo: f64,
    link_hi: f64,
) -> Result<Vec<i64>, String> {
    let n = x.len();
    if y.len() != n || snr.len() != n || r50.len() != n {
        return Err("x, y, snr, and r50 must have the same length".to_string());
    }
    if !x.iter().all(|v| v.is_finite()) || !y.iter().all(|v| v.is_finite()) {
        return Err("group positions must be finite (no NaN or Inf)".to_string());
    }
    let tree = KdTree2D::build(x, y);
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| snr[b].total_cmp(&snr[a]));

    let mut label = vec![-1_i64; n];
    let mut nb = Vec::new();
    let mut k = 0_i64;

    for i in order {
        if label[i] >= 0 {
            continue;
        }
        let r = if r50[i].is_finite() {
            0.5 * r50[i]
        } else {
            0.0
        }
        .clamp(link_lo, link_hi);
        nb.clear();
        tree.query_ball_into(x[i], y[i], r, &mut nb);
        for &j in &nb {
            if label[j] < 0 {
                label[j] = k;
            }
        }
        k += 1;
    }
    Ok(label)
}

/// Mutual nearest neighbours closer than `radius` arcsec (`imaging.match`).
/// Rejects non-finite positions (matching `scipy.spatial.cKDTree`).
pub fn match_mutual(
    ra1: &[f64],
    dec1: &[f64],
    ra2: &[f64],
    dec2: &[f64],
    radius: f64,
) -> Result<(Vec<i64>, Vec<i64>), String> {
    if ra1.len() != dec1.len() || ra2.len() != dec2.len() {
        return Err("ra and dec arrays must have matching lengths".to_string());
    }
    if ra1.is_empty() || ra2.is_empty() {
        return Ok((Vec::new(), Vec::new()));
    }
    if !ra1.iter().all(|v| v.is_finite())
        || !dec1.iter().all(|v| v.is_finite())
        || !ra2.iter().all(|v| v.is_finite())
        || !dec2.iter().all(|v| v.is_finite())
    {
        return Err("match positions must be finite (no NaN or Inf)".to_string());
    }
    let ra0 = median_in_place(&mut ra1.to_vec());
    let dec0 = median_in_place(&mut dec1.to_vec());
    let (x1, y1) = tangent(ra1, dec1, ra0, dec0);
    let (x2, y2) = tangent(ra2, dec2, ra0, dec0);
    if !x1.iter().all(|v| v.is_finite())
        || !y1.iter().all(|v| v.is_finite())
        || !x2.iter().all(|v| v.is_finite())
        || !y2.iter().all(|v| v.is_finite())
    {
        return Err("projected tangent positions must be finite".to_string());
    }
    let tree2 = KdTree2D::build(&x2, &y2);
    let tree1 = KdTree2D::build(&x1, &y1);

    let pairs: Vec<(i64, i64)> = (0..x1.len())
        .into_par_iter()
        .filter_map(|i| {
            let (j, _) = tree2.nearest_within(x1[i], y1[i], radius)?;
            let (back, _) = tree1.nearest_within(x2[j], y2[j], f64::INFINITY)?;
            if back == i {
                Some((i as i64, j as i64))
            } else {
                None
            }
        })
        .collect();

    let mut idx1 = Vec::with_capacity(pairs.len());
    let mut idx2 = Vec::with_capacity(pairs.len());
    for (i, j) in pairs {
        idx1.push(i);
        idx2.push(j);
    }
    Ok((idx1, idx2))
}

/// Mark sources within `k * shape_r` of a brighter non-fragment source (`imaging.fragments`).
pub fn fragments(
    ra: &[f64],
    dec: &[f64],
    mag_grism: &[f64],
    shape_r: &[f64],
    gaia_id: &[i64],
    k_factor: f64,
    min_reach: f64,
) -> Vec<bool> {
    let n = ra.len();
    let mut out = vec![false; n];
    if n == 0 {
        return out;
    }
    let ra0 = median_in_place(&mut ra.to_vec());
    let dec0 = median_in_place(&mut dec.to_vec());
    let (x, y) = tangent(ra, dec, ra0, dec0);
    let tree = KdTree2D::build(&x, &y);

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| mag_grism[a].total_cmp(&mag_grism[b]));

    let mut nb = Vec::new();
    for i in order {
        if out[i] {
            continue;
        }
        let reach = if shape_r[i].is_finite() {
            k_factor * shape_r[i]
        } else {
            0.0
        };
        if reach < min_reach {
            continue;
        }
        nb.clear();
        tree.query_ball_into(x[i], y[i], reach, &mut nb);
        for &j in &nb {
            if mag_grism[j] > mag_grism[i] {
                out[j] = true;
            }
        }
    }
    for i in 0..n {
        if gaia_id[i] >= 0 {
            out[i] = false;
        }
    }
    out
}

/// Mark sources within `20 * 10^(-0.2*(G-12))` arcsec of a Gaia star brighter than `star_g`.
pub fn near_bright_star(
    src_ra: &[f64],
    src_dec: &[f64],
    gaia_ra: &[f64],
    gaia_dec: &[f64],
    gaia_mag: &[f64],
    star_g: f64,
) -> Vec<bool> {
    let n = src_ra.len();
    let mut out = vec![false; n];
    if n == 0 || gaia_ra.is_empty() {
        return out;
    }
    let bright: Vec<usize> = (0..gaia_mag.len())
        .filter(|&i| gaia_mag[i] < star_g)
        .collect();
    if bright.is_empty() {
        return out;
    }
    let ra0 = median_in_place(&mut src_ra.to_vec());
    let dec0 = median_in_place(&mut src_dec.to_vec());
    let (sx, sy) = tangent(src_ra, src_dec, ra0, dec0);
    let gra: Vec<f64> = bright.iter().map(|&i| gaia_ra[i]).collect();
    let gdec: Vec<f64> = bright.iter().map(|&i| gaia_dec[i]).collect();
    let (gx, gy) = tangent(&gra, &gdec, ra0, dec0);
    let tree = KdTree2D::build(&sx, &sy);

    let mut nb = Vec::new();
    for (k, &bi) in bright.iter().enumerate() {
        let r = 20.0 * 10.0_f64.powf(-0.2 * (gaia_mag[bi] - 12.0));
        nb.clear();
        tree.query_ball_into(gx[k], gy[k], r, &mut nb);
        for &j in &nb {
            out[j] = true;
        }
    }
    out
}
