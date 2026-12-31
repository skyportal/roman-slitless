//! Statistical, interpolation, and small-matrix utilities matching NumPy/SciPy semantics.

use nalgebra::{DMatrix, DVector};

/// Median of finite values in a slice, matching `np.nanmedian`.
/// Returns `f64::NAN` if no finite values exist.
pub fn nan_median(slice: &[f64]) -> f64 {
    let mut vals: Vec<f64> = slice.iter().copied().filter(|x| x.is_finite()).collect();
    median_in_place(&mut vals)
}

/// Median of finite values in a `&[f32]` slice, returned as `f64`.
pub fn nan_median_f32(slice: &[f32]) -> f64 {
    let mut vals: Vec<f64> = slice
        .iter()
        .map(|&x| x as f64)
        .filter(|x| x.is_finite())
        .collect();
    median_in_place(&mut vals)
}

/// Median of a mutable slice of strictly finite values (modifies order in place).
/// Matches NumPy: average of the two middle elements when length is even.
#[inline]
pub fn median_in_place(vals: &mut [f64]) -> f64 {
    let n = vals.len();
    if n == 0 {
        return f64::NAN;
    }
    let mid = n / 2;
    let (_, upper, _) = vals.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
    let upper_val = *upper;
    if n % 2 == 1 {
        upper_val
    } else {
        let lower_val = vals[..mid]
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        0.5 * (lower_val + upper_val)
    }
}

/// Robust standard deviation `1.4826 * median(|x - median(x)|)` over finite values.
pub fn robust_std(slice: &[f64]) -> f64 {
    let mut vals: Vec<f64> = slice.iter().copied().filter(|x| x.is_finite()).collect();
    if vals.is_empty() {
        return f64::NAN;
    }
    let med = median_in_place(&mut vals);
    for v in &mut vals {
        *v = (*v - med).abs();
    }
    1.4826 * median_in_place(&mut vals)
}

/// Centered rolling median matching `pd.Series(x).rolling(width, center=True, min_periods=min_periods).median()`.
pub fn rolling_median(x: &[f64], width: usize, min_periods: usize) -> Vec<f64> {
    let n = x.len();
    let mut out = vec![f64::NAN; n];
    if n == 0 || width == 0 {
        return out;
    }
    let half_left = width / 2;
    let half_right = width - 1 - half_left;
    let mut buf = Vec::with_capacity(width);
    for i in 0..n {
        let lo = i.saturating_sub(half_left);
        let hi = (i + half_right + 1).min(n);
        buf.clear();
        for &v in &x[lo..hi] {
            if v.is_finite() {
                buf.push(v);
            }
        }
        if buf.len() >= min_periods {
            out[i] = median_in_place(&mut buf);
        }
    }
    out
}

/// 1D median filter with `mode="nearest"` matching `scipy.ndimage.median_filter(x, size=width, mode="nearest")`.
pub fn median_filter_1d_nearest(x: &[f64], width: usize) -> Vec<f64> {
    let n = x.len();
    if n == 0 || width <= 1 {
        return x.to_vec();
    }
    let mut out = vec![0.0; n];
    let half = width / 2;
    let mut buf = Vec::with_capacity(width);
    for i in 0..n {
        buf.clear();
        for d in 0..width {
            let idx = (i as isize + d as isize - half as isize).clamp(0, (n - 1) as isize) as usize;
            buf.push(x[idx]);
        }
        if buf.iter().any(|v| v.is_nan()) {
            out[i] = f64::NAN;
        } else {
            out[i] = median_in_place(&mut buf);
        }
    }
    out
}

/// 1D linear interpolation matching `np.interp(x, xp, fp, left=left, right=right)` where `xp` is sorted ascending.
#[inline]
pub fn interp1d_scalar(x: f64, xp: &[f64], fp: &[f64], left: f64, right: f64) -> f64 {
    let n = xp.len();
    if n == 0 || x.is_nan() {
        return f64::NAN;
    }
    if x < xp[0] {
        return left;
    }
    if x > xp[n - 1] {
        return right;
    }
    if n == 1 || x == xp[0] {
        return fp[0];
    }
    if x == xp[n - 1] {
        return fp[n - 1];
    }
    let idx = xp.partition_point(|&v| v <= x);
    let i1 = idx.min(n - 1);
    let i0 = i1.saturating_sub(1);
    let denom = xp[i1] - xp[i0];
    if denom == 0.0 {
        fp[i0]
    } else {
        fp[i0] + (x - xp[i0]) / denom * (fp[i1] - fp[i0])
    }
}

/// Linear interpolation with clamping at endpoints (matching default `np.interp`).
#[inline]
pub fn interp1d_clamped(x: f64, xp: &[f64], fp: &[f64]) -> f64 {
    if xp.is_empty() {
        return f64::NAN;
    }
    interp1d_scalar(x, xp, fp, fp[0], fp[fp.len() - 1])
}

/// Linear interpolation with linear extrapolation past both ends (matching `gdps._extend`).
pub fn interp1d_extend(x: f64, xp: &[f64], fp: &[f64]) -> f64 {
    let n = xp.len();
    if n < 2 || x.is_nan() {
        return if n == 1 && x.is_finite() {
            fp[0]
        } else {
            f64::NAN
        };
    }
    if x < xp[0] {
        let slope = (fp[1] - fp[0]) / (xp[1] - xp[0]);
        fp[0] + (x - xp[0]) * slope
    } else if x > xp[n - 1] {
        let slope = (fp[n - 1] - fp[n - 2]) / (xp[n - 1] - xp[n - 2]);
        fp[n - 1] + (x - xp[n - 1]) * slope
    } else {
        interp1d_clamped(x, xp, fp)
    }
}

/// 1D gradient matching `np.gradient(y)` for unit spacing (second-order central interior, first-order ends).
pub fn gradient_1d(y: &[f64]) -> Vec<f64> {
    let n = y.len();
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![f64::NAN];
    }
    let mut g = vec![0.0; n];
    g[0] = y[1] - y[0];
    for i in 1..n - 1 {
        g[i] = 0.5 * (y[i + 1] - y[i - 1]);
    }
    g[n - 1] = y[n - 1] - y[n - 2];
    g
}

/// Moore-Penrose pseudoinverse via SVD with `rcond = 1e-15` (matching `np.linalg.pinv`).
pub fn pinv(a: &DMatrix<f64>) -> DMatrix<f64> {
    let svd = a.clone().svd(true, true);
    let max_s = svd.singular_values.iter().copied().fold(0.0_f64, f64::max);
    let tol = 1e-15 * max_s;
    svd.pseudo_inverse(tol)
        .unwrap_or_else(|_| DMatrix::zeros(a.ncols(), a.nrows()))
}

/// Weighted least squares matching `extract._wls`:
/// solves `min || (A * cf - d) / e ||_2^2`, returning `(cf, cov = pinv(Aw^T Aw), chi2)`.
pub fn wls(a: &DMatrix<f64>, d: &[f64], e: &[f64]) -> (Vec<f64>, DMatrix<f64>, f64) {
    let nrow = a.nrows();
    let ncol = a.ncols();
    let mut aw = DMatrix::zeros(nrow, ncol);
    let mut dw = DVector::zeros(nrow);
    for r in 0..nrow {
        let w = 1.0 / e[r];
        dw[r] = d[r] * w;
        for c in 0..ncol {
            aw[(r, c)] = a[(r, c)] * w;
        }
    }
    let svd = aw.clone().svd(true, true);
    let max_s = svd.singular_values.iter().copied().fold(0.0_f64, f64::max);
    let tol = (nrow.max(ncol) as f64) * f64::EPSILON * max_s;
    let cf_vec = svd.solve(&dw, tol).unwrap_or_else(|_| DVector::zeros(ncol));
    let ata = aw.transpose() * &aw;
    let cov = pinv(&ata);
    let resid = &aw * &cf_vec - &dw;
    let chi2 = resid.dot(&resid);
    (cf_vec.as_slice().to_vec(), cov, chi2)
}

/// Ordinary least squares via SVD (`np.linalg.lstsq(A, b, rcond=None)`).
pub fn lstsq(a: &DMatrix<f64>, b: &[f64]) -> Vec<f64> {
    let nrow = a.nrows();
    let ncol = a.ncols();
    let bv = DVector::from_column_slice(b);
    let svd = a.clone().svd(true, true);
    let max_s = svd.singular_values.iter().copied().fold(0.0_f64, f64::max);
    let tol = (nrow.max(ncol) as f64) * f64::EPSILON * max_s;
    svd.solve(&bv, tol)
        .unwrap_or_else(|_| DVector::zeros(ncol))
        .as_slice()
        .to_vec()
}
