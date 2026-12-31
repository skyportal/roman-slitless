#![allow(clippy::needless_range_loop, clippy::neg_cmp_op_on_partial_ord)]
//! Pure-Rust numerical core for Roman WFI slitless spectroscopy extraction.

pub mod extract;
pub mod field_combine;
pub mod field_extract;
pub mod field_imaging;
pub mod field_lines;
pub mod gdps;
pub mod geometry;
pub mod kdtree;
pub mod ramp;
pub mod stats;

pub fn version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_nan_median_and_rolling() {
        assert_eq!(stats::nan_median(&[3.0, f64::NAN, 1.0, 2.0]), 2.0);
        assert_eq!(stats::nan_median(&[1.0, 2.0, 3.0, 4.0]), 2.5);
        assert!(stats::nan_median(&[f64::NAN]).is_nan());
        let rm = stats::rolling_median(&[1.0, 10.0, 2.0, 3.0, 4.0], 3, 2);
        assert_eq!(rm[1], 2.0);
        assert_eq!(rm[2], 3.0);
    }

    #[test]
    fn test_kdtree_ball_and_nn() {
        let xs = [0.0, 1.0, 5.0, 10.0];
        let ys = [0.0, 0.5, 5.0, 10.0];
        let tree = kdtree::KdTree2D::build(&xs, &ys);
        let mut out = Vec::new();
        tree.query_ball_into(0.2, 0.2, 1.5, &mut out);
        out.sort();
        assert_eq!(out, vec![0, 1]);
        let (idx, d) = tree.nearest_within(4.9, 5.1, 1.0).unwrap();
        assert_eq!(idx, 2);
        assert!((d - 0.1_f64.hypot(0.1)).abs() < 1e-12);
    }

    #[test]
    fn test_gdps_pointing_roundtrip() {
        let (ra, dec, pa) = gdps::wfi_cen_pointing(
            14.970596934170898,
            -70.72949724224281,
            208.1052571268304,
            0.999955064350557,
        );
        assert!((ra - 14.140313801773205).abs() < 1e-10);
        assert!((dec - (-70.25828455002218)).abs() < 1e-10);
        assert!((pa - 148.74821667626702).abs() < 1e-10);

        let (xf, yf) = gdps::sky_to_field(
            &[13.682412192679974],
            &[-70.20612895662349],
            ra,
            dec,
            pa,
            0.999955064350557,
        );
        let (ra2, dec2) = gdps::field_to_sky(&xf, &yf, ra, dec, pa, 0.999955064350557);
        assert!((ra2[0] - 13.682412192679974).abs() < 1e-9);
        assert!((dec2[0] - (-70.20612895662349)).abs() < 1e-9);
    }

    #[test]
    fn test_field_extract_multipass_recovers_flux() {
        let (ny, nx) = (300, 120);
        let nrow = 200;
        let xr0 = vec![55.0; nrow];
        let xr1 = vec![67.0; nrow];
        let srcs = vec![
            field_extract::CompactSource::new(50, xr0, 4, 1.2),
            field_extract::CompactSource::new(50, xr1, 4, 1.2),
        ];
        let mut d = vec![0.0_f32; ny * nx];
        field_extract::paint_f32(&mut d, ny, nx, &srcs[0], &vec![40.0; nrow], 1.0);
        field_extract::paint_f32(&mut d, ny, nx, &srcs[1], &vec![60.0; nrow], 1.0);
        let e2 = vec![0.05_f32 * 0.05_f32; ny * nx];
        let bright = vec![0.0_f32; ny * nx];
        let sphot = vec![vec![40.0; nrow], vec![60.0; nrow]];
        let res =
            field_extract::multipass_extract(&d, &e2, &bright, None, ny, nx, &srcs, &sphot, false);
        assert!(!res.crowded);
        let c0: Vec<f64> = res.counts[..nrow]
            .iter()
            .zip(&srcs[0].box_frac)
            .map(|(&c, &bf)| (c as f64) / bf)
            .collect();
        let med = stats::nan_median(&c0);
        assert!((med - 40.0).abs() < 0.5, "got {med}");
    }

    #[test]
    fn test_ramp_ols_and_jump_exact() {
        let (nr, ny, nx) = (10, 4, 4);
        let t: Vec<f64> = (1..=nr).map(|k| k as f64 * 5.0).collect();
        let mut v = vec![0.0_f32; nr * ny * nx];
        for r in 0..nr {
            for i in 0..ny * nx {
                v[r * ny * nx + i] = (10.0 + 2.5 * t[r]) as f32;
            }
        }
        // Inject a cosmic ray jump on pixel (1, 2) at read 5
        for r in 5..nr {
            v[r * ny * nx + nx + 2] += 500.0;
        }
        let (rate, nj) = ramp::jump_slope_f32(&v, None, nr, ny, nx, 0, nx, &t, 5.0, Some(1.0));
        assert_eq!(nj[nx + 2], 1);
        assert!((rate[nx + 2] - 2.5).abs() < 1e-4);
        assert_eq!(nj[0], 0);
        assert!((rate[0] - 2.5).abs() < 1e-4);
    }
}
