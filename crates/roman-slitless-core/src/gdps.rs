//! GDPS / SSC optical model and spherical pointing transforms.

use std::collections::HashMap;
use std::path::Path;

use rayon::prelude::*;
use yaml_rust2::{Yaml, YamlLoader};

/// SIAF WFI_CEN, in-flight 2026-10-13: V2Ref ["], V3Ref ["], V3IdlYAngle [deg].
pub const WFI_CEN_V2_REF: f64 = 1686.548;
pub const WFI_CEN_V3_REF: f64 = -1014.664;
pub const WFI_CEN_V3_IDL_Y_ANGLE: f64 = -60.14113;

/// Wavelength (um) for grism zeroth-order inversion.
pub const ZEROTH_UM: f64 = 1.9177;

#[inline]
fn unit(lon_deg: f64, lat_deg: f64) -> [f64; 3] {
    let lon = lon_deg.to_radians();
    let lat = lat_deg.to_radians();
    let clat = lat.cos();
    [lon.cos() * clat, lon.sin() * clat, lat.sin()]
}

#[inline]
fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn norm(a: [f64; 3]) -> f64 {
    dot(a, a).sqrt()
}

#[inline]
fn lonlat(u: [f64; 3]) -> (f64, f64) {
    let n = norm(u);
    let x = u[0] / n;
    let y = u[1] / n;
    let z = (u[2] / n).clamp(-1.0, 1.0);
    (
        y.atan2(x).to_degrees().rem_euclid(360.0),
        z.asin().to_degrees(),
    )
}

#[inline]
fn north_east(u: [f64; 3]) -> ([f64; 3], [f64; 3]) {
    let (ra_deg, dec_deg) = lonlat(u);
    let ra = ra_deg.to_radians();
    let dec = dec_deg.to_radians();
    let n = [-dec.sin() * ra.cos(), -dec.sin() * ra.sin(), dec.cos()];
    let e = [-ra.sin(), ra.cos(), 0.0];
    (n, e)
}

#[inline]
fn mat3_mul_vec(cols: [[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        cols[0][0] * v[0] + cols[1][0] * v[1] + cols[2][0] * v[2],
        cols[0][1] * v[0] + cols[1][1] * v[1] + cols[2][1] * v[2],
        cols[0][2] * v[0] + cols[1][2] * v[1] + cols[2][2] * v[2],
    ]
}

/// Sky position of WFI_CEN and the PA of its +Y_idl axis (deg), from the V1 keywords and VA scale k.
pub fn wfi_cen_pointing(ra_v1: f64, dec_v1: f64, pa_v3: f64, k: f64) -> (f64, f64, f64) {
    let v1 = unit(ra_v1, dec_v1);
    let (n, e) = north_east(v1);
    let pa = pa_v3.to_radians();
    let v3 = [
        pa.cos() * n[0] + pa.sin() * e[0],
        pa.cos() * n[1] + pa.sin() * e[1],
        pa.cos() * n[2] + pa.sin() * e[2],
    ];
    let att = [v1, cross(v3, v1), v3];

    let a_deg = WFI_CEN_V2_REF / 3600.0;
    let b_deg = WFI_CEN_V3_REF / 3600.0;
    let body0 = unit(a_deg, b_deg);
    let body = [1.0, k * body0[1] / body0[0], k * body0[2] / body0[0]];
    let bn = norm(body);
    let p0 = mat3_mul_vec(att, [body[0] / bn, body[1] / bn, body[2] / bn]);

    let a = a_deg.to_radians();
    let b = b_deg.to_radians();
    let th = WFI_CEN_V3_IDL_Y_ANGLE.to_radians();
    let du2 = [-a.sin() * b.cos(), a.cos() * b.cos(), 0.0];
    let du3 = [-a.cos() * b.sin(), -a.sin() * b.sin(), b.cos()];
    let comb = [
        th.sin() * du2[0] + th.cos() * du3[0],
        th.sin() * du2[1] + th.cos() * du3[1],
        th.sin() * du2[2] + th.cos() * du3[2],
    ];
    let mut t = mat3_mul_vec(att, comb);
    let tp = dot(t, p0);
    t = [t[0] - tp * p0[0], t[1] - tp * p0[1], t[2] - tp * p0[2]];
    let (n0, e0) = north_east(p0);
    let (ra, dec) = lonlat(p0);
    let pa_out = dot(t, e0).atan2(dot(t, n0)).to_degrees().rem_euclid(360.0);
    (ra, dec, pa_out)
}

#[inline]
fn field_axes(ra0: f64, dec0: f64, pa0: f64) -> ([f64; 3], [f64; 3], [f64; 3]) {
    let p0 = unit(ra0, dec0);
    let (n, e) = north_east(p0);
    let pa = pa0.to_radians();
    let mut ty = [
        pa.cos() * n[0] + pa.sin() * e[0],
        pa.cos() * n[1] + pa.sin() * e[1],
        pa.cos() * n[2] + pa.sin() * e[2],
    ];
    let tp = dot(ty, p0);
    ty = [ty[0] - tp * p0[0], ty[1] - tp * p0[1], ty[2] - tp * p0[2]];
    let tn = norm(ty);
    ty = [ty[0] / tn, ty[1] / tn, ty[2] / tn];
    let tx = cross(ty, p0);
    (p0, tx, ty)
}

/// Field-frame (FPA) position in deg: gnomonic about WFI_CEN, +y along +Y_idl, times 1/k.
pub fn sky_to_field(
    ra: &[f64],
    dec: &[f64],
    ra0: f64,
    dec0: f64,
    pa0: f64,
    k: f64,
) -> (Vec<f64>, Vec<f64>) {
    let (p0, tx, ty) = field_axes(ra0, dec0, pa0);
    let n = ra.len();
    let mut xf = vec![0.0; n];
    let mut yf = vec![0.0; n];
    let inv_k = 1.0 / k;
    for i in 0..n {
        let u = unit(ra[i], dec[i]);
        let w = dot(p0, u);
        xf[i] = (dot(tx, u) / w).to_degrees() * inv_k;
        yf[i] = (dot(ty, u) / w).to_degrees() * inv_k;
    }
    (xf, yf)
}

/// Inverse of `sky_to_field`: RA, Dec (deg) of field-frame positions.
pub fn field_to_sky(
    xf: &[f64],
    yf: &[f64],
    ra0: f64,
    dec0: f64,
    pa0: f64,
    k: f64,
) -> (Vec<f64>, Vec<f64>) {
    let (p0, tx, ty) = field_axes(ra0, dec0, pa0);
    let n = xf.len();
    let mut ra = vec![0.0; n];
    let mut dec = vec![0.0; n];
    for i in 0..n {
        let a = (xf[i] * k).to_radians();
        let b = (yf[i] * k).to_radians();
        let u = [
            p0[0] + tx[0] * a + ty[0] * b,
            p0[1] + tx[1] * a + ty[1] * b,
            p0[2] + tx[2] * a + ty[2] * b,
        ];
        let un = norm(u);
        ra[i] = u[1].atan2(u[0]).to_degrees().rem_euclid(360.0);
        dec[i] = (u[2] / un).asin().to_degrees();
    }
    (ra, dec)
}

/// Evaluate 2D polynomial `sum_{i,j} c[i][j] * x^i * y^j` using nested Horner's method.
#[inline]
pub fn polyval2d(x: f64, y: f64, c: &[Vec<f64>]) -> f64 {
    let mut acc_x = 0.0;
    for row in c.iter().rev() {
        let mut acc_y = 0.0;
        for &coeff in row.iter().rev() {
            acc_y = acc_y * y + coeff;
        }
        acc_x = acc_x * x + acc_y;
    }
    acc_x
}

#[derive(Clone, Debug)]
pub struct ChipDistortion {
    pub xdist: Vec<Vec<f64>>,
    pub ydist: Vec<Vec<f64>>,
    pub xdist_inv: Vec<Vec<f64>>,
    pub ydist_inv: Vec<Vec<f64>>,
}

#[derive(Clone, Debug)]
pub struct OrderCoeffs {
    pub xmap: Vec<Vec<f64>>,
    pub ymap: Vec<Vec<f64>>,
    pub crv: Vec<Vec<Vec<f64>>>, // (n_k, n_i, n_j)
    pub ids: Vec<Vec<Vec<f64>>>, // (n_k, n_i, n_j)
}

#[derive(Clone, Debug)]
pub struct OpticalModel {
    pub crpix: (f64, f64),
    pub naxis: (f64, f64),
    pub plate_scale: f64,
    pub pixel_scale: f64,
    pub centres: HashMap<i32, (f64, f64)>,
    pub distortion: HashMap<i32, ChipDistortion>,
    pub wl_reference: f64,
    pub wl_transform_linear: bool,
    pub orders: HashMap<String, OrderCoeffs>,
    pub offset: Option<([f64; 6], [f64; 6])>,
}

fn yaml_f64(v: &Yaml, ctx: &str) -> Result<f64, String> {
    match v {
        Yaml::Real(s) => s
            .parse::<f64>()
            .map_err(|e| format!("{ctx}: invalid float '{s}': {e}")),
        Yaml::Integer(i) => Ok(*i as f64),
        _ => Err(format!("{ctx}: expected number")),
    }
}

fn yaml_i32_key(v: &Yaml, ctx: &str) -> Result<i32, String> {
    match v {
        Yaml::Integer(i) => Ok(*i as i32),
        Yaml::String(s) => s
            .parse::<i32>()
            .map_err(|e| format!("{ctx}: invalid int key '{s}': {e}")),
        _ => Err(format!("{ctx}: expected integer key")),
    }
}

fn yaml_str_key(v: &Yaml, ctx: &str) -> Result<String, String> {
    match v {
        Yaml::String(s) => Ok(s.clone()),
        Yaml::Integer(i) => Ok(i.to_string()),
        _ => Err(format!("{ctx}: expected string/int key")),
    }
}

fn yaml_vec_f64(v: &Yaml, ctx: &str) -> Result<Vec<f64>, String> {
    let arr = v
        .as_vec()
        .ok_or_else(|| format!("{ctx}: expected sequence"))?;
    arr.iter().map(|x| yaml_f64(x, ctx)).collect()
}

fn yaml_mat_f64(v: &Yaml, ctx: &str) -> Result<Vec<Vec<f64>>, String> {
    let arr = v
        .as_vec()
        .ok_or_else(|| format!("{ctx}: expected 2D sequence"))?;
    arr.iter().map(|row| yaml_vec_f64(row, ctx)).collect()
}

fn yaml_tensor_f64(v: &Yaml, ctx: &str) -> Result<Vec<Vec<Vec<f64>>>, String> {
    let arr = v
        .as_vec()
        .ok_or_else(|| format!("{ctx}: expected 3D sequence"))?;
    arr.iter().map(|mat| yaml_mat_f64(mat, ctx)).collect()
}

impl OpticalModel {
    pub fn from_yaml_file(path: &Path) -> Result<Self, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("read {:?}: {e}", path))?;
        Self::from_yaml_str(&text)
    }

    pub fn from_yaml_str(text: &str) -> Result<Self, String> {
        let docs = YamlLoader::load_from_str(text).map_err(|e| format!("yaml parse: {e}"))?;
        let doc = docs
            .first()
            .ok_or_else(|| "empty yaml document".to_string())?;
        let roman = &doc["roman"];
        let dm = &roman["detector_model"];
        let om = &roman["optical_model"];

        let crpix = (
            yaml_f64(&dm["crpix1"], "crpix1")?,
            yaml_f64(&dm["crpix2"], "crpix2")?,
        );
        let naxis = (
            yaml_f64(&dm["naxis1"], "naxis1")?,
            yaml_f64(&dm["naxis2"], "naxis2")?,
        );
        let plate_scale = yaml_f64(&dm["plate_scale"], "plate_scale")?;
        let pixel_scale = yaml_f64(&dm["pixel_scale"], "pixel_scale")?;

        let mut centres = HashMap::new();
        let xy_map = dm["xy_centers"]
            .as_hash()
            .ok_or_else(|| "missing detector_model.xy_centers".to_string())?;
        for (k, v) in xy_map {
            let sca = yaml_i32_key(k, "xy_centers")?;
            let coords = yaml_vec_f64(v, "xy_centers")?;
            if coords.len() < 2 {
                return Err(format!("xy_centers[{sca}] needs 2 values"));
            }
            centres.insert(sca, (coords[0], coords[1]));
        }

        let mut distortion = HashMap::new();
        if let Some(cd_map) = dm["chip_distortion"].as_hash() {
            for (k, d) in cd_map {
                let sca = yaml_i32_key(k, "chip_distortion")?;
                distortion.insert(
                    sca,
                    ChipDistortion {
                        xdist: yaml_mat_f64(&d["xdist_ij_coeff"], "xdist_ij_coeff")?,
                        ydist: yaml_mat_f64(&d["ydist_ij_coeff"], "ydist_ij_coeff")?,
                        xdist_inv: yaml_mat_f64(&d["xdist_inv_ij_coeff"], "xdist_inv_ij_coeff")?,
                        ydist_inv: yaml_mat_f64(&d["ydist_inv_ij_coeff"], "ydist_inv_ij_coeff")?,
                    },
                );
            }
        }

        let wl_reference = yaml_f64(&om["wl_reference"], "wl_reference")?;
        let wl_transform_linear = om["wl_transform"]
            .as_str()
            .ok_or_else(|| "missing optical_model.wl_transform".to_string())?
            .to_lowercase()
            == "linear";

        let mut orders = HashMap::new();
        let ord_map = om["orders"]
            .as_hash()
            .ok_or_else(|| "missing optical_model.orders".to_string())?;
        for (k, val) in ord_map {
            let ord = yaml_str_key(k, "orders")?;
            let Ok(xmap) = yaml_mat_f64(&val["xmap_ij_coeff"], "xmap_ij_coeff") else {
                continue;
            };
            let ymap = yaml_mat_f64(&val["ymap_ij_coeff"], "ymap_ij_coeff")?;
            let crv = yaml_tensor_f64(&val["crv_ijk_coeff"], "crv_ijk_coeff")?;
            let ids = yaml_tensor_f64(&val["ids_ijk_coeff"], "ids_ijk_coeff")?;
            orders.insert(
                ord,
                OrderCoeffs {
                    xmap,
                    ymap,
                    crv,
                    ids,
                },
            );
        }

        Ok(Self {
            crpix,
            naxis,
            plate_scale,
            pixel_scale,
            centres,
            distortion,
            wl_reference,
            wl_transform_linear,
            orders,
            offset: None,
        })
    }

    #[inline]
    fn chip_scalar(&self, x: f64, y: f64, sca: i32, inv: bool) -> (f64, f64) {
        let Some(c) = self.distortion.get(&sca) else {
            return (x, y);
        };
        if !(x > -1000.0 && x < self.naxis.0 + 1000.0 && y > -1000.0 && y < self.naxis.1 + 1000.0) {
            return (f64::NAN, f64::NAN);
        }
        let u = (x - self.crpix.0) / self.naxis.0;
        let v = (y - self.crpix.1) / self.naxis.1;
        let (xd, yd) = if inv {
            (&c.xdist_inv, &c.ydist_inv)
        } else {
            (&c.xdist, &c.ydist)
        };
        (
            polyval2d(u, v, xd) * self.naxis.0 + self.crpix.0,
            polyval2d(u, v, yd) * self.naxis.1 + self.crpix.1,
        )
    }

    #[inline]
    pub fn fpa_to_sca_scalar(&self, xf: f64, yf: f64, sca: i32) -> (f64, f64) {
        let (xc, yc) = self.centres[&sca];
        let dx = xf * 3600.0 / self.pixel_scale - xc * self.plate_scale;
        let dy = yf * 3600.0 / self.pixel_scale - yc * self.plate_scale;
        self.chip_scalar(self.crpix.0 - dx, self.crpix.1 + dy, sca, false)
    }

    #[inline]
    pub fn sca_to_fpa_scalar(&self, xs: f64, ys: f64, sca: i32) -> (f64, f64) {
        let (xs, ys) = self.chip_scalar(xs, ys, sca, true);
        let (xc, yc) = self.centres[&sca];
        (
            (xc * self.plate_scale - (xs - self.crpix.0)) * self.pixel_scale / 3600.0,
            (yc * self.plate_scale + (ys - self.crpix.1)) * self.pixel_scale / 3600.0,
        )
    }

    #[inline]
    pub fn mpa_to_sca_scalar(&self, xm: f64, ym: f64, sca: i32) -> (f64, f64) {
        let (xc, yc) = self.centres[&sca];
        self.chip_scalar(
            self.crpix.0 - (xm - xc) * self.plate_scale,
            self.crpix.1 + (ym - yc) * self.plate_scale,
            sca,
            false,
        )
    }

    #[inline]
    fn disperse_one_wl(&self, xf: f64, yf: f64, sca: i32, a: f64, c: &OrderCoeffs) -> (f64, f64) {
        let xm = polyval2d(xf, yf, &c.xmap);
        let ym = polyval2d(xf, yf, &c.ymap);
        let mut dy = 0.0;
        for plane in c.ids.iter().rev() {
            dy = dy * a + polyval2d(xf, yf, plane);
        }
        let mut dx = 0.0;
        for plane in c.crv.iter().rev() {
            dx = dx * dy + polyval2d(xf, yf, plane);
        }
        self.mpa_to_sca_scalar(xm + dx, ym + dy, sca)
    }

    /// Evaluate traces for `n_src` sources at `n_wl` wavelengths.
    /// Returns flattened row-major `(x, y)` vectors of length `n_src * n_wl`.
    pub fn trace(
        &self,
        xf0: &[f64],
        yf0: &[f64],
        sca: i32,
        wl_um: &[f64],
        order: &str,
        offset_override: Option<([f64; 6], [f64; 6])>,
    ) -> Result<(Vec<f64>, Vec<f64>), String> {
        let c = self
            .orders
            .get(order)
            .ok_or_else(|| format!("unknown order '{order}'"))?;
        if !self.centres.contains_key(&sca) {
            return Err(format!("unknown sca {sca}"));
        }
        let n_src = xf0.len();
        let n_wl = wl_um.len();
        let a_vals: Vec<f64> = wl_um
            .iter()
            .map(|&w| {
                if self.wl_transform_linear {
                    w - self.wl_reference
                } else {
                    (w / self.wl_reference).log10()
                }
            })
            .collect();

        let off = if order == "1" {
            offset_override.or(self.offset)
        } else {
            None
        };

        let mut x_out = vec![0.0_f64; n_src * n_wl];
        let mut y_out = vec![0.0_f64; n_src * n_wl];

        let n_ids = c.ids.len();
        let n_crv = c.crv.len();

        let compute_row = |i: usize, x_row: &mut [f64], y_row: &mut [f64]| {
            let (xs0, ys0) = self.fpa_to_sca_scalar(xf0[i], yf0[i], sca);
            let (xf, yf) = self.sca_to_fpa_scalar(xs0, ys0, sca);
            let xm = polyval2d(xf, yf, &c.xmap);
            let ym = polyval2d(xf, yf, &c.ymap);

            let mut ids_p = [0.0_f64; 16];
            let mut crv_p = [0.0_f64; 16];
            for k in 0..n_ids {
                ids_p[k] = polyval2d(xf, yf, &c.ids[k]);
            }
            for k in 0..n_crv {
                crv_p[k] = polyval2d(xf, yf, &c.crv[k]);
            }

            let (ox, oy) = if let Some((cx, cy)) = off {
                let t = [
                    1.0,
                    xf0[i],
                    yf0[i],
                    xf0[i] * xf0[i],
                    xf0[i] * yf0[i],
                    yf0[i] * yf0[i],
                ];
                let mut sx = 0.0;
                let mut sy = 0.0;
                for k in 0..6 {
                    sx += t[k] * cx[k];
                    sy += t[k] * cy[k];
                }
                (sx, sy)
            } else {
                (0.0, 0.0)
            };

            for (l, &a) in a_vals.iter().enumerate() {
                let mut dy = 0.0;
                for k in (0..n_ids).rev() {
                    dy = dy * a + ids_p[k];
                }
                let mut dx = 0.0;
                for k in (0..n_crv).rev() {
                    dx = dx * dy + crv_p[k];
                }
                let (px, py) = self.mpa_to_sca_scalar(xm + dx, ym + dy, sca);
                x_row[l] = px + ox;
                y_row[l] = py + oy;
            }
        };

        if n_src >= 64 {
            x_out
                .par_chunks_mut(n_wl)
                .zip(y_out.par_chunks_mut(n_wl))
                .enumerate()
                .for_each(|(i, (xr, yr))| compute_row(i, xr, yr));
        } else {
            for i in 0..n_src {
                let s = i * n_wl;
                compute_row(i, &mut x_out[s..s + n_wl], &mut y_out[s..s + n_wl]);
            }
        }

        Ok((x_out, y_out))
    }

    /// Invert zeroth-order detector positions (1-based) to FPA (deg) via Newton's method.
    pub fn zeroth_source(
        &self,
        xs: &[f64],
        ys: &[f64],
        sca: i32,
    ) -> Result<(Vec<f64>, Vec<f64>), String> {
        let c = self
            .orders
            .get("0")
            .ok_or_else(|| "optical model has no order '0'".to_string())?;
        if !self.centres.contains_key(&sca) {
            return Err(format!("unknown sca {sca}"));
        }
        let a = if self.wl_transform_linear {
            ZEROTH_UM - self.wl_reference
        } else {
            (ZEROTH_UM / self.wl_reference).log10()
        };
        let (xf_init, yf_init) = self.sca_to_fpa_scalar(self.crpix.0, self.crpix.1, sca);
        let h = 1e-4_f64;
        let n = xs.len();
        let mut xf_out = vec![f64::NAN; n];
        let mut yf_out = vec![f64::NAN; n];

        for i in 0..n {
            let mut xf = xf_init;
            let mut yf = yf_init;
            for _ in 0..12 {
                let (x, y) = self.disperse_one_wl(xf, yf, sca, a, c);
                let (xa, ya) = self.disperse_one_wl(xf + h, yf, sca, a, c);
                let (xb, yb) = self.disperse_one_wl(xf, yf + h, sca, a, c);
                let j11 = (xa - x) / h;
                let j12 = (xb - x) / h;
                let j21 = (ya - y) / h;
                let j22 = (yb - y) / h;
                let det = j11 * j22 - j12 * j21;
                let rx = xs[i] - x;
                let ry = ys[i] - y;
                xf += (j22 * rx - j12 * ry) / det;
                yf += (j11 * ry - j21 * rx) / det;
            }
            let (x, y) = self.disperse_one_wl(xf, yf, sca, a, c);
            if (x - xs[i]).hypot(y - ys[i]) < 1e-3 {
                xf_out[i] = xf;
                yf_out[i] = yf;
            }
        }
        Ok((xf_out, yf_out))
    }
}
