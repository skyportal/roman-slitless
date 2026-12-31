"""Emission-line candidates, fluxes and simple redshifts from a field's spectra.npz.

Detection: each combined spectrum has a running-median continuum (61 nm) removed; a Gaussian
matched filter whose width follows the source size gives S/N at every grid point, with errors
rescaled by the residuals' robust spread. Peaks above SNR_MIN are line candidates.

Fluxes: lines in the combined spectra are broader than the detection filter and vary from field to
field (stacked compact emitters: sigma 0.9 nm in 1033, 1.3 nm in 1042, 2.7 nm in 1088), broad-line
AGN reach sigma 10 nm, and Halpha carries unresolved [NII]. Each line is therefore fitted with
pixel-integrated Gaussians on a straight-line continuum (`fit_line`), averaged over a grid of
centres and widths weighted by exp(-chi^2 / 2). A candidate takes one Gaussian; a source's strongest
line, once identified, takes its COMPLEX. For Halpha, l1_flux is the Halpha+[NII] blend, which
ha_flux and nii_flux split (loosely below S/N 10). On Halpha+[NII] injected into 1042 and 1088 spectra,
the blend comes back within 3% at every S/N from 5 up; the matched filter's amplitude holds 60-78% of
Halpha alone in 1088. The errors ignore the pixel correlations of the combined spectra: the injected
blends scatter 1.3x (1042) and 1.5x (1088) more than flux_err says.
Fluxes include the box loss: APCOR for point sources, more for galaxies (`aperture_correction`).

Redshifts: the strongest line is tried as each line in PRIMARY; the hypothesis matched by the
most other candidates wins, and the photo-z breaks ties. z for every hypothesis is kept, so
users can impose their own identification.

The same search on negated spectra (`sign=-1`) counts false positives for any selection.
"""

from __future__ import annotations

from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd

from .. import _core

PIX = 0.11
APCOR = 10 ** (0.4 * 0.11)  # box loss for point sources, from 2MASS stars (J +0.12, H +0.10 mag)
APCOR_HALF = 3  # box half-width (pixels) APCOR was measured with
PSF_SIGMA_PX = 0.6
SERSIC_BN = {1: 1.678, 4: 7.669}
SNR_MIN = 3.5
EDGE = (1012.0, 1895.0)  # nm; the in-flight sensitivity is steep or absent outside
LINES = {  # vacuum nm
    "Ha": 656.46, "NII": 658.52, "SII": 672.4, "Hb": 486.27, "OIII": 500.82, "OIII4959": 496.03, "OII": 372.8,
    "HeI": 1083.3, "Pab": 1282.2, "Pag": 1094.1, "SIII": 953.3, "SIII9069": 906.9,
}
PRIMARY = ["Ha", "OIII", "OII", "Pab", "SIII", "HeI"]
PHOTZ_TOL = 0.1
CONT_NM = 61
FLUX_CGS = 10e-19  # spectra.npz flux x nm -> erg/s/cm^2
SIGMA_MIN = 0.8  # nm; narrower peaks are single pixels
SIGMA_MAX = 10.0  # nm
NSIGMA = 14
SHIFTS = np.arange(-2.0, 2.01, 0.25)  # nm about the detected peak
MIN_FIT_POINTS = 20
NII_RATIO = 2.94  # [NII] 6583/6548
SINGLE = ((1.0, 0, 1.0),)
# (rest nm, amplitude group, weight within the group); group 0 is the line itself
COMPLEX = {
    "Ha": ((656.46, 0, 1.0), (658.52, 1, 1.0), (654.99, 1, 1 / NII_RATIO), (671.83, 2, 1.0), (673.27, 2, 1.0)),
    "OIII": ((500.82, 0, 1.0), (496.03, 0, 1 / 2.98), (486.27, 1, 1.0)),
}


def running_median(f, width=CONT_NM, min_periods=20):
    return _core.lines_running_median(np.ascontiguousarray(f, dtype=np.float64), int(width), int(min_periods))


def line_sigma(shape_r) -> float:
    """Matched-filter width (nm) for a source of half-light radius shape_r (arcsec)."""
    r = 0.0 if not np.isfinite(shape_r) else float(shape_r)
    return float(np.hypot(1.2, 0.6 * r / PIX))


def matched_filter(grid, f, e, sigma):
    """Line flux A (flux density x nm), its error and S/N at every grid point, for a Gaussian of width sigma (nm)."""
    return _core.lines_matched_filter(
        np.ascontiguousarray(f, dtype=np.float64),
        np.ascontiguousarray(e, dtype=np.float64),
        float(sigma),
    )


def fit_line(grid, f, e, lam, comps=SINGLE, sigma_max=SIGMA_MAX):
    """Least-squares fits of the Gaussians in comps, placed by the line at lam, on a straight-line continuum.

    One fit per centre shift (SHIFTS) and width (SIGMA_MIN to sigma_max), all over lam +- 3 sigma_max + 10
    nm. Returns the parameters (amplitude groups in flux x nm, then the continuum at lam and its slope),
    their covariances and the fits' weights exp(-chi^2 / 2); None with under MIN_FIT_POINTS points.
    """
    return _core.lines_fit_line(
        np.ascontiguousarray(grid, dtype=np.float64),
        np.ascontiguousarray(f, dtype=np.float64),
        np.ascontiguousarray(e, dtype=np.float64),
        float(lam),
        [(float(c[0]), int(c[1]), float(c[2])) for c in comps],
        float(sigma_max),
    )


def marginal(fit, c) -> tuple[float, float]:
    """Weighted mean and error, over fit_line's grid, of the combination c of its leading parameters."""
    p, cov, wt, _ = fit
    c = np.asarray(c, float)
    n = len(c)
    v = p[:, :n] @ c
    var = np.einsum("i,kij,j->k", c, cov[:, :n, :n], c)
    m = float(wt @ v)
    return m, float(np.sqrt(max(wt @ (var + v ** 2) - m ** 2, 0.0)))


def fit_width(fit) -> float:
    """Weighted geometric mean of fit_line's widths (nm)."""
    return float(np.exp(fit[2] @ np.log(fit[3])))


@cache
def box_fraction(n: int, re_q: int, half: int) -> float:
    """Share of a circular Sersic-n galaxy's light (half-light radius re_q / 4 pixels, Gaussian PSF) in a
    box of 2 half + 1 pixels across the dispersion."""
    return _core.lines_box_fraction(int(n), int(re_q), int(half))


def aperture_correction(shape_r, kind, half) -> float:
    """Total over box flux: APCOR for a point source, scaled by a Sersic profile (de Vaucouleurs for
    DEV, exponential otherwise) of half-light radius shape_r (arcsec, capped at 20 pixels) for a galaxy."""
    re_q = int(min(round(4 * np.nan_to_num(float(shape_r)) / PIX), 80))
    n = 4 if kind == "DEV" else 1
    return APCOR * box_fraction(1, 0, APCOR_HALF) / box_fraction(n, re_q, int(half))


def find_lines(grid, f, e, sigma):
    """Peaks of matched-filter S/N above SNR_MIN, away from gaps (where the continuum is unreliable) and band edges."""
    return _core.lines_find_lines(
        np.ascontiguousarray(grid, dtype=np.float64),
        np.ascontiguousarray(f, dtype=np.float64),
        np.ascontiguousarray(e, dtype=np.float64),
        float(sigma),
    )


def redshifts(lams, snrs, sigma, z_phot, z_lo, z_hi):
    """Identify the strongest line: other lines matched first, then photo-z consistency.

    z_conf is "multi" (another line matches), "photz" (single line inside the photo-z interval,
    widened by PHOTZ_TOL (1+z)) or "none" (no hypothesis is supported; z_best is then the
    hypothesis nearest the photo-z, for reference only).
    """
    order = np.argsort(snrs)[::-1]
    l1 = lams[order[0]]
    others = lams[order[1:]]
    tol = max(4.0, 2.0 * sigma)
    best = None
    out = {}
    for h in PRIMARY:
        z = l1 / LINES[h] - 1
        if z < 0:
            out[f"z_{h}"] = np.nan
            continue
        out[f"z_{h}"] = z
        pred = np.array([v * (1 + z) for k, v in LINES.items() if k != h])
        n = int(sum(np.any(np.abs(pred - o) < tol) for o in others))
        if np.isfinite(z_phot):
            lo = min(z_lo, z_phot) - PHOTZ_TOL * (1 + z_phot)
            hi = max(z_hi, z_phot) + PHOTZ_TOL * (1 + z_phot)
            # DR9 photo-z saturates near 1.5, so an upper bound there means "1.3 or more".
            if z_phot > 1.2:
                hi = np.inf
            ok = lo <= z <= hi
            dz = abs(z - z_phot) / (1 + z_phot)
        else:
            ok, dz = False, np.inf
        key = (n > 0, ok, n, -dz)
        if best is None or key > best[0]:
            best = (key, h, z, n, ok)
    conf = "multi" if best[3] > 0 else ("photz" if best[4] else "none")
    out.update(best_line=best[1], z_best=best[2], n_match=best[3], z_conf=conf)
    return out


def complex_fluxes(grid, f, e, lam, line, sigma_max, to_cgs) -> dict:
    """l1_flux, l1_flux_err and l1_sigma from the line's COMPLEX; for Halpha, l1_flux is Halpha+[NII],
    split into ha_flux and nii_flux. Empty when the window holds too few points."""
    fit = fit_line(grid, f, e, lam, COMPLEX[line], sigma_max)
    if fit is None:
        return {}
    nii = 1 + 1 / NII_RATIO  # 6548 + 6583 per unit 6583
    parts = {"l1_flux": [1.0, nii], "ha_flux": [1.0], "nii_flux": [0.0, nii]} if line == "Ha" else {"l1_flux": [1.0]}
    out = {"l1_sigma": fit_width(fit)}
    for name, c in parts.items():
        v, err = marginal(fit, c)
        out[name], out[f"{name}_err"] = v * to_cgs, err * to_cgs
    return out


def find_all(spectra: dict, catalog: pd.DataFrame, sign: float = 1.0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(lines, objects): one row per line candidate, and one per source with its strongest line and redshift."""
    ids = np.asarray(spectra["id"])
    if len(ids) == 0:
        return pd.DataFrame(), pd.DataFrame()
    meta = catalog.set_index("id").loc[ids]
    grid = np.ascontiguousarray(spectra["grid"], dtype=np.float64)
    ldict, odict = _core.lines_find_all(
        grid,
        np.ascontiguousarray(spectra["flux"], dtype=np.float32),
        np.ascontiguousarray(spectra["err"], dtype=np.float32),
        np.ascontiguousarray(spectra["nexp"], dtype=np.uint8),
        np.ascontiguousarray(spectra["zeroth"], dtype=bool),
        np.ascontiguousarray(spectra["overlap"], dtype=np.float32),
        np.ascontiguousarray(spectra["half"], dtype=np.uint8),
        np.ascontiguousarray(meta["shape_r"].to_numpy(dtype=np.float64), dtype=np.float64),
        (meta["type"].to_numpy() == "DEV").tolist(),
        np.ascontiguousarray(meta["z_phot_median"].to_numpy(dtype=np.float64), dtype=np.float64),
        np.ascontiguousarray(meta["z_phot_l68"].to_numpy(dtype=np.float64), dtype=np.float64),
        np.ascontiguousarray(meta["z_phot_u68"].to_numpy(dtype=np.float64), dtype=np.float64),
        float(sign),
    )
    src_idx = ldict.pop("src_idx")
    if len(src_idx):
        lines_df = pd.DataFrame({"id": ids[src_idx], **ldict})
    else:
        lines_df = pd.DataFrame()
    obj_cols = {
        "id": ids,
        "ra": meta["ra"].to_numpy(),
        "dec": meta["dec"].to_numpy(),
        "type": meta["type"].to_numpy(),
        "mag_z": meta["mag_z"].to_numpy() if "mag_z" in meta.columns else np.full(len(ids), np.nan),
        "galaxy": meta["galaxy"].to_numpy() if "galaxy" in meta.columns else [None] * len(ids),
        "in_footprint": meta["in_footprint"].to_numpy() if "in_footprint" in meta.columns else [None] * len(ids),
        "shape_r": meta["shape_r"].to_numpy(),
        "z_phot": meta["z_phot_median"].to_numpy(),
        "z_phot_l68": meta["z_phot_l68"].to_numpy(),
        "z_phot_u68": meta["z_phot_u68"].to_numpy(),
        "sigma_nm": odict.pop("sigma_nm"),
        "lam_min": odict.pop("lam_min"),
        "lam_max": odict.pop("lam_max"),
        "cover_nm": odict.pop("cover_nm"),
        "nexp_med": odict.pop("nexp_med"),
        "frames": [str(v) for v in spectra["frames"]],
        "n_lines": odict.pop("n_lines"),
    }
    if "mag_grism" in meta.columns:
        obj_cols["mag_grism"] = meta["mag_grism"].to_numpy()
    obj_cols.update(odict)
    return lines_df, pd.DataFrame(obj_cols)


def run(field: Path, null: bool = False) -> tuple[int, int]:
    """Write lines.csv and objects.csv (lines_null.csv and objects_null.csv for the negated spectra)."""
    field = Path(field)
    sp = dict(np.load(field / "spectra.npz", allow_pickle=True))
    lines, objs = find_all(sp, pd.read_csv(field / "catalog.csv"), -1.0 if null else 1.0)
    tag = "_null" if null else ""
    lines.to_csv(field / f"lines{tag}.csv", index=False)
    objs.to_csv(field / f"objects{tag}.csv", index=False)
    return len(objs), len(lines)
