"""Extracted spectra: one exposure's rows, binning, and combination across exposures."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .calib import synth_ab

SI_TO_CGS = 100.0  # W m^-2 nm^-1 -> erg s^-1 cm^-2 A^-1


@dataclass
class FrameSpectrum:
    """Per-row extraction of one exposure: wavelength_nm, flam and flam_err (W m^-2 nm^-1), plus diagnostics."""

    rows: pd.DataFrame
    meta: dict = field(default_factory=dict)
    calibration: dict | None = field(default=None, repr=False, compare=False)  # solution, tie

    def binned(self, n_rows: int | None = None, edges_nm=None) -> pd.DataFrame:
        if edges_nm is not None:
            return bin_wavelength(self.rows, edges_nm)
        return bin_rows(self.rows, n_rows or 4)

    def synth_mag(self, band: str) -> float:
        return synth_ab(self.rows.wavelength_nm.values, self.rows.flam.values, band)


def _ivar_mean(f, e):
    ok = np.isfinite(f) & np.isfinite(e) & (e > 0)
    if not ok.any():
        return np.nan, np.nan, 0
    w = 1 / e[ok] ** 2
    return float(np.sum(w * f[ok]) / w.sum()), float(1 / np.sqrt(w.sum())), int(ok.sum())


def bin_rows(rows: pd.DataFrame, n: int) -> pd.DataFrame:
    """Inverse-variance means over groups of n adjacent rows."""
    r = rows[np.isfinite(rows.wavelength_nm)].sort_values("wavelength_nm").reset_index(drop=True)
    out = []
    for k in range(0, len(r) - n + 1, n):
        g = r.iloc[k:k + n]
        f, e, m = _ivar_mean(g.flam.values, g.flam_err.values)
        if m:
            w = g.wavelength_nm
            out.append(dict(wavelength_nm=w.mean(), wl_lo=w.min(), wl_hi=w.max(), flam=f, flam_err=e, nrows=m))
    return pd.DataFrame(out)


def bin_wavelength(rows: pd.DataFrame, edges_nm) -> pd.DataFrame:
    """Inverse-variance means in wavelength bins (nm edges); also combines several exposures' rows."""
    edges_nm = np.asarray(edges_nm, float)
    wl = rows.wavelength_nm.values
    out = []
    for lo, hi in zip(edges_nm[:-1], edges_nm[1:]):
        m = (wl >= lo) & (wl < hi)
        f, e, n = _ivar_mean(rows.flam.values[m], rows.flam_err.values[m])
        if n:
            ok = m & np.isfinite(rows.flam.values) & np.isfinite(rows.flam_err.values) & (rows.flam_err.values > 0)
            chi2r = float(np.sum(((rows.flam.values[ok] - f) / rows.flam_err.values[ok]) ** 2) / max(n - 1, 1))
            out.append(dict(wavelength_nm=0.5 * (lo + hi), wl_lo=lo, wl_hi=hi, flam=f, flam_err=e, nrows=n,
                            chi2r=chi2r))
    return pd.DataFrame(out)


def combine(frames: list[FrameSpectrum], edges_nm) -> pd.DataFrame:
    """Inverse-variance combination of several exposures in common wavelength bins."""
    rows = pd.concat([f.rows.assign(obs_id=f.meta.get("obs_id")) for f in frames], ignore_index=True)
    out = bin_wavelength(rows, edges_nm)
    if len(out):
        nfr = []
        for lo, hi in zip(out.wl_lo, out.wl_hi):
            m = rows.wavelength_nm.between(lo, hi, inclusive="left") & np.isfinite(rows.flam)
            nfr.append(rows.obs_id[m].nunique())
        out["nframes"] = nfr
    return out


def default_bins(element: str, width_nm: float | None = None):
    """Bin edges covering the element's useful range."""
    if element.upper() == "PRISM":
        return np.arange(760.0, 1800.0 + 1e-6, width_nm or 25.0)
    return np.arange(1000.0, 1900.0 + 1e-6, width_nm or 25.0)


def to_cgs(df: pd.DataFrame) -> pd.DataFrame:
    """Wavelength in A and f_lambda in erg s^-1 cm^-2 A^-1."""
    out = df.copy()
    out["wavelength_aa"] = out.wavelength_nm * 10
    out["flux"] = out.flam * SI_TO_CGS
    out["flux_err"] = out.flam_err * SI_TO_CGS
    return out
