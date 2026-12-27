"""Per-row optimal extraction of a point source on a slitless trace, and the 2MASS flux tie.

Each detector row of the target's trace is fitted, weighted by ERR, with the cross-dispersion
profile of field stars at the same place along their traces, plus an optional host-galaxy
profile and a linear background. Profiles are normalised to unit sum over the +-box pixels that
define stellar trace fluxes, so fitted amplitudes and the 2MASS tie share one flux scale.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .calib import (
    DEFAULT_TIE,
    ELEMENTS,
    TMASS_AB,
    Absflux,
    FluxTie,
    RowSolution,
    edge_indices,
    load_absflux,
    optmodel_stretch,
    synth_ab,
)
from .cutout import Cutout
from .gdps import MODEL_WAVELENGTHS, wavelength_solution
from .geometry import PRIOR_ROW_PAD, Geometry, box_profile, edge_crossings, isolation, trace_line

GRID = np.arange(-16, 16.001, 0.1)


@dataclass
class CrossProfile:
    """Cross-dispersion profiles in bands along the trace (fraction 0 at the blue edge, 1 at the red)."""

    grid: np.ndarray
    centres: np.ndarray
    profiles: np.ndarray
    nstars: int

    def at(self, frac: float) -> np.ndarray:
        f = float(np.clip(frac, self.centres[0], self.centres[-1]))
        k = int(np.clip(np.searchsorted(self.centres, f) - 1, 0, len(self.centres) - 2)) if len(self.centres) > 1 else 0
        if len(self.centres) == 1:
            return self.profiles[0]
        w = (f - self.centres[k]) / (self.centres[k + 1] - self.centres[k])
        return (1 - w) * self.profiles[k] + w * self.profiles[k + 1]

    def sample(self, frac: float, u) -> np.ndarray:
        return np.interp(u, self.grid, self.at(frac), left=0.0, right=0.0)

    @classmethod
    def gaussian(cls, fwhm: float = 2.0, box: int = 6) -> CrossProfile:
        p = np.exp(-0.5 * (GRID / (fwhm / 2.3548)) ** 2)
        p /= np.interp(np.arange(-box, box + 1), GRID, p).sum()
        return cls(GRID, np.array([0.5]), p[None, :], 0)


def _unit_box(p: np.ndarray, box: int) -> np.ndarray:
    return p / np.interp(np.arange(-box, box + 1), GRID, p).sum()


def cross_profile(cut: Cutout, traces: pd.DataFrame, nbands: int = 5, nstars: int = 15) -> CrossProfile:
    """Stack the de-tilted cross-dispersion profiles of the brightest isolated stars, in nbands bands."""
    el = ELEMENTS[cut.element]
    d = np.where(cut.good(), cut.sci, np.nan)
    ny, nx = d.shape
    t = traces[(traces.isolation < el.isolation[0]) & ~traces.crowded & traces.length.between(*el.length)]
    t = t.sort_values("flux", ascending=False).head(nstars)
    if t.empty:
        return CrossProfile.gaussian(box=el.box)
    per_star = []
    for s in t.itertuples():
        yb, yr = s.y + s.blue, s.y + s.red
        acc = [[] for _ in range(nbands)]
        for r in range(int(np.ceil(min(yb, yr))), int(np.floor(max(yb, yr))) + 1):
            xc = s.x + s.dx + s.tilt * (r - s.y)
            xi = int(np.floor(xc))
            if not (0 <= r < ny) or xi - 16 < 0 or xi + 17 > nx:
                continue
            cols = np.arange(xi - 16, xi + 17)
            v = d[r, cols]
            bg = np.nanmedian(np.r_[d[r, xi - 16:xi - 8], d[r, xi + 9:xi + 17]])
            frac = (r - yb) / (yr - yb)
            acc[min(int(frac * nbands), nbands - 1)].append(np.interp(GRID, cols - xc, v - bg))
        if all(len(a) for a in acc):
            per_star.append([_unit_box(np.nanmean(a, axis=0), el.box) for a in acc])
    if not per_star:
        return CrossProfile.gaussian(box=el.box)
    prof = np.array([_unit_box(p, el.box) for p in np.nanmedian(np.array(per_star), axis=0)])
    return CrossProfile(GRID, (np.arange(nbands) + 0.5) / nbands, prof, len(per_star))


@dataclass
class TracePosition:
    """The target's trace in cutout pixels: x(row) = x_direct + dx + shift + tilt * (row - y_direct)."""

    x_direct: float
    y_direct: float
    dx: float
    tilt: float
    y_blue: float
    y_red: float
    shift: float = 0.0
    refined_bands: int = 0
    locked: bool = False

    def x(self, rows):
        return self.x_direct + self.dx + self.shift + self.tilt * (np.asarray(rows, float) - self.y_direct)

    def frac(self, rows):
        return (np.asarray(rows, float) - self.y_blue) / (self.y_red - self.y_blue)


def predict_trace(cut: Cutout, geom: Geometry) -> TracePosition:
    """Target trace from the star planes. When only one edge plane exists (sparse fields often give no measurable
    red edges), the other edge is placed one table span away using the CRDS optical-model stretch."""
    xabs, yabs = cut.xpix + cut.x0, cut.ypix + cut.y0
    g = geom.at(xabs, yabs)
    el = ELEMENTS[geom.element]
    fin = {k: np.isfinite(g.get(k, np.nan)) for k in ("blue", "red")}
    if fin["blue"] != fin["red"]:
        i_blue, i_red = edge_indices(el.name, geom.detector)
        span = optmodel_stretch(el.name, geom.detector, xabs, yabs) * (i_red - i_blue)
        toward_red = -1.0 if el.blue_up else 1.0
        if fin["blue"]:
            g["red"] = g["blue"] + toward_red * span
        else:
            g["blue"] = g["red"] - toward_red * span
    missing = [k for k in ("dx", "tilt", "blue", "red") if not np.isfinite(g.get(k, np.nan))]
    if missing:
        raise ValueError(f"the star geometry has no {', '.join(missing)} plane to place the target's trace")
    return TracePosition(cut.xpix, cut.ypix, g["dx"], g["tilt"], cut.ypix + g["blue"], cut.ypix + g["red"])


def _design(u, frac, profile: CrossProfile, host, model: str):
    cols = [profile.sample(frac, u)]
    if host is not None and "host" in model:
        cols.append(np.interp(u, host[0], host[1], left=0.0, right=0.0))
    cols.append(np.ones_like(u))
    if "linear" in model:
        cols.append(u / 10.0)
    return np.c_[tuple(cols)]


def _wls(A, d, e):
    W = 1.0 / e
    Aw = A * W[:, None]
    cf, *_ = np.linalg.lstsq(Aw, d * W, rcond=None)
    cov = np.linalg.pinv(Aw.T @ Aw)
    chi2 = float(np.sum((Aw @ cf - d * W) ** 2))
    return cf, cov, chi2


def default_model(host) -> tuple[str, tuple[int, int]]:
    return ("host+linear", (-15, 15)) if host is not None else ("linear", (-12, 12))


def refine_trace(cut: Cutout, pos: TracePosition, profile: CrossProfile, host=None, band: int = 15,
                 max_shift: float = 2.0, step: float = 0.05, min_snr: float = 5.0) -> TracePosition:
    """Fit the target's own trace centre in bands of rows; keep the prediction unless 3 bands detect it.

    The star planes already absorb any WCS offset, so the prediction is good to a fraction of a
    pixel; a fit that runs to max_shift has locked onto a host or neighbour and is ignored.
    """
    model, (lo, hi) = default_model(host)
    good = cut.good()
    shifts, weights = [], []
    r0, r1 = int(min(pos.y_blue, pos.y_red)), int(max(pos.y_blue, pos.y_red))
    for ya in range(max(r0, 0), min(r1, cut.sci.shape[0]) - band + 1, band):
        rows = np.arange(ya, ya + band)
        xc = float(np.mean(pos.x(rows)))
        cols = np.arange(int(round(xc)) + lo - 4, int(round(xc)) + hi + 5)
        if cols[0] < 0 or cols[-1] >= cut.sci.shape[1]:
            continue
        blk = np.where(good[ya:ya + band, cols], cut.sci[ya:ya + band, cols], np.nan)
        prof = np.nanmedian(blk, axis=0)
        err = 1.2533 * np.nanmedian(cut.err[ya:ya + band, cols], axis=0) / np.sqrt(band)
        ok = np.isfinite(prof) & np.isfinite(err) & (err > 0)
        if ok.sum() < 12:
            continue
        best = None
        for s in np.arange(-max_shift, max_shift + step / 2, step):
            u = cols - (xc + s)
            A = _design(u, float(np.mean(pos.frac(rows))), profile, host, model)
            cf, cov, chi2 = _wls(A[ok], prof[ok], err[ok])
            if best is None or chi2 < best[0]:
                best = (chi2, s, cf[0] / np.sqrt(max(cov[0, 0], 1e-30)))
        if best[2] > min_snr:
            shifts.append(best[1])
            weights.append(best[2])
    if len(shifts) >= 3:
        s = float(np.median(shifts))
        if abs(s) < max_shift - 2 * step:
            pos.shift, pos.refined_bands = s, len(shifts)
        else:
            pos.refined_bands = -len(shifts)
    return pos


def lock_trace(cut: Cutout, pos: TracePosition, profile: CrossProfile, host, bands: int = 6, max_shift: float = 1.5,
               step: float = 0.05, min_gain: float = 25.0) -> TracePosition:
    """Place the trace with the host's light and the target's together, for a target too faint to place its own.

    Needs a host profile as sharp as the traces (`host.roman_host_profile`): its offset from the target is then
    known, and a common shift moves both. Kept when it lowers chi2 by min_gain and stays inside max_shift.
    """
    model, (lo, hi) = default_model(host)
    good = cut.good()
    r0, r1 = int(min(pos.y_blue, pos.y_red)), int(max(pos.y_blue, pos.y_red))
    rows = np.arange(max(r0, 0), min(r1, cut.sci.shape[0]))
    shifts = np.arange(-max_shift, max_shift + step / 2, step)
    total, dof = np.zeros(len(shifts)), 0
    for part in np.array_split(rows, bands):
        if len(part) < 5:
            continue
        xc = pos.x(part)
        u0 = np.arange(lo, hi + 1)
        cols = np.round(xc).astype(int)[:, None] + u0
        if cols.min() < 0 or cols.max() >= cut.sci.shape[1]:
            continue
        d = np.where(good[part[:, None], cols], cut.sci[part[:, None], cols], np.nan)
        e = cut.err[part[:, None], cols]
        n = np.isfinite(d).sum(axis=0)
        ok = n > 0.5 * len(part)
        if ok.sum() < 12:
            continue
        mean = np.nanmean(d[:, ok], axis=0)
        err = np.sqrt(np.nanmean(np.where(np.isfinite(d), e**2, np.nan)[:, ok], axis=0) / n[ok])
        u = (cols - xc[:, None]).mean(axis=0)[ok]
        frac = float(np.mean(pos.frac(part)))
        total += [_wls(_design(u - s, frac, profile, host, model), mean, err)[2] for s in shifts]
        dof += ok.sum() - 4
    if dof <= 0:
        return pos
    total /= max(total.min() / dof, 1.0)  # an imperfect host model must not make every shift significant
    k = int(np.argmin(total))
    if total[np.argmin(np.abs(shifts))] - total[k] > min_gain and abs(shifts[k]) < max_shift - 2 * step:
        pos.shift += float(shifts[k])
        pos.locked = True
    return pos


# Positions beside the target (px across the dispersion) where the same fit should find nothing.
NULL_OFFSETS = np.r_[np.arange(-11, -3), np.arange(4, 12)].astype(float)


def null_fluxes(cut: Cutout, pos: TracePosition, profile: CrossProfile, rows: pd.DataFrame, host=None,
                offsets=NULL_OFFSETS) -> dict:
    """Trace flux and error a second point source gets at each offset, with the target and host in the fit.

    Their scatter against the errors measures what the model leaves in the data: a wrong host profile or a
    neighbour's trace gives fluxes many sigma from zero there, and as wrong a flux at the target.
    """
    model, (lo, hi) = default_model(host)
    good = cut.good()
    use = rows[rows.frac.between(0, 1) & np.isfinite(rows.counts)]
    flux, var = np.zeros(len(offsets)), np.zeros(len(offsets))
    for r, frac, chi2r in zip(use.row.values - cut.y0, use.frac.values, use.chi2r.values):
        xc = float(pos.x(r))
        cols = np.arange(int(round(xc)) + lo, int(round(xc)) + hi + 1)
        u = cols - xc
        ok = good[r, cols]
        A = _design(u, frac, profile, host, model)[ok] / cut.err[r, cols][ok, None]
        d = cut.sci[r, cols][ok] / cut.err[r, cols][ok]
        # Regress the rest of the model out of the data and of each trial source (Frisch-Waugh).
        q = np.linalg.qr(A)[0]
        T = np.array([profile.sample(frac, u - o) for o in offsets]).T[ok] / cut.err[r, cols][ok, None]
        T = T - q @ (q.T @ T)
        w = (T**2).sum(axis=0)
        fine = w > 1e-12
        flux[fine] += (T[:, fine] * (d - q @ (q.T @ d))[:, None]).sum(axis=0) / w[fine]
        var[fine] += max(chi2r, 1.0) / w[fine]
    return dict(offsets=list(map(float, offsets)), flux=flux.tolist(), err=np.sqrt(var).tolist())


def extract_rows(cut: Cutout, pos: TracePosition, profile: CrossProfile, rows=None, host=None,
                 model: str | None = None, window: tuple[int, int] | None = None,
                 neg_clip: float | None = 8.0) -> pd.DataFrame:
    """Per-row fit of the target's flux (DN/s in the +-box convention), its error and the fit quality.

    neg_clip: after a first fit, pixels more than neg_clip sigma (scaled by the row's robust residual spread)
    BELOW the model are dropped and the row refitted. L2 frames carry unflagged, strongly negative
    pixels (seen on WFI04 and WFI17; e.g. -1 DN/s against ERR 0.07 on the 2026wpy trace), and one of
    them on the trace core pulls that row's flux far down. The clip is one-sided so that a source
    brighter than the profile model is never trimmed. None turns it off. `nclip` counts dropped pixels.
    """
    el = ELEMENTS[cut.element]
    dmodel, dwin = default_model(host)
    model, (lo, hi) = model or dmodel, window or dwin
    if rows is None:
        pad = 15 if el.name == "PRISM" else 25
        rows = np.arange(int(min(pos.y_blue, pos.y_red)) - pad, int(max(pos.y_blue, pos.y_red)) + pad + 1)
    good = cut.good()
    ny, nx = cut.sci.shape
    out = []
    for r in rows:
        rec = dict(row=int(r) + cut.y0, xc=np.nan, counts=np.nan, counts_err=np.nan, chi2r=np.nan, host=np.nan,
                   frac=float(pos.frac(r)), nclip=0)
        xc = float(pos.x(r))
        cols = np.arange(int(round(xc)) + lo, int(round(xc)) + hi + 1)
        if not (0 <= r < ny) or cols[0] < 0 or cols[-1] >= nx:
            out.append(rec)
            continue
        u = cols - xc
        A = _design(u, rec["frac"], profile, host, model)
        dd, ee = cut.sci[r, cols], cut.err[r, cols]
        ok = good[r, cols] & np.isfinite(A).all(1)
        core = np.abs(u) < 2.5
        if ok.sum() < max(12, A.shape[1] + 4) or not ok[core].all():
            out.append(rec)
            continue
        cf, cov, chi2 = _wls(A[ok], dd[ok], ee[ok])
        chi2r = chi2 / max(ok.sum() - A.shape[1], 1)
        if neg_clip is not None:
            z = (dd - A @ cf) / ee
            # Scale by a robust spread: the outlier itself inflates chi2r and would hide itself.
            z = z / max(1.4826 * float(np.median(np.abs(z[ok]))), 1.0)
            low = ok & (z < -neg_clip)
            if low.any() and (ok & ~low).sum() >= max(12, A.shape[1] + 4):
                ok = ok & ~low
                rec["nclip"] = int(low.sum())
                cf, cov, chi2 = _wls(A[ok], dd[ok], ee[ok])
                chi2r = chi2 / max(ok.sum() - A.shape[1], 1)
        rec.update(xc=xc + cut.x0, counts=cf[0], counts_err=float(np.sqrt(cov[0, 0] * max(chi2r, 1.0))), chi2r=chi2r)
        if host is not None and "host" in model:
            rec["host"] = cf[1]
        out.append(rec)
    return pd.DataFrame(out)


def solve_rows(element: str, detector: str, y_blue: float, y_red: float, fallback: RowSolution | None,
               tolerance: float = 0.05):
    """(solution, source): from measured edges when they are trustworthy, else from the fallback."""
    i_blue, i_red = edge_indices(element, detector)
    n = i_red - i_blue
    if fallback is not None and not (np.isfinite(fallback.stretch) and np.isfinite(fallback.y_ref)):
        fallback = None  # a NaN fallback would silently blank every wavelength
    both = np.isfinite(y_blue) and np.isfinite(y_red)
    if both and (fallback is None or abs(abs(y_red - y_blue) / (fallback.stretch * n) - 1) < tolerance):
        return RowSolution.from_edges(element, detector, y_blue, y_red), "edges"
    if fallback is None:
        return None, "none"
    if np.isfinite(y_red) and abs(y_red - fallback.y_red) < 0.05 * n * fallback.stretch:
        return RowSolution.from_red_edge(element, detector, y_red, fallback.stretch), "red edge"
    if np.isfinite(y_blue) and abs(y_blue - fallback.y_blue) < 0.05 * n * fallback.stretch:
        return fallback.shifted(y_blue - fallback.y_blue), "blue edge"
    return fallback, "geometry"


def geometry_solution(geom: Geometry, xabs: float, yabs: float, y_direct_abs: float | None = None) -> RowSolution:
    """Row solution predicted by the star planes at an absolute position (rows in absolute detector y)."""
    el = ELEMENTS[geom.element]
    i_blue, i_red = edge_indices(el.name, geom.detector)
    g = geom.at(xabs, yabs)
    y = yabs if y_direct_abs is None else y_direct_abs
    blue_ok = geom.n.get("blue", 0) >= 3 and np.isfinite(g["blue"])
    red_ok = geom.n.get("red", 0) >= 3 and np.isfinite(g["red"])
    if blue_ok and red_ok and el.name == "PRISM":
        return RowSolution.from_edges(el.name, geom.detector, y + g["blue"], y + g["red"])
    if red_ok:
        stretch = (abs(g["red"] - g["blue"]) / (i_red - i_blue) if blue_ok
                   else optmodel_stretch(el.name, geom.detector, xabs, yabs))
        return RowSolution.from_red_edge(el.name, geom.detector, y + g["red"], stretch)
    if blue_ok:
        stretch = optmodel_stretch(el.name, geom.detector, xabs, yabs)
        return RowSolution(el.name, geom.detector, y + g["blue"], i_blue, stretch)
    raise ValueError("the star geometry has no edge planes")


def tie_2mass(cut: Cutout, tm: pd.DataFrame, xs, ys, geom: Geometry, table: Absflux | None = None,
              jmax: float = 15.8) -> tuple[FluxTie, pd.DataFrame]:
    """Synthetic J and H of 2MASS stars' traces against their catalogue magnitudes.

    tm: 2MASS rows (j_m, h_m, ph_qual) matching the cutout positions xs, ys. Wavelengths follow
    the target's: the model's when `geom` has a prior and the element takes model wavelengths
    (`gdps.MODEL_WAVELENGTHS`), else each star's own edges. Falls back to the
    element's typical offsets (DEFAULT_TIE) when no star qualifies.
    """
    el = ELEMENTS[cut.element]
    table = table or load_absflux(el.name, cut.detector)
    d = np.where(cut.good(), cut.sci, np.nan)
    ny, nx = d.shape
    res = []
    for r, x, y in zip(tm.itertuples(), xs, ys):
        if not (np.isfinite(x) and np.isfinite(y)) or r.j_m > jmax or str(r.ph_qual)[:2] not in ("AA", "AB", "BA"):
            continue
        g = geom.at(x + cut.x0, y + cut.y0)
        w0, w1 = el.rows
        if geom.prior is not None and np.isfinite(g["blue"] + g["red"]):
            # Bottom-row prism traces end past el.rows; the planes know where.
            w0, w1 = min(g["blue"], g["red"]) - PRIOR_ROW_PAD, max(g["blue"], g["red"]) + PRIOR_ROW_PAD
        r0, r1 = max(int(y + w0), 0), min(int(y + w1), ny)
        if r1 - r0 < 0.6 * (w1 - w0):
            continue
        rows = np.arange(r0, r1)
        line = trace_line(d, x + g["dx"], rows, half=6)
        if line is None or not (0 < np.polyval(line, y) < nx):
            continue
        iso = isolation(d, line, rows)
        if not iso < el.isolation[1]:
            continue
        prof = box_profile(d, line, rows, el.box)
        if geom.prior is not None and el.name in MODEL_WAVELENGTHS:
            sol, src, _ = wavelength_solution(geom, x + cut.x0, y + cut.y0)
        else:
            top, bot = edge_crossings(prof, rows, el)
            yb, yr = (top, bot) if el.blue_up else (bot, top)
            fb = geometry_solution(geom, x + cut.x0, y + cut.y0)
            sol, src = solve_rows(el.name, cut.detector, yb + cut.y0, yr + cut.y0, fb)
        if sol is None:
            continue
        wl, sens = sol.evaluate(rows + cut.y0, table)
        flam = prof / sens
        J, H = synth_ab(wl, flam, "J"), synth_ab(wl, flam, "H")
        res.append(dict(x=x + cut.x0, y=y + cut.y0, j_m=r.j_m, h_m=r.h_m, ph_qual=r.ph_qual, isolation=iso, edges=src,
                        J_trace=J, H_trace=H, dJ=J - (r.j_m + TMASS_AB["J"]), dH=H - (r.h_m + TMASS_AB["H"])))
    t = pd.DataFrame(res)
    dJ, dH = (t.dJ.dropna(), t.dH.dropna()) if len(t) else (pd.Series(dtype=float), pd.Series(dtype=float))
    if len(dJ) + len(dH) == 0:
        return DEFAULT_TIE[el.name], t
    # Trace fainter than 2MASS by dJ means fluxes are multiplied by 10^(0.4 dJ).
    dflt = DEFAULT_TIE[el.name]
    tie = FluxTie(float(np.median(dJ)) if len(dJ) else dflt.dJ, float(np.median(dH)) if len(dH) else dflt.dH,
                  float(np.std(dJ) / np.sqrt(len(dJ))) if len(dJ) > 1 else np.nan,
                  float(np.std(dH) / np.sqrt(len(dH))) if len(dH) > 1 else np.nan, len(t), "2MASS")
    return tie, t
