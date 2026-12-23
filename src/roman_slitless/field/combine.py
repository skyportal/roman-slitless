"""Per-source f_lambda on a 1 nm grid, inverse-variance combined over a field's frames.

Rows map to wavelength through each source's GDPS y(lambda), shifted by ROW_SHIFT rows: DESI
Halpha+[NII] and [OIII] centroids in program 1042 (cal 1.2) put the GDPS rows that far red. Counts
become f_lambda with the GDPS in-flight sensitivity. Flux is in 1e-19 erg/s/cm^2/A and is not
corrected for the box's loss (lines.aperture_correction).
"""

from __future__ import annotations

import logging
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from .. import gdps

GRID = np.arange(1000.0, 1930.0 + 0.5, 1.0)  # nm
ROW_SHIFT = 0.55
TO_CGS = 100.0 * 1e19  # W m^-2 nm^-1 -> 1e-19 erg s^-1 cm^-2 A^-1
MIN_SENS = 0.05  # of the detector's peak sensitivity
MAX_GAP = 1.5  # nm; grid points farther than this from a good row stay empty
MIN_POINTS = 50

log = logging.getLogger(__name__)


def frame_spectrum(row0, counts, var, ty, lam_um, detector, row_shift=ROW_SHIFT, grid=GRID):
    """f_lambda and its error on `grid` from one frame's per-row counts, or None when under MIN_POINTS rows are good.

    Also returns the wavelength of each row, for resampling row flags onto the grid.
    """
    wl_t, sens_t = gdps.absflux(detector)
    step_t = np.gradient(wl_t)
    rows = np.arange(row0, row0 + len(counts)) - row_shift
    lam = np.interp(rows, ty, lam_um * 1000.0, left=np.nan, right=np.nan)
    dlam = np.gradient(lam) if len(lam) > 1 else np.full_like(lam, np.nan)
    sens = np.interp(lam, wl_t, sens_t, left=np.nan, right=np.nan) * dlam / np.interp(lam, wl_t, step_t)
    sens = np.where(sens > MIN_SENS * sens_t.max(), sens, np.nan)
    fl, er = counts / sens * TO_CGS, np.sqrt(var) / sens * TO_CGS
    bad = ~np.isfinite(fl) | ~np.isfinite(er) | ~np.isfinite(lam)
    if (~bad).sum() < MIN_POINTS:
        return None
    o = np.argsort(np.where(bad, np.inf, lam))
    o = o[~bad[o]]
    lo = lam[o]
    F, E = np.full(len(grid), np.nan), np.full(len(grid), np.nan)
    g = (grid >= lo[0]) & (grid <= lo[-1])
    F[g], E[g] = np.interp(grid[g], lo, fl[o]), np.interp(grid[g], lo, er[o])
    j = np.clip(np.searchsorted(lo, grid), 1, len(lo) - 1)
    gap = np.minimum(np.abs(grid - lo[j - 1]), np.abs(lo[j] - grid))
    F[gap > MAX_GAP], E[gap > MAX_GAP] = np.nan, np.nan
    return F, E, lam


def _on_grid(lam, v, grid):
    ok = np.isfinite(lam)
    o = np.argsort(lam[ok])
    return np.interp(grid, lam[ok][o], v[ok][o].astype(float), left=0, right=0)


def stack(F, E):
    """Inverse-variance mean over frames (rows of F, E); with three or more, single-frame outliers drop out."""
    w = np.where(np.isfinite(F) & np.isfinite(E) & (E > 0), 1 / np.where(E > 0, E, 1) ** 2, 0)
    if len(F) >= 3:
        with np.errstate(invalid="ignore"):
            med = np.nanmedian(np.where(w > 0, F, np.nan), 0)
            out = ((w > 0).sum(0) >= 3) & (np.abs(F - med) > np.maximum(5 * E, 0.3 * np.abs(med)))
        w = np.where(out, 0, w)
    ws = w.sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        flux = np.where(ws > 0, (np.nan_to_num(F) * w).sum(0) / ws, np.nan)
        err = np.where(ws > 0, 1 / np.sqrt(ws), np.nan)
    return flux, err, (w > 0).sum(0)


def _frame_files(field: Path) -> list[Path]:
    return [f for f in sorted((Path(field) / "frames").glob("*.npz")) if not f.name.endswith(".part.npz")]


def _nothing_to_combine(field: Path, nframes: int, refused: dict) -> str:
    if not nframes:
        return f"{Path(field) / 'frames'} has no frames; run `roman-slitless field extract` first"
    why = [f"{n} refused: {r}" for r, n in Counter(refused.values()).most_common()]
    if nframes > len(refused):
        why.append(f"{nframes - len(refused)} without a source")
    return f"none of the {nframes} frames in {field} has a spectrum to combine ({'; '.join(why)})"


def _chunks(ids, nspec, grid, max_gb: float) -> list[np.ndarray]:
    """Consecutive runs of ids whose per-frame spectra fit in max_gb at once."""
    size = nspec * len(grid) * 25.0  # float64 flux, error and overlap plus a flag per grid point
    edges = np.searchsorted(np.cumsum(size), np.arange(1, int(size.sum() // (max_gb * 1e9)) + 1) * max_gb * 1e9)
    return [c for c in np.split(ids, edges) if len(c)]


def combine(field: Path, row_shift: float = ROW_SHIFT, grid=GRID, max_gb: float = 4.0) -> dict:
    """spectra.npz arrays: id, grid, flux, err, nexp, zeroth, overlap, half and the frames used per source.

    Sources are combined in chunks that hold at most max_gb of per-frame spectra, reading the frames once per chunk.
    """
    files, refused, nspec = [], {}, {}
    for f in _frame_files(field):
        with np.load(f, allow_pickle=True) as z:
            if "refused" in z.files and str(z["refused"]):
                refused[f.stem] = str(z["refused"])
                continue
            for sid in z["table"]["id"]:
                nspec[int(sid)] = nspec.get(int(sid), 0) + 1
        files.append(f)
    if not nspec:
        raise ValueError(_nothing_to_combine(field, len(files) + len(refused), refused))
    ids = np.array(sorted(nspec), dtype=np.int64)
    n = len(grid)
    out = dict(id=ids, grid=grid, flux=np.full((len(ids), n), np.nan, np.float32),
               err=np.full((len(ids), n), np.nan, np.float32), nexp=np.zeros((len(ids), n), np.uint8),
               zeroth=np.zeros((len(ids), n), bool), overlap=np.zeros((len(ids), n), np.float32),
               half=np.zeros(len(ids), np.uint8), row_shift=row_shift)
    frames = np.full(len(ids), "", dtype=object)
    pos = {sid: i for i, sid in enumerate(ids)}
    chunks = _chunks(ids, np.array([nspec[i] for i in ids]), grid, max_gb)
    for chunk in chunks:
        lo, hi = chunk[0], chunk[-1]
        src = {}
        for f in files:
            z = np.load(f, allow_pickle=True)
            t = pd.DataFrame(z["table"])
            sel = (t.id.values >= lo) & (t.id.values <= hi)
            if not sel.any():
                continue
            counts, var, ty, zf, of = z["counts"], z["var"], z["ty"], z["zeroth"], z["overlap"]
            start = np.r_[0, np.cumsum(t.nrow.values)[:-1]]
            for k in np.where(sel)[0]:
                r = t.iloc[k]
                sl = slice(start[k], start[k] + r.nrow)
                res = frame_spectrum(r.row0, counts[sl].astype(float), var[sl].astype(float), ty[k].astype(float),
                                     z["lam"], r.detector, row_shift, grid)
                if res is None or not np.isfinite(res[2]).any():
                    continue
                F, E, lam = res
                flags = _on_grid(lam, zf[sl], grid) > 0, _on_grid(lam, of[sl], grid)
                src.setdefault(int(r.id), []).append((F, E, *flags, r.obs_id, r.half))
        for sid, s in src.items():
            i = pos[sid]
            F, E = np.array([v[0] for v in s], float), np.array([v[1] for v in s], float)
            out["flux"][i], out["err"][i], out["nexp"][i] = stack(F, E)
            out["zeroth"][i] = np.array([v[2] for v in s]).any(0)
            out["overlap"][i] = np.array([v[3] for v in s]).max(0)
            out["half"][i] = s[0][5]
            frames[i] = ",".join(v[4] for v in s)
    # Sources whose every frame spectrum was empty.
    keep = np.array([bool(v) for v in frames])
    for k in ("id", "flux", "err", "nexp", "zeroth", "overlap", "half"):
        out[k] = out[k][keep]
    out["frames"] = frames[keep].astype(str)
    out["refused"] = np.array([f"{k}: {v}" for k, v in sorted(refused.items())])
    log.info("%d sources in %d chunks; %d frames refused", keep.sum(), len(chunks), len(refused))
    return out


def run(field: Path, row_shift: float = ROW_SHIFT, max_gb: float = 4.0) -> int:
    out = combine(field, row_shift, max_gb=max_gb)
    np.savez_compressed(Path(field) / "spectra.npz", **out)
    return len(out["id"])
