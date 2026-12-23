"""Trace geometry from field stars: where a source's first-order trace lies, how it tilts and where it starts and ends.

Each star's trace is located near its direct-image position, and the x offset, tilt and
half-plateau edge rows are fitted as planes in absolute detector (x, y). The target's trace is
then predicted from the planes at its own position.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.ndimage import median_filter

from .calib import ELEMENTS, Element
from .cutout import Cutout

BAND = 25  # rows per centroid band when tracing a star


def _column_profile(d: np.ndarray, x: float, y: float, el: Element, centre: float = 0.0, window=None,
                    search=None):
    """Trace-window signal versus x offset from x + centre for one star, in units of its own scatter.

    `window` (rows about y) and `search` (x offsets) default to the element's; NaN off the cutout.
    """
    lo, hi = search or el.dx_search
    w0, w1 = window if window is not None else el.rows
    if not np.isfinite(w0 + w1 + centre):
        return None
    ny, nx = d.shape
    r0, r1 = max(int(y) + int(w0), 0), min(int(y) + int(w1), ny)
    if r1 - r0 < 0.5 * (w1 - w0):
        return None
    cols = np.arange(int(round(x + centre)) + lo, int(round(x + centre)) + hi + 1)
    inside = (cols >= 0) & (cols < nx)
    if inside.sum() < 0.5 * len(cols):
        return None
    s = d[r0:r1, cols[inside]]
    # A median over rows keeps a trace (most of the window) and drops compact zeroth orders and spikes.
    p = np.full(len(cols), np.nan)
    p[inside] = np.nanmedian(s - np.nanmedian(s, axis=1, keepdims=True), axis=0)
    mad = 1.4826 * np.nanmedian(np.abs(p - np.nanmedian(p)))
    if not (np.isfinite(mad) and mad > 0):
        return None
    return (p - np.nanmedian(p)) / mad


SLOPES = np.arange(-0.03, 0.0301, 0.001)


def seed_dx(d: np.ndarray, xs, ys, el: Element, x0: int = 0, slopes=SLOPES, centre=None, windows=None,
            search=None):
    """Trace x offset as a + b * (x_abs - 2044.5): the line (a, b) along which stars' column profiles stack best.

    With per-star `centre` (predicted offsets) and row `windows`, (a, b) is the correction to the
    prediction, searched over `search`.
    """
    lo, hi = search or el.dx_search
    profs, xa = [], []
    for k, (x, y) in enumerate(zip(xs, ys)):
        p = _column_profile(d, x, y, el, 0.0 if centre is None else centre[k],
                            None if windows is None else windows[k], search)
        if p is not None:
            profs.append(np.clip(np.nan_to_num(p), 0, 20))
            xa.append(x + x0 - 2044.5)
    if len(profs) < 3:
        return None
    profs, xa = np.array(profs), np.array(xa)
    offs = np.arange(lo, hi + 1)
    best = (-np.inf, 0.0, 0.0)
    for b in slopes:
        idx = np.rint(offs[None, :] + b * xa[:, None]).astype(int) - lo
        ok = (idx >= 0) & (idx < profs.shape[1])
        score = np.where(ok, np.take_along_axis(profs, np.clip(idx, 0, profs.shape[1] - 1), axis=1), 0).sum(0)
        k = int(np.argmax(score))
        if score[k] > best[0]:
            best = (score[k], float(offs[k]), float(b))
    return best[1], best[2]


def trace_line(d: np.ndarray, xc: float, rows: np.ndarray, half: int = 8, nsig: float = 6.0):
    """Linear fit x = c0 * row + c1 to the centroid of a trace near column xc, or None."""
    ny, nx = d.shape
    lo, hi = int(round(xc)) - half, int(round(xc)) + half + 1
    if lo < 0 or hi > nx:
        return None
    pts = []
    for ya in range(max(rows[0], 0), min(rows[-1], ny) - BAND, BAND):
        pr = np.nanmedian(d[ya:ya + BAND, lo:hi], axis=0)
        if np.isfinite(pr).sum() < half:
            continue
        pr = np.nan_to_num(pr - np.nanmedian(pr))
        i = int(np.argmax(pr))
        mad = 1.4826 * np.median(np.abs(pr - np.median(pr)))
        if 2 <= i < len(pr) - 2 and pr[i] > nsig * max(mad, 1e-6):
            s = np.clip(pr[i - 2:i + 3], 0, None)
            pts.append((ya + BAND / 2, lo + i - 2 + (np.arange(5) * s).sum() / s.sum()))
    pts = np.array(pts)
    if len(pts) < 4:
        return None
    k = np.abs(pts[:, 1] - np.median(pts[:, 1])) < 3
    if k.sum() < 4:
        return None
    c = np.polyfit(pts[k, 0], pts[k, 1], 1)
    for _ in range(3):
        k = np.abs(pts[:, 1] - np.polyval(c, pts[:, 0])) < 1.0
        if k.sum() < 4:
            return None
        c = np.polyfit(pts[k, 0], pts[k, 1], 1)
    return c


def box_profile(d: np.ndarray, line, rows: np.ndarray, half: int = 6, side=(8, 16)) -> np.ndarray:
    """Counts per row in a +-half box on the trace, minus the median of side bands side[0]..side[1] px out."""
    out = np.full(len(rows), np.nan)
    ny, nx = d.shape
    for k, r in enumerate(rows):
        x = int(round(np.polyval(line, r)))
        if not (0 <= r < ny) or x - side[1] < 0 or x + side[1] + 1 > nx:
            continue
        bg = np.nanmedian(np.r_[d[r, x - side[1]:x - side[0]], d[r, x + side[0] + 1:x + side[1] + 1]])
        out[k] = np.nansum(d[r, x - half:x + half + 1]) - (2 * half + 1) * bg
    return out


def edge_crossings(prof: np.ndarray, rows: np.ndarray, el: Element):
    """Rows (top, bottom) where the trace falls to half its plateau level; NaN where not found."""
    pr = median_filter(np.nan_to_num(prof), el.smooth)
    if not np.any(pr > 0):
        return np.nan, np.nan
    on = np.where(pr > 0.2 * np.nanmax(pr))[0]
    a, b = el.plateau

    def cross(i_from, step, plateau):
        if not np.isfinite(plateau) or plateau <= 0:
            return np.nan
        i = i_from
        while 0 <= i < len(pr) and 0 <= i - step < len(pr):
            if pr[i] < plateau / 2:
                j = i - step
                if pr[j] == pr[i]:
                    return float(rows[i])
                return rows[j] + (pr[j] - plateau / 2) / (pr[j] - pr[i]) * (rows[i] - rows[j])
            i += step
        return np.nan

    top, bot = on.max(), on.min()
    yt = cross(top - a, 1, np.median(pr[max(top - b, 0):max(top - a, 1)])) if top < len(pr) - 3 else np.nan
    yb = cross(bot + a, -1, np.median(pr[bot + a:bot + b])) if bot > 2 else np.nan
    return yt, yb


def isolation(d: np.ndarray, line, rows: np.ndarray) -> float:
    """Brightest side column (10-16 px out) relative to the trace peak, median over the trace rows."""
    ny, nx = d.shape
    rr = rows[(rows >= 0) & (rows < ny)]
    xt = np.rint(np.polyval(line, rr)).astype(int)
    ok = (xt - 16 >= 0) & (xt + 17 <= nx)
    if ok.sum() < 10:
        return np.nan
    # Columns follow the tilted trace, which can move tens of pixels along a grism trace.
    strip = d[rr[ok][:, None], xt[ok][:, None] + np.arange(-16, 17)[None, :]]
    side = np.nanmedian(strip, axis=0)
    side = side - np.nanmedian(np.r_[side[:4], side[-4:]])
    peak = np.nanmax(side[13:20])
    return float(np.nanmax(np.r_[side[:7], side[-7:]]) / peak) if peak > 0 else np.nan


# A pointing jump during the exposure repeats every source at one offset. Second images seen
# in flight data sit 3-6 px across the dispersion at 41-95% of the first; on clean frames the
# profile 3 px out is 0.05-0.13 of the peak.
DOUBLED = 0.2
_DOUBLING_HALF = 24


def _star_cross_profile(d: np.ndarray, row, el: Element, half: int = _DOUBLING_HALF):
    """Peak-normalised profile across one star's trace, median over the middle 60% of its rows."""
    lo, hi = el.rows
    if np.isfinite(row.blue) and np.isfinite(row.red):
        lo, hi = sorted((row.blue, row.red))
    ny, nx = d.shape
    rr = np.arange(max(int(row.y + lo + 0.2 * (hi - lo)), 0), min(int(row.y + lo + 0.8 * (hi - lo)), ny))
    xt = np.rint(row.x + row.dx + row.tilt * (rr - row.y)).astype(int)
    ok = (xt - half >= 0) & (xt + half + 1 <= nx)
    if ok.sum() < 10:
        return None
    u = np.arange(-half, half + 1)
    p = np.nanmedian(d[rr[ok][:, None], xt[ok][:, None] + u[None, :]], axis=0)
    p = p - np.nanmedian(np.r_[p[:3], p[-3:]])
    peak = np.nanmax(p[half - 2:half + 3])
    return p / peak if peak > 0 else None


def doubling(cut: Cutout, traces: pd.DataFrame, element: str | None = None, per_star: bool = False) -> dict:
    """How strongly the stars' traces are repeated across the dispersion.

    `second` is the median over uncrowded stars of each profile's highest point 3-21 px from the
    trace, relative to its peak; `offset` is where the stacked profile peaks in that range and
    `width` the median rms width of the central +-6 px. `separate` says most stars' profiles rise
    again there; when they only fall away from the trace, a high `second` means blurred traces. A copy
    along the dispersion, or one under 3 px across it, does not show here. per_star adds
    `seconds`, each star's value.
    """
    el = ELEMENTS[(element or cut.element).upper()]
    out = dict(n=0, second=np.nan, offset=None, width=np.nan, separate=False,
               **({"seconds": np.zeros(0)} if per_star else {}))
    if traces.empty:
        return out
    d = np.where(cut.good(), cut.sci, np.nan)
    profs = [p for _, r in traces[~traces.crowded].iterrows() if (p := _star_cross_profile(d, r, el)) is not None]
    if not profs:
        return out
    profs = np.array(profs)
    u = np.arange(-_DOUBLING_HALF, _DOUBLING_HALF + 1)
    side = (np.abs(u) >= 3) & (np.abs(u) <= _DOUBLING_HALF - 3)
    core = np.clip(profs, 0, None) * (np.abs(u) <= 6)
    mu = (core * u).sum(1) / core.sum(1)
    width = np.sqrt((core * (u - mu[:, None]) ** 2).sum(1) / core.sum(1))
    stack = np.nanmedian(profs, axis=0)
    seconds = np.nanmax(profs[:, side], axis=1)
    offset = int(u[side][np.nanargmax(stack[side])])
    # Star by star, since the stack smooths over second images at slightly different offsets.
    peaks = np.where(side, np.nan_to_num(profs, nan=-np.inf), -np.inf).argmax(1)
    star = np.arange(len(profs))
    apart = profs[star, peaks] > profs[star, peaks - np.sign(u[peaks])]
    out = dict(n=len(profs), second=float(np.nanmedian(seconds)), offset=offset, width=float(np.nanmedian(width)),
               separate=bool(apart.mean() > 0.5))
    return dict(out, seconds=seconds) if per_star else out


# With a GDPS prior: x offsets searched about the prediction, and rows read past the predicted edges.
PRIOR_DX_SEARCH = (-20, 20)
PRIOR_ROW_PAD = 60


def star_traces(cut: Cutout, xs, ys, element: str | None = None, mags=None, isolation_mag: float = 2.5,
                prior=None) -> pd.DataFrame:
    """Trace offset, tilt and edges of every star whose trace window lies in the cutout.

    xs, ys: direct positions in cutout pixels. mags, if given, also flag stars with a brighter
    (or less than `isolation_mag` fainter) neighbour whose trace could overlap. The x offset
    drifts by tens of pixels across a detector, so a first pass seeded by `seed_dx` feeds a
    plane that places the search window for the second.

    prior: a `gdps.TracePrior`. Each star is then searched within `PRIOR_DX_SEARCH` of its
    predicted offset and over its predicted edges +- `PRIOR_ROW_PAD` rows, and the predictions
    are kept as `prior_*` columns for `fit_geometry`.
    """
    el = ELEMENTS[(element or cut.element).upper()]
    d = np.where(cut.good(), cut.sci, np.nan)
    ny, nx = d.shape
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    mags = np.full(len(xs), np.nan) if mags is None else np.asarray(mags, float)
    inside = np.where((xs >= 0) & (xs < nx) & (ys >= 0) & (ys < ny))[0]
    bright = inside[np.argsort(np.nan_to_num(mags[inside], nan=99))[:80]]
    if prior is not None:
        p = prior.at(xs + cut.x0, ys + cut.y0)
        lo, hi = np.minimum(p["blue"], p["red"]), np.maximum(p["blue"], p["red"])
        windows = np.c_[lo - PRIOR_ROW_PAD, hi + PRIOR_ROW_PAD]
        seed = seed_dx(d, xs[bright], ys[bright], el, cut.x0, slopes=(0.0,), centre=p["dx"][bright],
                       windows=windows[bright], search=PRIOR_DX_SEARCH) or (0.0, 0.0)
        base = p["dx"]
    else:
        windows, base = None, np.zeros(len(xs))
        seed = seed_dx(d, xs[bright], ys[bright], el, cut.x0)
        if seed is None:
            return pd.DataFrame()
    t = _measure(d, xs, ys, mags, base + seed[0] + seed[1] * (xs + cut.x0 - 2044.5), el, isolation_mag, windows)
    good = t[(t.isolation < 0.1) & ~t.crowded] if len(t) else t
    if len(good) >= 4:
        k = good["index"].values
        c, _, _ = _plane(good.x.values + cut.x0, good.y.values + cut.y0, good.dx.values - base[k], min_n=4)
        pred = base + c[0] + c[1] * (xs + cut.x0 - 2044.5) + c[2] * (ys + cut.y0 - 2044.5)
        t = _measure(d, xs, ys, mags, pred, el, isolation_mag, windows)
    if len(t):
        t["xabs"], t["yabs"] = t.x + cut.x0, t.y + cut.y0
        if prior is not None:
            for key in ("dx", "tilt", "blue", "red"):
                t[f"prior_{key}"] = p[key][t["index"].values]
    return t


def _measure(d, xs, ys, mags, dx_pred, el: Element, isolation_mag: float, windows=None) -> pd.DataFrame:
    ny, nx = d.shape
    rows_len = el.rows[1] - el.rows[0]
    res = []
    for k, (x, y, m, dxp) in enumerate(zip(xs, ys, mags, dx_pred)):
        w0, w1 = windows[k] if windows is not None else el.rows
        if not np.isfinite(w0 + w1 + dxp):
            continue
        r0, r1 = max(int(y) + int(w0), 0), min(int(y) + int(w1), ny)
        # Clipped windows still give the offset and tilt; edge_crossings rejects a truncated edge.
        if r1 - r0 < 0.6 * (w1 - w0) or not (20 <= x + dxp < nx - 20):
            continue
        crowded = False
        if np.isfinite(m):
            near = (np.abs(xs - x) < 25) & (np.abs(ys - y) < rows_len) & (mags < m + isolation_mag)
            crowded = bool(near.sum() > 1)
        rows = np.arange(r0, r1)
        line = trace_line(d, x + dxp, rows)
        if line is None:
            continue
        prof = box_profile(d, line, rows, el.box)
        top, bot = edge_crossings(prof, rows, el)
        blue, red = (top, bot) if el.blue_up else (bot, top)
        res.append(dict(index=k, x=x, y=y, mag=m, dx=float(np.polyval(line, y) - x), tilt=float(line[0]),
                        blue=blue - y, red=red - y, length=abs(top - bot), flux=float(np.nansum(prof)),
                        isolation=isolation(d, line, rows), crowded=crowded))
    return pd.DataFrame(res)


def _plane(x, y, v, clip: float = 3.0, min_n: int = 6):
    """Clipped least-squares plane v = a + b x + c y (constant when there are few points), with rms and n."""
    ok = np.isfinite(v)
    x, y, v = x[ok], y[ok], v[ok]
    if len(v) == 0:
        return np.array([np.nan, 0.0, 0.0]), np.nan, 0
    if len(v) < min_n:
        med = np.median(v)
        return np.array([med, 0.0, 0.0]), float(np.std(v)) if len(v) > 1 else np.nan, len(v)
    keep = np.ones(len(v), bool)
    for _ in range(4):
        A = np.c_[np.ones(keep.sum()), x[keep] - 2044.5, y[keep] - 2044.5]
        c, *_ = np.linalg.lstsq(A, v[keep], rcond=None)
        r = v - (c[0] + c[1] * (x - 2044.5) + c[2] * (y - 2044.5))
        rms = 1.4826 * np.median(np.abs(r[keep]))
        new = np.abs(r) < clip * max(rms, 1e-3)
        if new.sum() < min_n or np.array_equal(new, keep):
            break
        keep = new
    return c, float(np.std(r[keep])), int(keep.sum())


@dataclass
class Geometry:
    """Planes in absolute detector (x, y) for the trace x offset, tilt and edge rows relative to the direct row.

    With a `prior` (`gdps.TracePrior`) the planes hold measured minus predicted, and `at` adds the
    prediction back.
    """

    element: str
    detector: str
    coef: dict = field(default_factory=dict)
    rms: dict = field(default_factory=dict)
    n: dict = field(default_factory=dict)
    prior: object | None = None

    def at(self, xabs: float, yabs: float) -> dict:
        g = {k: float(c[0] + c[1] * (xabs - 2044.5) + c[2] * (yabs - 2044.5)) for k, c in self.coef.items()}
        if self.prior is not None:
            p = self.prior.at(xabs, yabs)
            g = {k: v + float(p[k][0]) for k, v in g.items()}
        return g

    def summary(self) -> dict:
        out = {k: dict(n=self.n[k], rms=round(self.rms[k], 4) if np.isfinite(self.rms[k]) else None)
               for k in self.coef}
        if self.prior is not None:
            for k, c in self.coef.items():
                out[k]["offset"] = round(float(c[0]), 4)
        return out


def fit_geometry(traces: pd.DataFrame, element: str, detector: str, prior=None) -> Geometry:
    """Fit the trace planes to isolated stars with plausible lengths (relative to the prior, if given)."""
    el = ELEMENTS[element.upper()]
    if traces.empty:
        raise ValueError("no star traces to fit the geometry")
    t = traces[(traces.isolation < el.isolation[1]) & ~traces.crowded]
    if t.empty:
        # A pointing jump during the exposure doubles every star, so none is isolated.
        raise ValueError(f"none of the {len(traces)} star traces is isolated (a doubled or crowded frame?)")
    # One measured edge is still useful (grism blue edges are often lost in the noise).
    good_len = t.length.between(*el.length) | t.length.isna()
    g = Geometry(element.upper(), detector.upper(), prior=prior)
    for key, sel in (("dx", t), ("tilt", t), ("blue", t[good_len]), ("red", t[good_len])):
        v = sel[key].values - (sel[f"prior_{key}"].values if prior is not None else 0.0)
        g.coef[key], g.rms[key], g.n[key] = _plane(sel.xabs.values, sel.yabs.values, v)
        if prior is not None and g.n[key] == 0:
            g.coef[key] = np.zeros(3)
    return g
