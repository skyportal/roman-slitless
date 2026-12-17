"""Box extraction of every catalogued source's first-order trace on one grism frame, placed with GDPS.

GDPS predicts each source's first- and zeroth-order traces from the pointing; planes fitted to
Gaia stars' measured-minus-GDPS offsets correct them. x shifts by the stars' x plane. Rows shift
by the red-edge plane when it is well measured (the blue-edge plane otherwise): cal 1.0.x
pointings put traces 11-28 rows off, and some cal 1.2 exposures (1088) 4-18 rows, varying from
exposure to exposure. Well-pointed frames measure 0 +- 2 rows, and shifting those by their
edge noise blurs the stacked lines, so absolute (cal >= 1.2) pointings shift only beyond
EDGE_SHIFT rows. DESI lines then land within ~2 nm on both kinds of frame (1022, 1042). A cal
1.0.x frame with no well-measured edge is refused.

Contamination: zeroth orders of sources brighter than ZMAG_MASK are masked (they are compact
blobs near the red end of GDPS's zeroth-order streak, too uneven to model), more widely for
brighter sources. Every source's first order is painted from its own smoothed extraction, capped
at PHOT_CAP times what its photometry predicts (photometry alone where saturation empties the
extraction), and each source is re-extracted after subtracting the other sources' models,
NPASS - 1 times. Pixels are masked where that model exceeds CONTAM_SIGMA times the pixel error,
or where the frame, median-smoothed over 31 rows along the dispersion, is brighter than BRIGHT_T
and the source's own model explains less than half of it (bright-star halos, uncatalogued
sources). Rows whose two side bands disagree by more than SIDE_SIGMA are dropped. Each row's sum
is corrected for missing pixels by the source profile. Box half-width follows the source size.

Without the masks, the same line search on negated spectra finds as many lines as on the real ones.
"""

from __future__ import annotations

import logging
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import erf

from .. import gdps
from ..cutout import Cutout
from ..geometry import DOUBLED, doubling, fit_geometry, star_traces
from ..mast import parse_polygon
from .imaging import PIVOT

LAM = np.linspace(0.96, 1.97, 203)  # um, where GDPS traces are evaluated
LAM_BLUE, LAM_RED = 1.0000, 1.9177  # um, span of the zeroth-order model
ZMAG_MASK = 23.5  # z (AB) of sources whose zeroth orders are masked
BAND_NM = {"mag_z": 920.0, "mag_w1": 3400.0, **{f"mag_{b.lower()}": v for b, v in PIVOT.items()}}
ZEROTH_PAD = (2, 8)  # x, y margins (px) about a predicted zeroth-order streak, grown for sources brighter than z = 20
PHOT_CAP = 4.0
BRIGHT_T = 0.04  # DN/s per pixel, about 3.5 sigma of a 31-row median
SIDE_SIGMA = 5.0
CONTAM_SIGMA = 2.0
MIN_PROFILE = 0.75  # least profile fraction of good box pixels for a row
PIX = 0.11  # arcsec
NPASS = 3
SMOOTH_ROWS = 41
SIDE = (3, 11)  # side bands from w + SIDE[0] to w + SIDE[1] px
MIN_ROWS = 30
MIN_STARS = 10  # Gaia traces on the x plane needed to trust the pointing
EDGE_STARS = 8  # stars on an edge plane used to shift the rows
EDGE_RMS = 4.0  # rows; edge planes scattered more than this are blends, not pointing
EDGE_SHIFT = 3.0  # rows of edge offset beyond which an absolute pointing is shifted

log = logging.getLogger(__name__)


def near_polygon(cat: pd.DataFrame, poly: np.ndarray, margin: float = 0.02) -> pd.DataFrame:
    """Rows within `margin` deg of a detector footprint's bounding box (keeps the SIP inversion near its fit)."""
    cosd = np.cos(np.deg2rad(poly[:, 1].mean()))
    dra = (cat.ra.values - poly[:, 0].mean() + 180) % 360 - 180
    half = np.abs((poly[:, 0] - poly[:, 0].mean() + 180) % 360 - 180).max()
    keep = (np.abs(dra) < half + margin / cosd) & cat.dec.between(poly[:, 1].min() - margin, poly[:, 1].max() + margin)
    return cat[keep].reset_index(drop=True)


def wavelength_edge(summary: dict, absolute: bool = False) -> str | None:
    """The star edge whose offset plane shifts the rows: red if well measured, else blue, else None.

    For an absolute pointing, None also when that edge is within EDGE_SHIFT rows of GDPS.
    """
    for k in ("red", "blue"):
        e = summary.get(k) or {}
        if e.get("n", 0) >= EDGE_STARS and (e.get("rms") or np.inf) <= EDGE_RMS:
            return None if absolute and abs(e.get("offset", 0.0)) <= EDGE_SHIFT else k
    return None


def star_planes(cut: Cutout, prior, gaia: pd.DataFrame):
    """Measured-minus-GDPS planes from the frame's Gaia stars (None when none fit), and the doubling test."""
    x, y = cut.world_to_pix(gaia.ra.values, gaia.dec.values)
    ny, nx = cut.sci.shape
    ok = (x > -50) & (x < nx + 50) & (y > -50) & (y < ny + 50)
    try:
        t = star_traces(cut, x[ok], y[ok], "GRISM", gaia.mag.values[ok], prior=prior)
    except ValueError:
        return None, dict(n=0, second=np.nan)
    dbl = doubling(cut, t, "GRISM")
    try:
        return fit_geometry(t, "GRISM", cut.detector, prior=prior), dbl
    except ValueError:
        return None, dbl


def plane(c, xabs, yabs):
    return c[0] + c[1] * (xabs - 2044.5) + c[2] * (yabs - 2044.5)


def profile(sigma: float, offsets: np.ndarray) -> np.ndarray:
    """Pixel-integrated core + wing cross-dispersion profile (unit total) at offsets from the trace."""
    def g(s):
        return 0.5 * (erf((offsets + 0.5) / (s * np.sqrt(2))) - erf((offsets - 0.5) / (s * np.sqrt(2))))
    return 0.88 * g(sigma) + 0.12 * g(np.hypot(sigma, 4.0))


class Source:
    """One source's first-order trace on the frame: rows, x centres, box, side bands and model footprint."""

    def __init__(self, rows, xr, half, sigma, nx):
        self.rows, self.xr, self.w = rows, xr, half
        xc = np.rint(xr).astype(int)
        self.cols = xc[:, None] + np.arange(-half, half + 1)[None, :]
        side = np.r_[-half - SIDE[1]:-half - SIDE[0] + 1, half + SIDE[0]:half + SIDE[1] + 1]
        self.scol = xc[:, None] + side[None, :]
        self.inb = ((self.cols.min(1) >= 0) & (self.cols.max(1) < nx)
                    & (self.scol.min(1) >= 0) & (self.scol.max(1) < nx))
        h = int(np.ceil(3 * np.hypot(sigma, 4.0)))
        self.mcols = xc[:, None] + np.arange(-h, h + 1)[None, :]
        self.mprof = profile(sigma, self.mcols - xr[:, None])
        self.mok = (self.mcols >= 0) & (self.mcols < nx)
        self.pbox = profile(sigma, self.cols - xr[:, None])
        self.pside = profile(sigma, self.scol - xr[:, None])
        self.box_frac = self.pbox.sum(1)


def paint(img, s: Source, S, sign=1.0):
    """Add (sign = -1: subtract) S counts per row spread over the source's profile."""
    v = sign * S[:, None] * s.mprof
    rr = np.broadcast_to(s.rows[:, None], s.mcols.shape)
    img[rr[s.mok], s.mcols[s.mok]] += v[s.mok]


def mask_zeroth(mask, zx, zy, sigma, nx, ny, mag):
    """Mark a zeroth-order streak, padded by ZEROTH_PAD (more for bright sources), in a boolean mask."""
    grow = max(0.0, 20.0 - mag)
    pad_x, pad_y = ZEROTH_PAD[0] + int(2 * grow), ZEROTH_PAD[1] + int(3 * grow)
    y0, y1 = int(np.floor(zy.min())) - pad_y, int(np.ceil(zy.max())) + pad_y
    rows = np.arange(max(y0, 0), min(y1, ny - 1) + 1)
    if len(rows) == 0:
        return
    o = np.argsort(zy)
    xr = np.interp(rows, zy[o], zx[o])
    h = int(np.ceil(2.5 * sigma)) + pad_x
    cols = np.rint(xr).astype(int)[:, None] + np.arange(-h, h + 1)[None, :]
    ok = (cols >= 0) & (cols < nx)
    rr = np.broadcast_to(rows[:, None], cols.shape)
    mask[rr[ok], cols[ok]] = True


def smooth_counts(c, box_frac):
    """Total counts per row (box counts over box fraction): running median, gaps filled, >= 0."""
    t = pd.Series(c / box_frac).rolling(SMOOTH_ROWS, center=True, min_periods=8).median().values
    ok = np.isfinite(t)
    if ok.sum() < 2:
        return np.zeros_like(c)
    t = np.interp(np.arange(len(t)), np.where(ok)[0], t[ok])
    return np.clip(t, 0, None)


def box_extract(img, e2, s: Source, M=None, S=None, bright=None):
    """Box counts and variance per row; with a model M and this source's S, masks pixels its neighbours dominate.

    bright: the frame median-smoothed along the dispersion; pixels above BRIGHT_T that the source's
    own model does not explain are masked too.
    """
    n = len(s.rows)
    c = np.full(n, np.nan)
    v = np.full(n, np.nan)
    if not s.inb.any():
        return c, v
    b = s.inb
    rr = s.rows[b][:, None]
    box, ebox = img[rr, s.cols[b]], e2[rr, s.cols[b]]
    sd, eside = img[rr, s.scol[b]], e2[rr, s.scol[b]]
    if M is not None:
        ob = M[rr, s.cols[b]] - S[b][:, None] * s.pbox[b]
        os_ = M[rr, s.scol[b]] - S[b][:, None] * s.pside[b]
        box = np.where(ob > CONTAM_SIGMA * np.sqrt(ebox), np.nan, box)
        # The background in the box is sky alone, so the source's own wing light leaves the side bands.
        sd = np.where(os_ > CONTAM_SIGMA * np.sqrt(eside), np.nan, sd) - S[b][:, None] * s.pside[b]
        if bright is not None:
            bb, bs = bright[rr, s.cols[b]], bright[rr, s.scol[b]]
            box = np.where((bb > BRIGHT_T) & (S[b][:, None] * s.pbox[b] < 0.5 * bb), np.nan, box)
            sd = np.where((bs > BRIGHT_T) & (S[b][:, None] * s.pside[b] < 0.5 * bs), np.nan, sd)
    good_pix = np.isfinite(box)
    pg = np.where(good_pix, s.pbox[b], 0).sum(1) / s.box_frac[b]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        bg = np.nanmedian(sd, 1)
        # Left and right side bands must agree: a gradient across the box means unmodelled light.
        k = sd.shape[1] // 2
        left, right = np.nanmedian(sd[:, :k], 1), np.nanmedian(sd[:, k:], 1)
        e_side = np.nanmedian(eside, 1)
    nside = np.isfinite(sd).sum(1)
    nl, nr = np.isfinite(sd[:, :k]).sum(1), np.isfinite(sd[:, k:]).sum(1)
    se = 1.25 * np.sqrt(e_side) * np.sqrt(1 / np.maximum(nl, 1) + 1 / np.maximum(nr, 1))
    lr = pd.Series(left - right).rolling(15, center=True, min_periods=5).median().values
    with np.errstate(invalid="ignore"):
        side_ok = ~(np.abs(lr) > SIDE_SIGMA * se / np.sqrt(15 / 1.57))
    ngood = good_pix.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        cc = (np.nansum(box, 1) - ngood * bg) / pg
        vv = (np.nansum(np.where(good_pix, ebox, 0), 1) + ngood ** 2 * 1.57 * e_side / np.maximum(nside, 1)) / pg ** 2
    good = (pg >= MIN_PROFILE) & (nside >= 6) & side_ok
    c[b] = np.where(good, cc, np.nan)
    v[b] = np.where(good, vv, np.nan)
    return c, v


def smoothed_excess(d):
    """Frame minus a coarse sky, median-smoothed over 31 rows along the dispersion (NaN as sky)."""
    from scipy.ndimage import median_filter, zoom

    ny, nx = d.shape
    blk = 64
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        sky = np.nanmedian(d[: ny // blk * blk, : nx // blk * blk].reshape(ny // blk, blk, nx // blk, blk), axis=(1, 3))
    sky = np.where(np.isfinite(sky), sky, np.nanmedian(sky))
    sky = zoom(sky, (ny / sky.shape[0], nx / sky.shape[1]), order=1)
    x = np.nan_to_num(d - sky, nan=0.0)
    return median_filter(x, size=(31, 1)).astype(np.float32)


def photometry(cat: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """(wavelengths in nm, AB magnitudes per source) of the catalogue's bands: any of Legacy z and W1 and Roman's."""
    cols = sorted((c for c in BAND_NM if c in cat.columns), key=BAND_NM.get)
    return np.array([BAND_NM[c] for c in cols]), cat[cols].to_numpy(float).reshape(len(cat), len(cols))


def sed_mag(lam_nm, nodes, mags):
    """AB magnitude at lam_nm, linear in log wavelength between a source's bands and flat beyond them; NaN if none."""
    ok = np.isfinite(mags)
    if not ok.any():
        return np.full(np.shape(lam_nm), np.nan)
    return np.interp(np.log(lam_nm), np.log(nodes[ok]), mags[ok])


class Sensitivity:
    """Counts per row a source's photometry predicts, from the GDPS in-flight sensitivity."""

    def __init__(self, detector: str):
        self.wl, self.s = gdps.absflux(detector)
        self.step = np.gradient(self.wl)

    def counts_per_row(self, nodes, mags, rows, ty):
        """From AB magnitudes `mags` at wavelengths `nodes` (nm), interpolated as in sed_mag."""
        lam = np.interp(rows, ty, LAM * 1000.0, left=np.nan, right=np.nan)
        if not np.isfinite(mags).any():
            return np.zeros(len(rows))
        m = sed_mag(lam, nodes, mags)
        flam = 10 ** (-0.4 * (m + 48.6)) * 2.998e17 / lam ** 2 * 1e-3  # erg/s/cm2/nm -> W m^-2 nm^-1
        dl = np.abs(np.gradient(lam))
        c = flam * np.interp(lam, self.wl, self.s, left=0, right=0) * dl / np.interp(lam, self.wl, self.step)
        return np.nan_to_num(c)


def model_counts(c, box_frac, phot):
    """Counts per row to paint: the smoothed extraction capped at PHOT_CAP x photometry.

    Photometry alone where the extraction is mostly empty (saturated stars).
    """
    if np.isfinite(c).mean() < 0.3:
        return phot
    return np.minimum(smooth_counts(c, box_frac), PHOT_CAP * phot + 1e-3)


def box_sum(img, s: Source):
    out = np.full(len(s.rows), np.nan)
    if s.inb.any():
        out[s.inb] = img[s.rows[s.inb][:, None], s.cols[s.inb]].sum(1)
    return out


def _empty(obs: str, detector: str, refused: str, summary=None) -> dict:
    f32 = np.zeros(0, np.float32)
    return dict(table=pd.DataFrame(columns=["id", "obs_id", "detector", "x", "y", "half", "row0", "nrow", "dx_res",
                                            "dy_res", "z0_x", "z0_y"]).to_records(index=False),
                counts=f32, var=f32, zeroth=np.zeros(0, np.uint8), overlap=f32, lam=LAM,
                ty=np.zeros((0, len(LAM)), np.float32), tx=np.zeros((0, len(LAM)), np.float32),
                summary=np.array(repr(summary or {})), refused=np.array(refused), obs_id=np.array(obs),
                detector=np.array(detector))


def extract_frame(cut: Cutout, catalog: pd.DataFrame, gaia: pd.DataFrame, poly: np.ndarray,
                  reject_doubled: bool = True, model_out: Path | None = None) -> dict:
    """Arrays for frames/<obs_id>.npz: per-row counts and variance of every source whose trace is on the frame.

    catalog needs id, ra, dec, shape_r (arcsec) and AB magnitudes in any of mag_z, mag_w1 and Roman's mag_fNNN;
    gaia needs ra, dec, mag (G).
    `overlap` is the neighbour model in the box over the source's own; `zeroth` flags rows whose
    box or side bands lost pixels to a zeroth-order mask; `refused` says why a frame was skipped.
    """
    obs = str(cut.meta["OBS_ID"])
    if cut.element != "GRISM":
        raise ValueError(f"{obs} is a {cut.element} frame; field extraction is grism only")
    good = cut.good()
    d = np.where(good, cut.sci, np.nan).astype(np.float32)
    e2 = np.where(good, cut.err.astype(float) ** 2, np.nan).astype(np.float32)
    ny, nx = d.shape
    sca = int(cut.detector[3:])
    prior = gdps.trace_prior(cut)
    geo, dbl = star_planes(cut, prior, near_polygon(gaia, poly))
    cx = geo.coef["dx"] if geo is not None else np.zeros(3)
    summary = dict(geo.summary() if geo is not None else {}, doubling=dbl, wavelength_from="gdps")
    edge = wavelength_edge(summary, prior.pointing.absolute)
    if reject_doubled and dbl.get("second", np.nan) > DOUBLED:
        return _empty(obs, cut.detector, f"doubled star traces (second image {dbl['second']:.2f} of peak)", summary)
    nstar = geo.n.get("dx", 0) if geo is not None else 0
    if nstar < MIN_STARS:
        return _empty(obs, cut.detector, f"only {nstar} star traces to check the pointing", summary)
    if not prior.pointing.absolute and edge is None:
        return _empty(obs, cut.detector, "cal < 1.2 pointing and no well-measured star edge to place the wavelengths",
                      summary)

    near = near_polygon(catalog, poly)
    xw, yw = cut.world_to_pix(near.ra.values, near.dec.values)
    on = (xw > -150) & (xw < nx + 150) & (yw > -1000) & (yw < ny + 1000)
    near, xw, yw = near[on].reset_index(drop=True), xw[on], yw[on]
    if near.empty:
        return _empty(obs, cut.detector, "no catalogued sources", summary)

    p = prior.pointing
    xf, yf = gdps.sky_to_field(near.ra.values, near.dec.values, p.ra, p.dec, p.pa, p.k)
    om = gdps.optical_model("GRISM")
    tx, ty = om.trace(xf, yf, sca, LAM)
    zx, zy = om.trace(xf, yf, sca, [LAM_BLUE, 1.45, LAM_RED], order="0")
    xabs, yabs = xw + cut.x0, yw + cut.y0
    ddx = plane(cx, xabs, yabs)
    ddy = plane(geo.coef[edge], xabs, yabs) if edge else np.zeros(len(xw))
    if edge:
        summary["wavelength_from"] = f"gdps + {edge} edges"
    tx, ty = tx - 1 + ddx[:, None], ty - 1 + ddy[:, None]
    zx, zy = zx - 1 + ddx[:, None], zy - 1 + ddy[:, None]
    nodes, mags = photometry(near)
    mag_z = np.array([sed_mag(920.0, nodes, m) for m in mags])  # z itself for Legacy sources
    r_px = np.nan_to_num(near.shape_r.values.astype(float)) / PIX
    sigma = np.hypot(0.9, 0.6 * r_px)
    half = np.clip(np.rint(2.5 + r_px), 3, 10).astype(int)

    zok = np.all(np.isfinite(zy), 1) & np.all(np.isfinite(zx), 1)
    zmask = np.zeros(d.shape, bool)
    for j in np.where(zok & np.isfinite(mag_z) & (mag_z < ZMAG_MASK))[0]:
        mask_zeroth(zmask, zx[j], zy[j], sigma[j], nx, ny, mag_z[j])
    d[zmask] = np.nan
    bright = smoothed_excess(d)

    srcs = {}
    for i in range(len(near)):
        y_lo, y_hi = np.nanmin(ty[i]), np.nanmax(ty[i])
        if not (np.isfinite(y_lo) and np.isfinite(y_hi)) or y_hi < 0 or y_lo > ny - 1:
            continue
        rows = np.arange(max(int(np.ceil(y_lo)), 0), min(int(np.floor(y_hi)), ny - 1) + 1)
        if len(rows) < MIN_ROWS:
            continue
        xr = np.interp(rows, ty[i], tx[i])
        if xr.max() < -10 or xr.min() > nx + 10:
            continue
        srcs[i] = Source(rows, xr, half[i], sigma[i], nx)
    if not srcs:
        return _empty(obs, cut.detector, "no traces on the frame", summary)

    sens = Sensitivity(cut.detector)
    S_phot = {i: sens.counts_per_row(nodes, mags[i], s.rows, ty[i]) for i, s in srcs.items()}
    counts, var = {}, {}
    for i, s in srcs.items():
        counts[i], var[i] = box_extract(d, e2, s)
    for _ in range(NPASS - 1):
        S = {i: model_counts(counts[i], s.box_frac, S_phot[i]) for i, s in srcs.items()}
        M = np.zeros_like(d)
        for i, s in srcs.items():
            paint(M, s, S[i])
        R = d - M
        for i, s in srcs.items():
            paint(R, s, S[i])  # this source's own first order back in
            counts[i], var[i] = box_extract(R, e2, s, M, S[i], bright)
            paint(R, s, S[i], -1.0)

    recs, C, V, Z, K = [], [], [], [], []
    for i, s in srcs.items():
        own = S[i] * s.box_frac
        contam = box_sum(M, s) - own
        fl = np.zeros(len(s.rows), np.uint8)
        if s.inb.any():
            rr = s.rows[s.inb][:, None]
            fl[s.inb] = (zmask[rr, s.cols[s.inb]].any(1) | zmask[rr, s.scol[s.inb]].any(1)).astype(np.uint8)
        recs.append(dict(id=int(near.id.iat[i]), obs_id=obs, detector=cut.detector, x=xw[i], y=yw[i], half=s.w,
                         row0=int(s.rows[0]), nrow=len(s.rows), dx_res=ddx[i], dy_res=ddy[i], z0_x=zx[i, 1],
                         z0_y=zy[i, 1]))
        C.append(counts[i].astype(np.float32))
        V.append(var[i].astype(np.float32))
        Z.append(fl)
        K.append((contam / np.maximum(own, 1e-3)).astype(np.float32))
    keep = list(srcs)
    if model_out is not None:
        np.save(model_out, M.astype(np.float32))
    return dict(table=pd.DataFrame(recs).to_records(index=False), counts=np.concatenate(C), var=np.concatenate(V),
                zeroth=np.concatenate(Z), overlap=np.concatenate(K), lam=LAM, ty=ty[keep].astype(np.float32),
                tx=tx[keep].astype(np.float32), summary=np.array(repr(summary)), refused=np.array(""),
                obs_id=np.array(obs), detector=np.array(cut.detector))


def read_frame(obs_id: str, exp: pd.DataFrame, fits_dir: Path | None = None) -> Cutout:
    """The whole detector frame, from fits_dir/<obs_id>.fits if present, else read from MAST."""
    if fits_dir is not None and (Path(fits_dir) / f"{obs_id}.fits").exists():
        return Cutout.from_fits(Path(fits_dir) / f"{obs_id}.fits")
    from ..l2 import l2_cutout

    r = exp.set_index("obs_id").loc[obs_id]
    cut = l2_cutout(obs_id, float(r.s_ra), float(r.s_dec), half_x=4096, half_y=4096)
    if cut is None:
        raise ValueError(f"{obs_id}: its own centre is off the frame")
    return cut


def run(field: Path, obs_ids=None, fits_dir: Path | None = None, overwrite: bool = False,
        reject_doubled: bool = True, keep_going: bool = False) -> list[str]:
    """Extract the given frames (default: all in exposures.csv) into field/frames; returns the obs_ids written.

    keep_going: a frame that fails is written as refused ("error: ...") and the rest carry on.
    """
    field = Path(field)
    exp = pd.read_csv(field / "exposures.csv")
    catalog = pd.read_csv(field / "catalog.csv")
    gaia = pd.read_csv(field / "gaia.csv")
    out = field / "frames"
    out.mkdir(exist_ok=True)
    done = []
    for obs in obs_ids or exp.obs_id.tolist():
        path = out / f"{obs}.npz"
        if path.exists() and not overwrite:
            continue
        poly = parse_polygon(exp.set_index("obs_id").loc[obs, "s_region"])
        try:
            cut = read_frame(obs, exp, fits_dir)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = extract_frame(cut, catalog, gaia, poly, reject_doubled=reject_doubled)
        except Exception as ex:
            if not keep_going:
                raise
            log.exception("%s failed", obs)
            res = _empty(obs, obs.split("_")[2].upper(), f"error: {type(ex).__name__}: {ex}")
        tmp = path.with_name(path.stem + ".part.npz")
        np.savez_compressed(tmp, **res)
        tmp.rename(path)
        n = len(res["table"])
        log.info("%s: %s", obs, res["refused"].item() or f"{n} sources")
        done.append(obs)
    return done
