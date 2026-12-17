"""Source catalogue from a program's own Roman imaging: L2 per-exposure catalogues tied to Gaia and merged.

MAST serves `<obs_id>_cat.parquet` for every L2 imaging frame (reading them needs pyarrow, which the
`roman` extra brings). Each frame's detections are shifted onto Gaia DR3, because L2 WCSs are off by
up to ~1 arcsec, and by 195 arcsec in one 1022 visit. Detections from every exposure and filter are
then grouped about the highest-S/N detection within LINK arcsec (wider for large galaxies). A source
needs MIN_DET detections and, in its best band, detections in MIN_FRAC of the tied frames covering it:
fields like 1042 have ~20 exposures per band, where chance pairs of noise peaks would pass a bare
count. Cosmic rays, persistence and moving objects drop out too. Within star_radius of a Gaia star
brighter than STAR_G, halo, spike and ghost detections pass that test, so there a source needs
STAR_FRAC. On 1042 these cuts keep 99.5% of the Legacy-matched sources (97.5% near stars), and near
stars they leave as many Roman-only sources as the field density predicts (1.7 times that with
MIN_FRAC alone).

Where fewer than MIN_DET tied frames cover a source, as in 1014's single F158 exposure, one detection at
S/N >= SINGLE_SNR is enough, since the ramp fit has already removed most cosmic rays. Near bright stars
such a detection is kept only if it is a Gaia star: on 1014, single detections there are 1.8 times as
dense as elsewhere and twice as often extended.

The catalogues split large galaxies into knots; a source within FRAGMENT half-light radii of a brighter
one is dropped, since a knot's model would mask its parent's trace as neighbour light.

Fluxes are aperture totals (the 0.4 arcsec aperture over its encircled-energy fraction) for point-like
detections and Kron fluxes for extended ones; the catalogues' PSF fluxes run 15-40% low against
2MASS. Each band's magnitude is the median over its detections. Size (shape_r) is the median
PSF-subtracted half-light radius: on 1042 it matches Legacy's shape_r to 10% at 0.3-0.7 arcsec, where
Legacy's is 1.3 times larger beyond that, so the extraction's box and line widths mean about the same.
"""

from __future__ import annotations

import concurrent.futures as cf
import logging
import re

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from ..mast import RangeFile, parse_polygon, tap

ZP_NJY = 31.4  # AB magnitude of 1 nJy
PIVOT = {"F062": 620.0, "F087": 869.0, "F106": 1060.0, "F129": 1293.0, "F146": 1464.0, "F158": 1577.0,
         "F184": 1842.0, "F213": 2125.0}  # nm
COLS = ["ra", "dec", "is_extended", "fluxfrac_radius_50", "kron_flux", "kron_flux_err", "aper04_flux",
        "aper04_flux_err", "image_flags"]
# image_flags bits that reject a detection: DO_NOT_USE, DROPOUT, PERSISTENCE, AD_FLOOR, NON_SCIENCE, DEAD and
# REFERENCE_PIXEL. Others (SATURATED, JUMP_DET, HOT, WARM, ...) flag single pixels of a third or more of
# G = 16-20 stars, whose median fluxes over the exposures still follow the star.
DROP = sum(1 << b for b in (0, 3, 5, 6, 9, 10, 31))
TIE_SNR = 20.0  # point-like detections used to tie a frame to Gaia
TIE_RADIUS = (5.0, 300.0)  # arcsec; the wide search runs only when the narrow one fails
MIN_TIE = 5
MIN_AFFINE = 20
LINK = (0.3, 1.0)  # arcsec; least and greatest grouping radius
MIN_DET = 2
MIN_FRAC = 0.5
SINGLE_SNR = 10.0
STAR_G = 16.0
STAR_FRAC = 0.8
FRAGMENT = 1.5  # half-light radii of a brighter source within which a fainter one is part of it

log = logging.getLogger(__name__)


def star_radius(g):
    """Arcsec about a Gaia star of G magnitude g within which detections need STAR_FRAC."""
    return 20.0 * 10 ** (-0.2 * (np.asarray(g, float) - 12.0))


def frames(program: str, boxes) -> pd.DataFrame:
    """The program's public L2 imaging frames whose centres fall within a detector of any catalogue cell."""
    q = ("SELECT obs_id, filters, t_min, s_ra, s_dec, s_region FROM dbo.ObsPointing WHERE obs_collection='ROMAN' "
         f"AND calib_level=2 AND obs_id LIKE 'r{int(program):05d}%' AND filters LIKE 'F%'")
    f = tap(q)
    if f.empty:
        return f
    keep = np.zeros(len(f), bool)
    for ra0, ra1, d0, d1 in boxes:
        pad = 0.1 / max(np.cos(np.radians(max(abs(d0), abs(d1)))), 0.05)
        dra = (f.s_ra.values - ra0 + pad) % 360
        keep |= (dra <= ra1 - ra0 + 2 * pad) & (f.s_dec.values >= d0 - 0.1) & (f.s_dec.values <= d1 + 0.1)
    return f[keep].sort_values("obs_id").reset_index(drop=True)


def _floats(s: bytes) -> np.ndarray:
    return np.array([float(v) for v in re.findall(r"[-+0-9.eE]+", s.decode())])


def usable(image_flags) -> np.ndarray:
    """Detections none of whose pixels carry a DROP flag (image_flags is int32, so bit 31 is its sign)."""
    return (np.asarray(image_flags).astype(np.int64) & DROP) == 0


def read_catalog(obs_id: str) -> pd.DataFrame | None:
    """One frame's usable detections: ra, dec, total flux and error (nJy), r50 (arcsec), extended; None without any."""
    import pyarrow.parquet as pq

    try:
        p = pq.ParquetFile(RangeFile(f"{obs_id}_cat.parquet"))
    except OSError:
        return None
    if not set(COLS) <= set(p.schema_arrow.names):  # an empty catalogue holds only image_flags
        return None
    md = p.schema_arrow.metadata
    radii = _floats(md[b"source_catalog.aperture_radii.circle_arcsec"])
    ee = _floats(md[b"source_catalog.ee_fractions"])[np.argmin(np.abs(radii - 0.4))]
    t = p.read(columns=COLS).to_pandas()
    ext = t.is_extended.fillna(False).astype(bool).values
    flux = np.where(ext, t.kron_flux, t.aper04_flux / ee)
    err = np.where(ext, t.kron_flux_err, t.aper04_flux_err / ee)
    d = pd.DataFrame(dict(ra=t.ra, dec=t.dec, flux=flux, flux_err=err, r50=t.fluxfrac_radius_50, extended=ext))
    ok = usable(t.image_flags.values) & np.isfinite(d.ra) & np.isfinite(d.dec) & (d.flux > 0) & (d.flux_err > 0)
    return d[ok].reset_index(drop=True)


def tangent(ra, dec, ra0: float, dec0: float):
    """Gnomonic projection about (ra0, dec0), arcsec."""
    ra, dec, a0, d0 = np.radians(np.asarray(ra, float)), np.radians(np.asarray(dec, float)), *np.radians([ra0, dec0])
    c = np.sin(d0) * np.sin(dec) + np.cos(d0) * np.cos(dec) * np.cos(ra - a0)
    x = np.cos(dec) * np.sin(ra - a0) / c
    y = (np.cos(d0) * np.sin(dec) - np.sin(d0) * np.cos(dec) * np.cos(ra - a0)) / c
    return np.degrees(x) * 3600, np.degrees(y) * 3600


def untangent(x, y, ra0: float, dec0: float):
    """Inverse of tangent: (ra, dec) in degrees from arcsec offsets."""
    x, y = np.radians(np.asarray(x, float) / 3600), np.radians(np.asarray(y, float) / 3600)
    a0, d0 = np.radians([ra0, dec0])
    rho = np.hypot(x, y)
    c = np.arctan(rho)
    with np.errstate(invalid="ignore", divide="ignore"):
        dec = np.arcsin(np.cos(c) * np.sin(d0) + np.where(rho > 0, y * np.sin(c) * np.cos(d0) / rho, 0))
    ra = a0 + np.arctan2(x * np.sin(c), rho * np.cos(d0) * np.cos(c) - y * np.sin(d0) * np.sin(c))
    return np.degrees(ra) % 360, np.degrees(dec)


def gaia_tie(x, y, gx, gy, radius: float):
    """(A, t, n, rms): the map p -> A p + t (arcsec) taking points (x, y) onto Gaia (gx, gy), or None.

    The mode of all pair offsets within `radius` gives a first shift. Nearest pairs within 1, then 0.3
    arcsec fit an affine map (a shift alone with fewer than MIN_AFFINE pairs), which takes up the
    rotation that comes with large pointing errors.
    """
    if len(x) < MIN_TIE or len(gx) < MIN_TIE:
        return None
    tree = cKDTree(np.c_[gx, gy])
    nb = tree.query_ball_point(np.c_[x, y], radius)
    i = np.repeat(np.arange(len(x)), [len(n) for n in nb])
    if len(i) < MIN_TIE:
        return None
    j = np.concatenate(nb).astype(int)
    dx, dy = gx[j] - x[i], gy[j] - y[i]
    b = 0.25 if radius <= 10 else 1.0
    n = int(np.ceil(radius / b))
    H, ex, ey = np.histogram2d(dx, dy, bins=2 * n, range=[[-n * b, n * b]] * 2)
    k = np.unravel_index(H.argmax(), H.shape)
    cx, cy = 0.5 * (ex[k[0]] + ex[k[0] + 1]), 0.5 * (ey[k[1]] + ey[k[1] + 1])
    sel = np.hypot(dx - cx, dy - cy) < 2 * b
    if sel.sum() < MIN_TIE:
        return None
    p = np.c_[x, y]
    A, t = np.eye(2), np.array([np.median(dx[sel]), np.median(dy[sel])])
    for r in (1.0, 0.3, 0.3):
        d, j = tree.query(p @ A.T + t, distance_upper_bound=r)
        ok = np.isfinite(d)
        if ok.sum() < MIN_TIE:
            return None
        src, dst = p[ok], np.c_[gx, gy][j[ok]]
        if ok.sum() >= MIN_AFFINE:
            M = np.linalg.lstsq(np.c_[src, np.ones(len(src))], dst, rcond=None)[0]
            A, t = M[:2].T, M[2]
        else:
            A, t = np.eye(2), np.median(dst - src, axis=0)
    res = src @ A.T + t - dst
    rms = 1.4826 * np.median(np.hypot(*(res - np.median(res, axis=0)).T))
    return A, t, int(ok.sum()), float(rms)


def tie(det: pd.DataFrame, gaia: pd.DataFrame):
    """det with ra/dec mapped onto Gaia, and (dx, dy, n, rms): the shift at its centre (arcsec, detections minus
    Gaia), the stars used and their scatter; (None, None) when no tie is found."""
    ra0, dec0 = float(np.median(det.ra)), float(np.median(det.dec))
    x, y = tangent(det.ra.values, det.dec.values, ra0, dec0)
    pts = ~det.extended.values & (det.flux.values / det.flux_err.values > TIE_SNR)
    gx, gy = tangent(gaia.ra.values, gaia.dec.values, ra0, dec0)
    for radius in TIE_RADIUS:
        near = (gx > x.min() - radius) & (gx < x.max() + radius) & (gy > y.min() - radius) & (gy < y.max() + radius)
        r = gaia_tie(x[pts], y[pts], gx[near], gy[near], radius)
        if r is not None:
            A, t, n, rms = r
            p = np.c_[x, y] @ A.T + t
            ra, dec = untangent(p[:, 0], p[:, 1], ra0, dec0)
            return det.assign(ra=ra, dec=dec), (-float(t[0]), -float(t[1]), n, rms)
    return None, None


def psf_r50(det: pd.DataFrame) -> float:
    """Half-light radius (arcsec) of a frame's bright point-like detections."""
    s = det.r50[~det.extended & (det.flux / det.flux_err > 30)]
    return float(np.median(s)) if len(s) >= 5 else np.nan


def fetch(fr: pd.DataFrame, gaia: pd.DataFrame, workers: int = 16) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(detections, frames): every frame's Gaia-tied detections with band, exposure and PSF-subtracted r50, and
    fr with how each frame was tied (`why` says why a frame without a catalogue or a tie was skipped)."""

    def one(r):
        info = dict(obs_id=r.obs_id, n=0, dx=np.nan, dy=np.nan, n_tie=0, rms=np.nan, psf_r50=np.nan, why="")
        d = read_catalog(r.obs_id)
        if d is None or d.empty:
            return r.obs_id, None, dict(info, why="no catalogue")
        t, off = tie(d, gaia)
        if t is None:
            return r.obs_id, None, dict(info, n=len(d), why="no Gaia tie")
        p50 = psf_r50(t)
        t = t.assign(band=r.filters.upper(), exposure=r.obs_id.rsplit("_", 2)[0],
                     r50=np.sqrt(np.clip(t.r50 ** 2 - (p50 if np.isfinite(p50) else 0.0) ** 2, 0, None)))
        return r.obs_id, t, dict(info, n=len(d), dx=off[0], dy=off[1], n_tie=off[2], rms=off[3], psf_r50=p50)

    out, ties = [], []
    with cf.ThreadPoolExecutor(workers) as ex:
        for k, (obs, t, info) in enumerate(ex.map(one, fr.itertuples())):
            ties.append(info)
            if t is not None:
                out.append(t)
            if info["why"]:
                log.warning("%s: %s", obs, info["why"])
            if (k + 1) % 200 == 0:
                log.info("%d of %d imaging catalogues read", k + 1, len(fr))
    det = pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=["ra", "dec", "flux", "flux_err", "r50",
                                                                             "extended", "band", "exposure"])
    return det, fr.merge(pd.DataFrame(ties), on="obs_id")


def coverage(ra, dec, fr: pd.DataFrame) -> pd.DataFrame:
    """How many frames of each band (columns) contain each position."""
    from .catalog import inside

    ra, dec = np.asarray(ra, float), np.asarray(dec, float)
    out = pd.DataFrame(0, index=np.arange(len(ra)), columns=sorted(fr.filters.str.upper().unique()))
    for r in fr.itertuples():
        v = parse_polygon(r.s_region)
        cosd = np.cos(np.radians(v[:, 1].mean()))
        near = np.where((np.abs((ra - v[:, 0].mean() + 180) % 360 - 180) * cosd < 0.15)
                        & (np.abs(dec - v[:, 1].mean()) < 0.15))[0]
        if len(near):
            out.loc[near[inside(v, ra[near], dec[near])], r.filters.upper()] += 1
    return out


def group(x, y, snr, r50, link=LINK) -> np.ndarray:
    """Source label of each detection: the highest-S/N detection not yet taken claims everything untaken within
    clip(r50 / 2, *link) arcsec of it, and so on down."""
    tree = cKDTree(np.c_[x, y])
    label = np.full(len(x), -1)
    radius = np.clip(0.5 * np.nan_to_num(r50), *link)
    k = 0
    for i in np.argsort(-snr):
        if label[i] >= 0:
            continue
        nb = np.asarray(tree.query_ball_point((x[i], y[i]), radius[i]), int)
        label[nb[label[nb] < 0]] = k
        k += 1
    return label


def merge(det: pd.DataFrame, fr: pd.DataFrame, min_det: int = MIN_DET, min_frac: float = MIN_FRAC,
          single_snr: float = SINGLE_SNR) -> pd.DataFrame:
    """One row per source: ra, dec, mag_<band> (AB), r50, extended, n_det, n_exp and det_frac (its best band's
    detections over the tied frames covering it), for sources with det_frac >= min_frac and min_det detections,
    or, where fewer than min_det tied frames cover them, one detection at S/N >= single_snr."""
    ra0, dec0 = float(np.median(det.ra)), float(np.median(det.dec))
    x, y = tangent(det.ra.values, det.dec.values, ra0, dec0)
    snr = (det.flux / det.flux_err).values
    lab = group(x, y, snr, det.r50.values)
    d = det.assign(src=lab, x=x, y=y, snr=snr)
    g = d.groupby("src")
    src = pd.DataFrame(dict(x=g.x.median(), y=g.y.median(), r50=g.r50.median(), extended=g.extended.mean() > 0.5,
                            n_det=g.size(), n_exp=g.exposure.nunique(), snr=g.snr.max()))
    src = src[(src.n_det >= min_det) | (src.snr >= single_snr)]
    src["ra"], src["dec"] = untangent(src.x.values, src.y.values, ra0, dec0)
    cov = coverage(src.ra, src.dec, fr[fr.why == ""]).set_index(src.index)
    src = src[(src.n_det >= min_det) | (cov.sum(axis=1) < min_det)]
    d = d[d.src.isin(src.index)]
    n = d.pivot_table(index="src", columns="band", values="flux", aggfunc="size", fill_value=0).reindex(src.index)
    cov = cov.loc[src.index].reindex(columns=n.columns)
    with np.errstate(divide="ignore", invalid="ignore"):
        src["det_frac"] = (n / cov.where(cov > 0)).max(axis=1)
    flux = d.pivot_table(index="src", columns="band", values="flux", aggfunc="median").reindex(src.index)
    for b in flux.columns:
        with np.errstate(divide="ignore", invalid="ignore"):
            src[f"mag_{b.lower()}"] = ZP_NJY - 2.5 * np.log10(flux[b])
    src = src[src.det_frac >= min_frac]
    return src.drop(columns=["x", "y"]).reset_index(drop=True)


def bands(cat: pd.DataFrame) -> list[str]:
    """The Roman magnitude columns of a catalogue, blue to red."""
    return sorted((c for c in cat.columns if c.startswith("mag_f") and c[4:].upper() in PIVOT),
                  key=lambda c: PIVOT[c[4:].upper()])


def roman_ids(ra, dec) -> np.ndarray:
    """int64 ids from position at 0.01 arcsec, clear of Legacy ls_id values (all below 2**62)."""
    i = np.rint(np.asarray(ra) % 360 * 3.6e5).astype(np.int64) % 129_600_000
    j = np.rint((np.asarray(dec) + 90) * 3.6e5).astype(np.int64)
    return np.int64(8 * 10**18) + j * 129_600_000 + i


def mag_at(cat: pd.DataFrame, lam_nm: float) -> np.ndarray:
    """Each source's Roman AB magnitude at lam_nm, linear in log wavelength between its bands and flat beyond."""
    cols = bands(cat)
    lx = np.log([PIVOT[c[4:].upper()] for c in cols])
    out = np.full(len(cat), np.nan)
    for k, m in enumerate(cat[cols].to_numpy(float)):
        ok = np.isfinite(m)
        if ok.any():
            out[k] = np.interp(np.log(lam_nm), lx[ok], m[ok])
    return out


def match(ra1, dec1, ra2, dec2, radius: float) -> tuple[np.ndarray, np.ndarray]:
    """Index pairs of mutual nearest neighbours closer than radius (arcsec)."""
    if len(ra1) == 0 or len(ra2) == 0:
        return np.zeros(0, int), np.zeros(0, int)
    ra0, dec0 = float(np.median(ra1)), float(np.median(dec1))
    p1, p2 = np.c_[tangent(ra1, dec1, ra0, dec0)], np.c_[tangent(ra2, dec2, ra0, dec0)]
    d, j = cKDTree(p2).query(p1, distance_upper_bound=radius)
    i = np.where(np.isfinite(d))[0]
    _, back = cKDTree(p1).query(p2[j[i]])
    i = i[back == i]
    return i, j[i]


def near_bright_star(src: pd.DataFrame, gaia: pd.DataFrame) -> np.ndarray:
    """Sources within star_radius of a Gaia star brighter than STAR_G."""
    g = gaia[gaia.mag < STAR_G]
    out = np.zeros(len(src), bool)
    if g.empty or src.empty:
        return out
    ra0, dec0 = float(np.median(src.ra)), float(np.median(src.dec))
    tree = cKDTree(np.c_[tangent(src.ra.values, src.dec.values, ra0, dec0)])
    for p, r in zip(np.c_[tangent(g.ra.values, g.dec.values, ra0, dec0)], star_radius(g.mag.values)):
        out[tree.query_ball_point(p, r)] = True
    return out


def fragments(src: pd.DataFrame, k: float = FRAGMENT) -> np.ndarray:
    """Sources within k half-light radii of a brighter source that is not itself a fragment; never Gaia stars."""
    out = np.zeros(len(src), bool)
    if src.empty:
        return out
    ra0, dec0 = float(np.median(src.ra)), float(np.median(src.dec))
    xy = np.c_[tangent(src.ra.values, src.dec.values, ra0, dec0)]
    tree = cKDTree(xy)
    m, reach = src.mag_grism.values, k * np.nan_to_num(src.shape_r.values)
    for i in np.argsort(m):
        if out[i] or reach[i] < LINK[0]:
            continue
        j = np.asarray(tree.query_ball_point(xy[i], reach[i]), int)
        out[j[m[j] > m[i]]] = True
    return out & (src.gaia_id.values < 0)


def sources(det: pd.DataFrame, fr: pd.DataFrame, gaia: pd.DataFrame, mag_max: float) -> pd.DataFrame:
    """Field catalogue rows from tied detections (fr: the frames as fetch returns them): id, ra, dec, type (PSF or
    EXT), mag_fNNN, mag_grism (at 1.4 um), shape_r, gaia_id, galaxy, n_det and det_frac, brighter than mag_max in
    mag_grism."""
    src = merge(det, fr)
    src["mag_grism"] = mag_at(src, 1400.0)
    src = src[src.mag_grism < mag_max].reset_index(drop=True)
    i, j = match(src.ra.values, src.dec.values, gaia.ra.values, gaia.dec.values, 0.3)
    src["gaia_id"] = np.int64(-1)
    src.loc[i, "gaia_id"] = gaia.id.values[j].astype(np.int64)
    repeated = (src.det_frac >= STAR_FRAC) & (src.n_det >= MIN_DET)
    src = src[~near_bright_star(src, gaia) | repeated | (src.gaia_id >= 0)].reset_index(drop=True)
    src["type"] = np.where(src.extended, "EXT", "PSF")
    src["shape_r"] = src.r50
    src["galaxy"] = src.extended.values & (src.gaia_id.values < 0)
    src = src[~fragments(src)].reset_index(drop=True)
    src.insert(0, "id", roman_ids(src.ra.values, src.dec.values))
    return src.drop_duplicates("id").reset_index(drop=True)
