"""Exposures and source catalogues for a field: MAST CAOM, Legacy DR10 (+ photo-z), Roman imaging, Gaia DR3, DESI DR1.

Catalogues are read in 0.25 deg cells that touch any detector footprint (plus a margin, so that
sources just off a detector, whose traces can fall on it, are modelled too). `in_footprint` marks
the sources inside a detector.

The source list comes from Legacy DR10 ("legacy"), from the program's own Roman imaging ("roman",
see imaging.py; Legacy contributes only photo-z, matched by position), or from both ("both":
Legacy sources gain Roman magnitudes, and Roman sources Legacy lacks are added).
"""

from __future__ import annotations

import io
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from scipy.spatial import cKDTree

from .. import catalogs
from ..mast import parse_polygon, tap
from . import imaging

DATALAB = "https://datalab.noirlab.edu/tap/sync"
CELL = 0.25  # deg
MARGIN = 0.035  # deg; about the longest first-order trace
ID_CHUNK = 1500
SOURCES = ("legacy", "roman", "both")
LEGACY_MATCH = 0.5  # arcsec
PHOTZ = ["z_phot_median", "z_phot_l68", "z_phot_u68", "z_spec"]

log = logging.getLogger(__name__)


def exposures(program: str, element: str = "GRISM") -> pd.DataFrame:
    """Every public L2 detector frame of a program in one element, sorted by obs_id.

    Frames are matched on the obs_id prefix (r0PPPP), because some carry no proposal_id in CAOM.
    """
    q = ("SELECT obs_id, t_min, t_exptime, s_ra, s_dec, s_region FROM dbo.ObsPointing WHERE obs_collection='ROMAN' "
         f"AND calib_level=2 AND obs_id LIKE 'r{int(program):05d}%' AND filters='{element.upper()}'")
    return tap(q).sort_values("obs_id").reset_index(drop=True)


def exposure_key(obs_id: str) -> str:
    """The exposure an L2 frame belongs to: obs_id without '_wfiNN_<element>'."""
    return obs_id.rsplit("_", 2)[0]


# Data Lab errors worth waiting out: a full connection pool and a database that is briefly unreachable.
TRANSIENT = ("too many clients", "JDBC Connection", "connection refused", "timeout")


def datalab(query: str, tries: int = 8) -> pd.DataFrame:
    """ADQL on NOIRLab Data Lab, POSTed (long ID lists overflow a GET), retried while it is busy or down."""
    for k in range(tries):
        try:
            r = requests.post(DATALAB, data=dict(REQUEST="doQuery", LANG="ADQL", FORMAT="csv", QUERY=query),
                              timeout=600)
            r.raise_for_status()
        except requests.RequestException as ex:
            if k == tries - 1:
                raise
            log.warning("Data Lab request failed (%s); retrying", ex)
            time.sleep(20 * (k + 1))
            continue
        if not r.text.lstrip().startswith("<"):
            return pd.read_csv(io.StringIO(r.text))
        if not any(t.lower() in r.text.lower() for t in TRANSIENT) or k == tries - 1:
            raise catalogs.CatalogError(f"Data Lab returned no table: {r.text[:300]}")
        log.warning("Data Lab is busy or down; retrying")
        time.sleep(20 * (k + 1))
    raise catalogs.CatalogError("Data Lab did not answer")


def inside(vertices: np.ndarray, ra, dec) -> np.ndarray:
    """Vectorised point-in-polygon test in the tangent plane at the polygon's centre."""
    ra, dec = np.atleast_1d(np.asarray(ra, float)), np.atleast_1d(np.asarray(dec, float))
    ra0, dec0 = vertices[:, 0].mean(), vertices[:, 1].mean()
    c = np.cos(np.radians(dec0))
    vx, vy = ((vertices[:, 0] - ra0 + 180) % 360 - 180) * c, vertices[:, 1] - dec0
    px, py = ((ra - ra0 + 180) % 360 - 180) * c, dec - dec0
    out = np.zeros(len(ra), bool)
    for i in range(len(vx)):
        j = i - 1
        cross = (vy[i] > py) != (vy[j] > py)
        with np.errstate(divide="ignore", invalid="ignore"):
            xint = vx[i] + (py - vy[i]) * (vx[j] - vx[i]) / (vy[j] - vy[i])
        out ^= cross & (px < xint)
    return out


def in_footprint(exp: pd.DataFrame, ra, dec) -> np.ndarray:
    ra, dec = np.asarray(ra, float), np.asarray(dec, float)
    out = np.zeros(len(ra), bool)
    for s in exp.s_region:
        v = parse_polygon(s)
        cosd = np.cos(np.radians(v[:, 1].mean()))
        near = (np.abs((ra - v[:, 0].mean() + 180) % 360 - 180) * cosd < 0.15) & (np.abs(dec - v[:, 1].mean()) < 0.15)
        if near.any():
            out[near] |= inside(v, ra[near], dec[near])
    return out


def cells(exp: pd.DataFrame, margin: float = MARGIN) -> list[tuple[float, float, float, float]]:
    """(ra_lo, ra_hi, dec_lo, dec_hi) of the boxes touching any footprint's bounding box plus margin.

    Boxes are CELL high and CELL / cos(dec) wide, on a grid fixed in RA and Dec; a box that crosses
    RA 360 is split in two.
    """
    keys = set()
    for s in exp.s_region:
        v = parse_polygon(s)
        ra_c = v[:, 0].mean()
        half = np.abs((v[:, 0] - ra_c + 180) % 360 - 180).max() + margin / np.cos(np.radians(np.abs(v[:, 1]).max()))
        j0, j1 = int(np.floor((v[:, 1].min() - margin) / CELL)), int(np.floor((v[:, 1].max() + margin) / CELL))
        for j in range(j0, j1 + 1):
            w = CELL / max(np.cos(np.radians(max(abs(j * CELL), abs((j + 1) * CELL)))), 0.05)
            for i in range(int(np.floor((ra_c - half) / w)), int(np.floor((ra_c + half) / w)) + 1):
                keys.add((i, j, w))
    out = []
    for i, j, w in sorted(keys):
        a = (i * w) % 360
        d = (j * CELL, (j + 1) * CELL)
        out.append((a, min(a + w, 360.0), *d))
        if a + w > 360:
            out.append((0.0, a + w - 360, *d))
    return out


def _box(c, ra: str = "ra", dec: str = "dec") -> str:
    return f"{ra} BETWEEN {c[0]} AND {c[1]} AND {dec} BETWEEN {c[2]} AND {c[3]}"


def legacy(boxes, mag_max: float = 24.5) -> pd.DataFrame:
    """Legacy DR10 tractor sources with z < mag_max, with DR10 photo-z or, where DR10 has none, DR9's (same ls_id)."""
    parts = []
    for c in boxes:
        q = ("SELECT t.ls_id, t.ra, t.dec, t.type, t.mag_g, t.mag_r, t.mag_z, t.mag_w1, t.shape_r, t.shape_e1, "
             "t.shape_e2, p.z_phot_median, p.z_phot_l68, p.z_phot_u68, p.z_spec FROM ls_dr10.tractor AS t "
             f"LEFT JOIN ls_dr10.photo_z AS p ON t.ls_id = p.ls_id WHERE {_box(c, 't.ra', 't.dec')} "
             f"AND t.mag_z < {mag_max}")
        parts.append(datalab(q))
    ls = pd.concat(parts).drop_duplicates("ls_id").reset_index(drop=True)
    need = ls.ls_id[ls.z_phot_median.isna()].tolist()
    fill = []
    for k in range(0, len(need), ID_CHUNK):
        ids = ",".join(str(int(v)) for v in need[k:k + ID_CHUNK])
        fill.append(datalab("SELECT ls_id, z_phot_median, z_phot_l68, z_phot_u68, z_spec FROM ls_dr9.photo_z "
                            f"WHERE ls_id IN ({ids})"))
    if fill:
        f = pd.concat(fill).drop_duplicates("ls_id").set_index("ls_id")
        cols = ["z_phot_median", "z_phot_l68", "z_phot_u68", "z_spec"]
        sub = ls.loc[ls.z_phot_median.isna(), ["ls_id"]].join(f[cols], on="ls_id")
        ls.loc[sub.index, cols] = sub[cols].values
    for c in ("z_phot_median", "z_phot_l68", "z_phot_u68", "z_spec"):
        ls[c] = pd.to_numeric(ls[c], errors="coerce")
        if c != "z_spec":
            ls.loc[ls[c] < -1, c] = np.nan  # -99 marks "none"
    return ls


def galaxy(cat: pd.DataFrame) -> np.ndarray:
    """Extended, or a point source redder than stars in z - W1 (AB; DESI stars stay below -0.4)."""
    return ((cat.type != "PSF") | (cat.mag_z - cat.mag_w1 > -0.3)).values


def desi(boxes) -> pd.DataFrame:
    parts = [datalab("SELECT targetid, mean_fiber_ra AS ra, mean_fiber_dec AS dec, z, zerr, zwarn, deltachi2, "
                     "spectype, subtype, survey, program FROM desi_dr1.zpix WHERE zcat_primary = 'true' AND "
                     + _box(c, "mean_fiber_ra", "mean_fiber_dec"))
             for c in boxes]
    d = pd.concat(parts).drop_duplicates("targetid").reset_index(drop=True)
    d["good"] = (d.zwarn == 0) & (d.deltachi2 > 25)
    return d


def gaia_stars(boxes, gmax: float = 20.5) -> pd.DataFrame:
    parts = []
    for c in boxes:
        ra, dec = 0.5 * (c[0] + c[1]), 0.5 * (c[2] + c[3])
        r = 0.5 * np.hypot((c[1] - c[0]) * np.cos(np.radians(dec)), c[3] - c[2]) + 0.01
        parts.append(catalogs.gaia(ra, dec, r, gmax=gmax))
    return pd.concat(parts).drop_duplicates("id").reset_index(drop=True)


def within(boxes, ra, dec) -> np.ndarray:
    ra, dec = np.asarray(ra, float), np.asarray(dec, float)
    out = np.zeros(len(ra), bool)
    for c in boxes:
        out |= (ra >= c[0]) & (ra <= c[1]) & (dec >= c[2]) & (dec <= c[3])
    return out


def roman_sources(program: str, boxes, gaia: pd.DataFrame, out: Path, mag_max: float) -> pd.DataFrame:
    """Sources in the cells from the program's own imaging catalogues.

    The Gaia-tied detections are kept in out/roman_detections.parquet, and out/imaging.csv lists each
    frame with its shift onto Gaia; both are reused when present.
    """
    cache, frames_csv = out / "roman_detections.parquet", out / "imaging.csv"
    if cache.exists() and frames_csv.exists():
        log.info("reusing %s", cache)
        det, fr = pd.read_parquet(cache), pd.read_csv(frames_csv).fillna({"why": ""})
    else:
        fr = imaging.frames(program, boxes)
        if fr.empty:
            raise ValueError(f"MAST has no public L2 imaging for program {program}; use the Legacy catalogue")
        log.info("%d imaging frames in %s", len(fr), ", ".join(sorted(fr.filters.unique())))
        det, fr = imaging.fetch(fr, gaia)
        if det.empty:
            raise ValueError(f"no imaging catalogue of program {program} could be tied to Gaia")
        det.to_parquet(cache, index=False)
        fr.to_csv(frames_csv, index=False)
    src = imaging.sources(det, fr, gaia, mag_max)
    return src[within(boxes, src.ra, src.dec)].reset_index(drop=True)


def with_photoz(src: pd.DataFrame, ls: pd.DataFrame) -> pd.DataFrame:
    """Roman sources with the ls_id (-1 if none) and photo-z of their Legacy counterpart. A counterpart Legacy
    calls a galaxy makes the source one: z - W1 finds compact galaxies that Roman sees as point sources."""
    i, j = imaging.match(src.ra.values, src.dec.values, ls.ra.values, ls.dec.values, LEGACY_MATCH)
    src = src.assign(ls_id=np.int64(-1), **{c: np.nan for c in PHOTZ})
    src.loc[i, "ls_id"] = ls.ls_id.values[j].astype(np.int64)
    src.loc[i, PHOTZ] = ls[PHOTZ].values[j]
    src.loc[i, "galaxy"] = src.galaxy.values[i] | ls.galaxy.values[j].astype(bool)
    return src


def legacy_plus_roman(ls: pd.DataFrame, src: pd.DataFrame) -> pd.DataFrame:
    """Legacy sources with Roman magnitudes where matched, plus Roman sources that are neither matched nor
    within imaging.FRAGMENT half-light radii (at least LEGACY_MATCH) of a Legacy source."""
    i, j = imaging.match(ls.ra.values, ls.dec.values, src.ra.values, src.dec.values, LEGACY_MATCH)
    mags = imaging.bands(src) + ["mag_grism"]
    cat = ls.assign(**{c: np.nan for c in mags}, gaia_id=np.int64(-1), n_det=0, origin="legacy")
    cat.loc[i, mags] = src[mags].values[j]
    cat.loc[i, ["gaia_id", "n_det"]] = src[["gaia_id", "n_det"]].values[j]
    cat.loc[i, "origin"] = "both"
    rest = src.drop(index=j)
    ref = ls if len(ls) else src  # Legacy is empty in the Magellanic Clouds
    ra0, dec0 = float(np.median(ref.ra)), float(np.median(ref.dec))
    lx, ly = imaging.tangent(ls.ra.values, ls.dec.values, ra0, dec0)
    rx, ry = imaging.tangent(rest.ra.values, rest.dec.values, ra0, dec0)
    reach = np.maximum(imaging.FRAGMENT * np.nan_to_num(ls.shape_r.values), LEGACY_MATCH)
    tree = cKDTree(np.c_[rx, ry])
    part = np.zeros(len(rest), bool)
    for k in np.where(reach > LEGACY_MATCH)[0]:
        part[tree.query_ball_point((lx[k], ly[k]), reach[k])] = True
    d, _ = cKDTree(np.c_[lx, ly]).query(np.c_[rx, ry], distance_upper_bound=LEGACY_MATCH)
    add = rest[~part & ~np.isfinite(d)].assign(ls_id=np.int64(-1), origin="roman", **{c: np.nan for c in PHOTZ})
    return pd.concat([cat, add[[c for c in add.columns if c in cat.columns]]], ignore_index=True)


def build(program: str, out: Path, element: str = "GRISM", mag_max: float = 24.5, with_desi: bool = True,
          exp: pd.DataFrame | None = None, sources: str = "legacy", roman_mag_max: float = 25.5) -> dict:
    """Write exposures.csv, catalog.csv, gaia.csv (and desi.csv) for a program into `out`.

    sources: "legacy", "roman" or "both" (module docstring). mag_max limits Legacy z, roman_mag_max
    the Roman magnitude at 1.4 um (mag_grism).
    """
    if sources not in SOURCES:
        raise ValueError(f"sources must be one of {SOURCES}, not {sources!r}")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    exp = exposures(program, element) if exp is None else exp
    if exp.empty:
        raise ValueError(f"MAST has no public L2 {element} frames for program {program}")
    exp.to_csv(out / "exposures.csv", index=False)
    boxes = cells(exp)
    log.info("%d frames, %d catalogue cells", len(exp), len(boxes))
    g = gaia_stars(boxes)
    g.to_csv(out / "gaia.csv", index=False)
    ls = legacy(boxes, mag_max)
    ls.insert(0, "id", ls.ls_id.astype("int64"))
    ls["galaxy"] = galaxy(ls)
    if sources == "legacy":
        cat = ls
    else:
        src = roman_sources(program, boxes, g, out, roman_mag_max)
        cat = with_photoz(src, ls).assign(origin="roman") if sources == "roman" else legacy_plus_roman(ls, src)
    cat["in_footprint"] = in_footprint(exp, cat.ra, cat.dec)
    cat.to_csv(out / "catalog.csv", index=False)
    n = dict(frames=len(exp), exposures=exp.obs_id.map(exposure_key).nunique(), sources=len(cat),
             in_footprint=int(cat.in_footprint.sum()), gaia=len(g))
    if sources != "legacy":
        n["roman_only"] = int((cat.origin == "roman").sum() if sources == "both" else (cat.ls_id < 0).sum())
    if with_desi:
        d = desi(boxes)
        d = d[in_footprint(exp, d.ra, d.dec)]
        d.to_csv(out / "desi.csv", index=False)
        n["desi_good"] = int(d.good.sum())
    return n
