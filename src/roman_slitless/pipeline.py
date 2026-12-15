"""End-to-end reduction: exposures of a target -> per-exposure spectra -> combined spectrum per element."""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .calib import ELEMENTS, FluxTie, load_absflux
from .cutout import Cutout
from .extract import (
    cross_profile,
    extract_rows,
    geometry_solution,
    predict_trace,
    refine_trace,
    solve_rows,
    tie_2mass,
)
from .gdps import GDPS_OPTMODEL, MODEL_WAVELENGTHS, trace_prior, wavelength_solution
from .geometry import DOUBLED, doubling, edge_crossings, fit_geometry, star_traces
from .spectrum import FrameSpectrum, combine, default_bins

log = logging.getLogger(__name__)

# Rows read above and below the target: enough field stars for the trace planes. Whole rows are
# read anyway (chunks span the detector width), so cutouts take the full width.
HALF_ROWS = {"PRISM": 600, "GRISM": 900}


def star_pixels(cut: Cutout, cat: pd.DataFrame):
    """Cutout pixel positions of catalogue rows, from the WCS or from xabs/yabs columns."""
    if cut.wcs is not None and {"ra", "dec"} <= set(cat.columns):
        x, y = cut.world_to_pix(cat.ra.values, cat.dec.values)
    elif {"xabs", "yabs"} <= set(cat.columns):
        x, y = cat.xabs.values - cut.x0, cat.yabs.values - cut.y0
    else:
        raise ValueError("catalogue needs ra/dec (with a WCS cutout) or xabs/yabs")
    ny, nx = cut.sci.shape
    inside = (x > -50) & (x < nx + 50) & (y > -50) & (y < ny + 50)
    return x, y, inside


# Isolated stars a GDPS-seeded search must find before its prediction is trusted.
MIN_PRIOR_STARS = 3


def _star_traces(cut: Cutout, xs, ys, mags, use_gdps: bool):
    """(traces, prior, trace_model): GDPS-seeded star traces when asked for and usable, else the wide search."""
    el = ELEMENTS[cut.element]
    if use_gdps and el.name in GDPS_OPTMODEL:
        try:
            prior = trace_prior(cut)
        except ValueError as ex:
            log.warning("%s: no GDPS prior (%s); searching about the WCS positions", cut.meta.get("OBS_ID"), ex)
        else:
            t = star_traces(cut, xs, ys, el.name, mags, prior=prior)
            n = int(((t.isolation < el.isolation[1]) & ~t.crowded).sum()) if len(t) else 0
            if n >= MIN_PRIOR_STARS:
                return t, prior, "gdps"
            log.warning("%s: the GDPS-seeded search found %d isolated stars; searching about the WCS positions",
                        cut.meta.get("OBS_ID"), n)
    return star_traces(cut, xs, ys, el.name, mags), None, "stars"


def reduce_frame(cut: Cutout, stars: pd.DataFrame, tmass: pd.DataFrame | None = None, host=None,
                 model: str | None = None, window: tuple[int, int] | None = None,
                 trace_shift: float | None = None, min_trace_snr: float = 30.0,
                 reject_doubled: bool = True, gdps: bool = True) -> FrameSpectrum:
    """Extract the target in one cutout.

    stars: Gaia-like catalogue (ra, dec, mag) for the trace geometry and profiles. tmass: 2MASS
    rows for the flux tie (skipped when None). host: (dx, profile) from `host.host_profile`.
    model, window: per-row model ("linear", "host+linear", "host") and its column range about the
    trace; defaults depend on whether a host profile is given.
    trace_shift: x offset (px) of the trace from the star-plane prediction; None fits it from
    the target's own trace. A target fainter than its host needs it measured on imaging, since
    the fit then follows the host.
    reject_doubled: refuse a frame whose star traces show a second image (`geometry.doubling`).
    gdps: place traces from the exposure pointing with the SSC optical models and search narrow
    windows about them (`gdps.trace_prior`); grism wavelengths then come from the model's
    dispersion (`gdps.wavelength_solution`), prism ones from the edges. Frames where that finds
    fewer than `MIN_PRIOR_STARS` isolated stars keep the wide search and edge-based wavelengths.
    """
    el = ELEMENTS[cut.element]
    det = cut.detector
    sx, sy, inside = star_pixels(cut, stars)
    mags = stars.mag.values if "mag" in stars else None
    traces, prior, trace_model = _star_traces(cut, sx[inside], sy[inside], None if mags is None else mags[inside],
                                              gdps)
    dbl = doubling(cut, traces, el.name)
    if reject_doubled and dbl["second"] > DOUBLED:
        raise ValueError(
            f"doubled traces: a second image {dbl['offset']:+d} px across the dispersion at about "
            f"{dbl['second']:.0%} of the first (median of {dbl['n']} stars), from a pointing jump during the exposure"
        )
    geom = fit_geometry(traces, el.name, det, prior=prior)
    profile = cross_profile(cut, traces)
    pos = predict_trace(cut, geom)
    if trace_shift is None:
        pos = refine_trace(cut, pos, profile, host)
    else:
        pos.shift = float(trace_shift)
    rows = extract_rows(cut, pos, profile, host=host, model=model, window=window)

    xabs, yabs = cut.xpix + cut.x0, cut.ypix + cut.y0
    fallback = geometry_solution(geom, xabs, yabs)
    on = rows.frac.between(0, 1)
    snr = np.nansum(rows.counts[on]) / np.sqrt(np.nansum(rows.counts_err[on] ** 2))
    wl_dy = None
    if prior is not None and el.name in MODEL_WAVELENGTHS:
        sol, src, wl_dy = wavelength_solution(geom, xabs, yabs)
    else:
        yb = yr = np.nan
        if snr > min_trace_snr:
            top, bot = edge_crossings(rows.counts.values, rows.row.values.astype(float), el)
            yb, yr = (top, bot) if el.blue_up else (bot, top)
        sol, src = solve_rows(el.name, det, yb, yr, fallback)

    table = load_absflux(el.name, det)
    wl, sens = sol.evaluate(rows.row.values, table)
    tie, tie_stars = FluxTie.none(), pd.DataFrame()
    if tmass is not None and len(tmass):
        tx, ty, tin = star_pixels(cut, tmass)
        tie, tie_stars = tie_2mass(cut, tmass[tin], tx[tin], ty[tin], geom, table)
    fac = tie.factor(wl)
    rows["wavelength_nm"], rows["sens"] = wl, sens
    rows["flam"], rows["flam_err"] = rows.counts / sens * fac, rows.counts_err / sens * fac
    meta = dict(
        obs_id=cut.meta.get("OBS_ID"), element=el.name, detector=det, mjd_mid=cut.meta.get("MJD_MID"),
        exptime=cut.meta.get("EXPTIME"), level=cut.meta.get("LEVEL"),
        trace_model=trace_model, x_direct=float(xabs), y_direct=float(yabs),
        trace_dx=pos.dx, trace_tilt=pos.tilt, trace_shift=pos.shift,
        trace_refined_bands=pos.refined_bands, trace_snr=float(snr), wavelength_from=src, wavelength_dy=wl_dy,
        y_blue=sol.y_blue, y_red=sol.y_red, stretch=sol.stretch,
        y_blue_geometry=fallback.y_blue, y_red_geometry=fallback.y_red,
        geometry=geom.summary(), nstars_profile=profile.nstars, doubling=dbl,
        tie=dict(dJ=tie.dJ, dH=tie.dH, eJ=tie.eJ, eH=tie.eH, n=tie.n, source=tie.source),
        model=model or ("host+linear" if host is not None else "linear"), window=window,
    )
    return FrameSpectrum(rows, meta)


@dataclass
class TargetResult:
    ra: float
    dec: float
    frames: list[FrameSpectrum] = field(default_factory=list)
    combined: dict[str, pd.DataFrame] = field(default_factory=dict)
    failed: dict[str, str] = field(default_factory=dict)


def reduce_target(ra: float, dec: float, elements=("PRISM", "GRISM"), obs_ids=None, host: str | None = "legacy",
                  bin_nm: float = 25.0, workers: int = 4, cutouts: list[Cutout] | None = None,
                  stars: pd.DataFrame | None = None, tmass: pd.DataFrame | None = None,
                  trace_shift: float | None = None, reject_doubled: bool = True, gdps: bool = True) -> TargetResult:
    """Reduce every L2 slitless exposure covering (ra, dec), or the given cutouts."""
    from . import catalogs

    res = TargetResult(ra, dec)
    if cutouts is None:
        from .l2 import l2_cutout
        from .mast import find_exposures

        exps = find_exposures(ra, dec, elements=tuple(e.upper() for e in elements), calib_level=2)
        names = list(exps.obs_id)
        if obs_ids:
            # obs_ids MAST's search does not list yet (files already on the public S3 bucket) are read
            # all the same: retrieve_product serves them, and l2_cutout drops any that miss the target
            names = [o for o in names if o in set(obs_ids)] + [o for o in obs_ids if o not in set(names)]

        def get(obs):
            el = obs.rsplit("_", 1)[-1].upper()
            try:
                return l2_cutout(obs, ra, dec, half_x=4096, half_y=HALF_ROWS.get(el, 600))
            except Exception as ex:  # one bad file should not stop the rest
                res.failed[obs] = f"cutout: {ex}"
                return None

        with ThreadPoolExecutor(workers) as ex:
            cutouts = [c for c in ex.map(get, names) if c is not None]
    if stars is None:
        stars = catalogs.gaia(ra, dec, 0.25)
    elif "mag" not in stars and "phot_g_mean_mag" in stars:
        stars = stars.rename(columns={"phot_g_mean_mag": "mag"})
    tmass = catalogs.tmass(ra, dec, 0.25) if tmass is None else tmass
    img = None
    if host == "legacy":
        try:
            img = catalogs.legacy_image(ra, dec, "z", size=241)
        except Exception as ex:
            log.warning("no Legacy Surveys image (%s); extracting without a host model", ex)
    for cut in cutouts:
        hp = None
        if img is not None and cut.wcs is not None:
            from .host import host_profile

            try:
                hp = host_profile(img[0], img[1], cut)
            except ValueError:
                hp = None
        try:
            res.frames.append(reduce_frame(cut, stars, tmass, host=hp, trace_shift=trace_shift,
                                           reject_doubled=reject_doubled, gdps=gdps))
        except Exception as ex:
            res.failed[str(cut.meta.get("OBS_ID"))] = f"extract: {ex}"
    for el in {f.meta["element"] for f in res.frames}:
        fr = [f for f in res.frames if f.meta["element"] == el]
        res.combined[el] = combine(fr, default_bins(el, bin_nm))
    return res
