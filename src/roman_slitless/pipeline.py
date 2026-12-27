"""End-to-end reduction: exposures of a target -> per-exposure spectra -> combined spectrum per element."""

from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .calib import ELEMENTS, FluxTie, load_absflux
from .cutout import Cutout
from .extract import (
    cross_profile,
    extract_rows,
    geometry_solution,
    lock_trace,
    null_fluxes,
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
                 reject_doubled: bool = True, gdps: bool = True, sharp_host: bool = False) -> FrameSpectrum:
    """Extract the target in one cutout.

    stars: Gaia-like catalogue (ra, dec, mag) for the trace geometry and profiles. tmass: 2MASS
    rows for the flux tie (skipped when None). host: (dx, profile) from `host.host_profile`.
    model, window: per-row model ("linear", "host+linear", "host") and its column range about the
    trace; defaults depend on whether a host profile is given.
    trace_shift: x offset (px) of the trace from the star-plane prediction; None fits it from
    the target's own trace. A target fainter than its host needs it measured on imaging, since
    the fit then follows the host.
    reject_doubled: refuse a frame whose star traces show a second image or are blurred (`geometry.doubling`).
    gdps: place traces from the exposure pointing with the SSC optical models and search narrow
    windows about them (`gdps.trace_prior`); grism wavelengths then come from the model's
    dispersion (`gdps.wavelength_solution`), prism ones from the edges. Frames where that finds
    fewer than `MIN_PRIOR_STARS` isolated stars keep the wide search and edge-based wavelengths.
    sharp_host: the host profile has Roman's resolution, so it can place a trace too faint to place itself
    (`extract.lock_trace`).

    meta["trace_snr"] is the target's S/N from the pixel errors; meta["detection"] divides it by the scatter
    of the same fit at positions beside the target (meta["null_scatter"]), which a wrong host model raises.
    """
    el = ELEMENTS[cut.element]
    det = cut.detector
    sx, sy, inside = star_pixels(cut, stars)
    mags = stars.mag.values if "mag" in stars else None
    traces, prior, trace_model = _star_traces(cut, sx[inside], sy[inside], None if mags is None else mags[inside],
                                              gdps)
    dbl = doubling(cut, traces, el.name)
    if reject_doubled and dbl["second"] > DOUBLED:
        keep = "; reject_doubled=False (--keep-doubled) extracts it anyway"
        if not dbl["separate"]:
            raise ValueError(
                f"blurred traces: {dbl['second']:.0%} of the peak {abs(dbl['offset'])} px across the dispersion "
                f"(median of {dbl['n']} stars), with no separate second image{keep}, at lower spectral resolution"
            )
        raise ValueError(
            f"doubled traces: a second image {dbl['offset']:+d} px across the dispersion at about "
            f"{dbl['second']:.0%} of the first (median of {dbl['n']} stars), from a pointing jump during the "
            f"exposure{keep}"
        )
    geom = fit_geometry(traces, el.name, det, prior=prior)
    profile = cross_profile(cut, traces)
    pos = predict_trace(cut, geom)
    if trace_shift is None:
        pos = refine_trace(cut, pos, profile, host)
        if sharp_host and host is not None and pos.refined_bands < 3:
            pos = lock_trace(cut, pos, profile, host)
    else:
        pos.shift = float(trace_shift)
    rows = extract_rows(cut, pos, profile, host=host, model=model, window=window)

    xabs, yabs = cut.xpix + cut.x0, cut.ypix + cut.y0
    fallback = geometry_solution(geom, xabs, yabs)
    on = rows.frac.between(0, 1)
    target_err = np.sqrt(np.nansum(rows.counts_err[on] ** 2))
    snr = np.nansum(rows.counts[on]) / target_err
    null = null_fluxes(cut, pos, profile, rows, host) if model is None and window is None else None
    scatter = null_scatter(null)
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
    tie, tie_stars = FluxTie.none(), pd.DataFrame()
    if tmass is not None and len(tmass):
        tx, ty, tin = star_pixels(cut, tmass)
        tie, tie_stars = tie_2mass(cut, tmass[tin], tx[tin], ty[tin], geom, table)
    if sol is None:
        raise ValueError("no wavelength solution: no measured trace edges and no edge planes from the stars")
    calibrate_rows(rows, sol, tie, table)
    if not np.isfinite(rows.wavelength_nm).any():
        raise ValueError(f"no finite wavelengths from the {src} row solution (stretch {sol.stretch})")
    if not np.isfinite(rows.flam).any():
        raise ValueError("no finite fluxes on the target's trace")
    meta = dict(
        obs_id=cut.meta.get("OBS_ID"), element=el.name, detector=det, mjd_mid=cut.meta.get("MJD_MID"),
        exptime=cut.meta.get("EXPTIME"), level=cut.meta.get("LEVEL"),
        trace_model=trace_model, x_direct=float(xabs), y_direct=float(yabs),
        trace_dx=pos.dx, trace_tilt=pos.tilt, trace_shift=pos.shift,
        trace_refined_bands=pos.refined_bands, trace_locked=pos.locked, trace_snr=float(snr),
        null_scatter=scatter, detection=float(snr / max(scatter, 1.0)) if np.isfinite(scatter) else float(snr),
        wavelength_from=src, wavelength_dy=wl_dy,
        y_blue=sol.y_blue, y_red=sol.y_red, stretch=sol.stretch,
        y_blue_geometry=fallback.y_blue, y_red_geometry=fallback.y_red,
        geometry=geom.summary(), nstars_profile=profile.nstars, doubling=dbl,
        tie=dict(dJ=tie.dJ, dH=tie.dH, eJ=tie.eJ, eH=tie.eH, n=tie.n, source=tie.source),
        model=model or ("host+linear" if host is not None else "linear"), window=window,
    )
    fs = FrameSpectrum(rows, meta)
    # solution and tie: for apply_light_offset; null: for detection
    fs.calibration = dict(solution=sol, tie=tie,
                          null=None if null is None else null | dict(target=float(np.nansum(rows.counts[on])),
                                                                     target_err=float(target_err)))
    return fs


def null_scatter(null: dict | None) -> float:
    """rms of the null positions' flux over error; about 1 when the model leaves only noise in the data."""
    if null is None:
        return float("nan")
    f, e = np.array(null["flux"]), np.array(null["err"])
    ok = e > 0
    return float(np.sqrt(np.mean((f[ok] / e[ok]) ** 2))) if ok.any() else float("nan")


# Below this `detection` a visit cannot be told from host residuals: on 12 supernovae, four of the nine
# visits at 3-5 came out 1.8 to 3.5 times brighter than imaging in some band.
MIN_DETECTION = 5.0


def detection(frames: list[FrameSpectrum]) -> float:
    """Trace S/N of the frames together over the scatter of the null positions summed the same way.

    Host residuals repeat from frame to frame at one roll angle, so they are summed before their scatter is taken.
    """
    nulls = [f.calibration["null"] for f in frames if f.calibration and f.calibration.get("null")]
    if not nulls:
        return float("nan")
    w = np.array([1 / n["target_err"] ** 2 for n in nulls])
    snr = np.sum(w * [n["target"] for n in nulls]) / np.sqrt(w.sum())
    f, e = np.array([n["flux"] for n in nulls]), np.array([n["err"] for n in nulls])
    v = np.divide(1.0, e**2, out=np.zeros_like(e), where=e > 0)
    ivar = v.sum(axis=0)
    ok = ivar > 0
    z = (v * f).sum(axis=0)[ok] / np.sqrt(ivar[ok])
    return float(snr / max(np.sqrt(np.mean(z**2)), 1.0)) if ok.any() else float(snr)


def calibrate_rows(rows: pd.DataFrame, sol, tie: FluxTie, table=None) -> None:
    """Wavelengths, sensitivity and fluxes per row from a row solution and flux tie (in place)."""
    wl, sens = sol.evaluate(rows.row.values, table)
    fac = tie.factor(wl)
    rows["wavelength_nm"], rows["sens"] = wl, sens
    rows["flam"], rows["flam_err"] = rows.counts / sens * fac, rows.counts_err / sens * fac


def drow_dsky(cut: Cutout, ra: float, dec: float, step_arcsec: float = 1.0):
    """Rows the target's trace moves per arcsec of sky offset east and north: (dy/dE, dy/dN)."""
    y0 = cut.world_to_pix(ra, dec)[1][0]
    ye = cut.world_to_pix(ra + step_arcsec / 3600 / np.cos(np.radians(dec)), dec)[1][0]
    yn = cut.world_to_pix(ra, dec + step_arcsec / 3600)[1][0]
    return [float((ye - y0) / step_arcsec), float((yn - y0) / step_arcsec)]


def edge_shift(meta: dict) -> float | None:
    """Rows by which the measured trace edges sit from the star geometry's prediction (None without an edge).
    With both edges, their mean: a shift of the light, not a change in the trace's length."""
    db, dr = meta["y_blue"] - meta["y_blue_geometry"], meta["y_red"] - meta["y_red_geometry"]
    return {"edges": (db + dr) / 2, "red edge": dr, "blue edge": db}.get(meta.get("wavelength_from"))


def fit_light_offset(frames, min_frames: int = 2, clip: float = 3.0, floor_rows: float = 2.0) -> dict | None:
    """Where the target's light is relative to the extraction position, from its frames with measured edges.

    Frames taken at different roll angles project a sky offset onto the dispersion differently, so the
    edge shifts (`edge_shift`) of frames whose wavelengths come from their own edges fix the offset in both
    directions; at one roll angle only its component along that dispersion (a least-norm solution).
    Robust: frames more than max(clip x MAD, floor_rows) from the fit are dropped. None when fewer than
    min_frames frames have edges.
    """
    A, s = [], []
    for f in frames:
        d, J = edge_shift(f.meta), f.meta.get("drow_dsky")
        if d is None or J is None or not (np.isfinite(d) and np.all(np.isfinite(J))):
            continue
        A.append(J)
        s.append(d)
    if len(s) < min_frames:
        return None
    A, s = np.asarray(A, float), np.asarray(s, float)
    keep = np.ones(len(s), bool)
    for _ in range(10):
        off = np.linalg.lstsq(A[keep], s[keep], rcond=1e-3)[0]
        res = s - A @ off
        new = np.abs(res) <= max(clip * 1.4826 * np.median(np.abs(res[keep])), floor_rows)
        if new.sum() < min_frames or (new == keep).all():
            break
        keep = new
    sv = np.linalg.svd(A[keep], compute_uv=False)
    return dict(east_arcsec=float(off[0]), north_arcsec=float(off[1]), n_frames=int(keep.sum()), n_edges=len(s),
                rms_rows=float(np.sqrt(np.mean(res[keep] ** 2))), rank=int((sv > 0.1 * sv[0]).sum()))


def apply_light_offset(frames, offset: dict, min_rows: float = 0.5) -> int:
    """Shift the wavelengths of frames that had no edge of their own (wavelength_from "geometry") by the
    fitted light offset projected onto their dispersion; returns how many were shifted."""
    n = 0
    off = np.array([offset["east_arcsec"], offset["north_arcsec"]])
    for f in frames:
        J, cal = f.meta.get("drow_dsky"), getattr(f, "calibration", None)
        if f.meta.get("wavelength_from") != "geometry" or J is None or cal is None:
            continue
        d = float(np.dot(J, off))
        f.meta["light_offset_rows"] = d
        if abs(d) < min_rows:
            continue
        sol = cal["solution"].shifted(d)
        calibrate_rows(f.rows, sol, cal["tie"])
        cal["solution"] = sol
        f.meta.update(wavelength_from="geometry+offset", y_blue=sol.y_blue, y_red=sol.y_red)
        n += 1
    return n


@dataclass
class TargetResult:
    ra: float
    dec: float
    frames: list[FrameSpectrum] = field(default_factory=list)
    combined: dict[str, pd.DataFrame] = field(default_factory=dict)
    failed: dict[str, str] = field(default_factory=dict)
    light_offset: dict | None = None
    detection: dict[str, float] = field(default_factory=dict)


@contextmanager
def progress(on: bool = True):
    """Show the package's progress messages while inside; on stderr unless logging is already configured."""
    lg = logging.getLogger("roman_slitless")
    if not on or lg.isEnabledFor(logging.INFO):
        yield
        return
    handler = None
    if not lg.handlers and not logging.getLogger().handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S"))
        lg.addHandler(handler)
    level = lg.level
    lg.setLevel(logging.INFO)
    try:
        yield
    finally:
        lg.setLevel(level)
        if handler is not None:
            lg.removeHandler(handler)


def reduce_target(ra: float, dec: float, elements=("PRISM", "GRISM"), obs_ids=None, host: str | None = "auto",
                  bin_nm: float = 25.0, workers: int = 4, cutouts: list[Cutout] | None = None,
                  stars: pd.DataFrame | None = None, tmass: pd.DataFrame | None = None,
                  trace_shift: float | None = None, reject_doubled: bool = True, gdps: bool = True,
                  light_offset: bool = True, verbose: bool = True) -> TargetResult:
    """Reduce every L2 slitless exposure covering (ra, dec), or the given cutouts.

    host: images for the host's cross-dispersion profile: "roman" (direct images of the position), "legacy"
    (Legacy Surveys z, too blurred when the host or a neighbour is sharp within about 10 px), "auto" (Roman where
    it has images, else Legacy) or None. `TargetResult.detection` has each element's `detection`.
    light_offset: fit where the light is from the frames with measured trace edges and shift the wavelengths
    of the frames without (`fit_light_offset`, `apply_light_offset`); the fit is in `TargetResult.light_offset`.
    verbose: report each step and each frame's outcome as it goes (`progress`). Frames that fail are in
    `TargetResult.failed` with the reason either way.
    """
    with progress(verbose):
        return _reduce_target(ra, dec, elements, obs_ids, host, bin_nm, workers, cutouts, stars, tmass,
                              trace_shift, reject_doubled, gdps, light_offset)


def _reduce_target(ra, dec, elements, obs_ids, host, bin_nm, workers, cutouts, stars, tmass, trace_shift,
                   reject_doubled, gdps, light_offset) -> TargetResult:
    from . import __version__, catalogs

    log.info("roman-slitless %s", __version__)
    res = TargetResult(ra, dec)
    if cutouts is None:
        from .l2 import l2_cutout
        from .mast import find_exposures

        log.info("searching MAST for L2 %s exposures covering %.6f %+.6f", "/".join(elements), ra, dec)
        exps = find_exposures(ra, dec, elements=tuple(e.upper() for e in elements), calib_level=2)
        names = list(exps.obs_id)
        if obs_ids:
            # obs_ids MAST's search does not list yet (files already on the public S3 bucket) are read
            # all the same: retrieve_product serves them
            unlisted = [o for o in obs_ids if o not in set(names)]
            names = [o for o in names if o in set(obs_ids)] + unlisted
            if unlisted:
                log.info("MAST's search does not list %d of the exposures in obs_ids here; reading them by name",
                         len(unlisted))
        if not names:
            log.warning("MAST's search lists no L2 %s exposure covering %.6f %+.6f; it can miss public files, "
                        "which obs_ids reads by name", "/".join(elements), ra, dec)
        else:
            log.info("reading %d exposures from MAST (about 1 min each, %d at a time)", len(names), workers)

        def get(obs):
            el = obs.rsplit("_", 1)[-1].upper()
            t0 = time.monotonic()
            try:
                cut = l2_cutout(obs, ra, dec, half_x=4096, half_y=HALF_ROWS.get(el, 600))
            except Exception as ex:  # one bad file should not stop the rest
                res.failed[obs] = f"cutout: {ex}"
                log.warning("%s: no cutout: %s", obs, ex)
                return None
            if cut is None:
                res.failed[obs] = "cutout: the target is off this detector"
                log.warning("%s: the target is off this detector", obs)
                return None
            log.info("%s: read in %.0f s", obs, time.monotonic() - t0)
            return cut

        with ThreadPoolExecutor(workers) as ex:
            cutouts = [c for c in ex.map(get, names) if c is not None]
    if stars is None or tmass is None:
        log.info("querying Gaia DR3 and 2MASS within 0.25 deg")
    if stars is None:
        stars = catalogs.gaia(ra, dec, 0.25)
    elif "mag" not in stars and "phot_g_mean_mag" in stars:
        stars = stars.rename(columns={"phot_g_mean_mag": "mag"})
    tmass = catalogs.tmass(ra, dec, 0.25) if tmass is None else tmass
    log.info("%d Gaia stars for the trace geometry, %d 2MASS stars for the flux tie", len(stars), len(tmass))
    img, images = None, []
    if host not in (None, "auto", "roman", "legacy"):
        raise ValueError(f"host is None, 'auto', 'roman' or 'legacy', not {host!r}")
    if host in ("auto", "roman") and cutouts:
        from .host import roman_images

        # A MAST failure stops the reduction: falling back would report a faint target as undetected.
        images = roman_images(ra, dec)
        log.info("host model from %s", ", ".join(f"{c.meta.get('OBS_ID')}" for c in images) or "no Roman image")
    if host == "legacy" or (host == "auto" and cutouts and not images):
        try:
            img = catalogs.legacy_image(ra, dec, "z", size=241)
        except Exception as ex:
            log.warning("no Legacy Surveys image (%s); extracting without a host model", ex)
    for cut in cutouts:
        hp, source = None, None
        if (images or img is not None) and cut.wcs is not None:
            from .host import host_profile, roman_host_profile

            try:
                hp = roman_host_profile(images, cut) if images else host_profile(img[0], img[1], cut)
                source = "roman" if images else "legacy"
            except ValueError:
                pass
        try:
            fs = reduce_frame(cut, stars, tmass, host=hp, trace_shift=trace_shift, reject_doubled=reject_doubled,
                              gdps=gdps, sharp_host=source == "roman")
        except Exception as ex:
            res.failed[str(cut.meta.get("OBS_ID"))] = f"extract: {ex}"
            log.warning("%s: not extracted: %s", cut.meta.get("OBS_ID"), ex)
            continue
        m = fs.meta
        m["host"] = source
        log.info("%s: extracted (%s traces, wavelengths from %s, trace S/N %.0f, detection %.1f, %s tie from %d stars)",
                 m["obs_id"], m["trace_model"], m["wavelength_from"], m["trace_snr"], m["detection"],
                 m["tie"]["source"], m["tie"]["n"])
        if cut.wcs is not None:
            try:
                fs.meta["drow_dsky"] = drow_dsky(cut, ra, dec)
            except Exception:
                pass
        res.frames.append(fs)
    # Frames too faint to measure their own trace edges take their wavelengths from the star geometry at the
    # extraction position. When the light sits elsewhere (a TNS position off the source, a host's light away
    # from the transient) their lines shift by tens of nm; the bright frames' edges say where it is.
    res.light_offset = fit_light_offset(res.frames) if light_offset else None
    if res.light_offset:
        res.light_offset["frames_shifted"] = apply_light_offset(res.frames, res.light_offset)
    for el in {f.meta["element"] for f in res.frames}:
        fr = [f for f in res.frames if f.meta["element"] == el]
        res.combined[el] = combine(fr, default_bins(el, bin_nm))
        res.detection[el] = detection(fr)
        log.info("%s: %d frames combined", el, len(fr))
        if res.detection[el] < MIN_DETECTION:
            log.warning("%s: the target is not detected (%.1f, needs %g): the spectrum may be host residuals",
                        el, res.detection[el], MIN_DETECTION)
    if not res.frames:
        log.warning("no frame was extracted; TargetResult.failed has the reason for each")
    elif res.failed:
        log.info("%d frames failed; TargetResult.failed has the reasons", len(res.failed))
    return res
