"""SkyPortal payloads for extracted spectra (POST /api/spectra) and a summary for analysis callbacks."""

from __future__ import annotations

import numpy as np
import pandas as pd
from astropy.time import Time

from .spectrum import SI_TO_CGS, FrameSpectrum

UNITS = "erg/s/cm/cm/AA"
ORIGIN = "roman-slitless"


def jsonable(x):
    """Plain Python values with NaN and inf as None, which strict JSON parsers accept."""
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, list | tuple):
        return [jsonable(v) for v in x]
    if isinstance(x, np.generic):
        x = x.item()
    if isinstance(x, float) and not np.isfinite(x):
        return None
    return x


def spectrum_payload(obj_id: str, binned: pd.DataFrame, frames: list[FrameSpectrum], instrument_id: int,
                     group_ids=(), label: str | None = None, origin: str = ORIGIN) -> dict:
    """A /api/spectra body from binned f_lambda (W m^-2 nm^-1) and the exposures that went into it."""
    b = binned[np.isfinite(binned.flam) & np.isfinite(binned.flam_err) & (binned.flam_err > 0)]
    mjds = [f.meta["mjd_mid"] for f in frames if f.meta.get("mjd_mid")]
    element = frames[0].meta["element"] if frames else ""
    return jsonable(dict(
        obj_id=obj_id,
        instrument_id=int(instrument_id),
        observed_at=Time(float(np.mean(mjds)), format="mjd").isot if mjds else None,
        wavelengths=(b.wavelength_nm * 10).round(3).tolist(),
        fluxes=(b.flam * SI_TO_CGS).tolist(),
        errors=(b.flam_err * SI_TO_CGS).tolist(),
        units=UNITS,
        type="source",
        origin=origin,
        label=label or f"Roman WFI {element.lower()}",
        group_ids=list(group_ids),
        altdata=dict(
            element=element,
            exposures=[{k: f.meta.get(k) for k in ("obs_id", "detector", "mjd_mid", "exptime", "wavelength_from",
                                                     "trace_shift", "trace_snr", "detection", "host", "tie")}
                       for f in frames],
        ),
    ))


def analysis_results(result) -> dict:
    """Summary of a TargetResult for an analysis-service callback ({results, plots})."""
    out = {"ra": result.ra, "dec": result.dec, "failed": result.failed, "elements": {}}
    for el, comb in result.combined.items():
        fr = [f for f in result.frames if f.meta["element"] == el]
        good = comb[np.isfinite(comb.flam)]
        snr = good.flam / good.flam_err
        out["elements"][el] = dict(
            nframes=len(fr),
            obs_ids=[f.meta["obs_id"] for f in fr],
            wavelength_nm=[float(good.wavelength_nm.min()), float(good.wavelength_nm.max())] if len(good) else None,
            median_snr_per_bin=float(np.median(snr)) if len(good) else None,
            detection=result.detection.get(el),
            synth_J=[f.synth_mag("J") for f in fr],
            synth_H=[f.synth_mag("H") for f in fr],
        )
    return jsonable({"results": out, "plots": []})
