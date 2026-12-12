"""Detector positions of sky coordinates in L1 exposures, from the pointing in meta.wcsinfo and pysiaf.

L1 files carry no WCS. The prediction has been seen off by up to ~25 rows near detector edges, and
it moves by several pixels between SIAF releases, so treat it as a starting point to refine with
stars on the same exposure.
"""

from __future__ import annotations

import threading
from functools import lru_cache

import numpy as np

REF_BORDER = 4  # reference pixels around the L1 array; the SIAF science frame (4088 px, 1-based) excludes them

_lock = threading.Lock()  # pysiaf apertures hold their attitude as state


@lru_cache(maxsize=1)
def _siaf():
    try:
        import pysiaf
    except ImportError as e:
        raise ImportError("predicting L1 positions needs pysiaf: pip install 'roman-slitless[siaf]'") from e
    return pysiaf.Siaf("Roman")


def _aperture(name: str) -> str:
    name = str(name).upper()
    return name if "_" in name else f"{name}_FULL"


def predict_position(wcsinfo, ra, dec, detector: str | None = None, frame: str = "l1"):
    """(x, y) of (ra, dec) on `detector` ('WFI11' or 'WFI11_FULL'; default the exposure's own aperture).

    `wcsinfo` is the exposure's meta.wcsinfo (ra_ref, dec_ref, roll_ref, aperture_name) or the same
    keys in upper case, as L1 cutouts carry them (APERNAME for the aperture). frame='l1' gives
    0-based pixels of the 4096-pixel L1 array; frame='sci' gives pysiaf's 1-based science frame.
    ra and dec may be arrays.
    """
    if frame not in ("l1", "sci"):
        raise ValueError("frame must be 'l1' or 'sci'")
    w = {str(k).lower(): v for k, v in dict(wcsinfo).items()}
    siaf = _siaf()
    from pysiaf.utils import rotations

    name = w.get("aperture_name") or w.get("apername")
    if not name:
        raise KeyError("wcsinfo has no aperture_name")
    ref = siaf[_aperture(name)]
    ap = siaf[_aperture(detector)] if detector else ref
    att = rotations.attitude(ref.V2Ref, ref.V3Ref, float(w["ra_ref"]), float(w["dec_ref"]), float(w["roll_ref"]))
    with _lock:
        ap.set_attitude_matrix(att)
        x, y = ap.sky_to_sci(ra, dec)
    shift = REF_BORDER - 1 if frame == "l1" else 0
    x, y = np.asarray(x, float) + shift, np.asarray(y, float) + shift
    if np.ndim(ra) == 0 and np.ndim(dec) == 0:
        return float(x), float(y)
    return x, y
