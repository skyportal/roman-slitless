"""Cutouts of Roman L2 (cal) prism and grism exposures, read from MAST with ranged reads.

A cutout needs the YAML tree (for the WCS), the block index and the chunks holding its rows:
about 40 MB of a 207 MB file for 1200 full-width rows.
"""

from __future__ import annotations

import io
import re
import warnings

import numpy as np
from astropy.io import fits

from .asdf_blocks import Block, block_index, find_array, read_tree
from .cutout import Cutout
from .mast import RangeFile

ARRAYS = (("data", "sci"), ("err", "err"), ("dq", "dq"))


def _tree_with_wcs_blocks(f, tree: bytes, index: list[int]) -> bytes:
    """The tree plus any small blocks right after it that the WCS distortion refers to."""
    text = tree.decode(errors="replace")
    i = text.find("\n    wcs: ")
    if i < 0:
        return tree
    w = text[i:]
    m = re.search(r"\n {0,4}\w", w[10:])
    w = w[:m.start() + 10] if m else w
    nblk = max((int(x) + 1 for x in re.findall(r"source: (\d+)", w)), default=0)
    if nblk == 0:
        return tree
    stop = index[nblk] if nblk < len(index) else f.size
    return tree + f.pread(len(tree), stop - len(tree))


def _float(node, key):
    v = node.get(key) if node is not None else None
    return float(v) if v is not None else None


def _meta(node) -> dict:
    meta = node["meta"]
    ex, ph, inst = meta["exposure"], meta["photometry"], meta["instrument"]
    pt, va = meta.get("pointing"), meta.get("velocity_aberration")
    t0, t1 = ex["start_time"].mjd, ex["end_time"].mjd
    return dict(
        FILTER=str(inst["optical_element"]).upper(), DETECTOR=str(inst["detector"]).upper(),
        MJD_STRT=t0, MJD_END=t1, MJD_MID=(t0 + t1) / 2, EXPTIME=float(ex["exposure_time"]),
        MA_TABLE=str(ex["ma_table_name"]), NRESULT=int(ex["nresultants"]), FRAMTIME=float(ex["frame_time"]),
        BUNIT="DN/s", PHOTMJSR=float(ph["conversion_megajanskys"] or -1), PIXAR_SR=float(ph["pixel_area"] or -1),
        LEVEL=2,
        # Pointing for the GDPS trace model (gdps.Pointing.from_meta).
        RA_V1=_float(pt, "ra_v1"), DEC_V1=_float(pt, "dec_v1"), PA_V3=_float(pt, "pa_v3"),
        APERTURE=str(pt.get("target_aperture")) if pt is not None else None,
        APER_RA=_float(pt, "target_ra"), APER_DEC=_float(pt, "target_dec"), PA_APER=_float(pt, "pa_aperture"),
        VA_SCALE=_float(va, "scale_factor"), CAL_VER=str(meta.get("calibration_software_version") or ""),
    )


def l2_meta(obs_id: str, f: RangeFile | None = None) -> dict:
    """The exposure and pointing keywords of an L2 file (`Cutout.meta`), read without its pixels."""
    import asdf
    import roman_datamodels  # noqa: F401  (registers the Roman tags)

    f = f or RangeFile(f"{obs_id}_cal.asdf")
    head = _tree_with_wcs_blocks(f, read_tree(f), block_index(f.tail))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with asdf.open(io.BytesIO(head), lazy_load=True, memmap=False) as af:
            return dict(OBS_ID=obs_id, **_meta(af.tree["roman"]))


def l2_cutout(obs_id: str, ra: float, dec: float, half_x: int = 128, half_y: int | None = None,
              f: RangeFile | None = None) -> Cutout | None:
    """Box of (2 half_x + 1) x (2 half_y + 1) pixels around (ra, dec), or None if it is off the detector.

    `obs_id` is e.g. 'r0102206124001002001_0001_wfi04_prism'. Needs the `roman` extra for the WCS.
    """
    import asdf
    import roman_datamodels  # noqa: F401  (registers the Roman tags)

    half_y = half_y or half_x
    f = f or RangeFile(f"{obs_id}_cal.asdf")
    tree = read_tree(f)
    index = block_index(f.tail)
    text = tree.decode(errors="replace")
    head = _tree_with_wcs_blocks(f, tree, index)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with asdf.open(io.BytesIO(head), lazy_load=True, memmap=False) as af:
            node = af.tree["roman"]
            wcs = node["meta"]["wcs"]
            meta = dict(OBS_ID=obs_id, RA_TARG=ra, DEC_TARG=dec, **_meta(node))
            x, y = wcs.invert(ra, dec)
            info = {k: find_array(text, k) for k, _ in ARRAYS}
            ny, nx = info["data"].shape
            if not (np.isfinite(x) and np.isfinite(y)) or not (0 <= x < nx and 0 <= y < ny):
                return None
            xc, yc = int(round(x)), int(round(y))
            x0, x1 = max(xc - half_x, 0), min(xc + half_x + 1, nx)
            y0, y1 = max(yc - half_y, 0), min(yc + half_y + 1, ny)
            try:
                sip = wcs.to_fits_sip(bounding_box=((x0, x1 - 1), (y0, y1 - 1)), max_pix_error=0.01, degree=None,
                                      verbose=False)
            except Exception:
                sip = fits.Header()
    if "CRPIX1" in sip:
        sip["CRPIX1"] -= x0
        sip["CRPIX2"] -= y0
    arrays = {}
    for key, name in ARRAYS:
        a = info[key]
        rows = Block(f, index[a.source]).rows(a, y0, y1)[:, x0:x1]
        arrays[name] = rows.astype(np.float32) if a.dtype.kind == "f" else rows.astype(np.uint32)
    meta["NBYTES"] = int(f.nbytes)
    return Cutout(arrays["sci"], arrays["err"], arrays["dq"], x0, y0, float(x - x0), float(y - y0), meta, sip)
