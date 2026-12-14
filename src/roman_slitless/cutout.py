"""A detector cutout around a target: count-rate image, errors, flags and where the target lands."""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

# Roman DQ bits. Many bad L2 pixels carry HOT, NO_GAIN_VALUE, UNRELIABLE_SLOPE or OTHER_BAD_PIXEL
# without DO_NOT_USE (13-39% of them are > 8 sigma off). SATURATED and JUMP_DET rates come from
# the reads before saturation or around the jump, and stay in.
DO_NOT_USE, HOT, NO_GAIN_VALUE, UNRELIABLE_SLOPE, OTHER_BAD_PIXEL = 1, 1 << 11, 1 << 19, 1 << 24, 1 << 30
BAD_DQ = DO_NOT_USE | HOT | NO_GAIN_VALUE | UNRELIABLE_SLOPE | OTHER_BAD_PIXEL


@dataclass
class Cutout:
    """Rows y0:y0+ny and columns x0:x0+nx of one detector, in DN/s.

    `xpix`, `ypix` are the target's direct-image position in cutout pixels (0-based). `meta`
    holds the exposure keywords (OBS_ID, FILTER, DETECTOR, MJD_MID, EXPTIME, ...).
    """

    sci: np.ndarray
    err: np.ndarray
    dq: np.ndarray
    x0: int
    y0: int
    xpix: float
    ypix: float
    meta: dict = field(default_factory=dict)
    header: fits.Header | None = None  # SIP WCS of the cutout, when the exposure has one

    @property
    def wcs(self) -> WCS | None:
        if self.header is None or "CTYPE1" not in self.header:
            return None
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return WCS(self.header)

    @property
    def element(self) -> str:
        return str(self.meta.get("FILTER", "")).upper()

    @property
    def detector(self) -> str:
        return str(self.meta.get("DETECTOR", "")).upper()

    def good(self) -> np.ndarray:
        return np.isfinite(self.sci) & np.isfinite(self.err) & (self.err > 0) & ((self.dq & BAD_DQ) == 0)

    def world_to_pix(self, ra, dec):
        """Cutout pixel positions of sky coordinates (needs a WCS)."""
        w = self.wcs
        if w is None:
            raise ValueError("this cutout has no WCS")
        return w.all_world2pix(np.atleast_1d(ra), np.atleast_1d(dec), 0)

    def to_fits(self, path: str | Path):
        hdr = fits.Header({k: v for k, v in self.meta.items() if v is not None})
        hdr.update(X0=self.x0, Y0=self.y0, XPIX=self.xpix, YPIX=self.ypix)
        hdus = [fits.PrimaryHDU(header=hdr)]
        for name, arr in (("SCI", self.sci), ("ERR", self.err), ("DQ", self.dq)):
            hdus.append(fits.ImageHDU(arr, header=self.header, name=name))
        fits.HDUList(hdus).writeto(path, overwrite=True)

    @classmethod
    def from_fits(cls, path: str | Path) -> Cutout:
        with fits.open(path) as h:
            p = h[0].header
            meta = {k: p[k] for k in p if k not in ("SIMPLE", "BITPIX", "NAXIS", "EXTEND", "X0", "Y0", "XPIX", "YPIX")}
            sci = h["SCI"].data.astype(float)
            err = h["ERR"].data.astype(float)
            dq = h["DQ"].data.astype(np.uint32) if "DQ" in h else np.zeros(sci.shape, np.uint32)
            hdr = h["SCI"].header.copy()
            for k in ("XTENSION", "BITPIX", "NAXIS", "NAXIS1", "NAXIS2", "PCOUNT", "GCOUNT", "EXTNAME"):
                hdr.remove(k, ignore_missing=True)
        return cls(sci, err, dq, int(p["X0"]), int(p["Y0"]), float(p["XPIX"]), float(p["YPIX"]), meta, hdr)
