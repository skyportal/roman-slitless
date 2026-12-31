"""Count-rate images from Roman WFI L1 ramps, tuned for faint sources on sky.

Cubes are (nresultant, nrow, ncol) slices of full detector rows starting at detector row y0.
Columns 0-3 and the last 4 are reference pixels, as are detector rows 0-3 and 4092-4095, and the
detector reads out in 128-column channels. Rates are in DN/s.

Steps (all on by default):
  refpix    per-channel even/odd column offsets from the reference rows, then the left/right
            reference columns smoothed over rows
  rows      row-wise 1/f across the full row: a per-read row median of source-free pixels (detrended
            in time, so it only steadies jump detection) and a rate-level row term
  channels  the same per 128-column channel
  jumps     cosmic-ray jumps found in each pixel's read-to-read differences and replaced by its
            median difference before the fit
In 303 s prism ramps jump rejection cuts the standard deviation of box extractions 2.6-2.9x; each
other step changes the noise by 2% or less. No linearity correction is applied, so ramps are cut at
SATURATION.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from . import _core

FRAME_TIME = _core.RAMP_FRAME_TIME  # s
SATURATION = _core.RAMP_SATURATION  # DN, raw
GAIN = _core.RAMP_GAIN  # e/DN, assumed
NPIX = _core.RAMP_NPIX  # detector rows
NREF = _core.RAMP_NREF  # reference rows/columns on each edge
CHAN = _core.RAMP_CHAN  # columns per readout channel

DO_NOT_USE, SATURATED, JUMP_DET = _core.RAMP_DO_NOT_USE, _core.RAMP_SATURATED, _core.RAMP_JUMP_DET
STEPS = ("refpix", "rows", "channels", "jumps")


class RateImage(NamedTuple):
    rate: np.ndarray  # DN/s
    err: np.ndarray  # DN/s, shot + read noise
    dq: np.ndarray  # uint32 Roman DQ bits
    read_noise: float  # DN per read, from the reference columns unless given
    mask: np.ndarray | None  # source mask used for the row statistics


def resultant_times(nres: int, frame_time: float = FRAME_TIME, read_pattern=None) -> np.ndarray:
    """Mean time (s) of each resultant after reset: mean frame number of its reads x frame time."""
    if read_pattern is not None and len(read_pattern) == nres:
        return np.array([np.mean(r) for r in read_pattern], float) * frame_time
    return (np.arange(nres) + 1.0) * frame_time


def robust_std(x) -> float:
    x = np.asarray(x)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return np.nan
    return float(1.4826 * np.median(np.abs(x - np.median(x))))


def reference_rows(y0: int, ny: int) -> np.ndarray:
    y = np.arange(y0, y0 + ny)
    return (y < NREF) | (y >= NPIX - NREF)


def reference_mask(y0: int, ny: int, nx: int) -> np.ndarray:
    m = np.zeros((ny, nx), bool)
    m[:, :NREF] = m[:, nx - NREF:] = True
    m[reference_rows(y0, ny)] = True
    return m


def saturation_mask(cube: np.ndarray, level: float = SATURATION) -> np.ndarray:
    """True for the reads of each pixel before its first one at or above `level`."""
    return np.logical_and.accumulate(cube < level, axis=0)


def ols_slope(v: np.ndarray, t, ok: np.ndarray | None = None) -> np.ndarray:
    """Per-pixel least-squares slope of v (nread, ...) against times t, over the reads where ok is True."""
    v = np.asarray(v)
    t_arr = np.ascontiguousarray(t, dtype=np.float64)
    if v.ndim == 3:
        v32 = np.ascontiguousarray(v, dtype=np.float32)
        ok_arr = None if ok is None else np.ascontiguousarray(ok, dtype=bool)
        return _core.ramp_ols_slope(v32, t_arr, ok_arr)
    t = t_arr.reshape(-1, *([1] * (v.ndim - 1)))
    if ok is None:
        tc = (t - t.mean()).ravel()
        return np.tensordot(tc, v, axes=(0, 0)) / np.sum(tc ** 2)
    n = ok.sum(0)
    w = ok.astype(float)
    tm = (w * t).sum(0) / np.maximum(n, 1)
    vm = (w * v).sum(0) / np.maximum(n, 1)
    tc = w * (t - tm)
    num = (tc * (v - vm)).sum(0)
    den = (tc * (t - tm)).sum(0)
    return np.where(n >= 2, num / np.where(den > 0, den, 1), np.nan)


def jump_slope(v: np.ndarray, t, ok: np.ndarray | None = None, nsig: float = 5.0,
               read_noise: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Least-squares slope after replacing jumps, and the number of jumps per pixel.

    A read-to-read difference more than nsig robust sigma from the pixel's median difference is a
    jump (two passes, the second with the jumps left out of median and sigma). `read_noise` (DN per
    read) floors sigma.
    """
    v32 = np.ascontiguousarray(v, dtype=np.float32)
    t_arr = np.ascontiguousarray(t, dtype=np.float64)
    ok_arr = None if ok is None else np.ascontiguousarray(ok, dtype=bool)
    return _core.ramp_jump_slope(v32, t_arr, ok_arr, float(nsig), None if read_noise is None else float(read_noise))


def rate_image(cube: np.ndarray, y0: int = 0, times=None, steps=STEPS, source_mask: np.ndarray | None = None,
               columns: tuple[int, int] | None = None, *, frame_time: float = FRAME_TIME,
               saturation: float = SATURATION, nsig: float = 5.0, read_noise: float | None = None,
               gain: float = GAIN) -> RateImage:
    """Rate, error and DQ of full-width rows `cube` (nresultant, nrow, ncol) starting at detector row y0.

    `times` are the resultant times (default evenly spaced by frame_time). `columns` = (c0, c1)
    limits the outputs to those columns; the row statistics still use the full rows. A source mask
    (nrow, ncol) can be given; otherwise it comes from a first, full-width rate. DQ: DO_NOT_USE for
    reference pixels and for pixels with fewer than two unsaturated reads (rate NaN), SATURATED if
    any read reached `saturation`, JUMP_DET if a jump was replaced.
    """
    steps = tuple(steps)
    unknown = set(steps) - set(STEPS)
    if unknown:
        raise ValueError(f"unknown steps {sorted(unknown)}; choose from {STEPS}")
    nr, ny, nx = cube.shape
    t = resultant_times(nr, frame_time) if times is None else np.asarray(times, float)
    if len(t) != nr or nr < 2:
        raise ValueError(f"need >= 2 resultants and one time per resultant ({nr} resultants, {len(t)} times)")
    c0, c1 = columns or (0, nx)
    if ("refpix" in steps or "channels" in steps) and nx % CHAN:
        raise ValueError(f"rows must be full width (a multiple of {CHAN} columns), got {nx}")
    sm = None if source_mask is None else np.ascontiguousarray(source_mask, dtype=bool)
    res = _core.ramp_rate_image(
        np.ascontiguousarray(cube, dtype=np.float32),
        int(y0),
        np.ascontiguousarray(t, dtype=np.float64),
        "refpix" in steps,
        "rows" in steps,
        "channels" in steps,
        "jumps" in steps,
        sm,
        int(c0),
        int(c1),
        float(saturation),
        float(nsig),
        None if read_noise is None else float(read_noise),
        float(gain),
    )
    return RateImage(res["rate"], res["err"], res["dq"], float(res["read_noise"]), res["mask"])
