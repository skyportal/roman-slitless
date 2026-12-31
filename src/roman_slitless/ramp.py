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

import warnings
from typing import NamedTuple

import numpy as np
from scipy.ndimage import binary_dilation, median_filter, uniform_filter, uniform_filter1d

from . import _core

FRAME_TIME = 5.14116  # s
SATURATION = 25000.0  # DN, raw
GAIN = 1.8  # e/DN, assumed
NPIX = 4096  # detector rows
NREF = 4  # reference rows/columns on each edge
CHAN = 128  # columns per readout channel

DO_NOT_USE, SATURATED, JUMP_DET = 1, 2, 4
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


def _detrend(m: np.ndarray, t) -> np.ndarray:
    """m (nread, ...) minus its per-element straight-line fit in time."""
    nr = m.shape[0]
    a = np.c_[np.ones(nr), np.asarray(t, float)]
    flat = m.reshape(nr, -1).astype(float)
    coef, *_ = np.linalg.lstsq(a, flat, rcond=None)
    return (flat - a @ coef).reshape(m.shape)


def _by_channel(v: np.ndarray) -> np.ndarray:
    """(nread, nrow, nchannel, 128) view of a cube, for in-place per-channel corrections."""
    nr, ny, nx = v.shape
    if nx % CHAN:
        raise ValueError(f"rows must be full width (a multiple of {CHAN} columns), got {nx}")
    v4 = v.reshape(nr, ny, nx // CHAN, CHAN)
    if not np.shares_memory(v4, v):
        raise ValueError("the cube must be C-contiguous to be corrected in place")
    return v4


def refpix(v: np.ndarray, y0: int = 0, t=None, side_window: int = 11) -> np.ndarray:
    """Reference-pixel correction, in place on a float cube of full-width rows.

    Each channel's even and odd columns get their per-read offset from the reference rows when the
    cube holds any. Otherwise the per-read median of the channel's pixels is used, detrended in time
    so the sky is kept; it then only steadies the reads, since a slope cannot tell a linear drift
    from sky. Last, the mean of the left/right reference columns, smoothed over side_window rows, is
    subtracted from every row.
    """
    nr, ny, nx = v.shape
    t = resultant_times(nr) if t is None else t
    rows = reference_rows(y0, ny)
    v4 = _by_channel(v)
    for par in (0, 1):
        sub = v4[..., par::2]
        if rows.any():
            off = sub[:, rows].mean(axis=(1, 3))
        else:
            off = _detrend(np.median(sub, axis=(1, 3)), t)
        sub -= off[:, None, :, None].astype(v.dtype)
    side = np.concatenate([v[:, :, :NREF], v[:, :, nx - NREF:]], axis=2).mean(2)
    v -= uniform_filter1d(side, side_window, axis=1, mode="nearest")[:, :, None]
    return v


def remove_common_mode(v: np.ndarray, mask: np.ndarray, t, per_channel: bool = False) -> np.ndarray:
    """Subtract, in place, each read's row median of unmasked pixels (full row or per channel), detrended
    in time so slopes are unchanged and only read-to-read jitter goes."""
    nr, ny, nx = v.shape
    keep = ~mask
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        if per_channel:
            v4 = _by_channel(v)
            med = np.stack([np.nanmedian(np.where(keep, v[k], np.nan).reshape(v4.shape[1:]), axis=2)
                            for k in range(nr)])
            v4 -= _detrend(np.nan_to_num(med), t)[..., None].astype(v.dtype)
        else:
            med = np.stack([np.nanmedian(np.where(keep, v[k], np.nan), axis=1) for k in range(nr)])
            v -= _detrend(np.nan_to_num(med), t)[:, :, None].astype(v.dtype)
    return v


def jump_slope(v: np.ndarray, t, ok: np.ndarray | None = None, nsig: float = 5.0, read_noise: float | None = None,
               block: int = 256) -> tuple[np.ndarray, np.ndarray]:
    """Least-squares slope after replacing jumps, and the number of jumps per pixel.

    A read-to-read difference more than nsig robust sigma from the pixel's median difference is a
    jump (two passes, the second with the jumps left out of median and sigma). `read_noise` (DN per
    read) floors sigma.
    """
    v32 = np.ascontiguousarray(v, dtype=np.float32)
    t_arr = np.ascontiguousarray(t, dtype=np.float64)
    ok_arr = None if ok is None else np.ascontiguousarray(ok, dtype=bool)
    return _core.ramp_jump_slope(v32, t_arr, ok_arr, float(nsig), None if read_noise is None else float(read_noise))


def _median0(x: np.ndarray) -> np.ndarray:
    """nanmedian over axis 0, taking the much faster plain median for pixels without NaN."""
    out = np.median(x, axis=0)
    some = np.isnan(x).any(0)
    if some.any():
        out[some] = np.nanmedian(x[:, some], axis=0)
    return out


def _jump_block(v, t, ok, nsig, read_noise):
    dt = np.diff(t)[:, None, None]
    d = np.diff(v, axis=0) / dt
    okd = ok[1:] & ok[:-1]
    floor = 0.0 if read_noise is None else np.sqrt(2) * read_noise / dt
    bad = np.zeros(d.shape, bool)
    with warnings.catch_warnings(), np.errstate(invalid="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        for _ in range(2):
            dm = np.where(okd & ~bad, d, np.nan)
            med = _median0(dm)
            mad = 1.4826 * _median0(np.abs(dm - med))
            bad = okd & (np.abs(d - med) > nsig * np.maximum(mad, floor))
    dfix = np.where(bad, med, d) * dt
    fixed = np.concatenate([v[:1], v[:1] + np.cumsum(dfix, axis=0)])
    return ols_slope(fixed, t, ok), bad.sum(0)


def mask_sources(rate: np.ndarray, y0: int = 0, nsig: float = 3.0, grow: int = 4, width: int = 41) -> np.ndarray:
    """Pixels above the local sky in a 3x3-smoothed rate image, grown by `grow`, plus reference and bad pixels."""
    bad = ~np.isfinite(rate)
    r = np.where(bad, np.nanmedian(rate), rate)
    sm = uniform_filter(r, 3, mode="nearest")
    res = sm - median_filter(sm, size=(1, width), mode="nearest")
    ref = reference_mask(y0, *rate.shape)
    m = binary_dilation(res > nsig * robust_std(res[~ref]), iterations=grow)
    return m | bad | ref


def row_term(rate: np.ndarray, mask: np.ndarray, window: int = 31) -> np.ndarray:
    """Per-row median of unmasked pixels minus its running median over `window` rows (sky varies slowly)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        rm = np.nanmedian(np.where(mask, np.nan, rate), axis=1)
        fill = np.nanmedian(rm)
    if not np.isfinite(fill):
        return np.zeros(len(rm))
    rm = np.where(np.isfinite(rm), rm, fill)
    return rm - median_filter(rm, window, mode="nearest")


def channel_terms(rate: np.ndarray, mask: np.ndarray, c0: int = 0, window: int = 31, min_cols: int = 40) -> np.ndarray:
    """row_term per readout channel for a rate image whose first column is detector column c0."""
    out = np.zeros(rate.shape)
    nw = rate.shape[1]
    for lo in range((c0 // CHAN) * CHAN, c0 + nw, CHAN):
        a, b = max(lo, c0) - c0, min(lo + CHAN, c0 + nw) - c0
        if b - a >= min_cols:
            out[:, a:b] = row_term(rate[:, a:b], mask[:, a:b], window)[:, None]
    return out


def read_noise_from_refcols(v: np.ndarray, y0: int = 0) -> float:
    """Single-read noise (DN) from the read-to-read differences of the left/right reference columns."""
    nx = v.shape[2]
    rows = ~reference_rows(y0, v.shape[1])
    side = np.concatenate([v[:, rows, :NREF], v[:, rows, nx - NREF:]], axis=2)
    return robust_std(np.diff(side, axis=0)) / np.sqrt(2)


def ramp_error(rate, nreads, dt: float, read_noise: float, gain: float = GAIN) -> np.ndarray:
    """1-sigma error (DN/s) of a least-squares slope over n evenly spaced single-frame reads (Rauscher et al. 2007)."""
    n = np.asarray(nreads, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        f = np.clip(np.nan_to_num(rate), 0, None) * gain
        var = (6 * f * (n ** 2 + 1) / (5 * n * (n ** 2 - 1) * dt)
               + 12 * (read_noise * gain) ** 2 / (n * (n ** 2 - 1) * dt ** 2))
        return np.where(n >= 2, np.sqrt(var) / gain, np.nan)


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
