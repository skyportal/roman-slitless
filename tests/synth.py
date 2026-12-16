"""Synthetic slitless frames with known trace geometry, for tests that need no network."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import erf

from roman_slitless.calib import Absflux
from roman_slitless.cutout import Cutout

SIGMA = 0.9  # cross-dispersion Gaussian sigma, px
X0, Y0 = 1000, 1500
TRUTH = dict(dx0=60.0, dxx=0.01, tilt=-0.013, blue=105.0, red=-78.0)


def dx_true(xabs):
    return TRUTH["dx0"] + TRUTH["dxx"] * (xabs - 2044.5)


def add_trace(img, x, y, amp, blue=TRUTH["blue"], red=TRUTH["red"]):
    """Prism-like trace: flat amp per row between half-maximum edges at y+red and y+blue."""
    ny, nx = img.shape
    rows = np.arange(ny)
    per_row = amp * 0.5 * (erf((rows - (y + red)) / 2.0) - erf((rows - (y + blue)) / 2.0))
    xc = x + dx_true(x + X0) + TRUTH["tilt"] * (rows - y)
    cols = np.arange(nx)
    g = np.exp(-0.5 * ((cols[None, :] - xc[:, None]) / SIGMA) ** 2) / (np.sqrt(2 * np.pi) * SIGMA)
    img += per_row[:, None] * g


def prism_frame(seed=1, sn_amp=0.3, noise=0.05, nstars=30):
    rng = np.random.default_rng(seed)
    ny, nx = 700, 1400
    img = np.full((ny, nx), 0.5)
    # Stars on a jittered grid so their traces never overlap.
    gx, gy = np.meshgrid(np.arange(80, nx - 160, 110), np.array([150, 450]))
    xs = gx.ravel() + rng.uniform(-10, 10, gx.size)
    ys = gy.ravel() + rng.uniform(-20, 20, gy.size)
    keep = np.abs(xs - 700) > 60
    xs, ys = xs[keep][:nstars], ys[keep][:nstars]
    mags = rng.uniform(16, 19, len(xs))
    for x, y, m in zip(xs, ys, mags):
        add_trace(img, x, y, 10 ** (-0.4 * (m - 21)))
    sx, sy = 700.3, 330.6
    add_trace(img, sx, sy, sn_amp)
    sci = img + rng.normal(0, noise, img.shape)
    cut = Cutout(sci, np.full(img.shape, noise), np.zeros(img.shape, np.uint32), X0, Y0, sx, sy,
                 dict(OBS_ID="synthetic_prism", FILTER="PRISM", DETECTOR="WFI04", MJD_MID=61300.0, EXPTIME=149.0))
    stars = pd.DataFrame(dict(xabs=xs + X0, yabs=ys + Y0, mag=mags))
    return cut, stars


def flat_absflux(element="PRISM", detector="WFI04", sens=1e19):
    """Flat sensitivity; the grism table cuts off after index 846, so its red edge is at 846.5."""
    n = 195 if element == "PRISM" else 886
    w = np.linspace(751, 1796, n) if element == "PRISM" else np.linspace(1000.5, 1959.3, n)
    s = np.full(n, sens)
    if element == "GRISM":
        s[847:] = 0.0
    return Absflux(element, detector, w, s)
