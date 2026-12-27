import dataclasses

import numpy as np
import pandas as pd
import pytest
from astropy.wcs import WCS

import roman_slitless.extract as ex
import roman_slitless.host as host
import roman_slitless.pipeline as pl
from roman_slitless.cutout import Cutout

from .synth import SIGMA, add_trace, flat_absflux, prism_frame

NOISE = 0.05


@pytest.fixture(autouse=True)
def flat(monkeypatch):
    tab = flat_absflux()
    monkeypatch.setattr(pl, "load_absflux", lambda *a, **k: tab)
    monkeypatch.setattr(ex, "load_absflux", lambda *a, **k: tab)


def tan_wcs(x, y, scale=0.11):
    w = WCS(naxis=2)
    w.wcs.ctype, w.wcs.crval, w.wcs.crpix = ["RA---TAN", "DEC--TAN"], [10.0, 5.0], [x + 1, y + 1]
    w.wcs.cdelt = [-scale / 3600, scale / 3600]
    return w.to_header()


def image(dx=0.0, amp=100.0, target=0.0, bad=False, sigma=1.0):
    """A direct image with the target at its centre and a round neighbour dx px along x from it."""
    yy, xx = np.indices((281, 281)) - 140.0
    d = 2.0 + amp * np.exp(-0.5 * ((xx - dx) ** 2 + yy**2) / sigma**2) + target * np.exp(-0.5 * (xx**2 + yy**2))
    dq = np.zeros(d.shape, np.uint32)
    if bad:
        d[100:110, 100:110], dq[100:110, 100:110] = np.nan, 1
    return Cutout(d, np.full(d.shape, 0.1), dq, 0, 0, 140.0, 140.0, dict(OBS_ID="im", FILTER="F129"), tan_wcs(140, 140))


def with_neighbour(sn_amp, dx, amp=3.0, shift=0.0, seed=1):
    """prism_frame's target with a sharp neighbour dx px beside it, both shift px from the star-plane trace."""
    cut, stars = prism_frame(sn_amp=0.0, seed=seed, noise=NOISE)
    img = np.zeros_like(cut.sci)
    add_trace(img, cut.xpix + shift, cut.ypix, sn_amp)
    add_trace(img, cut.xpix + dx + shift, cut.ypix, amp)
    return dataclasses.replace(cut, sci=cut.sci + img), stars


def gauss(dx, sigma=SIGMA):
    u = np.linspace(-60, 60, 1201)
    return u, np.exp(-0.5 * ((u - dx) / sigma) ** 2)


def test_roman_host_profile_is_as_sharp_as_the_image():
    im = image(dx=6.0, bad=True)
    u, p = host.roman_host_profile([im, im], im)
    assert abs(u[np.argmax(p)] - 6.0) < 0.11
    assert np.interp(0, u, p) < 0.02 and np.interp(9, u, p) < 0.05


def test_the_target_is_not_host_light():
    im = image(dx=20.0, target=500.0)
    u, p = host.roman_host_profile([im], im)
    assert abs(u[np.argmax(p)] - 20.0) < 0.11 and np.interp(0, u, p) < 0.05


def test_no_host_light_is_an_error():
    im = image(amp=0.0)
    with pytest.raises(ValueError, match="no host light"):
        host.roman_host_profile([im], im)


def test_roman_images_prefer_f129_and_survive_a_failed_read(monkeypatch):
    t = pd.DataFrame(dict(obs_id=[f"{b}_{k}" for b in ("F158", "F129") for k in range(5)],
                          filters=["F158"] * 5 + ["F129"] * 5))
    monkeypatch.setattr("roman_slitless.mast.find_exposures", lambda *a, **k: t)

    def read(obs, *a, **k):
        if obs == "F129_2":
            raise OSError("reset")
        return dataclasses.replace(image(), meta=dict(OBS_ID=obs))

    monkeypatch.setattr("roman_slitless.l2.l2_cutout", read)
    assert [c.meta["OBS_ID"] for c in host.roman_images(10.0, 5.0)] == ["F129_0", "F129_4", "F158_0"]


def test_unreadable_images_are_not_missing_images(monkeypatch):
    """Falling back to Legacy after a MAST failure would report a faint target as undetected."""
    def read(*a, **k):
        raise OSError("reset")

    t = pd.DataFrame(dict(obs_id=["a"], filters=["F129"]))
    monkeypatch.setattr("roman_slitless.mast.find_exposures", lambda *a, **k: t)
    monkeypatch.setattr("roman_slitless.l2.l2_cutout", read)
    cut, stars = prism_frame(sn_amp=1.0)
    with pytest.raises(OSError, match="could be read: reset"):
        pl.reduce_target(0.0, 0.0, cutouts=[cut], stars=stars, tmass=pd.DataFrame(), gdps=False)


def test_a_blurred_host_is_not_a_detection():
    """A ground-resolution profile of a sharp neighbour gives a negative target; the null positions show it."""
    cut, stars = with_neighbour(0.0, dx=5.0)
    blurred = pl.reduce_frame(cut, stars, None, host=gauss(5.0, 4.5), gdps=False)
    sharp = pl.reduce_frame(cut, stars, None, host=gauss(5.0), gdps=False, sharp_host=True)
    assert blurred.meta["trace_snr"] < -5 and blurred.meta["null_scatter"] > 4
    assert abs(pl.detection([blurred])) < pl.MIN_DETECTION
    assert abs(sharp.meta["trace_snr"]) < 3 and sharp.meta["null_scatter"] < 2


def test_a_faint_target_beside_a_sharp_neighbour_is_detected():
    cut, stars = with_neighbour(0.1, dx=5.0)
    fs = pl.reduce_frame(cut, stars, None, host=gauss(5.0), gdps=False, sharp_host=True)
    assert fs.meta["detection"] > pl.MIN_DETECTION
    on = fs.rows.frac.between(0.1, 0.9)
    assert np.isclose(fs.rows.counts[on].mean(), 0.1, atol=0.02)


def test_the_host_places_a_trace_too_faint_to_place_itself():
    cut, stars = with_neighbour(0.04, dx=5.0, shift=0.6)
    free = pl.reduce_frame(cut, stars, None, host=gauss(5.0), gdps=False)
    held = pl.reduce_frame(cut, stars, None, host=gauss(5.0), gdps=False, sharp_host=True)
    assert held.meta["trace_locked"] and np.isclose(held.meta["trace_shift"], 0.6, atol=0.1)
    assert held.meta["null_scatter"] < free.meta["null_scatter"]


def test_repeated_host_residuals_do_not_add_up_to_a_detection():
    """Noise averages down over frames and residuals do not, so eight poor frames are no better than one."""
    fr = [pl.reduce_frame(*with_neighbour(0.0, dx=5.0, seed=s), None, host=gauss(5.0, 4.5), gdps=False)
          for s in range(1, 5)]
    assert abs(pl.detection(fr)) < 1.5 * max(abs(pl.detection([f])) for f in fr)


def test_unknown_host_is_refused():
    cut, stars = prism_frame()
    with pytest.raises(ValueError, match="host is None"):
        pl.reduce_target(0.0, 0.0, cutouts=[cut], stars=stars, tmass=pd.DataFrame(), host="sdss")


def test_legacy_is_the_fallback_without_roman_images(monkeypatch):
    cut, stars = prism_frame(sn_amp=1.0)
    asked = []

    def legacy(*a, **k):
        asked.append(a)
        raise OSError("not covered")

    monkeypatch.setattr(host, "roman_images", lambda *a, **k: [])
    monkeypatch.setattr("roman_slitless.catalogs.legacy_image", legacy)
    res = pl.reduce_target(0.0, 0.0, elements=["PRISM"], cutouts=[cut], stars=stars, tmass=pd.DataFrame(), gdps=False)
    assert asked and res.frames[0].meta["host"] is None and res.detection["PRISM"] > pl.MIN_DETECTION
