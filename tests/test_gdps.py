from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

import roman_slitless.pipeline as pl
from roman_slitless import gdps
from roman_slitless.calib import edge_indices, load_absflux
from roman_slitless.cutout import Cutout
from roman_slitless.geometry import PRIOR_DX_SEARCH, Geometry, fit_geometry, star_traces

from .synth import TRUTH, X0, Y0, dx_true, prism_frame

FIXTURE = Path(__file__).parent / "data" / "gdps_1014_wfi11_star.fits.gz"
# Program 1014, r0101401001001011001_0001 (target aperture WFI10_FULL, cal 1.2.0).
V1 = (14.970596934170898, -70.72949724224281, 208.1052571268304)
VA = 0.999955064350557
STAR = (13.682412192679974, -70.20612895662349)  # Gaia DR3 4691714938624747392, on WFI11


def test_wfi_cen_pointing_matches_upstream():
    """Values from roman_gdps_optical_model.wfi_cen_pointing (GDPS_optical_model 7a5de6c)."""
    ra, dec, pa = gdps.wfi_cen_pointing(*V1, VA)
    assert (ra, dec, pa) == pytest.approx((14.140313801773205, -70.25828455002218, 148.74821667626702), abs=1e-10)


def test_trace_matches_upstream():
    """trace_sca_x/y from RomanOpticalModel._get_beam_trace(sca=11) at 1.0, 1.5 and 1.9 um."""
    xf, yf = gdps.sky_to_field(*STAR, *gdps.wfi_cen_pointing(*V1, VA), VA)
    assert (float(xf[0]), float(yf[0])) == pytest.approx((0.10581033909309384, -0.1245406900200598), abs=1e-12)
    m = gdps.optical_model("GRISM")
    x, y = m.trace(xf, yf, 11, [1.0, 1.5, 1.9])
    assert x[0] == pytest.approx([847.3632, 854.3493, 859.7442], abs=1e-3)
    assert y[0] == pytest.approx([1097.8432, 1574.9469, 1956.7307], abs=1e-3)
    x, y = m.trace(xf, yf, 11, [1.0, 1.5, 1.9], order="0")
    assert x[0] == pytest.approx([829.1458, 828.6851, 828.2775], abs=1e-3)
    assert y[0] == pytest.approx([173.3226, 191.2269, 206.9658], abs=1e-3)


def test_pointing_from_meta():
    meta = dict(RA_V1=V1[0], DEC_V1=V1[1], PA_V3=V1[2], APERTURE="WFI10_FULL", APER_RA=14.0, APER_DEC=-70.3,
                PA_APER=149.0, VA_SCALE=VA, CAL_VER="1.2.0")
    p = gdps.Pointing.from_meta(meta)
    assert (p.ra, p.dec, p.pa, p.k) == pytest.approx((*gdps.wfi_cen_pointing(*V1, VA), VA))
    assert p.absolute
    # Cal 1.0.x V1 keywords are already de-aberrated, and their rows are not trusted.
    old = gdps.Pointing.from_meta({**meta, "CAL_VER": "1.0.2"})
    assert old.k == 1.0 and not old.absolute
    p = gdps.Pointing.from_meta({**meta, "APERTURE": "WFI_CEN"})
    assert (p.ra, p.dec, p.pa) == (14.0, -70.3, 149.0)
    with pytest.raises(ValueError, match="pointing keywords"):
        gdps.Pointing.from_meta({"FILTER": "GRISM"})


def test_gdps_places_a_1014_star_trace():
    """GDPS from the pointing lands within 1.7 px in y and 4.4 px in x of a measured 1014 trace."""
    cut = Cutout.from_fits(FIXTURE)
    prior = gdps.trace_prior(cut)
    x, y = cut.world_to_pix(*STAR)
    t = star_traces(cut, x, y, "GRISM", np.array([13.9]), prior=prior)
    assert len(t) == 1
    s = t.iloc[0]
    assert s.isolation < 0.05 and s.length == pytest.approx(874.6, abs=1.0)
    # The prediction, in WCS-relative terms, and where the strip puts the trace.
    assert (s.prior_dx, s.prior_tilt, s.prior_blue, s.prior_red) == pytest.approx((64.04, 0.01443, -466.65, 408.26),
                                                                                  abs=0.02)
    assert (s.dx, s.tilt, s.blue, s.red) == pytest.approx((68.47, 0.01412, -468.04, 406.54), abs=0.3)
    assert s.dx - s.prior_dx == pytest.approx(4.4, abs=0.3)
    assert abs(s.blue - s.prior_blue) < 3 and abs(s.red - s.prior_red) < 3
    assert abs(s.dx - s.prior_dx) < PRIOR_DX_SEARCH[1] / 4


def test_gdps_wavelengths_follow_the_model():
    """Wavelengths along the 1014 star's trace are GDPS's, whatever the star planes' edges say."""
    cut = Cutout.from_fits(FIXTURE)
    prior = gdps.trace_prior(cut)
    x, y = cut.world_to_pix(*STAR)
    xabs, yabs = float(x[0]) + cut.x0, float(y[0]) + cut.y0
    edges = dict(blue=[-7.0, 0, 0], red=[-9.0, 0, 0])
    geom = Geometry("GRISM", "WFI11", coef=dict(dx=[0.0, 0, 0], tilt=[0.0, 0, 0], **edges),
                    n=dict(dx=5, tilt=5, blue=5, red=5), prior=prior)
    sol, src, dy = gdps.wavelength_solution(geom, xabs, yabs)
    assert (src, dy) == ("gdps", 0.0)
    xf, yf = gdps.sky_to_field(*STAR, prior.pointing.ra, prior.pointing.dec, prior.pointing.pa, prior.pointing.k)
    wl = np.linspace(1.01, 1.9, 90)
    _, ym = gdps.optical_model("GRISM").trace(xf, yf, 11, wl)
    got, sens = sol.evaluate(ym[0] - 1.0, load_absflux("GRISM", "WFI11"))
    assert np.max(np.abs(got - 1000 * wl)) < 0.05
    assert sol.index(sol.y_red) == pytest.approx(edge_indices("GRISM", "WFI11")[1])
    # Per-row sensitivity divides by the local rows per table pixel.
    _, s_tab = load_absflux("GRISM", "WFI11").at(sol.index(ym[0, 45] - 1.0))
    local = 0.02 / np.diff(sol.index(ym[0, 45] - 1.0 + np.array([-0.01, 0.01])))[0]
    assert sens[45] == pytest.approx(s_tab / local, rel=1e-3)

    # Before cal 1.2 the rows move with the stars' red edges, or the blue edges without a red plane.
    geom.prior = replace(prior, pointing=replace(prior.pointing, absolute=False))
    sol2, src, dy = gdps.wavelength_solution(geom, xabs, yabs)
    assert (src, dy) == ("gdps + red edges", pytest.approx(-9.0))
    assert sol2.y_red == pytest.approx(sol.y_red - 9.0) and sol2.stretch == pytest.approx(sol.stretch)
    assert sol2.index(1500.0 - 9.0) == pytest.approx(sol.index(1500.0))
    geom.n["red"] = 2
    assert gdps.wavelength_solution(geom, xabs, yabs)[1:] == ("gdps + blue edges", pytest.approx(-7.0))
    geom.n["blue"] = 0
    assert gdps.wavelength_solution(geom, xabs, yabs)[1:] == ("gdps, no edge offset", 0.0)


class ShiftedTruth:
    """The synthetic frame's true geometry, offset as a model with a pointing error would be."""

    pointing = gdps.Pointing(0.0, 0.0, 0.0, 1.0)

    def __init__(self, ox: float, oy: float):
        self.ox, self.oy = ox, oy

    def rows(self, xabs, yabs, index):
        """Rows at table indices, linear between the true edges."""
        p = self.at(xabs, yabs)
        i_blue, i_red = edge_indices("PRISM", "WFI04")
        return yabs + p["blue"][0] + (np.asarray(index) - i_blue) / (i_red - i_blue) * (p["red"][0] - p["blue"][0])

    def at(self, xabs, yabs):
        xabs = np.atleast_1d(np.asarray(xabs, float))
        one = np.ones_like(xabs)
        return dict(dx=dx_true(xabs) + self.ox, tilt=TRUTH["tilt"] * one, blue=(TRUTH["blue"] + self.oy) * one,
                    red=(TRUTH["red"] + self.oy) * one)


def test_prior_seeds_star_traces_and_geometry():
    cut, stars = prism_frame()
    x, y = stars.xabs.values - X0, stars.yabs.values - Y0
    prior = ShiftedTruth(7.0, 4.0)
    t = star_traces(cut, x, y, "PRISM", stars.mag.values, prior=prior)
    assert len(t) >= 15
    assert np.allclose(t.dx, dx_true(t.xabs), atol=0.15)
    assert np.allclose(t.prior_dx - t.dx, 7.0, atol=0.15)
    geom = fit_geometry(t, "PRISM", "WFI04", prior=prior)
    g = geom.at(cut.xpix + X0, cut.ypix + Y0)
    assert g["dx"] == pytest.approx(dx_true(cut.xpix + X0), abs=0.1)
    assert g["blue"] == pytest.approx(TRUTH["blue"], abs=0.5)
    assert g["red"] == pytest.approx(TRUTH["red"], abs=0.5)
    assert geom.summary()["dx"]["offset"] == pytest.approx(-7.0, abs=0.15)


@pytest.mark.parametrize("ox, model", [(7.0, "gdps"), (60.0, "stars")])
def test_reduce_frame_falls_back_when_the_prior_finds_no_stars(monkeypatch, ox, model):
    """GDPS is the default route; it gives way to the wide search when its window finds no stars."""
    monkeypatch.setattr(pl, "GDPS_OPTMODEL", {"PRISM": "test"})
    monkeypatch.setattr(pl, "trace_prior", lambda cut: ShiftedTruth(ox, 0.0))
    cut, stars = prism_frame(sn_amp=1.0)
    m = pl.reduce_frame(cut, stars).meta
    assert m["trace_model"] == model
    assert m["wavelength_from"].startswith("gdps") == (model == "gdps")
    if model == "gdps":
        assert pl.reduce_frame(cut, stars, gdps=False).meta["trace_model"] == "stars"
    assert m["trace_dx"] == pytest.approx(dx_true(cut.xpix + X0), abs=0.1)
