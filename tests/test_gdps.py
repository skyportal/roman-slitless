from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import roman_slitless.pipeline as pl
from roman_slitless import gdps
from roman_slitless.calib import ELEMENTS, edge_indices, load_absflux
from roman_slitless.cli import main
from roman_slitless.cutout import Cutout
from roman_slitless.extract import tie_2mass
from roman_slitless.geometry import PRIOR_DX_SEARCH, Geometry, fit_geometry, star_traces

from .synth import TRUTH, X0, Y0, add_trace, dx_true, flat_absflux, prism_frame

FIXTURE = Path(__file__).parent / "data" / "gdps_1014_wfi11_star.fits.gz"
# Program 1014, r0101401001001011001_0001 (target aperture WFI10_FULL, cal 1.2.0).
V1 = (14.970596934170898, -70.72949724224281, 208.1052571268304)
VA = 0.999955064350557
STAR = (13.682412192679974, -70.20612895662349)  # Gaia DR3 4691714938624747392, on WFI11
# Program 1089, r0108905039001002001_0001_wfi15_prism (WFI_CEN, cal 1.2.0).
PRISM_FIXTURE = Path(__file__).parent / "data" / "prism_1089_wfi15_star.fits.gz"
PRISM_STAR = (138.2554403632694, -70.02350499094449)  # Gaia DR3 5222594302531264256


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


def test_field_to_sky_inverts_sky_to_field():
    p = (*gdps.wfi_cen_pointing(*V1, VA), VA)
    ra, dec = np.array([STAR[0], 14.9, 13.1]), np.array([STAR[1], -70.0, -70.6])
    r, d = gdps.field_to_sky(*gdps.sky_to_field(ra, dec, *p), *p)
    assert r == pytest.approx(ra, abs=1e-9) and d == pytest.approx(dec, abs=1e-9)


@pytest.mark.parametrize("sca", [1, 6, 11, 18])
def test_zeroth_source_inverts_the_forward_trace(sca):
    m = gdps.optical_model("GRISM")
    x, y = (a.ravel() for a in np.meshgrid([1.0, 2044.5, 4088.0], [1.0, 1200.0, 2400.0, 3000.0]))
    xf, yf = m.zeroth_source(x, y, sca)
    x0, y0 = m.trace(xf, yf, sca, [gdps.ZEROTH_UM], order="0")
    assert x0[:, 0] == pytest.approx(x, abs=0.05) and y0[:, 0] == pytest.approx(y, abs=0.05)
    # sources of the top rows are too far off the chip for the forward trace
    assert np.isfinite(m.zeroth_source([2044.5], [4088.0], sca)).all()


# r0108801001001011001_0007_wfi06_grism (cal 1.2.0) and measured centroids of three stars' zeroth orders in it.
ZEROTH_META = dict(OBS_ID="r0108801001001011001_0007_wfi06_grism", FILTER="GRISM", DETECTOR="WFI06", CAL_VER="1.2.0",
                   RA_V1=264.1597833623721, DEC_V1=72.5746115082678, PA_V3=235.90771693059676, APERTURE="WFI_CEN",
                   APER_RA=264.05927651983325, APER_DEC=73.12054692004517, PA_APER=175.67172461855336,
                   VA_SCALE=1.000012198745947)
ZEROTH_SPOTS = [(4022.75, 2532.20, 264.941389, 73.297745), (1207.54, 2114.02, 264.640358, 73.306081),
                (3306.20, 1257.14, 264.855672, 73.333712)]


def test_zeroth_order_sky_finds_the_stars_of_a_1088_frame(monkeypatch):
    monkeypatch.setattr("roman_slitless.l2.l2_meta", lambda obs: dict(ZEROTH_META, OBS_ID=obs))
    x, y, ra, dec = np.array(ZEROTH_SPOTS).T
    r, d = gdps.zeroth_order_sky(ZEROTH_META["OBS_ID"], x, y)
    assert (np.hypot((r - ra) * np.cos(np.radians(dec)), d - dec) * 3600 < 1.0).all()
    one = gdps.zeroth_order_sky(ZEROTH_META["OBS_ID"], x[0], y[0])
    assert one == pytest.approx((r[0], d[0]), abs=1e-9)


def test_zeroth_order_sky_refuses_the_prism():
    e = np.zeros((1, 1))
    cut = Cutout(e, e, e, 0, 0, 0.0, 0.0, dict(ZEROTH_META, FILTER="PRISM"))
    with pytest.raises(ValueError, match="only the grism has a zeroth order"):
        gdps.zeroth_order_sky(cut, 10, 10)


def test_zeroth_command_lists_the_nearest_gaia_star_first(monkeypatch, capsys):
    monkeypatch.setattr("roman_slitless.l2.l2_meta", lambda obs: dict(ZEROTH_META))
    x, y, ra, dec = ZEROTH_SPOTS[0]
    stars = pd.DataFrame(dict(id=[1, 2], ra=[ra, ra], dec=[dec + 4 / 3600, dec], mag=[15.0, 12.7]))
    monkeypatch.setattr("roman_slitless.catalogs.gaia", lambda *a: stars)
    main(["zeroth", "r0108801001001011001_0007_wfi06_grism", str(x), str(y)])
    out = capsys.readouterr().out.splitlines()
    assert out[0].startswith("264.94") and out[2].split()[0] == "2"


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


def test_prism_model_is_ground_with_inflight_terms():
    """The prism takes the grism's chip distortion and moves whole first-order traces by TRACE_OFFSET."""
    m = gdps.optical_model("PRISM")
    assert m.wl_transform == "log" and m.distortion is gdps.optical_model("GRISM").distortion
    assert gdps.optical_model("GRISM").offset is None
    xf, yf = 0.24112211, -0.18959783
    x1, y1 = m.trace(xf, yf, 15, [0.8, 1.2, 1.8])
    off, m.offset = m.offset, None
    try:
        x0, y0 = m.trace(xf, yf, 15, [0.8, 1.2, 1.8])
    finally:
        m.offset = off
    t = np.array([1.0, xf, yf, xf * xf, xf * yf, yf * yf])
    assert x1[0] - x0[0] == pytest.approx(np.full(3, t @ off[0]), abs=1e-9)
    assert y1[0] - y0[0] == pytest.approx(np.full(3, t @ off[1]), abs=1e-9)
    # Blue at larger y; about 180 rows from 0.8 to 1.8 um.
    assert y1[0, 0] - y1[0, 2] == pytest.approx(178.25, abs=0.01)


def test_prism_model_places_a_1089_star_trace():
    """The prism model from the pointing lands within 1 px in x and 1.1 rows at the edges of a 1089 trace."""
    cut = Cutout.from_fits(PRISM_FIXTURE)
    prior = gdps.trace_prior(cut)
    assert prior.pointing.absolute
    x, y = cut.world_to_pix(*PRISM_STAR)
    t = star_traces(cut, x, y, "PRISM", np.array([15.7]), prior=prior)
    assert len(t) == 1
    s = t.iloc[0]
    assert s.isolation < 0.05 and s.length == pytest.approx(199.9, abs=1.0)
    assert (s.prior_dx, s.prior_tilt, s.prior_blue, s.prior_red) == pytest.approx((-82.79, 0.0382, 47.65, -150.13),
                                                                                  abs=0.02)
    assert (s.dx, s.tilt, s.blue, s.red) == pytest.approx((-82.02, 0.0339, 48.69, -151.22), abs=0.3)
    assert abs(s.dx - s.prior_dx) < 1.0 and abs(s.blue - s.prior_blue) < 1.5 and abs(s.red - s.prior_red) < 1.5
    # On this bottom-row detector the red edge lies past the wide search's window.
    assert s.red < ELEMENTS["PRISM"].rows[0]


def test_prism_wavelength_solution_follows_the_model():
    """Knots every 20 table pixels follow the prism's nonlinear dispersion (2-9 nm per row) to 0.2 nm."""
    cut = Cutout.from_fits(PRISM_FIXTURE)
    prior = gdps.trace_prior(cut)
    x, y = cut.world_to_pix(*PRISM_STAR)
    xabs, yabs = float(x[0]) + cut.x0, float(y[0]) + cut.y0
    geom = Geometry("PRISM", "WFI15", coef=dict(dx=[0.0, 0, 0], tilt=[0.0, 0, 0], blue=[0.0, 0, 0], red=[0.0, 0, 0]),
                    n=dict(dx=5, tilt=5, blue=5, red=5), prior=prior)
    sol, src, dy = gdps.wavelength_solution(geom, xabs, yabs)
    assert (src, dy) == ("gdps", 0.0)
    p = prior.pointing
    xf, yf = gdps.sky_to_field(*PRISM_STAR, p.ra, p.dec, p.pa, p.k)
    wl = np.linspace(0.76, 1.79, 104)
    _, ym = gdps.optical_model("PRISM").trace(xf, yf, 15, wl)
    got, _ = sol.evaluate(ym[0] - 1.0, load_absflux("PRISM", "WFI15"))
    assert np.nanmax(np.abs(got - 1000 * wl)) < 0.2
    nm_per_row = np.abs(np.diff(1000 * wl) / np.diff(ym[0]))
    assert nm_per_row.min() < 2.5 and nm_per_row.max() > 8.0
    assert sol.index(sol.y_red) == pytest.approx(edge_indices("PRISM", "WFI15")[1])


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


class FixedPrior:
    """A prior that predicts the given trace geometry everywhere."""

    pointing = gdps.Pointing(0.0, 0.0, 0.0, 1.0)

    def __init__(self, **geometry):
        self.geometry = geometry

    def at(self, xabs, yabs):
        one = np.ones_like(np.atleast_1d(np.asarray(xabs, float)))
        return {k: v * one for k, v in self.geometry.items()}


def test_tie_reads_the_predicted_rows_of_long_prism_traces():
    """A 2MASS star whose red end lies 170 rows below it, past the fixed window, keeps its H tie with a prior."""
    img = np.full((600, 300), 0.5)
    x, y = 150.0, 380.0
    truth = dict(dx=float(dx_true(x + X0)), tilt=TRUTH["tilt"], blue=30.0, red=-170.0)
    add_trace(img, x, y, 50.0, blue=truth["blue"], red=truth["red"])
    cut = Cutout(img, np.full(img.shape, 0.05), np.zeros(img.shape, np.uint32), X0, Y0, x, y,
                 dict(OBS_ID="synthetic_prism", FILTER="PRISM", DETECTOR="WFI04"))
    tm = pd.DataFrame(dict(j_m=[13.0], h_m=[12.5], ph_qual=["AAA"]))
    n = dict(dx=5, tilt=5, blue=5, red=5)
    planes = Geometry("PRISM", "WFI04", coef={k: [v, 0.0, 0.0] for k, v in truth.items()}, n=n)
    with_prior = Geometry("PRISM", "WFI04", coef={k: [0.0, 0.0, 0.0] for k in truth}, n=n, prior=FixedPrior(**truth))
    table = flat_absflux()
    _, fixed = tie_2mass(cut, tm, [x], [y], planes, table)
    _, predicted = tie_2mass(cut, tm, [x], [y], with_prior, table)
    assert fixed.empty or not np.isfinite(fixed.dH.iloc[0])
    assert len(predicted) == 1 and np.isfinite(predicted.dJ.iloc[0]) and np.isfinite(predicted.dH.iloc[0])


@pytest.mark.parametrize("ox, model", [(7.0, "gdps"), (60.0, "stars")])
def test_reduce_frame_falls_back_when_the_prior_finds_no_stars(monkeypatch, ox, model):
    """GDPS is the default route; it gives way to the wide search when its window finds no stars."""
    monkeypatch.setattr(pl, "GDPS_OPTMODEL", {"PRISM": "test"})
    monkeypatch.setattr(pl, "MODEL_WAVELENGTHS", ("PRISM",))
    monkeypatch.setattr(pl, "trace_prior", lambda cut: ShiftedTruth(ox, 0.0))
    cut, stars = prism_frame(sn_amp=1.0)
    m = pl.reduce_frame(cut, stars).meta
    assert m["trace_model"] == model
    assert m["wavelength_from"].startswith("gdps") == (model == "gdps")
    if model == "gdps":
        assert pl.reduce_frame(cut, stars, gdps=False).meta["trace_model"] == "stars"
    assert m["trace_dx"] == pytest.approx(dx_true(cut.xpix + X0), abs=0.1)


def test_prism_keeps_edge_wavelengths_on_the_model_route(monkeypatch):
    """The prior places prism traces; wavelengths still come from the edges."""
    monkeypatch.setattr(pl, "trace_prior", lambda cut: ShiftedTruth(7.0, 0.0))
    cut, stars = prism_frame(sn_amp=1.0)
    m = pl.reduce_frame(cut, stars).meta
    assert m["trace_model"] == "gdps"
    assert not m["wavelength_from"].startswith("gdps") and m["wavelength_dy"] is None
    assert m["y_blue"] - (cut.ypix + Y0) == pytest.approx(TRUTH["blue"], abs=1.0)
    assert m["y_red"] - (cut.ypix + Y0) == pytest.approx(TRUTH["red"], abs=1.0)
