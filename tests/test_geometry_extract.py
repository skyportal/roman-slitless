import numpy as np
import pytest

import roman_slitless.extract as ex
import roman_slitless.pipeline as pl
from roman_slitless.calib import ELEMENTS
from roman_slitless.extract import cross_profile, extract_rows, predict_trace, refine_trace
from roman_slitless.geometry import Geometry, edge_crossings, fit_geometry, star_traces

from .synth import TRUTH, X0, Y0, dx_true, flat_absflux, prism_frame


@pytest.fixture(scope="module")
def frame():
    cut, stars = prism_frame()
    x, y = stars.xabs.values - X0, stars.yabs.values - Y0
    t = star_traces(cut, x, y, "PRISM", stars.mag.values)
    return cut, stars, t, fit_geometry(t, "PRISM", "WFI04")


def test_star_traces_recover_offset_tilt_and_edges(frame):
    _, _, t, _ = frame
    assert len(t) >= 15
    assert np.allclose(t.dx, dx_true(t.xabs), atol=0.15)
    assert np.allclose(t.tilt, TRUTH["tilt"], atol=0.002)
    assert np.allclose(t.blue, TRUTH["blue"], atol=0.6)
    assert np.allclose(t.red, TRUTH["red"], atol=0.6)


def test_geometry_predicts_the_target_trace(frame):
    cut, _, _, geom = frame
    g = geom.at(cut.xpix + X0, cut.ypix + Y0)
    assert g["dx"] == pytest.approx(dx_true(cut.xpix + X0), abs=0.1)
    assert g["blue"] == pytest.approx(TRUTH["blue"], abs=0.5)
    assert g["red"] == pytest.approx(TRUTH["red"], abs=0.5)


def test_cross_profile_is_unit_box_normalised(frame):
    cut, _, t, _ = frame
    prof = cross_profile(cut, t)
    assert prof.nstars >= 5
    p = prof.at(0.5)
    assert np.interp(np.arange(-6, 7), prof.grid, p).sum() == pytest.approx(1.0, abs=1e-6)
    assert abs(prof.grid[np.argmax(p)]) <= 0.15


def test_extraction_recovers_per_row_flux_and_edges(frame):
    cut, _, t, geom = frame
    pos = refine_trace(cut, predict_trace(cut, geom), cross_profile(cut, t))
    assert abs(pos.shift) < 0.2
    rows = extract_rows(cut, pos, cross_profile(cut, t))
    mid = rows.frac.between(0.15, 0.85)
    assert np.nanmedian(rows.counts[mid]) == pytest.approx(0.3, rel=0.03)
    pull = (rows.counts[mid] - 0.3) / rows.counts_err[mid]
    assert 0.8 < np.nanstd(pull) < 1.25
    top, bot = edge_crossings(rows.counts.values, rows.row.values.astype(float), ELEMENTS["PRISM"])
    assert top == pytest.approx(cut.ypix + Y0 + TRUTH["blue"], abs=1.5)
    assert bot == pytest.approx(cut.ypix + Y0 + TRUTH["red"], abs=1.5)


def test_reduce_frame_end_to_end(monkeypatch):
    """With a flat table of 1e19 DN/s per unit f_lambda, flam = counts * stretch / 1e19."""
    tab = flat_absflux()
    monkeypatch.setattr(pl, "load_absflux", lambda *a, **k: tab)
    monkeypatch.setattr(ex, "load_absflux", lambda *a, **k: tab)
    cut, stars = prism_frame(sn_amp=1.0)
    fs = pl.reduce_frame(cut, stars)
    m = fs.meta
    assert m["wavelength_from"] == "edges"
    assert m["y_blue"] == pytest.approx(cut.ypix + Y0 + TRUTH["blue"], abs=1.0)
    stretch = (TRUTH["blue"] - TRUTH["red"]) / ELEMENTS["PRISM"].n_index
    mid = fs.rows.frac.between(0.15, 0.85)
    assert np.nanmedian(fs.rows.flam[mid]) == pytest.approx(stretch / 1e19, rel=0.03)
    assert fs.rows.wavelength_nm[mid].between(751, 1796).all()


def test_doubled_frame_fails_with_a_clear_message(monkeypatch):
    """A pointing jump that puts a copy of every star 15 px across the dispersion leaves none isolated."""
    tab = flat_absflux()
    monkeypatch.setattr(pl, "load_absflux", lambda *a, **k: tab)
    monkeypatch.setattr(ex, "load_absflux", lambda *a, **k: tab)
    cut, stars = prism_frame(sn_amp=1.0)
    cut.sci = 0.5 * (cut.sci + np.roll(cut.sci, (5, 15), axis=(0, 1)))
    with pytest.raises(ValueError, match="none of the .* star traces is isolated"):
        pl.reduce_frame(cut, stars)


def test_geometry_without_isolated_stars_is_refused(frame):
    _, _, t, _ = frame
    with pytest.raises(ValueError, match=f"none of the {len(t)} star traces"):
        fit_geometry(t.assign(crowded=True), "PRISM", "WFI04")


def test_trace_prediction_needs_both_edge_planes(frame):
    cut, _, _, geom = frame
    partial = Geometry(geom.element, geom.detector, dict(geom.coef), geom.rms, geom.n)
    partial.coef["blue"] = np.array([np.nan, 0.0, 0.0])
    with pytest.raises(ValueError, match="no blue plane"):
        predict_trace(cut, partial)
