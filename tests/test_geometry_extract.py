import dataclasses

import numpy as np
import pandas as pd
import pytest
from scipy.ndimage import gaussian_filter1d

import roman_slitless.extract as ex
import roman_slitless.geometry as geometry
import roman_slitless.pipeline as pl
from roman_slitless.calib import ELEMENTS, edge_indices
from roman_slitless.cutout import DO_NOT_USE, HOT, NO_GAIN_VALUE, OTHER_BAD_PIXEL, UNRELIABLE_SLOPE
from roman_slitless.extract import cross_profile, extract_rows, predict_trace, refine_trace
from roman_slitless.geometry import Geometry, doubling, edge_crossings, fit_geometry, star_traces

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
    stretch = (TRUTH["blue"] - TRUTH["red"]) / (ELEMENTS["PRISM"].i_red - ELEMENTS["PRISM"].i_blue)
    mid = fs.rows.frac.between(0.15, 0.85)
    assert np.nanmedian(fs.rows.flam[mid]) == pytest.approx(stretch / 1e19, rel=0.03)
    assert fs.rows.wavelength_nm[mid].between(751, 1796).all()


def _doubled(r=0.4, shift=(0, 5)):
    """prism_frame plus a copy of every source `shift` (rows, columns) away at `r` of its flux."""
    cut, stars = prism_frame(sn_amp=1.0)
    cut.sci = (cut.sci + r * np.roll(cut.sci, shift, axis=(0, 1))) / (1 + r)
    return cut, stars


def _flat_tables(monkeypatch):
    tab = flat_absflux()
    monkeypatch.setattr(pl, "load_absflux", lambda *a, **k: tab)
    monkeypatch.setattr(ex, "load_absflux", lambda *a, **k: tab)


def test_doubling_is_near_zero_on_a_clean_frame(frame):
    cut, _, t, _ = frame
    d = doubling(cut, t)
    assert d["n"] >= 15
    assert d["second"] < 0.05


@pytest.mark.parametrize("shift", [(0, 3), (0, -5), (12, 7), (5, 15), (0, 20)])
def test_doubling_measures_a_second_image_across_the_dispersion(shift):
    cut, stars = _doubled(r=0.4, shift=shift)
    t = star_traces(cut, stars.xabs.values - X0, stars.yabs.values - Y0, "PRISM", stars.mag.values)
    d = doubling(cut, t)
    assert d["second"] == pytest.approx(0.4, abs=0.05)
    assert d["offset"] == shift[1]


def test_doubled_frame_fails_with_a_clear_message(monkeypatch):
    """A second image 5 px across the dispersion at 40% of the first, like the doubled 2026aaqg frames."""
    _flat_tables(monkeypatch)
    cut, stars = _doubled(r=0.4, shift=(0, 5))
    with pytest.raises(ValueError, match=r"doubled traces: a second image \+5 px .* about 40%"):
        pl.reduce_frame(cut, stars)


def test_blurred_frame_is_not_called_doubled(monkeypatch):
    """Wide traces with no second peak, like the 601 s prism frames of program 1028."""
    _flat_tables(monkeypatch)
    cut, stars = prism_frame(sn_amp=1.0)
    cut.sci = gaussian_filter1d(cut.sci, 1.6, axis=1)
    with pytest.raises(ValueError, match=r"blurred traces: \d+% of the peak 3 px .* reject_doubled=False"):
        pl.reduce_frame(cut, stars)


@pytest.mark.parametrize("offsets, separate", [((5, -5, 7, -7, 9, -9), True), ((None,) * 6, False)])
def test_second_peaks_are_judged_star_by_star(monkeypatch, frame, offsets, separate):
    """Second images at a different offset for each star leave the stacked profile with one peak."""
    u = np.arange(-geometry._DOUBLING_HALF, geometry._DOUBLING_HALF + 1)
    core = np.exp(-0.5 * (u / 2.0) ** 2)
    profs = [core if k is None else core + 0.5 * np.exp(-0.5 * (u - k) ** 2) for k in offsets]
    stack = np.median(profs, axis=0)[geometry._DOUBLING_HALF:]
    assert stack[2] > stack[3] == stack[3:].max()
    star = iter(profs)
    monkeypatch.setattr(geometry, "_star_cross_profile", lambda *a, **k: next(star))
    d = doubling(frame[0], pd.DataFrame(dict(crowded=[False] * len(profs))), "PRISM")
    assert d["second"] > 0.3 and d["separate"] is separate


def test_doubled_frame_can_still_be_extracted_on_request(monkeypatch):
    _flat_tables(monkeypatch)
    cut, stars = _doubled(r=0.4, shift=(0, 5))
    fs = pl.reduce_frame(cut, stars, reject_doubled=False)
    assert fs.meta["doubling"]["second"] > 0.3


def test_geometry_without_isolated_stars_is_refused(frame):
    _, _, t, _ = frame
    with pytest.raises(ValueError, match=f"none of the {len(t)} star traces"):
        fit_geometry(t.assign(crowded=True), "PRISM", "WFI04")


def test_trace_prediction_needs_an_edge_plane(frame):
    cut, _, _, geom = frame
    partial = Geometry(geom.element, geom.detector, dict(geom.coef), geom.rms, geom.n)
    partial.coef["blue"] = np.array([np.nan, 0.0, 0.0])
    partial.coef["red"] = np.array([np.nan, 0.0, 0.0])
    with pytest.raises(ValueError, match="no blue, red plane"):
        predict_trace(cut, partial)


def test_unflagged_negative_pixel_on_the_trace_is_clipped(frame):
    """An unflagged -1 DN/s pixel on the trace core (like those on WFI04/WFI17 L2 frames) must not drag the row down."""
    cut, _, t, geom = frame
    prof = cross_profile(cut, t)
    pos = refine_trace(cut, predict_trace(cut, geom), prof)
    r = int(round(cut.ypix))                       # a mid-trace row
    bad = cut.sci.copy()
    bad[r, int(round(pos.x(r)))] = -1.0            # 20 sigma low, DQ left at 0
    hit = type(cut)(bad, cut.err, cut.dq, cut.x0, cut.y0, cut.xpix, cut.ypix, cut.meta, cut.header)
    clean = extract_rows(cut, pos, prof, rows=np.array([r]))
    clipped = extract_rows(hit, pos, prof, rows=np.array([r]))
    raw = extract_rows(hit, pos, prof, rows=np.array([r]), neg_clip=None)
    assert clipped.nclip[0] == 1 and clean.nclip[0] == 0
    assert clipped.counts[0] == pytest.approx(clean.counts[0], abs=3 * clean.counts_err[0])
    assert raw.counts[0] < clean.counts[0] - 3 * clean.counts_err[0]


def test_negative_clip_leaves_clean_rows_alone(frame):
    cut, _, t, geom = frame
    prof = cross_profile(cut, t)
    pos = refine_trace(cut, predict_trace(cut, geom), prof)
    a = extract_rows(cut, pos, prof)
    b = extract_rows(cut, pos, prof, neg_clip=None)
    assert (a.nclip == 0).all()
    assert np.allclose(a.counts, b.counts, equal_nan=True)


def test_good_masks_bad_flags_and_keeps_valid_ones(frame):
    cut = frame[0]
    saturated, jump, warm = 2, 4, 1 << 12
    bits = [0, DO_NOT_USE, HOT, NO_GAIN_VALUE, UNRELIABLE_SLOPE, OTHER_BAD_PIXEL, saturated, jump, warm]
    dq = cut.dq.copy()
    dq[0, :len(bits)] = bits
    good = dataclasses.replace(cut, dq=dq).good()[0, :len(bits)]
    assert good.tolist() == [True, False, False, False, False, False, True, True, True]


def test_flagged_bad_pixels_are_masked_before_the_fit(frame):
    """A -1 DN/s pixel flagged HOT but not DO_NOT_USE: in the wing it is left out and the row's flux is
    unchanged, with nothing clipped; on the trace core the row is dropped."""
    cut, _, t, geom = frame
    prof = cross_profile(cut, t)
    pos = refine_trace(cut, predict_trace(cut, geom), prof)
    r = int(round(cut.ypix))
    clean = extract_rows(cut, pos, prof, rows=np.array([r]))
    for du, dropped in ((6, False), (0, True)):
        sci, dq = cut.sci.copy(), cut.dq.copy()
        c = int(round(pos.x(r))) + du
        sci[r, c], dq[r, c] = -1.0, HOT
        got = extract_rows(dataclasses.replace(cut, sci=sci, dq=dq), pos, prof, rows=np.array([r]))
        if dropped:
            assert np.isnan(got.counts[0])
        else:
            assert got.nclip[0] == 0
            assert got.counts[0] == pytest.approx(clean.counts[0], abs=0.3 * clean.counts_err[0])


@pytest.mark.parametrize("missing", ["red", "blue"])
def test_one_edge_plane_is_completed_from_the_optical_model(frame, monkeypatch, missing):
    """Sparse fields often give blue edges but no red ones; the other edge is one table span away."""
    cut, _, _, geom = frame
    i_blue, i_red = edge_indices("PRISM", geom.detector)
    stretch = (TRUTH["blue"] - TRUTH["red"]) / (i_red - i_blue)
    monkeypatch.setattr(ex, "optmodel_stretch", lambda *a, **k: stretch)
    partial = Geometry(geom.element, geom.detector, dict(geom.coef), geom.rms, geom.n)
    partial.coef[missing] = np.array([np.nan, 0.0, 0.0])
    pos = predict_trace(cut, partial)
    assert pos.y_blue == pytest.approx(cut.ypix + TRUTH["blue"], abs=0.6)
    assert pos.y_red == pytest.approx(cut.ypix + TRUTH["red"], abs=0.6)
