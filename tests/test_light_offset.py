import numpy as np
import pandas as pd

from roman_slitless.calib import FluxTie, RowSolution
from roman_slitless.pipeline import apply_light_offset, calibrate_rows, edge_shift, fit_light_offset
from roman_slitless.spectrum import FrameSpectrum

DET = "WFI01"


def _frame(J, shift, src="edges", noise=0.0, rng=None):
    """A prism frame whose light sits `shift` rows from the geometry's prediction (its edges measured or not)."""
    g = RowSolution(element="PRISM", detector=DET, y_ref=1100.0, i_ref=0.0, stretch=1.0)
    e = 0.0 if rng is None else rng.normal(0, noise)
    meas = g.shifted(shift + e)
    sol = meas if src != "geometry" else g
    meta = dict(element="PRISM", wavelength_from=src, drow_dsky=list(J),
                y_blue=sol.y_blue, y_red=sol.y_red, y_blue_geometry=g.y_blue, y_red_geometry=g.y_red)
    rows = pd.DataFrame(dict(row=np.arange(950, 1150), counts=np.ones(200), counts_err=np.full(200, 0.1),
                             host=np.nan, host_err=np.nan))
    calibrate_rows(rows, sol, FluxTie.none())
    return FrameSpectrum(rows, meta, calibration=dict(solution=sol, tie=FluxTie.none()))


def test_edge_shift_mean_of_both_edges():
    assert edge_shift(dict(wavelength_from="edges", y_blue=10, y_blue_geometry=6, y_red=2, y_red_geometry=0)) == 3
    assert edge_shift(dict(wavelength_from="red edge", y_blue=10, y_blue_geometry=6, y_red=2, y_red_geometry=0)) == 2
    assert edge_shift(dict(wavelength_from="geometry", y_blue=0, y_blue_geometry=0, y_red=0, y_red_geometry=0)) is None


def test_two_roll_angles_fix_the_offset_in_both_directions():
    rng = np.random.default_rng(1)
    off = np.array([2.0, -3.0])  # arcsec east, north
    rolls = [np.array([9.0, 1.0]), np.array([-1.0, 9.0])]  # rows per arcsec at two roll angles
    frames = [_frame(J, J @ off, noise=0.3, rng=rng) for J in rolls for _ in range(4)]
    fit = fit_light_offset(frames)
    assert fit["rank"] == 2 and fit["n_frames"] == 8
    assert abs(fit["east_arcsec"] - 2) < 0.1 and abs(fit["north_arcsec"] + 3) < 0.1


def test_outlier_frame_is_clipped():
    J = np.array([9.0, 0.0])
    frames = [_frame(J, 9.0) for _ in range(5)] + [_frame(J, 60.0)]
    fit = fit_light_offset(frames)
    assert fit["n_frames"] == 5 and abs(fit["east_arcsec"] - 1) < 1e-6


def test_one_roll_angle_gives_its_projection_and_shifts_faint_frames():
    J = np.array([6.0, 8.0])  # one roll angle: only the component along J is known
    bright = [_frame(J, 20.0) for _ in range(3)]
    faint = _frame(J, 20.0, src="geometry")
    wl0 = faint.rows.wavelength_nm.copy()
    fit = fit_light_offset(bright)
    assert fit["rank"] == 1
    assert np.isclose(np.dot(J, [fit["east_arcsec"], fit["north_arcsec"]]), 20.0)
    assert apply_light_offset(bright + [faint], fit) == 1
    assert faint.meta["wavelength_from"] == "geometry+offset" and np.isclose(faint.meta["light_offset_rows"], 20.0)
    # now the faint frame's wavelengths match a bright frame's, row for row
    assert np.allclose(faint.rows.wavelength_nm, bright[0].rows.wavelength_nm, equal_nan=True)
    assert not np.allclose(wl0, faint.rows.wavelength_nm, equal_nan=True)


def test_too_few_edge_frames():
    assert fit_light_offset([_frame([9.0, 0.0], 5.0)]) is None
