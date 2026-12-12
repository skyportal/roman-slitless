import numpy as np
import pytest

import roman_slitless.calib as calib
from roman_slitless.calib import ELEMENTS, FluxTie, RowSolution, edge_indices, optmodel_stretch, synth_ab

from .synth import flat_absflux


@pytest.mark.parametrize("element", ["PRISM", "GRISM"])
def test_row_solution_maps_edges_to_table_edges(element):
    el = ELEMENTS[element]
    yb, yr = (1105.0, 922.0) if el.blue_up else (500.0, 1380.0)
    sol = RowSolution.from_edges(element, "WFI04", yb, yr)
    assert sol.index([yb, yr]) == pytest.approx(edge_indices(element, "WFI04"))
    assert sol.y_blue == pytest.approx(yb) and sol.y_red == pytest.approx(yr)
    assert sol.row_of_index(sol.index(1000.0)) == pytest.approx(1000.0)


def test_grism_red_edge_follows_each_tables_cutoff():
    """The CRDS grism cutoff is 1918 nm on WFI01 but 1906 nm on WFI17, where 1014/1042 star edges also end."""
    assert edge_indices("PRISM", "WFI17") == (ELEMENTS["PRISM"].i_blue, ELEMENTS["PRISM"].i_red)
    blue, red = zip(*(edge_indices("GRISM", f"WFI{d:02d}") for d in (1, 11, 17)))
    assert blue == (-0.5, -0.5, -0.5)
    assert red == pytest.approx((846.5, 845.6, 835.6), abs=0.1)
    w01, _ = calib.load_absflux("GRISM", "WFI01").at(red[0])
    w17, _ = calib.load_absflux("GRISM", "WFI17").at(red[2])
    assert (w01, w17) == pytest.approx((1917.7, 1906.0), abs=0.2)


def test_red_edge_solution_matches_edge_solution():
    a = RowSolution.from_edges("GRISM", "WFI11", 500.0, 1380.0)
    b = RowSolution.from_red_edge("GRISM", "WFI11", 1380.0, a.stretch)
    assert b.index(800.0) == pytest.approx(a.index(800.0))


def test_sensitivity_per_row_divides_by_stretch():
    """A table pixel spread over s rows puts 1/s of its counts in each row."""
    tab = flat_absflux()
    sol = RowSolution("PRISM", "WFI04", 1000.0, 3.5, 2.0)
    _, s = sol.evaluate([990.0], tab)
    assert s[0] == pytest.approx(0.5e19)


def test_synth_ab_of_flat_fnu():
    wl = np.linspace(1000, 1900, 500)
    fnu_cgs = 10 ** (-0.4 * (20.0 + 48.6))
    flam_si = fnu_cgs * 2.998e18 / (wl * 10) ** 2 / 100  # erg/s/cm2/A -> W m^-2 nm^-1
    assert synth_ab(wl, flam_si, "J") == pytest.approx(20.0, abs=0.01)
    assert synth_ab(wl, flam_si, "H") == pytest.approx(20.0, abs=0.01)
    assert np.isnan(synth_ab(wl[wl > 1300], flam_si[wl > 1300], "J"))


def test_flux_tie_factor_is_linear_between_band_centres():
    t = FluxTie(0.5, 0.6)
    assert t.factor(1255.0) == pytest.approx(10 ** 0.2)
    assert t.factor(1640.0) == pytest.approx(10 ** 0.24)
    assert t.factor(1447.5) == pytest.approx(0.5 * (10 ** 0.2 + 10 ** 0.24))


def test_optmodel_stretch_for_a_linear_dispersion(monkeypatch):
    """dy = 100 k (lambda - lambda_ref) mm-scaled rows gives 100 k (w_red - w_blue) / 1000 rows over the table span."""
    ids = np.zeros((6, 6, 6))
    ids[1, 0, 0] = 0.9
    model = {"optical_model": {"wl_reference": 1.55, "orders": {"1": {"ids_ijk_coeff": ids.tolist()}}},
             "detector_model": {"xy_centers": {11: [10.0, -20.0]}}}
    tab = flat_absflux("GRISM", "WFI11")
    monkeypatch.setattr(calib, "_optmodel", lambda element: model)
    monkeypatch.setattr(calib, "load_absflux", lambda *a, **k: tab)
    i_red = edge_indices("GRISM", "WFI11")[1]
    assert i_red == pytest.approx(846.5, abs=0.05)
    (w0, w1), _ = tab.at([0, i_red])
    s = optmodel_stretch("GRISM", "WFI11", 1000.0, 3000.0)
    assert isinstance(s, float)
    assert s == pytest.approx(90 * (w1 - w0) / 1000 / i_red)


def test_optmodel_stretch_prism_uses_log_wavelength_and_stays_on_the_table(monkeypatch):
    """Prism: dy is a polynomial in log10(lambda / wl_reference); i_red = 194.5 lies half a pixel past 195 entries."""
    ids = np.zeros((6, 6, 6))
    ids[1, 0, 0] = 0.9
    om = {"wl_reference": 1.2, "wl_transform": "log", "orders": {"1": {"ids_ijk_coeff": ids.tolist()}}}
    model = {"optical_model": om,
             "detector_model": {"xy_centers": {4: [0.0, 0.0]}}}
    tab = flat_absflux("PRISM", "WFI04")
    monkeypatch.setattr(calib, "_optmodel", lambda element: model)
    monkeypatch.setattr(calib, "load_absflux", lambda *a, **k: tab)
    s = optmodel_stretch("PRISM", "WFI04", 2044.5, 2044.5)
    i0, i1 = 3.5, tab.n - 1
    (w0, w1), _ = tab.at([i0, i1])
    assert np.isfinite(s)
    assert s == pytest.approx(90 * np.log10(w1 / w0) / (i1 - i0))


def test_nan_fallback_does_not_blank_measured_edges():
    from roman_slitless.extract import solve_rows
    bad = RowSolution("PRISM", "WFI11", np.nan, 3.5, np.nan)
    sol, src = solve_rows("PRISM", "WFI11", 2287.0, 2095.0, bad)
    assert src == "edges" and np.isfinite(sol.stretch)
