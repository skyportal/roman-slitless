import numpy as np
import pandas as pd
import pytest

from roman_slitless import gdps
from roman_slitless.cli import main
from roman_slitless.field import catalog, combine, extract, lines
from roman_slitless.mast import contains


def _square(ra, dec, half=0.065):
    c = np.cos(np.radians(dec))
    v = [(ra - half / c, dec - half), (ra + half / c, dec - half), (ra + half / c, dec + half),
         (ra - half / c, dec + half)]
    return "POLYGON ICRS " + " ".join(f"{a % 360:.6f} {d:.6f}" for a, d in v)


def test_inside_matches_scalar_contains():
    rng = np.random.default_rng(1)
    v = np.array([[267.80, 64.70], [268.05, 64.72], [268.10, 64.90], [267.85, 64.95]])
    ra, dec = rng.uniform(267.7, 268.2, 400), rng.uniform(64.6, 65.0, 400)
    assert (catalog.inside(v, ra, dec) == np.array([contains(v, a, d) for a, d in zip(ra, dec)])).all()


def test_cells_cover_footprints_across_ra_zero():
    exp = pd.DataFrame(dict(s_region=[_square(0.02, -30.0), _square(10.0, 64.8)]))
    boxes = catalog.cells(exp)
    assert all(0 <= b[0] < b[1] <= 360 for b in boxes)
    for s in exp.s_region:
        for a, d in catalog.parse_polygon(s):
            assert any(b[0] <= a <= b[1] and b[2] <= d <= b[3] for b in boxes)


def test_galaxy_flag_keeps_red_point_sources():
    cat = pd.DataFrame(dict(type=["PSF", "PSF", "EXP"], mag_z=[20.0, 20.0, 21.0], mag_w1=[20.6, 19.0, 21.5]))
    assert catalog.galaxy(cat).tolist() == [False, True, True]


def test_neighbour_model_recovers_blended_trace():
    """A neighbour's trace in the side band: the first pass is rejected or biased, the model passes recover the flux."""
    rng = np.random.default_rng(2)
    ny, nx = 400, 120
    rows = np.arange(50, 350)
    truth = {0: np.full(len(rows), 40.0), 1: np.full(len(rows), 60.0)}
    srcs = {0: extract.Source(rows, np.full(len(rows), 55.0), 4, 1.2, nx),
            1: extract.Source(rows, np.full(len(rows), 67.0), 4, 1.2, nx)}
    img = np.zeros((ny, nx))
    for i, s in srcs.items():
        extract.paint(img, s, truth[i])
    e2 = np.full((ny, nx), 0.05 ** 2)
    img += rng.normal(0, 0.05, img.shape)
    first, _ = extract.box_extract(img, e2, srcs[0])
    counts = {i: extract.box_extract(img, e2, s)[0] for i, s in srcs.items()}
    for _ in range(extract.NPASS - 1):
        S = {i: extract.model_counts(counts[i], s.box_frac, truth[i]) for i, s in srcs.items()}
        M = np.zeros_like(img)
        for i, s in srcs.items():
            extract.paint(M, s, S[i])
        R = img - M
        for i, s in srcs.items():
            extract.paint(R, s, S[i])
            counts[i], _ = extract.box_extract(R, e2, s, M, S[i])
            extract.paint(R, s, S[i], -1.0)
    own = srcs[0].box_frac
    assert np.isnan(first).mean() > 0.9 or abs(np.nanmedian(first / own) / 40.0 - 1) > 0.05
    assert np.nanmedian(counts[0] / own) == pytest.approx(40.0, rel=0.05)


def test_frame_spectrum_returns_flat_flux():
    wl, sens = gdps.absflux("WFI01")
    lam_um = extract.LAM
    ty = 100.0 + (lam_um - lam_um[0]) / (lam_um[-1] - lam_um[0]) * 1500.0
    rows = np.arange(100, 1600)
    lam = np.interp(rows, ty, lam_um * 1000)
    flam = 2e-19  # W m^-2 nm^-1
    counts = flam * np.interp(lam, wl, sens, left=0, right=0) * np.gradient(lam) / np.interp(lam, wl, np.gradient(wl))
    F, E, _ = combine.frame_spectrum(100, counts, np.full(len(rows), 1e-4), ty, lam_um, "WFI01", row_shift=0.0)
    ok = np.isfinite(F)
    assert ok.sum() > 800
    assert np.allclose(F[ok], flam * combine.TO_CGS, rtol=0.01)


def test_stack_drops_single_frame_outlier():
    F = np.array([[1.0, 2.0], [1.1, 2.0], [9.0, 2.1]])
    flux, err, n = combine.stack(F, np.full_like(F, 0.1))
    assert flux[0] == pytest.approx(1.05)
    assert n.tolist() == [2, 3]


def test_lines_find_halpha_and_oiii():
    rng = np.random.default_rng(3)
    grid = combine.GRID
    z = 1.2
    f = np.full(len(grid), 20.0)
    for rest, amp in ((lines.LINES["Ha"], 60.0), (lines.LINES["OIII"], 30.0)):
        f += amp * np.exp(-0.5 * ((grid - rest * (1 + z)) / 1.5) ** 2)
    e = np.full(len(grid), 2.0)
    f += rng.normal(0, 2.0, len(grid))
    peaks, _ = lines.find_lines(grid, f, e, 1.5)
    lams = np.array([p["lam"] for p in peaks])
    assert np.abs(lams - lines.LINES["Ha"] * (1 + z)).min() < 1
    r = lines.redshifts(lams, np.array([p["snr"] for p in peaks]), 1.5, np.nan, np.nan, np.nan)
    assert r["best_line"] == "Ha" and r["z_conf"] == "multi"
    assert r["z_best"] == pytest.approx(z, abs=0.002)


def test_lines_single_line_uses_photz():
    r = lines.redshifts(np.array([1500.0]), np.array([9.0]), 1.5, 1.25, 1.1, 1.4)
    assert r["best_line"] == "Ha" and r["z_conf"] == "photz"
    r = lines.redshifts(np.array([1500.0]), np.array([9.0]), 1.5, np.nan, np.nan, np.nan)
    assert r["z_conf"] == "none"


def test_write_dag(tmp_path, capsys):
    obs = [f"r0104206003001004{k:03d}_0001_wfi{d:02d}_grism" for k in (1, 2) for d in (1, 2)]
    pd.DataFrame(dict(obs_id=obs, s_region=[_square(268, 64.8)] * 4)).to_csv(tmp_path / "exposures.csv", index=False)
    for f in ("catalog.csv", "gaia.csv"):
        (tmp_path / f).write_text("id,ra,dec\n")
    main(["field", "dag", str(tmp_path), "--max-jobs", "7"])
    assert "condor_submit_dag field.dag" in capsys.readouterr().out
    d = (tmp_path / "field.dag").read_text()
    assert d.count("extract.sub") == 2 and "PARENT ex0000 ex0001 CHILD reduce" in d and "MAXJOBS extract 7" in d
    assert f'obs_ids="{obs[0]} {obs[1]}"' in d
    sub = (tmp_path / "reduce.sub").read_text()
    assert "tars/frames_ex0000.tar,tars/frames_ex0001.tar" in sub
    assert "roman-slitless:latest" in (tmp_path / "extract.sub").read_text()
    assert (tmp_path / "run.sh").stat().st_mode & 0o100


def test_wavelength_edge_prefers_a_well_measured_red_plane():
    from roman_slitless.field.extract import wavelength_edge

    good, blended = dict(n=30, rms=1.5, offset=-16.0), dict(n=30, rms=9.0, offset=-7.0)
    assert wavelength_edge(dict(red=good, blue=good)) == "red"
    assert wavelength_edge(dict(red=blended, blue=good)) == "blue"
    assert wavelength_edge(dict(red=dict(n=4, rms=1.0), blue=good)) == "blue"
    assert wavelength_edge(dict(red=blended, blue=blended)) is None
    assert wavelength_edge(dict(red=dict(n=30, rms=None))) is None
    assert wavelength_edge(dict(red=good, blue=good), absolute=True) == "red"
    assert wavelength_edge(dict(red=dict(n=30, rms=1.5, offset=-1.0), blue=good), absolute=True) is None
