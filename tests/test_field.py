from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from roman_slitless import gdps
from roman_slitless.cli import main
from roman_slitless.field import catalog, combine, extract, imaging, lines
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




def test_bright_cut_masks_only_light_no_neighbour_model_explains():
    ny, nx, rows = 400, 120, np.arange(50, 350)
    src = extract.Source(rows, np.full(len(rows), 60.0), 4, 1.2, nx)
    own = np.full(len(rows), 0.05)
    halo = np.full((ny, nx), 0.06)  # above BRIGHT_T, below CONTAM_SIGMA x the pixel error
    img = halo.copy()
    extract.paint(img, src, own)
    e2 = np.full((ny, nx), 0.05 ** 2)
    M_own = np.zeros((ny, nx))
    extract.paint(M_own, src, own)
    M_halo = M_own + halo  # a neighbour's model that explains the halo

    explained, _ = extract.box_extract(img, e2, src, M_halo, own, halo)
    unexplained, _ = extract.box_extract(img, e2, src, M_own, own, halo)
    raw, _ = extract.box_extract(img, e2, src, M_halo, own, halo, net_bright=False)
    assert np.isfinite(explained).all()
    assert np.isnan(unexplained).all() and np.isnan(raw).all()


def test_bright_star_is_not_masked_by_its_own_wings():
    """Wings the profile underestimates, uneven between the side bands, cost a bright star no rows."""
    ny, nx, rows = 400, 120, np.arange(50, 350)
    src = extract.Source(rows, np.full(len(rows), 60.0), 4, 1.2, nx)
    own = np.full(len(rows), 100.0)
    x = np.arange(nx) - 60.0
    wings = np.broadcast_to(0.3 * np.exp(-np.abs(x) / 30) * (1 + 0.1 * np.sign(x)), (ny, nx))
    img = wings.copy()
    extract.paint(img, src, own)
    M_own = np.zeros((ny, nx))
    extract.paint(M_own, src, own)

    c, _ = extract.box_extract(img, np.full((ny, nx), 0.02 ** 2), src, M_own, own, img)
    assert np.isfinite(c).all()
    assert np.median(c / src.box_frac) == pytest.approx(100.0, rel=0.02)


def test_crowding_is_the_median_neighbour_light_over_a_source_own():
    nx, rows = 160, np.arange(50, 350)

    def frame(xs, counts):
        srcs = {i: extract.Source(rows, np.full(len(rows), x), 4, 1.2, nx) for i, x in enumerate(xs)}
        S = {i: np.full(len(rows), c) for i, c in enumerate(counts)}
        M = np.zeros((400, nx))
        for i, s in srcs.items():
            extract.paint(M, s, S[i])
        return extract.crowding(M, srcs, S)

    assert frame([20.0, 70.0, 120.0], [5.0, 5.0, 5.0]) == pytest.approx(0.0, abs=1e-6)
    # faint stars on the trace of a bright one: the median source holds its bright neighbour's light
    assert frame([70.0, 70.5, 71.0, 71.5, 72.0], [100.0, 1.0, 1.0, 1.0, 1.0]) > extract.CROWDED_OVERLAP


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


def _one_source(f, e, shape_r=0.0, kind="PSF", half=3):
    grid = combine.GRID
    sp = dict(id=np.array([1]), grid=grid, flux=f[None].astype(np.float32), err=e[None].astype(np.float32),
              nexp=np.full((1, len(grid)), 3, np.uint8), zeroth=np.zeros((1, len(grid)), bool),
              overlap=np.zeros((1, len(grid))), half=np.array([half], np.uint8), frames=np.array(["a"], object))
    cat = pd.DataFrame(dict(id=[1], ra=[10.0], dec=[0.0], type=[kind], shape_r=[shape_r], galaxy=[True],
                            in_footprint=[True], mag_z=[22.0], z_phot_median=[1.2], z_phot_l68=[1.1], z_phot_u68=[1.3]))
    return sp, cat


def test_halpha_blend_broader_than_the_filter_comes_back_whole():
    """l1_flux is the full Halpha+[NII] flux of a line 2.3x the detection filter's width on a sloped continuum."""
    rng = np.random.default_rng(5)
    grid, z, ha, n2, s = combine.GRID, 1.2, 300.0, 0.3, 2.7
    f = 20 + 0.02 * (grid - 1400)
    for rest, amp in ((656.46, ha), (658.52, n2 * ha), (654.99, n2 * ha / lines.NII_RATIO)):
        f += amp * np.exp(-0.5 * ((grid - rest * (1 + z)) / s) ** 2) / (s * np.sqrt(2 * np.pi))
    e = np.full(len(grid), 1.0)
    sp, cat = _one_source(f + rng.normal(0, 1.0, len(grid)), e)
    peaks, _ = lines.find_lines(grid, sp["flux"][0].astype(float), e, lines.line_sigma(0.0))
    assert max(p["a"] for p in peaks) < 0.8 * ha  # the matched filter's own estimate

    _, objs = lines.find_all(sp, cat)
    o = objs.iloc[0]
    cgs = lines.FLUX_CGS * lines.APCOR
    assert o.best_line == "Ha"
    assert o.l1_flux / cgs == pytest.approx(ha * (1 + n2 * (1 + 1 / lines.NII_RATIO)), rel=0.05)
    assert o.l1_flux == pytest.approx(o.ha_flux + o.nii_flux)
    assert o.ha_flux / cgs == pytest.approx(ha, rel=0.1)
    assert o.l1_sigma == pytest.approx(s, rel=0.1)


def test_aperture_correction_is_apcor_for_point_sources_and_grows_with_size():
    assert lines.aperture_correction(0.0, "PSF", 3) == pytest.approx(lines.APCOR)
    assert lines.aperture_correction(np.nan, "REX", 3) == pytest.approx(lines.APCOR)
    halves = {r: np.clip(np.rint(2.5 + r / lines.PIX), 3, 10) for r in (0.2, 0.5, 1.0, 2.0)}
    exp = [lines.aperture_correction(r, "EXP", h) for r, h in halves.items()]
    assert np.all(np.diff(exp) > 0) and exp[0] > lines.APCOR
    assert lines.aperture_correction(1.0, "DEV", 10) > lines.aperture_correction(1.0, "EXP", 10)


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


def test_sed_with_z_and_w1_alone_is_the_log_wavelength_line():
    sens = extract.Sensitivity("WFI01")
    ty = np.linspace(100.0, 1600.0, len(extract.LAM))
    rows = np.arange(150, 1550)
    cat = pd.DataFrame(dict(mag_z=[21.0], mag_w1=[20.0], mag_g=[23.0]))
    nodes, mags = extract.photometry(cat)
    assert nodes.tolist() == [920.0, 3400.0]
    lam = np.interp(rows, ty, extract.LAM * 1000)
    m = 21.0 - np.log(lam / 920.0) / np.log(3400.0 / 920.0)
    flat = sens.counts_per_row(np.array([920.0]), np.array([21.0]), rows, ty)
    ok = flat > 0
    ratio = sens.counts_per_row(nodes, mags[0], rows, ty)[ok] / flat[ok]
    assert np.allclose(ratio, 10 ** (-0.4 * (m[ok] - 21.0)), rtol=1e-6)
    assert extract.sed_mag(920.0, nodes, mags[0]) == 21.0
    assert not sens.counts_per_row(nodes, np.array([np.nan, np.nan]), rows, ty).any()


def test_sed_uses_roman_bands_and_stays_flat_beyond_them():
    cat = pd.DataFrame(dict(mag_f184=[20.0], mag_f062=[22.0], mag_z=[np.nan], mag_w1=[np.nan]))
    nodes, mags = extract.photometry(cat)
    assert nodes.tolist() == [620.0, 920.0, 1842.0, 3400.0]
    assert extract.sed_mag(2500.0, nodes, mags[0]) == 20.0
    assert extract.sed_mag(500.0, nodes, mags[0]) == 22.0
    mid = 22.0 - 2.0 * np.log(1000.0 / 620.0) / np.log(1842.0 / 620.0)
    assert extract.sed_mag(1000.0, nodes, mags[0]) == pytest.approx(mid)


def _stars(rng, n, ra0=268.0, dec0=64.8, half=0.06):
    c = np.cos(np.radians(dec0))
    return pd.DataFrame(dict(id=np.arange(n), ra=ra0 + rng.uniform(-half, half, n) / c,
                             dec=dec0 + rng.uniform(-half, half, n), mag=rng.uniform(16, 20, n)))


def test_tie_finds_small_and_large_wcs_offsets():
    rng = np.random.default_rng(4)
    gaia = _stars(rng, 80)
    for dra, ddec in ((0.6, -0.9), (-180.0, 60.0)):
        det = pd.DataFrame(dict(ra=gaia.ra + dra / 3600 / np.cos(np.radians(gaia.dec)) + rng.normal(0, 0.03, 80) / 3600,
                                dec=gaia.dec + ddec / 3600 + rng.normal(0, 0.03, 80) / 3600, flux=1e4, flux_err=10.0,
                                extended=False))
        tied, off = imaging.tie(det, gaia)
        assert off[2] >= 70
        sep = np.hypot((tied.ra - gaia.ra) * np.cos(np.radians(gaia.dec)), tied.dec - gaia.dec) * 3600
        assert np.median(sep) < 0.05


def test_merge_keeps_repeated_sources_and_drops_noise():
    """Two sources seen in most of eight exposures per band survive; noise peaks seen once or twice do not."""
    rng = np.random.default_rng(5)
    poly = _square(268.0, 64.8)
    fr = pd.DataFrame(dict(obs_id=[f"r0104201001001001{k:03d}_0001_wfi01_{b}" for b in ("f146", "f184")
                                   for k in range(8)], filters=["F146"] * 8 + ["F184"] * 8, s_region=poly, why=""))
    rows = []
    truth = {(268.0, 64.8): (1000.0, 0.0), (268.01, 64.81): (200.0, 0.4)}
    for r in fr.itertuples():
        for (ra, dec), (flux, r50) in truth.items():
            if rng.random() < 0.8:
                rows.append(dict(ra=ra + rng.normal(0, 0.03) / 3600 / 0.43, dec=dec + rng.normal(0, 0.03) / 3600,
                                 flux=flux * (1.5 if r.filters == "F184" else 1.0) * rng.normal(1, 0.05),
                                 flux_err=20.0, r50=r50, extended=r50 > 0, band=r.filters,
                                 exposure=r.obs_id.rsplit("_", 2)[0]))
        for _ in range(30):  # noise peaks at random places
            rows.append(dict(ra=268.0 + rng.uniform(-0.05, 0.05) / 0.43, dec=64.8 + rng.uniform(-0.05, 0.05),
                             flux=60.0, flux_err=20.0, r50=0.2, extended=True, band=r.filters,
                             exposure=r.obs_id.rsplit("_", 2)[0]))
    src = imaging.merge(pd.DataFrame(rows), fr)
    assert len(src) == 2
    bright = src.loc[src.mag_f146.idxmin()]
    assert bright.mag_f146 == pytest.approx(imaging.ZP_NJY - 2.5 * np.log10(1000.0), abs=0.05)
    assert bright.mag_f184 == pytest.approx(bright.mag_f146 - 2.5 * np.log10(1.5), abs=0.05)
    assert abs(bright.ra - 268.0) * 3600 * 0.43 < 0.05 and abs(bright.dec - 64.8) * 3600 < 0.05


def test_one_detection_is_enough_only_where_one_frame_covers_the_source():
    rng = np.random.default_rng(3)
    deep, single = _square(268.0, 64.8), _square(268.5, 64.8)
    fr = pd.DataFrame(dict(obs_id=[f"r0101401001001001{k:03d}_0001_wfi01_f146" for k in range(4)]
                           + ["r0101401002001001001_0001_wfi01_f158"],
                           filters=["F146"] * 4 + ["F158"], s_region=[deep] * 4 + [single], why=""))
    rows = []
    for (ra, f, flux) in [(268.5, fr.obs_id[4], 1000.0), (268.52, fr.obs_id[4], 100.0), (268.02, fr.obs_id[0], 1000.0)]:
        rows.append(dict(ra=ra, dec=64.8, flux=flux, flux_err=20.0, r50=0.0, extended=False,
                         band=f.rsplit("_", 1)[1].upper(), exposure=f.rsplit("_", 2)[0]))
    for k in range(4):  # a source in all four deep frames
        rows.append(dict(ra=268.0 + rng.normal(0, 0.02) / 3600 / 0.43, dec=64.81, flux=300.0, flux_err=20.0, r50=0.0,
                         extended=False, band="F146", exposure=fr.obs_id[k].rsplit("_", 2)[0]))
    src = imaging.merge(pd.DataFrame(rows), fr)
    # the S/N 50 single in the one-frame area stays; S/N 5 there and S/N 50 seen once of four frames do not
    assert sorted(np.round(src.ra, 2).tolist()) == [268.0, 268.5] and src.n_det.tolist().count(1) == 1

    # near a G = 10 star (star_radius 50 arcsec) a single detection is dropped unless it is that star
    c = np.cos(np.radians(64.8))
    det = pd.DataFrame(dict(ra=268.5 + np.array([0.0, 20.0, 120.0]) / 3600 / c, dec=64.8, flux=[5e5, 1000.0, 1000.0],
                            flux_err=20.0, r50=0.0, extended=False, band="F158",
                            exposure=fr.obs_id[4].rsplit("_", 2)[0]))
    gaia = pd.DataFrame(dict(id=[7], ra=[268.5], dec=[64.8], mag=[10.0]))
    out = imaging.sources(det, fr, gaia, 25.5)
    assert np.round((out.ra - 268.5) * 3600 * c).tolist() == [0.0, 120.0] and out.gaia_id.tolist() == [7, -1]


def test_roman_ids_are_unique_and_clear_of_legacy():
    ra, dec = np.array([0.0, 359.99999, 268.0, 268.0]), np.array([-89.9, 10.0, 64.8, 64.8 + 0.02 / 3600])
    ids = imaging.roman_ids(ra, dec)
    assert len(set(ids)) == 4 and ids.dtype == np.int64 and ids.min() > 2 ** 62


def test_roman_sources_take_legacy_photoz_and_both_adds_what_legacy_lacks():
    ls = pd.DataFrame(dict(id=[11, 12], ls_id=[11, 12], ra=[268.0, 268.01], dec=[64.8, 64.8], type=["EXP", "PSF"],
                           mag_z=[19.0, 21.0], mag_w1=[18.5, 21.5], shape_r=[3.0, 0.0], z_phot_median=[0.4, 1.1],
                           z_phot_l68=[0.3, 1.0], z_phot_u68=[0.5, 1.2], z_spec=[-99.0, -99.0], galaxy=[True, False]))
    c = np.cos(np.radians(64.8))
    src = pd.DataFrame(dict(id=[1, 2, 3], ra=[268.0 + 0.1 / 3600 / c, 268.0 + 2.0 / 3600 / c, 268.02],
                            dec=[64.8, 64.8, 64.8], type=["EXT", "EXT", "PSF"], mag_f146=[18.6, 22.0, 23.0],
                            mag_grism=[18.6, 22.0, 23.0], shape_r=[2.0, 0.3, 0.0], gaia_id=-1,
                            galaxy=[False, True, False], n_det=9))
    r = catalog.with_photoz(src, ls)
    assert r.ls_id.tolist() == [11, -1, -1] and r.z_phot_median.iloc[0] == 0.4 and np.isnan(r.z_phot_median.iloc[2])
    assert r.galaxy.tolist() == [True, True, False]  # Legacy's verdict on 1 wins over Roman's point source
    b = catalog.legacy_plus_roman(ls, src)
    # source 2 sits inside the Legacy galaxy's 1.5 half-light radii: a fragment, not a new source
    assert b.id.tolist() == [11, 12, 3]
    assert b.mag_f146.iloc[0] == 18.6 and np.isnan(b.mag_f146.iloc[1])
    assert b.origin.tolist() == ["both", "legacy", "roman"] and b.ls_id.iloc[2] == -1
    e = catalog.legacy_plus_roman(ls.iloc[:0], src)
    assert e.id.tolist() == [1, 2, 3] and set(e.origin) == {"roman"}


def test_field_init_passes_the_catalogue_choice(monkeypatch, capsys):
    seen = {}
    monkeypatch.setattr(catalog, "build", lambda program, field, **kw: seen.update(kw) or dict(sources=1))
    main(["field", "init", "1042", "x", "--catalog", "both", "--roman-mag-max", "25"])
    assert seen["sources"] == "both" and seen["roman_mag_max"] == 25.0 and seen["mag_max"] == 24.5
    main(["field", "init", "1042", "x"])
    assert seen["sources"] == "legacy"


def test_flags_drop_dead_and_reference_pixels_only():
    flags = np.array([0, 1 << 1, 1 << 11, 1 << 5, 1 << 10, np.int32(-2 ** 31), 6], np.int32)
    assert imaging.usable(flags).tolist() == [True, True, True, False, False, False, True]


def test_detections_near_bright_stars_need_a_higher_detection_fraction():
    gaia = pd.DataFrame(dict(id=[7], ra=[268.0], dec=[64.8], mag=[10.0]))
    c = np.cos(np.radians(64.8))
    r = imaging.star_radius(10.0)  # 50 arcsec
    src = pd.DataFrame(dict(ra=268.0 + np.array([0.5, 1.2, 3.0]) * r / 3600 / c, dec=64.8))
    assert imaging.near_bright_star(src, gaia).tolist() == [True, False, False]
    assert not imaging.near_bright_star(src, gaia.assign(mag=17.0)).any()


def test_knots_of_a_large_galaxy_are_fragments_but_neighbours_and_stars_are_not():
    c = np.cos(np.radians(64.8))
    dx = np.array([0.0, 1.5, 4.0, 1.0, 0.2])  # arcsec east of a 2 arcsec galaxy
    src = pd.DataFrame(dict(ra=268.0 + dx / 3600 / c, dec=64.8, mag_grism=[16.0, 21.0, 21.0, 18.0, 22.0],
                            shape_r=[2.0, 0.3, 0.3, 0.0, 1.0], gaia_id=[-1, -1, -1, 5, -1]))
    assert imaging.fragments(src).tolist() == [False, True, False, False, True]


def test_pooled_pointing_fits_x_across_the_field_and_takes_edge_medians():
    rng = np.random.default_rng(3)
    xf, yf = rng.uniform(-0.4, 0.4, 60), rng.uniform(-0.2, 0.2, 60)
    dx = 0.5 + 2.0 * yf  # a roll: x shifts by up to 0.4 px across the field
    dx[0] = 30.0  # a blend
    red = np.r_[np.full(59, 5.0), 40.0]
    res = np.c_[xf, yf, dx, np.full(60, -2.0), red].astype(np.float32)
    second = np.r_[np.full(40, 0.1), np.full(20, 0.9)].astype(np.float32)
    p = extract.pooled_pointing([dict(res=res[:30], second=second[:30]), dict(res=res[30:], second=second[30:])])
    at = extract.plane(np.array(p["dx"]["field_plane"]), *extract.field_xy([0.0, 0.0], [-0.2, 0.2]))
    assert p["dx"]["n"] == 59 and at == pytest.approx([0.1, 0.9], abs=1e-3)
    assert p["red"]["n"] == 60 and p["red"]["offset"] == pytest.approx(5.0) and p["blue"]["offset"] == -2.0
    assert p["doubling"]["second"] == pytest.approx(0.1)
    assert extract.pooled_pointing([])["dx"]["n"] == 0


def test_star_planes_without_any_star_trace(monkeypatch):
    monkeypatch.setattr(extract, "star_traces", lambda *a, **k: pd.DataFrame())
    cut = SimpleNamespace(world_to_pix=lambda ra, dec: (np.full(1, 10.0), np.full(1, 10.0)), sci=np.zeros((50, 50)))
    geom, dbl, stars = extract.star_planes(cut, None, pd.DataFrame(dict(ra=[1.0], dec=[1.0], mag=[15.0])))
    assert geom is None and dbl["n"] == 0 and len(stars["res"]) == 0


def test_doubled_reason_tells_blurred_traces_from_a_second_image():
    double = dict(n=5, second=0.6, separate=True)
    blur = dict(n=5, second=0.35, separate=False)
    pooled = dict(n=80, second=0.4)
    assert extract.doubled_reason(double, double).startswith("doubled star traces (second image 0.60 of peak)")
    assert extract.doubled_reason(blur, blur).startswith("blurred star traces (0.35 of peak")
    why = extract.doubled_reason(pooled, blur, " in the exposure")
    assert why.startswith("blurred star traces in the exposure (0.40")
    # the frame's own stars are missing or pass, so they cannot say which it is
    for own in (dict(n=0, second=np.nan), dict(n=2, second=0.1, separate=False)):
        assert extract.doubled_reason(pooled, own).startswith("doubled or blurred star traces (0.40")
    # a frame's own refusal is one its exposure's stars can settle
    assert all(extract.doubled_reason(d, d).startswith(extract.POINTING) for d in (double, blur))


def test_run_places_frames_short_of_stars_from_their_exposure(tmp_path, monkeypatch):
    obs = [f"r0104701001001001001_0001_wfi{d:02d}_grism" for d in (1, 2, 3)] + ["r0104701001001001001_0002_wfi01_grism"]
    pd.DataFrame(dict(obs_id=obs, s_region=_square(80.4, -69.4))).to_csv(tmp_path / "exposures.csv", index=False)
    pd.DataFrame(dict(id=[1], ra=[80.4], dec=[-69.4])).to_csv(tmp_path / "catalog.csv", index=False)
    pd.DataFrame(dict(ra=[80.4], dec=[-69.4], mag=[15.0])).to_csv(tmp_path / "gaia.csv", index=False)
    own = dict(zip(obs, [12, 4, 7, 3]))
    calls, measured = [], []

    def planes(cut, prior, gaia):
        measured.append(cut)
        n = own[cut]
        res = np.tile(np.float32([0.1, 0.0, 1.5, -2.0, 4.0]), (n, 1))  # one spot: a constant x offset
        return None, {}, dict(res=res, second=np.full(n, 0.1, np.float32))

    def fake(cut, catalog, gaia, poly, reject_doubled=True, pooled=None, planes=None):
        calls.append((cut, pooled))
        n = own[cut]
        total = n if pooled is None or n >= extract.MIN_STARS else pooled["dx"]["n"]
        where = "" if pooled is None else " in the exposure"
        why = f"only {total} star traces{where} to check the pointing" if total < extract.MIN_STARS else ""
        return extract._empty(cut, "WFI01", why, stars=planes[2], own=n)

    monkeypatch.setattr(extract, "read_frame", lambda o, exp, fits_dir=None: o)
    monkeypatch.setattr(extract.gdps, "trace_prior", lambda cut: None)
    monkeypatch.setattr(extract, "star_planes", planes)
    monkeypatch.setattr(extract, "extract_frame", fake)
    extract.run(tmp_path)
    second = {o: p for o, p in calls if p is not None}
    # the 4- and 7-star frames take the 23 stars of their exposure; the lone 3-star exposure stays refused
    assert sorted(second) == sorted(obs[1:]) and sorted(measured) == sorted(obs)
    assert second[obs[1]]["dx"]["n"] == 23 and second[obs[1]]["dx"]["offset"] == pytest.approx(1.5)
    refused = {o: str(np.load(tmp_path / "frames" / f"{o}.npz")["refused"]) for o in obs}
    assert refused[obs[1]] == "" and refused[obs[3]] == "only 3 star traces in the exposure to check the pointing"
    calls.clear()
    extract.run(tmp_path, [obs[2]], overwrite=True)  # its siblings' stars come from their files
    assert calls[-1][1]["dx"]["n"] == 23


@pytest.mark.parametrize("reasons, message", [
    ([], "no frames; run `roman-slitless field extract` first"),
    (["blurred traces", "doubled traces", "blurred traces"],
     "none of the 3 frames .* \\(2 refused: blurred traces; 1 refused: doubled traces\\)"),
    (["blurred traces", ""], "none of the 2 frames .* \\(1 refused: blurred traces; 1 without a source\\)"),
])
def test_combine_says_why_there_is_nothing_to_combine(tmp_path, reasons, message):
    (tmp_path / "frames").mkdir()
    for i, r in enumerate(reasons):
        np.savez(tmp_path / "frames" / f"f{i}.npz", **extract._empty(f"f{i}", "WFI01", r))
    with pytest.raises(ValueError, match=message):
        combine.run(tmp_path)
    assert not (tmp_path / "spectra.npz").exists()


def test_run_refuses_an_exposure_with_no_catalogued_source_without_reading_it(tmp_path, monkeypatch):
    obs = [f"r0104701001001001001_0001_wfi{d:02d}_grism" for d in (1, 2)]
    obs += [f"r0104701004001012001_0001_wfi{d:02d}_grism" for d in (1, 2)]
    regions = [_square(80.4, -69.4), _square(80.4, -69.2), _square(73.0, -67.3), _square(73.0, -67.1)]
    pd.DataFrame(dict(obs_id=obs, s_region=regions)).to_csv(tmp_path / "exposures.csv", index=False)
    pd.DataFrame(dict(id=[1], ra=[73.0], dec=[-67.1])).to_csv(tmp_path / "catalog.csv", index=False)
    pd.DataFrame(dict(ra=[80.4], dec=[-69.4], mag=[15.0])).to_csv(tmp_path / "gaia.csv", index=False)
    read = []

    def fake(cut, catalog, gaia, poly, reject_doubled=True, pooled=None, planes=None):
        return extract._empty(cut, "WFI01", "")

    monkeypatch.setattr(extract, "read_frame", lambda o, exp, fits_dir=None: read.append(o) or o)
    monkeypatch.setattr(extract.gdps, "trace_prior", lambda cut: None)
    monkeypatch.setattr(extract, "star_planes", lambda cut, prior, gaia: (None, {}, extract.no_stars()))
    monkeypatch.setattr(extract, "extract_frame", fake)
    extract.run(tmp_path)
    # the second exposure's uncovered wfi01 is still read: its stars can place its covered sibling
    assert read == obs[2:]
    refused = {o: str(np.load(tmp_path / "frames" / f"{o}.npz")["refused"]) for o in obs}
    assert refused[obs[0]] == refused[obs[1]] == "no catalogued sources" and refused[obs[2]] == ""
