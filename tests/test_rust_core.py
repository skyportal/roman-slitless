"""Direct tests for the Rust PyO3 core extension (roman_slitless._core):
golden parity against the pure-Python reference, panic/error safety, NaN rejection,
constant single-source-of-truth, and OSG thread limits.
"""

import numpy as np
import pytest

from roman_slitless import _core, gdps, geometry, ramp
from roman_slitless.field import combine, dag, extract, imaging, lines


def test_core_version_is_exposed():
    assert isinstance(_core.core_version(), str) and len(_core.core_version()) > 0


def test_multipass_extract_matches_standalone_and_detects_crowding():
    rng = np.random.default_rng(7)
    ny, nx = 360, 140
    rows = np.arange(40, 320)
    xr0 = np.full(len(rows), 58.0)
    xr1 = np.full(len(rows), 70.0)
    srcs = [extract.Source(rows, xr0, 4, 1.2, nx), extract.Source(rows, xr1, 4, 1.2, nx)]
    truth = [np.full(len(rows), 40.0), np.full(len(rows), 60.0)]

    img = np.zeros((ny, nx), dtype=np.float32)
    for s, tr in zip(srcs, truth):
        extract.paint(img, s, tr)
    img += rng.normal(0.0, 0.05, img.shape).astype(np.float32)
    e2 = np.full((ny, nx), 0.05**2, dtype=np.float32)
    bright = np.zeros((ny, nx), dtype=np.float32)

    mp = _core.field_multipass_extract(
        img, e2, bright, None, [40, 40], [xr0, xr1], [4, 4], [1.2, 1.2], truth, True
    )
    assert not mp["crowded"]
    assert mp["model"].shape == (ny, nx)
    c0 = mp["counts"][: len(rows)]
    assert np.nanmedian(c0 / srcs[0].box_frac) == pytest.approx(40.0, rel=0.05)

    # Crowded regime: 5 overlapping sources where a bright star dominates faint neighbours
    xs_c = [70.0, 70.5, 71.0, 71.5, 72.0]
    amp_c = [200.0, 1.0, 1.0, 1.0, 1.0]
    xrs_c = [np.full(len(rows), x) for x in xs_c]
    sphot_c = [np.full(len(rows), a) for a in amp_c]
    img_c = np.zeros((ny, nx), dtype=np.float32)
    for xr, sp in zip(xrs_c, sphot_c):
        extract.paint(img_c, extract.Source(rows, xr, 4, 1.2, nx), sp)
    mp_c = _core.field_multipass_extract(
        img_c, e2, bright, None, [40] * 5, xrs_c, [4] * 5, [1.2] * 5, sphot_c, False
    )
    assert mp_c["crowded"] and mp_c["crowding"] > extract.CROWDED_OVERLAP


def test_golden_numbers_match_pure_python_reference():
    """Golden reference values captured from the pure-Python `main` implementation."""
    # 1. field.extract (isolated pair so raw box_extract is finite)
    rng_ex = np.random.default_rng(12345)
    ny, nx = 192, 128
    rows = np.arange(20, 170)
    s0 = extract.Source(rows, 50.25 + 0.01 * (rows - 20), 4, 1.3, nx)
    s1 = extract.Source(rows, 85.75 - 0.005 * (rows - 20), 4, 1.1, nx)
    assert float(s0.box_frac[0]) == pytest.approx(0.9651507907055918, abs=1e-12)
    assert float(s0.box_frac[75]) == pytest.approx(0.9653683554811803, abs=1e-12)

    img = np.zeros((ny, nx), dtype=np.float32)
    extract.paint(img, s0, np.full(len(rows), 25.0))
    extract.paint(img, s1, np.full(len(rows), 45.0))
    img += rng_ex.normal(0.0, 0.05, img.shape).astype(np.float32)
    e2 = np.full((ny, nx), 0.05**2, dtype=np.float32)
    c0, v0 = extract.box_extract(img, e2, s0)
    mc0 = extract.model_counts(c0, s0.box_frac, np.full(len(rows), 25.0))
    M = np.zeros_like(img)
    extract.paint(M, s0, mc0)
    extract.paint(M, s1, np.full(len(rows), 45.0))
    cr = extract.crowding(M, {0: s0, 1: s1}, {0: mc0, 1: np.full(len(rows), 45.0)})
    se = extract.smoothed_excess(img)
    assert float(np.nanmedian(c0)) == pytest.approx(23.92697826679796, rel=1e-5)
    assert float(np.nanmedian(v0)) == pytest.approx(0.04016249863663689, rel=1e-5)
    assert float(np.median(mc0)) == pytest.approx(24.8006197636619, rel=1e-5)
    assert float(cr) == pytest.approx(0.0, abs=1e-5)
    assert float(se[96, 51]) == pytest.approx(6.834877967834473, rel=1e-5)

    # 2. field.lines (using exact same RNG sequence as the pure-Python capture)
    grid = combine.GRID
    f = 15.0 + 0.01 * (grid - 1400.0) + 50.0 * np.exp(-0.5 * ((grid - 1444.2) / 2.1) ** 2)
    e = np.full_like(grid, 1.5)
    f = f + rng_ex.normal(0.0, 1.5, len(grid))
    peaks, _ = lines.find_lines(grid, f, e, 1.5)
    fit = lines.fit_line(grid, f, e * peaks[0]["err_scale"], peaks[0]["lam"])
    amp, amp_err = lines.marginal(fit, [1.0])
    sig_fit = lines.fit_width(fit)
    assert peaks[0]["lam"] == pytest.approx(1444.186508597044, abs=1e-6)
    assert peaks[0]["snr"] == pytest.approx(60.58131026204679, rel=1e-6)
    assert peaks[0]["err_scale"] == pytest.approx(1.0078324323331196, rel=1e-6)
    assert amp == pytest.approx(265.2011752564462, rel=1e-5)
    assert amp_err == pytest.approx(4.3686615063806356, rel=1e-5)
    assert sig_fit == pytest.approx(2.113384186809334, rel=1e-5)

    # 3. ramp.rate_image
    nr, ny_r, nx_r = 10, 32, 256
    t = ramp.resultant_times(nr)
    cube = (5000.0 + 1.5 * t[:, None, None] + rng_ex.normal(0.0, 4.0, (nr, ny_r, nx_r))).astype(np.float32)
    cube[5:, 12, 100] += 600.0
    ri = ramp.rate_image(cube, y0=0, times=t)
    assert float(ri.read_noise) == pytest.approx(3.9559996332219063, rel=1e-5)
    assert float(ri.rate[12, 100]) == pytest.approx(0.3745742495384231, rel=1e-4)
    assert float(ri.err[12, 100]) == pytest.approx(0.11014631299409584, rel=1e-4)
    assert int(ri.dq[12, 100]) == ramp.JUMP_DET
    assert float(np.nanmedian(ri.rate[4:-4, 4:-4])) == pytest.approx(0.005968833495326501, abs=1e-4)

    # 4. imaging.group
    ix = rng_ex.uniform(-50, 50, 200)
    iy = rng_ex.uniform(-50, 50, 200)
    isnr = rng_ex.uniform(5, 100, 200)
    ir50 = rng_ex.uniform(0.1, 1.0, 200)
    lab = imaging.group(ix, iy, isnr, ir50)
    assert int(lab.max() + 1) == 200
    assert lab[:10].tolist() == [130, 15, 38, 57, 98, 40, 183, 50, 67, 131]


def test_broadcasting_and_invalid_inputs_raise_normal_exceptions():
    """Array+scalar calls broadcast like NumPy, and bad inputs raise catchable Exceptions (never PanicException)."""
    # Array + scalar broadcasting
    x, y = imaging.tangent(np.array([10.0, 10.01]), 20.0, 10.0, 20.0)
    assert len(x) == 2 and x[0] == pytest.approx(0.0, abs=1e-9) and x[1] > 0.0
    ra, dec = imaging.untangent(x, 0.0, 10.0, 20.0)
    assert ra == pytest.approx([10.0, 10.01], abs=1e-6) and dec == pytest.approx([20.0, 20.0], abs=1e-6)
    xf, yf = gdps.sky_to_field(np.array([14.0, 14.1]), -70.0, 14.0, -70.0, 0.0, 1.0)
    assert len(xf) == 2 and len(yf) == 2

    # Direct _core calls with bad shapes/lengths raise ValueError (subclass of Exception)
    bad_calls = [
        lambda: _core.imaging_tangent(np.ones(3), np.ones(2), 0.0, 0.0),
        lambda: _core.gdps_sky_to_field(np.ones(3), np.ones(2), 0.0, 0.0, 0.0, 1.0),
        lambda: _core.field_smooth_counts(np.ones(5), np.ones(3)),
        lambda: _core.field_smoothed_excess(np.zeros((16, 16), np.float32)),
        lambda: _core.lines_matched_filter(np.ones(5), np.ones(3), 1.0),
        lambda: _core.ramp_rate_image(
            np.zeros((2, 8, 128), np.float32), 0, np.array([1.0, 2.0]),
            True, False, False, False, None, 200, 100, 25000.0, 5.0, None, 1.8,
        ),
    ]
    for call in bad_calls:
        with pytest.raises(Exception) as exc_info:
            call()
        assert isinstance(exc_info.value, ValueError)


def test_group_and_match_reject_nan_positions():
    with pytest.raises(ValueError, match="finite"):
        imaging.group(np.array([0.0, np.nan]), np.array([0.0, 1.0]), np.array([10.0, 10.0]), np.array([0.5, 0.5]))
    with pytest.raises(ValueError, match="finite"):
        imaging.match(np.array([10.0, np.nan]), np.array([0.0, 0.0]), np.array([10.0]), np.array([0.0]), 1.0)


def test_constants_and_osg_thread_limit():
    assert extract.MIN_PROFILE == _core.FIELD_MIN_PROFILE
    assert extract.NPASS == _core.FIELD_NPASS
    assert lines.NSIGMA == _core.LINES_NSIGMA
    assert combine.MAX_GAP == _core.COMBINE_MAX_GAP
    assert geometry.BAND == _core.GEOM_BAND
    assert gdps.ZEROTH_UM == _core.GDPS_ZEROTH_UM
    assert imaging.MIN_TIE == _core.IMAGING_MIN_TIE
    assert ramp.CHAN == _core.RAMP_CHAN
    assert "export RAYON_NUM_THREADS=1" in dag.RUN_SH
