import numpy as np
import pytest

from roman_slitless import ramp
from roman_slitless.ramp import (
    CHAN,
    DO_NOT_USE,
    FRAME_TIME,
    GAIN,
    JUMP_DET,
    SATURATED,
    ols_slope,
    rate_image,
    reference_mask,
    resultant_times,
    robust_std,
)

NRES = 20


def sky(ny=64, nx=512, y0=0, level=1.0):
    r = np.full((ny, nx), level)
    r[reference_mask(y0, ny, nx)] = 0.0
    return r


def ramps(rate, nres=NRES, rn=5.0, seed=0):
    """Float cube: bias pattern + Poisson-accumulated signal + read noise."""
    rng = np.random.default_rng(seed)
    dt = np.diff(np.r_[0.0, resultant_times(nres)])
    e = rng.poisson(rate[None] * GAIN * dt[:, None, None])
    bias = 10000.0 + rng.normal(0, 50, rate.shape)
    return bias + np.cumsum(e, axis=0) / GAIN + rng.normal(0, rn, (nres, *rate.shape))


def u16(cube):
    return np.clip(np.round(cube), 0, 65535).astype(np.uint16)


def science(y0, ny, nx):
    return ~reference_mask(y0, ny, nx)


def test_resultant_times():
    """Resultant times are the mean frame number times the frame time, evenly spaced without a read pattern."""
    np.testing.assert_allclose(resultant_times(3, 2.0, [[1], [2, 3], [4, 5, 6]]), [2.0, 5.0, 10.0])
    np.testing.assert_allclose(resultant_times(3), np.array([1, 2, 3]) * FRAME_TIME)
    np.testing.assert_allclose(resultant_times(2, 2.0, [[1], [2], [3]]), [2.0, 4.0])


def test_ols_slope_exact_on_noiseless_ramps():
    """The slope of a noiseless ramp is exact, with all reads and when later reads are masked."""
    t = resultant_times(10)
    v = 3.0 + 2.5 * t[:, None, None] * np.ones((10, 2, 3))
    np.testing.assert_allclose(ols_slope(v, t), 2.5)
    ok = np.ones(v.shape, bool)
    ok[4:, 0, 0] = False
    v[4:, 0, 0] = 1e6
    ok[1:, 1, 2] = False
    out = ols_slope(v, t, ok)
    assert out[0, 0] == pytest.approx(2.5)
    assert np.isnan(out[1, 2])


def test_rates_and_errors_match_input():
    """Sky and point-source rates match the input, the errors give unit-scatter pulls, and the source is masked."""
    ny, nx = 64, 512
    truth = sky(ny, nx)
    yy, xx = np.mgrid[:ny, :nx]
    truth += 30 * np.exp(-((xx - 200) ** 2 + (yy - 32) ** 2) / (2 * 1.5 ** 2))
    r = rate_image(u16(ramps(truth)), 0)
    sci = science(0, ny, nx)
    pull = ((r.rate - truth) / r.err)[sci]
    assert abs(np.median(pull)) < 0.05
    assert 0.9 < robust_std(pull) < 1.1
    assert r.read_noise == pytest.approx(5.0, rel=0.1)
    assert abs(r.rate[32, 200] - truth[32, 200]) < 4 * r.err[32, 200]
    assert r.mask[32, 200]
    assert r.mask[sci].mean() < 0.15  # 3-sigma seeds grown by 4 px mask ~10% of pure sky


def test_jumps_rejected_and_flagged():
    """A cosmic-ray jump is flagged JUMP_DET and leaves the rate unbiased; without jump rejection it biases it."""
    ny, nx = 64, 512
    truth = sky(ny, nx)
    cube = ramps(truth, seed=1)
    hits = [(10, 100), (20, 300), (40, 450)]
    for y, x in hits:
        cube[8:, y, x] += 800.0
    r = rate_image(u16(cube), 0)
    raw = rate_image(u16(cube), 0, steps=("refpix",))
    for y, x in hits:
        assert r.dq[y, x] & JUMP_DET
        assert abs(r.rate[y, x] - truth[y, x]) < 4 * r.err[y, x]
        assert raw.rate[y, x] - truth[y, x] > 10 * raw.err[y, x]
    sci = science(0, ny, nx)
    assert ((r.dq & JUMP_DET) > 0)[sci].mean() < 0.005


def test_saturation_flagged():
    """A pixel that saturates mid-ramp keeps its rate from the earlier reads and is flagged SATURATED; one
    saturated from the first read is also DO_NOT_USE with a NaN rate."""
    ny, nx = 64, 512
    truth = sky(ny, nx)
    truth[30, 100] = 300.0
    truth[30, 200] = 5000.0
    r = rate_image(u16(ramps(truth, seed=2)), 0)
    assert r.dq[30, 100] & SATURATED and not r.dq[30, 100] & DO_NOT_USE
    assert abs(r.rate[30, 100] - 300.0) < 4 * r.err[30, 100]
    assert r.dq[30, 200] & SATURATED and r.dq[30, 200] & DO_NOT_USE
    assert np.isnan(r.rate[30, 200])
    sci = science(0, ny, nx)
    assert ((r.dq & SATURATED) > 0)[sci].sum() == 2


def test_refpix_removes_channel_drifts():
    """With the bottom reference rows in the cube, refpix removes per-channel even/odd drifts and a
    row-dependent drift common to all columns."""
    ny, nx = 64, 512
    truth = sky(ny, nx)
    cube = ramps(truth, seed=3)
    t = resultant_times(NRES)[:, None, None]
    drift = np.random.default_rng(4).uniform(-2, 2, (2, nx // CHAN))
    for c in range(nx // CHAN):
        for par in (0, 1):
            cube[:, :, c * CHAN + par:(c + 1) * CHAN:2] += drift[par, c] * t
    cube += 0.5 * t * (1 + 0.5 * np.sin(np.arange(ny) / 20))[None, :, None]
    sci = science(0, ny, nx)

    def offsets(r):
        return [np.median((r.rate - truth)[:, c * CHAN + par:(c + 1) * CHAN:2][sci[:, c * CHAN + par:(c + 1) * CHAN:2]])
                for c in range(nx // CHAN) for par in (0, 1)]

    assert np.max(np.abs(offsets(rate_image(u16(cube), 0, steps=("refpix", "jumps"))))) < 0.02
    assert np.max(np.abs(offsets(rate_image(u16(cube), 0, steps=("jumps",))))) > 0.5


def test_refpix_without_reference_rows_keeps_sky():
    """Away from the reference rows, refpix still removes a drift common to all columns, through the
    reference columns, and keeps the sky rate."""
    ny, nx, y0 = 64, 512, 512
    truth = sky(ny, nx, y0)
    cube = ramps(truth, seed=5) + 0.7 * resultant_times(NRES)[:, None, None]
    sci = science(y0, ny, nx)
    on = rate_image(u16(cube), y0, steps=("refpix", "jumps"))
    off = rate_image(u16(cube), y0, steps=("jumps",))
    assert np.median(on.rate[sci]) == pytest.approx(1.0, abs=0.01)
    assert np.median(off.rate[sci]) == pytest.approx(1.7, abs=0.01)


def test_row_and_channel_1f_removed():
    """Read-to-read row offsets, across the full row or within one channel, leave row stripes that the rows
    and channels steps remove while keeping the sky level."""
    ny, nx, y0 = 160, 512, 512
    truth = sky(ny, nx, y0)
    rng = np.random.default_rng(6)
    cube = ramps(truth, seed=7) + rng.normal(0, 20, (NRES, ny, 1))
    cube.reshape(NRES, ny, nx // CHAN, CHAN)[...] += rng.normal(0, 10, (NRES, ny, nx // CHAN, 1))
    sci = science(y0, ny, nx)

    def stripes(r):
        d = np.where(sci, r.rate, np.nan).reshape(ny, nx // CHAN, CHAN)
        m = np.nanmedian(d, axis=2)
        from scipy.ndimage import median_filter

        return np.std(m - median_filter(m, size=(31, 1), mode="nearest"))

    base = rate_image(u16(cube), y0, steps=("jumps",))
    clean = rate_image(u16(cube), y0, steps=("rows", "channels", "jumps"))
    assert stripes(base) > 0.1
    assert stripes(clean) < 0.03
    assert np.median(clean.rate[sci]) == pytest.approx(1.0, abs=0.02)


def test_reference_pixels_do_not_use():
    """Reference columns and rows are DO_NOT_USE; science pixels are not."""
    ny, nx = 32, 512
    truth = sky(ny, nx)
    r = rate_image(u16(ramps(truth, nres=8)), 0)
    ref = reference_mask(0, ny, nx)
    assert np.all(r.dq[ref] & DO_NOT_USE)
    assert not np.any(r.dq[~ref] & DO_NOT_USE)


def test_column_window_matches_full_width():
    """Outputs for whole channels of a column window equal the full-width outputs in those columns."""
    ny, nx = 48, 512
    cube = u16(ramps(sky(ny, nx), nres=10, seed=8))
    full = rate_image(cube, 0)
    win = rate_image(cube, 0, columns=(128, 384))
    np.testing.assert_allclose(win.rate, full.rate[:, 128:384], atol=1e-9)
    np.testing.assert_allclose(win.err, full.err[:, 128:384], atol=1e-9)
    np.testing.assert_array_equal(win.dq, full.dq[:, 128:384])


def test_bad_inputs_raise():
    """Unknown steps, non-channel widths and a single resultant are refused."""
    cube = u16(ramps(sky(16, 512), nres=4))
    with pytest.raises(ValueError, match="unknown steps"):
        rate_image(cube, steps=("refpix", "flat"))
    with pytest.raises(ValueError, match="full width"):
        rate_image(cube[:, :, :500])
    with pytest.raises(ValueError, match="resultants"):
        rate_image(cube[:1])
    assert ramp.STEPS == ("refpix", "rows", "channels", "jumps")
