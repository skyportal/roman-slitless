"""Direct tests for the Rust PyO3 core extension (roman_slitless._core)."""

import numpy as np
import pytest

from roman_slitless import _core
from roman_slitless.field import extract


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
