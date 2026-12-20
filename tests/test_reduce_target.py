import dataclasses
import logging

import numpy as np
import pandas as pd
import pytest

import roman_slitless.extract as ex
import roman_slitless.pipeline as pl
from roman_slitless.calib import RowSolution

from .synth import flat_absflux, prism_frame


@pytest.fixture
def flat(monkeypatch):
    tab = flat_absflux()
    monkeypatch.setattr(pl, "load_absflux", lambda *a, **k: tab)
    monkeypatch.setattr(ex, "load_absflux", lambda *a, **k: tab)


def blank(cut, obs_id):
    return dataclasses.replace(cut, sci=np.full_like(cut.sci, np.nan), meta={**cut.meta, "OBS_ID": obs_id})


def as_in_a_notebook(monkeypatch):
    """Logging as a fresh notebook has it: no handlers anywhere (pytest adds its own as each test starts)."""
    monkeypatch.setattr(logging.getLogger(), "handlers", [])


def test_reduce_target_reports_each_frame(flat, monkeypatch, capsys):
    """Progress is on by default, on stderr: one line per extracted frame, the reason for a failed one."""
    as_in_a_notebook(monkeypatch)
    cut, stars = prism_frame(sn_amp=1.0)
    res = pl.reduce_target(0.0, 0.0, elements=["PRISM"], cutouts=[cut, blank(cut, "empty")], stars=stars,
                           tmass=pd.DataFrame(), host=None, gdps=False)
    err = capsys.readouterr().err
    assert len(res.frames) == 1 and "empty" in res.failed
    assert f"{cut.meta['OBS_ID']}: extracted" in err and "wavelengths from edges" in err
    assert "empty: not extracted" in err and "PRISM: 1 frames combined" in err
    lg = logging.getLogger("roman_slitless")
    assert lg.level == logging.NOTSET and not lg.handlers


def test_reduce_target_is_quiet_when_asked(flat, monkeypatch, capsys):
    as_in_a_notebook(monkeypatch)
    cut, stars = prism_frame(sn_amp=1.0)
    pl.reduce_target(0.0, 0.0, elements=["PRISM"], cutouts=[cut], stars=stars, tmass=pd.DataFrame(),
                     host=None, gdps=False, verbose=False)
    assert "extracted" not in capsys.readouterr().err


@pytest.mark.parametrize("solution, message", [
    (RowSolution("PRISM", "WFI04", np.nan, 3.5, np.nan), "no finite wavelengths"),
    (None, "no wavelength solution"),
])
def test_frame_without_wavelengths_fails_with_a_reason(flat, monkeypatch, solution, message):
    """A frame whose row solution gives no wavelengths is refused, so it lands in `failed` instead of
    returning all-NaN spectra."""
    monkeypatch.setattr(pl, "solve_rows", lambda *a, **k: (solution, "geometry"))
    cut, stars = prism_frame(sn_amp=1.0)
    with pytest.raises(ValueError, match=message):
        pl.reduce_frame(cut, stars, gdps=False)
