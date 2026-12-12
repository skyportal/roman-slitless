import numpy as np
import pandas as pd
import pytest

from roman_slitless.skyportal import UNITS, spectrum_payload
from roman_slitless.spectrum import FrameSpectrum, bin_rows, bin_wavelength, combine


def _rows(f=2e-20, e=1e-21, n=40, offset=0.0):
    wl = np.linspace(1000, 1400, n) + offset
    return pd.DataFrame(dict(wavelength_nm=wl, flam=np.full(n, f), flam_err=np.full(n, e)))


def test_bin_rows_is_inverse_variance_mean():
    b = bin_rows(_rows(), 4)
    assert len(b) == 10
    assert np.allclose(b.flam, 2e-20) and np.allclose(b.flam_err, 0.5e-21)


def test_combine_two_exposures_halves_the_variance():
    fr = [FrameSpectrum(_rows(), dict(obs_id="a")), FrameSpectrum(_rows(offset=1.0), dict(obs_id="b"))]
    c = combine(fr, np.arange(1000, 1401, 50))
    single = bin_wavelength(_rows(), np.arange(1000, 1401, 50))
    assert (c.nframes == 2).all()
    assert np.allclose(c.flam, 2e-20)
    assert np.all(c.flam_err < single.flam_err)


def test_payload_units_and_conversion():
    b = bin_rows(_rows(), 4)
    fr = [FrameSpectrum(_rows(), dict(obs_id="a", element="PRISM", mjd_mid=61300.5, detector="WFI04"))]
    p = spectrum_payload("2026abc", b, fr, instrument_id=1201, group_ids=[2112])
    assert p["units"] == UNITS
    assert p["wavelengths"][0] == pytest.approx(b.wavelength_nm.iloc[0] * 10, abs=1e-3)
    assert p["fluxes"][0] == pytest.approx(2e-18)  # W m^-2 nm^-1 -> erg s^-1 cm^-2 A^-1
    assert p["observed_at"] == "2026-09-17T12:00:00.000"
    assert p["altdata"]["exposures"][0]["obs_id"] == "a"


def test_payload_is_strict_json():
    import json

    b = bin_rows(_rows(), 4)
    fr = [FrameSpectrum(_rows(), dict(obs_id="a", element="GRISM", mjd_mid=61300.5,
                                      tie=dict(dJ=0.6, eJ=float("nan"))))]
    json.dumps(spectrum_payload("x", b, fr, 1), allow_nan=False)
