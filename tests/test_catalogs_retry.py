import pytest
import requests

from roman_slitless import catalogs, mast


class _Resp:
    def __init__(self, code, text="a,b\n1,2\n"):
        self.status_code, self.text = code, text

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(str(self.status_code))


def test_tap_retries_timeouts_and_5xx(monkeypatch):
    seq = [requests.ConnectTimeout("x"), _Resp(503), _Resp(200)]
    calls = []

    def fake_get(*a, **k):
        calls.append(1)
        v = seq.pop(0)
        if isinstance(v, Exception):
            raise v
        return v

    monkeypatch.setattr(catalogs.requests, "get", fake_get)
    monkeypatch.setattr(catalogs.time, "sleep", lambda s: None)
    df = catalogs._tap_csv("u", "q")
    assert len(calls) == 3 and list(df.columns) == ["a", "b"]


def test_tap_gives_up_and_does_not_retry_4xx(monkeypatch):
    monkeypatch.setattr(catalogs.time, "sleep", lambda s: None)
    monkeypatch.setattr(catalogs.requests, "get", lambda *a, **k: (_ for _ in ()).throw(requests.ConnectionError("x")))
    with pytest.raises(requests.ConnectionError):
        catalogs._tap_csv("u", "q", tries=2)
    calls = []
    monkeypatch.setattr(catalogs.requests, "get", lambda *a, **k: calls.append(1) or _Resp(400))
    with pytest.raises(requests.HTTPError):
        catalogs._tap_csv("u", "q")
    assert len(calls) == 1


def test_the_mast_search_is_repeated_after_a_5xx_or_a_dropped_answer(monkeypatch):
    def http(code):
        r = requests.Response()
        r.status_code = code
        return r

    calls = []
    seq = [http(504), requests.exceptions.ChunkedEncodingError("ended prematurely"), http(400), http(200)]

    def post(*a, **k):
        calls.append(1)
        v = seq.pop(0)
        if isinstance(v, Exception):
            raise v
        return v

    monkeypatch.setattr(mast.requests, "post", post)
    monkeypatch.setattr(mast.time, "sleep", lambda s: None)
    with pytest.raises(requests.HTTPError, match="400"):
        mast.tap("q")
    assert len(calls) == 3


def test_the_filters_are_picked_after_the_search(monkeypatch):
    import pandas as pd

    square = "POLYGON ICRS 9.9 19.9 10.1 19.9 10.1 20.1 9.9 20.1"
    away = "POLYGON ICRS 10.1 19.9 10.3 19.9 10.3 20.1 10.1 20.1"
    asked = []
    rows = pd.DataFrame(dict(obs_id=[f"r0104301001001006001_000{k}_wfi03_x" for k in range(4)],
                             filters=["F129", "F158", "F129", "F129"], t_min=[3.0, 2.0, 1.0, 0.0],
                             t_exptime=100.0, s_region=[square, square, square, away]))
    monkeypatch.setattr(mast, "tap", lambda q: asked.append(q) or rows)
    assert list(mast.find_exposures(10.0, 20.0, elements=("F129",)).t_min) == [1.0, 3.0]
    assert list(mast.find_exposures(10.0, 20.0, elements=("F129", "F158")).t_min) == [1.0, 2.0, 3.0]
    assert mast.find_exposures(10.0, 20.0, elements=("F062",)).empty
    assert not any("F129" in q for q in asked)
