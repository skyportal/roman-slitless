import pytest
import requests

from roman_slitless import catalogs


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
