import pytest
import requests

import roman_slitless.catalogs as cat

CSV = "source_id,ra,dec,phot_g_mean_mag,bp_rp\n1,10.0,20.0,15.2,0.8\n2,10.1,20.1,17.9,1.1\n"
MAINTENANCE = "<!doctype html>\n<html><head><title>Gaia ESA Archive - Temporarily unavailable</title></head></html>"
TAP_ERROR = ('<?xml version="1.0"?>\n<VOTABLE><RESOURCE type="results">'
             '<INFO name="QUERY_STATUS" value="ERROR">Column nosuchcol not found</INFO></RESOURCE></VOTABLE>')


class Reply:
    def __init__(self, text, status=200, ctype="text/csv"):
        self.text, self.status_code, self.headers = text, status, {"content-type": ctype}

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code} error")


def serve(monkeypatch, answers):
    """Answer requests.get by host; an exception instance is raised instead. Returns the hosts asked."""
    asked = []

    def get(url, params=None, timeout=None):
        host = url.split("/")[2]
        asked.append((host, params["QUERY"]))
        a = answers[host]
        if isinstance(a, Exception):
            raise a
        return a

    monkeypatch.setattr(cat.requests, "get", get)
    return asked


ESA, IRSA = "gea.esac.esa.int", "irsa.ipac.caltech.edu"


def test_gaia_reads_esa_when_it_answers(monkeypatch):
    asked = serve(monkeypatch, {ESA: Reply(CSV)})
    g = cat.gaia(10.0, 20.0, 0.25)
    assert [h for h, _ in asked] == [ESA]
    assert list(g.columns) == ["id", "ra", "dec", "mag", "bp_rp"] and len(g) == 2


@pytest.mark.parametrize("esa", [Reply(MAINTENANCE, ctype="text/html; charset=UTF-8"),
                                 Reply("", status=503), requests.ConnectTimeout("timed out")])
def test_gaia_falls_back_to_irsa(monkeypatch, esa):
    asked = serve(monkeypatch, {ESA: esa, IRSA: Reply(CSV)})
    g = cat.gaia(10.0, 20.0, 0.25)
    assert [h for h, _ in asked] == [ESA, IRSA]
    assert "FROM gaia_dr3_source" in asked[1][1] and "CIRCLE('ICRS', 10.0, 20.0, 0.25)" in asked[1][1]
    assert list(g.columns) == ["id", "ra", "dec", "mag", "bp_rp"] and g.mag.tolist() == [15.2, 17.9]


def test_gaia_names_every_failure_when_no_service_answers(monkeypatch):
    serve(monkeypatch, {ESA: Reply(MAINTENANCE, ctype="text/html"), IRSA: Reply(TAP_ERROR, ctype="text/xml")})
    with pytest.raises(cat.CatalogError, match="Temporarily unavailable.*Column nosuchcol not found"):
        cat.gaia(10.0, 20.0)


def test_tap_error_document_is_not_parsed_as_a_table(monkeypatch):
    serve(monkeypatch, {IRSA: Reply(TAP_ERROR, ctype="text/xml")})
    with pytest.raises(cat.CatalogError, match="irsa.ipac.caltech.edu returned no table: Column nosuchcol not found"):
        cat.tmass(10.0, 20.0)


@pytest.mark.network
def test_irsa_gaia_matches_the_esa_columns():
    url, query = cat.GAIA_SERVICES[1]
    g = cat._tap_csv(url, query.format(ra=243.8978, dec=57.7320, radius=0.05, gmax=20))
    assert {"source_id", "ra", "dec", "phot_g_mean_mag", "bp_rp"} <= set(g.columns) and len(g) > 10
