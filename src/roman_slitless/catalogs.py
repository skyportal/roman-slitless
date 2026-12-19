"""Reference stars and host imaging around a target: Gaia DR3, 2MASS and Legacy Surveys DR9."""

from __future__ import annotations

import io
import logging
import re
import time

import numpy as np
import pandas as pd
import requests

GAIA_TAP = "https://gea.esac.esa.int/tap-server/tap/sync"
IRSA_TAP = "https://irsa.ipac.caltech.edu/TAP/sync"
LS_CUTOUT = "https://www.legacysurvey.org/viewer/fits-cutout"

log = logging.getLogger(__name__)


class CatalogError(RuntimeError):
    """A catalogue service answered, but not with a table."""


def _tap_csv(url: str, query: str, timeout: float = 300, tries: int = 4, wait: float = 30.0) -> pd.DataFrame:
    """Run an ADQL query. Connection failures, timeouts and 429/5xx answers are retried with growing waits
    (30, 90, 270 s by default): IRSA refuses or drops connections when many jobs query it at once."""
    for i in range(tries):
        try:
            r = requests.get(url, params=dict(REQUEST="doQuery", LANG="ADQL", FORMAT="csv", QUERY=query),
                             timeout=(min(60, timeout), timeout))
            if r.status_code == 429 or r.status_code >= 500:
                r.raise_for_status()
            break
        except (requests.ConnectionError, requests.Timeout, requests.HTTPError) as ex:
            if i == tries - 1:
                raise
            log.warning("%s: %s; retrying in %.0f s", url, ex, wait * 3**i)
            time.sleep(wait * 3**i)
    r.raise_for_status()
    # Maintenance pages (HTML) and TAP errors (VOTable) both come back with status 200.
    if r.text.lstrip()[:1] == "<":
        m = (re.search(r'QUERY_STATUS"\s+value="ERROR"[^>]*>([^<]*)', r.text)
             or re.search(r"<title>([^<]*)", r.text, re.I))
        why = " ".join(m.group(1).split()) if m else r.headers.get("content-type", "markup")
        raise CatalogError(f"{url.split('/')[2]} returned no table: {why}")
    return pd.read_csv(io.StringIO(r.text))


# ESA's archive first, then IRSA's copy of the same DR3 table.
_GAIA_COLS = "SELECT source_id, ra, dec, phot_g_mean_mag, bp_rp FROM "
_CIRCLE = "CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra}, {dec}, {radius}))"
GAIA_SERVICES = (
    (GAIA_TAP, _GAIA_COLS + f"gaiadr3.gaia_source WHERE 1={_CIRCLE} AND phot_g_mean_mag < {{gmax}}"),
    (IRSA_TAP, _GAIA_COLS + f"gaia_dr3_source WHERE {_CIRCLE} = 1 AND phot_g_mean_mag < {{gmax}}"),
)


def gaia(ra: float, dec: float, radius_deg: float = 0.2, gmax: float = 20.0) -> pd.DataFrame:
    """Gaia DR3 sources with columns id, ra, dec, mag (G), bp_rp, from the first service that answers."""
    errors = []
    for k, (url, query) in enumerate(GAIA_SERVICES):
        try:
            # retry only the last service: the others have a fallback
            g = _tap_csv(url, query.format(ra=ra, dec=dec, radius=radius_deg, gmax=gmax), timeout=120,
                         tries=4 if k == len(GAIA_SERVICES) - 1 else 1)
        except (requests.RequestException, CatalogError) as ex:
            log.warning("Gaia query failed (%s); trying the next service", ex)
            errors.append(str(ex))
            continue
        return g.rename(columns={"source_id": "id", "phot_g_mean_mag": "mag"})
    raise CatalogError("no Gaia service answered: " + "; ".join(errors))


def tmass(ra: float, dec: float, radius_deg: float = 0.2) -> pd.DataFrame:
    """2MASS point sources with columns ra, dec, j_m, h_m (Vega), errors and ph_qual."""
    q = ("SELECT ra, dec, j_m, j_msigcom, h_m, h_msigcom, ph_qual FROM fp_psc "
         f"WHERE CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra}, {dec}, {radius_deg})) = 1")
    return _tap_csv(IRSA_TAP, q)


def legacy_image(ra: float, dec: float, band: str = "z", size: int = 161, pixscale: float = 0.262):
    """Legacy Surveys DR9 cutout in nanomaggies per pixel, and its WCS."""
    from astropy.io import fits
    from astropy.wcs import WCS

    r = requests.get(LS_CUTOUT, params=dict(ra=ra, dec=dec, layer="ls-dr9", pixscale=pixscale, bands=band, size=size),
                     timeout=180)
    r.raise_for_status()
    with fits.open(io.BytesIO(r.content)) as h:
        img = np.asarray(h[0].data, float)
        w = WCS(h[0].header).celestial
    return (img[0] if img.ndim == 3 else img), w
