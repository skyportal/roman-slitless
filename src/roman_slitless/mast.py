"""MAST access for Roman flight products: CAOM queries, signed URLs and ranged reads.

retrieve_product answers with a redirect to a pre-signed S3 URL. The URL works for anyone who
holds it, so it is never printed or logged. S3 honours Range on GET, which is what lets us read
a few rows of a 200 MB file.
"""

from __future__ import annotations

import io
import logging
import threading
import time

import numpy as np
import pandas as pd
import requests

TAP = "https://mast.stsci.edu/vo-tap/api/v0.1/caom/sync"
RETRIEVE = "https://mast.stsci.edu/search/roman/api/v0.1/retrieve_product"
SLITLESS = ("PRISM", "GRISM")

log = logging.getLogger(__name__)

_local = threading.local()


def _session() -> requests.Session:
    if not hasattr(_local, "session"):
        _local.session = requests.Session()
    return _local.session


def tap(query: str, maxrec: int = 500000, tries: int = 5, wait: float = 10.0) -> pd.DataFrame:
    """Run ADQL on MAST's CAOM TAP service, again after a dropped connection or a 5xx answer."""
    from astropy.io.votable import parse_single_table

    # Without MAXREC the service truncates and reports QUERY_STATUS=OVERFLOW.
    data = {"LANG": "ADQL", "MAXREC": str(maxrec), "QUERY": query}
    for k in range(tries):
        try:
            r = requests.post(TAP, data=data, timeout=600)
            r.raise_for_status()
            break
        except requests.RequestException as ex:
            status = getattr(ex.response, "status_code", None)
            if k == tries - 1 or (status is not None and status < 500):
                raise
            log.warning("MAST search: %s; retrying in %.0f s", ex, wait * 2**k)
            time.sleep(wait * 2**k)
    df = parse_single_table(io.BytesIO(r.content)).to_table().to_pandas()
    for c in df.columns:
        if df[c].dtype == object:
            df[c] = df[c].astype(str)
    return df


def parse_polygon(s_region: str) -> np.ndarray:
    """Vertices (deg) of a CAOM 'POLYGON [ICRS] ra dec ...' region."""
    vals = [float(v) for v in s_region.replace("POLYGON", "").replace("ICRS", "").split()]
    return np.array(vals).reshape(-1, 2)


def contains(vertices: np.ndarray, ra: float, dec: float) -> bool:
    """Point-in-polygon test in the tangent plane at (ra, dec)."""
    d = np.radians(dec)
    x = ((vertices[:, 0] - ra + 180) % 360 - 180) * np.cos(d)
    y = vertices[:, 1] - dec
    inside = False
    for i in range(len(x)):
        j = i - 1
        if (y[i] > 0) != (y[j] > 0) and 0 < x[i] + (0 - y[i]) * (x[j] - x[i]) / (y[j] - y[i]):
            inside = not inside
    return inside


def find_exposures(ra: float, dec: float, elements=SLITLESS, calib_level: int | None = 2,
                   radius_deg: float = 0.12) -> pd.DataFrame:
    """Roman exposures whose detector footprint contains (ra, dec), oldest first.

    A detector's corners are 0.09 deg from its centre, so radius_deg misses none.
    """
    cosd = max(np.cos(np.radians(dec)), 1e-3)
    q = (
        "SELECT obs_id, filters, calib_level, dataproduct_type, t_min, t_max, t_exptime, s_ra, s_dec, s_region "
        "FROM dbo.ObsPointing WHERE obs_collection = 'ROMAN' "
        f"AND s_dec BETWEEN {dec - radius_deg} AND {dec + radius_deg} "
        f"AND s_ra BETWEEN {ra - radius_deg / cosd} AND {ra + radius_deg / cosd}"
    )
    if calib_level is not None:
        q += f" AND calib_level = {int(calib_level)}"
    # Naming filters in the query can run it into the service's time limit.
    df = tap(q)
    if len(df):
        df = df[df.filters.isin(list(elements))]
    if df.empty:
        return df
    keep = [contains(parse_polygon(s), ra, dec) for s in df.s_region]
    df = df[keep].sort_values("t_min").reset_index(drop=True)
    df["t_mid"] = df.t_min + df.t_exptime / 2 / 86400
    df["program"] = df.obs_id.str[1:6]
    df["detector"] = df.obs_id.str.extract(r"_(wfi\d\d)_", expand=False).str.upper()
    return df


def signed_url(filename: str, tries: int = 4) -> str:
    """Pre-signed S3 URL for a MAST Roman product (e.g. '<obs_id>_cal.asdf'). Keep it out of logs."""
    for k in range(tries):
        try:
            r = _session().get(RETRIEVE, params={"product_name": filename}, allow_redirects=False, timeout=120)
            if r.status_code in (301, 302, 303, 307, 308) and "Location" in r.headers:
                return r.headers["Location"]
        except requests.RequestException:
            pass
        time.sleep(2 * (k + 1))
    raise OSError(f"no signed URL for {filename}")


class RangeFile(io.RawIOBase):
    """Seekable, read-only, thread-safe file over a MAST product, fetched with ranged GETs.

    The last 64 KiB (where the ASDF block index lives) are fetched once and kept. An expired
    signed URL is renewed on a 400/403.
    """

    def __init__(self, filename: str, tries: int = 6, url: str | None = None):
        self.filename, self.tries = filename, tries
        self.url = url or signed_url(filename)
        self.pos, self.nbytes = 0, 0
        self._lock = threading.Lock()
        r = self._get("bytes=-65536")
        self.size = int(r.headers["Content-Range"].rsplit("/", 1)[1])
        self.tail, self.tail_start = r.content, self.size - len(r.content)

    def _get(self, rng: str) -> requests.Response:
        for k in range(self.tries):
            try:
                r = _session().get(self.url, headers={"Range": rng}, timeout=180)
                if r.status_code == 206:
                    with self._lock:
                        self.nbytes += len(r.content)
                    return r
                if r.status_code in (400, 403):
                    with self._lock:
                        self.url = signed_url(self.filename)
            except requests.RequestException:
                pass
            time.sleep(2 * (k + 1))
        raise OSError(f"ranged read of {self.filename} failed ({rng})")

    def pread(self, offset: int, n: int) -> bytes:
        """n bytes at offset, without moving the file position."""
        if offset >= self.tail_start:
            return self.tail[offset - self.tail_start:offset - self.tail_start + n]
        return self._get(f"bytes={offset}-{offset + n - 1}").content

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = {0: off, 1: self.pos + off, 2: self.size + off}[whence]
        return self.pos

    def read(self, n=-1):
        end = self.size if n is None or n < 0 else min(self.size, self.pos + n)
        if end <= self.pos:
            return b""
        data = self.pread(self.pos, end - self.pos)
        self.pos += len(data)
        return data

    def readinto(self, b):
        data = self.read(len(b))
        b[:len(data)] = data
        return len(data)
