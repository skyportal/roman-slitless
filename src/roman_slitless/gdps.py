"""Grism and prism traces predicted from the exposure pointing with the SSC optical models.

The L2 grism WCS can be hundreds of pixels off, while the GDPS model placed from the pointing
keywords lands within a few pixels (program 1014 stars: first-order red end to 2 px in y and
0.6 px in x). `trace_prior` turns that prediction into the quantities the star planes fit (x
offset, tilt and edge rows relative to each source's WCS position), so they seed a narrow search.

The pointing and model evaluation follow github.com/RomanSpaceTelescope/GDPS_optical_model
(V. Mehta, SSC/IPAC; N. Padmanabhan, Yale; MIT licence, see data/GDPS_LICENSE.md), whose
configuration file and in-flight grism sensitivity (GRW+70 5824) ship in data/. GDPS detector
pixels are 1-based (crpix 2044.5); L2 pixels here are 0-based.

GDPS has no prism model. The prism uses SSC's ground (TVAC) model from CRDS, with the in-flight
grism model's chip distortion and an in-flight trace offset (`TRACE_OFFSET`).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

import numpy as np
from numpy.polynomial.polynomial import polyval2d

from .calib import ELEMENTS, OPTMODEL, RowSolution, edge_indices, load_absflux, reference

DATA = Path(__file__).parent / "data"
# The prism model is SSC's ground (TVAC) one, fetched from CRDS: the same coefficients as
# roman_disperser's Roman_prism_OpticalModel_v0.8.yaml.
GDPS_OPTMODEL = {"GRISM": "roman_wfi_grism_optmodel_20261214.yaml", "PRISM": OPTMODEL["PRISM"]}
GDPS_ABSFLUX = {"GRISM": "roman_wfi_grism_absflux_20261214.asdf"}

# Detector-pixel shift of whole first-order traces, x and y: coefficients of 1, xf, yf, xf^2,
# xf yf, yf^2 in field position (deg). Prism: isolated Gaia stars on 26 cal 1.2 frames of
# programs 1089 (WFI_CEN) and 1042 (WFI14_FULL), all 18 detectors, minus the ground model with
# in-flight chip distortion; per-frame residuals 1.3 px in x and 0.8 rows.
TRACE_OFFSET = {"PRISM": ((-38.05, 22.385, 5.984, 13.292, -17.632, 5.204),
                          (53.628, 11.833, -37.49, 25.98, -8.957, 45.578))}

# Elements whose wavelengths come from the model's rows. Ground prism traces run 0.3-2.4 rows
# shorter edge to edge than the stars' (about 1%), so the prism keeps edge-based wavelengths.
MODEL_WAVELENGTHS = ("GRISM",)

# um; a grism zeroth order is a compact spot at this end of the model's 35-row streak (14 frames of 1088 and 1033).
ZEROTH_UM = 1.9177

# SIAF WFI_CEN, in-flight 2026-10-13: V2Ref, V3Ref ["], V3IdlYAngle [deg].
WFI_CEN = dict(v2_ref=1686.548, v3_ref=-1014.664, v3_idl_y_angle=-60.14113)


def _unit(lon_deg, lat_deg):
    lon, lat = np.deg2rad(lon_deg), np.deg2rad(lat_deg)
    return np.array([np.cos(lon) * np.cos(lat), np.sin(lon) * np.cos(lat), np.sin(lat)])


def _lonlat(u):
    u = np.asarray(u, float) / np.linalg.norm(u)
    return np.degrees(np.arctan2(u[1], u[0])) % 360.0, np.degrees(np.arcsin(u[2]))


def _north_east(u):
    ra, dec = np.deg2rad(_lonlat(u))
    return (np.array([-np.sin(dec) * np.cos(ra), -np.sin(dec) * np.sin(ra), np.cos(dec)]),
            np.array([-np.sin(ra), np.cos(ra), 0.0]))


def wfi_cen_pointing(ra_v1: float, dec_v1: float, pa_v3: float, k: float) -> tuple[float, float, float]:
    """Sky position of WFI_CEN and the PA of its +Y_idl axis (deg), from the V1 keywords and VA scale k."""
    v1 = _unit(ra_v1, dec_v1)
    n, e = _north_east(v1)
    pa = np.deg2rad(pa_v3)
    v3 = np.cos(pa) * n + np.sin(pa) * e
    att = np.column_stack([v1, np.cross(v3, v1), v3])
    a, b = WFI_CEN["v2_ref"] / 3600.0, WFI_CEN["v3_ref"] / 3600.0
    body = _unit(a, b)
    body = np.array([1.0, k * body[1] / body[0], k * body[2] / body[0]])
    p0 = att @ (body / np.linalg.norm(body))
    a, b, th = np.deg2rad(a), np.deg2rad(b), np.deg2rad(WFI_CEN["v3_idl_y_angle"])
    du2 = np.array([-np.sin(a) * np.cos(b), np.cos(a) * np.cos(b), 0.0])
    du3 = np.array([-np.cos(a) * np.sin(b), -np.sin(a) * np.sin(b), np.cos(b)])
    t = att @ (np.sin(th) * du2 + np.cos(th) * du3)
    t = t - (t @ p0) * p0
    n, e = _north_east(p0)
    ra, dec = _lonlat(p0)
    return float(ra), float(dec), float(np.degrees(np.arctan2(t @ e, t @ n)) % 360.0)


def _field_axes(ra0: float, dec0: float, pa0: float):
    p0 = _unit(ra0, dec0)
    n, e = _north_east(p0)
    pa = np.deg2rad(pa0)
    ty = np.cos(pa) * n + np.sin(pa) * e
    ty = ty - (ty @ p0) * p0
    ty /= np.linalg.norm(ty)
    return p0, np.cross(ty, p0), ty


def sky_to_field(ra, dec, ra0: float, dec0: float, pa0: float, k: float):
    """Field-frame (FPA) position in deg: gnomonic about WFI_CEN, +y along +Y_idl, times 1/k."""
    u = _unit(np.asarray(ra, float), np.asarray(dec, float)).reshape(3, -1)
    p0, tx, ty = _field_axes(ra0, dec0, pa0)
    w = p0 @ u
    return np.degrees((tx @ u) / w) / k, np.degrees((ty @ u) / w) / k


def field_to_sky(xf, yf, ra0: float, dec0: float, pa0: float, k: float):
    """RA, Dec (deg) of field-frame positions: the inverse of `sky_to_field`."""
    p0, tx, ty = _field_axes(ra0, dec0, pa0)
    a, b = np.deg2rad(np.atleast_1d(xf) * k), np.deg2rad(np.atleast_1d(yf) * k)
    u = p0[:, None] + tx[:, None] * a + ty[:, None] * b
    return np.degrees(np.arctan2(u[1], u[0])) % 360.0, np.degrees(np.arcsin(u[2] / np.linalg.norm(u, axis=0)))


@dataclass(frozen=True)
class Pointing:
    """WFI_CEN sky position and +Y_idl PA (deg), and the velocity-aberration scale for field angles.

    `absolute`: the model's rows can be trusted as they are. Cal 1.0.x pointings put traces 15-20
    rows off along the dispersion (2026wpy WFI04, 2026zjg WFI17); cal 1.2 ones land within a row
    (program 1042 emission lines against DESI).
    """

    ra: float
    dec: float
    pa: float
    k: float
    absolute: bool = True

    @classmethod
    def from_meta(cls, meta: dict) -> Pointing:
        """From the L2 pointing keywords `l2._meta` puts in a cutout's meta.

        Exposures whose target aperture is not WFI_CEN (BORESIGHT, calibration programs) are placed
        from the V1 keywords. Cal 1.0.x V1 keywords already carry a rigid de-aberration, so k is 1.
        """
        missing = [key for key in ("RA_V1", "DEC_V1", "PA_V3") if meta.get(key) is None]
        if missing:
            raise ValueError(f"no pointing keywords ({', '.join(missing)}) to place the GDPS model")
        k = float(meta.get("VA_SCALE") or 1.0)
        absolute = _version(meta.get("CAL_VER")) >= (1, 2)
        if not absolute:
            k = 1.0
        if str(meta.get("APERTURE", "")).upper() == "WFI_CEN" and meta.get("APER_RA") is not None:
            return cls(float(meta["APER_RA"]), float(meta["APER_DEC"]), float(meta["PA_APER"]) % 360.0, k, absolute)
        return cls(*wfi_cen_pointing(float(meta["RA_V1"]), float(meta["DEC_V1"]), float(meta["PA_V3"]), k), k,
                   absolute)


def _version(v) -> tuple[int, ...]:
    try:
        return tuple(int(p) for p in str(v).split(".")[:2])
    except ValueError:
        return (0,)


class OpticalModel:
    """GDPS optical model: FPA (deg from WFI_CEN) -> MPA (mm) -> detector pixels (1-based, with chip distortion)."""

    def __init__(self, path: str | Path):
        import yaml

        with open(path) as fh:
            m = yaml.safe_load(fh)["roman"]
        dm, om = m["detector_model"], m["optical_model"]
        self.crpix = (float(dm["crpix1"]), float(dm["crpix2"]))
        self.naxis = (float(dm["naxis1"]), float(dm["naxis2"]))
        self.plate_scale, self.pixel_scale = float(dm["plate_scale"]), float(dm["pixel_scale"])
        self.centres = {int(s): tuple(map(float, c)) for s, c in dm["xy_centers"].items()}
        self.distortion = {int(s): {k: np.array(v, float) for k, v in c.items()}
                           for s, c in (dm.get("chip_distortion") or {}).items()}
        self.wl_reference, self.wl_transform = float(om["wl_reference"]), str(om["wl_transform"]).lower()
        self.orders = {
            o: {k: np.array(v, float) for k, v in c.items()}
            for o, c in om["orders"].items() if np.ndim(c.get("xmap_ij_coeff", [])) == 2
        }
        self.offset = None  # TRACE_OFFSET coefficients, applied to order 1

    def _chip(self, x, y, sca: int, key: str):
        c = self.distortion.get(sca)
        if c is None:  # ground models have no chip distortion
            return np.asarray(x, float), np.asarray(y, float)
        u, v = (x - self.crpix[0]) / self.naxis[0], (y - self.crpix[1]) / self.naxis[1]
        ok = (x > -1000) & (x < self.naxis[0] + 1000) & (y > -1000) & (y < self.naxis[1] + 1000)
        xo = np.where(ok, polyval2d(u, v, c[f"xdist{key}_ij_coeff"]) * self.naxis[0] + self.crpix[0], np.nan)
        yo = np.where(ok, polyval2d(u, v, c[f"ydist{key}_ij_coeff"]) * self.naxis[1] + self.crpix[1], np.nan)
        return xo, yo

    def fpa_to_sca(self, xf, yf, sca: int):
        xc, yc = self.centres[sca]
        dx = xf * 3600 / self.pixel_scale - xc * self.plate_scale
        dy = yf * 3600 / self.pixel_scale - yc * self.plate_scale
        return self._chip(self.crpix[0] - dx, self.crpix[1] + dy, sca, "")

    def sca_to_fpa(self, xs, ys, sca: int):
        xs, ys = self._chip(xs, ys, sca, "_inv")
        xc, yc = self.centres[sca]
        return ((xc * self.plate_scale - (xs - self.crpix[0])) * self.pixel_scale / 3600,
                (yc * self.plate_scale + (ys - self.crpix[1])) * self.pixel_scale / 3600)

    def mpa_to_sca(self, xm, ym, sca: int):
        xc, yc = self.centres[sca]
        return self._chip(self.crpix[0] - (xm - xc) * self.plate_scale, self.crpix[1] + (ym - yc) * self.plate_scale,
                          sca, "")

    def trace(self, xf, yf, sca: int, wl_um, order: str = "1"):
        """Detector (x, y), 1-based, of sources at FPA (xf, yf) at wavelengths wl_um: arrays (n_source, n_wl)."""
        xf0, yf0 = np.atleast_1d(np.asarray(xf, float)), np.atleast_1d(np.asarray(yf, float))
        # The source goes to the detector and back, as in GDPS, so it is placed with the inverse distortion.
        xf, yf = self.sca_to_fpa(*self.fpa_to_sca(xf0, yf0, sca), sca)
        x, y = self._disperse(xf, yf, sca, wl_um, order)
        if self.offset is not None and order == "1":
            t = np.column_stack([np.ones_like(xf0), xf0, yf0, xf0 ** 2, xf0 * yf0, yf0 ** 2])
            x, y = x + (t @ np.asarray(self.offset[0]))[:, None], y + (t @ np.asarray(self.offset[1]))[:, None]
        return x, y

    def _disperse(self, xf, yf, sca: int, wl_um, order: str):
        c = self.orders[order]
        xm, ym = polyval2d(xf, yf, c["xmap_ij_coeff"]), polyval2d(xf, yf, c["ymap_ij_coeff"])
        crv = polyval2d(xf, yf, np.moveaxis(c["crv_ijk_coeff"], 0, 2))
        ids = polyval2d(xf, yf, np.moveaxis(c["ids_ijk_coeff"], 0, 2))
        wl = np.atleast_1d(np.asarray(wl_um, float))
        a = wl - self.wl_reference if self.wl_transform == "linear" else np.log10(wl / self.wl_reference)
        dy = np.einsum("li,in->nl", a[:, None] ** np.arange(ids.shape[0]), ids)
        dx = np.einsum("nli,in->nl", dy[:, :, None] ** np.arange(crv.shape[0]), crv)
        return self.mpa_to_sca(xm[:, None] + dx, ym[:, None] + dy, sca)

    def zeroth_source(self, xs, ys, sca: int):
        """FPA position (deg) of the sources whose zeroth orders fall at detector pixels (xs, ys), 1-based.

        Newton's method on the forward map. It leaves out the source's own trip to the detector and back (about
        0.01 px), whose distortion stops 1000 px off the chip: a zeroth order lies about 1500 rows below its source.
        """
        xs, ys = np.atleast_1d(np.asarray(xs, float)), np.atleast_1d(np.asarray(ys, float))
        xf, yf = (np.full(xs.shape, float(v)) for v in self.sca_to_fpa(*self.crpix, sca))
        h = 1e-4  # deg

        def at(a, b):
            x, y = self._disperse(a, b, sca, ZEROTH_UM, "0")
            return x[:, 0], y[:, 0]

        for _ in range(12):
            x, y = at(xf, yf)
            (xa, ya), (xb, yb) = at(xf + h, yf), at(xf, yf + h)
            j11, j12, j21, j22 = (xa - x) / h, (xb - x) / h, (ya - y) / h, (yb - y) / h
            det = j11 * j22 - j12 * j21
            rx, ry = xs - x, ys - y
            xf, yf = xf + (j22 * rx - j12 * ry) / det, yf + (j11 * ry - j21 * rx) / det
        x, y = at(xf, yf)
        ok = np.hypot(x - xs, y - ys) < 1e-3
        return np.where(ok, xf, np.nan), np.where(ok, yf, np.nan)


@lru_cache(maxsize=2)
def optical_model(element: str = "GRISM") -> OpticalModel:
    name = GDPS_OPTMODEL.get(element.upper())
    if name is None:
        raise ValueError(f"the GDPS optical model has no {element} configuration")
    path = DATA / name
    m = OpticalModel(path if path.exists() else reference(name))
    if not m.distortion:
        # Chip distortion places the detectors, so the grism's in-flight one serves both elements.
        m.distortion = optical_model("GRISM").distortion
    m.offset = TRACE_OFFSET.get(element.upper())
    return m


@lru_cache(maxsize=40)
def absflux(detector: str, element: str = "GRISM"):
    """GDPS in-flight sensitivity: wavelength (nm) and DN/s per W m^-2 nm^-1 per table step, for one detector."""
    import asdf

    name = GDPS_ABSFLUX.get(element.upper())
    if name is None:
        raise ValueError(f"GDPS has no {element} sensitivity")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the file's G2DP tags have no installed converter; the raw tree suffices
        with asdf.open(DATA / name, lazy_load=False, memmap=False) as af:
            t = af.tree["roman"]["products"][detector.upper()]
            return np.asarray(t["wavelength"], float), np.asarray(t["sensitivity"], float)


def _table_wavelength(element: str, detector: str, index) -> np.ndarray:
    """Absflux-table wavelength (um) at fractional indices, extended linearly past the table ends."""
    tab = load_absflux(element, detector)
    i = np.asarray(index, float)
    w = np.interp(i, np.arange(tab.n), tab.wavelength)
    lo, hi = i < 0, i > tab.n - 1
    w = np.where(lo, tab.wavelength[0] + i * (tab.wavelength[1] - tab.wavelength[0]), w)
    w = np.where(hi, tab.wavelength[-1] + (i - tab.n + 1) * (tab.wavelength[-1] - tab.wavelength[-2]), w)
    return w / 1000.0


def _trace(ra, dec, pointing: Pointing, detector: str, element: str, index):
    """GDPS first-order (x, y), 0-based, of sources at (ra, dec) at absflux-table indices: (n_source, n_index)."""
    el = ELEMENTS[element.upper()]
    sca = int(detector.upper().removeprefix("WFI"))
    xf, yf = sky_to_field(ra, dec, pointing.ra, pointing.dec, pointing.pa, pointing.k)
    x, y = optical_model(el.name).trace(xf, yf, sca, _table_wavelength(el.name, detector, index))
    return x - 1.0, y - 1.0


def predict_sky(ra, dec, pointing: Pointing, detector: str, element: str = "GRISM") -> dict:
    """GDPS first-order trace of sources at (ra, dec), in 0-based detector pixels.

    Returns arrays per source: `x_blue`, `y_blue`, `x_red`, `y_red` at the absflux half-plateau
    indices (`calib.edge_indices`), and the line `x = x_mid + tilt * (y - y_mid)` fitted through
    the trace between them.
    """
    x, y = _trace(ra, dec, pointing, detector, element, np.linspace(*edge_indices(element, detector), 9))
    xm, ym = x.mean(1), y.mean(1)
    dy = y - ym[:, None]
    tilt = (dy * (x - xm[:, None])).sum(1) / (dy ** 2).sum(1)
    return dict(x_blue=x[:, 0], y_blue=y[:, 0], x_red=x[:, -1], y_red=y[:, -1], x_mid=xm, y_mid=ym, tilt=tilt)


def zeroth_order_sky(exposure, x, y):
    """RA, Dec (deg) of the source whose grism zeroth order falls at pixel (x, y) of an L2 exposure.

    exposure: an obs_id, whose header is read from MAST, or a Cutout. x, y: 0-based pixels of the whole detector
    (a cutout's own pixels plus its x0, y0), scalars or arrays. The exposure's pointing sets the accuracy, which
    was 0.5 to 2.5 arcsec on 14 frames of 1088 and 1033. The prism has no zeroth order.
    """
    if isinstance(exposure, str):
        from .l2 import l2_meta

        meta = l2_meta(exposure)
    else:
        meta = exposure.meta
    if str(meta["FILTER"]).upper() != "GRISM":
        raise ValueError(f"{meta.get('OBS_ID')} is a {meta['FILTER']} exposure; only the grism has a zeroth order")
    p = Pointing.from_meta(meta)
    sca = int(str(meta["DETECTOR"]).upper().removeprefix("WFI"))
    xf, yf = optical_model("GRISM").zeroth_source(np.asarray(x, float) + 1.0, np.asarray(y, float) + 1.0, sca)
    ra, dec = field_to_sky(xf, yf, p.ra, p.dec, p.pa, p.k)
    return (float(ra[0]), float(dec[0])) if np.ndim(x) == 0 else (ra, dec)


@dataclass
class TracePrior:
    """GDPS trace geometry as a function of WCS position in absolute detector pixels.

    `at(xabs, yabs)` gives `dx`, `tilt`, `blue` and `red` in the star planes' convention: trace x
    at the direct row minus the direct x, and edge rows minus the direct row, where the direct
    position is the WCS one. A WCS offset then cancels in measured minus predicted.
    """

    cutout_wcs: object
    x0: int
    y0: int
    pointing: Pointing
    detector: str
    element: str = "GRISM"

    def at(self, xabs, yabs) -> dict:
        xabs, yabs = np.atleast_1d(np.asarray(xabs, float)), np.atleast_1d(np.asarray(yabs, float))
        ra, dec = self.cutout_wcs.all_pix2world(xabs - self.x0, yabs - self.y0, 0)
        p = predict_sky(ra, dec, self.pointing, self.detector, self.element)
        dx = p["x_mid"] + p["tilt"] * (yabs - p["y_mid"]) - xabs
        return dict(dx=dx, tilt=p["tilt"], blue=p["y_blue"] - yabs, red=p["y_red"] - yabs)

    def rows(self, xabs: float, yabs: float, index) -> np.ndarray:
        """GDPS rows (absolute) of one source at WCS position (xabs, yabs), at absflux-table indices."""
        ra, dec = self.cutout_wcs.all_pix2world([xabs - self.x0], [yabs - self.y0], 0)
        return _trace(ra, dec, self.pointing, self.detector, self.element, index)[1][0]


def _extend(x, xp, fp):
    """np.interp, carried on as straight lines past both ends."""
    o = np.argsort(xp)
    xp, fp, x = np.asarray(xp, float)[o], np.asarray(fp, float)[o], np.asarray(x, float)
    lo, hi = (fp[1] - fp[0]) / (xp[1] - xp[0]), (fp[-1] - fp[-2]) / (xp[-1] - xp[-2])
    return np.where(x < xp[0], fp[0] + (x - xp[0]) * lo,
                    np.where(x > xp[-1], fp[-1] + (x - xp[-1]) * hi, np.interp(x, xp, fp)))


@dataclass
class TraceSolution(RowSolution):
    """Rows to absflux-table index along a GDPS trace, interpolated between knots.

    A straight line between the edges is off by up to 3 nm near detector corners.
    """

    knot_rows: np.ndarray
    knot_index: np.ndarray

    def index(self, rows):
        return _extend(rows, self.knot_rows, self.knot_index)

    def row_of_index(self, index):
        return _extend(index, self.knot_index, self.knot_rows)

    def rows_per_index(self, rows) -> np.ndarray:
        r, i = self.knot_rows, self.knot_index
        return _extend(rows, 0.5 * (r[1:] + r[:-1]), np.abs(np.diff(r) / np.diff(i)))

    def shifted(self, drow: float) -> TraceSolution:
        return replace(self, y_ref=self.y_ref + drow, knot_rows=self.knot_rows + drow)


# Absflux-table pixels between the knots of a GDPS wavelength solution.
KNOT_STEP = 20


def wavelength_solution(geom, xabs: float, yabs: float) -> tuple[TraceSolution, str, float]:
    """(solution, source, dy) mapping rows to absflux-table index along the GDPS trace of a source.

    geom: a `geometry.Geometry` with a `TracePrior`; (xabs, yabs) is the source's WCS position.
    When the pointing is not `absolute`, rows shift by dy, the star planes' red-edge offset from
    the prediction (blue edge without a red plane). Star edges otherwise set only the extraction
    window.
    """
    prior = geom.prior
    i_blue, i_red = edge_indices(geom.element, geom.detector)
    idx = np.arange(i_blue - 2 * KNOT_STEP, load_absflux(geom.element, geom.detector).n + 2 * KNOT_STEP, KNOT_STEP)
    rows = prior.rows(xabs, yabs, idx)
    p = {k: float(v[0]) for k, v in prior.at(xabs, yabs).items()}
    dy, src = 0.0, "gdps"
    if not prior.pointing.absolute:
        g = geom.at(xabs, yabs)
        key = next((k for k in ("red", "blue") if geom.n.get(k, 0) >= 3 and np.isfinite(g.get(k, np.nan))), None)
        if key is None:
            src = "gdps, no edge offset"
        else:
            dy, src = g[key] - p[key], f"gdps + {key} edges"
    stretch = abs(p["red"] - p["blue"]) / (i_red - i_blue)
    sol = TraceSolution(geom.element, geom.detector, yabs + p["red"] + dy, i_red, stretch, rows + dy, idx)
    return sol, src, float(dy)


def trace_prior(cut) -> TracePrior:
    """The optical-model prior for a grism or prism cutout with a WCS and pointing keywords."""
    if cut.element not in GDPS_OPTMODEL:
        raise ValueError(f"the GDPS optical model has no {cut.element} configuration")
    w = cut.wcs
    if w is None:
        raise ValueError("the GDPS prior needs the cutout's WCS to place the stars")
    return TracePrior(w, cut.x0, cut.y0, Pointing.from_meta(cut.meta), cut.detector, cut.element)
