"""CRDS flux tables, trace conventions, row-to-wavelength solutions and the 2MASS flux tie.

Fluxes inside the package are f_lambda in W m^-2 nm^-1, the unit the CRDS absflux tables are
built for; `spectrum.py` converts to erg s^-1 cm^-2 A^-1 for output.
"""

from __future__ import annotations

import os
import warnings
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import requests

CRDS_URL = "https://roman-crds.stsci.edu/unchecked_get/references/roman/{name}"
ABSFLUX = {"PRISM": "roman_wfi_prism_absflux_0001.asdf", "GRISM": "roman_wfi_grism_absflux_0001.asdf"}
OPTMODEL = {"PRISM": "roman_wfi_prism_optmodel_ctx0001.yaml", "GRISM": "roman_wfi_grism_optmodel_ctx0001.yaml"}

# 2MASS Vega to AB, and the top-hat bands used for synthetic photometry of traces.
TMASS_AB = {"J": 0.894, "H": 1.374}
BANDS_NM = {"J": (1110.0, 1400.0), "H": (1500.0, 1780.0)}
BAND_CENTRE_NM = {"J": 1255.0, "H": 1640.0}


@dataclass(frozen=True)
class Element:
    """How an element's first-order trace sits on the detector.

    `i_blue`, `i_red`: absflux-table indices where a smooth-spectrum trace falls to half its
    plateau, measured on field stars; `i_red` None puts the red edge at the table's own cutoff on
    each detector (`edge_indices`). `blue_up`: blue at larger detector y. `rows`: window
    around the direct row holding the whole trace on any detector. `dx_search`: range of the
    trace's x offset from the direct position. `plateau`: rows inside an edge used as its
    plateau level. `box`: half-width of the box that defines a trace's flux. `isolation`: largest
    neighbour-to-peak ratio for stars used in the cross-dispersion profile and in the geometry
    (looser for the grism, whose long traces overlap more often).
    """

    name: str
    blue_up: bool
    i_blue: float
    i_red: float | None
    length: tuple[float, float]
    rows: tuple[int, int]
    dx_search: tuple[int, int]
    plateau: tuple[int, int]
    smooth: int
    isolation: tuple[float, float]
    box: int = 6


ELEMENTS = {
    "PRISM": Element("PRISM", blue_up=True, i_blue=3.5, i_red=194.5, length=(165, 215), rows=(-125, 145),
                     dx_search=(-150, 150), plateau=(4, 14), smooth=3, isolation=(0.05, 0.1)),
    "GRISM": Element("GRISM", blue_up=False, i_blue=-0.5, i_red=None, length=(780, 920), rows=(-640, 530),
                     dx_search=(-260, 260), plateau=(20, 60), smooth=5, isolation=(0.1, 0.2)),
}


def cache_dir() -> Path:
    d = Path(os.environ.get("ROMAN_SLITLESS_CACHE", Path.home() / ".cache" / "roman_slitless"))
    d.mkdir(parents=True, exist_ok=True)
    return d


def reference(name: str) -> Path:
    """Local path of a CRDS reference file, fetched once into the cache unless found under CRDS_PATH."""
    crds = os.environ.get("CRDS_PATH")
    if crds:
        p = Path(crds) / "references" / "roman" / "wfi" / name
        if p.exists():
            return p
    p = cache_dir() / name
    if not p.exists():
        r = requests.get(CRDS_URL.format(name=name), timeout=300)
        r.raise_for_status()
        tmp = p.with_name(p.name + ".part")
        tmp.write_bytes(r.content)
        tmp.rename(p)
    return p


@dataclass
class Absflux:
    """Per-table-pixel wavelength (nm) and sensitivity (DN/s per W m^-2 nm^-1 per table pixel)."""

    element: str
    detector: str
    wavelength: np.ndarray
    sensitivity: np.ndarray

    @property
    def n(self) -> int:
        return len(self.wavelength)

    def at(self, index):
        i = np.arange(self.n)
        idx = np.asarray(index, float)
        return (np.interp(idx, i, self.wavelength, left=np.nan, right=np.nan),
                np.interp(idx, i, self.sensitivity, left=np.nan, right=np.nan))


@lru_cache(maxsize=64)
def load_absflux(element: str, detector: str, path: str | None = None) -> Absflux:
    import asdf

    element, detector = element.upper(), detector.upper()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with asdf.open(Path(path) if path else reference(ABSFLUX[element]), lazy_load=False, memmap=False) as af:
            p = af.tree["roman"]["products"][detector]
            return Absflux(element, detector, np.asarray(p["wavelength"], float), np.asarray(p["sensitivity"], float))


# f_lambda slope of a typical field star near a trace edge, for edges predicted from a table.
STAR_SLOPE = -2.0


def edge_indices(element: str, detector: str) -> tuple[float, float]:
    """Absflux-table indices (blue, red) of a trace's half-plateau edges on one detector.

    Where `Element.i_red` is None the red edge is measured on the table itself, as on a star's
    trace (table pixels stand in for rows, 0.99-1.08 rows each). The grism cutoff runs from
    index 835.6 (1906 nm, WFI17/18) to 846.5 (1918 nm, WFI01), and in-flight star edges follow it.
    """
    el = ELEMENTS[element.upper()]
    if el.i_red is not None:
        return el.i_blue, el.i_red
    from .geometry import edge_crossings

    tab = load_absflux(el.name, detector)
    trace = tab.sensitivity * (tab.wavelength / 1400.0) ** STAR_SLOPE
    top, _ = edge_crossings(trace, np.arange(tab.n, dtype=float), el)
    if not np.isfinite(top):
        raise ValueError(f"the {el.name} {detector} absflux table has no red cutoff")
    return el.i_blue, float(top)


@lru_cache(maxsize=4)
def _optmodel(element: str):
    import yaml

    with open(reference(OPTMODEL[element])) as fh:
        return yaml.safe_load(fh)["roman"]


def optmodel_stretch(element: str, detector: str, x: float, y: float) -> float:
    """Detector rows per absflux-table pixel at absolute detector (x, y), from the CRDS optical model."""
    element = element.upper()
    m = _optmodel(element)
    om, dm = m["optical_model"], m["detector_model"]
    ids = np.array(om["orders"]["1"]["ids_ijk_coeff"])
    cx, cy = dm["xy_centers"][int(detector[3:])]
    # Focal-plane mm (100 px per mm) scaled to the model's normalised coordinates.
    X = (cx + (x - 2044.5) / 100) / 327.27
    Y = (cy + (y - 2044.5) / 100) / 327.27
    n = ids.shape[0]
    pw = np.array([[X ** j * Y ** k for k in range(n)] for j in range(n)])

    def dy(a):
        return 100 * sum(np.sum(ids[i] * pw) * a ** i for i in range(n))

    # The prism model is a polynomial in log10(lambda / wl_reference) (wl_transform: log),
    # the grism in lambda - wl_reference.
    def a_of(w_nm):
        if om.get("wl_transform") == "log":
            return np.log10(w_nm / 1000 / om["wl_reference"])
        return w_nm / 1000 - om["wl_reference"]

    tab = load_absflux(element, detector)
    i_blue, i_red = edge_indices(element, detector)
    # Edge indices can sit half a pixel beyond the table (prism i_red = 194.5 of 195 entries), where at() is NaN.
    i0, i1 = max(i_blue, 0), min(i_red, tab.n - 1)
    (w0, w1), _ = tab.at([i0, i1])
    return float(abs(dy(a_of(w1)) - dy(a_of(w0))) / (i1 - i0))


@dataclass
class RowSolution:
    """Maps detector rows to absflux-table index: i = i_ref + (row - y_ref) * sign / stretch."""

    element: str
    detector: str
    y_ref: float
    i_ref: float
    stretch: float  # rows per table pixel

    @classmethod
    def from_edges(cls, element: str, detector: str, y_blue: float, y_red: float) -> RowSolution:
        i_blue, i_red = edge_indices(element, detector)
        return cls(element, detector, y_blue, i_blue, abs(y_red - y_blue) / (i_red - i_blue))

    @classmethod
    def from_red_edge(cls, element: str, detector: str, y_red: float, stretch: float) -> RowSolution:
        return cls(element, detector, y_red, edge_indices(element, detector)[1], stretch)

    @property
    def sign(self) -> int:
        return -1 if ELEMENTS[self.element].blue_up else 1

    def index(self, rows):
        return self.i_ref + (np.asarray(rows, float) - self.y_ref) * self.sign / self.stretch

    def row_of_index(self, index):
        return self.y_ref + (np.asarray(index, float) - self.i_ref) * self.sign * self.stretch

    @property
    def y_blue(self) -> float:
        return float(self.row_of_index(edge_indices(self.element, self.detector)[0]))

    @property
    def y_red(self) -> float:
        return float(self.row_of_index(edge_indices(self.element, self.detector)[1]))

    def shifted(self, drow: float) -> RowSolution:
        return RowSolution(self.element, self.detector, self.y_ref + drow, self.i_ref, self.stretch)

    def rows_per_index(self, rows) -> np.ndarray:
        return np.full(np.shape(rows), self.stretch, float)

    def evaluate(self, rows, table: Absflux | None = None, min_rel_sens: float = 0.02):
        """Wavelength (nm) and sensitivity per row (DN/s per W m^-2 nm^-1), NaN where the table is weak.

        A table pixel spread over `stretch` rows puts 1/stretch of its counts in each row.
        """
        table = table or load_absflux(self.element, self.detector)
        wl, s = table.at(self.index(rows))
        s = np.where(s > min_rel_sens * table.sensitivity.max(), s, np.nan)
        return wl, s / self.rows_per_index(rows)


def synth_ab(wl_nm, flam, band: str) -> float:
    """Top-hat, photon-weighted AB magnitude of f_lambda (W m^-2 nm^-1); NaN unless the band is covered."""
    lo, hi = BANDS_NM[band]
    wl_nm, flam = np.asarray(wl_nm, float), np.asarray(flam, float)
    m = (wl_nm > lo) & (wl_nm < hi) & np.isfinite(flam)
    if m.sum() < 5 or wl_nm[m].min() > lo + 0.03 * (hi - lo) or wl_nm[m].max() < hi - 0.03 * (hi - lo):
        return np.nan
    o = np.argsort(wl_nm[m])
    lam, f = wl_nm[m][o] * 1e-9, flam[m][o]
    fnu = np.trapezoid(f * 1e9 * lam, lam) / np.trapezoid(2.998e8 / lam, lam)
    return float(-2.5 * np.log10(fnu * 1e3) - 48.6) if fnu > 0 else np.nan


@dataclass
class FluxTie:
    """Trace minus 2MASS magnitude offsets (AB) in J and H; fluxes are multiplied by a factor linear in wavelength."""

    dJ: float
    dH: float
    eJ: float = 0.0
    eH: float = 0.0
    n: int = 0
    source: str = "none"

    def factor(self, wl_nm):
        fJ, fH = 10 ** (0.4 * self.dJ), 10 ** (0.4 * self.dH)
        cJ, cH = BAND_CENTRE_NM["J"], BAND_CENTRE_NM["H"]
        return fJ + (np.asarray(wl_nm, float) - cJ) * (fH - fJ) / (cH - cJ)

    @classmethod
    def none(cls) -> FluxTie:
        return cls(0.0, 0.0)


# Typical CRDS-minus-2MASS offsets, for frames with no usable 2MASS star (prism WFI04, grism WFI11/WFI12).
DEFAULT_TIE = {"PRISM": FluxTie(0.62, 0.70, source="default"), "GRISM": FluxTie(0.62, 0.62, source="default")}
