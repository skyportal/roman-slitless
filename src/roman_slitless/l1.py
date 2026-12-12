"""Roman WFI L1 (uncal) ramps read from MAST with ranged reads, and processed rate cutouts from them.

An L1 file holds its resultants as one (nresultant, 4096, 4096) uint16 ASDF block in 4 MiB LZ4
chunks of 512 rows, so a band of rows costs one or two chunks per resultant. Locating a chunk
means walking the chunk headers from the start of the block (one small read per chunk), so the
walked tables can be cached as JSON per obs_id. The tree is parsed without roman_datamodels.
"""

from __future__ import annotations

import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import yaml
from astropy.time import Time

from .asdf_blocks import Block, block_index, ndarrays, read_tree
from .cutout import Cutout
from .mast import RangeFile
from .ramp import CHAN, NREF, STEPS, rate_image, resultant_times


class _TreeLoader(yaml.SafeLoader):
    """Safe loader that reads tagged ASDF nodes as plain mappings, lists and strings."""


def _untagged(loader, suffix, node):
    if isinstance(node, yaml.MappingNode):
        return loader.construct_mapping(node, deep=True)
    if isinstance(node, yaml.SequenceNode):
        return loader.construct_sequence(node, deep=True)
    return loader.construct_scalar(node)


_TreeLoader.add_multi_constructor("", _untagged)


def parse_tree(tree: bytes | str) -> dict:
    """An ASDF YAML tree as plain Python objects, tags dropped."""
    text = tree.decode("utf-8", errors="replace") if isinstance(tree, bytes) else tree
    return yaml.load(text, Loader=_TreeLoader)


def _mjd(value) -> float:
    if isinstance(value, dict):  # !time/time with base_format
        value = value["value"]
    return float(Time(str(value), scale="utc").mjd)


def _names(obs_id_or_filename: str) -> tuple[str, str]:
    name = Path(obs_id_or_filename).name
    if name.endswith(".asdf"):
        return name.removesuffix(".asdf").removesuffix("_uncal"), name
    return name, f"{name}_uncal.asdf"


class L1File:
    """One L1 exposure: its metadata and ranged reads of its resultants.

    `f` is anything with RangeFile's `pread(offset, n)`, `tail` and `nbytes` (default: a RangeFile
    on MAST). With `table_cache_dir`, walked chunk tables are kept in <dir>/<obs_id>.json.
    """

    def __init__(self, obs_id_or_filename: str, table_cache_dir: str | os.PathLike | None = None, f=None):
        self.obs_id, self.filename = _names(obs_id_or_filename)
        self.f = f if f is not None else RangeFile(self.filename)
        text = read_tree(self.f, step=1 << 15).decode("utf-8", errors="replace")
        self.tree = parse_tree(text)
        self.meta = self.tree["roman"]["meta"]
        self.arrays = {a.key: a for a in ndarrays(text) if a.indent == 2}
        self.index = block_index(self.f.tail)
        self.cache = Path(table_cache_dir) / f"{self.obs_id}.json" if table_cache_dir else None
        self._tables = self._load_tables()
        self._blocks: dict[str, Block] = {}
        self._lock = threading.Lock()

    @property
    def nbytes(self) -> int:
        return int(self.f.nbytes)

    @property
    def shape(self) -> tuple[int, int, int]:
        return self.arrays["data"].shape

    @property
    def wcsinfo(self) -> dict:
        return dict(self.meta.get("wcsinfo") or {})

    @property
    def times(self) -> np.ndarray:
        """Mean time (s) of each resultant after reset, from the read pattern when the tree has one."""
        ex = self.meta["exposure"]
        return resultant_times(self.shape[0], float(ex["frame_time"]), ex.get("read_pattern"))

    def exposure_meta(self) -> dict:
        """FITS keywords of the exposure, named as in L2 cutouts, plus the pointing used for positions."""
        ex, inst, w = self.meta["exposure"], self.meta["instrument"], self.wcsinfo
        t0, t1 = _mjd(ex["start_time"]), _mjd(ex["end_time"])
        return dict(
            OBS_ID=self.obs_id, FILTER=str(inst["optical_element"]).upper(), DETECTOR=str(inst["detector"]).upper(),
            MJD_STRT=t0, MJD_END=t1, MJD_MID=(t0 + t1) / 2, EXPTIME=float(ex["exposure_time"]),
            MA_TABLE=str(ex["ma_table_name"]), NRESULT=int(ex["nresultants"]), FRAMTIME=float(ex["frame_time"]),
            BUNIT="DN/s", LEVEL=1, APERNAME=w.get("aperture_name"), RA_REF=w.get("ra_ref"),
            DEC_REF=w.get("dec_ref"), ROLL_REF=w.get("roll_ref"), V2_REF=w.get("v2_ref"), V3_REF=w.get("v3_ref"),
        )

    def resultants(self, y0: int = 0, y1: int | None = None, planes=None, workers: int = 8) -> np.ndarray:
        """Full-width rows y0:y1 of the resultants (all, or the indices in `planes`): (nplane, y1 - y0, 4096)."""
        return self._planes("data", y0, y1, planes, workers)

    def amp33(self, y0: int = 0, y1: int | None = None, planes=None, workers: int = 8) -> np.ndarray:
        """Rows y0:y1 of the reference output (amp33): (nplane, y1 - y0, 128)."""
        return self._planes("amp33", y0, y1, planes, workers)

    def _planes(self, key, y0, y1, planes, workers):
        info = self.arrays[key]
        nres, ny, nx = info.shape
        y1 = ny if y1 is None else int(y1)
        if not 0 <= y0 < y1 <= ny:
            raise ValueError(f"rows {y0}:{y1} outside 0:{ny}")
        planes = list(range(nres)) if planes is None else [int(p) for p in planes]
        if not planes:
            raise ValueError("no resultants requested")
        blk = self._block(key)
        out = np.empty((len(planes), y1 - y0, nx), info.dtype.newbyteorder("="))
        # The highest plane goes first, walking the chunk table on one thread; later chunk reads are independent.
        last = int(np.argmax(planes))
        out[last] = blk.rows(info, y0, y1, plane=planes[last])
        self._save_tables()

        def one(i):
            out[i] = blk.rows(info, y0, y1, plane=planes[i])

        with ThreadPoolExecutor(max(1, workers)) as ex:
            list(ex.map(one, [i for i in range(len(planes)) if i != last]))
        return out

    def _block(self, key: str) -> Block:
        with self._lock:
            if key not in self._blocks:
                self._blocks[key] = Block(self.f, self.index[self.arrays[key].source], self._tables.get(key))
            return self._blocks[key]

    def _load_tables(self) -> dict:
        if self.cache is None or not self.cache.exists():
            return {}
        try:
            d = json.loads(self.cache.read_text())
        except (OSError, ValueError):
            return {}
        return d.get("tables", {}) if d.get("blocks") == self.index else {}

    def _save_tables(self):
        if self.cache is None:
            return
        tables = {**self._tables, **{k: b.table for k, b in self._blocks.items()}}
        if all(len(tables[k]) == len(self._tables.get(k, ())) for k in tables):
            return
        self.cache.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.cache.with_name(f"{self.cache.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        tmp.write_text(json.dumps({"blocks": self.index, "tables": tables}))
        os.replace(tmp, self.cache)
        self._tables = {k: [list(c) for c in v] for k, v in tables.items()}


def l1_cutout(obs_id: str, ra: float, dec: float, half_x: int = 128, half_y: int | None = None,
              rows: tuple[int, int] | None = None, xy: tuple[float, float] | None = None, steps=STEPS,
              table_cache_dir: str | os.PathLike | None = None, f=None, workers: int = 8, **ramp_kw) -> Cutout | None:
    """Processed L1 rate cutout around (ra, dec), or None if it falls off the detector's science pixels.

    The target's position comes from the pointing and pysiaf (`siaf` extra) unless `xy` gives it
    (0-based L1 pixels, e.g. refined with stars). `rows` = (y0, y1) picks detector rows instead of
    +-half_y around the target, e.g. to cover a trace. Full-width rows are read and processed, as
    the reference columns and channel statistics need them, and trimmed to 2 half_x + 1 columns
    afterwards. x0, y0, xpix and ypix are in the 4096-pixel L1 frame; L2 pixels are 4 less.
    `ramp_kw` goes to ramp.rate_image (nsig, saturation, read_noise, gain).
    """
    l1 = L1File(obs_id, table_cache_dir, f=f)
    if xy is None:
        from .siaf import predict_position

        xy = predict_position(l1.wcsinfo, ra, dec)
    x, y = float(xy[0]), float(xy[1])
    _, ny, nx = l1.shape
    if not (np.isfinite(x) and np.isfinite(y) and NREF <= x < nx - NREF and NREF <= y < ny - NREF):
        return None
    xc, yc = int(round(x)), int(round(y))
    half_y = half_y or half_x
    x0, x1 = max(xc - half_x, 0), min(xc + half_x + 1, nx)
    y0, y1 = rows if rows is not None else (yc - half_y, yc + half_y + 1)
    y0, y1 = max(int(y0), 0), min(int(y1), ny)
    # Whole channels, so the per-channel row statistics see all of each channel's columns.
    c0, c1 = (x0 // CHAN) * CHAN, min(-(-x1 // CHAN) * CHAN, nx)
    cube = l1.resultants(y0, y1, workers=workers)
    r = rate_image(cube, y0, l1.times, steps=steps, columns=(c0, c1), **ramp_kw)
    s = slice(x0 - c0, x1 - c0)
    meta = {"OBS_ID": l1.obs_id, "RA_TARG": ra, "DEC_TARG": dec, **l1.exposure_meta(),
            "RDNOISE": float(r.read_noise), "L1STEPS": ",".join(steps), "NBYTES": l1.nbytes}
    return Cutout(r.rate[:, s].astype(np.float32), r.err[:, s].astype(np.float32), r.dq[:, s], x0, y0,
                  x - x0, y - y0, meta)
