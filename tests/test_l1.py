import struct
import sys
import threading

import lz4.block
import numpy as np
import pytest

from roman_slitless.asdf_blocks import CHUNK, MAGIC
from roman_slitless.cutout import Cutout
from roman_slitless.l1 import L1File, l1_cutout, parse_tree
from roman_slitless.ramp import DO_NOT_USE, FRAME_TIME, GAIN, JUMP_DET, reference_mask, resultant_times

OBS = "r0106202001001004002_0001_wfi11_prism"
WCSINFO = dict(aperture_name="WFI11_FULL", ra_ref=58.49725551392307, dec_ref=-49.516899198101584,
               roll_ref=125.30711408962387, v2_ref=2153.968, v3_ref=-1001.631)
L1_KEYS = {"OBS_ID", "FILTER", "DETECTOR", "MJD_STRT", "MJD_END", "MJD_MID", "EXPTIME", "MA_TABLE", "NRESULT",
           "FRAMTIME", "BUNIT", "LEVEL"}


class BytesFile:
    """In-memory stand-in for mast.RangeFile that counts reads."""

    def __init__(self, data: bytes):
        self.data, self.size, self.tail = data, len(data), data[-65536:]
        self.nbytes = self.reads = 0
        self._lock = threading.Lock()

    def pread(self, offset: int, n: int) -> bytes:
        with self._lock:
            self.nbytes += n
            self.reads += 1
        return self.data[offset:offset + n]


def lz4_block(a: np.ndarray) -> bytes:
    raw = np.ascontiguousarray(a, "<u2").tobytes()
    chunks = [lz4.block.compress(raw[i:i + CHUNK], store_size=True) for i in range(0, len(raw), CHUNK)]
    body = b"".join(struct.pack(">I", len(c)) + c for c in chunks)
    head = struct.pack(">I4sQQQ", 0, b"lz4\0", len(body), len(body), len(raw)) + bytes(16)
    return MAGIC + struct.pack(">H", len(head)) + head + body


def asdf_file(arrays: dict, read_pattern: list | None) -> bytes:
    """A chunked-LZ4 ASDF file shaped like a Roman L1 product: YAML tree, blocks and block index."""
    nres = arrays["data"].shape[0]
    rp = "".join(f"      - {list(r)}\n" for r in read_pattern) if read_pattern else ""
    tree = (
        "#ASDF 1.0.0\n#ASDF_STANDARD 1.6.0\n%YAML 1.1\n%TAG ! tag:stsci.edu:asdf/\n--- !core/asdf-1.1.0\n"
        "asdf_library: !core/software-1.0.0 {author: The ASDF Developers, name: asdf, version: 6.0.0}\n"
        "history:\n  extensions:\n  - !core/extension_metadata-1.0.0\n"
        "    software: !core/software-1.0.0 {name: asdf, version: 6.0.0}\n"
        "roman: !<asdf://stsci.edu/datamodels/roman/tags/wfi_science_raw-2.2.0>\n"
        "  meta:\n    exposure:\n"
        "      end_time: !time/time-1.4.0 2026-10-11T18:42:56.625\n"
        f"      exposure_time: {nres * FRAME_TIME}\n      frame_time: {FRAME_TIME}\n"
        "      ma_table_name: SP_DIAGNOSTIC\n"
        f"      nresultants: {nres + 1}\n"
        + ("      read_pattern:\n" + rp if rp else "")
        + "      start_time: !time/time-1.4.0 2026-10-11T18:37:48.155\n"
        "    file_date: !time/time-1.4.0 {base_format: datetime, value: '2026-12-04T15:49:33.582'}\n"
        "    instrument: {data_encoding_offset: 4000, detector: WFI11, name: WFI, optical_element: PRISM}\n"
        "    program: {science_category: None, title: 'CAR-915: Early Demonstration'}\n"
        "    wcsinfo: {" + ", ".join(f"{k}: {v}" for k, v in WCSINFO.items()) + "}\n"
    )
    for i, (key, a) in enumerate(arrays.items()):
        tree += (f"  {key}: !core/ndarray-1.1.0\n    source: {i}\n    datatype: uint16\n    byteorder: little\n"
                 f"    shape: {list(a.shape)}\n")
    out = (tree + "...\n").encode()
    offsets = []
    for a in arrays.values():
        offsets.append(len(out))
        out += lz4_block(a)
    return out + ("#ASDF BLOCK INDEX\n%YAML 1.1\n---\n" + "".join(f"- {o}\n" for o in offsets) + "...\n").encode()


@pytest.fixture(scope="module")
def pattern_file():
    p, y, x = np.ogrid[:3, :1536, :4096]
    data = ((p * 7919 + y * 31 + x * 3) % 65536).astype(np.uint16)
    amp33 = ((p * 5 + y * 11 + np.arange(128)) % 65536).astype(np.uint16)
    return data, amp33, asdf_file({"data": data, "amp33": amp33}, [[1], [2, 3], [4, 5, 6]])


def test_tree_parsed_without_roman_datamodels(pattern_file):
    """Tagged ASDF nodes parse to plain values, giving the L2-style keywords, the pointing and resultant
    times from the read pattern."""
    data, _, raw = pattern_file
    l1 = L1File(OBS, f=BytesFile(raw))
    m = l1.exposure_meta()
    assert L1_KEYS <= set(m)
    assert (m["OBS_ID"], m["FILTER"], m["DETECTOR"], m["LEVEL"], m["BUNIT"]) == (OBS, "PRISM", "WFI11", 1, "DN/s")
    assert (m["MA_TABLE"], m["NRESULT"], m["FRAMTIME"]) == ("SP_DIAGNOSTIC", 4, FRAME_TIME)
    assert m["MJD_STRT"] == pytest.approx(61324.7762517940, abs=1e-9)
    assert m["MJD_MID"] == pytest.approx((m["MJD_STRT"] + m["MJD_END"]) / 2)
    assert (m["APERNAME"], m["ROLL_REF"]) == ("WFI11_FULL", WCSINFO["roll_ref"])
    assert l1.wcsinfo["v3_ref"] == WCSINFO["v3_ref"]
    assert l1.meta["program"]["science_category"] == "None"
    assert l1.shape == data.shape
    np.testing.assert_allclose(l1.times, np.array([1.0, 2.5, 5.0]) * FRAME_TIME)
    assert parse_tree(raw[:raw.index(b"\n...\n") + 5])["roman"]["meta"]["exposure"]["read_pattern"][1] == [2, 3]


def test_name_accepts_obs_id_or_filename(pattern_file):
    """An obs_id or an _uncal.asdf filename (with or without a path) name the same product."""
    raw = pattern_file[2]
    for name in (OBS, f"{OBS}_uncal.asdf", f"some/dir/{OBS}_uncal.asdf"):
        l1 = L1File(name, f=BytesFile(raw))
        assert (l1.obs_id, l1.filename) == (OBS, f"{OBS}_uncal.asdf")


def test_times_without_read_pattern():
    """Without a read pattern, resultants are taken as evenly spaced by the frame time."""
    data = np.zeros((2, 512, 4096), np.uint16)
    l1 = L1File(OBS, f=BytesFile(asdf_file({"data": data}, None)))
    np.testing.assert_allclose(l1.times, [FRAME_TIME, 2 * FRAME_TIME])


@pytest.mark.parametrize("y0,y1", [(0, 10), (500, 530), (1000, 1536), (0, 1536)])
def test_resultants_rows(pattern_file, y0, y1):
    """Rows inside one chunk, across a chunk boundary and up to the end of a plane come back exactly."""
    data, _, raw = pattern_file
    l1 = L1File(OBS, f=BytesFile(raw))
    out = l1.resultants(y0, y1, workers=3)
    assert out.dtype == np.uint16
    np.testing.assert_array_equal(out, data[:, y0:y1])


def test_resultant_subset_and_amp33(pattern_file):
    """A subset of resultants in any order, and rows of the amp33 reference output, come back exactly."""
    data, amp33, raw = pattern_file
    f = BytesFile(raw)
    l1 = L1File(OBS, f=f)
    np.testing.assert_array_equal(l1.resultants(5, 600, planes=[2, 0]), data[[2, 0], 5:600])
    np.testing.assert_array_equal(l1.amp33(100, 200), amp33[:, 100:200])
    assert l1.nbytes == f.nbytes > 0
    with pytest.raises(ValueError):
        l1.resultants(10, 2000)


def test_chunk_tables_cached(pattern_file, tmp_path):
    """Walked chunk tables are saved per obs_id and reused, so a second open reads only the block header
    and the needed chunks; a cache for another block layout is ignored."""
    data, _, raw = pattern_file
    f1 = BytesFile(raw)
    l1 = L1File(OBS, tmp_path, f=f1)
    n0 = f1.reads
    np.testing.assert_array_equal(l1.resultants(600, 700), data[:, 600:700])
    walked = f1.reads - n0
    cache = tmp_path / f"{OBS}.json"
    assert cache.exists()

    f2 = BytesFile(raw)
    l2 = L1File(OBS, tmp_path, f=f2)
    n0 = f2.reads
    np.testing.assert_array_equal(l2.resultants(600, 700), data[:, 600:700])
    assert f2.reads - n0 == 1 + 3 < walked

    cache.write_text(cache.read_text().replace(f'"blocks": [{l2.index[0]}', '"blocks": [1'))
    f3 = BytesFile(raw)
    l3 = L1File(OBS, tmp_path, f=f3)
    n0 = f3.reads
    np.testing.assert_array_equal(l3.resultants(600, 700), data[:, 600:700])
    assert f3.reads - n0 == walked


@pytest.fixture(scope="module")
def ramp_file():
    """A 10-resultant L1 exposure: sky 1 DN/s, a 40 DN/s point source at (300.3, 200.6) and one cosmic ray."""
    nres, ny, nx, band = 10, 512, 4096, slice(140, 270)
    rng = np.random.default_rng(11)
    nb = band.stop - band.start
    truth = np.ones((nb, nx))
    yy, xx = np.mgrid[band, :nx]
    truth += 40 * np.exp(-((xx - 300.3) ** 2 + (yy - 200.6) ** 2) / (2 * 1.2 ** 2))
    truth[:, :4] = truth[:, -4:] = 0
    dt = np.diff(np.r_[0.0, resultant_times(nres)])
    sig = np.cumsum(rng.poisson(truth[None] * GAIN * dt[:, None, None]), axis=0) / GAIN
    cube = np.full((nres, ny, nx), 10000.0)
    cube[:, band] += rng.normal(0, 40, (nb, nx)) + sig + rng.normal(0, 5, (nres, nb, nx))
    cube[5:, 190, 320] += 900
    data = np.clip(np.round(cube), 0, 65535).astype(np.uint16)
    amp33 = np.zeros((nres, ny, 128), np.uint16)
    full_truth = np.zeros((ny, nx))
    full_truth[band] = truth
    return full_truth, asdf_file({"data": data, "amp33": amp33}, [[k + 1] for k in range(nres)])


def test_l1_cutout_recovers_rates(ramp_file, tmp_path):
    """A cutout of a synthetic L1 ramp is trimmed to the requested box around the target, recovers the sky
    and source rates within their errors, flags the cosmic ray, and carries L1 keywords through FITS."""
    truth, raw = ramp_file
    f = BytesFile(raw)
    c = l1_cutout(OBS, 58.47, -49.59, half_x=40, half_y=30, xy=(300.3, 200.6), f=f)
    assert c.sci.shape == c.err.shape == c.dq.shape == (61, 81)
    assert (c.x0, c.y0) == (260, 171)
    assert (c.xpix, c.ypix) == pytest.approx((40.3, 29.6))
    t = truth[171:232, 260:341]
    assert abs(c.sci[30, 40] - t[30, 40]) < 4 * c.err[30, 40]
    assert np.median(c.sci) == pytest.approx(1.0, abs=0.05)
    pull = (c.sci - t) / c.err
    assert 0.85 < 1.4826 * np.median(np.abs(pull - np.median(pull))) < 1.15
    assert c.dq[190 - 171, 320 - 260] & JUMP_DET
    assert not np.any(c.dq & DO_NOT_USE)
    assert L1_KEYS <= set(c.meta)
    assert (c.meta["LEVEL"], c.meta["RA_TARG"], c.meta["NBYTES"]) == (1, 58.47, f.nbytes)
    assert c.meta["RDNOISE"] == pytest.approx(5.0, rel=0.15)
    assert c.wcs is None

    c.to_fits(tmp_path / "c.fits")
    back = Cutout.from_fits(tmp_path / "c.fits")
    assert (back.meta["LEVEL"], back.meta["DETECTOR"], back.x0, back.y0) == (1, "WFI11", 260, 171)
    np.testing.assert_allclose(back.sci, c.sci)


def test_l1_cutout_rows_and_edges(ramp_file):
    """`rows` picks the detector rows, reference columns in the box are DO_NOT_USE, and a target on the
    reference pixels gives None."""
    raw = ramp_file[1]
    c = l1_cutout(OBS, 0.0, 0.0, half_x=20, rows=(150, 260), xy=(10.0, 200.0), f=BytesFile(raw))
    assert (c.y0, c.sci.shape, c.x0) == (150, (110, 31), 0)
    assert c.ypix == pytest.approx(50.0)
    assert np.all(c.dq[:, :4] & DO_NOT_USE) and not np.any(c.dq[:, 4:] & DO_NOT_USE)
    assert l1_cutout(OBS, 0.0, 0.0, xy=(2.0, 200.0), f=BytesFile(raw)) is None
    assert l1_cutout(OBS, 0.0, 0.0, xy=(300.0, 510.0), f=BytesFile(raw)) is None


def test_predict_position_matches_published():
    """pysiaf puts 2026amqt within 8 px of its published WFI11 position (SIAF releases move it ~6 rows), and
    L1 pixels are the 1-based science frame plus 3, from lower- or upper-case pointing keys."""
    pytest.importorskip("pysiaf")
    from roman_slitless.siaf import predict_position

    ra, dec = 58.466097, -49.586295
    xs, ys = predict_position(WCSINFO, ra, dec, frame="sci")
    assert abs(xs - 237.4) < 8 and abs(ys - 418.3) < 8
    x, y = predict_position(WCSINFO, ra, dec, detector="WFI11")
    assert (x - xs, y - ys) == pytest.approx((3.0, 3.0))
    upper = {"APERNAME": "WFI11_FULL", "RA_REF": WCSINFO["ra_ref"], "DEC_REF": WCSINFO["dec_ref"],
             "ROLL_REF": WCSINFO["roll_ref"]}
    xa, ya = predict_position(upper, np.array([ra, ra]), np.array([dec, dec]))
    np.testing.assert_allclose(xa, x)
    np.testing.assert_allclose(ya, y)


def test_predict_position_needs_pysiaf(monkeypatch):
    """Without pysiaf, predicting a position raises an ImportError that names the missing package."""
    from roman_slitless import siaf

    siaf._siaf.cache_clear()
    monkeypatch.setitem(sys.modules, "pysiaf", None)
    with pytest.raises(ImportError, match="pysiaf"):
        siaf.predict_position(WCSINFO, 58.47, -49.59)
    siaf._siaf.cache_clear()


@pytest.mark.network
def test_mast_l1_rows():
    """Two resultants of 64 rows from a public L1 prism exposure on MAST read in under 20 MB and look like a
    ramp on sky."""
    l1 = L1File(OBS)
    cube = l1.resultants(384, 448, planes=[0, 1])
    assert cube.shape == (2, 64, 4096)
    m = l1.exposure_meta()
    assert (m["DETECTOR"], m["FILTER"], m["LEVEL"]) == ("WFI11", "PRISM", 1)
    assert l1.nbytes < 20e6
    sci = ~reference_mask(384, 64, 4096)
    step = np.median((cube[1].astype(float) - cube[0])[sci])
    assert 0 < step < 50
