import struct

import lz4.block
import numpy as np
import pytest

from roman_slitless.asdf_blocks import CHUNK, MAGIC, Block, block_index, find_array, read_tree
from roman_slitless.mast import contains, parse_polygon


def test_polygon_contains():
    v = parse_polygon("POLYGON ICRS 10.0 -1.0 10.2 -1.0 10.2 -0.8 10.0 -0.8")
    assert contains(v, 10.1, -0.9)
    assert not contains(v, 10.3, -0.9)
    wrap = parse_polygon("POLYGON 359.9 0.0 0.1 0.0 0.1 0.2 359.9 0.2")
    assert contains(wrap, 0.0, 0.1) and contains(wrap, 359.95, 0.1)


class BytesFile:
    """In-memory stand-in for RangeFile."""

    def __init__(self, data: bytes):
        self.data, self.size = data, len(data)
        self.tail = data[-65536:]

    def pread(self, off, n):
        return self.data[off:off + n]


def _asdf_file(arr: np.ndarray) -> bytes:
    tree = (b"#ASDF 1.0.0\n%YAML 1.1\n--- !core/asdf-1.1.0\nroman:\n  data: !core/ndarray-1.1.0\n"
            b"    source: 0\n    datatype: float32\n    byteorder: little\n"
            + f"    shape: [{arr.shape[0]}, {arr.shape[1]}]\n".encode() + b"...\n")
    raw = arr.astype("<f4").tobytes()
    chunks = b"".join(struct.pack(">I", len(c)) + c for c in
                      (lz4.block.compress(raw[i:i + CHUNK], store_size=True) for i in range(0, len(raw), CHUNK)))
    header = struct.pack(">I4sQQQ", 0, b"lz4\0", len(chunks), len(chunks), len(raw)) + b"\0" * 16
    block = MAGIC + struct.pack(">H", len(header)) + header + chunks
    index = f"#ASDF BLOCK INDEX\n%YAML 1.1\n---\n- {len(tree)}\n...\n".encode()
    return tree + block + index


def test_block_rows_read_only_the_needed_chunks():
    arr = np.arange(2048 * 1024, dtype=np.float32).reshape(2048, 1024)  # 2 chunks
    f = BytesFile(_asdf_file(arr))
    tree = read_tree(f).decode()
    info = find_array(tree, "data")
    assert info.shape == (2048, 1024) and info.dtype == np.dtype("<f4")
    blk = Block(f, block_index(f.tail)[0])
    assert blk.compression == "lz4"
    np.testing.assert_array_equal(blk.rows(info, 1020, 1030), arr[1020:1030])
    assert len(blk.table) == 2
    blk2 = Block(f, block_index(f.tail)[0])
    np.testing.assert_array_equal(blk2.rows(info, 0, 5), arr[0:5])
    assert len(blk2.table) == 1


def test_missing_block_is_an_error():
    with pytest.raises(ValueError):
        Block(BytesFile(b"\0" * 100), 0)
