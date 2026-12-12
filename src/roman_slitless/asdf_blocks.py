"""Read parts of ASDF binary blocks through ranged reads.

Roman L1 and L2 files store each array as one ASDF block compressed in LZ4 chunks: a sequence of
[4-byte big-endian length][LZ4 block with a 4-byte little-endian size prefix], each chunk
decompressing to 4 MiB. Reading a few detector rows therefore needs the YAML tree, the block
index at the end of the file, and only the chunks that hold those rows.
"""

from __future__ import annotations

import re
import struct
from dataclasses import dataclass

import lz4.block
import numpy as np

CHUNK = 1 << 22
MAGIC = b"\xd3BLK"


def block_index(tail: bytes) -> list[int]:
    """Block offsets from the '#ASDF BLOCK INDEX' section at the end of a file."""
    text = tail.decode("latin1")
    i = text.find("#ASDF BLOCK INDEX")
    if i < 0:
        raise ValueError("no ASDF block index in the file tail")
    return [int(x) for x in re.findall(r"^- (\d+)", text[i:], re.M)]


def read_tree(f, max_bytes: int = 20_000_000, step: int = 300_000) -> bytes:
    """The YAML tree, read in pieces until its end marker (some trees exceed 1 MB)."""
    head = b""
    while (end := head.find(b"\n...\n")) < 0:
        if len(head) > max_bytes:
            raise ValueError(f"no end of the ASDF tree in the first {max_bytes} bytes")
        head += f.pread(len(head), step)
    return head[:end + 5]


@dataclass
class ArrayInfo:
    key: str
    indent: int
    source: int
    dtype: np.dtype
    shape: tuple[int, ...]


def ndarrays(tree_text: str) -> list[ArrayInfo]:
    """Every block-backed ndarray in a YAML tree, with its key, indentation, block, dtype and shape."""
    out = []
    pat = re.compile(r"^( *)(\w+): !core/ndarray-[\d.]+\n((?:\1 +.*\n)+)", re.M)
    for m in pat.finditer(tree_text):
        body = m.group(3)
        src = re.search(r"source: (\d+)", body)
        shp = re.search(r"shape: \[([\d, ]+)\]", body)
        if not (src and shp):
            continue
        dt = re.search(r"datatype: (\w+)", body)
        bo = re.search(r"byteorder: (\w+)", body)
        order = "<" if not bo or bo.group(1) == "little" else ">"
        dtype = np.dtype(dt.group(1) if dt else "float32").newbyteorder(order)
        out.append(ArrayInfo(m.group(2), len(m.group(1)), int(src.group(1)), dtype,
                             tuple(int(v) for v in shp.group(1).split(","))))
    return out


def find_array(tree_text: str, key: str, indent: int = 2) -> ArrayInfo:
    for a in ndarrays(tree_text):
        if a.key == key and a.indent == indent:
            return a
    raise KeyError(f"no ndarray '{key}' at indent {indent} in the tree")


class Block:
    """One ASDF block, decompressed chunk by chunk on demand.

    `table` (list of [offset, length] per chunk) can be passed back in to skip walking the chunk
    headers again; walking costs one small ranged read per chunk.
    """

    def __init__(self, f, offset: int, table: list | None = None):
        self.f, self.offset = f, offset
        hdr = f.pread(offset, 6 + 48)
        if hdr[:4] != MAGIC:
            raise ValueError(f"no ASDF block at offset {offset}")
        hsize = struct.unpack(">H", hdr[4:6])[0]
        _, comp, _, used, size = struct.unpack(">I4sQQQ", hdr[6:38])
        self.compression = comp.rstrip(b"\0").decode("latin1")
        self.data_start, self.used, self.size = offset + 6 + hsize, used, size
        self.table = [list(t) for t in table] if table else []
        self._next = self.table[-1][0] + self.table[-1][1] if self.table else self.data_start

    def _walk_to(self, k: int):
        end = self.data_start + self.used
        while len(self.table) <= k and self._next < end:
            n = struct.unpack(">I", self.f.pread(self._next, 4))[0]
            self.table.append([self._next + 4, n])
            self._next += 4 + n
        if len(self.table) <= k:
            raise IndexError(f"chunk {k} is past the end of the block")

    def chunk(self, k: int) -> bytes:
        self._walk_to(k)
        off, n = self.table[k]
        return lz4.block.decompress(self.f.pread(off, n))

    def elements(self, dtype: np.dtype, start: int, count: int) -> np.ndarray:
        """Flat elements [start, start + count) of the block's array."""
        item = np.dtype(dtype).itemsize
        if self.compression == "":
            raw = self.f.pread(self.data_start + start * item, count * item)
            return np.frombuffer(raw, dtype=dtype)
        if self.compression != "lz4":
            raise NotImplementedError(f"block compression {self.compression!r}")
        per = CHUNK // item
        k0, k1 = start // per, (start + count - 1) // per
        flat = np.concatenate([np.frombuffer(self.chunk(k), dtype=dtype) for k in range(k0, k1 + 1)])
        s = start - k0 * per
        return flat[s:s + count]

    def rows(self, info: ArrayInfo, y0: int, y1: int, plane: int | None = None) -> np.ndarray:
        """Rows y0:y1 of a 2-D array, or of one plane of a 3-D (plane, y, x) array."""
        if len(info.shape) == 2:
            ny, nx = info.shape
            start = y0 * nx
        else:
            _, ny, nx = info.shape
            start = (plane * ny + y0) * nx
        return self.elements(info.dtype, start, (y1 - y0) * nx).reshape(y1 - y0, nx)
