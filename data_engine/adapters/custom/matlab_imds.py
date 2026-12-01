"""File list of a MATLAB ImageDatastore saved in a MAT v5 file (MATLAB R2019b layout), read without MATLAB.

Used by sars_cov2_ct for the authors' published 80/20 split (imdsTrain_SARS.mat / imdsTest_SARS.mat). scipy.io cannot
read MATLAB objects, so the MAT v5 elements are parsed here directly (struct, zlib, numpy).

Layout (decoded 2026-12-01 from the authors' two files; every name decodes with no leftover bit and the per-file sizes
equal the Kaggle listing of all 2,481 files):
- The variable is an MCOS object. Its property values sit in the file's subsystem: the unnamed uint8 variable whose
  bytes start b'\\x00\\x01IM', itself MAT v5 elements. There, a struct with field MCOS holds a FileWrapper__ object
  (a cell array); one cell is the datastore's file set, a struct with NumFiles, FileSizes, ShuffledIndices,
  StringTree, Frequencies and PathTree.
- PathTree (uint8) = uint64 length + zlib stream of:
    uint64 k, k bytes    Huffman code tree in preorder, a bit string (below): 0 = internal node (left subtree first),
                         1 = leaf; the leaves take the characters of StringTree in order
    uint64 n, n bytes    one flag byte per non-root node of the path tree, in preorder: bit 0 = the next node is its
                         first child (a folder), bit 1 = it has a next sibling
    uint64 n, n + 1 records   the node names, root first; a record is uint8 L and L bytes, a bit string of the
                         name's Huffman code (L = 0: empty name)
    trailing bytes       not needed here
  A bit string of L >= 2 bytes keeps its code in the first L - 1 bytes, least significant bit first; the last byte
  says how many bits of byte L - 1 are used, so the code is (L - 2) * 8 + last byte bits long.
- The leaves (nodes without children) in preorder are the files in datastore order: the order of FileSizes and of
  the datastore's labels. A shuffled datastore (ShuffledIndices not empty) is refused.
Anything that does not fit this layout raises ValueError, so a different MATLAB release fails loudly.
"""
from __future__ import annotations

import struct
import zlib
from pathlib import Path

import numpy as np

MI_INT8, MI_UINT8, MI_INT32, MI_MATRIX, MI_COMPRESSED, MI_UTF8, MI_UTF16, MI_UTF32 = 1, 2, 5, 14, 15, 16, 17, 18
NUMERIC = {1: "i1", 2: "u1", 3: "<i2", 4: "<u2", 5: "<i4", 6: "<u4", 7: "<f4", 9: "<f8", 12: "<i8", 13: "<u8"}
CELL, STRUCT, OBJECT, CHAR, OPAQUE = 1, 2, 3, 4, 17
FILESET_FIELDS = {"NumFiles", "FileSizes", "StringTree", "PathTree"}


def _tag(buf: bytes, off: int) -> tuple[int, int, int, int]:
    """(type, nbytes, data offset, next element offset) of the element at off (normal or small data format)."""
    if off + 8 > len(buf):
        raise ValueError(f"MAT element tag beyond the end of the data (offset {off})")
    word, n = struct.unpack_from("<II", buf, off)
    if word >> 16:                                       # small data element: up to 4 bytes inside the tag
        return word & 0xFFFF, word >> 16, off + 4, off + 8
    if off + 8 + n > len(buf):
        raise ValueError(f"MAT element of {n} bytes overruns the data (offset {off})")
    pad = 0 if word == MI_COMPRESSED else (8 - n % 8) % 8
    return word, n, off + 8, off + 8 + n + pad


def _element(buf: bytes, off: int) -> tuple[int, bytes, int]:
    t, n, d, nxt = _tag(buf, off)
    return t, buf[d:d + n], nxt


def _chars(t: int, raw: bytes) -> str:
    if t == MI_UTF8 or t in (MI_INT8, MI_UINT8):
        return raw.decode("utf-8")
    if t == MI_UTF16 or t == 4:                          # miUTF16 / miUINT16 (UCS-2)
        return raw.decode("utf-16-le")
    if t == MI_UTF32:
        return raw.decode("utf-32-le")
    raise ValueError(f"MAT char data of type {t} not supported")


def _matrix(raw: bytes):
    """A miMATRIX payload as Python data: dict (1x1 struct/object), list of dicts (struct array), list (cell), str
    (char row), numpy array (numeric, stored type, column-major dims), ('opaque', type system, class, content) or
    ('unparsed', class) for classes not needed here (sparse, function handles)."""
    t, flags, off = _element(raw, 0)
    cls = int(np.frombuffer(flags[:4], "<u4")[0]) & 0xFF
    if cls == OPAQUE:
        _, _, off = _element(raw, off)                   # variable name
        _, system, off = _element(raw, off)
        _, cname, off = _element(raw, off)
        t, sub, _ = _element(raw, off)
        return ("opaque", system.decode("latin1"), cname.decode("latin1"), _matrix(sub) if t == MI_MATRIX and sub else None)
    _, dims, off = _element(raw, off)
    dims = np.frombuffer(dims, "<i4").tolist()
    _, _, off = _element(raw, off)                       # array name
    count = int(np.prod(dims)) if dims else 0
    if cls == CELL:
        cells = []
        for _ in range(count):
            t, sub, off = _element(raw, off)
            cells.append(_matrix(sub) if t == MI_MATRIX and sub else None)
        return cells
    if cls in (STRUCT, OBJECT):
        if cls == OBJECT:
            _, _, off = _element(raw, off)               # class name
        _, flen, off = _element(raw, off)
        flen = int(np.frombuffer(flen[:4], "<i4")[0])
        _, fnames, off = _element(raw, off)
        if flen <= 0 or len(fnames) % flen:
            raise ValueError("MAT struct field names are malformed")
        names = [fnames[i:i + flen].split(b"\0")[0].decode("latin1") for i in range(0, len(fnames), flen)]
        items = []
        for _ in range(count):
            item = {}
            for f in names:
                t, sub, off = _element(raw, off)
                item[f] = _matrix(sub) if t == MI_MATRIX and sub else None
            items.append(item)
        return items[0] if count == 1 else items
    if cls == CHAR:
        t, data, _ = _element(raw, off)
        if dims and dims[0] > 1:
            raise ValueError(f"MAT char array with {dims[0]} rows not supported")
        return _chars(t, data)
    if 6 <= cls <= 15:
        t, data, _ = _element(raw, off)
        if t not in NUMERIC:
            raise ValueError(f"MAT numeric data of type {t} not supported")
        arr = np.frombuffer(data, NUMERIC[t])
        return arr.reshape(dims, order="F") if dims and arr.size == count else arr
    return ("unparsed", cls)


def _variables(buf: bytes, off: int) -> list[tuple[str, object]]:
    """(name, value) of every top-level element from off (compressed elements inflated)."""
    out = []
    while off + 8 <= len(buf):
        t, data, nxt = _element(buf, off)
        if t == MI_COMPRESSED:
            try:
                data = zlib.decompress(data)
            except zlib.error as e:
                raise ValueError(f"MAT compressed element is not a zlib stream ({e})") from e
            t, data, _ = _element(data, 0)
        if t == MI_MATRIX and data:
            out.append((_name(data), _matrix(data)))
        off = nxt
    return out


def _name(raw: bytes) -> str:
    t, flags, off = _element(raw, 0)
    if int(np.frombuffer(flags[:4], "<u4")[0]) & 0xFF != OPAQUE:
        _, _, off = _element(raw, off)                   # dims
    _, name, _ = _element(raw, off)
    return name.decode("latin1")


def read_mat(path: Path) -> tuple[list[tuple[str, object]], list[tuple[str, object]] | None]:
    """(top-level variables, subsystem variables or None) of a little-endian MAT v5 file."""
    buf = Path(path).read_bytes()
    if len(buf) < 128 or not buf.startswith(b"MATLAB 5.0 MAT-file") or buf[126:128] != b"IM":
        raise ValueError(f"{Path(path).name}: not a little-endian MAT v5 file")
    top = _variables(buf, 128)
    for name, val in top:
        if name == "" and isinstance(val, np.ndarray) and val.dtype == np.uint8:
            ss = val.tobytes()
            if ss[:4] == b"\x00\x01IM":
                return top, _variables(ss, 8)
    return top, None


def _filesets(obj) -> list[dict]:
    """Every struct below obj that carries the file-set fields (depth-first)."""
    found, stack = [], [obj]
    while stack:
        x = stack.pop()
        if isinstance(x, dict):
            if FILESET_FIELDS <= set(x):
                found.append(x)
            stack.extend(x.values())
        elif isinstance(x, list):
            stack.extend(x)
        elif isinstance(x, tuple) and x and x[0] == "opaque":
            stack.append(x[3])
    return found


def _bits(code: bytes) -> list[int]:
    """The bit string of a record (see the module docstring): LSB-first bits of all but the last byte, cut to the
    length the last byte gives."""
    if not code:
        return []
    if len(code) < 2 or code[-1] > 7:
        raise ValueError(f"malformed bit string {code.hex()}")
    n = (len(code) - 2) * 8 + code[-1]
    return [(b >> i) & 1 for b in code[:-1] for i in range(8)][:n]


def huffman_codes(shape: bytes, alphabet: str) -> dict[str, str]:
    """{code: character} from the preorder tree bits (0 = internal, 1 = leaf); leaves take the alphabet in order."""
    bits = _bits(shape)
    leaves, stack, pos = [], [""], 0
    while stack:
        code = stack.pop()
        if pos >= len(bits) or len(code) > 64:
            raise ValueError("Huffman tree bits end early")
        bit, pos = bits[pos], pos + 1
        if bit:
            leaves.append(code)
        else:
            stack += [code + "1", code + "0"]           # the left subtree (0) is read first
    if pos != len(bits) or len(leaves) != len(alphabet) or len(leaves) < 2:
        raise ValueError(f"Huffman tree has {len(leaves)} leaves for {len(alphabet)} characters "
                         f"({pos} of {len(bits)} bits used)")
    return dict(zip(leaves, alphabet))


def decode_name(code: bytes, codes: dict[str, str]) -> str:
    out, cur = [], ""
    for b in _bits(code):
        cur += "1" if b else "0"
        if cur in codes:
            out.append(codes[cur])
            cur = ""
    if cur:
        raise ValueError(f"name code {code.hex()} ends inside a character")
    return "".join(out)


def _u64(buf: bytes, off: int) -> tuple[int, int]:
    if off + 8 > len(buf):
        raise ValueError("PathTree ends early")
    return struct.unpack_from("<Q", buf, off)[0], off + 8


def path_tree(path_tree_bytes: bytes, alphabet: str) -> list[tuple[str, ...]]:
    """The file paths (tuples of node names from the root) of a PathTree, leaves in preorder."""
    n, off = _u64(path_tree_bytes, 0)
    try:
        dec = zlib.decompress(path_tree_bytes[off:])
    except zlib.error as e:
        raise ValueError(f"PathTree is not a zlib stream ({e})") from e
    if len(dec) != n:
        raise ValueError(f"PathTree inflates to {len(dec)} bytes, header says {n}")
    k, off = _u64(dec, 0)
    codes = huffman_codes(dec[off:off + k], alphabet)
    off += k
    n_flags, off = _u64(dec, off)
    flags = dec[off:off + n_flags]
    off += n_flags
    n_nodes, off = _u64(dec, off)
    if n_nodes != n_flags or len(flags) != n_flags:
        raise ValueError(f"PathTree has {n_flags} node flags for {n_nodes} nodes")
    names = []
    for _ in range(n_nodes + 1):                         # the root's record comes first
        if off >= len(dec):
            raise ValueError("PathTree names end early")
        ln = dec[off]
        names.append(decode_name(dec[off + 1:off + 1 + ln], codes))
        off += 1 + ln
    leaves, stack = [], []                               # stack: (name, flags) of the open folders below the root
    for i, f in enumerate(flags):
        if f > 3:
            raise ValueError(f"PathTree node flag {f} not understood")
        node = (names[0], *(s for s, _ in stack), names[i + 1])
        if f & 1:                                        # a folder: the next node is its first child
            stack.append((names[i + 1], f))
            continue
        leaves.append(node)
        if f & 2:                                        # the next node is its sibling
            continue
        while True:                                      # last child: close folders up to one with a next sibling
            if not stack:
                if i != len(flags) - 1:
                    raise ValueError("PathTree nodes follow the end of the tree")
                break
            if stack.pop()[1] & 2:
                break
    if stack:
        raise ValueError("PathTree ends inside a folder")
    return leaves


def datastore_files(path: Path) -> list[tuple[tuple[str, ...], int]]:
    """[(path components from the root, byte size)] of the ImageDatastore saved in a MAT file, in datastore order."""
    _, ss = read_mat(path)
    sets = _filesets([value for _, value in ss]) if ss is not None else []
    if len(sets) != 1:
        raise ValueError(f"{Path(path).name}: {len(sets)} datastore file sets found (expected 1)")
    fs = sets[0]
    shuffled = fs.get("ShuffledIndices")
    if isinstance(shuffled, np.ndarray) and shuffled.size:
        raise ValueError(f"{Path(path).name}: shuffled datastore (file order differs from the path tree)")
    n_files = int(np.asarray(fs["NumFiles"]).ravel()[0])
    sizes = [int(x) for x in np.asarray(fs["FileSizes"]).ravel(order="F")]
    if not isinstance(fs["StringTree"], str) or not isinstance(fs["PathTree"], np.ndarray) or \
            fs["PathTree"].dtype != np.uint8:
        raise ValueError(f"{Path(path).name}: StringTree / PathTree of an unexpected type")
    files = path_tree(fs["PathTree"].ravel(order="F").tobytes(), fs["StringTree"])
    if not (len(files) == n_files == len(sizes)):
        raise ValueError(f"{Path(path).name}: {len(files)} paths, {len(sizes)} sizes, NumFiles {n_files}")
    return list(zip(files, sizes))
