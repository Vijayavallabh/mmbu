"""data_engine.adapters.custom.matlab_imds: the file list of a MATLAB ImageDatastore MAT file, on synthetic files
written here in the R2019b layout (MCOS subsystem, CompressedFileSet with a Huffman-coded path tree). write_imds_mat
is also used by tests/test_sars_cov2_ct_adapter.py."""
import heapq
import struct
import zlib
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from data_engine.adapters.custom import matlab_imds as M

ROOT = ("", "\\\\", "srv", "SARS-Cov-2")


# ---- a minimal MAT v5 writer (little endian) --------------------------------------------------------------------
def _el(t: int, data: bytes) -> bytes:
    return struct.pack("<II", t, len(data)) + data + b"\0" * ((8 - len(data) % 8) % 8)


def _matrix(cls: int, dims, body: bytes, name: str = "") -> bytes:
    head = _el(6, struct.pack("<II", cls, 0)) + _el(5, struct.pack(f"<{len(dims)}i", *dims)) + _el(1, name.encode())
    return _el(14, head + body)


def _double(values, dims=None) -> bytes:
    arr = np.asarray(values, dtype="<f8").ravel()
    return _matrix(6, dims or [arr.size, 1], _el(9, arr.tobytes()))


def _uint(data: bytes, cls: int = 9, mi: int = 2, dims=None, name: str = "") -> bytes:
    width = {2: 1, 6: 4}[mi]
    return _matrix(cls, dims or [len(data) // width, 1], _el(mi, data), name)


def _char(s: str) -> bytes:
    return _matrix(4, [1, len(s)], _el(4, s.encode("utf-16-le")))


def _cell(items) -> bytes:
    return _matrix(1, [len(items), 1], b"".join(items))


def _struct(fields: dict) -> bytes:
    names = b"".join(k.encode().ljust(32, b"\0") for k in fields)
    return _matrix(2, [1, 1], _el(5, struct.pack("<i", 32)) + _el(1, names) + b"".join(fields.values()))


def _opaque(system: str, cls_name: str, content: bytes, name: str = "") -> bytes:
    head = _el(6, struct.pack("<II", 17, 0)) + _el(1, name.encode()) + _el(1, system.encode()) + _el(1, cls_name.encode())
    return _el(14, head + content)


def bit_string(bits) -> bytes:
    """Bits LSB first in len // 8 + 1 bytes, then the number of bits used in the last of them."""
    data = bytearray(len(bits) // 8 + 1)
    for i, b in enumerate(bits):
        if b:
            data[i // 8] |= 1 << (i % 8)
    return bytes(data) + bytes([len(bits) % 8])


def _huffman(names) -> tuple[bytes, str, dict]:
    freq = Counter(ch for n in names for ch in n)
    heap = [(c, i, ch) for i, (ch, c) in enumerate(sorted(freq.items()))]
    heapq.heapify(heap)
    k = len(heap)
    while len(heap) > 1:
        c1, _, a = heapq.heappop(heap)
        c2, _, b = heapq.heappop(heap)
        heapq.heappush(heap, (c1 + c2, k, (a, b)))
        k += 1
    shape, alphabet, codes = [], [], {}

    def walk(node, code):
        if isinstance(node, str):
            shape.append(1)
            alphabet.append(node)
            codes[node] = code
            return
        shape.append(0)
        walk(node[0], code + "0")
        walk(node[1], code + "1")
    walk(heap[0][2], "")
    return bit_string(shape), "".join(alphabet), codes


def path_tree_bytes(paths, trailer: bytes = b"\x01\x01\x00\x02") -> tuple[bytes, str]:
    """(PathTree, StringTree) of the given paths (tuples from the root; leaves in the given order, grouped by folder)."""
    tree: dict = {}
    for p in paths:
        node = tree
        for comp in p[1:]:
            node = node.setdefault(comp, {})
    names, flags = [paths[0][0]], []

    def walk(children):
        items = list(children.items())
        for j, (nm, sub) in enumerate(items):
            names.append(nm)
            flags.append((1 if sub else 0) | (2 if j < len(items) - 1 else 0))
            if sub:
                walk(sub)
    walk(tree)
    shape, alphabet, codes = _huffman(names[1:] + [names[0]])
    records = [bytes([len(c)]) + c for c in
               (bit_string([int(b) for ch in nm for b in codes[ch]]) if nm else b"" for nm in names)]
    dec = struct.pack("<Q", len(shape)) + shape + struct.pack("<Q", len(flags)) + bytes(flags) + \
        struct.pack("<Q", len(flags)) + b"".join(records) + trailer
    return struct.pack("<Q", len(dec)) + zlib.compress(dec), alphabet


def write_imds_mat(path: Path, files, var: str = "imdsTest", compress: bool = True, shuffled=None,
                   path_tree=None) -> None:
    """A MAT v5 file holding an ImageDatastore of files = [(path tuple from the root, byte size)], in that order."""
    paths = [tuple(p) for p, _ in files]
    pt, alphabet = path_tree or path_tree_bytes(paths)
    labels = bytes(1 if p[-2] == "0" else 2 for p in paths)
    shuffled_el = _double(shuffled) if shuffled else _double([], [0, 0])
    fileset = _struct({"OriginalFileSep": _char("\\"), "ShuffledIndices": shuffled_el,
                       "NumFiles": _double([len(files)], [1, 1]), "FileSizes": _double([s for _, s in files]),
                       "StringTree": _char(alphabet), "PathTree": _uint(pt),
                       "Frequencies": _double([1.0] * len(alphabet))})
    wrapper = _opaque("MCOS", "FileWrapper__", _cell([_uint(b"\x03\0\0\0" * 4), _el(14, b""), _double([1.0], [1, 1]),
                                                      _cell([_char("0"), _char("1")]), _uint(labels), fileset]))
    ss = b"\x00\x01IM" + b"\0" * 4 + _struct({"MCOS": wrapper})
    ss_el = _uint(ss, dims=[1, len(ss)])
    var_el = _opaque("MCOS", "matlab.io.datastore.ImageDatastore",
                     _uint(np.array([0xDD000000, 2, 1, 1, 1, 7], "<u4").tobytes(), cls=13, mi=6), name=var)
    header = b"MATLAB 5.0 MAT-file, Platform: PCWIN64, synthetic test file".ljust(116, b" ") + b"\0" * 8 + \
        struct.pack("<H", 0x0100) + b"IM"
    if compress:
        z = zlib.compress(ss_el)
        ss_el = struct.pack("<II", 15, len(z)) + z
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(header + var_el + ss_el)


FILES = [(ROOT + ("0", "Non-Covid (1).png"), 1000), (ROOT + ("0", "Non-Covid (10).png"), 2000),
         (ROOT + ("1", "Covid (1).png"), 3000), (ROOT + ("1", "Covid (2).png"), 4000),
         (ROOT + ("1", "Covid (99).png"), 5000)]


@pytest.mark.parametrize("compress", [True, False])
def test_round_trip_paths_and_sizes_in_datastore_order(tmp_path, compress):
    write_imds_mat(tmp_path / "imds.mat", FILES, compress=compress)
    assert M.datastore_files(tmp_path / "imds.mat") == FILES


def test_bit_strings_and_huffman_tree():
    assert M._bits(bit_string([1, 0, 1, 1, 0, 0, 0, 0, 1])) == [1, 0, 1, 1, 0, 0, 0, 0, 1]
    assert M._bits(bit_string([0] * 8)) == [0] * 8 and M._bits(b"") == []
    shape, alphabet, codes = _huffman(["Covid (1).png", "Non-Covid (12).png"])
    table = M.huffman_codes(shape, alphabet)
    assert {v: k for k, v in table.items()} == codes
    assert M.decode_name(bit_string([int(b) for ch in "Covid (21).png" for b in codes[ch]]), table) == "Covid (21).png"
    with pytest.raises(ValueError):
        M.huffman_codes(shape, alphabet[:-1])                          # one character short
    with pytest.raises(ValueError):
        M._bits(b"\xff\x09")                                             # 9 bits in the last byte
    longest = max(codes.values(), key=len)                               # a proper prefix of a prefix-free code
    with pytest.raises(ValueError, match="inside a character"):         # is never a code
        M.decode_name(bit_string([int(b) for b in longest[:-1]]), table)


def test_shuffled_or_inconsistent_datastores_are_refused(tmp_path):
    write_imds_mat(tmp_path / "s.mat", FILES, shuffled=[2, 1, 3, 5, 4])
    with pytest.raises(ValueError, match="shuffled"):
        M.datastore_files(tmp_path / "s.mat")
    pt, alphabet = path_tree_bytes([p for p, _ in FILES[:4]])           # the tree names 4 files, FileSizes 5
    write_imds_mat(tmp_path / "n.mat", FILES, path_tree=(pt, alphabet))
    with pytest.raises(ValueError, match="paths"):
        M.datastore_files(tmp_path / "n.mat")
    (tmp_path / "x.mat").write_bytes(b"not a mat file" * 20)
    with pytest.raises(ValueError, match="MAT v5"):
        M.datastore_files(tmp_path / "x.mat")


def test_bad_node_flags_and_truncated_trees_raise():
    paths = [p for p, _ in FILES]
    pt, alphabet = path_tree_bytes(paths)
    dec = bytearray(zlib.decompress(pt[8:]))
    k = struct.unpack_from("<Q", dec, 0)[0]
    dec[8 + k + 8] = 4                                                   # first node flag: an unknown bit
    with pytest.raises(ValueError, match="flag"):
        M.path_tree(struct.pack("<Q", len(dec)) + zlib.compress(bytes(dec)), alphabet)
    with pytest.raises(ValueError):
        M.path_tree(pt[:-6], alphabet)                                   # cut zlib stream
    assert M.path_tree(pt, alphabet) == paths
