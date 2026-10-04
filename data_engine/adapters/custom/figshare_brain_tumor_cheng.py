"""Figshare brain tumor dataset adapter (Cheng et al.; registry entry figshare_brain_tumor_cheng).

Layout (verified 2026-10-04): <raw>/1.mat ... <raw>/3064.mat, one MATLAB v7.3 (HDF5) file per slice holding struct
cjdata {image (512x512 int16, a few 256x256), label (1 meningioma, 2 glioma, 3 pituitary tumor), PID (char),
tumorMask (logical), tumorBorder}; <raw>/_downloads/cvind.mat holds the patient-wise 5-fold index (one fold id per
slice, in file-number order). Registry split: folds 1-3 train, fold 4 val, fold 5 permanent test, so the fold is read
from cvind.mat and ctx.usable() is called BEFORE a slice file is opened (fold-5 files are never read).
v7.3 files are HDF5; h5py is not a project dependency, so a minimal reader for the subset these files use (superblock
v0, v1 object headers / B-trees, symbol-table groups, contiguous / compact / chunked layout, deflate + shuffle) is
included below. MATLAB stores arrays column-major, so every 2-D array is transposed back to MATLAB orientation.
Per usable slice one record: an 8-bit PNG (README conversion: per-slice min-max to 0-255) and a 0/1 label map in
<raw>/_derived/; one box around the whole tumor mask (registry: one tumor box per slice); group = cjdata.PID.
"""
from __future__ import annotations

import struct
import zlib
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image

from data_engine.adapters.core import AdapterError, Context

SIG = b"\x89HDF\r\n\x1a\n"


class H5:
    """Read-only access to numeric datasets of an old-format HDF5 file (as written by MATLAB -v7.3)."""

    def __init__(self, path: Path):
        self.buf = Path(path).read_bytes()
        off = 0
        while self.buf[off:off + 8] != SIG:
            off = 512 if off == 0 else off * 2
            if off >= len(self.buf):
                raise AdapterError(f"{path}: no HDF5 signature")
        b = self.buf
        if b[off + 8] != 0 or b[off + 13] != 8 or b[off + 14] != 8:
            raise AdapterError(f"{path}: unsupported HDF5 superblock (version {b[off + 8]})")
        self.base = struct.unpack_from("<Q", b, off + 24)[0]
        self.root = struct.unpack_from("<Q", b, off + 56 + 8)[0]      # root symbol-table entry: object header

    def _abs(self, addr: int) -> int:
        return self.base + addr

    def _messages(self, addr: int) -> list[tuple[int, bytes]]:
        b, a = self.buf, self._abs(addr)
        if b[a] != 1:
            raise AdapterError(f"object header version {b[a]} unsupported")
        n = struct.unpack_from("<H", b, a + 2)[0]
        blocks = [(a + 16, struct.unpack_from("<I", b, a + 8)[0])]
        msgs: list[tuple[int, bytes]] = []
        while blocks and len(msgs) < n:
            p, length = blocks.pop(0)
            end = p + length
            while p + 8 <= end and len(msgs) < n:
                mtype, msize, flags = struct.unpack_from("<HHB", b, p)
                data = b[p + 8:p + 8 + msize]
                if flags & 0x02 and mtype in (0x01, 0x03, 0x08, 0x0B):
                    raise AdapterError("shared object header messages unsupported")
                if mtype == 0x10:                                          # continuation block
                    caddr, clen = struct.unpack_from("<QQ", data)
                    blocks.append((self._abs(caddr), clen))
                msgs.append((mtype, data))
                p += 8 + msize
        return msgs

    def _btree_leaves(self, addr: int, key_size: int) -> list[tuple[bytes, int]]:
        b, a = self.buf, self._abs(addr)
        if b[a:a + 4] != b"TREE":
            raise AdapterError("bad B-tree node")
        level, used = b[a + 5], struct.unpack_from("<H", b, a + 6)[0]
        p, out = a + 24, []
        for _ in range(used):
            key = b[p:p + key_size]
            child = struct.unpack_from("<Q", b, p + key_size)[0]
            p += key_size + 8
            out += self._btree_leaves(child, key_size) if level > 0 else [(key, child)]
        return out

    def _members(self, addr: int) -> dict[str, int]:
        msg = next((d for t, d in self._messages(addr) if t == 0x11), None)
        if msg is None:
            raise AdapterError("not an old-style group (no symbol table message)")
        btree, heap = struct.unpack_from("<QQ", msg)
        h = self._abs(heap)
        if self.buf[h:h + 4] != b"HEAP":
            raise AdapterError("bad local heap")
        seg = self._abs(struct.unpack_from("<Q", self.buf, h + 24)[0])
        out = {}
        for _, snod in self._btree_leaves(btree, 8):
            s = self._abs(snod)
            if self.buf[s:s + 4] != b"SNOD":
                raise AdapterError("bad symbol table node")
            for i in range(struct.unpack_from("<H", self.buf, s + 6)[0]):
                name_off, obj = struct.unpack_from("<QQ", self.buf, s + 8 + 40 * i)
                name = self.buf[seg + name_off:self.buf.index(b"\0", seg + name_off)].decode()
                out[name] = obj
        return out

    def read(self, path: str) -> np.ndarray:
        """Dataset at 'group/name' as a numpy array in HDF5 (row-major) dimension order."""
        addr = self.root
        for part in path.strip("/").split("/"):
            members = self._members(addr)
            if part not in members:
                raise AdapterError(f"no member {part!r} (have {sorted(members)})")
            addr = members[part]
        msgs = self._messages(addr)
        get = lambda t: next((d for mt, d in msgs if mt == t), None)       # noqa: E731
        space, dtype_msg, layout, pipeline = get(0x01), get(0x03), get(0x08), get(0x0B)
        if space is None or dtype_msg is None or layout is None:
            raise AdapterError(f"{path}: not a dataset")
        rank = space[1]
        dims = struct.unpack_from(f"<{rank}Q", space, 8 if space[0] == 1 else 4)
        cls, bits, size = dtype_msg[0] & 0x0F, dtype_msg[1], struct.unpack_from("<I", dtype_msg, 4)[0]
        order = ">" if bits & 1 else "<"
        if cls == 0:
            dtype = np.dtype(f"{order}{'i' if bits & 0x08 else 'u'}{size}")
        elif cls == 1:
            dtype = np.dtype(f"{order}f{size}")
        else:
            raise AdapterError(f"{path}: datatype class {cls} unsupported")
        filters = _filters(pipeline) if pipeline is not None else []
        if layout[0] != 3:
            raise AdapterError(f"{path}: layout message version {layout[0]} unsupported")
        kind = layout[1]
        if kind == 0:                                                      # compact
            n = struct.unpack_from("<H", layout, 2)[0]
            return np.frombuffer(layout[4:4 + n], dtype).reshape(dims).copy()
        if kind == 1:                                                      # contiguous
            a, n = struct.unpack_from("<QQ", layout, 2)
            return np.frombuffer(self.buf[self._abs(a):self._abs(a) + n], dtype).reshape(dims).copy()
        nd = layout[2]
        btree = struct.unpack_from("<Q", layout, 3)[0]
        cdims = struct.unpack_from(f"<{nd}I", layout, 11)
        chunk_shape = tuple(cdims[:-1])
        out = np.zeros(dims, dtype)
        for key, caddr in self._btree_leaves(btree, 8 + 8 * nd):
            csize, fmask = struct.unpack_from("<II", key)
            offs = struct.unpack_from(f"<{nd}Q", key, 8)[:-1]
            raw = self.buf[self._abs(caddr):self._abs(caddr) + csize]
            for i in reversed(range(len(filters))):
                if fmask & (1 << i):
                    continue
                fid = filters[i]
                if fid == 1:
                    raw = zlib.decompress(raw)
                elif fid == 2:
                    k = len(raw) // dtype.itemsize
                    raw = np.frombuffer(raw[:k * dtype.itemsize], np.uint8).reshape(dtype.itemsize, k).T.tobytes()
                elif fid == 3:
                    raw = raw[:-4]
                else:
                    raise AdapterError(f"{path}: HDF5 filter {fid} unsupported")
            chunk = np.frombuffer(raw[:int(np.prod(chunk_shape)) * dtype.itemsize], dtype).reshape(chunk_shape)
            dst = tuple(slice(o, min(o + c, d)) for o, c, d in zip(offs, chunk_shape, dims))
            out[dst] = chunk[tuple(slice(0, s.stop - s.start) for s in dst)]
        return out


def _filters(data: bytes) -> list[int]:
    ver, n = data[0], data[1]
    p, out = (8 if ver == 1 else 2), []
    for _ in range(n):
        fid = struct.unpack_from("<H", data, p)[0]
        p += 2
        name_len = 0
        if ver == 1 or fid >= 256:
            name_len = struct.unpack_from("<H", data, p)[0]
            p += 2
        ncd = struct.unpack_from("<H", data, p + 2)[0]
        p += 4 + name_len + 4 * ncd
        if ver == 1 and ncd % 2:
            p += 4
        out.append(fid)
    return out


def read_cjdata(path: Path) -> dict:
    """One slice file -> {image (HxW), label (int), pid (str), mask (HxW bool)} in MATLAB orientation."""
    h = H5(path)
    pid = h.read("cjdata/PID").T.ravel()
    return {"image": h.read("cjdata/image").T, "label": int(round(float(h.read("cjdata/label").ravel()[0]))),
            "pid": "".join(chr(c) for c in pid if c), "mask": h.read("cjdata/tumorMask").T.astype(bool)}


def read_folds(path: Path) -> np.ndarray:
    """cvind.mat -> fold id per slice; index i is slice file (i + 1).mat."""
    return np.rint(H5(path).read("cvind").ravel()).astype(int)


def _to_uint8(img: np.ndarray) -> np.ndarray:
    """README conversion: im = uint8(255 / (max - min) * (im - min)), per slice."""
    x = img.astype(np.float64)
    lo, hi = float(x.min()), float(x.max())
    return np.zeros(x.shape, np.uint8) if hi <= lo else np.floor(255.0 / (hi - lo) * (x - lo) + 0.5).astype(np.uint8)


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    folds = read_folds(ctx.raw / a.get("cv_index_file", "_downloads/cvind.mat"))
    fold_split = {int(k): v for k, v in a["fold_split"].items()}
    out = ctx.raw / "_derived"
    out.mkdir(parents=True, exist_ok=True)
    for i, fold in enumerate(folds):
        n = i + 1
        rel = f"{n}.mat"
        split = fold_split.get(int(fold), "unknown")
        if not ctx.usable(split):                                          # decided before the file is opened
            continue
        path = ctx.raw / rel
        if not path.exists():
            ctx.stats["skip:missing_slice"] += 1
            continue
        ipath, mpath = out / f"{n}.png", out / f"{n}_mask.png"
        d = read_cjdata(path)
        if d["mask"].shape != d["image"].shape:
            ctx.stats["skip:mask_size_mismatch"] += 1
            continue
        if not ipath.exists():
            Image.fromarray(_to_uint8(d["image"])).save(ipath)
        if not mpath.exists():
            Image.fromarray(d["mask"].astype(np.uint8)).save(mpath)
        ys, xs = np.nonzero(d["mask"])
        if len(xs) < int(a.get("min_area", 16)):
            ctx.stats["skip:empty_mask"] += 1
            continue
        if not d["pid"]:                                                   # never fall back to per-slice groups
            ctx.stats["skip:no_pid"] += 1
            continue
        native = str(d["label"])
        box = [float(xs.min()), float(ys.min()), float(xs.max() - xs.min() + 1), float(ys.max() - ys.min() + 1)]
        h, w = d["image"].shape
        yield ctx.record(ipath, rel, split, labels=[native], boxes=[box], box_labels=[native], mask=str(mpath),
                         mask_values={"1": native}, mask_labels=[native], count=None, size=[int(w), int(h)],
                         group_override=d["pid"], fold=int(fold))
