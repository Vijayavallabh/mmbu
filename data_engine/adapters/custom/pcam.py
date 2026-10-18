"""PatchCamelyon adapter (registry entry pcam, download_group pcam).

Layout (verified 2026-10-11): <raw>/_downloads/camelyonpatch_level_2_split_{train,valid}_{x,y}.h5.gz and
camelyonpatch_level_2_split_{train,valid}_meta.csv. The downloader does not unpack .gz files, and the test files were
never downloaded (the adapter names only the train and valid files, so test patches cannot be read).
The HDF5 files use h5py's default format: superblock v0 and one uint8 dataset in the root group, without filters.
  - y: contiguous, shape (N, 1, 1, 1).
  - x: chunked, shape (N, 96, 96, 3), 32 patches per chunk.
  - N = 262,144 train / 32,768 valid; y is balanced 50/50 in both.
Row i of the meta CSV (',coord_y,coord_x,tumor_patch,center_tumor_patch,wsi') describes patch i. center_tumor_patch
equals (y == 1) for every patch; tumor_patch is ignored (registry). Positives come only from tumour slides (88 of 216
train and 22 of 54 valid slides; up to 3,146 positives on one slide).

Selection:
  - Rows that repeat an earlier row's (wsi, coord_y, coord_x) are skipped (skip:duplicate_coordinates). There are
    42,117 in train and 4,660 in valid, and they carry the same label and the same pixels.
  - Patches of one slide overlap and are near-redundant, so at most max_per_slide_label patches (64) are kept per
    (slide, label). They are the first ones in sha1('<wsi>:<coord_y>:<coord_x>') order (skip:slide_label_cap).
  - max_per_slide_label: null keeps every patch.
The registry task is grounded_box: the label holds only for the central 32 x 32 px square, so every record carries the
one box box_xywh = [32, 32, 32, 32] with box_label '1' or '0' (the y value) and NO image-level labels. The label can
therefore never be posed for the whole patch. Group = meta column 'wsi' (slide), and the holdout is drawn by slide.

Images: a selected patch is written once to <raw>/_derived/<train|valid>/<index>.png (96 x 96 RGB). Only when some are
missing is the x file gunzipped to <raw>/_derived/tmp/ (7.25 GB train / 0.91 GB valid; refused if /home would drop below
300 GB free). It is read through mmap with the minimal reader below and deleted afterwards (keep_decompressed: true keeps
it).
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import mmap
import os
import shutil
import struct
from collections import defaultdict
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image

from data_engine.adapters.core import AdapterError, Context

SIG = b"\x89HDF\r\n\x1a\n"
MIN_FREE_BYTES = 300 * 10**9
FILES = {"train": "camelyonpatch_level_2_split_train", "val": "camelyonpatch_level_2_split_valid"}


class H5Lite:
    """Read-only access to h5py-default HDF5 files: superblock v0 (8-byte offsets), version-1 object headers, a root
    symbol-table group, fixed-point datasets with a v3 layout message (contiguous, or chunked without filters)."""

    def __init__(self, buf):
        if bytes(buf[:8]) != SIG or buf[8] != 0 or buf[13] != 8 or buf[14] != 8:
            raise AdapterError("not an HDF5 file with superblock v0 and 8-byte offsets")
        self.buf = buf
        self.base = struct.unpack_from("<Q", buf, 24)[0]
        self.root = struct.unpack_from("<Q", buf, 64)[0]              # root group symbol-table entry -> object header

    def _bytes(self, addr: int, n: int) -> bytes:
        return bytes(self.buf[self.base + addr:self.base + addr + n])

    def _messages(self, addr: int) -> list[tuple[int, bytes]]:
        b, a = self.buf, self.base + addr
        if b[a] != 1:
            raise AdapterError(f"object header version {b[a]} unsupported")
        n = struct.unpack_from("<H", b, a + 2)[0]
        blocks, out = [(a + 16, struct.unpack_from("<I", b, a + 8)[0])], []
        while blocks and len(out) < n:
            p, length = blocks.pop(0)
            end = p + length
            while p + 8 <= end and len(out) < n:
                mtype, size, flags = struct.unpack_from("<HHB", b, p)
                data = bytes(b[p + 8:p + 8 + size])
                if flags & 0x02 and mtype in (0x01, 0x03, 0x08, 0x0B):
                    raise AdapterError("shared object header messages unsupported")
                if mtype == 0x10:                                          # continuation block
                    caddr, clen = struct.unpack_from("<QQ", data)
                    blocks.append((self.base + caddr, clen))
                out.append((mtype, data))
                p += 8 + size
        return out

    def _btree_leaves(self, addr: int, key_size: int) -> list[tuple[bytes, int]]:
        if self._bytes(addr, 4) != b"TREE":
            raise AdapterError("bad B-tree node")
        a = self.base + addr
        level, used = self.buf[a + 5], struct.unpack_from("<H", self.buf, a + 6)[0]
        p, out = a + 24, []
        for _ in range(used):
            key = bytes(self.buf[p:p + key_size])
            child = struct.unpack_from("<Q", self.buf, p + key_size)[0]
            p += key_size + 8
            out += self._btree_leaves(child, key_size) if level > 0 else [(key, child)]
        return out

    def members(self) -> dict[str, int]:
        msg = next((d for t, d in self._messages(self.root) if t == 0x11), None)
        if msg is None:
            raise AdapterError("root group has no symbol table message")
        btree, heap = struct.unpack_from("<QQ", msg)
        if self._bytes(heap, 4) != b"HEAP":
            raise AdapterError("bad local heap")
        seg = struct.unpack_from("<Q", self.buf, self.base + heap + 24)[0]
        out = {}
        for _, snod in self._btree_leaves(btree, 8):
            if self._bytes(snod, 4) != b"SNOD":
                raise AdapterError("bad symbol table node")
            s = self.base + snod
            for i in range(struct.unpack_from("<H", self.buf, s + 6)[0]):
                name_off, obj = struct.unpack_from("<QQ", self.buf, s + 8 + 40 * i)
                raw = self._bytes(seg + name_off, 256)
                out[raw[:raw.index(b"\0")].decode()] = obj
        return out

    def dataset(self, name: str) -> dict:
        """{'dims', 'kind': 'contiguous', 'addr', 'size'} or {'dims', 'kind': 'chunked', 'chunk', 'chunks': {offsets: addr}}
        for a uint8 dataset of the root group."""
        members = self.members()
        if name not in members:
            raise AdapterError(f"no dataset {name!r} (have {sorted(members)})")
        msgs = self._messages(members[name])
        get = lambda t: next((d for mt, d in msgs if mt == t), None)       # noqa: E731
        space, dtype_msg, layout = get(0x01), get(0x03), get(0x08)
        if space is None or dtype_msg is None or layout is None:
            raise AdapterError(f"{name}: not a dataset")
        if get(0x0B) is not None:
            raise AdapterError(f"{name}: filtered (compressed) datasets unsupported")
        if dtype_msg[0] & 0x0F != 0 or struct.unpack_from("<I", dtype_msg, 4)[0] != 1:
            raise AdapterError(f"{name}: expected a 1-byte integer dataset")
        dims = struct.unpack_from(f"<{space[1]}Q", space, 8 if space[0] == 1 else 4)
        if layout[0] != 3:
            raise AdapterError(f"{name}: layout message version {layout[0]} unsupported")
        if layout[1] == 1:
            addr, size = struct.unpack_from("<QQ", layout, 2)
            return {"dims": dims, "kind": "contiguous", "addr": addr, "size": size}
        if layout[1] != 2:
            raise AdapterError(f"{name}: layout class {layout[1]} unsupported")
        nd = layout[2]
        cdims = struct.unpack_from(f"<{nd}I", layout, 11)[:-1]
        chunks = {}
        for key, caddr in self._btree_leaves(struct.unpack_from("<Q", layout, 3)[0], 8 + 8 * nd):
            csize, fmask = struct.unpack_from("<II", key)
            chunks[struct.unpack_from(f"<{nd}Q", key, 8)[:-1]] = caddr
        return {"dims": dims, "kind": "chunked", "chunk": tuple(cdims), "chunks": chunks}

    def read_contiguous(self, name: str) -> np.ndarray:
        d = self.dataset(name)
        if d["kind"] != "contiguous":
            raise AdapterError(f"{name}: not contiguous")
        return np.frombuffer(self._bytes(d["addr"], d["size"]), np.uint8).reshape(d["dims"])


class PatchReader:
    """Patch i of a chunked (N, H, W, C) uint8 dataset whose chunks hold whole patches."""

    def __init__(self, h5: H5Lite, name: str):
        d = h5.dataset(name)
        if d["kind"] != "chunked" or any(c != s for c, s in zip(d["chunk"][1:], d["dims"][1:])):
            raise AdapterError(f"{name}: expected chunks of whole patches, got {d.get('chunk')} for {d['dims']}")
        self.h5, self.dims, self.per_chunk, self.chunks = h5, d["dims"], d["chunk"][0], d["chunks"]
        self.patch_bytes = int(np.prod(self.dims[1:]))

    def __len__(self) -> int:
        return self.dims[0]

    def __getitem__(self, i: int) -> np.ndarray:
        k, j = divmod(int(i), self.per_chunk)
        addr = self.chunks[(k * self.per_chunk,) + (0,) * (len(self.dims) - 1)]
        raw = self.h5._bytes(addr + j * self.patch_bytes, self.patch_bytes)
        return np.frombuffer(raw, np.uint8).reshape(self.dims[1:])


def read_labels(path: Path) -> np.ndarray:
    return H5Lite(gzip.decompress(path.read_bytes())).read_contiguous("y").ravel()


def read_meta(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    for i, r in enumerate(rows):
        if int(r[""]) != i:
            raise AdapterError(f"{path.name}: row {i} has index {r['']}")
    return rows


def select(ctx: Context, rows: list[dict], y: np.ndarray) -> list[int]:
    """Indices kept: first row per (wsi, coord), then at most max_per_slide_label per (wsi, label) in hash order."""
    cap = ctx.args.get("max_per_slide_label", 64)
    seen: set[tuple[str, str, str]] = set()
    by_slide_label: dict[tuple[str, int], list[tuple[str, int]]] = defaultdict(list)
    for i, r in enumerate(rows):
        key = (r["wsi"], r["coord_y"], r["coord_x"])
        if key in seen:
            ctx.stats["skip:duplicate_coordinates"] += 1
            continue
        seen.add(key)
        if (r["center_tumor_patch"] == "True") != bool(y[i]):
            ctx.stats["skip:label_meta_mismatch"] += 1
            continue
        h = hashlib.sha1(f"{r['wsi']}:{r['coord_y']}:{r['coord_x']}".encode()).hexdigest()
        by_slide_label[(r["wsi"], int(y[i]))].append((h, i))
    keep = []
    for key in sorted(by_slide_label):
        cand = sorted(by_slide_label[key])
        if cap is not None and len(cand) > int(cap):
            ctx.stats["skip:slide_label_cap"] += len(cand) - int(cap)
            cand = cand[:int(cap)]
        keep += [i for _, i in cand]
    return sorted(keep)


def _gunzip(src: Path, dst: Path, need: int) -> None:
    """Stream-decompress src to dst; need = expected uncompressed bytes (gzip's ISIZE wraps above 4 GiB)."""
    if shutil.disk_usage(dst.parent).free - need < MIN_FREE_BYTES:
        raise AdapterError(f"gunzip of {src.name} would leave /home below {MIN_FREE_BYTES // 10**9} GB free")
    tmp = dst.with_name(dst.name + ".part")
    with gzip.open(src, "rb") as fin, open(tmp, "wb") as fout:
        shutil.copyfileobj(fin, fout, 16 << 20)
    tmp.replace(dst)


def write_patches(ctx: Context, stem: str, todo: dict[int, Path], n_patches: int) -> None:
    tmp_dir = ctx.raw / "_derived" / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    h5_path = tmp_dir / f"{stem}_x.h5"
    if not h5_path.exists():
        _gunzip(ctx.raw / "_downloads" / f"{stem}_x.h5.gz", h5_path, n_patches * 96 * 96 * 3 + (64 << 20))
        ctx.stats["gunzipped_x_files"] += 1
    try:
        with open(h5_path, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
            reader = PatchReader(H5Lite(mm), "x")
            for i, dst in sorted(todo.items()):
                dst.parent.mkdir(parents=True, exist_ok=True)
                part = dst.with_name(f"{dst.stem}.{os.getpid()}.tmp.png")
                Image.fromarray(np.array(reader[i])).save(part)
                part.replace(dst)
            ctx.stats["patches_written"] += len(todo)
    finally:
        if not ctx.args.get("keep_decompressed"):
            h5_path.unlink(missing_ok=True)


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    box = [float(v) for v in a.get("box_xywh", [32, 32, 32, 32])]
    files = {split: stem for split, stem in (a.get("file_stems") or FILES).items()}
    for split, stem in files.items():
        if not ctx.usable(split):                                          # only 'train' and 'val' stems are configured
            continue
        dl = ctx.raw / "_downloads"
        y = read_labels(dl / f"{stem}_y.h5.gz")
        rows = read_meta(dl / f"{stem}_meta.csv")
        if len(rows) != len(y):
            raise AdapterError(f"{stem}: {len(rows)} meta rows but {len(y)} labels")
        keep = select(ctx, rows, y)
        out_dir = ctx.raw / "_derived" / stem.rsplit("_", 1)[-1]
        paths = {i: out_dir / f"{i:06d}.png" for i in keep}
        todo = {i: p for i, p in paths.items() if not p.exists()}
        if todo:
            write_patches(ctx, stem, todo, len(rows))
        for i in keep:
            r = rows[i]
            native = ctx.map_value(str(int(y[i])))
            if native is None:
                continue
            rel = f"_downloads/{stem}_x.h5.gz#{i}"
            yield ctx.record(paths[i], rel, split, labels=[], boxes=[list(box)], box_labels=[native], count=None,
                             size=[96, 96], group_override=r["wsi"], coord_yx=[int(r["coord_y"]), int(r["coord_x"])])
