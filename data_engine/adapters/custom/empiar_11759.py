"""EMPIAR-11759 adapter (registry entry empiar_11759, download_group empiar_11759).

Layout (verified 2026-10-04): the EMPIAR HTTPS mirror was crawled to <raw>/_downloads/data/: 16 Gatan DM3 files
F57-8_test1_3VBSED_slice_0000-0015.dm3, each holding one 5496 x 5500 uint8 image (ImageList calibration 0.007998 um/px,
i.e. the deposited 8 nm/px; sections 50 nm apart, so the whole stack is only 0.8 um deep), plus the TrakEM2 project
F57-8_test1.xml.gz and the trakem2.* folder (alignment features, point matches, mipmaps), which are ignored ('test1' is
the depositor's acquisition name, not a split). The DM3 slices are the unaligned acquisitions (TrakEM2 patches: o_width
5496, o_height 5500, small affine corrections; the registry's 5628 x 5632 was presumably the aligned canvas). Every slice
is filled with tissue (pigment epithelium with melanosomes, photoreceptors, nuclei); there is no empty background.
Intensities are low-contrast (about 35-135, std about 10), so each slice is linearly windowed to its own
`window_percentiles` before cropping.

No official split and one case: every crop is official 'train', the group is the volume (adapter_args group_from) and
holdout_frac is 0 (split.use is [train]). Labels: the entry's single 'specimen' native for every crop.

Crops: for each `tiles` spec {size, step}, a size x size grid evenly spanning the slice (1 + round((side - size) / step)
positions per axis). Because neighbouring sections are near-duplicates, each grid position is cut from ONE slice,
taken round-robin over the 16 slices, so no xy position repeats through z. `overview_slices` also yield the whole slice
downsampled to `overview_max_side`. Crops are written once to <raw>/_derived/<tag>/ (tag = the window percentiles).
"""
from __future__ import annotations

import os
import re
import struct
from collections import defaultdict
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image

from data_engine.adapters.core import AdapterError, Context

# DigitalMicrograph tag encodings (DM3 = version 3): simple type code -> (struct char, numpy dtype)
_SIMPLE = {2: ("h", "i2"), 3: ("i", "i4"), 4: ("H", "u2"), 5: ("I", "u4"), 6: ("f", "f4"), 7: ("d", "f8"),
           8: ("?", "u1"), 9: ("b", "i1"), 10: ("B", "u1"), 11: ("q", "i8"), 12: ("Q", "u8")}
# ImageData/DataType -> numpy dtype (Gatan DigitalMicrograph image data types)
_IMAGE_DTYPE = {1: "i2", 2: "f4", 6: "u1", 7: "i4", 9: "i1", 10: "u2", 11: "u4", 12: "f8"}


class LazyArray:
    """An array tag that is not read while parsing: byte offset, numpy dtype (with byte order) and length."""

    def __init__(self, offset: int, dtype: np.dtype, count: int):
        self.offset, self.dtype, self.count = offset, dtype, count


class DM3:
    """Minimal Gatan DM3 reader: parses the tag tree (big-endian structure, data in the header's byte order) and
    returns the largest image of ImageList (the first ImageList entry is normally the thumbnail)."""

    def __init__(self, path):
        self.path = Path(path)
        with open(self.path, "rb") as f:
            self.f = f
            version, _, order = struct.unpack(">III", f.read(12))
            if version != 3:
                raise ValueError(f"{path}: DM version {version}, expected 3")
            self.e = "<" if order == 1 else ">"
            self.root = self._group()
        del self.f

    def _u32(self) -> int:
        return struct.unpack(">I", self.f.read(4))[0]

    def _group(self) -> list:
        self.f.read(2)                                          # is_sorted, is_open
        out = []
        for _ in range(self._u32()):
            typ = self.f.read(1)[0]
            label = self.f.read(struct.unpack(">H", self.f.read(2))[0]).decode("latin-1")
            if typ == 20:
                out.append((label, self._group()))
            elif typ == 21:
                if self.f.read(4) != b"%%%%":
                    raise ValueError(f"{self.path}: bad tag delimiter at {label!r}")
                n = self._u32()
                info = struct.unpack(f">{n}I", self.f.read(4 * n))
                out.append((label, self._data(info)))
            else:
                raise ValueError(f"{self.path}: unknown tag type {typ} at {label!r}")
        return out

    def _simple(self, t: int):
        ch, _ = _SIMPLE[t]
        return struct.unpack(self.e + ch, self.f.read(struct.calcsize(ch)))[0]

    def _data(self, info: tuple):
        t = info[0]
        if t in _SIMPLE:
            return self._simple(t)
        if t == 18:                                             # string
            return self.f.read(info[1]).decode("latin-1")
        if t == 15:                                             # struct: [15, name_len, n, (name_len, type) * n]
            return tuple(self._simple(info[4 + 2 * i]) for i in range(info[2]))
        if t == 20:
            elem = info[1]
            if elem == 15:                                      # array of structs: [20, 15, name_len, n, pairs, length]
                types = [info[5 + 2 * i] for i in range(info[3])]
                size = sum(struct.calcsize(_SIMPLE[x][0]) for x in types)
                self.f.seek(size * info[-1], 1)
                return None
            if elem in _SIMPLE:                                 # array of simple values: [20, type, length]
                dt = np.dtype(self.e + _SIMPLE[elem][1])
                arr = LazyArray(self.f.tell(), dt, info[2])
                self.f.seek(dt.itemsize * info[2], 1)
                return arr
        raise ValueError(f"{self.path}: unsupported tag encoding {info}")

    @staticmethod
    def find(group: list, key: str):
        for label, value in group:
            if label == key:
                return value
        return None

    def images(self) -> list[dict]:
        out = []
        for _, item in self.find(self.root, "ImageList") or []:
            data = self.find(item, "ImageData") if isinstance(item, list) else None
            if not data:
                continue
            arr, dims = self.find(data, "Data"), [v for _, v in self.find(data, "Dimensions") or []]
            dtype = _IMAGE_DTYPE.get(self.find(data, "DataType"))
            if isinstance(arr, LazyArray) and dtype and len(dims) == 2 and arr.count == dims[0] * dims[1]:
                out.append({"array": arr, "width": int(dims[0]), "height": int(dims[1]), "dtype": dtype})
        return out

    def image(self) -> np.ndarray:
        """Largest 2D image as a (height, width) array; DM stores x fastest, Dimensions = (width, height)."""
        imgs = self.images()
        if not imgs:
            raise ValueError(f"{self.path}: no 2D image in ImageList")
        im = max(imgs, key=lambda d: d["width"] * d["height"])
        a = im["array"]
        data = np.fromfile(self.path, dtype=a.dtype, count=a.count, offset=a.offset)
        return data.reshape(im["height"], im["width"])


# ---- adapter ---------------------------------------------------------------------------------------------------
SLICE = re.compile(r"_slice_(?P<z>\d+)\.dm3$")


def positions(side: int, size: int, step: int) -> list[int]:
    """Evenly spaced crop offsets covering [0, side): 1 + round((side - size) / step) of them (centred when one)."""
    if size >= side:
        return [0]
    n = 1 + round((side - size) / step)
    if n == 1:
        return [(side - size) // 2]
    return [round(i * (side - size) / (n - 1)) for i in range(n)]


def window(a: np.ndarray, lo_pct: float, hi_pct: float) -> np.ndarray:
    lo, hi = np.percentile(a[::4, ::4], [lo_pct, hi_pct])
    hi = hi if hi > lo else lo + 1.0
    return (np.clip((a.astype(np.float32) - lo) / (hi - lo), 0, 1) * 255).round().astype(np.uint8)


def save(img: Image.Image, path: Path) -> None:
    tmp = path.with_name(f".{path.stem}.{os.getpid()}.tmp.png")
    img.save(tmp)
    tmp.replace(path)


def single_label(ctx: Context) -> str:
    natives = [lab["native"] for lab in ctx.entry["labels"]]
    if len(natives) != 1:
        raise AdapterError(f"{ctx.entry['id']}: expected one specimen label, got {natives}")
    return natives[0]


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    label = single_label(ctx)
    files = ctx.glob(a["slices_glob"])
    if not files:
        raise AdapterError(f"{ctx.entry['id']}: no slices match {a['slices_glob']!r} under {ctx.raw}")
    zs = []
    for f in files:
        m = SLICE.search(f.name)
        if not m:
            raise AdapterError(f"{ctx.entry['id']}: unexpected slice name {f.name}")
        zs.append(int(m["z"]))
    lo_pct, hi_pct = (float(v) for v in a.get("window_percentiles", [0.5, 99.5]))
    out = ctx.raw / "_derived" / f"crops_w{lo_pct:g}-{hi_pct:g}"
    out.mkdir(parents=True, exist_ok=True)
    width, height = (int(v) for v in a["slice_size"])          # checked against every slice that is read

    # plan: slice index -> [(tag, box (x, y, size) or None for the overview, stored max side)]
    plan: dict[int, list] = defaultdict(list)
    k = 0
    for spec in a.get("tiles") or []:
        size, step = int(spec["size"]), int(spec["step"])
        for y in positions(height, size, step):
            for x in positions(width, size, step):
                plan[k % len(files)].append((f"t{size}_x{x:04d}_y{y:04d}", (x, y, size), None))
                k += 1
    for z in a.get("overview_slices") or []:
        if z not in zs:
            raise AdapterError(f"{ctx.entry['id']}: overview slice {z} not present")
        plan[zs.index(z)].append(("overview", None, int(a.get("overview_max_side", 2048))))

    for i in sorted(plan):
        f = files[i]
        rel_file = f.relative_to(ctx.raw).as_posix()
        split = ctx.official_split(rel_file)
        if not ctx.usable(split):                               # no official split: always 'train'
            continue
        items = [(tag, box, ms, out / f"{f.stem}_{tag}.png") for tag, box, ms in plan[i]]
        img8 = None
        if not all(p.exists() for *_, p in items):
            arr = DM3(f).image()
            if arr.shape != (height, width):
                raise AdapterError(f"{rel_file}: image {arr.shape[::-1]} != slice_size {width}x{height}")
            img8 = window(arr, lo_pct, hi_pct)
        for tag, box, max_side, path in items:
            if box is not None:
                x, y, size = box
                if img8 is not None and not path.exists():
                    save(Image.fromarray(np.ascontiguousarray(img8[y:y + size, x:x + size])), path)
                w = h = size
            else:
                s = min(1.0, max_side / max(width, height))
                w, h = max(1, round(width * s)), max(1, round(height * s))
                if img8 is not None and not path.exists():
                    save(Image.fromarray(img8).resize((w, h), Image.LANCZOS), path)
            ctx.stats[f"view:{tag.split('_')[0]}"] += 1
            yield ctx.record(path, f"{rel_file}#{tag}", split, labels=[label], size=[w, h])
