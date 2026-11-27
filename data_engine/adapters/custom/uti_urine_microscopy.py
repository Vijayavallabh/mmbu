"""Clinical urine microscopy for urinary tract infections adapter (registry uti_urine_microscopy; download_group
uti_urine_microscopy).

Layout (verified 2026-11-27 on ds1.zip, Rodare record 2563: 900 file members below train/, validation/ and test/, each
with img/cls/, bin_mask/cls/ and mult_mask/cls/ holding 0001.tif .. 0100.tif. The paper's random 100 / 100 / 100
technical-validation split is therefore published as folders, contrary to the record description; the
fetch_config uti_urine_microscopy.extract guards wrote train/ only (300 members) and never wrote the 600 validation and
test members), below <raw>/train/ (adapter_args.root):
  img/cls/<nnnn>.tif        100 brightfield images, 1392 x 1040, uncompressed 16-bit-per-sample RGB TIFF (one strip)
  mult_mask/cls/<nnnn>.tif  100 label maps, 8-bit grey, 1392 x 1040, values 0..7 (0 = background, adapter_args.mask_values)
  bin_mask/cls/<nnnn>.tif   100 binary masks (0 / 255), equal to mult_mask > 0 on every image (checked; not read here)
A validation/ or test/ folder (or anything else) next to train/ raises before anything is listed (names only); every
image below train/ is official 'train', decided from the folder before any file is opened. The three folders must hold
the same file names, numbered 0001..expected_images.

Reading: the samples are read straight from the TIFF strip with numpy after checking the tags (16 bits x 3 samples,
no compression, chunky, one strip; byte order from the header), and reduced to 8 bits by keeping the high byte
(value >> 8). Pillow 12 decodes these files to the same 8-bit values, checked on the data; the 16-bit values span about
5,000-65,000 (median about 36,500), so the high byte keeps the brightfield look, while a percentile stretch amplified
the sensor noise.

Tiles (adapter_args.tile_grid [columns, rows] = [3, 2]): rods are 0.25-1 um wide (paper), i.e. 1-3 px in these 20x images,
and the training views store images at <= 512 px, so a whole field (1392 x 1040 -> 512 x 383) would erase them. Each image
is cut into 3 x 2 tiles of 464 x 520 px without overlap (adapter_args.tile_grid), written as 8-bit RGB PNG with the label
map tile next to it in <raw>/_derived/tiles_<cols>x<rows>_a<min_area>/ (rewritten only when absent). Label maps are
cleaned per tile: 8-connected components of a class under min_area px are erased (specks of 1-3 px: 20 rod and 27
miscellaneous components in the whole images). A tile with no object left yields no record (skip:empty_tile).

Records (one per non-empty tile): mask (label map tile, mask_values {value: native} for the classes present),
mask_labels = labels = the classes present, boxes = the 8-connected components of each class (largest first, at least
min_area px), size [464, 520], count = number of boxes. detection_ok is false when a class has more than
max_detection_boxes (10) components in the tile (registry tasks.detection: such a class is not a detection target, and a
record carries one flag), so the record stays mask- and box-grounded only. Group = the image (one urine sample per patient,
registry split.group_key image): all six tiles share one holdout side (core's group hash, keyed by the download group).
"""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image, TiffTags
from scipy import ndimage

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.masks import EIGHT, components
from data_engine.guard import assert_not_quarantined

NAME = re.compile(r"^\d{4}\.tif$")
SUBDIRS = ("img/cls", "mult_mask/cls", "bin_mask/cls")


def _atomic_png(dst: Path, arr: np.ndarray) -> None:
    tmp = dst.with_name(f"{dst.stem}.{os.getpid()}.tmp.png")
    Image.fromarray(arr).save(tmp, format="PNG")
    tmp.replace(dst)


def read_rgb16_high_byte(path: Path) -> np.ndarray:
    """HxWx3 uint8 from an uncompressed, chunky, single-strip 16-bit RGB TIFF: the high byte of every sample. Any other
    layout raises (the tags are read with Pillow's TIFF tag parser; the samples are read with numpy)."""
    with Image.open(path) as im:
        tags = {TiffTags.lookup(k).name: v for k, v in im.tag_v2.items()}
        w, h = im.size
    bits, spp = tuple(tags.get("BitsPerSample") or ()), int(tags.get("SamplesPerPixel", 1))
    offsets, counts = tuple(tags.get("StripOffsets") or ()), tuple(tags.get("StripByteCounts") or ())
    if bits != (16, 16, 16) or spp != 3 or int(tags.get("Compression", 1)) != 1 or \
            int(tags.get("PlanarConfiguration", 1)) != 1 or len(offsets) != 1 or counts != (w * h * 6,):
        raise AdapterError(f"uti_urine_microscopy: {path.name} is not an uncompressed one-strip 16-bit RGB TIFF "
                           f"(bits {bits}, samples {spp}, strips {len(offsets)}, bytes {counts})")
    with open(path, "rb") as f:
        order = f.read(2)
        if order not in (b"II", b"MM"):
            raise AdapterError(f"uti_urine_microscopy: {path.name} has no TIFF byte-order mark")
        f.seek(int(offsets[0]))
        raw = f.read(w * h * 6)
    a = np.frombuffer(raw, dtype="<u2" if order == b"II" else ">u2").reshape(h, w, 3)
    return (a >> 8).astype(np.uint8)


def clean_label_map(lm: np.ndarray, values, min_area: int) -> tuple[np.ndarray, int]:
    """The label map with every 8-connected component of a class value under min_area px set to 0, and the number of
    components erased."""
    out = lm.copy()
    erased = 0
    for v in values:
        lab, k = ndimage.label(lm == v, structure=EIGHT)
        if not k:
            continue
        areas = np.bincount(lab.ravel())
        small = np.nonzero(areas < min_area)[0]
        small = small[small > 0]
        if len(small):
            out[np.isin(lab, small)] = 0
            erased += len(small)
    return out, erased


def list_images(root: Path, expected: int) -> list[str]:
    """Sorted file names of <root>/img/cls/, checked against mult_mask/cls/ and bin_mask/cls/: the same names, matching
    NAME and numbered 0001..expected; anything else in those folders raises."""
    names = {}
    for sub in SUBDIRS:
        d = root / sub
        if not d.is_dir():
            raise AdapterError(f"uti_urine_microscopy: {d} is missing")
        found = sorted(p.name for p in d.iterdir())
        bad = [n for n in found if not NAME.match(n)]
        if bad:
            raise AdapterError(f"uti_urine_microscopy: unexpected files in {sub}: {bad[:5]}")
        names[sub] = found
    if len({tuple(v) for v in names.values()}) != 1:
        raise AdapterError("uti_urine_microscopy: img, mult_mask and bin_mask hold different file names")
    want = [f"{i:04d}.tif" for i in range(1, expected + 1)]
    if names["img/cls"] != want:
        raise AdapterError(f"uti_urine_microscopy: {len(names['img/cls'])} images, expected 0001..{expected:04d}")
    return want


def tile_boxes(width: int, height: int, cols: int, rows: int) -> list[tuple[int, int, int, int, int, int]]:
    """[(row, col, x0, y0, x1, y1)] of a cols x rows grid without overlap (sizes differ by at most 1 px)."""
    xs = [round(i * width / cols) for i in range(cols + 1)]
    ys = [round(j * height / rows) for j in range(rows + 1)]
    return [(r, c, xs[c], ys[r], xs[c + 1], ys[r + 1]) for r in range(rows) for c in range(cols)]


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    split_dirs = sorted(p.name for p in ctx.raw.iterdir() if p.is_dir() and not p.name.startswith("_"))
    if split_dirs != [a["root"]]:                # validation/ and test/ are never written; names are checked, not listed
        raise AdapterError(f"uti_urine_microscopy: folders {split_dirs} next to the raw files; only {a['root']!r} may exist")
    if not ctx.usable("train"):
        return
    root = ctx.raw / a["root"]
    names = list_images(root, int(a["expected_images"]))
    values = {int(k): v for k, v in a["mask_values"].items()}
    min_area, kmax = int(a["min_area"]), int(a.get("max_detection_boxes", 10))
    cols, rows = (int(v) for v in a["tile_grid"])
    out_dir = ctx.raw / "_derived" / f"tiles_{cols}x{rows}_a{min_area}"
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in names:
        rel_img = f"{a['root']}/img/cls/{name}"
        stem = name[:-4]
        with Image.open(root / "mult_mask" / "cls" / name) as m:
            lm_full = np.asarray(m)
        if lm_full.ndim != 2:
            raise AdapterError(f"uti_urine_microscopy: mult_mask {name} is not a grey label map")
        extra = sorted(set(np.unique(lm_full).tolist()) - set(values) - {0})
        if extra:
            raise AdapterError(f"uti_urine_microscopy: mult_mask {name} holds values {extra} outside mask_values")
        h, w = lm_full.shape
        img = None
        for r, c, x0, y0, x1, y1 in tile_boxes(w, h, cols, rows):
            lm, erased = clean_label_map(lm_full[y0:y1, x0:x1], values, min_area)
            ctx.stats["components_erased"] += erased
            present = [v for v in sorted(values) if (lm == v).any()]
            if not present:
                ctx.stats["skip:empty_tile"] += 1
                continue
            ipath, mpath = out_dir / f"{stem}_r{r}c{c}.png", out_dir / f"{stem}_r{r}c{c}_mask.png"
            if not ipath.exists():
                if img is None:
                    img = read_rgb16_high_byte(root / "img" / "cls" / name)
                    if img.shape[:2] != (h, w):
                        raise AdapterError(f"uti_urine_microscopy: image and mask sizes differ for {name}")
                _atomic_png(ipath, np.ascontiguousarray(img[y0:y1, x0:x1]))
            if not mpath.exists():
                _atomic_png(mpath, lm.astype(np.uint8))
            boxes, box_labels, too_many = [], [], []
            for v in present:
                comps = components(lm, v, min_area)
                boxes += [[float(t) for t in b] for b in comps]
                box_labels += [values[v]] * len(comps)
                ctx.stats[f"components:{values[v]}"] += len(comps)
                if len(comps) > kmax:
                    too_many.append(values[v])
            labels = sorted({values[v] for v in present})
            if too_many:
                ctx.stats["detection_off:more_than_k"] += 1
            yield ctx.record(ipath, f"{rel_img}#r{r}c{c}", "train", mask=str(mpath),
                             mask_values={str(v): values[v] for v in present}, mask_labels=labels, labels=labels,
                             boxes=boxes, box_labels=box_labels, count=len(boxes), size=[x1 - x0, y1 - y0],
                             detection_ok=not too_many, tile=[r, c], source_image=rel_img,
                             group_override=f"{a['root']}/{stem}")
