"""Bass two-photon axonal boutons adapter (registry bass_2p_boutons; download_group bass_2p_boutons).

Release: Zenodo record 215600, Data.zip (584,872,065 bytes, md5 e15ab624...; Bass C, Helkkula P, De Paola V, Clopath C,
Bharath AA, 'Detection of axonal synapses in 3D two-photon images', PLoS ONE 12(9):e0183309, 2017): 100 in vivo two-photon
image stacks of GFP-labelled axons in the barrel cortex of Thy-1-GFP-M mice (512 x 512 x Z voxels, Z 15-50 per the paper,
0.147 um per pixel in x and y, 1 um in z), split 20 test / 80 training, each with a ground-truth binary image of the same
x-y size in which the boutons are labelled as boxes (record description). Layout from the zip's central directory (read
2026-12-03 by range requests of the user's copy and of Zenodo's file; identical): Data/Training data/Image<n>.tif and
Data/Training data labels/Image<n>-labels.png for n = 21..100, Data/Test data/Image<n>.tif and Data/Test data labels/
Image<n>-labels.png for n = 1..20 (the official test set: never written, fetch_config bass_2p_boutons.extract.exclude).

Anything else raises before an image is read: test material below <raw> or <raw>/_downloads (adapter_args.never_open),
anything beside Data/ at the top or beside the two training folders in Data/, a missing or extra file, image numbers
other than adapter_args.image_numbers.

Images: each TIFF is read page by page (PIL), every page 512 x 512 grey (8 or 16 bit), the page count within
adapter_args.pages; the record image is the stack's projection (adapter_args.projection, 'mean': the paper detects boutons
on the mean intensity projection, Fig. 2-3), windowed to 8 bit between the lo / hi percentiles of the projection
(adapter_args.window_percentiles) and written to <raw>/_derived/projection/Image<n>.png.

Labels: the label PNG must be binary (0 / 1 or 0 / 255) and of the projection's size. Every 8-connected component is one
box when it is an axis-aligned rectangle, filled or drawn as an outline (adapter_args.max_outline_px thick); components
under adapter_args.box_min_area px are counted as specks. A component of any other shape (e.g. two boxes drawn over each
other) is not boxed and the image is marked detection_ok false, so detection never sees an incomplete box set; its other
boxes stay box-grounded. count = number of boxes when the set is complete, else None.

Groups: the image (Image<n>); holdout_frac 0 (registry split.notes: no animal or axon id is released, and the same axons
were imaged across sessions).
"""
from __future__ import annotations

import os
import re
from collections import Counter
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image, ImageSequence
from scipy import ndimage

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.masks import EIGHT
from data_engine.guard import assert_not_quarantined

ALLOWED_TOP_LEVEL = {"_downloads", "_derived", "download_log.jsonl"}
IMAGE_DIR, LABEL_DIR = "Training data", "Training data labels"
IMAGE = re.compile(r"^Image(\d+)\.tif$")
LABEL = re.compile(r"^Image(\d+)-labels\.png$")
GREY_MODES = {"L", "I;16", "I;16B", "I;16L", "I;16N", "I", "F"}
PROJECTIONS = ("mean", "max")


def check_layout(raw: Path, root: str, numbers: list[int], never_open: list[str]) -> Path:
    """<raw>/<root> with exactly the two training folders and the expected files; never_open entries raise."""
    for name in never_open:
        for base in (raw, raw / "_downloads", raw / root):
            if (base / name.rstrip("/")).exists():
                raise AdapterError(f"bass_2p_boutons: {name} is under {base}: official test material, never read")
    top = {p.name for p in raw.iterdir()}
    if root not in top or top - ALLOWED_TOP_LEVEL - {root}:
        raise AdapterError(f"bass_2p_boutons: {raw} holds {sorted(top)}; expected {root!r} (and _downloads)")
    base = raw / root
    inside = {p.name for p in base.iterdir()}
    if inside != {IMAGE_DIR, LABEL_DIR}:
        raise AdapterError(f"bass_2p_boutons: {base} holds {sorted(inside)}; expected {[IMAGE_DIR, LABEL_DIR]}")
    want = set(numbers)
    for folder, pat, fmt in ((IMAGE_DIR, IMAGE, "Image{}.tif"), (LABEL_DIR, LABEL, "Image{}-labels.png")):
        names = {p.name for p in (base / folder).iterdir()}
        got = {int(m.group(1)) for n in names if (m := pat.match(n))}
        if names != {fmt.format(i) for i in want} or got != want:
            extra = sorted(names - {fmt.format(i) for i in want})[:5]
            raise AdapterError(f"bass_2p_boutons: {base / folder} differs from {len(want)} expected files: extra {extra}, "
                               f"missing {sorted(want - got)[:5]}")
    return base


def read_stack(path: Path, size: list[int], pages: list[int]) -> np.ndarray:
    """(Z, H, W) float32 array of a grey TIFF stack; other modes, sizes or page counts raise."""
    planes = []
    with Image.open(path) as im:
        for page in ImageSequence.Iterator(im):
            if page.mode not in GREY_MODES:
                raise AdapterError(f"bass_2p_boutons: {path.name} page mode {page.mode}; expected grey 8 or 16 bit")
            if list(page.size) != list(size):
                raise AdapterError(f"bass_2p_boutons: {path.name} page size {page.size}; expected {size}")
            planes.append(np.asarray(page).astype(np.float32))
    if not pages[0] <= len(planes) <= pages[1]:
        raise AdapterError(f"bass_2p_boutons: {path.name} has {len(planes)} pages; expected {pages[0]}..{pages[1]}")
    return np.stack(planes)


def project(stack: np.ndarray, how: str, lo_pct: float, hi_pct: float) -> np.ndarray:
    proj = stack.mean(axis=0) if how == "mean" else stack.max(axis=0)
    lo, hi = float(np.percentile(proj, lo_pct)), float(np.percentile(proj, hi_pct))
    hi = hi if hi > lo else lo + 1.0
    return (np.clip((proj - lo) / (hi - lo), 0, 1) * 255).round().astype(np.uint8)


def read_label(path: Path, size: list[int]) -> np.ndarray:
    with Image.open(path) as im:
        if list(im.size) != list(size):
            raise AdapterError(f"bass_2p_boutons: {path.name} is {im.size}; expected {size}")
        a = np.asarray(im.convert("L") if im.mode in ("1", "P", "LA", "RGB", "RGBA") else im)
    if a.ndim != 2:
        raise AdapterError(f"bass_2p_boutons: {path.name} is not a single-channel image")
    vals = set(np.unique(a).tolist())
    if not vals <= {0, 1} and not vals <= {0, 255}:
        raise AdapterError(f"bass_2p_boutons: {path.name} holds values {sorted(vals)[:6]}; expected a binary image")
    return a > 0


def label_boxes(fg: np.ndarray, min_area: int, max_outline: int) -> tuple[list[list[float]], Counter]:
    """Boxes [x, y, w, h] of the rectangle components (filled or outlined), largest first, and shape counts."""
    comp, n = ndimage.label(fg, structure=EIGHT)
    kinds, boxes = Counter(), []
    for i, sl in enumerate(ndimage.find_objects(comp), start=1):
        if sl is None:
            continue
        part = comp[sl] == i
        h, w = part.shape
        area = int(part.sum())
        if area < min_area:
            kinds["speck"] += 1
            continue
        if area == h * w:
            kind = "filled"
        else:
            kind = "irregular"
            for t in range(1, max_outline + 1):
                if h > 2 * t and w > 2 * t:
                    ring = np.ones((h, w), bool)
                    ring[t:h - t, t:w - t] = False
                    if np.array_equal(part, ring):
                        kind = f"outline_{t}px"
                        break
        kinds[kind] += 1
        if kind != "irregular":
            boxes.append([float(sl[1].start), float(sl[0].start), float(w), float(h)])
    boxes.sort(key=lambda b: (-(b[2] * b[3]), b[1], b[0]))
    return boxes, kinds


def _write_png(arr: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.{os.getpid()}.tmp.png")
    Image.fromarray(arr).save(tmp)
    os.replace(tmp, path)


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    if not ctx.usable("train"):              # the training folders hold the official training split only
        return
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    label = a.get("label_native")
    if natives != {label}:
        raise AdapterError(f"bass_2p_boutons: label_native {label!r} must be the entry's only native {sorted(natives)}")
    how = a.get("projection", "mean")
    if how not in PROJECTIONS:
        raise AdapterError(f"bass_2p_boutons: projection must be one of {PROJECTIONS}, got {how!r}")
    lo_pct, hi_pct = (float(v) for v in a.get("window_percentiles", [0.5, 99.8]))
    first, last = (int(v) for v in a["image_numbers"])
    numbers = list(range(first, last + 1))
    if len(numbers) != int(a["expected_images"]):
        raise AdapterError(f"bass_2p_boutons: image_numbers {first}..{last} give {len(numbers)} images, expected_images "
                           f"{a['expected_images']}")
    size, pages = list(a["image_size"]), list(a["pages"])
    base = check_layout(ctx.raw, a.get("root", "Data"), numbers, list(a.get("never_open") or []))
    out = ctx.raw / "_derived" / "projection"
    min_area, max_outline = int(a.get("box_min_area", 4)), int(a.get("max_outline_px", 2))
    for n in numbers:
        tif, lab = base / IMAGE_DIR / f"Image{n}.tif", base / LABEL_DIR / f"Image{n}-labels.png"
        for p in (tif, lab):
            assert_not_quarantined(p)
        stack = read_stack(tif, size, pages)
        ctx.stats[f"pages:{stack.shape[0]}"] += 1
        img = project(stack, how, lo_pct, hi_pct)
        boxes, kinds = label_boxes(read_label(lab, size), min_area, max_outline)
        ctx.stats.update({f"component:{k}": v for k, v in kinds.items()})
        complete = kinds["irregular"] == 0
        if not complete:
            ctx.stats["images_with_irregular_component"] += 1
        if not boxes:
            ctx.stats["skip:no_box"] += 1
            continue
        ipath = out / f"Image{n}.png"
        _write_png(img, ipath)
        ctx.stats["boxes"] += len(boxes)
        yield ctx.record(ipath, f"{a.get('root', 'Data')}/{IMAGE_DIR}/Image{n}.tif", "train", labels=[label],
                         boxes=boxes, box_labels=[label] * len(boxes), detection_ok=complete,
                         count=len(boxes) if complete else None, size=[size[0], size[1]], group_override=f"Image{n}",
                         pages=int(stack.shape[0]), projection=how)
