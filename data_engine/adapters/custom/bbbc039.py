"""BBBC039v1 adapter (registry entry bbbc039, download_group bbbc039).

Layout (verified 2026-10-04): images/<stem>.tif (200 16-bit grayscale fields, PIL mode I;16, 696x520), masks/<stem>.png
(200 RGBA PNGs with the same stems and size, alpha 255, channels 1-2 zero; channel 0 holds 0 = background and 1-3 = a
colouring in which touching nuclei carry different values), metadata/{training,validation,test}.txt (100 / 50 / 50 mask
file names, disjoint, covering all 200 stems) and __MACOSX/ AppleDouble files (never read).
Split: the lists name the mask PNGs while the images are TIFFs, so core's basename matching (split_from: lists) cannot
be used. The split is looked up by stem in adapter_args.split_lists before any file of an item is read, and test.txt
items (and stems in no list, or in two lists) are skipped unread.
Instances follow the decoding gist linked from the BBBC039 page (keep channel 0, then skimage.morphology.label), i.e.
8-connected regions of equal non-zero value: one box per region of >= min_area px (default 16, the generic image_mask
default; smaller regions are 1-15 px specks), and count = number of boxes. Channel 0 is written once as a
single-channel label map to <raw>/_derived/<stem>_labels.png (mask_values: every colour present -> nucleus). Fields
whose mask is empty (3 train/val fields with no nuclei in the image) are skipped. The record's image is the original
16-bit TIFF, which the renderer windows to 8 bit (0.5-99.5 percentiles).
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.generic import _mask_record_fields


def _split_index(raw: Path, lists: dict) -> dict[str, str]:
    """stem -> official split; a stem listed under two splits counts as test if one of them is test, else unknown."""
    idx: dict[str, str] = {}
    for split, f in lists.items():
        path = raw / f
        if not path.exists():
            raise AdapterError(f"split list missing: {path}")
        for name in path.read_text().split():
            stem = Path(name).stem
            prev = idx.get(stem)
            idx[stem] = split if prev in (None, split) else ("test" if "test" in (prev, split) else "unknown")
    return idx


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    label = a.get("label", "nucleus")
    min_area = int(a.get("min_area", 16))
    idx = _split_index(ctx.raw, a["split_lists"])
    out = ctx.raw / "_derived"
    out.mkdir(parents=True, exist_ok=True)
    for img in sorted((ctx.raw / "images").glob("*.tif")):
        if not ctx.usable(idx.get(img.stem, "unknown")):      # decided from the official lists, before any read
            continue
        split = idx[img.stem]
        mpath = ctx.raw / "masks" / f"{img.stem}.png"
        if not mpath.exists():
            ctx.stats["skip:no_mask"] += 1
            continue
        with Image.open(mpath) as m:
            arr = np.asarray(m)
        lm = (arr[..., 0] if arr.ndim == 3 else arr).astype(np.int32)
        with Image.open(img) as im:
            size = im.size
        if (lm.shape[1], lm.shape[0]) != size:
            ctx.stats["skip:mask_size_mismatch"] += 1
            continue
        fields = _mask_record_fields(lm, {v: label for v in range(1, int(lm.max()) + 1)}, min_area)
        if not fields["boxes"]:
            ctx.stats["skip:no_nuclei"] += 1
            continue
        lpath = out / f"{img.stem}_labels.png"
        if not lpath.exists():
            tmp = out / f".{img.stem}_labels.{os.getpid()}.tmp.png"
            Image.fromarray(lm.astype(np.uint8 if lm.max() < 256 else np.uint16)).save(tmp)
            tmp.replace(lpath)
        yield ctx.record(img, f"images/{img.name}", split, mask=str(lpath), **fields)
