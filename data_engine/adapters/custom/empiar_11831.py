"""EMPIAR-11831 adapter (registry entry empiar_11831, download_group empiar_11831).

Layout (verified 2026-10-04): the EMPIAR HTTPS mirror was crawled to <raw>/_downloads/SBF-SEM_3View_Tobacco_OTO/:
130 single-page uint16 TIFFs 'Aligned%20190%20Extract%201%20of%20Prefix_OnPoint_roi_00_slice_16bit0000001.tiff' ...
'...0000130.tiff' (the URL escapes '%20' are literal in the file names), 1259 x 1742 px each, full 16-bit range. The
zero pixels (<= 0.3 %) are scattered clipped-dark stain, not alignment fill. The field shows mesophyll chloroplasts
(grana, starch granules), vacuole and cell wall, and changes substantially through z.

No official split and one case: every view is official 'train', the group is the stack (adapter_args group_from) and
holdout_frac is 0 (split.use is [train]). Labels: the entry's single 'specimen' native for every view.

Views (neighbouring slices are near-duplicates, so slices are subsampled): `full` = whole slices z = start, start+step,
...; each `tiles` spec {size, step, slice_start, slice_step} cuts a size x size grid (1 + round((side - size) / step)
positions per axis, centred when one) from its own slices, interleaved with the full-slice ones. Each slice is linearly
windowed from 16 to 8 bit at its own `window_percentiles`; views are written once to <raw>/_derived/<tag>/.
"""
from __future__ import annotations

import os
import re
from collections import defaultdict
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image

from data_engine.adapters.core import AdapterError, Context

SLICE = re.compile(r"_slice_16bit(?P<z>\d+)\.tiff?$")


def positions(side: int, size: int, step: int) -> list[int]:
    """Evenly spaced crop offsets covering [0, side): 1 + round((side - size) / step) of them (centred when one)."""
    if size >= side:
        return [0]
    n = 1 + round((side - size) / step)
    if n == 1:
        return [(side - size) // 2]
    return [round(i * (side - size) / (n - 1)) for i in range(n)]


def window(a: np.ndarray, lo_pct: float, hi_pct: float) -> np.ndarray:
    lo, hi = np.percentile(a, [lo_pct, hi_pct])
    hi = hi if hi > lo else lo + 1.0
    return (np.clip((a.astype(np.float32) - lo) / (hi - lo), 0, 1) * 255).round().astype(np.uint8)


def save(img: Image.Image, path: Path) -> None:
    tmp = path.with_name(f".{path.stem}.{os.getpid()}.tmp.png")
    img.save(tmp)
    tmp.replace(path)


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    natives = [lab["native"] for lab in ctx.entry["labels"]]
    if len(natives) != 1:
        raise AdapterError(f"{ctx.entry['id']}: expected one specimen label, got {natives}")
    label = natives[0]
    by_z: dict[int, Path] = {}
    for f in ctx.glob(a["slices_glob"]):
        m = SLICE.search(f.name)
        if not m:
            raise AdapterError(f"{ctx.entry['id']}: unexpected slice name {f.name}")
        by_z[int(m["z"])] = f
    if not by_z:
        raise AdapterError(f"{ctx.entry['id']}: no slices match {a['slices_glob']!r} under {ctx.raw}")
    lo_pct, hi_pct = (float(v) for v in a.get("window_percentiles", [0.5, 99.5]))
    out = ctx.raw / "_derived" / f"views_w{lo_pct:g}-{hi_pct:g}"
    out.mkdir(parents=True, exist_ok=True)
    width, height = (int(v) for v in a["slice_size"])          # checked against every slice that is read
    zs = sorted(by_z)

    # plan: slice z -> [(tag, box (x, y, size) or None for the whole slice)]
    plan: dict[int, list] = defaultdict(list)
    full = a.get("full")
    if full:
        for z in zs[zs.index(int(full["start"]))::int(full["step"])]:
            plan[z].append(("full", None))
    for spec in a.get("tiles") or []:
        size, step = int(spec["size"]), int(spec["step"])
        for z in zs[zs.index(int(spec["slice_start"]))::int(spec["slice_step"])]:
            for y in positions(height, size, step):
                for x in positions(width, size, step):
                    plan[z].append((f"t{size}_x{x:04d}_y{y:04d}", (x, y, size)))

    for z in sorted(plan):
        f = by_z[z]
        rel_file = f.relative_to(ctx.raw).as_posix()
        split = ctx.official_split(rel_file)
        if not ctx.usable(split):                               # no official split: always 'train'
            continue
        items = [(tag, box, out / f"slice{z:04d}_{tag}.png") for tag, box in plan[z]]
        img8 = None
        if not all(p.exists() for *_, p in items):
            with Image.open(f) as im:
                arr = np.asarray(im)
            if arr.shape != (height, width):
                raise AdapterError(f"{rel_file}: image {arr.shape[::-1]} != slice_size {width}x{height}")
            img8 = window(arr, lo_pct, hi_pct)
        for tag, box, path in items:
            if box is None:
                crop, (w, h) = img8, (width, height)
            else:
                x, y, size = box
                crop = img8[y:y + size, x:x + size] if img8 is not None else None
                w = h = size
            if img8 is not None and not path.exists():
                save(Image.fromarray(np.ascontiguousarray(crop)), path)
            ctx.stats[f"view:{tag.split('_')[0]}"] += 1
            yield ctx.record(path, f"{rel_file}#{tag}", split, labels=[label], size=[w, h])
