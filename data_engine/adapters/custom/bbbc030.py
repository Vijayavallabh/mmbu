"""BBBC030v1 adapter (registry entry bbbc030_cho_dic, download_group bbbc030).

Layout (verified 2026-11-26 on the files fetched by data_engine.download): images.zip -> images/cho01.png ...
images/cho60.png (60 RGB PNGs, 1376 x 1032, grey DIC fields stored as RGB) and ground_truth.zip -> ground_truth/cho01.png
... cho60.png (60 8-bit L PNGs of the same stems and size). Both zips also held __MACOSX/ AppleDouble entries ('._cho01.png'
...), extracted to <raw>/__MACOSX/ and never read. No official split and no test material (the page ranks DIC
reconstruction methods on all 60 images), so every image is official 'train'.

Ground truth ('We have hand-segmented the images and saved their contours', bbbc.broadinstitute.org/BBBC030): each PNG
holds 1-px cell OUTLINES (value 255, background 0; one stray pixel of value 191 in cho01), not filled masks. Every
8-connected outline component is one cell or a pair or clump of touching cells sharing a line (744 components in the 60
files; 42 enclose two or three cell regions, e.g. a large spread cell beside a rounded one in cho14). contour_regions()
turns them into a filled cell mask:
  * components of fewer than min_component_px pixels are stray marks and dropped (stat stray_component; one, in cho60);
  * the region of a component is the component plus every area it encloses, up to max_region_frac of the image (a
    larger enclosed area is the background on the other side of a line: stat outline_region_too_large, 0 on this
    release); stat outline_closed;
  * a component that reaches the image edge and encloses nothing on its own is closed by the image frame: cells cut by
    the edge are drawn as an arc from edge to edge (stat outline_closed_by_frame). The frame is never used for a
    component that encloses its own region or does not reach the edge, so the gap between a closed outline and the edge
    is never taken for a cell;
  * a component that still encloses nothing (a 1-3 px gap in the hand-drawn line) is dilated by 1..max_gap px until it
    does (same frame rule); the filled dilated region is eroded back by the same radius (stat outline_gap_closed:<r>).
    A component still enclosing nothing stays an outline (stat outline_unfilled; 0 on this release with max_gap 3).
One label map per image, 0 = background, 1 = cell (outline and interior), written to <raw>/_derived/labels/<stem>.png on
every run (its content depends on adapter_args). The map is single-class: touching cells are not separated.

Records: one per image, the full field (labels, mask, mask_values {"1": cell}, mask_labels, size, cells = number of
enclosed cell regions). grounded_mask only. No boxes or counts are emitted, because some visible cells were not outlined
(e.g. the haloed cell at about x 1270, y 620 of cho01), so a detection or count answer could be incomplete; a mask overlay
question shows only outlined cells and stays correct.
Group = image (registry split.group_key): the 60 fields come from one experiment with no dish or time-series id, and no two
fields show the same cells (pairwise IoU of the filled masks <= 0.08, checked 2026-11-26). The MSV holdout is core's
group-hash slice.
"""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image
from scipy import ndimage

from data_engine.adapters.core import AdapterError, Context

STEM = re.compile(r"^cho\d{2}$")
S8 = np.ones((3, 3), bool)


def _enclosed(comp: np.ndarray, frame: np.ndarray, max_px: int) -> tuple[bool, np.ndarray]:
    """(whether `comp` together with `frame` (pixels on the image edge) encloses any area, the enclosed areas of at
    most max_px pixels each)."""
    wall = comp | frame
    holes = ndimage.binary_fill_holes(wall) & ~wall
    if not holes.any():
        return False, holes
    lab, n = ndimage.label(holes)
    sizes = np.bincount(lab.ravel(), minlength=n + 1)
    keep = np.zeros(n + 1, bool)
    keep[1:] = sizes[1:] <= max_px
    return True, keep[lab]


def contour_regions(contour: np.ndarray, max_region_frac: float = 0.05, max_gap: int = 3,
                    min_component_px: int = 10, stats=None) -> tuple[np.ndarray, int]:
    """(bool cell mask, number of enclosed cell regions) of a 1-px outline image (see the module docstring)."""
    h, w = contour.shape
    max_px = int(max_region_frac * h * w)
    out = np.zeros((h, w), bool)
    lab, n = ndimage.label(contour, structure=S8)
    cells = 0
    pad = max_gap + 2
    for i, sl in enumerate(ndimage.find_objects(lab), start=1):
        if sl is None:
            continue
        y0, y1 = max(0, sl[0].start - pad), min(h, sl[0].stop + pad)
        x0, x1 = max(0, sl[1].start - pad), min(w, sl[1].stop + pad)
        comp = lab[y0:y1, x0:x1] == i
        if int(comp.sum()) < min_component_px:
            if stats is not None:
                stats["stray_component"] += 1
            continue
        frame = np.zeros_like(comp)                       # the image edge, where the crop reaches it
        if y0 == 0:
            frame[0, :] = True
        if x0 == 0:
            frame[:, 0] = True
        if y1 == h:
            frame[-1, :] = True
        if x1 == w:
            frame[:, -1] = True
        none = np.zeros_like(comp)

        def walls(c: np.ndarray) -> list[np.ndarray]:
            """Without the frame first; with it only for a line that reaches the image edge (an arc cut by the edge).
            A line that encloses any area on its own is never combined with the frame, so the gap between a closed
            outline and the edge is never taken for a cell."""
            return [none] + ([frame] if (c & frame).any() else [])

        region, kind = None, "outline_unfilled"
        for wall in walls(comp):
            closed, small = _enclosed(comp, wall, max_px)
            if closed:
                region = small
                kind = ("outline_closed" if wall is none else "outline_closed_by_frame") if small.any() \
                    else "outline_region_too_large"
                break
        r = 0
        while region is None and r < max_gap:
            r += 1
            dil = ndimage.binary_dilation(comp, structure=S8, iterations=r)
            for wall in walls(dil):
                closed, small = _enclosed(dil, wall, max_px)
                if closed:
                    region = ndimage.binary_erosion(small | dil, structure=S8, iterations=r, border_value=1) & ~comp \
                        if small.any() else small
                    kind = f"outline_gap_closed:{r}" if small.any() else "outline_region_too_large"
                    break
        region = none if region is None else region
        if stats is not None:
            stats[kind if region.any() or kind == "outline_region_too_large" else "outline_unfilled"] += 1
        if region.any():                                  # enclosed regions of >= 50 px (not 1-px gaps in a line)
            cells += int((np.bincount(ndimage.label(region)[0].ravel())[1:] >= 50).sum())
        out[y0:y1, x0:x1] |= comp | region
    return out, cells


def _save_atomic(img: Image.Image, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.{os.getpid()}.tmp{path.suffix}")
    img.save(tmp)
    os.replace(tmp, path)


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    label = a.get("label", "cell")
    if label not in {lab["native"] for lab in ctx.entry["labels"]}:
        raise AdapterError(f"bbbc030: adapter_args.label {label!r} is not a registry native")
    img_dir, gt_dir = ctx.raw / a.get("images_root", "images"), ctx.raw / a.get("masks_root", "ground_truth")
    if not img_dir.is_dir() or not gt_dir.is_dir():
        raise AdapterError(f"bbbc030: {img_dir} or {gt_dir} is missing; run data_engine.download {ctx.entry['id']}")
    stems = sorted(p.stem for p in img_dir.iterdir() if p.suffix.lower() == ".png" and not p.name.startswith("."))
    gt_stems = sorted(p.stem for p in gt_dir.iterdir() if p.suffix.lower() == ".png" and not p.name.startswith("."))
    bad = [s for s in stems + gt_stems if not STEM.match(s)]
    if bad or stems != gt_stems:
        raise AdapterError(f"bbbc030: images {len(stems)} and ground truth {len(gt_stems)} do not pair up by stem "
                           f"(unexpected names: {bad[:3]})")
    expected = a.get("expected_images")
    if expected is not None and len(stems) != int(expected):
        raise AdapterError(f"bbbc030: {len(stems)} images, expected {expected}")
    out = ctx.raw / "_derived" / "labels"
    for stem in stems:
        rel = f"{img_dir.name}/{stem}.png"
        split = ctx.official_split(rel)
        if not ctx.usable(split):
            continue
        with Image.open(img_dir / f"{stem}.png") as im:
            size = im.size
        with Image.open(gt_dir / f"{stem}.png") as g:
            gt = np.asarray(g.convert("L"))
        if (gt.shape[1], gt.shape[0]) != size:
            raise AdapterError(f"bbbc030: {stem} ground truth {gt.shape[::-1]} != image {size}")
        ctx.stats["gt_pixels_not_0_or_255"] += int(((gt != 0) & (gt != 255)).sum())
        mask, cells = contour_regions(gt > 0, float(a.get("max_region_frac", 0.05)), int(a.get("max_gap", 3)),
                                      int(a.get("min_component_px", 10)), ctx.stats)
        if not mask.any():
            ctx.stats["skip:no_cells"] += 1
            continue
        ctx.stats["images"] += 1
        ctx.stats["cell_regions"] += cells
        lpath = out / f"{stem}.png"
        _save_atomic(Image.fromarray(mask.astype(np.uint8)), lpath)
        yield ctx.record(img_dir / f"{stem}.png", rel, split, labels=[label], mask=str(lpath),
                         mask_values={"1": label}, mask_labels=[label], size=[int(size[0]), int(size[1])], cells=cells)
