"""TIGER adapters (Radboudumc TIGER challenge training data, s3://tiger-training, CC BY-NC 4.0): one module for
tiger_tissue (adapter_args.mode 'tissue') and tiger_lymphocytes (mode 'cells'), download_group tiger (WSIROIS), and
tiger_tumor_bulk (mode 'bulk', download_group tiger_wsibulk, whose adapter_args.module names this module).

Layout (downloaded 2026-11-01 by data_engine.download with fetch_config tiger / tiger_wsibulk; verified 2026-11-01):
  /home/prachh/work/mmbu/raw/tiger/  (WSIROIS, RUMC and JB slides only)
    _fetch/s3/images/<slide>_[x1, y1, x2, y2].png  135 RGB ROI crops at about 0.5 um/px, 987-1,419 x 959-1,253 px, each
                                     exactly (x2 - x1) x (y2 - y1) px; 81 from 26 RUMC slides 'TC_S01_P000XXX_C0001_BYYY'
                                     (3 ROIs each, TC_S01_P000159_C0001_B108 6) and 54 from 18 JB slides 'ZZZB' / 'ZZZS'
    _fetch/s3/masks/<same name>     135 label maps (mode L, the image's size): 1-7 = the seven TIGER tissue classes,
                                     0 = unannotated (0.14% of all pixels, in 77 ROIs: slivers between polygons)
    _fetch/s3/<slide>.xml           44 ASAP 2.0 XMLs, one per slide, in WSI pixels (integers or decimals; 6 files write
                                     decimal commas): PartOfGroup 'roi' (135 rectangles drawn with 9-12 points, equal to the
                                     [x1, y1, x2, y2] of the file names), 'lymphocytes and plasma cells' (10,251 four-point
                                     squares: 16 x 16 px on all RUMC slides and 18 x 18 px on all JB slides, i.e. 8 um at
                                     their level-0 pixel sizes of 0.485 and 0.457 um) and the seven tissue classes as
                                     polygons (about 1,300 vertices each on RUMC slides and 31 on JB slides, hence the ten
                                     times larger RUMC XMLs)
    _downloads/license.txt, data-structure.txt   the bucket's licence and folder description (md5 as registered)
  No TCGA-* file and no tiger-coco.json is on disk: fetch_config tiger.s3.exclude matched them before any request, and
  exclude_glob makes the adapter skip such a name unread.
  /home/prachh/work/mmbu/raw/tiger_wsibulk/  (WSIBULK: 93 slides, 57 RUMC + 36 JB, no TCGA slide)
    _fetch/s3/<slide>.levels.tif + <slide>.levels.json   the pyramid levels of wsibulk/images/<slide>.tif downsampled at
                                     least 16x, received by HTTP range requests (fetchers.tiff_levels_fetch: the original
                                     JPEG tiles and tags; 243 MB of the 48.29 GB of slides). Frame k of the TIF is levels[k]
                                     of the JSON (3-5 levels: 16x, 32x, ... up to 256x); the JSON keeps the level-0 size and
                                     resolution (0.4851 um/px on RUMC slides, 0.4567 um/px on JB slides)
    _fetch/s3/masks/<slide>.tif     93 multiresolution label TIFs (7-9 tiled LZW pages, sparse tiles of byte count 0):
                                     0 outside, 1 tumor bulk; every kept level has a page of the same size
    _fetch/s3/xmls/<slide>.xml      93 ASAP XMLs: 599 polygons (1 to 94 per slide), all in PartOfGroup 'tumor-bulk'

Splits and groups: the whole public release is the official TIGER training set and the test sets were never released
(they are not in the bucket), so every file is official 'train' (split_default) and the train/holdout side is core's
group hash keyed by the download group. Group = slide stem = patient (one slide per patient in both cohorts), from
adapter_args.group_from, which must give the slide parsed from the file name (else AdapterError); tiger_tissue and
tiger_lymphocytes share download_group tiger and therefore hold out the same patients. adapter_args.expected_rois /
expected_slides are checked on file names before any file is opened, so a partial raw copy raises.

Mode 'tissue' (tiger_tissue): per ROI the mask must be mode L with values in mask_values (else AdapterError) and the
image's size (else skipped, stat). Tiles partition the ROI as in bcss: per axis n = max(1, round(length / tile.size))
tiles of length // n px (at most tile.max_side), centred, i.e. 321-479 px here. A tile with less than
tile.min_annotated_grounded of its pixels annotated (non-zero) is skipped; one with less than tile.min_annotated is not
classified. A region is an 8-connected component of one class with at least min_region_area px; smaller specks and 0 are
0 in the tile's label map, so mask_values / mask_labels list exactly the classes with a region. Boxes: per class its
regions, largest first (at most max_boxes_per_class), kept when the box covers at most max_box_tile_fraction of the tile
and the class fills at least box_min_purity of it. labels: [the class covering at least tile_label_purity of the
annotated pixels] on a classifiable tile (ungrounded_classification), else the region classes when there are several,
else []. Tiles without a region are skipped. Written once: <raw>/_derived/tissue_tiles/<ROI stem>__x<X>_y<Y>_w<W>_h<H>.jpg
(JPEG q95 4:4:4) and the label map _derived/tissue_masks/<same>.png.

Mode 'cells' (tiger_lymphocytes): each slide's XML is read once; adapter_args.xml_groups gives every PartOfGroup a role
(cell, roi or tissue) and any other group raises. A cell box is the extent of its four coordinates, a 'roi' rectangle
the rounded extent of its points. A cell whose box centre lies less than duplicate_px from that of an earlier cell (file
order) is the same cell marked twice and is dropped (on the download: 2 RUMC pairs, 1 and 2 px apart; the next closest
pairs, 5 px and more, are mostly adjacent nuclei). Per ROI (its rectangle must be one of the XML's 'roi' rectangles,
else skipped): its cells are those whose box centre lies inside it (half-open); an ROI without any is treated as not
annotated for cells and yields no window. Boxes move from WSI to ROI pixels by subtracting (x1, y1) of the file name.
Frame check (2026-11-01): the XML tissue polygons, rasterized inside each ROI with larger polygons drawn first,
reproduce the released masks on at least 98.4% (median 99.6%) of the annotated pixels of every ROI. Windows: squares of
windows.sizes px on a windows.stride grid wholly inside the ROI; a candidate has every cell box that reaches into the
ROI (also those of cells centred just outside it) either wholly inside or wholly outside, at least guard_px from the
border, and min_count..max_count boxes inside, so the border cuts no cell and the box set is complete (K <= 10). Per ROI
at most max_per_roi windows: rounds over the counts in increasing order take one random candidate per count whose IoU
with every window taken is at most max_iou (random.Random seeded by the download group and the ROI name). Record per
window: the crop, written once to <raw>/_derived/cell_windows/<ROI stem>__x<X>_y<Y>_s<S>.jpg (JPEG q95 4:4:4), labels
[native], one box [x, y, w, h] per cell in window pixels, count, detection_ok true; extra fields roi, window [x, y, s]
and compartments (the tissue mask value under each cell centre).

Mode 'bulk' (tiger_tumor_bulk): per slide (<slide>.levels.json and xmls/<slide>.xml must exist, else skipped), every
PartOfGroup must equal adapter_args.xml_group ('tumor-bulk', mapped by label_values to the native 'tumor bulk'); a slide
with another group is skipped and counted. Region geometry = the XML polygons (level-0 px) rasterized at the view's
scale (pixel centres, even-odd fill, union of the polygons); on whole views the mask TIF page of the same level
cross-checks it (mask_iou; mask values outside mask_values raise). Views of a slide:
  whole    the bounding box of tissue (HSV saturation above tissue_min_saturation at the coarsest kept level, components
           of at least min_tissue_px) and bulk, plus view.margin_px, at the finest kept level at which it fits
           view.max_side px;
  section  when tissue and bulk fall into groups more than view.section_gap_mm apart (serial sections, separate cores),
           one view per group that holds bulk, at the finest level that fits, unless its level-0 box has an IoU above
           view.section_max_iou with a view already made of the slide;
  border   when the whole view is coarser than the finest kept level (16x): up to border_views.per_slide windows of
           border_views.size px at that level, centred on random points of the outline (seeded by the download group and
           the slide), kept when tissue covers at least min_tissue_frac of the window, the bulk covers bulk_frac of that
           tissue, the IoU with the slide's other border windows is at most max_iou and the window is not wholly inside a
           section view of the same level.
In each view, components under speck_px are removed and every component of at least min_area_mm2 gets a box (largest
first). detection_ok (with count) only on whole and section views with 1..max_boxes boxes, no component between speck_px
and min_area_mm2 and none touching the view border; never on border views, whose regions run past the window. Written once:
<raw>/_derived/bulk_views/<slide>__<view>_d<downsample>_x<X>_y<Y>_w<W>_h<H>.jpg (border: _s<S>) and the label map
<same>_mask.png (1 = tumor bulk); extra fields view, level_downsample, mpp, mask_iou, cohort, view_box_level0 and, on
border views, bulk_fraction_of_tissue.
"""
from __future__ import annotations

import fnmatch
import json
import math
import os
import random
import re
import xml.etree.ElementTree as ET
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image
from scipy import ndimage

from data_engine.adapters.core import AdapterError, Context
from data_engine.guard import assert_not_quarantined

MODES = ("tissue", "cells", "bulk")
ROI_NAME = re.compile(r"^(?P<slide>.+?)_\[(?P<x1>\d+), (?P<y1>\d+), (?P<x2>\d+), (?P<y2>\d+)\]\.png$")
EIGHT = np.ones((3, 3), dtype=bool)


# ---- shared helpers ---------------------------------------------------------------------------------------------------
def parse_roi(name: str) -> tuple[str, tuple[int, int, int, int]] | None:
    """'100B_[10779, 11621, 12102, 12839].png' -> ('100B', (10779, 11621, 12102, 12839)); None if it does not match."""
    m = ROI_NAME.match(name)
    return (m["slide"], tuple(int(m[k]) for k in ("x1", "y1", "x2", "y2"))) if m else None


def safe_name(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", text).strip("_")


def xml_float(value: str) -> float:
    """An ASAP coordinate; some TIGER XMLs write a decimal comma ('28881,7012')."""
    return float(value.replace(",", "."))


def read_asap(path: Path) -> list[tuple[str, str, list[tuple[float, float]]]]:
    """[(PartOfGroup, Type, [(x, y), ...] in coordinate order)] of every annotation of an ASAP 2.0 XML, in file order."""
    out = []
    for a in ET.parse(path).getroot().iter("Annotation"):
        coords = sorted(a.iter("Coordinate"), key=lambda c: int(c.get("Order", "0")))
        out.append((a.get("PartOfGroup"), a.get("Type"), [(xml_float(c.get("X")), xml_float(c.get("Y"))) for c in coords]))
    return out


def save_once(img: Image.Image, path: Path, **kw) -> bool:
    """Write an image unless the file exists (crops are deterministic for their name); True when written."""
    if path.exists():
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.{os.getpid()}.tmp{path.suffix}")
    img.save(tmp, **kw)
    os.replace(tmp, path)
    return True


def write_if_changed(arr: np.ndarray, path: Path) -> bool:
    """Write an 8-bit label map unless an identical one is on disk; True when written."""
    if path.exists():
        with Image.open(path) as im:
            if np.array_equal(np.asarray(im), arr):
                return False
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.{os.getpid()}.tmp.png")
    Image.fromarray(arr.astype(np.uint8)).save(tmp, format="PNG")
    os.replace(tmp, path)
    return True


def _group(ctx: Context, rel: str, expected: str) -> str:
    """adapter_args.group_from applied to the source file's relpath; it must give the slide stem (= patient)."""
    g = ctx.group(rel)
    if g != expected:
        raise AdapterError(f"group_from gave {g!r} for {rel!r}, expected the slide {expected!r}")
    return g


def _mask_values(ctx: Context) -> tuple[dict[int, str], set[int]]:
    """({pixel value: native}, null values) from adapter_args.mask_values; the natives must be the registry's."""
    mv = ctx.args.get("mask_values") or {}
    values = {int(k): v for k, v in mv.items() if v is not None}
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    if set(values.values()) != natives or len(set(values.values())) != len(values):
        raise AdapterError(f"mask_values {mv} must map distinct pixel values to exactly the registry natives {sorted(natives)}")
    return values, {int(k) for k, v in mv.items() if v is None}


def _rois(ctx: Context) -> Iterator[tuple[Path, str, str, str, tuple[int, int, int, int]]]:
    """(image path, relpath, official split, slide, ROI rectangle) of the WSIROIS ROI PNGs, decided from the file name
    before any file is opened. exclude_glob names (the TCGA-BRCA subset, never fetched) are skipped unread."""
    a = ctx.args
    root = ctx.raw / a["images_root"]
    for path in sorted(root.glob("*.png")):
        if a.get("exclude_glob") and fnmatch.fnmatch(path.name, a["exclude_glob"]):
            ctx.stats["skip:excluded_name"] += 1
            continue
        parsed = parse_roi(path.name)
        if parsed is None:
            ctx.stats["skip:unparsed_name"] += 1
            continue
        rel = f"{Path(a['images_root']).name}/{path.name}"
        split = ctx.official_split(rel)
        if not ctx.usable(split):
            continue
        yield path, rel, split, parsed[0], parsed[1]


def _roi_list(ctx: Context) -> list[tuple[Path, str, str, str, tuple[int, int, int, int]]]:
    """_rois as a list, checked against adapter_args.expected_rois / expected_slides (file names only, before any file
    is opened), so a partial or changed raw copy never becomes a record set."""
    rois = list(_rois(ctx))
    _expect(ctx, "expected_rois", len(rois), "ROI images")
    _expect(ctx, "expected_slides", len({r[3] for r in rois}), "slides")
    return rois


def _expect(ctx: Context, key: str, got: int, what: str) -> None:
    want = ctx.args.get(key)
    if want is not None and got != int(want):
        raise AdapterError(f"{got} {what} on disk, adapter_args.{key} is {want}: partial or changed raw copy")


@contextmanager
def no_numpy_hugepages():
    """numpy advises the kernel to back large arrays with transparent huge pages. On this node (THP defrag 'madvise')
    that stalls large allocations under memory fragmentation for about a second per MB (a 234 MB array took 234 s on
    2026-11-01, 0.6 s without the advice), so the adapter turns the advice off while it runs (also while suspended
    between records) and restores it afterwards. Only an allocation hint changes, never a result."""
    try:
        from numpy._core.multiarray import _set_madvise_hugepage
    except ImportError:                                    # other numpy layouts: nothing to switch
        yield
        return
    prev = _set_madvise_hugepage(False)
    try:
        yield
    finally:
        _set_madvise_hugepage(prev)


def iter_records(ctx: Context) -> Iterator[dict]:
    assert_not_quarantined(ctx.raw)
    mode = ctx.args.get("mode")
    if mode not in MODES:
        raise AdapterError(f"unknown mode {mode!r} (one of {MODES})")
    with no_numpy_hugepages():
        yield from {"tissue": _iter_tissue, "cells": _iter_cells, "bulk": _iter_bulk}[mode](ctx)


# ---- mode 'tissue': tiles of the ROI label maps -------------------------------------------------------------------------
def grid(length: int, size: int, max_side: int) -> list[tuple[int, int]]:
    """[(offset, extent)] of tiles partitioning an axis: n = max(1, round(length / size)) tiles of extent
    min(length // n, max_side), centred (a remainder of at most n - 1 px is left out)."""
    if length <= 0:
        return []
    n = max(1, int(round(length / size)))
    ext = min(length // n, max_side)
    start = (length - n * ext) // 2
    return [(start + i * ext, ext) for i in range(n)]


def tile_fields(lm: np.ndarray, values: dict[int, str], p: dict, classify: bool = True) -> tuple[np.ndarray, dict] | None:
    """(cleaned label map, record fields) of one tile's label map, or None when it holds no region. A region is an
    8-connected component of one class with >= min_region_area px; specks and null values are 0 in the cleaned map.
    Boxes: per class its regions, largest first (<= max_boxes_per_class), kept when the box covers <= max_box_tile_fraction
    of the tile and the class fills >= box_min_purity of the box. labels = [the dominant class] when classify and it covers
    >= tile_label_purity of the annotated pixels; else the region classes when there are several; else []."""
    h, w = lm.shape
    counts = np.bincount(lm.ravel(), minlength=256)
    annotated = int(sum(counts[v] for v in values))
    clean = np.zeros_like(lm)
    present, boxes, box_labels = [], [], []
    for v in sorted(values):
        if counts[v] < p["min_region_area"]:
            continue
        lab, _ = ndimage.label(lm == v, structure=EIGHT)
        areas = np.bincount(lab.ravel())
        areas[0] = 0
        big = np.flatnonzero(areas >= p["min_region_area"])
        if not len(big):
            continue
        present.append(v)
        clean[np.isin(lab, big)] = v
        slices = ndimage.find_objects(lab)
        kept = 0
        for i in sorted(big, key=lambda j: (-areas[j], j)):
            ys, xs = slices[i - 1]
            bw, bh = xs.stop - xs.start, ys.stop - ys.start
            if bw * bh > p["max_box_tile_fraction"] * w * h:
                continue
            if np.count_nonzero(lm[ys, xs] == v) < p["box_min_purity"] * bw * bh:
                continue
            boxes.append([float(xs.start), float(ys.start), float(bw), float(bh)])
            box_labels.append(values[v])
            kept += 1
            if kept >= p["max_boxes_per_class"]:
                break
    if not present:
        return None
    region_labels = sorted({values[v] for v in present})
    dominant = max(values, key=lambda v: (counts[v], -v))
    if classify and annotated and counts[dominant] >= p["tile_label_purity"] * annotated:
        labels = [values[dominant]]
    else:
        labels = region_labels if len(region_labels) > 1 else []
    return clean, {"labels": labels, "mask_values": {str(v): values[v] for v in present}, "mask_labels": region_labels,
                   "boxes": boxes, "box_labels": box_labels, "count": None, "size": [int(w), int(h)],
                   "annotated": round(annotated / (w * h), 4)}


def _tissue_params(a: dict) -> dict:
    t = a.get("tile") or {}
    p = {"size": int(t.get("size", 384)), "max_side": int(t.get("max_side", 512)),
         "min_annotated": float(t.get("min_annotated", 0.9)), "min_annotated_grounded": float(t.get("min_annotated_grounded", 0.5)),
         "min_region_area": int(a.get("min_region_area", 1024)), "max_box_tile_fraction": float(a.get("max_box_tile_fraction", 0.6)),
         "box_min_purity": float(a.get("box_min_purity", 0.5)), "max_boxes_per_class": int(a.get("max_boxes_per_class", 10)),
         "tile_label_purity": float(a.get("tile_label_purity", 0.9)), "jpeg_quality": int(a.get("jpeg_quality", 95))}
    if not 0.0 < p["min_annotated_grounded"] <= p["min_annotated"] <= 1.0:
        raise AdapterError("tile needs 0 < min_annotated_grounded <= min_annotated <= 1")
    return p


def _iter_tissue(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    values, nulls = _mask_values(ctx)
    p = _tissue_params(a)
    mroot = ctx.raw / a["masks_root"]
    tiles_dir, masks_dir = ctx.raw / "_derived" / "tissue_tiles", ctx.raw / "_derived" / "tissue_masks"
    for path, rel, split, slide, rect in _roi_list(ctx):
        g = _group(ctx, rel, slide)
        mpath = mroot / path.name
        if not mpath.exists():
            ctx.stats["skip:no_mask"] += 1
            continue
        with Image.open(mpath) as im:
            if im.mode != "L":
                raise AdapterError(f"{mpath.name}: mask mode {im.mode}, expected 8-bit L")
            lm = np.asarray(im)
        unknown = sorted(set(np.unique(lm).tolist()) - set(values) - nulls)
        if unknown:
            raise AdapterError(f"{mpath.name}: mask values {unknown} are not in mask_values")
        with Image.open(path) as im:
            if im.size != (lm.shape[1], lm.shape[0]):
                ctx.stats["skip:image_mask_size_mismatch"] += 1
                continue
            rgb = im.convert("RGB")
        if rgb.size != (rect[2] - rect[0], rect[3] - rect[1]):
            ctx.stats["roi_size_differs_from_name"] += 1
        ctx.stats["rois"] += 1
        stem = safe_name(path.stem)
        H, W = lm.shape
        for y, th in grid(H, p["size"], p["max_side"]):
            for x, tw in grid(W, p["size"], p["max_side"]):
                t = lm[y:y + th, x:x + tw]
                n_ann = int(np.isin(t, list(values)).sum())
                if n_ann < p["min_annotated_grounded"] * tw * th:
                    ctx.stats["skip:tile_mostly_unannotated"] += 1
                    continue
                got = tile_fields(t, values, p, classify=n_ann >= p["min_annotated"] * tw * th)
                if got is None:
                    ctx.stats["skip:tile_without_region"] += 1
                    continue
                clean, fields = got
                base = f"{stem}__x{x}_y{y}_w{tw}_h{th}"
                ipath, kpath = tiles_dir / f"{base}.jpg", masks_dir / f"{base}.png"
                ctx.stats["tiles_written"] += save_once(rgb.crop((x, y, x + tw, y + th)), ipath, format="JPEG",
                                                        quality=p["jpeg_quality"], subsampling=0)
                ctx.stats["masks_written"] += write_if_changed(clean, kpath)
                annotated = fields.pop("annotated")
                rec = ctx.record(ipath, f"{rel}#x{x}_y{y}_w{tw}_h{th}", split, group_override=g, mask=str(kpath), **fields)
                rec.update(roi=path.name, tile=[x, y, tw, th], annotated=annotated)
                n = len(fields["labels"])
                ctx.stats[f"tile_label:{fields['labels'][0] if n == 1 else ('mixed' if n else 'none')}"] += 1
                for lab in fields["mask_labels"]:
                    ctx.stats[f"tiles_with_region:{lab}"] += 1
                for lab in fields["box_labels"]:
                    ctx.stats[f"boxes:{lab}"] += 1
                yield rec


# ---- mode 'cells': count / detection windows of lymphocytes and plasma cells --------------------------------------------
def slide_cells(path: Path, groups: dict[str, str], stats: Counter) -> tuple[set, np.ndarray]:
    """(ROI rectangles, cell boxes [[x0, y0, x1, y1]] in WSI pixels) of one slide's ASAP XML. groups maps every expected
    PartOfGroup to 'cell', 'roi' or 'tissue'; any other group raises. A rectangle / box is the extent of its coordinates
    (ROI polygons are axis-aligned rectangles drawn with 9-12 points, within 1 px)."""
    rois, cells = set(), []
    for group, _, pts in read_asap(path):
        role = groups.get(group)
        if role is None:
            raise AdapterError(f"{path.name}: unexpected annotation group {group!r}")
        if role == "tissue" or not pts:
            continue
        xs, ys = [q[0] for q in pts], [q[1] for q in pts]
        if role == "roi":
            rois.add(tuple(int(round(v)) for v in (min(xs), min(ys), max(xs), max(ys))))
        else:
            cells.append((min(xs), min(ys), max(xs), max(ys)))
            stats[f"cell_box:{max(xs) - min(xs):g}x{max(ys) - min(ys):g}"] += 1
            if len(pts) != 4:
                stats["cell_polygons_not_4_points"] += 1
    return rois, np.array(cells, dtype=np.float64).reshape(-1, 4)


def collapse_duplicates(cells: np.ndarray, min_dist: float) -> tuple[np.ndarray, int]:
    """(cells, number dropped): every cell whose box centre lies closer than min_dist px to the centre of an earlier kept
    cell (file order) is dropped, since it is one cell marked twice. min_dist <= 0 keeps every cell."""
    if min_dist <= 0 or len(cells) < 2:
        return cells, 0
    c = (cells[:, :2] + cells[:, 2:]) / 2
    keep: list[int] = []
    for i in range(len(c)):
        if keep and (np.hypot(c[keep, 0] - c[i, 0], c[keep, 1] - c[i, 1]) < min_dist).any():
            continue
        keep.append(i)
    return cells[keep], len(cells) - len(keep)


def window_candidates(boxes: np.ndarray, width: int, height: int, p: dict) -> dict[int, list[tuple[int, int, int]]]:
    """{count: [(x, y, size)]} of the square windows inside the ROI, on a stride grid, in which every cell box lies
    wholly inside (at least guard_px from the border) or wholly outside (at least guard_px away), with min_count..max_count
    cells inside."""
    out: dict[int, list] = {n: [] for n in range(p["min_count"], p["max_count"] + 1)}
    g = p["guard_px"]
    bx0, by0, bx1, by1 = (boxes[:, i] for i in range(4))
    for s in p["sizes"]:
        xs = np.arange(0, width - s + 1, p["stride"])
        if not len(xs) or height < s:
            continue
        in_x = (bx0[None, :] >= xs[:, None] + g) & (bx1[None, :] <= xs[:, None] + s - g)
        out_x = (bx1[None, :] <= xs[:, None] - g) | (bx0[None, :] >= xs[:, None] + s + g)
        for y in range(0, height - s + 1, p["stride"]):
            in_y = (by0 >= y + g) & (by1 <= y + s - g)
            out_y = (by1 <= y - g) | (by0 >= y + s + g)
            inside = in_x & in_y[None, :]
            clean = ~(~inside & ~(out_x | out_y[None, :])).any(axis=1)
            n = inside.sum(axis=1)
            for i in np.flatnonzero(clean & (n >= p["min_count"]) & (n <= p["max_count"])):
                out[int(n[i])].append((int(xs[i]), int(y), int(s)))
    return out


def window_iou(a: tuple[int, int, int], b: tuple[int, int, int]) -> float:
    """IoU of two square windows (x, y, size)."""
    ix = max(0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[1] + a[2], b[1] + b[2]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / (a[2] ** 2 + b[2] ** 2 - inter)


def box_iou(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    """IoU of two boxes (x0, y0, x1, y1)."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def pick_windows(cands: dict[int, list], p: dict, rng: random.Random) -> list[tuple[int, int, int]]:
    """Up to max_per_roi windows spread over the counts: rounds over the counts in increasing order, each round taking one
    random candidate per count whose IoU with every window taken so far is <= max_iou."""
    queues = {n: rng.sample(c, len(c)) for n, c in sorted(cands.items()) if c}
    picked: list[tuple[int, int, int]] = []
    while queues and len(picked) < p["max_per_roi"]:
        for n in sorted(queues):
            q = queues[n]
            while q:
                w = q.pop()
                if all(window_iou(w, o) <= p["max_iou"] for o in picked):
                    picked.append(w)
                    break
            if not q:
                del queues[n]
            if len(picked) >= p["max_per_roi"]:
                break
    return picked


def _cells_params(a: dict) -> dict:
    w = a.get("windows") or {}
    p = {"sizes": [int(s) for s in w.get("sizes", [128, 192, 256])], "stride": int(w.get("stride", 32)),
         "guard_px": int(w.get("guard_px", 2)), "min_count": int(w.get("min_count", 1)), "max_count": int(w.get("max_count", 10)),
         "max_per_roi": int(w.get("max_per_roi", 24)), "max_iou": float(w.get("max_iou", 0.3)),
         "duplicate_px": float(a.get("duplicate_px", 0)), "jpeg_quality": int(a.get("jpeg_quality", 95))}
    if not 1 <= p["min_count"] <= p["max_count"] <= 10:
        raise AdapterError("windows need 1 <= min_count <= max_count <= 10 (detection answers hold at most 10 boxes)")
    return p


def _iter_cells(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    label_values = {str(k): v for k, v in (a.get("label_values") or {}).items()}
    groups = dict(a.get("xml_groups") or {})
    cell_groups = [k for k, v in groups.items() if v == "cell"]
    if len(cell_groups) != 1 or label_values.get(cell_groups[0]) not in natives or set(label_values.values()) != natives:
        raise AdapterError("xml_groups needs exactly one 'cell' group, mapped by label_values to the registry native")
    native = label_values[cell_groups[0]]
    p = _cells_params(a)
    key = (ctx.entry.get("source") or {}).get("download_group") or ctx.entry["id"]
    xml_root, mroot = ctx.raw / a["xml_root"], ctx.raw / a["masks_root"]
    out_dir = ctx.raw / "_derived" / "cell_windows"
    slides: dict[str, tuple] = {}
    for path, rel, split, slide, rect in _roi_list(ctx):
        g = _group(ctx, rel, slide)
        if slide not in slides:
            xml = xml_root / f"{slide}.xml"
            slides[slide] = None
            if xml.exists():
                rois, cells = slide_cells(xml, groups, ctx.stats)
                cells, dropped = collapse_duplicates(cells, p["duplicate_px"])
                ctx.stats["duplicate_cells_collapsed"] += dropped
                slides[slide] = (rois, cells)
        if slides[slide] is None:
            ctx.stats["skip:no_xml"] += 1
            continue
        rois, cells = slides[slide]
        if rect not in rois:
            ctx.stats["skip:roi_not_in_xml"] += 1
            continue
        x1, y1, x2, y2 = rect
        cx, cy = (cells[:, 0] + cells[:, 2]) / 2, (cells[:, 1] + cells[:, 3]) / 2
        n_mine = int(((cx >= x1) & (cx < x2) & (cy >= y1) & (cy < y2)).sum())     # cells of this ROI (centre inside)
        g_px = p["guard_px"]
        # every box reaching into the ROI or its guard band, in ROI pixels: a cell centred just outside the ROI can never
        # be inside a window, but it must not be cut by one either (window_candidates rejects windows that cut a box)
        near = cells[(cells[:, 2] > x1 - g_px) & (cells[:, 0] < x2 + g_px) & (cells[:, 3] > y1 - g_px) &
                     (cells[:, 1] < y2 + g_px)] - np.array([x1, y1, x1, y1], dtype=np.float64)
        cohort = "rumc" if slide.startswith("TC_") else "jb"
        ctx.stats[f"rois:{cohort}"] += 1
        ctx.stats[f"cells_in_rois:{cohort}"] += n_mine
        ctx.stats["cells_reaching_in_from_outside"] += len(near) - n_mine
        if not n_mine:
            ctx.stats["rois_without_cells"] += 1                 # not annotated for cells: no window
            continue
        with Image.open(path) as im:
            rgb = im.convert("RGB")
        W, H = rgb.size
        mpath, lm = mroot / path.name, None
        if mpath.exists():
            with Image.open(mpath) as im:
                lm = np.asarray(im)
        rng = random.Random(f"{key}::{path.name}")
        cands = window_candidates(near, W, H, p)
        ctx.stats["window_candidates"] += sum(len(c) for c in cands.values())
        stem = safe_name(path.stem)
        for x, y, s in sorted(pick_windows(cands, p, rng)):
            inside = (near[:, 0] >= x + g_px) & (near[:, 1] >= y + g_px) & \
                     (near[:, 2] <= x + s - g_px) & (near[:, 3] <= y + s - g_px)
            sel = near[inside]
            boxes = [[float(b[0] - x), float(b[1] - y), float(b[2] - b[0]), float(b[3] - b[1])] for b in sel]
            comps = []
            if lm is not None:
                for b in sel:
                    comps.append(int(lm[min(H - 1, int((b[1] + b[3]) / 2)), min(W - 1, int((b[0] + b[2]) / 2))]))
            ipath = out_dir / f"{stem}__x{x}_y{y}_s{s}.jpg"
            ctx.stats["windows_written"] += save_once(rgb.crop((x, y, x + s, y + s)), ipath, format="JPEG",
                                                      quality=p["jpeg_quality"], subsampling=0)
            rec = ctx.record(ipath, f"{rel}#x{x}_y{y}_s{s}", split, group_override=g, labels=[native], boxes=boxes,
                             box_labels=[native] * len(boxes), count=len(boxes), detection_ok=True, size=[s, s])
            rec.update(roi=path.name, window=[x, y, s], compartments=comps)
            ctx.stats[f"windows:count{len(boxes)}"] += 1
            ctx.stats[f"windows:size{s}"] += 1
            for c in comps:
                ctx.stats[f"window_cells_on_mask_value:{c}"] += 1
            yield rec


# ---- mode 'bulk': low-magnification views of the WSIBULK slides ------------------------------------------------------
def lzw_decode(data: bytes) -> bytes:
    """TIFF LZW (compression 5): MSB-first codes of 9-12 bits, ClearCode 256, EoiCode 257, early change."""
    out = bytearray()
    table = [bytes([i]) for i in range(256)] + [b"", b""]
    pos, nbits, prev, nbits_total = 0, 9, None, len(data) * 8
    padded = data + b"\0\0\0"
    while pos + nbits <= nbits_total:
        byte = pos >> 3
        code = (int.from_bytes(padded[byte:byte + 3], "big") >> (24 - (pos & 7) - nbits)) & ((1 << nbits) - 1)
        pos += nbits
        if code == 257:
            break
        if code == 256:
            del table[258:]
            nbits, prev = 9, None
            continue
        if prev is None:
            entry = table[code]
        else:
            entry = table[code] if code < len(table) else prev + prev[:1]
            table.append(prev + entry[:1])
        out += entry
        prev = entry
        if len(table) + 1 >= (1 << nbits) and nbits < 12:
            nbits += 1
    return bytes(out)


def read_tiff_page(path: Path, page: int) -> np.ndarray:
    """One page of a tiled 8-bit single-channel TIFF (uncompressed or LZW without predictor) as an HxW uint8 array; sparse
    tiles (byte count 0, as in the TIGER mask pyramids, which libtiff refuses) are 0."""
    from data_engine.fetchers import tiff_ifds, tiff_ints
    with open(path, "rb") as f:
        bo, ifds = tiff_ifds(f)
        t = ifds[page]

        def one(tag, default=None):
            return tiff_ints(f, bo, t[tag])[0] if tag in t else default
        w, h, tw, th = one(256), one(257), one(322), one(323)
        comp, bits, spp, pred = one(259, 1), one(258, 8), one(277, 1), one(317, 1)
        if None in (tw, th) or comp not in (1, 5) or bits != 8 or spp != 1 or pred != 1:
            raise AdapterError(f"{path.name} page {page}: not a tiled 8-bit single-channel LZW/raw TIFF")
        offs, cnts = tiff_ints(f, bo, t[324]), tiff_ints(f, bo, t[325])
        nx, ny = -(-w // tw), -(-h // th)
        out = np.zeros((ny * th, nx * tw), np.uint8)
        for i, (o, c) in enumerate(zip(offs, cnts)):
            if not c:
                continue
            f.seek(o)
            raw = f.read(c)
            raw = lzw_decode(raw) if comp == 5 else raw
            tile = np.frombuffer(raw[:tw * th].ljust(tw * th, b"\0"), np.uint8).reshape(th, tw)
            ty, tx = divmod(i, nx)
            out[ty * th:(ty + 1) * th, tx * tw:(tx + 1) * tw] = tile
    return out[:h, :w]


def tiff_page_sizes(path: Path) -> list[tuple[int, int]]:
    from data_engine.fetchers import tiff_ifds, tiff_ints
    with open(path, "rb") as f:
        bo, ifds = tiff_ifds(f)
        return [(tiff_ints(f, bo, t[256])[0], tiff_ints(f, bo, t[257])[0]) for t in ifds]


def tissue_mask(rgb: np.ndarray, min_saturation: float) -> np.ndarray:
    """Tissue = HSV saturation above min_saturation (H&E stains are saturated, glass is grey-white), opened 3 x 3."""
    a = rgb.astype(np.float32)
    mx, mn = a.max(axis=2), a.min(axis=2)
    sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1), 0)
    return ndimage.binary_opening(sat > min_saturation, structure=np.ones((3, 3), bool))


def fill_polygon(pts: np.ndarray, w: int, h: int) -> np.ndarray:
    """Even-odd fill of one polygon (vertices in view pixel units) on a w x h view: pixel (r, c) is True when its centre
    (c + 0.5, r + 0.5) lies inside (the PUMA adapter's convention; rows are crossed half-open so a vertex counts once)."""
    out = np.zeros((h, w), dtype=bool)
    if len(pts) < 3 or w <= 0 or h <= 0:
        return out
    e = np.concatenate([pts, np.roll(pts, -1, axis=0)], axis=1)
    e = e[e[:, 1] != e[:, 3]]                              # horizontal edges never cross a row centre
    if not len(e):
        return out
    ymin, ymax = np.minimum(e[:, 1], e[:, 3]), np.maximum(e[:, 1], e[:, 3])
    r0 = np.clip(np.ceil(ymin - 0.5), 0, h).astype(np.int64)
    r1 = np.clip(np.ceil(ymax - 0.5), 0, h).astype(np.int64)
    n = np.maximum(r1 - r0, 0)
    if not n.sum():
        return out
    idx = np.repeat(np.arange(len(e)), n)
    rows = np.repeat(r0, n) + (np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n))
    xa, ya, xb, yb = e[idx, 0], e[idx, 1], e[idx, 2], e[idx, 3]
    x = xa + (rows + 0.5 - ya) * (xb - xa) / (yb - ya)
    cols = np.clip(np.ceil(x - 0.5), 0, w).astype(np.int64)        # first pixel whose centre is >= the crossing
    toggles = np.bincount(rows * (w + 1) + cols, minlength=h * (w + 1)).reshape(h, w + 1)
    return (np.cumsum(toggles, axis=1)[:, :w] & 1).astype(bool)


def rasterize(polys: list[list[tuple[float, float]]], scale: float, x0: float, y0: float, w: int, h: int) -> np.ndarray:
    """Union of the polygons (level-0 px) on a w x h view whose top-left pixel is (x0, y0) at 1/scale of level 0:
    level-0 point (X, Y) maps to view (X / scale - x0, Y / scale - y0); pixel-centre sampling (fill_polygon)."""
    out = np.zeros((h, w), dtype=bool)
    for pts in polys:
        if len(pts) >= 3:
            out |= fill_polygon(np.asarray(pts, dtype=np.float64) / scale - np.array([x0, y0], dtype=np.float64), w, h)
    return out


def region_fields(region: np.ndarray, label: str, min_area: int, speck: int, max_boxes: int) -> tuple[np.ndarray, dict]:
    """(cleaned 0/1 map, record fields) of a view: components (8-connected) under `speck` px are removed; boxes for
    components of >= min_area px, largest first. detection_ok: 1..max_boxes boxes, no component between speck and
    min_area px (it would be unboxed) and none touching the view border."""
    lab, n = ndimage.label(region, structure=EIGHT)
    areas = np.bincount(lab.ravel())
    areas[0] = 0
    keep = np.flatnonzero(areas >= speck)
    clean = np.isin(lab, keep) & (lab > 0)
    slices = ndimage.find_objects(lab)
    h, w = region.shape
    boxes, small, touching = [], 0, False
    for i in sorted(keep, key=lambda j: (-areas[j], j)):
        ys, xs = slices[i - 1]
        if areas[i] < min_area:
            small += 1
            continue
        boxes.append([float(xs.start), float(ys.start), float(xs.stop - xs.start), float(ys.stop - ys.start)])
        touching |= xs.start == 0 or ys.start == 0 or xs.stop == w or ys.stop == h
    det = 1 <= len(boxes) <= max_boxes and not small and not touching
    fields = {"labels": [label], "boxes": boxes, "box_labels": [label] * len(boxes), "count": len(boxes) if det else None,
              "detection_ok": det, "size": [int(w), int(h)],
              "mask_values": {"1": label} if clean.any() else None, "mask_labels": [label] if clean.any() else []}
    return clean.astype(np.uint8), fields


def outline_points(polys: list[list[tuple[float, float]]], rng: random.Random, n: int) -> list[tuple[float, float]]:
    """n points drawn uniformly along the polygon outlines (level-0 px)."""
    segs = []
    for pts in polys:
        for (xa, ya), (xb, yb) in zip(pts, pts[1:] + pts[:1]):
            segs.append((xa, ya, xb, yb, math.hypot(xb - xa, yb - ya)))
    total = sum(s[4] for s in segs)
    if not total:
        return []
    cum = np.cumsum([s[4] for s in segs])
    out = []
    for _ in range(n):
        r = rng.random() * total
        i = min(int(np.searchsorted(cum, r)), len(segs) - 1)
        xa, ya, xb, yb, ln = segs[i]
        t = (r - (cum[i] - ln)) / ln if ln else 0.0
        out.append((xa + t * (xb - xa), ya + t * (yb - ya)))
    return out


def tissue_sections(occupied: np.ndarray, gap_px: int) -> list[tuple[int, int, int, int]]:
    """Bounding boxes (x0, y0, x1, y1) of the groups of foreground pixels of `occupied` that lie less than about gap_px
    apart (8-connected after a dilation by gap_px // 2), ordered top to bottom, then left to right."""
    grown = ndimage.binary_dilation(occupied, iterations=gap_px // 2) if gap_px >= 2 else occupied
    lab, _ = ndimage.label(grown, structure=EIGHT)
    out = []
    for i, sl in enumerate(ndimage.find_objects(lab), start=1):
        if sl is None:
            continue
        sub = occupied[sl] & (lab[sl] == i)
        if not sub.any():
            continue
        rows, cols = np.flatnonzero(sub.any(axis=1)), np.flatnonzero(sub.any(axis=0))
        ys, xs = sl
        out.append((int(xs.start + cols[0]), int(ys.start + rows[0]), int(xs.start + cols[-1] + 1), int(ys.start + rows[-1] + 1)))
    return sorted(out, key=lambda b: (b[1], b[0]))


def _bulk_params(a: dict) -> dict:
    v, b = a.get("view") or {}, a.get("border_views") or {}
    return {"max_side": int(v.get("max_side", 1280)), "margin_px": int(v.get("margin_px", 16)),
            "section_gap_mm": float(v.get("section_gap_mm", 2.0)), "section_max_iou": float(v.get("section_max_iou", 0.5)),
            "min_saturation": float(a.get("tissue_min_saturation", 0.07)), "min_tissue_px": int(a.get("min_tissue_px", 64)),
            "border_size": int(b.get("size", 512)), "per_slide": int(b.get("per_slide", 4)),
            "bulk_frac": [float(x) for x in b.get("bulk_frac", [0.05, 0.95])], "min_tissue_frac": float(b.get("min_tissue_frac", 0.25)),
            "max_iou": float(b.get("max_iou", 0.25)), "attempts": int(b.get("attempts", 64)),
            "min_area_mm2": float(a.get("min_area_mm2", 0.05)), "speck_px": int(a.get("speck_px", 16)),
            "max_boxes": int(a.get("max_boxes", 10)), "jpeg_quality": int(a.get("jpeg_quality", 95))}


class _Slide:
    """One WSIBULK slide: its .levels.tif frames (decoded on first use) and level geometry."""

    def __init__(self, lpath: Path, meta: dict):
        self.path, self.levels = lpath, meta["levels"]               # frame k of the .levels.tif = levels[k]
        self.ds = [float(lv["downsample"][0]) for lv in self.levels]
        self._img: dict[int, np.ndarray] = {}

    def image(self, k: int) -> np.ndarray:
        if k not in self._img:
            Image.MAX_IMAGE_PIXELS = None                          # coarse levels of ledger-approved slides (trusted source)
            with Image.open(self.path) as im:
                im.seek(k)
                self._img[k] = np.asarray(im.convert("RGB"))
        return self._img[k]

    def fit(self, box0: tuple[float, float, float, float], max_side: int, margin: int) -> tuple[int, tuple[int, int, int, int]]:
        """(frame, (x0, y0, x1, y1) in that frame's pixels) of the finest kept level at which the level-0 box plus margin
        fits max_side (the coarsest kept level otherwise), clipped to the level."""
        for k in range(len(self.levels)):
            lw, lh = self.levels[k]["size"]
            d = self.ds[k]
            x0, y0 = max(0, int(box0[0] / d) - margin), max(0, int(box0[1] / d) - margin)
            x1, y1 = min(lw, int(math.ceil(box0[2] / d)) + margin), min(lh, int(math.ceil(box0[3] / d)) + margin)
            if max(x1 - x0, y1 - y0) <= max_side or k == len(self.levels) - 1:
                return k, (x0, y0, x1, y1)
        raise AdapterError(f"{self.path.name}: no kept level")


def _iter_bulk(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    label_values = {str(k): v for k, v in (a.get("label_values") or {}).items()}
    group_name = a.get("xml_group")
    if label_values.get(group_name) not in natives or set(label_values.values()) != natives:
        raise AdapterError("label_values must map xml_group to the registry native")
    native = label_values[group_name]
    mask_value = {int(k): v for k, v in (a.get("mask_values") or {}).items()}
    if set(mask_value.values()) != {native}:
        raise AdapterError("mask_values must map the mask TIF's region value(s) to the registry native")
    p = _bulk_params(a)
    key = (ctx.entry.get("source") or {}).get("download_group") or ctx.entry["id"]
    out_dir = ctx.raw / "_derived" / "bulk_views"
    slides = ctx.glob(a["images_glob"])
    _expect(ctx, "expected_slides", len(slides), "slide level files")
    for lpath in slides:
        rel = lpath.relative_to(ctx.raw).as_posix()
        slide = lpath.name.removesuffix(".levels.tif")
        split = ctx.official_split(rel)
        if not ctx.usable(split):
            continue
        g = _group(ctx, rel, slide)
        meta_path, xml, mpath = lpath.with_name(f"{slide}.levels.json"), ctx.raw / a["xml_root"] / f"{slide}.xml", \
            ctx.raw / a["masks_root"] / f"{slide}.tif"
        if not (meta_path.exists() and xml.exists()):
            ctx.stats["skip:no_levels_json_or_xml"] += 1
            continue
        meta = json.loads(meta_path.read_text())
        ann = read_asap(xml)
        others = sorted({grp for grp, _, _ in ann if grp != group_name})
        if others:
            ctx.stats["skip:unexpected_xml_group"] += 1           # reported; the slide is not used
            ctx.stats.update(f"unexpected_xml_group:{o}" for o in others)
            continue
        polys = [pts for _, _, pts in ann if len(pts) >= 3]
        if not polys:
            ctx.stats["skip:no_region_polygon"] += 1
            continue
        res = meta.get("level0_resolution") or {}
        per_unit = {2: 25400.0, 3: 10000.0}.get(res.get("resolution_unit"))
        if not (per_unit and res.get("x_resolution")):
            ctx.stats["skip:no_resolution"] += 1
            continue
        mpp0 = per_unit / float(res["x_resolution"])
        sl = _Slide(lpath, meta)
        cohort = "rumc" if slide.startswith("TC_") else "jb"
        stem = safe_name(slide)

        def view(kind: str, k: int, box: tuple[int, int, int, int], check_mask: bool) -> dict | None:
            x0, y0, x1, y1 = box
            d, mpp = sl.ds[k], mpp0 * sl.ds[k]
            region = rasterize(polys, d, x0, y0, x1 - x0, y1 - y0)
            min_area = max(p["speck_px"], int(round(p["min_area_mm2"] * 1e6 / mpp ** 2)))
            clean, fields = region_fields(region, native, min_area, p["speck_px"], p["max_boxes"])
            if not fields["mask_labels"]:
                ctx.stats[f"skip:{kind}_view_without_region"] += 1
                return None
            iou = None
            if check_mask and mpath.exists():
                sizes = tiff_page_sizes(mpath)
                if tuple(sl.levels[k]["size"]) in sizes:
                    mk = read_tiff_page(mpath, sizes.index(tuple(sl.levels[k]["size"])))
                    vals = set(np.unique(mk).tolist()) - {0}
                    if vals - set(mask_value):
                        raise AdapterError(f"{mpath.name}: mask values {sorted(vals)} not in mask_values")
                    mcrop = np.isin(mk[y0:y1, x0:x1], list(mask_value))
                    union = int((mcrop | region).sum())
                    iou = round(float((mcrop & region).sum() / union), 4) if union else None
                else:
                    ctx.stats["mask_check:no_matching_page"] += 1
            if iou is not None:
                ctx.stats[f"mask_iou:{'>=0.95' if iou >= 0.95 else '0.9-0.95' if iou >= 0.9 else '<0.9'}"] += 1
            name = f"{stem}__{kind}_d{int(round(d))}_x{x0}_y{y0}_w{x1 - x0}_h{y1 - y0}"
            ipath, kpath = out_dir / f"{name}.jpg", out_dir / f"{name}_mask.png"
            ctx.stats["views_written"] += save_once(Image.fromarray(np.ascontiguousarray(sl.image(k)[y0:y1, x0:x1])), ipath,
                                                    format="JPEG", quality=p["jpeg_quality"], subsampling=0)
            write_if_changed(clean, kpath)
            ctx.stats[f"views:{kind}"] += 1
            ctx.stats[f"{kind}_view_downsample:{int(round(d))}"] += 1
            ctx.stats[f"{kind}_views_detection_ok"] += fields["detection_ok"]
            return {"mask": str(kpath), "image": ipath, "fields": fields,
                    "extra": {"view": kind, "level_downsample": d, "mpp": round(mpp, 4), "mask_iou": iou, "cohort": cohort,
                              "view_box_level0": [round(x0 * d), round(y0 * d), round(x1 * d), round(y1 * d)]}}

        def emit(v: dict, suffix: str) -> dict:
            rec = ctx.record(v["image"], f"{rel}#{suffix}", split, group_override=g, mask=v["mask"], **v["fields"])
            rec.update(v["extra"])
            ctx.stats["regions_boxed"] += len(v["fields"]["boxes"])
            return rec

        # tissue (saturated pixels, components >= min_tissue_px) and bulk at the coarsest kept level
        kc = len(sl.levels) - 1
        dc = sl.ds[kc]
        cw, ch = sl.levels[kc]["size"]
        tis = tissue_mask(sl.image(kc), p["min_saturation"])
        lab, _ = ndimage.label(tis, structure=EIGHT)
        areas = np.bincount(lab.ravel())
        areas[0] = 0
        tis = np.isin(lab, np.flatnonzero(areas >= p["min_tissue_px"])) & (lab > 0)
        if not tis.any():
            ctx.stats["no_tissue_detected"] += 1
        bulk_c = rasterize(polys, dc, 0, 0, cw, ch)
        occupied = tis | bulk_c
        xs_all, ys_all = [x for pts in polys for x, _ in pts], [y for pts in polys for _, y in pts]
        whole0 = (min(xs_all), min(ys_all), max(xs_all), max(ys_all))
        if occupied.any():
            rows, cols = np.flatnonzero(occupied.any(axis=1)), np.flatnonzero(occupied.any(axis=0))
            whole0 = (min(whole0[0], cols[0] * dc), min(whole0[1], rows[0] * dc),
                      max(whole0[2], (cols[-1] + 1) * dc), max(whole0[3], (rows[-1] + 1) * dc))
        k_whole, box = sl.fit(whole0, p["max_side"], p["margin_px"])
        shown = [(k_whole, tuple(c * sl.ds[k_whole] for c in box))]   # (level, level-0 box) of the views of this slide
        v = view("whole", k_whole, box, check_mask=True)
        if v:
            yield emit(v, "whole")
        # section views: groups of tissue more than section_gap_mm apart (serial sections, separate cores), each with bulk;
        # a section whose view would repeat one already made (level-0 box IoU > section_max_iou) is left out
        sections = tissue_sections(occupied, int(round(p["section_gap_mm"] * 1000 / (mpp0 * dc))))
        ctx.stats[f"slides_with_sections:{min(len(sections), 5)}"] += 1
        if len(sections) > 1:
            for j, (sx0, sy0, sx1, sy1) in enumerate(sections):
                if not bulk_c[sy0:sy1, sx0:sx1].any():
                    ctx.stats["sections_without_bulk"] += 1
                    continue
                k, sbox = sl.fit((sx0 * dc, sy0 * dc, sx1 * dc, sy1 * dc), p["max_side"], p["margin_px"])
                b0 = tuple(c * sl.ds[k] for c in sbox)
                if any(box_iou(b0, o) > p["section_max_iou"] for _, o in shown):
                    ctx.stats["sections_repeating_a_view"] += 1
                    continue
                v = view("section", k, sbox, check_mask=False)
                if v:
                    shown.append((k, b0))
                    yield emit(v, f"section{j}")
        # border views: zoom-ins at the finest kept level, only when the whole view is coarser; a window lying wholly inside
        # a section view of that level would only repeat its pixels and is left out
        if k_whole == 0 or p["per_slide"] <= 0:
            continue
        same_level = [o for k, o in shown if k == 0]
        fine = sl.image(0)
        fh, fw = fine.shape[:2]
        s, mpp_f = p["border_size"], mpp0 * sl.ds[0]
        min_area_f = max(p["speck_px"], int(round(p["min_area_mm2"] * 1e6 / mpp_f ** 2)))
        rng = random.Random(f"{key}::{slide}::border")
        taken: list[tuple[int, int, int]] = []
        for px, py in outline_points(polys, rng, p["attempts"]):
            if len(taken) >= p["per_slide"] or fw < s or fh < s:
                break
            x0 = int(min(max(0, round(px / sl.ds[0] - s / 2)), fw - s))
            y0 = int(min(max(0, round(py / sl.ds[0] - s / 2)), fh - s))
            w = (x0, y0, s)
            if any(window_iou(w, o) > p["max_iou"] for o in taken):
                continue
            wb = (x0 * sl.ds[0], y0 * sl.ds[0], (x0 + s) * sl.ds[0], (y0 + s) * sl.ds[0])
            if any(wb[0] >= o[0] and wb[1] >= o[1] and wb[2] <= o[2] and wb[3] <= o[3] for o in same_level):
                ctx.stats["border_rejected:inside_a_section_view"] += 1
                continue
            crop = fine[y0:y0 + s, x0:x0 + s]
            tis_w = tissue_mask(crop, p["min_saturation"])
            reg = rasterize(polys, sl.ds[0], x0, y0, s, s)
            n_t = int(tis_w.sum())
            if n_t < p["min_tissue_frac"] * s * s:
                ctx.stats["border_rejected:little_tissue"] += 1
                continue
            frac = float((reg & tis_w).sum()) / n_t
            if not p["bulk_frac"][0] <= frac <= p["bulk_frac"][1]:
                ctx.stats["border_rejected:bulk_fraction"] += 1
                continue
            bclean, bfields = region_fields(reg, native, min_area_f, p["speck_px"], p["max_boxes"])
            if not bfields["mask_labels"]:
                continue
            bfields.update(detection_ok=False, count=None)        # regions run past the window border: not exhaustive
            taken.append(w)
            bname = f"{stem}__border_d{int(round(sl.ds[0]))}_x{x0}_y{y0}_s{s}"
            ipath, kpath = out_dir / f"{bname}.jpg", out_dir / f"{bname}_mask.png"
            ctx.stats["views_written"] += save_once(Image.fromarray(np.ascontiguousarray(crop)), ipath, format="JPEG",
                                                    quality=p["jpeg_quality"], subsampling=0)
            write_if_changed(bclean, kpath)
            rec = ctx.record(ipath, f"{rel}#border_x{x0}_y{y0}", split, group_override=g, mask=str(kpath), **bfields)
            rec.update(view="border", level_downsample=sl.ds[0], mpp=round(mpp_f, 4), mask_iou=None, cohort=cohort,
                       view_box_level0=[round(x0 * sl.ds[0]), round(y0 * sl.ds[0]), round((x0 + s) * sl.ds[0]),
                                        round((y0 + s) * sl.ds[0])], bulk_fraction_of_tissue=round(frac, 3))
            ctx.stats["views:border"] += 1
            ctx.stats["regions_boxed"] += len(bfields["boxes"])
            yield rec
