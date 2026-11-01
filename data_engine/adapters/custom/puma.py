"""PUMA adapter (download_group puma): one module for puma_nuclei (adapter_args.mode 'nuclei'), puma_tissue (mode
'tissue') and puma_specimen_type (mode 'specimen_type').

Layout (verified 2026-10-19) under <raw> = /home/prachh/work/mmbu/raw/puma, from Zenodo 15050523 (Version 5; md5 and
byte sizes as the registry refs; the optional 14.2 GB context-ROI zip was not downloaded):
  01_training_dataset_tif_ROIs/training_set_<primary|metastatic>_roi_<NNN>.tif   206 files, 103 primary + 103
      metastatic (training_set_metastatic_roi_103 is .tiff). Uncompressed 8-bit RGBA TIFFs of 1024 x 1024 px, alpha
      255 at every pixel of all 206 (checked), resolution tags 44,186 px/cm = 0.226 um/px. Channels 0-2 are the image.
  01_training_dataset_geojson_nuclei/<stem>_nuclei.geojson    206 QuPath FeatureCollections, 97,429 features (168-1,118
      per ROI; the paper's total). Every feature has properties.objectType 'annotation' and
      properties.classification {name, color}; the names are exactly the ten registry natives (nuclei_tumor 57,419,
      nuclei_lymphocyte 21,643, nuclei_histiocyte 7,168, nuclei_stroma 3,856, nuclei_epithelium 2,211,
      nuclei_apoptosis 1,850, nuclei_endothelium 1,701, nuclei_melanophage 695, nuclei_plasma_cell 520,
      nuclei_neutrophil 366). Colours vary within a class and are not used. Geometry: 97,266 Polygon + 163 MultiPolygon,
      214 hole rings, vertices in ROI pixel coordinates 0..1024 (no offset; mostly integer pixel corners).
  01_training_dataset_geojson_tissue/<stem>_tissue.geojson    206 FeatureCollections, 1,292 features: tissue_tumor (in all
      206 ROIs), tissue_stroma (143), tissue_blood_vessel (117), tissue_epidermis (28), tissue_necrosis (9) and
      tissue_white_background (9; glass, not a class). 1,196 Polygon + 96 MultiPolygon, 649 hole rings, vertices -1..1024.
      Together the polygons cover the ROI (at most 0.2% of an ROI is left unannotated).
Nothing else is in the raw directory, and no file name contains 'test'.

Splits and guard: every file of the record is official PUMA training data (the test sets are hidden on grand-challenge
until 2029 and were never requested). An ROI is used only when its image name matches adapter_args.stem_pattern; any
other file in the image folder is counted (skip:unexpected_file) and never opened. Its annotation files are derived
from the matched stem. Official split = split_default 'train'.

Groups and holdout: group = the ROI stem 'training_set_<primary|metastatic>_roi_<NNN>' (adapter_args.group_from on the
relpath), one ROI per specimen (slide). core's group hash is keyed by download_group puma, so the three entries hold out
the same ROIs.

Rasterization (fill_polygon): even-odd scanline fill of each Polygon (outer ring + holes) in QuPath pixel-corner
coordinates: pixel (row r, column c) belongs to a polygon when its centre (c + 0.5, r + 0.5) lies inside, as QuPath
draws its own label masks. The parts of a MultiPolygon are filled one by one and united.

Mode 'specimen_type': one record per ROI; image = the raw TIFF (consumers read it with render.load_image, whose RGBA
flattening keeps channels 0-2 unchanged because alpha is 255 everywhere, which the adapter checks per ROI:
skip:alpha_not_opaque); label = the specimen-type token of the file name (adapter_args.label_from).

Mode 'tissue': one record per ROI; image = the raw TIFF. The tissue polygons are painted into one 1024 x 1024 label map
in DECREASING area order (ties in file order), so that a polygon lying inside a larger one wins: in metastatic_roi_092 and
primary_roi_051 a blood vessel lies wholly inside a stroma polygon drawn after it, and in primary_roi_026 a tumor
polygon lies wholly inside an epidermis polygon drawn after it; file order would erase all three. The other overlaps
between classes are slivers along shared borders (1-1,000 px). ignore_classes (tissue_white_background) paint 0, so glass
inside a tissue polygon stays unlabelled. Value 0 = unannotated or glass, never a class. Zero-area polygons are counted
(degenerate_polygons: 2 on disk). A class enters the record (mask_values / mask_labels / labels) when it covers
>= min_area_px pixels; pixels of smaller classes are set to 0 in the stored map. An ROI whose only class covers
>= max_fill_frac of it is skipped (skip:single_class_fills_roi: 32 tumor-only ROIs at 100% and one at 98.2%): its region
is the whole image, which a contour overlay cannot outline. The map is written to
<raw>/_derived/tissue_masks_a<min_area_px>/<stem>.png (8-bit, mask_values pixel values); a cached map that differs from
the computed one is rewritten (atomic rename).

Mode 'nuclei': the 1024 x 1024 ROI holds about 470 nuclei, so records are tiles of tile_px x tile_px on a regular grid at
native resolution (40x, 0.23 um/px); each tile is written once as an RGB PNG (channels 0-2) to
<raw>/_derived/nuclei_tiles_t<tile_px>/<stem>_y<Y>_x<X>.png. Repeated annotations of one nucleus are dropped first
(dedup_instances): two polygons with IoU >= dup_iou are a duplicate when they share the class (the later one is dropped;
2 on disk, IoU 0.93 and 0.97) and conflicting otherwise (both dropped; one lymphocyte / tumor pair, IoU 0.86); a polygon
with >= nested_frac of its pixels inside a larger one of the same class is a nested remnant (6 on disk, 1-508 px). Other
overlaps (neighbours drawn over each other, a cell of one class lying over another) are kept. Per tile:
  - label map: every nucleus pixel inside the tile gets its class value (adapter_args.mask_values). Nuclei are painted in
    decreasing area (ties in file order), so where nuclei of different classes overlap the smaller one stays visible
    (overlap_px counts the pixels painted over another class). A class enters mask_values / mask_labels when it covers
    >= mask_min_px pixels of the tile; smaller classes are set to 0. Stored at
    <raw>/_derived/nuclei_masks_t<tile_px>_a<mask_min_px>/<stem>_y<Y>_x<X>.png (8-bit; rewritten when it differs).
  - instances: a nucleus is an instance of the tile when at least min_visible_frac of its pixels and at least min_area
    pixels lie inside the tile (each from its own polygon, not from the label map). Its box is the extent of those
    pixels, in tile pixels [x, y, w, h]. A nucleus cut by a tile border thus counts in the tile holding at least half of
    it, if any (for 97,141 of the 97,418 nuclei that is the tile of its centroid; 185 have no such tile). A multi-part
    nucleus (MultiPolygon) stays one instance, as in the source.
  - border nuclei: a nucleus that shows >= min_area pixels in the tile but holds < min_visible_frac of its pixels there
    is partly visible yet neither boxed nor counted in this tile (tile_instances counts them per class; border_nuclei).
  - detection_ok: every class has <= det_max instances in the tile AND no class with an instance has a border nucleus
    (detection items may ask about any box label; build_shards balances them on the tile's rarest one), so a
    detection answer boxes every nucleus of the asked class that shows in the tile (docs/compliance.md section 7);
    other tiles stay mask- and box-grounded only (detection_dropped_border counts the tiles the border rule removes).
  - count: the largest per-class instance count when it is <= count_max and no class with that count has a border
    nucleus, else None (count_dropped_border). tasks.build.counting_objects asks about the most frequent box label of
    the record, whose count this is (ties have equal counts, and every tied class must be free of border nuclei).
  - labels = the classes of mask_labels and box_labels. Tiles without any nucleus are skipped (skip:empty_tile).
Unknown class names (none on disk) are counted as unknown_label:<name> and their polygons skipped.

Every record also carries specimen_type ('primary' | 'metastatic', from the file name) as an informational field.

Output on the downloaded data (2026-10-24): puma_specimen_type 206 records; puma_tissue 173 records (33 single-class
ROIs skipped); puma_nuclei 3,294 tiles (2 empty tiles skipped) with 97,244 boxed nuclei and 12,268 border nuclei. Of
the 388 tiles in which every class has <= 10 instances, 117 are counted (no border nucleus of the counted class; 110
train, 7 holdout) and 47 are detection_ok (no border nucleus of any boxed class; all train). All three entries hold out
the same 16 ROIs (14 of them in puma_tissue). No unknown labels, no alpha issues, no unexpected files.
"""
from __future__ import annotations

import json
import os
import re
from collections import Counter
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image

from data_engine.adapters.core import AdapterError, Context
from data_engine.guard import assert_not_quarantined

MODES = ("nuclei", "tissue", "specimen_type")
IMAGE_SUFFIXES = (".tif", ".tiff")


# ---- names ------------------------------------------------------------------------------------------------------------
def parse_stem(name: str, pattern: str) -> dict | None:
    """Image file name -> {'stem', 'type', 'n'} when the stem matches stem_pattern and the suffix is .tif / .tiff."""
    p = Path(name)
    if p.suffix.lower() not in IMAGE_SUFFIXES:
        return None
    m = re.match(pattern, p.stem)
    if not m:
        return None
    return {"stem": p.stem, **m.groupdict()}


def get_field(obj: dict, dotted: str):
    """properties.classification.name -> obj['properties']['classification']['name'] (None when absent)."""
    for k in dotted.split("."):
        if not isinstance(obj, dict):
            return None
        obj = obj.get(k)
    return obj


# ---- rasterization ----------------------------------------------------------------------------------------------------
def geometry_polygons(geom: dict) -> list[list[np.ndarray]]:
    """GeoJSON Polygon / MultiPolygon -> [[outer ring, *hole rings] per polygon] as float (n, 2) arrays of x, y."""
    t = (geom or {}).get("type")
    if t == "Polygon":
        polys = [geom["coordinates"]]
    elif t == "MultiPolygon":
        polys = geom["coordinates"]
    else:
        raise AdapterError(f"unsupported geometry type {t!r}")
    return [[np.asarray(ring, dtype=np.float64).reshape(-1, 2) for ring in poly] for poly in polys]


def fill_polygon(rings: list[np.ndarray], x0: int, y0: int, w: int, h: int) -> np.ndarray:
    """Even-odd fill of one polygon (outer ring + holes) on the pixel window [x0, x0 + w) x [y0, y0 + h): pixel (r, c)
    is True when its centre (x0 + c + 0.5, y0 + r + 0.5) lies inside. Rings may be open or closed."""
    out = np.zeros((max(h, 0), max(w, 0)), dtype=bool)
    edges = [np.concatenate([r, np.roll(r, -1, axis=0)], axis=1) for r in rings if len(r) >= 3]
    if not edges or w <= 0 or h <= 0:
        return out
    e = np.concatenate(edges)
    e = e[e[:, 1] != e[:, 3]]                       # horizontal edges never cross a row centre
    if not len(e):
        return out
    ymin, ymax = np.minimum(e[:, 1], e[:, 3]), np.maximum(e[:, 1], e[:, 3])
    # rows whose centre y0 + r + 0.5 lies in [ymin, ymax): the half-open rule counts a vertex once
    r0 = np.clip(np.ceil(ymin - y0 - 0.5), 0, h).astype(np.int64)
    r1 = np.clip(np.ceil(ymax - y0 - 0.5), 0, h).astype(np.int64)
    n = np.maximum(r1 - r0, 0)
    if not n.sum():
        return out
    idx = np.repeat(np.arange(len(e)), n)
    rows = np.repeat(r0, n) + (np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n))
    xa, ya, xb, yb = e[idx, 0], e[idx, 1], e[idx, 2], e[idx, 3]
    x = xa + (y0 + rows + 0.5 - ya) * (xb - xa) / (yb - ya)
    cols = np.clip(np.ceil(x - x0 - 0.5), 0, w).astype(np.int64)    # first pixel whose centre is >= the crossing
    toggles = np.bincount(rows * (w + 1) + cols, minlength=h * (w + 1)).reshape(h, w + 1)
    return (np.cumsum(toggles, axis=1)[:, :w] & 1).astype(bool)


def polygons_window(polys: list[list[np.ndarray]], width: int, height: int) -> tuple[int, int, int, int]:
    """Integer pixel window (x0, y0, x1, y1) holding every pixel the polygons can cover, clipped to the image."""
    pts = np.concatenate([ring for poly in polys for ring in poly]) if polys else np.zeros((0, 2))
    if not len(pts):
        return 0, 0, 0, 0
    x0 = int(np.clip(np.floor(pts[:, 0].min()), 0, width))
    y0 = int(np.clip(np.floor(pts[:, 1].min()), 0, height))
    x1 = int(np.clip(np.ceil(pts[:, 0].max()), 0, width))
    y1 = int(np.clip(np.ceil(pts[:, 1].max()), 0, height))
    return x0, y0, x1, y1


def rasterize_feature(geom: dict, width: int, height: int) -> tuple[tuple[int, int, int, int], np.ndarray]:
    """(window (x0, y0, x1, y1), bool mask of the window) of one Polygon / MultiPolygon feature."""
    polys = geometry_polygons(geom)
    x0, y0, x1, y1 = polygons_window(polys, width, height)
    m = np.zeros((y1 - y0, x1 - x0), dtype=bool)
    for poly in polys:
        m |= fill_polygon(poly, x0, y0, x1 - x0, y1 - y0)
    return (x0, y0, x1, y1), m


# ---- tissue -----------------------------------------------------------------------------------------------------------
def tissue_label_map(features: list[dict], values: dict[str, int], ignore: set[str], width: int, height: int,
                     class_field: str, stats: Counter) -> np.ndarray:
    """uint8 label map: features painted in decreasing area order (ties in file order); ignore classes paint 0."""
    painted = []
    for i, f in enumerate(features):
        name = get_field(f, class_field)
        if name not in values and name not in ignore:
            stats[f"unknown_label:{name}"] += 1
            continue
        (x0, y0, x1, y1), m = rasterize_feature(f.get("geometry"), width, height)
        area = int(m.sum())
        if not area:
            stats["degenerate_polygons"] += 1
            continue
        painted.append((-area, i, values.get(name, 0), (x0, y0, x1, y1), m))
    lm = np.zeros((height, width), dtype=np.uint8)
    for _, _, v, (x0, y0, x1, y1), m in sorted(painted, key=lambda t: (t[0], t[1])):
        win = lm[y0:y1, x0:x1]
        stats["overlap_px"] += int((m & (win != 0) & (win != v)).sum())
        win[m] = v
    return lm


def keep_classes(lm: np.ndarray, values: dict[str, int], min_px: int) -> tuple[np.ndarray, dict[str, str]]:
    """Zero the pixels of classes below min_px; return (map, {pixel value: native} of the kept classes)."""
    out = lm.copy()
    kept = {}
    counts = np.bincount(lm.ravel(), minlength=256)
    for native, v in sorted(values.items(), key=lambda t: t[1]):
        if counts[v] >= min_px:
            kept[str(v)] = native
        elif counts[v]:
            out[lm == v] = 0
    return out, kept


# ---- nuclei -----------------------------------------------------------------------------------------------------------
def nucleus_instances(features: list[dict], natives: set[str], width: int, height: int, class_field: str,
                      stats: Counter) -> list[tuple[str, tuple[int, int, int, int], np.ndarray, int]]:
    """[(native, window, window mask, area px)] per nucleus feature in file order (zero-area polygons are dropped)."""
    out = []
    for f in features:
        name = get_field(f, class_field)
        if name not in natives:
            stats[f"unknown_label:{name}"] += 1
            continue
        win, m = rasterize_feature(f.get("geometry"), width, height)
        area = int(m.sum())
        if not area:
            stats["degenerate_polygons"] += 1
            continue
        out.append((name, win, m, area))
    return out


def dedup_instances(instances, width: int, height: int, dup_iou: float, nested_frac: float, stats: Counter):
    """Drop repeated annotations of one nucleus. For two overlapping polygons (pairs found through an id map of the
    latest polygon per pixel): IoU >= dup_iou and the same class -> the later one is a duplicate; IoU >= dup_iou and
    different classes -> both are dropped (conflicting labels for one nucleus); same class, IoU below dup_iou, but
    >= nested_frac of the smaller one inside the other -> the smaller one is a nested remnant. Other overlaps (touching
    or overlapping neighbours, a cell lying over another of another class) are kept."""
    idmap = np.zeros((height, width), dtype=np.int32)
    reason: dict[int, str] = {}
    for k, (name, (x0, y0, x1, y1), m, area) in enumerate(instances):
        win = idmap[y0:y1, x0:x1]
        prev = np.unique(win[m])
        for j in (prev[prev > 0] - 1).tolist():
            jn, (a0, b0, a1, b1), jm, ja = instances[j]
            X0, Y0, X1, Y1 = max(x0, a0), max(y0, b0), min(x1, a1), min(y1, b1)
            inter = int((m[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0] & jm[Y0 - b0:Y1 - b0, X0 - a0:X1 - a0]).sum())
            if inter / (area + ja - inter) >= dup_iou:
                if jn == name:
                    reason.setdefault(k, "duplicate_nuclei_dropped")
                else:
                    reason.setdefault(j, "conflicting_nuclei_dropped")
                    reason.setdefault(k, "conflicting_nuclei_dropped")
            elif jn == name and inter >= nested_frac * min(area, ja):
                reason.setdefault(k if area <= ja else j, "nested_nuclei_dropped")
        win[m] = k + 1
    stats.update(reason.values())
    return [x for i, x in enumerate(instances) if i not in reason]


def nuclei_label_map(instances, values: dict[str, int], width: int, height: int, stats: Counter) -> np.ndarray:
    """uint8 class map of all nuclei of an ROI, painted in decreasing area (ties in file order), so that where nuclei of
    different classes overlap the smaller one stays visible."""
    lm = np.zeros((height, width), dtype=np.uint8)
    order = sorted(range(len(instances)), key=lambda i: (-instances[i][3], i))
    for name, (x0, y0, x1, y1), m, _ in (instances[i] for i in order):
        win = lm[y0:y1, x0:x1]
        v = values[name]
        stats["overlap_px"] += int((m & (win != 0) & (win != v)).sum())
        win[m] = v
    return lm


def tile_grid(width: int, height: int, tile: int) -> list[tuple[int, int]]:
    """Top-left corners (x, y) of the full tiles of a regular grid, row by row."""
    if tile <= 0 or width % tile or height % tile:
        raise AdapterError(f"tile_px {tile} does not divide the {width} x {height} ROI")
    return [(x, y) for y in range(0, height, tile) for x in range(0, width, tile)]


def tile_instances(instances, tx: int, ty: int, tile: int, min_area: int, min_visible_frac: float):
    """(instances, border) of the tile [tx, tx + tile) x [ty, ty + tile). instances = [(native, [x, y, w, h] in tile
    pixels)] of the nuclei with >= min_visible_frac of their pixels and >= min_area pixels inside the tile. border =
    Counter {native: n} of the partly visible nuclei that this rule leaves out: cut by the tile border, with >= min_area
    pixels inside the tile but < min_visible_frac of their pixels (they are neither boxed nor counted here). Nuclei
    showing < min_area pixels (slivers, or whole nuclei smaller than min_area) are neither."""
    out, border = [], Counter()
    for name, (x0, y0, x1, y1), m, area in instances:
        ix0, iy0, ix1, iy1 = max(x0, tx), max(y0, ty), min(x1, tx + tile), min(y1, ty + tile)
        if ix0 >= ix1 or iy0 >= iy1:
            continue
        sub = m[iy0 - y0:iy1 - y0, ix0 - x0:ix1 - x0]
        vis = int(sub.sum())
        if vis < min_area:
            continue
        if vis < min_visible_frac * area:
            border[name] += 1
            continue
        cols, rows = np.flatnonzero(sub.any(axis=0)), np.flatnonzero(sub.any(axis=1))
        out.append((name, [float(ix0 - tx + cols[0]), float(iy0 - ty + rows[0]),
                           float(cols[-1] - cols[0] + 1), float(rows[-1] - rows[0] + 1)]))
    return out, border


def count_fields(box_labels: list[str], det_max: int, count_max: int, border: Counter | None = None) -> dict:
    """detection_ok and count of a tile, given its instance labels and its partly visible border nuclei per class
    (tile_instances). detection_ok: every class has <= det_max instances and no class with an instance (any class a
    detection item can ask about) has a border nucleus, so the answer boxes every nucleus of the asked class that shows
    in the tile. count: the largest per-class count when it is <= count_max and no class with that count (the counted
    class: tasks.build.counting_objects asks about the most frequent box label; ties included) has a border nucleus,
    else None."""
    per, border = Counter(box_labels), border or Counter()
    top = max(per.values()) if per else 0
    det = bool(per) and top <= det_max and not any(border[c] for c in per)
    clean_top = not any(border[c] for c, n in per.items() if n == top)
    return {"detection_ok": det, "count": top if 0 < top <= count_max and clean_top else None}


# ---- files ------------------------------------------------------------------------------------------------------------
def _save_atomic(img: Image.Image, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.{os.getpid()}.tmp.png")
    img.save(tmp, format="PNG")
    os.replace(tmp, path)


def write_if_changed(arr: np.ndarray, path: Path) -> bool:
    """Write an 8-bit map unless an identical one is cached; True when written."""
    if path.exists():
        with Image.open(path) as im:
            old = np.asarray(im)
        if old.shape == arr.shape and np.array_equal(old, arr):
            return False
    _save_atomic(Image.fromarray(arr), path)
    return True


def read_rgb(path: Path, stats: Counter) -> np.ndarray | None:
    """H x W x 3 uint8 of an ROI TIFF (channels 0-2); None (counted) when an alpha channel is not fully opaque."""
    with Image.open(path) as im:
        a = np.asarray(im)
    if a.ndim != 3 or a.shape[2] not in (3, 4) or a.dtype != np.uint8:
        raise AdapterError(f"{path.name}: unexpected image array {a.dtype} {a.shape}")
    if a.shape[2] == 4 and a[..., 3].min() != 255:
        stats["skip:alpha_not_opaque"] += 1
        return None
    return a[..., :3]


def _rois(ctx: Context) -> Iterator[tuple[dict, Path, str, str]]:
    """(stem info, image path, relpath, official split) of the usable ROIs, in name order; nothing is opened here."""
    a = ctx.args
    folder = ctx.raw / a.get("root", ".") / a["images_dir"]
    if not folder.is_dir():
        raise AdapterError(f"image folder missing: {folder}")
    for p in sorted(folder.iterdir()):
        info = parse_stem(p.name, a["stem_pattern"])
        if info is None or not p.is_file():
            ctx.stats["skip:unexpected_file"] += 1
            continue
        rel = p.relative_to(ctx.raw).as_posix()
        split = ctx.official_split(rel)
        if not ctx.usable(split):
            continue
        yield info, p, rel, split


def _annotations(ctx: Context, stem: str) -> list[dict] | None:
    path = ctx.raw / ctx.args.get("root", ".") / ctx.args["annotations"].format(stem=stem)
    if not path.exists():
        ctx.stats["skip:no_annotation_file"] += 1
        return None
    data = json.loads(path.read_text())
    if data.get("type") != "FeatureCollection":
        raise AdapterError(f"{path.name}: not a GeoJSON FeatureCollection")
    return data.get("features") or []


def _check_group(rec: dict, stem: str) -> dict:
    if rec["group"] != stem:
        raise AdapterError(f"group_from gave {rec['group']!r} for {rec['relpath']!r}, expected {stem!r}")
    return rec


# ---- modes ------------------------------------------------------------------------------------------------------------
def iter_records(ctx: Context) -> Iterator[dict]:
    assert_not_quarantined(ctx.raw)
    mode = ctx.args.get("mode")
    if mode not in MODES:
        raise AdapterError(f"unknown mode {mode!r} (one of {MODES})")
    natives = [lab["native"] for lab in ctx.entry["labels"]]
    if mode == "specimen_type":
        yield from _iter_specimen_type(ctx, set(natives))
    elif mode == "tissue":
        yield from _iter_tissue(ctx, natives)
    else:
        yield from _iter_nuclei(ctx, natives)


def _values(ctx: Context, natives: list[str]) -> dict[str, int]:
    """{native: pixel value} from adapter_args.mask_values, which must cover exactly the registry natives."""
    mv = {str(v): int(k) for k, v in (ctx.args.get("mask_values") or {}).items()}
    if sorted(mv) != sorted(natives) or len(set(mv.values())) != len(mv) or not all(0 < v < 256 for v in mv.values()):
        raise AdapterError(f"mask_values {ctx.args.get('mask_values')} must map distinct values 1-255 to the natives {natives}")
    return mv


def _iter_specimen_type(ctx: Context, natives: set[str]) -> Iterator[dict]:
    spec = ctx.args["label_from"]
    if not spec.startswith("re:"):
        raise AdapterError(f"label_from must be 're:<regex with (?P<label>...)>', got {spec!r}")
    for info, path, rel, split in _rois(ctx):
        m = re.search(spec[3:], path.name)
        label = ctx.map_value(m.group("label")) if m else None
        if label is None:
            ctx.stats["skip:no_label_in_name"] += 1
            continue
        if label not in natives:
            ctx.stats[f"unknown_label:{label}"] += 1
            continue
        rgb = read_rgb(path, ctx.stats)
        if rgb is None:
            continue
        rec = ctx.record(path, rel, split, labels=[label], size=[int(rgb.shape[1]), int(rgb.shape[0])],
                         specimen_type=info["type"])
        yield _check_group(rec, info["stem"])


def _iter_tissue(ctx: Context, natives: list[str]) -> Iterator[dict]:
    a = ctx.args
    values = _values(ctx, natives)
    ignore = set(a.get("ignore_classes") or [])
    min_px = int(a.get("min_area_px", 2000))
    max_fill = float(a.get("max_fill_frac", 0.95))
    field = a.get("class_field", "properties.classification.name")
    out_dir = ctx.raw / "_derived" / f"tissue_masks_a{min_px}"
    for info, path, rel, split in _rois(ctx):
        feats = _annotations(ctx, info["stem"])
        if feats is None:
            continue
        rgb = read_rgb(path, ctx.stats)
        if rgb is None:
            continue
        h, w = rgb.shape[:2]
        lm, kept = keep_classes(tissue_label_map(feats, values, ignore, w, h, field, ctx.stats), values, min_px)
        if not kept:
            ctx.stats["skip:no_class_above_min_area"] += 1
            continue
        if len(kept) == 1 and float((lm != 0).mean()) >= max_fill:
            ctx.stats["skip:single_class_fills_roi"] += 1        # no region boundary to outline
            continue
        mpath = out_dir / f"{info['stem']}.png"
        ctx.stats["masks_written"] += write_if_changed(lm, mpath)
        labels = sorted(kept.values())
        rec = ctx.record(path, rel, split, labels=labels, mask=str(mpath), mask_values=kept, mask_labels=labels,
                         size=[w, h], specimen_type=info["type"])
        yield _check_group(rec, info["stem"])


def _iter_nuclei(ctx: Context, natives: list[str]) -> Iterator[dict]:
    a = ctx.args
    values = _values(ctx, natives)
    tile = int(a.get("tile_px", 256))
    min_area = int(a.get("min_area", 20))
    min_frac = float(a.get("min_visible_frac", 0.5))
    mask_min = int(a.get("mask_min_px", min_area))
    det_max, count_max = int(a.get("det_max", 10)), int(a.get("count_max", 10))
    field = a.get("class_field", "properties.classification.name")
    tiles_dir = ctx.raw / "_derived" / f"nuclei_tiles_t{tile}"
    masks_dir = ctx.raw / "_derived" / f"nuclei_masks_t{tile}_a{mask_min}"
    for info, path, rel, split in _rois(ctx):
        feats = _annotations(ctx, info["stem"])
        if feats is None:
            continue
        rgb = read_rgb(path, ctx.stats)
        if rgb is None:
            continue
        h, w = rgb.shape[:2]
        inst = dedup_instances(nucleus_instances(feats, set(natives), w, h, field, ctx.stats), w, h,
                               float(a.get("dup_iou", 0.5)), float(a.get("nested_frac", 0.8)), ctx.stats)
        lm_roi = nuclei_label_map(inst, values, w, h, ctx.stats)
        ctx.stats["rois"] += 1
        for tx, ty in tile_grid(w, h, tile):
            name = f"{info['stem']}_y{ty:04d}_x{tx:04d}.png"
            lm, kept = keep_classes(lm_roi[ty:ty + tile, tx:tx + tile], values, mask_min)
            boxes, border = tile_instances(inst, tx, ty, tile, min_area, min_frac)
            if not kept and not boxes:
                ctx.stats["skip:empty_tile"] += 1
                continue
            ipath, mpath = tiles_dir / name, masks_dir / name
            if not ipath.exists():
                _save_atomic(Image.fromarray(np.ascontiguousarray(rgb[ty:ty + tile, tx:tx + tile])), ipath)
                ctx.stats["tiles_written"] += 1
            ctx.stats["masks_written"] += write_if_changed(lm, mpath)
            box_labels = [n for n, _ in boxes]
            mask_labels = sorted(kept.values())
            fields = count_fields(box_labels, det_max, count_max, border)
            plain = count_fields(box_labels, det_max, count_max)          # the same tile without the border rule
            ctx.stats["instances"] += len(boxes)
            ctx.stats["border_nuclei"] += sum(border.values())
            ctx.stats["detection_ok_tiles"] += fields["detection_ok"]
            ctx.stats["counted_tiles"] += fields["count"] is not None
            ctx.stats["detection_dropped_border"] += plain["detection_ok"] and not fields["detection_ok"]
            ctx.stats["count_dropped_border"] += plain["count"] is not None and fields["count"] is None
            rec = ctx.record(ipath, f"{rel}#y{ty:04d}_x{tx:04d}", split,
                             labels=sorted(set(mask_labels) | set(box_labels)), boxes=[b for _, b in boxes],
                             box_labels=box_labels, mask=str(mpath), mask_values=kept, mask_labels=mask_labels,
                             size=[tile, tile], specimen_type=info["type"], tile_xy=[tx, ty], **fields)
            yield _check_group(rec, info["stem"])
