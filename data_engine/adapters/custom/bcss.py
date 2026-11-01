"""BCSS adapter (registry entry bcss, download_group bcss): tissue-region label maps of one region of interest (ROI) per
TCGA-BRCA diagnostic slide, cut into tiles for grounded_mask, grounded_box and (pure tiles) ungrounded_classification.

Layout (verified 2026-10-19) under <raw> = /home/prachh/work/mmbu/raw/bcss:
  _fetch/gdrive/rgbs_colorNormalized/<name>.png   RGB ROI crop at 0.25 um/px (colour-normalized), 2,300-14,700 px per side
  _fetch/gdrive/masks/<name>.png                  8-bit label map (mode L), same name and size; pixel = GT_code
  _downloads/gtruth_codes.tsv, roiBounds.csv, slide_magnifications.csv           (authors' meta files, pinned commit)
  name = '<TCGA patient>-DX1_xmin<x>_ymin<y>_MPP-0.2500.png'. Both Drive folders were fetched per file by
  fetchers.gdrive_fetch with fetch_config bcss.gdrive.exclude, so only the 61 ROIs of patients outside the shared TCGA
  test-patient list are on disk (151 in the release; 45 official test-site ROIs and 45 more on the list were never
  requested). 23 of the 61 come from the concordance-model test sites (below) and are no longer read.

Splits and guard (site_rule): the patient and its tissue source site come from the file name. A site in test_sites
(official test: OL, LL, E2, EW, GM, S3) is 'test'. A site in concordance_test_sites (A1, A7, AR, BH, C8: with OL and LL
the test set of the authors' separate concordance-comparison model; coordinator decision 2026-10-24: test-like, excluded
as well) is skipped (stat skip:concordance_test_site); the key is required, so dropping it cannot silently re-admit them.
Every other ROI is official train (there is no official val). A patient on the shared TCGA test-patient list
(tcga_common.excluded_patients: BCSS test sites, NuCLS fold_1_test and fold_999_test, TCGA-UT internal or external test,
MoNuSAC test slides with TCGA-UT patches; user condition 2026-10-19) is skipped. All of this is decided before the ROI's
files are opened. Group = patient (one ROI per patient); train/holdout = core's hash under holdout_namespace 'tcga', so a
patient is on the same side in bcss, nucls and tcga_ut.

Per ROI (worker processes, at most 6): RGB and mask must have the same size; the RGB is reduced by `scale` (box filter,
0.25 -> 0.5 um/px) and the mask subsampled (nearest, every scale-th pixel). Mask values outside mask_values raise. Tiles
partition the ROI: per axis n = max(1, round(length / tile.size)) tiles of length // n px (at most tile.max_side), centred,
so each tile is 0.67-1.25 x tile.size (or the whole axis when it is shorter). A tile with less than
tile.min_inside_grounded of its pixels inside the ROI (mask != 0) is skipped; one with less than tile.min_inside_roi
(corner tiles of ROIs drawn at an angle inside their bounding box) serves the grounded tasks only. In a tile, a region is
an 8-connected component of one class with at least min_region_area px; smaller specks, outside_roi (0) and the codes
mapped to null (7 exclude, 15 undetermined, 21 other) are never regions. The tile's label map keeps the region pixels
only (codes as in gtruth_codes.tsv, 0 elsewhere), so mask_values / mask_labels list exactly the classes with a region.
Boxes (grounded_box): per class its regions, largest first (at most max_boxes_per_class), kept when the box covers at
most max_box_tile_fraction of the tile and the class fills at least box_min_purity of the box (so the box content is that
class). labels: [the class] when the tile is at least tile.min_inside_roi inside the ROI and one class covers at least
tile_label_purity of its inside-ROI pixels (ungrounded_classification), else the region classes when there are several,
else [] (a tile with one region class that is not a pure, mostly-inside tile is not classified). Tiles without a region
are skipped. Tiles are written once to <raw>/_derived/tiles/<name stem>__x<X>_y<Y>.jpg (JPEG q95, 4:4:4) and their
label maps to _derived/masks/<same>.png; a per-ROI JSON (_derived/rois/<name stem>.json) caches the tile fields and is
reused while this module's source, the parameters and the source files are unchanged.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from collections import Counter
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image
from scipy import ndimage

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.custom.tcga_common import (atomic_save, atomic_write_text, excluded_patients, holdout, run_pool,
                                                     workers_arg)
from data_engine.guard import assert_not_quarantined

NAME = re.compile(r"^(?P<patient>TCGA-(?P<site>[A-Z0-9]{2})-[A-Z0-9]{4})-DX1_xmin\d+_ymin\d+_MPP-0\.2500\.png$")
EIGHT = np.ones((3, 3), dtype=bool)
CACHE_VERSION = 1
CODE_DIGEST = hashlib.sha1(Path(__file__).read_bytes()).hexdigest()   # any edit of this module invalidates the ROI caches


def parse_name(name: str) -> tuple[str, str] | None:
    """'TCGA-A1-A0SK-DX1_xmin45749_ymin25055_MPP-0.2500.png' -> ('TCGA-A1-A0SK', 'A1'); None if it does not match."""
    m = NAME.match(name)
    return (m.group("patient"), m.group("site")) if m else None


def site_rule(site: str, test_sites, concordance_test_sites) -> str:
    """'test' (official test site), 'concordance_test' (test site of the concordance-comparison model: test-like, never
    read) or 'train', from the tissue source site alone. An official test site wins when a site is in both lists."""
    if site in test_sites:
        return "test"
    return "concordance_test" if site in concordance_test_sites else "train"


def grid(length: int, size: int, max_side: int) -> list[tuple[int, int]]:
    """[(offset, extent)] of tiles partitioning an axis: n = max(1, round(length / size)) tiles of extent
    min(length // n, max_side), centred (a remainder of at most n - 1 px, or the part beyond max_side, is left out)."""
    if length <= 0:
        return []
    n = max(1, int(round(length / size)))
    ext = min(length // n, max_side)
    start = (length - n * ext) // 2
    return [(start + i * ext, ext) for i in range(n)]


def downscale(rgb: Image.Image, mask: np.ndarray, scale: int) -> tuple[Image.Image, np.ndarray]:
    """RGB box-filtered and mask subsampled by `scale` (both cropped to a multiple of scale first)."""
    w, h = rgb.size
    w2, h2 = w // scale, h // scale
    if scale == 1:
        return rgb, mask
    small = rgb.crop((0, 0, w2 * scale, h2 * scale)).reduce(scale)
    return small, np.ascontiguousarray(mask[0:h2 * scale:scale, 0:w2 * scale:scale])


def tile_fields(lm: np.ndarray, values: dict[int, str], p: dict, classify: bool = True) -> tuple[np.ndarray, dict] | None:
    """(cleaned label map, record fields) of one tile's label map, or None when the tile has no region. classify=False
    (a tile less than tile.min_inside_roi inside the ROI) never gives the single tile label of ungrounded_classification."""
    inside = lm != 0
    n_inside = int(inside.sum())
    h, w = lm.shape
    clean = np.zeros_like(lm)
    present, boxes, box_labels = [], [], []
    counts = np.bincount(lm.ravel(), minlength=256)
    for code in sorted(values):
        if counts[code] < p["min_region_area"]:
            continue
        lab, _ = ndimage.label(lm == code, structure=EIGHT)
        areas = np.bincount(lab.ravel())
        areas[0] = 0
        big = np.flatnonzero(areas >= p["min_region_area"])
        if not len(big):
            continue
        present.append(code)
        clean[np.isin(lab, big)] = code
        slices = ndimage.find_objects(lab)
        kept = 0
        for i in sorted(big, key=lambda j: (-areas[j], j)):
            ys, xs = slices[i - 1]
            bw, bh = xs.stop - xs.start, ys.stop - ys.start
            if bw * bh > p["max_box_tile_fraction"] * w * h:
                continue
            if np.count_nonzero(lm[ys, xs] == code) < p["box_min_purity"] * bw * bh:
                continue
            boxes.append([float(xs.start), float(ys.start), float(bw), float(bh)])
            box_labels.append(values[code])
            kept += 1
            if kept >= p["max_boxes_per_class"]:
                break
    if not present:
        return None
    region_labels = sorted({values[c] for c in present})
    dominant = max(values, key=lambda c: (counts[c], -c))
    if classify and n_inside and counts[dominant] >= p["tile_label_purity"] * n_inside:
        labels = [values[dominant]]
    else:
        labels = region_labels if len(region_labels) > 1 else []
    return clean, {"labels": labels, "mask_values": {str(c): values[c] for c in present}, "mask_labels": region_labels,
                   "boxes": boxes, "box_labels": box_labels, "count": None, "size": [int(w), int(h)],
                   "inside_roi": round(n_inside / (w * h), 4)}


def _params(a: dict) -> dict:
    t = a.get("tile") or {}
    inside = float(t.get("min_inside_roi", 0.75))
    grounded = float(t.get("min_inside_grounded", inside))
    if not 0.0 < grounded <= inside <= 1.0:
        raise AdapterError(f"tile needs 0 < min_inside_grounded ({grounded}) <= min_inside_roi ({inside}) <= 1")
    return {"scale": int(a.get("scale", 2)), "size": int(t.get("size", 1024)), "max_side": int(t.get("max_side", 1280)),
            "min_inside_roi": inside, "min_inside_grounded": grounded, "min_region_area": int(a.get("min_region_area", 1024)),
            "max_box_tile_fraction": float(a.get("max_box_tile_fraction", 0.6)),
            "box_min_purity": float(a.get("box_min_purity", 0.5)), "max_boxes_per_class": int(a.get("max_boxes_per_class", 10)),
            "tile_label_purity": float(a.get("tile_label_purity", 0.9)), "jpeg_quality": int(a.get("jpeg_quality", 95))}


def _cache_key(job: dict) -> str:
    src = [(os.stat(job[k]).st_size, int(os.stat(job[k]).st_mtime)) for k in ("rgb", "mask")]
    payload = {"v": CACHE_VERSION, "code": CODE_DIGEST, "p": job["params"], "values": job["values"], "src": src}
    return hashlib.sha1(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def process_roi(job: dict) -> tuple[list[dict], dict]:
    """One ROI -> ([tile result], stats). Pure function of the job (runs in a worker process)."""
    stats: Counter = Counter()
    Image.MAX_IMAGE_PIXELS = None                     # ROIs reach 14,700 px per side (trusted, ledger-approved source)
    key = _cache_key(job)
    cache = Path(job["cache"])
    if cache.exists():
        got = json.loads(cache.read_text())
        if got.get("key") == key and all(Path(t["image"]).exists() and Path(t["mask"]).exists() for t in got["tiles"]):
            stats["roi_cache_hits"] += 1
            stats.update(got.get("stats") or {})
            return got["tiles"], dict(stats)
    p, values = job["params"], {int(k): v for k, v in job["values"].items()}
    with Image.open(job["mask"]) as im:
        if im.mode not in ("L", "P"):
            raise AdapterError(f"{Path(job['mask']).name}: mask mode {im.mode}, expected 8-bit")
        mask = np.asarray(im).astype(np.uint8)
    allowed = set(values) | set(job["null_codes"]) | {0}
    unknown = sorted(set(np.unique(mask).tolist()) - allowed)
    if unknown:
        raise AdapterError(f"{Path(job['mask']).name}: mask values {unknown} are not in gtruth_codes.tsv")
    with Image.open(job["rgb"]) as im:
        if im.size != (mask.shape[1], mask.shape[0]):
            stats["skip:rgb_mask_size_mismatch"] += 1
            return [], dict(stats)
        rgb = im.convert("RGB")
    rgb, mask = downscale(rgb, mask, p["scale"])
    W, H = rgb.size
    tiles, tstats = [], Counter()
    for y, th in grid(H, p["size"], p["max_side"]):
        for x, tw in grid(W, p["size"], p["max_side"]):
            lm = mask[y:y + th, x:x + tw]
            n_in = np.count_nonzero(lm)
            if n_in < p["min_inside_grounded"] * tw * th:
                tstats["skip:tile_outside_roi"] += 1
                continue
            classify = n_in >= p["min_inside_roi"] * tw * th
            got = tile_fields(lm, values, p, classify)
            if got is None:
                tstats["skip:tile_without_region"] += 1
                continue
            if not classify:
                tstats["tiles_partly_outside_roi"] += 1          # grounded tasks only (no single tile label)
            clean, fields = got
            base = f"{job['stem']}__x{x}_y{y}"
            ipath, mpath = Path(job["tiles_dir"]) / f"{base}.jpg", Path(job["masks_dir"]) / f"{base}.png"
            atomic_save(rgb.crop((x, y, x + tw, y + th)), ipath, format="JPEG", quality=p["jpeg_quality"], subsampling=0)
            atomic_save(Image.fromarray(clean), mpath, format="PNG")
            tiles.append({"x": x, "y": y, "image": str(ipath), "mask": str(mpath), **fields})
            tstats["tiles_written"] += 1
    tstats["rois"] += 1
    atomic_write_text(json.dumps({"key": key, "tiles": tiles, "stats": dict(tstats)}), cache)
    stats.update(tstats)
    return tiles, dict(stats)


def load_codes(path: Path) -> dict[int, str]:
    """gtruth_codes.tsv ('label<TAB>GT_code', CRLF) -> {code: label}."""
    out = {}
    for line in path.read_text().splitlines()[1:]:
        if line.strip():
            label, code = line.strip().split("\t")
            out[int(code)] = label
    return out


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    values = {int(k): v for k, v in (a.get("mask_values") or {}).items() if v is not None}
    nulls = sorted(int(k) for k, v in (a.get("mask_values") or {}).items() if v is None)
    if set(values.values()) != natives:
        raise AdapterError(f"mask_values must cover the registry natives; differ: {sorted(set(values.values()) ^ natives)}")
    codes = load_codes(ctx.raw / a.get("code_table", "_downloads/gtruth_codes.tsv"))
    wrong = {c: v for c, v in values.items() if codes.get(c) != v}
    if wrong or set(codes) != set(values) | set(nulls):
        raise AdapterError(f"mask_values disagree with gtruth_codes.tsv: {wrong or sorted(set(codes) ^ (set(values) | set(nulls)))}")
    excluded = excluded_patients(a)
    test_sites = set(a.get("test_sites") or ())
    if "concordance_test_sites" not in a:
        raise AdapterError("adapter_args.concordance_test_sites is required (the concordance-model test sites; only an "
                           "explicit [] would train on them)")
    concordance_sites = set(a["concordance_test_sites"] or ())
    params = _params(a)
    img_dir, mask_dir = ctx.raw / a["images_root"], ctx.raw / a["masks_root"]
    derived = ctx.raw / "_derived"
    jobs = []
    for path in sorted(img_dir.glob("*.png")):
        parsed = parse_name(path.name)
        if parsed is None:
            ctx.stats["skip:unparsed_name"] += 1
            continue
        patient, site = parsed
        split = site_rule(site, test_sites, concordance_sites)   # from the file name alone
        if split == "concordance_test":                          # concordance-model test site: never opened
            ctx.stats["skip:concordance_test_site"] += 1
            continue
        if not ctx.usable(split):                                # official test site: none of its files is opened
            continue
        if patient in excluded:
            ctx.stats["skip:tcga_test_patient"] += 1           # official test patient of a TCGA entry: never opened
            continue
        mpath = mask_dir / path.name
        if not mpath.exists():
            ctx.stats["skip:no_mask"] += 1
            continue
        jobs.append({"rgb": str(path), "mask": str(mpath), "stem": path.stem, "patient": patient, "split": split,
                     "params": params, "values": {str(k): v for k, v in values.items()}, "null_codes": nulls,
                     "tiles_dir": str(derived / "tiles"), "masks_dir": str(derived / "masks"),
                     "cache": str(derived / "rois" / f"{path.stem}.json")})
    for job, (tiles, st) in run_pool(process_roi, jobs, workers_arg(a)):
        ctx.stats.update(st)
        for t in tiles:
            rel = f"{Path(a['images_root']).name}/{Path(job['rgb']).name}#x{t['x']}_y{t['y']}"
            fields = {k: v for k, v in t.items() if k not in ("x", "y", "image", "mask", "inside_roi")}
            rec = ctx.record(Path(t["image"]), rel, job["split"], mask=t["mask"], **fields)
            rec["inside_roi"] = t["inside_roi"]
            if rec["group"] != job["patient"]:
                raise AdapterError(f"group_from gave {rec['group']!r} for {rel!r}, expected {job['patient']!r}")
            rec["split"] = holdout(ctx, job["patient"])
            n = len(t["labels"])
            ctx.stats[f"tile_label:{t['labels'][0] if n == 1 else ('mixed' if n else 'none_single_region_class')}"] += 1
            yield rec
