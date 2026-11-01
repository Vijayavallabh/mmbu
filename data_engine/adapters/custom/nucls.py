"""NuCLS adapter (registry entry nucls, download_group nucls): nucleus boxes, polygons and classes in fields of view (FOVs)
of TCGA-BRCA diagnostic slides, corrected single-rater dataset (GigaDB 10.5524/102207).

Layout (verified 2026-10-19) under <raw> = /home/prachh/work/mmbu/raw/nucls, the four GigaDB archives extracted with
fetch_config nucls.extract.exclude (no file of an excluded slide was written to disk):
  train_test_splits/fold_{1..5,999}_{train,test}.csv   columns ',slide_name,hospital,type,fold' (fold_999: no hospital);
                       slide_name 'TCGA-XX-XXXX-DX1'; fold 1 = 102 train + 22 test slides = the 124 slides of the release
  rgb/<stem>.png       RGB FOV at 0.2 um/px, 300-650 px per side; stem = '<slide>_id-<24 hex>_left-<x0>_top-<y0>_bottom-<y1>
                       _right-<x1>' (extent in slide base pixels, hence about 65 px smaller than the PNG)
  csv/<stem>.csv       one row per nucleus: ',raw_classification,main_classification,super_classification,type,xmin,ymin,
                       xmax,ymax,coords_x,coords_y'; coordinates in the rgb frame (rasterized polylines agree with the mask
                       class channel at a median of 0.98 of their pixels, less when shifted by 2 px)
  mask/<stem>.png      channel 1 = class code (1-12, 99 unlabeled), 253 = FOV pixels outside nuclei, 0 = context margin;
                       often 1 px off the rgb size. Used only for the FOV rectangle (below): boxes and polygons come
                       from the csv, which also tells polylines from box-only rectangles
On disk after the exclusion (2026-10-19): 639 FOVs (rgb = csv = mask stems) from 43 slides, all fold-1 train; 13 of
these slides (119 FOVs) belong to BCSS concordance patients and are skipped since 2026-10-24 (below).

FOV crop: each rgb holds the annotated FOV plus a context margin (median 19.5% of the image, up to 42%) whose nuclei are
not annotated unless they straddle the FOV edge. The FOV is the bounding box of mask value 253 (an exact rectangle: every
pixel inside it is FOV or nucleus). Records use the rgb cropped to it (written once to <raw>/_derived/fov/<stem>.png), so
detection and counting refer to an exhaustively annotated area. A nucleus belongs to the crop when at least min_visible of
its box lies inside the FOV (a point: when it lies inside); the others are counted (outside_fov) and left out.

Splits and guard: the slide comes from the file stem; a slide in fold_1_test.csv is 'test', one in fold_1_train.csv is
'train', any other slide is skipped. A patient on the shared TCGA test-patient list (tcga_common.excluded_patients: BCSS
test sites, NuCLS fold_1_test and fold_999_test, TCGA-UT internal/external test, MoNuSAC test slides with TCGA-UT patches)
or from a BCSS test site (exclude_sites) is skipped. So is a patient on the BCSS concordance list (adapter_args.
concordance_patients, tcga_lists.pinned_patients: fetch_lists/bcss_concordance_patients.json, the 23 BCSS concordance-
model test patients of sites A1, A7, AR, BH, C8 that are not on the shared list; test-like, coordinator decision
2026-10-24; stat skip:bcss_concordance_patient). All of this is decided before any rgb or csv file is opened.
Group = patient (one slide per patient); train/holdout = core's hash under holdout_namespace 'tcga'.

Nuclei (csv rows of the crop): raw_classification maps through label_values ('unlabeled' -> null); any other string, and
any type other than polyline / rectangle / point, raises. Rectangle and polyline rows give a box (xyxy -> xywh in the crop
frame, clipped to it; under 1 px after clipping it is dropped and counted). Polyline rows of a labelled nucleus also give a
polygon segment (grounded_mask): rectangles are box-only (the mask PNG fills them as boxes, so it gives no mask). 'point'
rows (zero-size boxes) are nuclei with a class but no extent: never a box. The crop is 'complete' when every nucleus in it
has a class and a box (no unlabeled, point or dropped nucleus). Only complete crops serve detection (detection_ok;
otherwise a class's box set can miss nuclei) and counting: count = number of nuclei of the crop's most frequent class when
that number is at most max_count (else None); that class's boxes come first, so the counting question (most common box
label, first on ties) names it. grounded_box and grounded_mask use every crop.
"""
from __future__ import annotations

import csv
import hashlib
from collections import Counter
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.custom.tcga_common import atomic_save, excluded_patients, holdout, patient_of, site_of
from data_engine.adapters.custom.tcga_lists import pinned_patients
from data_engine.guard import assert_not_quarantined

TYPES = ("polyline", "rectangle", "point")
FOV_VALUE = 253


def read_folds(path_train: Path, path_test: Path) -> dict[str, str]:
    """{slide name: 'train' | 'test'} from the fold files; a slide in both raises."""
    out: dict[str, str] = {}
    for split, path in (("train", path_train), ("test", path_test)):
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                slide = r["slide_name"].strip()
                if out.get(slide, split) != split:
                    raise AdapterError(f"slide {slide} is in both fold lists")
                out[slide] = split
    return out


def slide_of(stem: str) -> str | None:
    """'TCGA-A2-A04T-DX1_id-5ea4..._left-1_top-2_bottom-3_right-4' -> 'TCGA-A2-A04T-DX1'."""
    head = stem.split("_id-", 1)[0]
    return head if patient_of(head) == head[:12] and head[12:13] == "-" else None


def fov_rect(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    """(x0, y0, x1, y1) of the annotated FOV: bounding box of class-channel value 253; None when absent."""
    cls = mask[..., 0] if mask.ndim == 3 else mask
    rows, cols = np.flatnonzero((cls == FOV_VALUE).any(axis=1)), np.flatnonzero((cls == FOV_VALUE).any(axis=0))
    if not len(rows):
        return None
    return int(cols[0]), int(rows[0]), int(cols[-1]) + 1, int(rows[-1]) + 1


def nucleus_fields(rows: list[dict], label_values: dict[str, str | None], rect: tuple[int, int, int, int], tie_key: str,
                   max_count: int, min_visible: float, stats: Counter) -> dict:
    """Record fields of one FOV crop (crop frame = rgb frame shifted by the rect origin) from its csv rows."""
    fx0, fy0, fx1, fy1 = rect
    width, height = fx1 - fx0, fy1 - fy0
    boxes, box_labels, segments = [], [], []
    unlabeled = points = dropped = 0
    for r in rows:
        raw = (r.get("raw_classification") or "").strip()
        if raw not in label_values:
            raise AdapterError(f"unknown raw_classification {raw!r}")
        kind = (r.get("type") or "").strip()
        if kind not in TYPES:
            raise AdapterError(f"unknown annotation type {kind!r}")
        label = label_values[raw]
        x0, y0, x1, y1 = (float(r[k]) for k in ("xmin", "ymin", "xmax", "ymax"))
        if kind == "point" or x1 <= x0 or y1 <= y0:
            inside = fx0 <= x0 < fx1 and fy0 <= y0 < fy1
        else:
            vis = max(0.0, min(x1, fx1) - max(x0, fx0)) * max(0.0, min(y1, fy1) - max(y0, fy0))
            inside = vis >= min_visible * (x1 - x0) * (y1 - y0)
        if not inside:
            stats["outside_fov"] += 1
            continue
        if label is None:
            unlabeled += 1
            stats["nuclei_unlabeled"] += 1
            continue
        if kind == "point":
            points += 1
            stats[f"point_only:{label}"] += 1
            continue
        cx0, cy0 = max(x0, fx0) - fx0, max(y0, fy0) - fy0
        cx1, cy1 = min(x1, fx1) - fx0, min(y1, fy1) - fy0
        if cx1 - cx0 < 1 or cy1 - cy0 < 1:
            dropped += 1
            stats[f"box_dropped:{label}"] += 1
            continue
        if (cx0, cy0, cx1, cy1) != (x0 - fx0, y0 - fy0, x1 - fx0, y1 - fy0):
            stats["boxes_clipped"] += 1
        boxes.append([cx0, cy0, cx1 - cx0, cy1 - cy0])
        box_labels.append(label)
        if kind == "polyline":
            xs = [float(v) - fx0 for v in str(r["coords_x"]).split(",") if v.strip()]
            ys = [float(v) - fy0 for v in str(r["coords_y"]).split(",") if v.strip()]
            if len(xs) != len(ys) or len(xs) < 3:
                stats["skip:bad_polygon"] += 1
                continue
            segments.append({"label": label, "segmentation": [[v for xy in zip(xs, ys) for v in xy]]})
    complete = unlabeled == 0 and points == 0 and dropped == 0
    count = None
    if complete and box_labels:
        per = Counter(box_labels)
        top = max(per.values())
        tied = sorted(lab for lab, n in per.items() if n == top)
        first = tied[int(hashlib.sha1(tie_key.encode()).hexdigest(), 16) % len(tied)]
        order = [i for i, lab in enumerate(box_labels) if lab == first] + \
                [i for i, lab in enumerate(box_labels) if lab != first]
        boxes, box_labels = [boxes[i] for i in order], [box_labels[i] for i in order]
        count = top if top <= max_count else None
    return {"labels": sorted(set(box_labels)), "boxes": boxes, "box_labels": box_labels,
            "segments": segments or None, "mask_labels": sorted({s["label"] for s in segments}),
            "count": count, "detection_ok": complete, "size": [int(width), int(height)]}


def write_crop(src: Path, rect: tuple[int, int, int, int], out: Path) -> None:
    """The rgb cropped to rect, written once (rewritten when an existing file has another size)."""
    size = (rect[2] - rect[0], rect[3] - rect[1])
    if out.exists():
        with Image.open(out) as im:
            if im.size == size:
                return
    with Image.open(src) as im:
        crop = im.convert("RGB").crop(rect)
    atomic_save(crop, out, format="PNG")


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    label_values = {str(k): v for k, v in (a.get("label_values") or {}).items()}
    if not label_values or {v for v in label_values.values() if v is not None} != natives:
        raise AdapterError("label_values must map every raw class to a registry native (null to drop)")
    lists = a.get("split_lists") or {}
    folds = read_folds(ctx.raw / lists["train"], ctx.raw / lists["test"])
    excluded = excluded_patients(a)
    concordance = pinned_patients(a, "concordance_patients")
    exclude_sites = set(a.get("exclude_sites") or ())
    max_count, min_visible = int(a.get("max_count", 10)), float(a.get("min_visible", 0.5))
    rgb_dir, csv_dir = ctx.raw / a.get("images_root", "rgb"), ctx.raw / a.get("tables_root", "csv")
    mask_dir, out_dir = ctx.raw / a.get("masks_root", "mask"), ctx.raw / "_derived" / "fov"
    for path in sorted(rgb_dir.glob("*.png")):
        stem = path.stem
        slide = slide_of(stem)
        if slide is None:
            ctx.stats["skip:unparsed_name"] += 1
            continue
        pat = slide[:12]
        split = folds.get(slide, "unknown")
        if not ctx.usable(split):                         # fold-1 test or unlisted slide: nothing of it is opened
            continue
        if pat in excluded or site_of(pat) in exclude_sites:
            ctx.stats["skip:tcga_test_patient"] += 1      # official test patient of a TCGA entry: never opened
            continue
        if pat in concordance:
            ctx.stats["skip:bcss_concordance_patient"] += 1   # BCSS concordance-model test patient (test-like): never opened
            continue
        table, mpath = csv_dir / f"{stem}.csv", mask_dir / f"{stem}.png"
        if not (table.exists() and mpath.exists()):
            ctx.stats["skip:no_csv_or_mask"] += 1
            continue
        with Image.open(mpath) as im:
            rect = fov_rect(np.asarray(im))
        with Image.open(path) as im:
            w, h = im.size
        if rect is None:
            ctx.stats["skip:no_fov_region"] += 1
            continue
        rect = (rect[0], rect[1], min(rect[2], w), min(rect[3], h))     # the mask can be 1 px larger than the rgb
        with open(table, newline="") as f:
            rows = list(csv.DictReader(f))
        fields = nucleus_fields(rows, label_values, rect, stem, max_count, min_visible, ctx.stats)
        if not fields["boxes"]:
            ctx.stats["skip:no_labelled_box"] += 1
            continue
        out = out_dir / f"{stem}.png"
        write_crop(path, rect, out)
        ctx.stats["fovs_complete" if fields["detection_ok"] else "fovs_incomplete"] += 1
        rel = f"rgb/{path.name}"
        rec = ctx.record(out, rel, split, **fields)
        rec["fov_rect"] = list(rect)
        if rec["group"] != pat:
            raise AdapterError(f"group_from gave {rec['group']!r} for {rel!r}, expected {pat!r}")
        rec["split"] = holdout(ctx, pat)
        yield rec
