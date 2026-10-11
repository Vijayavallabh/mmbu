"""HyperKvasir adapter (registry entry hyperkvasir, download_group hyperkvasir).

Layout (Simula zips hyper-kvasir-labeled-images.zip and hyper-kvasir-segmented-images.zip, plus the GitHub split file;
verified 2026-10-04):
  - <raw>/labeled-images/{upper,lower}-gi-tract/<category>/<class>/<uuid>.jpg: 10,662 JPEGs with unique names in 23 leaf
    folders whose names are the registry natives. The folder also holds image-labels.csv and license.txt.
  - <raw>/segmented-images/{images,masks}/<uuid>.jpg: 1,000 of each, same names, plus bounding-boxes.json.
  - <raw>/_downloads/2_fold_split.csv: ';'-delimited file-name;class-name;split-index, one row per labeled image.
<raw>/_fetch/osf/ is a partial OSF mirror and is not read.

Splits: the official 2-fold cross-validation split, which has no test set. The split-index is mapped through
`split_map` (0 -> train, 1 -> val; registry split.notes) and looked up by file name. An image with no split row would be
'unknown' and skipped (none is). The CSV class-name strings follow the README ID table ('polyp', 'hemorroids',
'normal-z-line', ...) and are used only for the split.

Records: one per labeled image, labelled with its leaf folder. The 1,000 segmented images are byte-identical copies of
'polyps' images (md5-checked 2026-10-04) and share their names and folds. Their annotations are therefore attached to
the polyps record instead of a duplicate record (one image = one record = one holdout group):
  - The RGB JPEG mask is thresholded at `mask_threshold` (128; pixel values sit near 0 or at 224-255). It is written
    once as a 0/1 PNG to <raw>/_derived/masks/<uuid>.png, with mask_values {1: polyps}.
  - Boxes come from bounding-boxes.json, label 'polyp' -> native 'polyps' via label_values. xmin/ymin/xmax/ymax become
    x, y, w, h. They match the mask components with a median IoU of 0.991.
  - count = number of boxes: 945 images have 1, 47 have 2, 6 have 3, 1 has 4 and 1 has 10.
"""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image

from data_engine.adapters.core import AdapterError, Context, clip_box, walk_images


def read_folds(path: Path, smap: dict[str, str]) -> dict[str, str]:
    out: dict[str, str] = {}
    with open(path, newline="", encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh, delimiter=";"):
            name = (row.get("file-name") or "").strip()
            split = smap.get((row.get("split-index") or "").strip(), "unknown")
            if name:
                out[name] = split if out.get(name, split) == split else "unknown"
    return out


def _binary_mask(src: Path, dst: Path, threshold: int) -> np.ndarray:
    """0/1 uint8 polyp map, derived once from the JPEG mask and cached as a PNG."""
    if dst.exists():
        return np.asarray(Image.open(dst))
    with Image.open(src) as m:
        lm = (np.asarray(m.convert("L")) >= threshold).astype(np.uint8)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f"{dst.stem}.{os.getpid()}.tmp.png")
    Image.fromarray(lm).save(tmp)
    tmp.replace(dst)
    return lm


def _seg_fields(ctx: Context, name: str, label: str, seg: Path, boxes_json: dict, derived: Path) -> dict | None:
    """Mask + box fields for a polyps image that has a segmented copy, or None (counted) when they are unusable."""
    stem = Path(name).stem
    entry = boxes_json.get(stem)
    if entry is None:
        ctx.stats["seg_dropped:no_bbox_entry"] += 1
        return None
    w, h = int(entry["width"]), int(entry["height"])
    dst = derived / f"{stem}.png"
    lm = _binary_mask(seg / "masks" / name, dst, int(ctx.args.get("mask_threshold", 128)))
    if lm.shape != (h, w) or not lm.any():
        ctx.stats["seg_dropped:bad_mask"] += 1
        return None
    boxes, box_labels = [], []
    for b in entry["bbox"]:
        lab = ctx.map_value(b["label"])
        if lab is None:
            continue
        boxes.append(clip_box([b["xmin"], b["ymin"], b["xmax"] - b["xmin"], b["ymax"] - b["ymin"]], w, h))
        box_labels.append(lab)
    return {"mask": str(dst), "mask_values": {"1": label}, "mask_labels": [label], "boxes": boxes,
            "box_labels": box_labels, "count": len(boxes), "size": [w, h]}


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    smap = {str(k): v for k, v in (a.get("split_map") or {}).items()}
    if not smap:
        raise AdapterError("hyperkvasir: adapter_args.split_map (split-index -> split) is required")
    folds = read_folds(ctx.raw / a["split_csv"], smap)
    prefix = a.get("root", "labeled-images")
    root = ctx.raw / prefix
    seg = ctx.raw / a.get("seg_root", "segmented-images")
    seg_class = a.get("seg_class", "polyps")
    seg_names = set(os.listdir(seg / "masks")) if (seg / "masks").is_dir() else set()
    boxes_json = json.loads((seg / "bounding-boxes.json").read_text()) if seg_names else {}
    derived = ctx.raw / "_derived" / "masks"
    attached = set()
    for rel_in in walk_images(root):
        p = Path(rel_in)
        if len(p.parts) < 2:
            ctx.stats["skip:not_in_a_class_folder"] += 1
            continue
        split = folds.get(p.name, "unknown")
        if not ctx.usable(split):
            continue
        cls = p.parent.name
        label = ctx.map_value(cls)
        if label is None:
            continue
        fields: dict = {"labels": [label]}
        if cls == seg_class and p.name in seg_names:
            extra = _seg_fields(ctx, p.name, label, seg, boxes_json, derived)
            if extra:
                fields.update(extra)
                attached.add(p.name)
                ctx.stats["with_segmentation"] += 1
        yield ctx.record(root / rel_in, f"{prefix}/{rel_in}", split, **fields)
    if seg_names - attached:
        ctx.stats["seg_unattached"] += len(seg_names - attached)
