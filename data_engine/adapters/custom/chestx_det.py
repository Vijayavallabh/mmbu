"""ChestX-Det adapter (registry entry chestx_det, download_group chestx_det).

Layout (verified 2026-10-04): <raw>/train/<file_name> (3,025 PNGs, 1024x1024, 8-bit grayscale; 37 are opaque gray
RGBA) extracted from the official train_data.zip, and <raw>/_downloads/ChestX_Det_train.json, a list of
{file_name, syms, boxes, polygons}: 13 classes; 'boxes' are [x1, y1, x2, y2] and equal the extents of the paired
instance contour in 'polygons' ([[x, y], ...]); syms/boxes/polygons are paired 1:1. The official test material
(ChestX_Det_test.json, test_data.zip) is never downloaded.

Splits: adapter_args.annotations maps an official split to its annotation JSON. Each split is checked with
ctx.usable() before its JSON or any of its images is opened, so a JSON listed under 'test' is never read. There is
no official val: the MSV holdout is the per-image hash slice (registry group_key: image; files are renumbered
integers without NIH patient IDs).

Records: one per image with findings. Image labels = the distinct 'syms' (so only single-class images feed ungrounded
classification); one box and one polygon segment per instance. Boxes are pixel-inclusive ([x1, y1, x2 - x1 + 1,
y2 - y1 + 1]), the same frame as the rasterized contour. Images with empty 'syms' (547 in train) are skipped: the
registry forbids inventing a 'no finding' label and the record format has no empty detection negatives.
"""
from __future__ import annotations

import json
from pathlib import Path, PurePosixPath
from typing import Iterator

from data_engine.adapters.core import AdapterError, Context, clip_box, image_size


def _box(b, fmt: str) -> list[float]:
    x1, y1, x2, y2 = (float(v) for v in b)
    pad = 1.0 if fmt == "xyxy_inclusive" else 0.0
    return [x1, y1, x2 - x1 + pad, y2 - y1 + pad]


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    annotations = a.get("annotations")
    if not isinstance(annotations, dict):
        raise AdapterError("chestx_det adapter_args.annotations must map official split -> annotation JSON")
    fmt = a.get("box_format", "xyxy_inclusive")
    if fmt not in ("xyxy", "xyxy_inclusive"):
        raise AdapterError(f"unknown box_format {fmt!r}")
    prefix = a.get("images_root", "train")
    for raw_split, rel_json in annotations.items():
        split = ctx._alias(raw_split) or "unknown"
        if not ctx.usable(split):
            continue
        items = json.loads((ctx.raw / rel_json).read_text())
        for item in sorted(items, key=lambda d: d["file_name"]):
            name = PurePosixPath(item["file_name"]).name           # flat folder; never follow path components
            syms = [ctx.map_value(s) for s in item.get("syms") or []]
            boxes_xyxy, polys = item.get("boxes") or [], item.get("polygons") or []
            if not syms:
                ctx.stats["skip:no_findings"] += 1
                continue
            if not (len(syms) == len(boxes_xyxy) == len(polys)):
                ctx.stats["skip:unpaired_annotations"] += 1
                continue
            path = ctx.raw / prefix / name
            if not path.exists():
                ctx.stats["skip:missing_image"] += 1
                continue
            w, h = image_size(path)
            boxes, box_labels, segments = [], [], []
            for lab, b, poly in zip(syms, boxes_xyxy, polys):
                if lab is None:
                    continue
                box = clip_box(_box(b, fmt), w, h)
                if box[2] < 1 or box[3] < 1:
                    ctx.stats["skip:degenerate_box"] += 1
                    continue
                boxes.append(box)
                box_labels.append(lab)
                flat = [float(v) for pt in poly for v in pt[:2]]
                if len(flat) >= 6:
                    segments.append({"label": lab, "segmentation": [flat]})
                else:
                    ctx.stats["no_polygon"] += 1
            if not boxes:
                ctx.stats["skip:no_usable_instance"] += 1
                continue
            rel = (Path(prefix) / name).as_posix()
            yield ctx.record(path, rel, split, labels=sorted(set(box_labels)), boxes=boxes, box_labels=box_labels,
                             segments=segments or None, count=len(boxes), size=[w, h])
