"""GRAZPEDWRI-DX adapter (registry entry grazpedwri_dx, download_group grazpedwri_dx).

Layout (figshare 14825193 v2, verified 2026-10-04):
  - images_part1..4.zip were extracted flat into <raw>/: 20,327 16-bit grayscale PNGs named
    '<patient:04d>_<timehash>_<study:02d>_WRI-<side><projection>_<sex><age:03d>.png'.
  - folder_structure.zip gave <raw>/supervisely/{meta.json, wrist/ann/<stem>.json}, <raw>/yolov5/{meta.yaml, labels/},
    <raw>/pascalvoc/ and <raw>/notebooks/.
  - dataset.csv was saved as <raw>/_downloads/b07f6cd4f1_35026432 (figshare file 35026432). It has one row per image:
    filestem, patient_id, ..., diagnosis_uncertain, osteopenia, ...

Annotations: the Supervisely JSON is read because it is the only export that keeps the polygons and the image tags.
  - Rectangles (2 points): boneanomaly, foreignbody, fracture, metal, pronatorsign, softtissue, text. Polygons:
    bonelesion, periostealreaction. Line: 'axis'. Class counts equal the paper's Table 1.
  - Its boxes equal the YOLO export on 20,326 of 20,327 images (max difference 0.001 px). The exception,
    5467_0365242890_01_WRI-R1_M010, has a near-whole-image 'metal' box (dataset.csv metal = 1) that the YOLO export
    lacks.
  - 'text' (burned-in letters) and 'axis' map to null in label_values: they are non-diagnostic and excluded from task
    targets.
  - Boxes are [x0, y0, x1 - x0, y1 - y0], as in the YOLO export. A polygon class adds its polygon as a segment (for
    grounded_mask) and its extent as a box.
  - Image-level labels = the distinct diagnostic box classes, plus 'osteopenia' when dataset.csv osteopenia == 1 (equal
    to the Supervisely tag on every image). Only single-label images therefore feed ungrounded classification, which
    the shard builder enforces.

Dropped images:
  - diagnosis_uncertain == 1 (537 images), when `drop_diagnosis_uncertain` is set (registry notes: 'consider excluding').
  - Images with no diagnostic object and no osteopenia tag carry no registry label, so they are skipped and counted.
The size comes from the JSON, which equals the PNG header on every image (checked 2026-10-04).

Splits and groups: there is no official split, so every image is 'train'. The group is the dataset.csv patient_id
(`group_from: col:patient_id`, which equals the 4-digit file-name prefix), so all studies of one patient fall on the same
side of the holdout.
"""
from __future__ import annotations

import csv
import json
import os
from typing import Iterator

from data_engine.adapters.core import AdapterError, Context, clip_box

TRUE = {"1", "1.0", "true", "yes"}


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    with open(ctx.raw / a["table"], newline="", encoding="utf-8-sig") as fh:
        rows = {row["filestem"].strip(): row for row in csv.DictReader(fh)}
    ann_dir = ctx.raw / a.get("annotations", "supervisely/wrist/ann")
    meta = json.loads((ctx.raw / a.get("meta", "supervisely/meta.json")).read_text())
    shapes = {c["title"]: c["shape"] for c in meta["classes"]}
    tag_col = a.get("tag_label_col", "osteopenia")
    tag_label = ctx.map_value(tag_col)
    drop_uncertain = bool(a.get("drop_diagnosis_uncertain"))
    images_root = a.get("images_root", ".")
    for name in sorted(os.listdir(ctx.raw / images_root)):
        if not name.lower().endswith(".png"):
            continue
        stem = name[:-4]
        rel = name if images_root in ("", ".") else f"{images_root}/{name}"
        row = rows.get(stem)
        if row is None:
            ctx.stats["skip:no_csv_row"] += 1
            continue
        split = ctx.official_split(rel, row)
        if not ctx.usable(split):
            continue
        if drop_uncertain and str(row.get("diagnosis_uncertain", "")).strip().lower() in TRUE:
            ctx.stats["skip:diagnosis_uncertain"] += 1
            continue
        ann_path = ann_dir / f"{stem}.json"
        if not ann_path.exists():
            ctx.stats["skip:no_annotation_file"] += 1
            continue
        ann = json.loads(ann_path.read_text())
        w, h = int(ann["size"]["width"]), int(ann["size"]["height"])
        boxes, box_labels, segments = [], [], []
        for obj in ann.get("objects", []):
            cls = obj["classTitle"]
            if cls not in shapes:
                raise AdapterError(f"grazpedwri_dx: class {cls!r} not in supervisely/meta.json ({stem})")
            lab = ctx.map_value(cls)
            if lab is None:
                continue
            shape, pts = shapes[cls], obj["points"]["exterior"]
            if shape not in ("rectangle", "polygon") or len(pts) < (3 if shape == "polygon" else 2):
                ctx.stats[f"skip_object:{shape}_{len(pts)}_points"] += 1
                continue
            xs, ys = [float(p[0]) for p in pts], [float(p[1]) for p in pts]
            box = clip_box([min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)], w, h)
            if box[2] < 1 or box[3] < 1:
                ctx.stats["skip_object:degenerate_box"] += 1
                continue
            boxes.append(box)
            box_labels.append(lab)
            if shape == "polygon":
                segments.append({"label": lab, "segmentation": [[v for x, y in zip(xs, ys) for v in (x, y)]]})
        labels = sorted(set(box_labels))
        if tag_label is not None and str(row.get(tag_col, "")).strip().lower() in TRUE:
            labels.append(tag_label)
        if not labels:
            ctx.stats["skip:no_diagnostic_finding"] += 1
            continue
        yield ctx.record(ctx.raw / rel, rel, split, row=row, labels=labels, boxes=boxes, box_labels=box_labels,
                         segments=segments or None, count=len(boxes), size=[w, h])
