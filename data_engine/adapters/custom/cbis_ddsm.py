"""CBIS-DDSM adapter (8 registry entries cbis_ddsm_<space>, download_group cbis_ddsm).

Raw layout: TRAINING series only (registry refs are the Mass/Calc-Training manifests) fetched by
data_engine.fetchers.tcia_fetch to <raw>/_fetch/tcia/<PatientID>/<SeriesUID>/*.dcm, plus the train case CSVs in
<raw>/_downloads/. DICOMs are matched by PatientID (full mammogram: 'Mass-Training_P_00001_LEFT_CC'; ROI series:
same + '_<abnormality id>'); in an ROI series the mask is the binary image with the full mammogram's dimensions and
the crop is the small one (decided by content, as the CSV paths are stale).
Participants listed in adapter_args.exclude_participants (images shared with the official TEST split) are dropped.
Per mammogram one record: an 8-bit PNG (<=1280 px long side, 0.5-99.5 percentile window) and a label map whose
pixel value i marks abnormality i; mask_values map i to that abnormality's label in this entry's label space.
Descriptor spaces keep single-valued rows only ('IRREGULAR-ARCHITECTURAL_DISTORTION' is skipped).
A sidecar <key>_abn.json records which abnormality ROI series were on disk when the label map was made (and the full
mammogram's shape); the map is rebuilt when that set changes, e.g. after a deferred ROI manifest is fetched.
"""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image

from data_engine.adapters.core import Context
from data_engine.adapters.masks import components

MAX_SIDE = 1280
SPACES = {  # entry id -> (CSV columns, abnormality types used, per-image label?)
    "cbis_ddsm_pathology": (("pathology",), ("mass", "calc"), False),
    "cbis_ddsm_abnormality": (("abnormality type",), ("mass", "calc"), False),
    "cbis_ddsm_mass_shape": (("mass shape",), ("mass",), False),
    "cbis_ddsm_mass_margins": (("mass margins",), ("mass",), False),
    "cbis_ddsm_calc_type": (("calc type",), ("calc",), False),
    "cbis_ddsm_calc_distribution": (("calc distribution",), ("calc",), False),
    "cbis_ddsm_density": (("breast_density", "breast density"), ("mass", "calc"), True),
    "cbis_ddsm_assessment": (("assessment",), ("mass", "calc"), False),
}


def _read_dicom(path: Path) -> np.ndarray:
    import pydicom
    return pydicom.dcmread(str(path)).pixel_array


def _series_files(root: Path, patient_id: str) -> list[Path]:
    d = root / patient_id
    return sorted(d.rglob("*.dcm")) if d.exists() else []


def _to_png8(arr: np.ndarray) -> Image.Image:
    a = arr.astype(np.float32)
    lo, hi = np.percentile(a, [0.5, 99.5])
    hi = hi if hi > lo else lo + 1.0
    img = Image.fromarray((np.clip((a - lo) / (hi - lo), 0, 1) * 255).round().astype(np.uint8))
    s = min(1.0, MAX_SIDE / max(img.size))
    return img.resize((max(1, round(img.width * s)), max(1, round(img.height * s))), Image.LANCZOS) if s < 1 else img


def _rows(ctx: Context) -> list[dict]:
    rows = []
    for name in ctx.args["train_csvs"]:
        path = next(iter(ctx.raw.rglob(name)), None)
        if path is None:
            ctx.stats[f"skip:missing_csv:{name}"] += 1
            continue
        kind = "mass" if name.startswith("mass") else "calc"
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                r = {k.strip(): (v or "").strip() for k, v in r.items()}
                r["_kind"] = kind
                rows.append(r)
    return rows


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    columns, kinds, per_image = SPACES[ctx.entry["id"]]
    if not ctx.usable("train"):
        return
    excluded = set(a.get("exclude_participants") or [])
    sep = a.get("multi_value_separator", "-")
    tcia = ctx.raw / "_fetch" / "tcia"
    out = ctx.raw / "_derived"
    out.mkdir(parents=True, exist_ok=True)
    images = defaultdict(list)                  # full-image PatientID -> CSV rows (abnormalities)
    for r in _rows(ctx):
        participant = "P_" + r["patient_id"].split("P_")[-1]
        if participant in excluded:
            ctx.stats["skip:participant_in_official_test"] += 1
            continue
        prefix = "Mass-Training" if r["_kind"] == "mass" else "Calc-Training"
        key = f"{prefix}_{r['patient_id']}_{r['left or right breast']}_{r['image view']}"
        images[key].append(r)
    for key in sorted(images):
        rows = images[key]
        full = _series_files(tcia, key)
        if not full:
            ctx.stats["skip:missing_full_image"] += 1
            continue
        participant = "P_" + rows[0]["patient_id"].split("P_")[-1]
        ipath, mpath, side = out / f"{key}.png", out / f"{key}_abn.png", out / f"{key}_abn.json"
        rois = {r["abnormality id"]: _series_files(tcia, f"{key}_{r['abnormality id']}") for r in rows}
        avail = sorted(int(a) for a, files in rois.items() if files)
        meta = json.loads(side.read_text()) if side.exists() else None
        if not ipath.exists() or not mpath.exists() or meta is None or meta["rois"] != avail:
            arr = _read_dicom(full[0])
            img = _to_png8(arr)
            img.save(ipath)
            labelmap = np.zeros((img.height, img.width), np.uint8)
            for r in rows:
                masks = [m for m in (_read_dicom(p) for p in rois[r["abnormality id"]])
                         if m.shape == arr.shape and len(np.unique(m)) <= 2]
                if not masks:
                    continue
                m = Image.fromarray((masks[0] > 0).astype(np.uint8) * 255).resize(img.size, Image.NEAREST)
                labelmap[np.asarray(m) > 127] = int(r["abnormality id"])
            Image.fromarray(labelmap).save(mpath)
            side.write_text(json.dumps({"rois": avail, "shape": list(arr.shape)}))
        labelmap = np.asarray(Image.open(mpath)).astype(np.int32)
        w, h = Image.open(ipath).size
        if per_image:
            vals = {r.get(c) for r in rows for c in columns if r.get(c)}
            if len(vals) == 1:
                yield ctx.record(ipath, key, "train", labels=[vals.pop()], size=[w, h], group_override=participant)
            continue
        boxes, box_labels, mask_values = [], [], {}
        for r in rows:
            if r["_kind"] not in kinds:
                continue
            val = next((r.get(c) for c in columns if r.get(c)), "")
            if not val or (sep in val and ctx.entry["id"] not in ("cbis_ddsm_pathology", "cbis_ddsm_abnormality")):
                ctx.stats["skip:multi_or_empty_value"] += 1
                continue
            if columns == ("abnormality type",):
                val = "calcification" if val.startswith("calc") else val
            idx = int(r["abnormality id"])
            comps = components(labelmap, idx, min_area=4)
            if not comps:
                ctx.stats["skip:no_roi_mask"] += 1
                continue
            xs = [c[0] for c in comps] + [c[0] + c[2] for c in comps]
            ys = [c[1] for c in comps] + [c[1] + c[3] for c in comps]
            boxes.append([float(min(xs)), float(min(ys)), float(max(xs) - min(xs)), float(max(ys) - min(ys))])
            box_labels.append(val)
            mask_values[str(idx)] = val
        if not boxes:
            continue
        labels = sorted(set(box_labels))
        yield ctx.record(ipath, key, "train", labels=labels, boxes=boxes, box_labels=box_labels, mask=str(mpath),
                         mask_values=mask_values, mask_labels=labels, count=len(boxes), size=[w, h],
                         group_override=participant)
