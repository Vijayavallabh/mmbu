"""BUS-UCLM adapter (registry entry bus_uclm, download_group bus_uclm).

Layout (Mendeley Data V3 'Download All' zip, verified 2026-10-11 on the non-test items only): <root> =
'BUS-UCLM Breast ultrasound lesion segmentation dataset/BUS-UCLM' holds images/XXXX_NNN.png, masks/XXXX_NNN.png (same
names) and INFO.csv (';'-separated, BOM, CRLF; header Image;Resolution;Label;Doppler;Marks;Combined; 683 rows, one per
image; XXXX = four-letter patient code, 38 patients). Of the 620 non-test images, 607 are RGB 856x606; the 13 images of
patient HESN are RGBA (alpha 255 everywhere) at 608-792 x 468-489. Every non-test mask is RGB 856x606 with only pure
black, pure green (0,255,0) = benign lesion and pure red (255,0,0) = malignant lesion; the mask colour always agrees
with the INFO.csv 'Label' (Normal = all black, Benign = green only, Malignant = red only, never both).

HESN masks were drawn on the image stretched to 856x606: the mask NEAREST-resized to the image size fits the lesion,
the unscaled mask does not (checked visually on HESN_002..005). A mask whose size differs from its image is therefore
resized to the image size (stats 'mask_resized_to_image'); the image keeps its native geometry.

Splits: the Mendeley record defines none; the authors' scripts (github.com/noeliavallez/BUS-UCLM-Dataset) hold out five
'test_cases' patients, registered as the official test split. The split is decided from the image file name
(adapter_args split_from 're:' + split_map with the five codes -> test, split_default train) before any file of the item
is opened; test patients' images and masks are never read. group = patient code (split.group_key patient_id).

Records: one per INFO.csv row, label = 'Label' (Benign / Malignant / Normal). Rows whose exclude_if column matches
(Combined == Yes: composite frames holding several scans) are skipped. Lesion images get a one-channel label map
<raw>/_derived/masks/<stem>.png (value 1 = Benign, 2 = Malignant, from mask_colors order) and one box per 8-connected
lesion component >= min_area (count = number of boxes). Images with Marks == Yes (arrows, crosses or drawn boxes on the
mass: a shortcut) keep the label and the mask but get no boxes and, unless marks_keep_count is true, no count (registry
marks_policy keeps them for classification and masks only, excluding grounded_box / detection; the marks point at the
lesions, so they are a counting shortcut too) and carry 'marks': True for auditing. Normal images carry the label only (their
masks are checked to be all black). Doppler rows (per_image_metadata) carry 'metadata_overrides' (submodality) and
'context_override' (question context) for consumers that honour per-record overrides.
"""
from __future__ import annotations

import csv
import os
import re
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.masks import components, load_label_map, parse_color


def _save_atomic(arr: np.ndarray, dst: Path) -> None:
    tmp = dst.with_name(f".{dst.stem}.{os.getpid()}.tmp.png")
    Image.fromarray(arr).save(tmp)
    tmp.replace(dst)


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    root_rel = a["root"]
    root = ctx.raw / root_rel
    name_re = re.compile(a.get("name_regex", r"^(?P<g>[A-Z]{4})_\d{3}\.png$"))
    colors = {parse_color(k): v for k, v in a["mask_colors"].items()}            # packed RGB -> native
    lesion_value = {lab: i + 1 for i, lab in enumerate(a["mask_colors"].values())}  # native -> label-map value
    palette = sorted(colors)
    min_area = int(a.get("min_area", 16))
    yes = {str(v).strip() for v in a.get("marks_values", ["Yes"])}
    exclude = {col: {str(v).strip() for v in vals} for col, vals in (a.get("exclude_if") or {}).items()}
    overrides = a.get("per_image_metadata") or {}
    out = ctx.raw / "_derived" / "masks"
    out.mkdir(parents=True, exist_ok=True)
    with open(root / a.get("table", "INFO.csv"), newline="", encoding=a.get("encoding", "utf-8-sig")) as fh:
        rows = list(csv.DictReader(fh, delimiter=a.get("sep", ";")))
    for row in rows:
        name = row[a.get("image_col", "Image")].strip()
        if not name_re.match(name):
            raise AdapterError(f"bus_uclm: unexpected image name {name!r} in {a.get('table', 'INFO.csv')}")
        rel = f"{root_rel}/{a.get('images_dir', 'images')}/{name}"
        split = ctx.official_split(rel, row)
        if not ctx.usable(split):                       # decided from the file name, before any file is opened
            continue
        hit = [col for col, vals in exclude.items() if (row.get(col) or "").strip() in vals]
        if hit:
            ctx.stats[f"skip:excluded:{hit[0]}"] += 1
            continue
        label = ctx.map_value(row[a["label_col"]])
        if label is None:
            ctx.stats["skip:no_label"] += 1
            continue
        img_path = ctx.raw / rel
        mask_src = root / a.get("masks_dir", "masks") / name
        if not mask_src.exists():
            ctx.stats["skip:no_mask"] += 1
            continue
        with Image.open(img_path) as im:
            w, h = im.size
        cm = load_label_map(mask_src, palette=palette)                   # packed colour per pixel, 0 = black
        if cm.shape != (h, w):
            cm = np.asarray(Image.fromarray(cm).resize((w, h), Image.NEAREST))
            if label in lesion_value:
                ctx.stats["mask_resized_to_image"] += 1
        present = {colors[c] for c in np.unique(cm) if c in colors}
        expected = {label} if label in lesion_value else set()
        if present != expected:
            ctx.stats["skip:mask_label_conflict"] += 1
            continue
        fields: dict = {"labels": [label], "size": [w, h]}
        marked = (row.get(a.get("marks_col", "Marks")) or "").strip() in yes
        if marked:
            fields["marks"] = True
            ctx.stats["marks"] += 1
        if label in lesion_value:
            v = lesion_value[label]
            lm = np.zeros((h, w), np.uint8)
            for c, lab in colors.items():
                lm[cm == c] = lesion_value[lab]
            mpath = out / f"{Path(name).stem}.png"
            if not mpath.exists():
                _save_atomic(lm, mpath)
            fields.update(mask=str(mpath), mask_values={str(v): label}, mask_labels=[label])
            boxes = [[float(t) for t in b] for b in components(lm, v, min_area)]
            if not marked:
                fields.update(boxes=boxes, box_labels=[label] * len(boxes), count=len(boxes) or None)
            elif a.get("marks_keep_count"):
                fields["count"] = len(boxes) or None
        for col, by_value in overrides.items():
            ov = by_value.get((row.get(col) or "").strip())
            if ov:
                meta = {k: x for k, x in ov.items() if k != "context"}
                if meta:
                    fields["metadata_overrides"] = meta
                if ov.get("context"):
                    fields["context_override"] = ov["context"]
                ctx.stats[f"override:{col}"] += 1
        yield ctx.record(img_path, rel, split, row=row, **fields)
