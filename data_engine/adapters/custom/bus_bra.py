"""BUS-BRA adapter (registry entry bus_bra, download_group bus_bra).

Layout (Zenodo record 8231412, verified 2026-10-04): BUSBRA.zip extracted to <raw>/BUSBRA: Images/bus_NNNN-x.png (1,875
8-bit grayscale PNGs; x = l / r / s), Masks/mask_NNNN-x.png (1-bit PNGs, 0/255, same size as the image, exactly one
8-connected lesion component each), bus_data.csv (one row per image: ID, Case, Histology, Pathology, BIRADS, Device, Width,
Height, Side, BBOX), 5-fold-cv.csv / 10-fold-cv.csv (cross-validation folds) and LICENSE.txt.

Splits: BUS-BRA has no fixed official split (every cross-validation fold is the test fold once), so every image is
official 'train' and the internal holdout is the group hash over the bus_data.csv 'Case' column (1,064 cases = patients,
split.group_key). The CV tables are not read (their valid_k flags are image-level and would split cases).

Fields: one record per (image, label field). Each adapter_args part names a bus_data.csv column (`field`: Pathology,
BIRADS or Histology, the registry labels' `field`), and every record carries `field` = that column, so a field-aware shard
builder can route each field's ungrounded_classification task and question.options_name_by_field. relpath gets a
'#<field>' suffix so the records of one image stay distinct (MSV item ids hash the relpath). The lesion mask (written once
as a 0/1 PNG to <raw>/_derived/masks/<ID>.png and shared by all parts) carries the part's label. The lesion box comes from
the mask (the CSV BBOX column is the mask box in 1-based [x+1, y+1, w-1, h-1] form on 1,874 images and wrong on
bus_0845-s); only parts with `boxes: true` emit it, because the registry restricts detection to the Pathology class.
"""
from __future__ import annotations

import csv
import os
from typing import Iterator

import numpy as np
from PIL import Image

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.masks import components


def _lesion_mask(src, dst) -> np.ndarray:
    """0/1 uint8 lesion map, derived once from the 1-bit source mask and cached as an 8-bit PNG."""
    if dst.exists():
        return np.asarray(Image.open(dst))
    with Image.open(src) as m:
        lm = (np.asarray(m.convert("L")) > 127).astype(np.uint8)
    tmp = dst.with_name(f"{dst.stem}.{os.getpid()}.tmp.png")
    Image.fromarray(lm).save(tmp)
    tmp.replace(dst)
    return lm


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    field = a.get("field")
    if not field:
        raise AdapterError("bus_bra: every adapter_args part must set `field` (a bus_data.csv label column)")
    root_rel = a.get("root", "BUSBRA")
    root = ctx.raw / root_rel
    out = ctx.raw / "_derived" / "masks"
    out.mkdir(parents=True, exist_ok=True)
    with open(root / a.get("table", "bus_data.csv"), newline="", encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    image_prefix, mask_prefix = a.get("image_prefix", "bus_"), a.get("mask_prefix", "mask_")
    for row in rows:
        image_id = row[a.get("id_col", "ID")].strip()
        rel = f"{root_rel}/{a.get('images_dir', 'Images')}/{image_id}.png"
        split = ctx.official_split(rel, row)
        if not ctx.usable(split):                     # decided from the table, before any file of the item is read
            continue
        label = ctx.map_value(row[field])
        if not label:
            ctx.stats[f"skip:no_{field}"] += 1
            continue
        if not image_id.startswith(image_prefix):
            raise AdapterError(f"bus_bra: ID {image_id!r} does not start with {image_prefix!r}")
        mask_src = root / a.get("masks_dir", "Masks") / f"{mask_prefix}{image_id[len(image_prefix):]}.png"
        if not mask_src.exists():
            ctx.stats["skip:no_mask"] += 1
            continue
        with Image.open(ctx.raw / rel) as im:
            w, h = im.size
        lm = _lesion_mask(mask_src, out / f"{image_id}.png")
        if lm.shape != (h, w):
            ctx.stats["skip:mask_size_mismatch"] += 1
            continue
        if not lm.any():
            ctx.stats["skip:empty_mask"] += 1
            continue
        fields = {"labels": [label], "mask": str(out / f"{image_id}.png"), "mask_values": {"1": label},
                  "mask_labels": [label], "size": [w, h], "field": field}
        if a.get("boxes"):
            boxes = [[float(t) for t in b] for b in components(lm, 1, int(a.get("min_area", 16)))]
            fields.update(boxes=boxes, box_labels=[label] * len(boxes), count=len(boxes))
        yield ctx.record(ctx.raw / rel, f"{rel}#{field}", split, row=row, **fields)
