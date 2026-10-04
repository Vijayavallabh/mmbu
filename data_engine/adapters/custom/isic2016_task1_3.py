"""ISIC 2016 Parts 1/3/3B adapter (registry entry isic2016_task1_3, download_group isic2016_task1_3).

Layout (verified 2026-10-04): ISBI2016_ISIC_Part3B_Training_Data/ holds ISIC_<id>.jpg (900 RGB JPEGs, 74 distinct
sizes from 767 x 576 to 4288 x 2848) and ISIC_<id>_Segmentation.png (8-bit lesion masks, values {0, 255}, each the
size of its image). _downloads/ISBI2016_ISIC_Part3B_Training_GroundTruth.csv has no header and CRLF line ends. It
has one row per image, 'ISIC_<id>,benign|malignant' (727 / 173), and names exactly the 900 image files. The generic
csv adapter reads a header row and cannot attach masks, hence this module.

Splits: the image folder decides (split_map). A Part3B Test_Data folder would match the image glob only to be
skipped before any of its files is opened. An image is skipped if it has no CSV row, conflicting rows, or a
missing, empty or wrongly sized mask.

Records: labels = [diagnosis] feeds ungrounded classification. The mask is the lesion PNG with mask_values
{mask_foreground: diagnosis}: one primary lesion per image, labelled with that image's diagnosis. One box around
the largest lesion component feeds the grounded box. 894 masks are a single component. The other 6 add a fragment
of under 0.7% of the lesion area, which stays in the mask but gets no box of its own.

Groups and holdout: the group is the ISIC image id, and the train/holdout slice is hashed on holdout_namespace,
shared with isic2016_task2b (see that module), so an image shared by both entries is never train in one and
holdout in the other.
"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Iterator

from data_engine.adapters.core import Context, image_size
from data_engine.adapters.custom.isic2016_task2b import holdout_split     # one definition for all ISIC entries
from data_engine.adapters.masks import components, load_label_map


def read_diagnoses(path: Path) -> dict[str, set[str]]:
    """Headerless 'ISIC_<id>,<diagnosis>' rows -> {id: {diagnosis, ...}} (a set, so conflicts are visible)."""
    out: dict[str, set[str]] = {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        for row in csv.reader(f):
            if len(row) >= 2 and row[0].strip():
                out.setdefault(row[0].strip(), set()).add(row[1].strip())
    return out


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    diagnoses = read_diagnoses(ctx.raw / a["table"])
    fg = int(a.get("mask_foreground", 255))
    template = a.get("mask_name", "{stem}_Segmentation.png")
    min_area = int(a.get("box_min_area", 16))
    for img in ctx.glob(a["images"]):
        rel = img.relative_to(ctx.raw).as_posix()
        split = ctx.official_split(rel)
        if not ctx.usable(split):                      # decided from the folder before any file is opened
            continue
        found = diagnoses.get(img.stem)
        if not found:
            ctx.stats["skip:no_csv_row"] += 1
            continue
        if len(found) != 1:
            ctx.stats["skip:conflicting_csv_rows"] += 1
            continue
        label = ctx.map_value(next(iter(found)))
        if label is None:
            continue
        mpath = img.with_name(template.format(stem=img.stem))
        if not mpath.exists():
            ctx.stats["skip:no_mask"] += 1
            continue
        w, h = image_size(img)
        lm = load_label_map(mpath)
        if lm.shape != (h, w):
            ctx.stats["skip:mask_size_mismatch"] += 1
            continue
        if not (lm == fg).any():
            ctx.stats["skip:empty_mask"] += 1
            continue
        comps = components(lm, fg, min_area)[:1]       # largest component first: the primary lesion
        rec = ctx.record(img, rel, split, labels=[label], mask=str(mpath), mask_values={str(fg): label},
                         mask_labels=[label], boxes=[[float(v) for v in b] for b in comps],
                         box_labels=[label] * len(comps), size=[w, h])
        rec["split"] = holdout_split(ctx, rec["group"])
        yield rec
