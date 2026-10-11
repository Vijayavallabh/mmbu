"""ISIC 2018 Task 3 / HAM10000 adapter (registry entry isic2018_task3, download_group isic2018_task3).

Layout (verified 2026-10-04, training and validation files only):
  - ISIC2018_Task3_Training_Input/ and ISIC2018_Task3_Validation_Input/ hold ISIC_<id>.jpg (10,015 / 193 images, all
    600 x 450 RGB without EXIF orientation) plus ATTRIBUTION.txt and LICENSE.txt (CC BY-NC 4.0).
  - Ground truth: ISIC2018_Task3_<Training|Validation>_GroundTruth/ISIC2018_Task3_<...>_GroundTruth.csv, with header
    'image,MEL,NV,BCC,AKIEC,BKL,DF,VASC', CRLF line ends and exactly one '1.0' per row. Each table names exactly the
    images of its folder.
  - _downloads/ISIC2018_Task3_Training_LesionGroupings.csv ('image,lesion_id,diagnosis_confirm_type') names the
    10,015 training images: 7,470 HAM_ lesions, none with two diagnoses. Validation images have no lesion id.
  - HAM10000_segmentations_lesion_tschandl/ISIC_<id>_segmentation.png (Dataverse file 3838943) has one mask per
    training image, each the size of its image. 9,613 are 'L' with lesion 255. The other 402 are 'P' files whose
    palette inverts the indices: the lesion is index 0, shown white, and the background is index 255, shown black.
The csv adapter cannot take groups from a second table or attach masks, hence this module (run once per part:
training and validation tables).

Records: labels = [diagnosis], the registry column whose cell is '1.0' (feeds ungrounded classification). A training
image also gets its lesion mask, with mask_values {255: diagnosis}, and one box around the largest lesion component
(grounded mask and box). A mask is read through convert('L'), so the palette decides what is lesion. The renderer
reads mask files without palette conversion, so any mask that is not already an 'L' file with values {0, 255} is
rewritten as one under <raw>/_derived/ham10000_masks/. A mask covering max_mask_frac or more of the image (two
full-frame close-ups and one at 99.1%) adds no mask or box, and the image keeps its label.

Splits: the image folder decides (split_map). A Test_Input folder would be skipped before any of its files is used.
Groups: split.group_key case_id is the lesion_id from group_table. Validation images, which have no lesion id, are
keyed by their ISIC id. Holdout: hashed under holdout_namespace 'isic' (holdout_split). That is the same key isic2019
uses for these HAM_ lesion ids (identical in its metadata), so a lesion lands on the same side in both entries.
exclude_id_files: as in isic2018_task1_2 (ISIC ids skipped before any of their files is used).
"""
from __future__ import annotations

import csv
import os
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image

from data_engine.adapters.core import Context, image_size
from data_engine.adapters.custom.isic2016_task2b import holdout_split     # one holdout definition for all ISIC entries
from data_engine.adapters.custom.isic2018_task1_2 import excluded_ids, isic_id
from data_engine.adapters.masks import components

TRUE_CELLS = {"1", "1.0"}


def read_table(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def lesion_mask(ctx: Context, mpath: Path, size: tuple[int, int], thr: int) -> tuple[Path | None, np.ndarray | None]:
    """(path of an 'L' {0, 255} mask that reads correctly without palette conversion, HxW bool lesion), or
    (None, None) if the mask does not match the image size."""
    im = Image.open(mpath)
    lesion = np.asarray(im.convert("L")) >= thr
    if (lesion.shape[1], lesion.shape[0]) != tuple(size):
        return None, None
    if im.mode == "L" and set(np.unique(np.asarray(im)).tolist()) <= {0, 255}:
        return mpath, lesion
    out = ctx.raw / "_derived" / "ham10000_masks" / mpath.name
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(out.stem + ".tmp.png")
        Image.fromarray(lesion.astype(np.uint8) * 255).save(tmp)
        os.replace(tmp, out)
    ctx.stats["mask:normalized_to_L"] += 1
    return out, lesion


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    image_col = a.get("image_col", "image")
    label_cols = list(a["label_cols"])
    prefix = a["image_root"]
    suffix = a.get("image_suffix", ".jpg")
    groups = {r[image_col].strip(): (r.get(a.get("group_col", "lesion_id")) or "").strip()
              for r in read_table(ctx.raw / a["group_table"])} if a.get("group_table") else {}
    exclude = excluded_ids(ctx)
    thr = int(a.get("mask_threshold", 128))
    min_area = int(a.get("box_min_area", 16))
    max_frac = float(a.get("max_mask_frac", 1.01))
    mroot = ctx.raw / a["masks_root"] if a.get("masks_root") else None
    template = a.get("mask_name", "{stem}_segmentation.png")
    folder = ctx.raw / prefix
    present = {p.name for p in folder.iterdir()} if folder.is_dir() else set()
    for row in read_table(ctx.raw / a["table"]):
        name = row[image_col].strip()
        rel = f"{prefix}/{name}{suffix}"
        split = ctx.official_split(rel, row)
        if not ctx.usable(split):                       # decided from the folder before any file of the item is used
            continue
        if isic_id(name) in exclude:
            ctx.stats["skip:excluded_id"] += 1
            continue
        hot = [c for c in label_cols if str(row.get(c, "")).strip() in TRUE_CELLS]
        if len(hot) != 1:
            ctx.stats["skip:no_registry_label" if not hot else "skip:several_labels"] += 1
            continue
        label = ctx.map_value(hot[0])
        if label is None:
            continue
        if f"{name}{suffix}" not in present:
            ctx.stats["skip:missing_image"] += 1
            continue
        img = ctx.raw / rel
        fields: dict = {"labels": [label]}
        if mroot is not None:
            mpath = mroot / template.format(stem=name)
            size = image_size(img)
            path, lesion = lesion_mask(ctx, mpath, size, thr) if mpath.exists() else (None, None)
            if not mpath.exists():
                ctx.stats["mask:missing"] += 1
            elif lesion is None:
                ctx.stats["mask:size_mismatch"] += 1
            elif not lesion.any():
                ctx.stats["mask:empty"] += 1
            elif lesion.mean() >= max_frac:
                ctx.stats["mask:covers_image"] += 1
            else:
                comps = components(lesion.astype(np.uint8), 1, min_area)[:1]     # largest component: the lesion
                fields.update(mask=str(path), mask_values={"255": label}, mask_labels=[label], size=list(size),
                              boxes=[[float(v) for v in b] for b in comps], box_labels=[label] * len(comps))
        group = groups.get(name)
        if not group:
            group = isic_id(name)
            ctx.stats["group:isic_id"] += 1
        rec = ctx.record(img, rel, split, row=row, group_override=group, **fields)
        rec["split"] = holdout_split(ctx, rec["group"])
        yield rec
