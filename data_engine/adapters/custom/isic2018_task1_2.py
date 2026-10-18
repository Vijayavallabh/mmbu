"""ISIC 2018 Tasks 1 and 2 adapter (registry entry isic2018_task1_2, download_group isic2018_task1_2).

Layout (verified 2026-10-04, training and validation files only): ISIC2018_Task1-2_Training_Input/ and
ISIC2018_Task1-2_Validation_Input/ hold ISIC_<7 digits>.jpg (2,594 / 100 RGB JPEGs, 206 / 21 distinct sizes from
640 x 480 to 6,748 x 4,499, no EXIF orientation) plus ATTRIBUTION.txt and LICENSE.txt (CC0). The masks are 8-bit 'L'
PNGs with values {0, 255}, each the size of its image, and every image has all six:
  - Task 1: ISIC2018_Task1_{Training,Validation}_GroundTruth/ISIC_<id>_segmentation.png. Every lesion mask is a
    single 8-connected component, 0.3% to 98.7% of the image.
  - Task 2: ISIC2018_Task2_Training_GroundTruth_v3/ and ISIC2018_Task2_Validation_GroundTruth/ hold
    ISIC_<id>_attribute_<attribute>.png for the five attributes. 514 training and 17 validation images have none.
    Attributes overlap in 453 training and 13 validation images, up to 100% of the smaller mask.

Records: the entry holds two label spaces, and a record never mixes them.
  - Lesion record (Task 1): boxes = [box of the largest lesion component], box_labels = [lesion_label], count 1.
    It has no mask, so 'lesion' feeds detection only (registry: 'The lesion label is only for detection').
  - Attribute record (Task 2): one segment per present attribute, as {"label", "segmentation": compressed COCO RLE}
    (decoded by masks.rle_to_mask). mask_labels holds the image's true attribute set, which one integer label map
    could not hold where attributes overlap. No boxes: the masks are superpixel-coarse. Images with no attribute
    yield no attribute record.
Both records of an image share its relpath and group, so they always land on the same side of the holdout. An image
whose lesion mask is missing, empty or wrongly sized yields no lesion record. An image with any attribute mask missing
or wrongly sized yields no attribute record, because its label set could be incomplete.

Splits: the input folder decides (split_map). A Task1-2 Test_Input folder would match the image glob and be skipped
before any of its files is opened.

Groups and holdout: the group is the ISIC id (registry group_key image; the package has no lesion ids), except for
the images listed in lesion_groups ({lesion_id: [ISIC ids]}), which take that lesion id. The list holds the 30
training images that ISIC 2019's metadata places in 15 multi-image MSK4 lesions (lesion_id column of
ISIC_2019_Training_Metadata.csv), the lesions isic2019 groups by lesion id. Keying them by ISIC id here put 4 of them
on train while isic2019 holds out their lesion, and split lesion MSK4_0010006 across train and holdout within this
entry (measured 2026-10-11). A lesion group is coarser than an image group, so no image is ever split. The train/holdout
slice is hashed under holdout_namespace (holdout_split from isic2016_task2b), so every ISIC entry keyed by the same
id under that namespace puts the image on the same side.

exclude_id_files (optional): text files listing one ISIC id per line, given as absolute paths or relative to the raw
dir. Listed ids are skipped before any of their files is opened. The registry's split.notes ask for this for ids that
sit in another ISIC challenge's official test split.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image

from data_engine.adapters.core import AdapterError, Context, image_size
from data_engine.adapters.custom.isic2016_task2b import holdout_split, rle_encode     # shared ISIC definitions
from data_engine.adapters.masks import components


def isic_id(name: str) -> str:
    """'ISIC_0000017_downsampled' -> 'ISIC_0000017' (the id every ISIC challenge uses for the same image)."""
    return re.sub(r"_downsampled$", "", name.strip())


def excluded_ids(ctx: Context) -> set[str]:
    """ISIC ids listed in adapter_args.exclude_id_files (one per line). A listed file that is missing is an error."""
    out: set[str] = set()
    for f in ctx.args.get("exclude_id_files") or []:
        p = Path(f) if Path(f).is_absolute() else ctx.raw / f
        if not p.exists():
            raise AdapterError(f"{ctx.entry['id']}: exclude_id_files entry {p} does not exist")
        out |= {isic_id(t) for t in p.read_text().split() if t.strip()}
    return out


def rle_string(counts: list[int]) -> str:
    """Run lengths -> COCO compressed RLE string (port of pycocotools rleToString; masks.decode_rle_counts inverts it)."""
    out = []
    for i, c in enumerate(counts):
        x = int(c) - (int(counts[i - 2]) if i > 2 else 0)
        more = True
        while more:
            ch = x & 0x1F
            x >>= 5
            more = (x != -1) if (ch & 0x10) else (x != 0)
            if more:
                ch |= 0x20
            out.append(chr(ch + 48))
    return "".join(out)


def compressed_rle(mask: np.ndarray) -> dict:
    """HxW bool -> {"size": [h, w], "counts": <compressed string>} (column-major, as COCO)."""
    r = rle_encode(mask)
    return {"size": r["size"], "counts": rle_string(r["counts"])}


def _binary(path: Path, size: tuple[int, int], thr: int) -> np.ndarray | None:
    """Mask file -> HxW bool of pixels >= thr, or None if it does not match the image size."""
    m = np.asarray(Image.open(path).convert("L")) >= thr
    return m if (m.shape[1], m.shape[0]) == tuple(size) else None


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    thr = int(a.get("mask_threshold", 128))
    min_area = int(a.get("box_min_area", 16))
    lesion_label = a.get("lesion_label", "lesion")
    attributes = list(a["attributes"])
    lesion_dirs, attr_dirs = a.get("lesion_masks") or {}, a.get("attribute_masks") or {}
    lesion_of = {str(i): str(les) for les, ids in (a.get("lesion_groups") or {}).items() for i in ids}
    exclude = excluded_ids(ctx)
    for img in ctx.glob(a["images"]):
        rel = img.relative_to(ctx.raw).as_posix()
        split = ctx.official_split(rel)
        if not ctx.usable(split):                      # decided from the folder before any file is opened
            continue
        if isic_id(img.stem) in exclude:
            ctx.stats["skip:excluded_id"] += 1
            continue
        folder = img.parent.name
        if folder not in lesion_dirs or folder not in attr_dirs:
            ctx.stats["skip:no_mask_folder"] += 1
            continue
        size = image_size(img)
        own = ctx.group(rel)
        group = lesion_of.get(isic_id(img.stem), own)
        if group != own:
            ctx.stats["group:lesion_id"] += 1
        side = holdout_split(ctx, group)

        lpath = ctx.raw / lesion_dirs[folder] / a.get("lesion_mask_name", "{stem}_segmentation.png").format(stem=img.stem)
        lesion = _binary(lpath, size, thr) if lpath.exists() else None
        comps = components(lesion.astype(np.uint8), 1, min_area)[:1] if lesion is not None else []
        if not lpath.exists():
            ctx.stats["lesion:no_mask"] += 1
        elif lesion is None:
            ctx.stats["lesion:mask_size_mismatch"] += 1
        elif not comps:
            ctx.stats["lesion:empty_mask"] += 1
        else:
            rec = ctx.record(img, rel, split, group_override=group, labels=[lesion_label],
                             boxes=[[float(v) for v in comps[0]]], box_labels=[lesion_label], count=1, size=list(size))
            rec["split"] = side
            yield rec

        segments, complete = [], True
        for token in attributes:
            mpath = ctx.raw / attr_dirs[folder] / a.get("attribute_mask_name", "{stem}_attribute_{feature}.png").format(
                stem=img.stem, feature=token)
            m = _binary(mpath, size, thr) if mpath.exists() else None
            if m is None:
                ctx.stats["attributes:mask_missing_or_size_mismatch"] += 1
                complete = False
                break
            label = ctx.map_value(token)
            if label is not None and m.any():
                segments.append({"label": label, "segmentation": compressed_rle(m)})
        if not complete:
            continue
        if not segments:
            ctx.stats["attributes:none_present"] += 1
            continue
        labels = sorted({s["label"] for s in segments})
        rec = ctx.record(img, rel, split, group_override=group, labels=labels, mask_labels=labels, segments=segments,
                         size=list(size))
        rec["split"] = side
        yield rec
