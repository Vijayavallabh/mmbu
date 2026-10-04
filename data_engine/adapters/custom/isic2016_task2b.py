"""ISIC 2016 Part 2B adapter (registry entry isic2016_task2b, download_group isic2016_task2b).

Layout (verified 2026-10-04): ISBI2016_ISIC_Part2B_Training_Data/ISIC_<7 digits>.jpg holds 807 RGB JPEGs.
ISBI2016_ISIC_Part2B_Training_GroundTruth/ holds ISIC_<id>_globules.png and ISIC_<id>_streaks.png for every image:
1,614 8-bit masks with values {0, 255}, each the size of its image. Only the official training split was
downloaded. The image glob would also match a Part2B Test_Data folder, which split_map sends to 'test', so its files
would be skipped unread.

Labels: the mask file-name token (adapter_args.features, mapped through label_values when given). A mask with no
pixel >= mask_threshold means the feature is absent. Images with neither feature (454 of 807) are skipped. An image
is skipped whole if any of its feature masks is missing or does not match the image size, so a record's label set
is always the true one.

Masks: globules and streaks overlap in 14 images, which one integer label map cannot hold. Each present feature
therefore becomes a segment {"label", "segmentation": uncompressed column-major COCO RLE} (decoded by
masks.rle_to_mask), and mask_labels is the image's true feature set. No boxes: the masks are superpixel-coarse.

Groups and holdout: the group is the ISIC image id. ISIC ids recur across the ISIC registry entries (these 807 are
a subset of the isic2016_task1_3 training images). When holdout_namespace is set, the train/holdout slice is
therefore core's hash of '<holdout_namespace>::<ISIC id>' instead of '<entry id>::<ISIC id>'. Every ISIC entry with
the same namespace and holdout_frac then puts each image on the same side.
"""
from __future__ import annotations

from typing import Iterator

import numpy as np
from PIL import Image

from data_engine.adapters.core import Context, image_size


def holdout_split(ctx: Context, group: str) -> str:
    """'train' | 'holdout' from core's group hash, keyed by holdout_namespace (shared across entries) if set."""
    ns = ctx.args.get("holdout_namespace")
    return Context({"id": ns}, ctx.raw, ctx.work, ctx.args).assign(group) if ns else ctx.assign(group)


def rle_encode(mask: np.ndarray) -> dict:
    """HxW bool -> uncompressed COCO RLE: column-major run lengths, starting with a (possibly empty) background run."""
    flat = np.asarray(mask, dtype=bool).ravel(order="F")
    change = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    runs = np.diff(np.concatenate(([0], change, [flat.size]))).tolist()
    return {"size": [int(mask.shape[0]), int(mask.shape[1])], "counts": ([0] if flat[0] else []) + runs}


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    mroot = ctx.raw / a["masks_root"]
    template = a.get("mask_name", "{stem}_{feature}.png")
    thr = int(a.get("mask_threshold", 128))
    for img in ctx.glob(a["images"]):
        rel = img.relative_to(ctx.raw).as_posix()
        split = ctx.official_split(rel)
        if not ctx.usable(split):                      # decided from the folder before any file is opened
            continue
        w, h = image_size(img)
        segments, complete = [], True
        for token in a["features"]:
            mpath = mroot / template.format(stem=img.stem, feature=token)
            if not mpath.exists():
                ctx.stats[f"skip:no_mask:{token}"] += 1
                complete = False
                break
            m = np.asarray(Image.open(mpath).convert("L")) >= thr
            if m.shape != (h, w):
                ctx.stats["skip:mask_size_mismatch"] += 1
                complete = False
                break
            label = ctx.map_value(token)
            if label is not None and m.any():
                segments.append({"label": label, "segmentation": rle_encode(m)})
        if not complete:
            continue
        if not segments:
            ctx.stats["skip:no_feature"] += 1
            continue
        labels = sorted({s["label"] for s in segments})
        rec = ctx.record(img, rel, split, labels=labels, mask_labels=labels, segments=segments, size=[w, h])
        rec["split"] = holdout_split(ctx, rec["group"])
        yield rec
