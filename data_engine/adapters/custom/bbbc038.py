"""BBBC038v1 / 2018 Data Science Bowl stage1_train adapter (entries bbbc038_brightfield and bbbc038_fluorescence,
download_group bbbc038; adapter_args.part picks the half).

Layout (verified 2026-10-04): stage1_train.zip was extracted straight into the raw root, so each training image is
<raw>/<ImageId>/images/<ImageId>.png (RGBA, alpha always 255) with one binary PNG per nucleus in <raw>/<ImageId>/masks/
(mode L, values 0/255, same size as the image, no overlaps, >= 21 px each; 670 ImageIds, 29,461 masks). The extracted
metadata.xlsx parts (xl/, docProps/, _rels/) and _downloads/stage1_train_labels.csv (the same masks as RLE) sit in the
root too. Split: only stage1_train is downloaded (both test stages are official test data), and an ImageId counts as
official 'train' only when it is listed in stage1_train_labels.csv (anything else is skipped unread); the internal
holdout is the per-ImageId group hash (split.group_key image).

Partition (no per-image modality field exists): an image is fluorescence when it is single-channel (R == G == B at
every pixel) and its median gray level is below mid-range (128); otherwise brightfield (stained colour, or a bright
background). On the 670 images this matches metadata.xlsx Suppl. Table S1 exactly: brightfield 124 = Purple 104 +
PinkAndPurple 4 (all 108 colour 320x256 crops; three dense purple crops have medians 104-122, so a median-only rule
would misfile them) + TissueBW 16 (grayscale 1024x1024, medians 226-231); fluorescence 546 = Default (medians <= 44,
including the 4 grayscale 320x256 p_15Stachler_bw crops). The assignment is frozen in <raw>/_derived/partition.json on
first use and shared by both entries, so they stay exact complements.

Per image: one box per instance mask (touching nuclei stay separate), count = number of instance masks, and a class
map (1 = nucleus) written once to <raw>/_derived/<ImageId>_nuclei.png (boxes cached in <ImageId>_boxes.json).
"""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image

from data_engine.adapters.core import AdapterError, Context

PARTS = ("brightfield", "fluorescence")
MID_GRAY = 128
RULE = ("fluorescence if the RGB-converted image is single-channel (R == G == B everywhere) and its median gray level "
        f"(PIL 'L') is < {MID_GRAY}; otherwise brightfield")


def _train_ids(path: Path) -> set[str]:
    """ImageIds of the official stage1_train set (first column of stage1_train_labels.csv)."""
    if not path.exists():
        raise AdapterError(f"official train list missing: {path}")
    with open(path, newline="") as f:
        return {row["ImageId"].strip() for row in csv.DictReader(f)}


def _classify(path: Path) -> dict:
    with Image.open(path) as im:
        rgb = np.asarray(im.convert("RGB"))
    single = bool((rgb[..., 0] == rgb[..., 1]).all() and (rgb[..., 1] == rgb[..., 2]).all())
    med = float(np.median(np.asarray(Image.fromarray(rgb).convert("L"))))
    return {"part": "fluorescence" if single and med < MID_GRAY else "brightfield", "single_channel": single,
            "median_gray": med}


def _partition(raw: Path, out: Path, ids: list[str]) -> dict[str, dict]:
    path = out / "partition.json"
    images = json.loads(path.read_text())["images"] if path.exists() else {}
    missing = [i for i in ids if i not in images]
    if missing:
        images.update({i: _classify(raw / i / "images" / f"{i}.png") for i in missing})
        tmp = out / f"partition.json.{os.getpid()}.tmp"
        tmp.write_text(json.dumps({"rule": RULE, "images": dict(sorted(images.items()))}, indent=0))
        tmp.replace(path)
    return images


def _instances(raw: Path, out: Path, image_id: str, size: tuple[int, int]) -> tuple[list[list[float]], Path]:
    """Boxes (one per instance mask, mask-file order) and the path of the class map, computed once."""
    mpath, bpath = out / f"{image_id}_nuclei.png", out / f"{image_id}_boxes.json"
    if mpath.exists() and bpath.exists():
        return json.loads(bpath.read_text()), mpath
    w, h = size
    classmap = np.zeros((h, w), np.uint8)
    boxes = []
    for f in sorted((raw / image_id / "masks").glob("*.png")):
        m = np.asarray(Image.open(f).convert("L")) > 0
        if m.shape != (h, w):
            raise AdapterError(f"mask size {m.shape[::-1]} != image size {size}: {f}")
        ys, xs = np.nonzero(m)
        if len(xs) == 0:
            continue
        boxes.append([float(xs.min()), float(ys.min()), float(xs.max() - xs.min() + 1), float(ys.max() - ys.min() + 1)])
        classmap[m] = 1
    Image.fromarray(classmap).save(mpath)
    bpath.write_text(json.dumps(boxes))
    return boxes, mpath


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    part = a.get("part")
    if part not in PARTS:
        raise AdapterError(f"adapter_args.part must be one of {PARTS}, got {part!r}")
    label = a.get("label", "nucleus")
    raw = ctx.raw
    out = raw / "_derived"
    out.mkdir(parents=True, exist_ok=True)
    train = _train_ids(raw / a.get("train_list", "_downloads/stage1_train_labels.csv"))
    usable = []
    for d in sorted(p for p in raw.iterdir() if p.is_dir() and (p / "images" / f"{p.name}.png").exists()):
        if ctx.usable("train" if d.name in train else "unknown"):     # decided from the official list, before any read
            usable.append(d.name)
    parts = _partition(raw, out, usable)
    for image_id in usable:
        if parts[image_id]["part"] != part:
            ctx.stats[f"other_part:{parts[image_id]['part']}"] += 1
            continue
        rel = f"{image_id}/images/{image_id}.png"
        with Image.open(raw / rel) as im:
            size = im.size
        boxes, mpath = _instances(raw, out, image_id, size)
        if not boxes:
            ctx.stats["skip:no_nuclei"] += 1
            continue
        yield ctx.record(raw / rel, rel, "train", labels=[label], boxes=boxes, box_labels=[label] * len(boxes),
                         mask=str(mpath), mask_values={"1": label}, mask_labels=[label], count=len(boxes),
                         size=[size[0], size[1]], group_override=image_id)
