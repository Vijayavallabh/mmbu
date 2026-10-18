"""Dresden Surgical Anatomy Dataset adapter (registry entry dsad, download_group dsad).

Layout (verified 2026-10-11): <raw>/<structure>/<surgery>/imageNN.png with maskNN.png for the 11 structure folders, and
<raw>/multilabel/<surgery>/imageNN.png with maskNN_<structure>.png for 7 structures (abdominal_wall, colon, liver,
pancreas, small_intestine, spleen, stomach; all 7 masks exist for every frame, an empty mask = structure absent).
anno_1/ anno_2/ anno_3/ (single annotators), merged/ (STAPLE before expert review), weak_labels.csv and the '.directory'
files are ignored. Every train/val frame is a 1280 x 1024 RGB PNG (the paper's 1920 x 1080 is the video size). Masks are
8-bit L {0, 255}; 22 multilabel masks are palette PNGs and 2 are RGB, 7 carry a few anti-aliased grey pixels (20 px in
all), so every mask is binarized at >= mask_threshold.

Split: the authors' surgery-level split (Kolbinger et al. 2023) is mapped by split_from (the 2-digit surgery folder)
and split_map. An item's split is decided from its path before any of its files is opened, and test surgeries are never
listed further. The group is the surgery (= patient), from group_from.

One record per unique frame of a surgery. Byte-identical copies are found among the usable files of one surgery by file
size, then confirmed by SHA-1. On the train/val surgeries, all 1,065 multilabel frames are byte-identical to the
stomach/ frames of the same name, 29 liver/ frames and 1 pancreas/ frame repeat multilabel frames, and 2 frames are
shared by two single-structure folders (abdominal_wall + colon, inferior_mesenteric_artery + small_intestine).
 - A frame with a multilabel copy is built from the 7 multilabel masks (labels = its true set among those 7). Its copies
   in single-structure folders are skipped when the multilabel mask of that structure is non-empty: their mask of the
   same structure is a separate annotation (stomach/ masks are identical in 1,064 of 1,065 frames, liver/ ones differ by
   2-37 % of the area). A copy whose structure the multilabel masks lack, or leave empty, adds its own mask.
 - Other identical copies merge their folders' masks into one record.
In single-structure folders only the folder's structure is annotated (other visible structures are unlabelled), so a
record's label set is complete only for multilabel frames; the registry tasks (grounded_mask, grounded_box) only ask
about the outlined structure, which this does not affect.

Masks: one label map per record at <raw>/_derived/masks/<relpath>.png, pixel value = 1-based index of the structure in
the registry label list (mask_values maps the values present). A structure counts as present with >= mask_min_px px.
Multilabel structures overlap at shared borders (278 of 1,065 frames, median 59 px); there the smaller structure keeps
the pixel. Boxes: 8-connected components of each structure's own binary mask with >= box_min_area px (smaller pieces
stay in the mask without a box).
"""
from __future__ import annotations

import hashlib
import os
import re
from collections import defaultdict
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image

from data_engine.adapters.core import AdapterError, Context, image_size
from data_engine.adapters.masks import components

IMAGE = re.compile(r"^image(?P<n>\d+)\.png$")


def _binary(path: Path, thr: int) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("L")) >= thr


def _save(arr: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.{os.getpid()}.tmp.png")
    Image.fromarray(arr).save(tmp)
    tmp.replace(path)


def _sha1(path: Path) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    natives = [lab["native"] for lab in ctx.entry["labels"]]
    code = {n: i + 1 for i, n in enumerate(natives)}
    folders = list(a["structure_folders"])
    ml_dir, ml_structs = a.get("multilabel_folder", "multilabel"), list(a.get("multilabel_structures") or [])
    thr, min_px, box_min = int(a.get("mask_threshold", 128)), int(a.get("mask_min_px", 16)), int(a.get("box_min_area", 400))
    for n in folders + ml_structs:
        if ctx.map_value(n) not in code:
            raise AdapterError(f"dsad: structure {n!r} is not a registry native")
    out = ctx.raw / "_derived" / "masks"

    # 1. usable frames per surgery (split decided from the directory name before any file is opened)
    by_surgery: dict[str, list[tuple[str, str]]] = defaultdict(list)       # surgery -> [(folder, relpath)]
    for folder in folders + [ml_dir]:
        fdir = ctx.raw / folder
        if not fdir.is_dir():
            raise AdapterError(f"dsad: missing folder {fdir}")
        for sdir in sorted(p for p in fdir.iterdir() if p.is_dir()):
            split = ctx.official_split(f"{folder}/{sdir.name}/x.png")
            if not ctx.usable(split):
                continue
            for img in sorted(sdir.iterdir()):
                if IMAGE.match(img.name):
                    by_surgery[sdir.name].append((folder, f"{folder}/{sdir.name}/{img.name}"))

    for surgery in sorted(by_surgery):
        items = by_surgery[surgery]
        # 2. byte-identical copies: same size, then same SHA-1
        by_size = defaultdict(list)
        for folder, rel in items:
            by_size[(ctx.raw / rel).stat().st_size].append((folder, rel))
        frames = []
        for group in by_size.values():
            if len(group) == 1:
                frames.append(group)
                continue
            by_hash = defaultdict(list)
            for folder, rel in group:
                by_hash[_sha1(ctx.raw / rel)].append((folder, rel))
            frames += list(by_hash.values())
        frames.sort(key=lambda g: min(r for _, r in g))

        for copies in frames:
            copies = sorted(copies, key=lambda t: (t[0] != ml_dir, t[1]))   # multilabel copy first
            folder0, rel0 = copies[0]
            split = ctx.official_split(rel0)
            img_path = ctx.raw / rel0
            w, h = image_size(img_path)
            masks: dict[str, np.ndarray] = {}
            if folder0 == ml_dir:
                stem = Path(rel0).stem.replace("image", "mask", 1)
                for s in ml_structs:
                    mp = img_path.with_name(f"{stem}_{s}.png")
                    if not mp.exists():
                        raise AdapterError(f"dsad: missing multilabel mask {mp}")
                    m = _binary(mp, thr)
                    if m.sum() >= min_px:
                        masks[ctx.map_value(s)] = m
                ctx.stats["frames:multilabel"] += 1
            for folder, rel in copies:
                if folder == ml_dir:
                    continue
                label = ctx.map_value(folder)
                if label in masks:
                    ctx.stats[f"skip:duplicate_copy:{folder}"] += 1
                    continue
                mp = (ctx.raw / rel).with_name(Path(rel).name.replace("image", "mask", 1))
                if not mp.exists():
                    ctx.stats["skip:no_mask"] += 1
                    continue
                m = _binary(mp, thr)
                if m.sum() < min_px:
                    ctx.stats["skip:empty_mask"] += 1
                    continue
                if folder0 == ml_dir:
                    ctx.stats[f"multilabel_frame_filled_from:{folder}"] += 1
                masks[label] = m
            if len(copies) > 1 and folder0 != ml_dir:
                ctx.stats["frames:merged_identical_copies"] += 1
            if not masks:
                ctx.stats["skip:no_structure"] += 1
                continue
            if any(m.shape != (h, w) for m in masks.values()):
                ctx.stats["skip:mask_size_mismatch"] += 1
                continue
            lm = np.zeros((h, w), np.uint8)
            for label in sorted(masks, key=lambda k: -int(masks[k].sum())):     # smaller structures painted last
                lm[masks[label]] = code[label]
            for label in [k for k in masks if not (lm == code[k]).any()]:      # wholly covered by smaller ones
                ctx.stats["structure_covered_by_others"] += 1
                del masks[label]
            boxes, box_labels = [], []
            for label in sorted(masks, key=lambda k: code[k]):
                for b in components(masks[label].astype(np.uint8), 1, box_min):
                    boxes.append([float(v) for v in b])
                    box_labels.append(label)
            mpath = out / (rel0 + ".png")
            if not mpath.exists():
                _save(lm, mpath)
            present = sorted(masks, key=lambda k: code[k])
            ctx.stats[f"structures_per_record:{len(present)}"] += 1
            yield ctx.record(img_path, rel0, split, labels=present, mask=str(mpath),
                             mask_values={str(code[k]): k for k in present}, mask_labels=present,
                             boxes=boxes, box_labels=box_labels, count=len(boxes), size=[w, h])
