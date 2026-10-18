"""Endoscapes2023 adapter (download_group endoscapes): one module for the five registry entries, selected by
adapter_args.mode.

Layout (CAMMA S3 endoscapes.zip, verified 2026-10-11): <raw>/endoscapes/{train,val,test}/<vid>_<frame>.jpg (all 1 fps
frames of the dissection phase, 854 x 480 RGB) with annotation_coco.json (Endoscapes-BBox201 detection keyframes),
annotation_ds_coco.json (Endoscapes-CVS201 keyframes) and annotation_coco_vid.json; semseg/<vid>_<frame>.png
(Endoscapes-Seg50 semantic masks for all three splits); train_vids.txt / val_vids.txt / test_vids.txt list the video ids
of each official split as floats ('1.000000000000000000e+00'): 1-120 train, 121-161 val, 162-201 test.

Splits: an item's official split is the split of the video id that starts its file name (video_lists). Only the train/
and val/ folders are read; each item's video must belong to its folder's split, and ctx.usable() is called before
any of its files is opened. semseg/ also holds test-video masks, but it is only looked up by the name of a train/val
item. test/, test_seg/, all/, insseg/, 12_5/ and 25/ are never read. exclude_videos (Cholec80 test-subset videos, see the
registry) are skipped (skip:excluded_video). Group = video id (group_from regex on the relpath; one video = one patient).

mode 'boxes' (endoscapes_anatomy, endoscapes_tool): one record per BBox201 keyframe of <folder>/annotation_coco.json.
Boxes are the COCO boxes whose category name label_values maps to a native (null drops the category). Each anatomy
class has at most one box per frame (one per structure; tools up to 3), 0 degenerate boxes. Seg50 frames (343 train /
76 val) also get mask = semseg/<stem>.png. Those PNGs are single-channel 'L' label maps (the README says 3 identical
channels), 0 background, 1-6 as in seg_label_map.txt. The COCO RLE instances lie on pixels of their own class in
semseg (100% on 507 checked instances), and every frame's mask classes equal its box classes. 120 masks also hold value
255 (up to 12,544 px) and one (153_32700) holds value 7 (24,522 px). No COCO instance covers those pixels, so they are
unlabelled and stay unmapped (mask_values lists only the entry's classes). Frames with no box and no mask pixel of the
entry's classes are skipped (skip:no_annotations).
Anatomy boxes span all pixels of their class (1,212 of 1,212 checked against semseg), so a structure cut by a tool stays
one box. Tool instances are connected mask components (all 668 Seg50 tool instances are one component), so an instrument
cut by tissue or by another tool yields extra small boxes (hook tips, grasper jaws, shaft pieces; checked visually). For
labels in fragment_labels, a box whose instance mask area is below fragment_max_area (2500 px) and that lies within
fragment_max_gap (15 px) of a larger box of the same label is folded into it (union box), smallest first
(merge_fragments; 83 boxes in 83 frames, 2026-10-11). Two instruments that touch still form one component and one box,
and a few frames miss an instrument entirely (e.g. train 64_41700, whose only tool box is a 14 px speck beside two
unboxed instruments), so tool counts stay approximate.

mode 'cvs' (endoscapes_cvs_*): one record per CVS keyframe of <folder>/annotation_ds_coco.json (is_ds_keyframe true).
ds[criterion_index] is the mean of 3 binary votes, and the consensus is the majority: votes = round(3 * ds) >= 2 ->
label_values['1'], else label_values['0']. The vote count is kept as record field cvs_votes (0-3); unanimous_only keeps
only frames with 0 or 3 votes. The json's width/height are swapped for non-detection keyframes; all frames are 854 x 480.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image

from data_engine.adapters.core import AdapterError, Context, clip_box, image_size

SINGLE_CHANNEL = ("1", "L", "P", "I", "I;16", "I;16B", "I;16L")


def video_splits(root: Path, lists: dict[str, str]) -> dict[int, str]:
    out: dict[int, str] = {}
    for split, name in lists.items():
        for tok in (root / name).read_text().split():
            vid = int(round(float(tok)))
            if out.get(vid, split) != split:
                raise AdapterError(f"video {vid} is listed in two official splits")
            out[vid] = split
    return out


def _video_id(file_name: str) -> int:
    return int(Path(file_name).name.split("_", 1)[0])


def _gap(a: list[float], b: list[float]) -> float:
    """Chebyshev gap in px between two [x, y, w, h] boxes (0 when they touch or overlap)."""
    dx = max(0.0, max(a[0], b[0]) - min(a[0] + a[2], b[0] + b[2]))
    dy = max(0.0, max(a[1], b[1]) - min(a[1] + a[3], b[1] + b[3]))
    return max(dx, dy)


def merge_fragments(boxes: list[list[float]], areas: list[float], max_area: float, max_gap: float) -> tuple[list[list[float]], int]:
    """Fold each small box (mask area < max_area) into the nearest larger box within max_gap px, smallest first.
    Returns (boxes, number merged). Ties in area are broken by index, so the folding cannot cycle."""
    boxes = [list(b) for b in boxes]
    areas = list(areas)
    alive = set(range(len(boxes)))
    merged = 0
    for i in sorted(range(len(boxes)), key=lambda k: (areas[k], k)):
        if areas[i] >= max_area or i not in alive:
            continue
        cands = [j for j in alive if (areas[j], j) > (areas[i], i) and _gap(boxes[i], boxes[j]) <= max_gap]
        if not cands:
            continue
        j = min(cands, key=lambda k: (_gap(boxes[i], boxes[k]), -areas[k], k))
        x0, y0 = min(boxes[i][0], boxes[j][0]), min(boxes[i][1], boxes[j][1])
        x1 = max(boxes[i][0] + boxes[i][2], boxes[j][0] + boxes[j][2])
        y1 = max(boxes[i][1] + boxes[i][3], boxes[j][1] + boxes[j][3])
        boxes[j], areas[j] = [x0, y0, x1 - x0, y1 - y0], areas[j] + areas[i]
        alive.discard(i)
        merged += 1
    return [boxes[k] for k in sorted(alive)], merged


def _box_fields(ctx: Context, root: Path, folder: str, im: dict, anns: list[dict], cats: dict[int, str],
                mask_vals: dict[int, str]) -> dict | None:
    a = ctx.args
    path = root / folder / im["file_name"]
    w, h = image_size(path)
    by_label: dict[str, tuple[list, list]] = {}
    for an in anns:
        lab = ctx.map_value(cats[an["category_id"]])
        if lab is None:
            continue
        if an.get("iscrowd"):
            ctx.stats["skip:crowd_annotation"] += 1
            continue
        bl, al = by_label.setdefault(lab, ([], []))
        bl.append(clip_box(an["bbox"], w, h))
        al.append(float(an.get("area") or an["bbox"][2] * an["bbox"][3]))
    boxes, box_labels = [], []
    for lab in sorted(by_label):
        bl, al = by_label[lab]
        if lab in set(a.get("fragment_labels") or []):
            bl, n = merge_fragments(bl, al, float(a.get("fragment_max_area", 2500)), float(a.get("fragment_max_gap", 15)))
            if n:
                ctx.stats["merged_fragment_boxes"] += n
                ctx.stats["frames_with_merged_fragments"] += 1
        boxes += bl
        box_labels += [lab] * len(bl)
    fields = {"boxes": boxes, "box_labels": box_labels, "count": len(boxes), "size": [w, h]}
    mpath = root / ctx.args.get("masks_dir", "semseg") / (Path(im["file_name"]).stem + ".png")
    mask_labels: list[str] = []
    if mask_vals and mpath.exists():
        with Image.open(mpath) as m:
            if m.mode not in SINGLE_CHANNEL:
                raise AdapterError(f"{mpath}: expected a single-channel label map, got mode {m.mode}")
            lm = np.asarray(m)
        if lm.shape != (h, w):
            ctx.stats["skip_mask:size_mismatch"] += 1
        else:
            present = [int(v) for v in np.unique(lm) if int(v) in mask_vals]
            mask_labels = sorted({mask_vals[v] for v in present})
            if mask_labels:
                fields.update(mask=str(mpath), mask_values={str(v): mask_vals[v] for v in present}, mask_labels=mask_labels)
                ctx.stats["frames_with_mask"] += 1
                if set(mask_labels) != set(box_labels):
                    ctx.stats["mask_box_class_mismatch"] += 1
    if not boxes and not mask_labels:
        return None
    fields["labels"] = sorted(set(box_labels) | set(mask_labels))
    return fields


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    mode = a["mode"]
    root = ctx.raw / a.get("root", "endoscapes")
    vid_split = video_splits(root, a.get("video_lists") or {"train": "train_vids.txt", "val": "val_vids.txt",
                                                            "test": "test_vids.txt"})
    exclude = {int(v) for v in a.get("exclude_videos") or []}
    folders = a.get("folders") or {"train": "train", "val": "val"}
    mask_vals = ctx.mask_value_map()
    if mode == "cvs" and a.get("criterion_index") not in (0, 1, 2):
        raise AdapterError("mode cvs needs criterion_index 0 (C1), 1 (C2) or 2 (C3)")
    ci = int(a.get("criterion_index", 0))
    for folder, folder_split in folders.items():
        if folder_split == "test":
            raise AdapterError("official test folders are never read")
        ann_name = "annotation_coco.json" if mode == "boxes" else "annotation_ds_coco.json"
        data = json.loads((root / folder / ann_name).read_text())
        cats = {c["id"]: c["name"] for c in data["categories"]}
        by_img: dict[int, list[dict]] = {}
        for an in data.get("annotations", []):
            by_img.setdefault(an["image_id"], []).append(an)
        for im in sorted(data["images"], key=lambda m: (_video_id(m["file_name"]), m["file_name"])):
            vid = _video_id(im["file_name"])
            split = vid_split.get(vid, "unknown")
            if split != folder_split:
                ctx.stats["skip:video_not_in_folder_split"] += 1
                continue
            if not ctx.usable(split):
                continue
            if vid in exclude:
                ctx.stats["skip:excluded_video"] += 1
                continue
            rel = f"{a.get('root', 'endoscapes')}/{folder}/{im['file_name']}"
            if mode == "boxes":
                fields = _box_fields(ctx, root, folder, im, by_img.get(im["id"], []), cats, mask_vals)
                if fields is None:
                    ctx.stats["skip:no_annotations"] += 1
                    continue
            elif mode == "cvs":
                if not im.get("is_ds_keyframe"):
                    ctx.stats["skip:not_cvs_keyframe"] += 1
                    continue
                votes = int(round(3 * float(im["ds"][ci])))
                if a.get("unanimous_only") and votes not in (0, 3):
                    ctx.stats["skip:split_vote"] += 1
                    continue
                label = ctx.map_value("1" if votes >= 2 else "0")
                if label is None:
                    continue
                fields = {"labels": [label], "cvs_votes": votes}
            else:
                raise AdapterError(f"unknown mode {mode!r}")
            yield ctx.record(root / folder / im["file_name"], rel, split, **fields)
