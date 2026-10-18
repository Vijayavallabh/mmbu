"""LIVECell adapter (registry entries livecell_cell_line, livecell_human_cells and livecell_mouse_cells; download_group
livecell). adapter_args.task picks the label space: 'cell_line' (image-level cell-line identity) or 'instances' (the
single COCO category 'cell': boxes, class map, count); adapter_args.cell_types restricts the file-name prefixes.

Layout (verified 2026-10-11): images/livecell_train_val_images/<CellType>_Phase_<Well>_<Location>_<Timestamp>_<Crop>.tif
holds 3,727 flat 8-bit grayscale 704 x 520 TIFFs (A172 456, BT474 504, BV2 456, Huh7 400, MCF7 551, SHSY5Y 528, SkBr3 528,
SKOV3 304; 22 wells). The official LIVECell-wide COCO files sit in _downloads/: livecell_coco_train.json (3,253 image
entries, 1,018,576 annotations) and livecell_coco_val.json (570 entries, 181,610 annotations); one category (1 'cell'),
polygon segmentations only, no crowd annotations, every train/val file listed and every listed file present.
The downloader also extracted images/livecell_test_images/ (the official test wells), although the registry says not to.
This adapter never lists or opens that folder: items come only from the train/val COCO membership and are looked up in
images_root.

Duplicates: 96 Huh7/SKOV3 files are listed twice with DIFFERENT annotation sets (65 twice in train, 1 twice in val, 30 in
both train and val; e.g. 68 vs 83 cells for one file). The cell-line label does not depend on the annotations, so
task 'cell_line' keeps one record per file; task 'instances' skips these files (their boxes, masks and counts are
ambiguous). A file listed in the train file is official 'train', otherwise 'val' (both splits are used).

Group = well_id '<CellType>_<Well>' parsed from the file name (split.group_key; adapter_args.group_from 'well_id', a value
only this module understands, because core's single-group regex cannot drop the '_Phase' token in between).

Task 'instances': one box per 'cell' annotation (COCO bbox clipped to the image; boxes under 1 px dropped), count = number
of boxes, and a class map (1 = cell) rasterised from all polygons of the file. The COCO files are parsed once: membership,
boxes and class maps are cached in <raw>/_derived/ (index.json, masks_v<INDEX_VERSION>/<stem>.png; bump INDEX_VERSION
when the rasterisation or box rules change) and shared by the three entries.
"""
from __future__ import annotations

import json
import os
import re
from collections import defaultdict
from pathlib import Path
from typing import Iterator

from PIL import Image, ImageDraw

from data_engine.adapters.core import AdapterError, Context, clip_box

NAME_RE = re.compile(r"^(?P<ct>[A-Za-z0-9]+)_Phase_(?P<well>[A-Z]\d+)_(?P<loc>\d+)_(?P<ts>\d+d\d+h\d+m)_(?P<crop>\d+)\.tif$")
OFFICIAL = ("train", "val")
INDEX_VERSION = 1
TASKS = ("cell_line", "instances")


def well_id(name: str) -> str:
    m = NAME_RE.match(name)
    if not m:
        raise AdapterError(f"unexpected LIVECell file name {name!r}")
    return f"{m['ct']}_{m['well']}"


def _atomic_write(path: Path, data: bytes) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def _signature(anns: list[dict]) -> list:
    return sorted(tuple(round(float(v), 2) for v in an["bbox"]) for an in anns)


def _class_map(anns: list[dict], width: int, height: int) -> Image.Image:
    im = Image.new("L", (width, height), 0)
    d = ImageDraw.Draw(im)
    for an in anns:
        for poly in an["segmentation"]:
            if len(poly) >= 6:
                d.polygon([(poly[i], poly[i + 1]) for i in range(0, len(poly) - 1, 2)], fill=1, outline=1)
    return im


def _index(ctx: Context) -> dict:
    """Parse the official train/val COCO files once; cache membership, boxes and class maps in <raw>/_derived/."""
    ann_cfg = {s: ctx.args["annotations"][s] for s in OFFICIAL if s in ctx.args["annotations"]}
    if set(ctx.args["annotations"]) - set(OFFICIAL):
        raise AdapterError("livecell adapter_args.annotations may only name the official train and val files")
    out = ctx.raw / "_derived"
    path = out / "index.json"
    if path.exists():
        idx = json.loads(path.read_text())
        if idx.get("version") == INDEX_VERSION and idx.get("annotations") == ann_cfg:
            return idx
    (out / f"masks_v{INDEX_VERSION}").mkdir(parents=True, exist_ok=True)
    listings: dict[str, list] = defaultdict(list)       # file name -> [(split, width, height, annotations), ...]
    for split, rel in ann_cfg.items():
        data = json.loads((ctx.raw / rel).read_text())
        cats = {c["id"]: c["name"] for c in data["categories"]}
        if sorted(cats.values()) != ["cell"]:
            raise AdapterError(f"unexpected categories in {rel}: {cats}")
        by_img = defaultdict(list)
        for an in data["annotations"]:
            if not an.get("iscrowd"):
                by_img[an["image_id"]].append({"bbox": an["bbox"], "segmentation": an["segmentation"]})
        for im in data["images"]:
            listings[im["file_name"]].append((split, int(im["width"]), int(im["height"]), by_img.get(im["id"], [])))
        del data, by_img
    files = {}
    for name in sorted(listings):
        well_id(name)                                    # validates the name pattern
        ls = listings[name]
        splits = [s for s in OFFICIAL if any(x[0] == s for x in ls)]
        sigs = [_signature(x[3]) for x in ls]
        conflict = any(sg != sigs[0] for sg in sigs[1:])
        info = {"splits": splits, "listings": len(ls), "conflict": conflict, "width": ls[0][1], "height": ls[0][2],
                "boxes": None, "mask": None}
        if not conflict:
            _, w, h, anns = ls[0]
            boxes = [clip_box(an["bbox"], w, h) for an in anns]
            info["boxes"] = [[round(v, 2) for v in b] for b in boxes if b[2] >= 1 and b[3] >= 1]
            info["dropped_boxes"] = len(boxes) - len(info["boxes"])
            mrel = f"masks_v{INDEX_VERSION}/{Path(name).stem}.png"
            mpath = out / mrel
            if not mpath.exists():
                tmp = mpath.with_name(f".{mpath.stem}.{os.getpid()}.tmp.png")
                _class_map(anns, w, h).save(tmp)
                tmp.replace(mpath)
            info["mask"] = mrel
        files[name] = info
    idx = {"version": INDEX_VERSION, "annotations": ann_cfg, "files": files}
    _atomic_write(path, json.dumps(idx).encode())
    return idx


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    task = a.get("task")
    if task not in TASKS:
        raise AdapterError(f"livecell adapter_args.task must be one of {TASKS}, got {task!r}")
    if a.get("group_from") != "well_id":
        raise AdapterError("livecell adapter_args.group_from must be 'well_id' ('<CellType>_<Well>' from the file name)")
    cell_types = set(a["cell_types"])
    prefix = a.get("images_root", "images/livecell_train_val_images")
    root = ctx.raw / prefix
    label = a.get("label", "cell")
    idx = _index(ctx)
    for name, info in idx["files"].items():
        ct = NAME_RE.match(name)["ct"]
        if ct not in cell_types:
            ctx.stats["other_cell_type"] += 1
            continue
        split = "train" if "train" in info["splits"] else "val"      # decided from the official lists, before any read
        if not ctx.usable(split):
            continue
        path = root / name
        if not path.exists():
            ctx.stats["skip:missing_image"] += 1
            continue
        if len(info["splits"]) > 1:
            ctx.stats["listed_in_train_and_val"] += 1
        rel = f"{prefix}/{name}"
        size = [info["width"], info["height"]]
        if task == "cell_line":
            native = ctx.map_value(ct)
            if native is None:
                continue
            yield ctx.record(path, rel, split, labels=[native], size=size, group_override=well_id(name))
            continue
        if info["conflict"]:
            ctx.stats["skip:conflicting_duplicate_annotations"] += 1
            continue
        boxes = info["boxes"]
        if info.get("dropped_boxes"):
            ctx.stats["dropped_degenerate_boxes"] += info["dropped_boxes"]
        if not boxes:
            ctx.stats["skip:no_cells"] += 1
            continue
        yield ctx.record(path, rel, split, labels=[label], boxes=boxes, box_labels=[label] * len(boxes),
                         mask=str(ctx.raw / "_derived" / info["mask"]), mask_values={"1": label}, mask_labels=[label],
                         count=len(boxes), size=size, group_override=well_id(name))
