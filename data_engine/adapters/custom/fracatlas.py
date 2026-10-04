"""FracAtlas adapter (registry entry fracatlas, download_group fracatlas).

Layout (figshare v7, verified 2026-10-04) under <raw>/FracAtlas: images/{Fractured,Non_fractured}/IMG#######.jpg
(719 + 3,366 files, 4,083 distinct names); dataset.csv (one row per image: region columns, 'fractured' 0/1,
'fracture_count'); Annotations/COCO JSON/COCO_fracture_masks.json (one file for all 719 fractured images, single
category 'fractured', polygon masks; the YOLO / PASCAL VOC / VGG folders are conversions of it); and the authors'
split lists Utilities/Fracture Split/{train,valid,test}.csv (column image_id; 574 / 82 / 63 fractured images).

Splits: an image name on a split list takes that split whichever folder the file sits in (v7 keeps two test-list
images in BOTH folders; the stale Non_fractured copies are skipped with them). Non-fractured images are on no list
and have no official split (`split_default`, train; the MSV holdout is the per-image hash slice); a Fractured
image on no list is undeterminable and skipped. The split is decided from the lists before any file of an item is
opened. The combined COCO JSON is parsed once, and only annotations of usable images are used.

Labels: the leaf folder (verbatim 'Fractured' / 'Non_fractured'), cross-checked against dataset.csv 'fractured'.
Fractured images also carry one box per COCO annotation (bbox = polygon extent) and the polygons as segments.

Frame: the COCO annotations were drawn on the EXIF-oriented view (IMG0002628 has orientation 8 and COCO
width/height equal to the transposed size; IMG0002588, orientation 3, only lines up with its fracture after the
rotation), while the pipeline reads raw pixels. Every used image whose EXIF orientation is not identity is
therefore written once, transposed, to <raw>/_derived/exif/<stem>.png (lossless) and used in place of the JPG.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Iterator

from PIL import Image, ImageOps

from data_engine.adapters.core import Context, clip_box

FOLDERS = ("Fractured", "Non_fractured")
FRACTURED_VALUE = {"Fractured": "1", "Non_fractured": "0"}     # dataset.csv 'fractured' per folder
EXIF_ORIENTATION = 0x0112


def _split_of(root: Path, lists: dict) -> dict[str, str]:
    """image_id -> official split from the authors' lists; a name on two lists resolves to test (never guessed)."""
    out: dict[str, str] = {}
    for split, rel in lists.items():
        with open(root / rel, newline="", encoding="utf-8-sig") as fh:
            for row in csv.DictReader(fh):
                name = (row.get("image_id") or "").strip()
                if name:
                    out[name] = split if out.get(name, split) == split else (
                        "test" if "test" in (out[name], split) else "unknown")
    return out


def _coco_index(path: Path) -> tuple[dict[int, str], dict[str, tuple[dict, list[dict]]]]:
    data = json.loads(path.read_text())
    cats = {c["id"]: c["name"] for c in data["categories"]}
    by_id: dict[int, list[dict]] = {}
    for an in data.get("annotations", []):
        by_id.setdefault(an["image_id"], []).append(an)
    return cats, {im["file_name"]: (im, by_id.get(im["id"], [])) for im in data["images"]}


def _oriented(ctx: Context, path: Path) -> tuple[Path, tuple[int, int]]:
    """The image to use (the JPG, or its EXIF-transposed PNG under <raw>/_derived/exif/) and its size."""
    with Image.open(path) as im:
        orientation = im.getexif().get(EXIF_ORIENTATION, 1)
        if orientation not in range(2, 9):
            return path, im.size
        out = ctx.raw / "_derived" / "exif" / f"{path.stem}.png"
        if not out.exists():
            out.parent.mkdir(parents=True, exist_ok=True)
            tmp = out.with_name(out.stem + ".tmp.png")
            ImageOps.exif_transpose(im).save(tmp, format="PNG")
            tmp.replace(out)
    ctx.stats["exif_transposed"] += 1
    with Image.open(out) as t:
        return out, t.size


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    root = ctx.raw / a.get("root", "FracAtlas")
    split_of = _split_of(root, a["split_lists"])
    with open(root / a["metadata_csv"], newline="", encoding="utf-8-sig") as fh:
        fractured = {row["image_id"].strip(): str(row.get("fractured", "")).strip() for row in csv.DictReader(fh)}
    coco = None
    for folder in FOLDERS:
        for path in sorted((root / "images" / folder).glob("*.jpg")):
            name = path.name
            split = split_of.get(name) or (a.get("split_default", "train") if folder == "Non_fractured" else "unknown")
            if not ctx.usable(split):
                continue
            if fractured.get(name) != FRACTURED_VALUE[folder]:
                ctx.stats["skip:label_conflict"] += 1
                continue
            image, (w, h) = _oriented(ctx, path)
            fields = {"labels": [ctx.map_value(folder)], "size": [w, h]}
            if folder == "Fractured":
                if coco is None:
                    coco = _coco_index(root / a["coco_json"])
                cats, index = coco
                if name not in index:
                    ctx.stats["skip:no_coco_entry"] += 1
                    continue
                im, anns = index[name]
                if (int(im["width"]), int(im["height"])) != (w, h):
                    ctx.stats["skip:coco_size_mismatch"] += 1
                    continue
                boxes, box_labels, segments = [], [], []
                for an in anns:
                    lab = ctx.map_value(cats[an["category_id"]])
                    if lab is None or an.get("iscrowd"):
                        continue
                    boxes.append(clip_box(an["bbox"], w, h))
                    box_labels.append(lab)
                    segments.append({"label": lab, "segmentation": an["segmentation"]})
                if not boxes:
                    ctx.stats["skip:fractured_without_annotation"] += 1
                    continue
                fields.update(boxes=boxes, box_labels=box_labels, segments=segments, count=len(boxes))
            yield ctx.record(image, path.relative_to(ctx.raw).as_posix(), split, **fields)
