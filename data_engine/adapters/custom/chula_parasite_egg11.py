"""Chula-ParasiteEgg-11 adapter (registry chula_parasite_egg11; download_group chula_parasite_egg11).

Release: the training zip Chula-ParasiteEgg-11.zip of the ICIP 2022 parasitic egg challenge (authors' Hugging Face repo
pui-nantheera/Parasitic_Egg_Detection_and_Classification_in_Microscopic_Images @ a74be060 = Zenodo record 15866298): 11,000
faecal-smear microscopy images, 1,000 per helminth egg type, with egg boxes in a COCO-style labels.json. Layout from the zip's
central directory (read 2026-12-04 by range requests): Chula-ParasiteEgg-11/Chula-ParasiteEgg-11/labels.json and
.../data/<type>_<NNNN>.jpg (NNNN 0001-1000 per type). The test zip and test_labels_200.json are never fetched; a copy below
<raw> or <raw>/_downloads stops the adapter (adapter_args.never_open).

Checks before any image is read (all raise AdapterError): the root holds exactly labels.json and data/; labels.json's
categories are exactly the registry's 11 natives with ids 0-10 in the card's order; its images are exactly the files in
data/, named <type>_<NNNN>.jpg with a known type and NNNN in 1..adapter_args.per_type, adapter_args.per_type per type; every
box is [x, y, w, h] with w, h > 0 and has the type of its image's file name.

Boxes and the image border (build of 2026-12-07: 99 of the 11,031 boxes cross their image's border by more than 1 px, most
of them eggs cut by the border of a cropped photograph): a box at least half inside its image (area) is clipped to the
image (stats clipped_box). An image with a box less than half inside it must be named in adapter_args.skip_images (file
name -> reason; the release has 5: 3 boxes that lie wholly outside their image while its egg is elsewhere and unboxed, and
2 that are mostly outside) and is skipped (stats skip:box_mostly_outside); such a box on an unnamed image, or a named image
whose boxes are at least half inside, raises.

Records: one per image with at least one box: labels [type], the boxes (pixel xywh) with their labels, count = number of
boxes; images without boxes are counted in stats and skipped. Groups: the image; holdout adapter_args.holdout_frac.
"""
from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterator

from data_engine.adapters.core import AdapterError, Context, clip_box
from data_engine.guard import assert_not_quarantined

TYPES = ["Ascaris lumbricoides", "Capillaria philippinensis", "Enterobius vermicularis", "Fasciolopsis buski",
         "Hookworm egg", "Hymenolepis diminuta", "Hymenolepis nana", "Opisthorchis viverrine", "Paragonimus spp",
         "Taenia spp. egg", "Trichuris trichiura"]          # category_id 0-10 (HF card and competition page)
NAME = re.compile(r"^(?P<type>.+)_(?P<n>\d{4})\.jpg$")
ALLOWED_TOP_LEVEL = {"_downloads", "download_log.jsonl", "Chula-ParasiteEgg-11"}
MIN_INSIDE = 0.5                                     # share of a box's area inside its image for the box to be clipped


def visible_fraction(box, w: int, h: int) -> float:
    """Share of an [x, y, bw, bh] box's area that lies inside a w x h image."""
    x, y, bw, bh = (float(v) for v in box)
    vx = max(0.0, min(float(w), x + bw) - max(0.0, x))
    vy = max(0.0, min(float(h), y + bh) - max(0.0, y))
    return vx * vy / (bw * bh)


def check_never_open(raw: Path, names: list[str]) -> None:
    for name in names:
        for base in (raw, raw / "_downloads"):
            if (base / name).exists():
                raise AdapterError(f"chula_parasite_egg11: {base / name} is challenge test material, never read")


def load_labels(base: Path, per_type: int, natives: list[str]) -> tuple[dict, dict]:
    """(image file name -> {'w', 'h', 'boxes': [(xywh, type)]}, stats) from labels.json, checked against data/."""
    if sorted(p.name for p in base.iterdir()) != ["data", "labels.json"]:
        raise AdapterError(f"chula_parasite_egg11: {base} holds {sorted(p.name for p in base.iterdir())}; expected "
                           "['data', 'labels.json']")
    doc = json.loads((base / "labels.json").read_text())
    cats = {int(c["id"]): str(c["name"]) for c in doc.get("categories", [])}
    if cats != dict(enumerate(natives)):
        raise AdapterError(f"chula_parasite_egg11: labels.json categories {cats} differ from the registry's {natives}")
    images, per = {}, Counter()
    for im in doc.get("images", []):
        fn = str(im["file_name"])
        m = NAME.match(fn)
        if not m or m["type"] not in natives or not 1 <= int(m["n"]) <= per_type or fn in images:
            raise AdapterError(f"chula_parasite_egg11: unexpected or repeated image name {fn!r} in labels.json")
        per[m["type"]] += 1
        images[fn] = {"id": im["id"], "type": m["type"], "w": im.get("width"), "h": im.get("height"), "boxes": []}
    if set(per) != set(natives) or set(per.values()) != {per_type}:
        raise AdapterError(f"chula_parasite_egg11: per-type image counts {dict(per)}; expected {per_type} for each of "
                           f"{len(natives)} types")
    on_disk = {p.name for p in (base / "data").iterdir()}
    if on_disk != set(images):
        raise AdapterError(f"chula_parasite_egg11: data/ differs from labels.json: extra {sorted(on_disk - set(images))[:3]}, "
                           f"missing {sorted(set(images) - on_disk)[:3]}")
    by_id = {v["id"]: fn for fn, v in images.items()}
    wrong = []
    for an in doc.get("annotations", []):
        fn = by_id.get(an["image_id"])
        if fn is None:
            raise AdapterError(f"chula_parasite_egg11: annotation {an.get('id')} names unknown image {an['image_id']}")
        box = [float(v) for v in an["bbox"]]
        lab = cats[int(an["category_id"])]
        if len(box) != 4 or box[2] <= 0 or box[3] <= 0:
            raise AdapterError(f"chula_parasite_egg11: annotation {an.get('id')} of {fn}: bbox {an['bbox']} is not [x, y, w, h]")
        if lab != images[fn]["type"]:
            wrong.append(fn)
        images[fn]["boxes"].append((box, lab))
    if wrong:
        raise AdapterError(f"chula_parasite_egg11: {len(wrong)} image(s) hold boxes of another type than their file name, "
                           f"e.g. {sorted(set(wrong))[:3]}")
    return images, {"images": len(images), "annotations": len(doc.get("annotations", []))}


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    natives = [lab["native"] for lab in ctx.entry["labels"]]
    if natives != TYPES:
        raise AdapterError(f"chula_parasite_egg11: registry natives {natives} differ from the release's {TYPES}")
    check_never_open(ctx.raw, list(a.get("never_open") or []))
    extra = {p.name for p in ctx.raw.iterdir()} - ALLOWED_TOP_LEVEL
    if extra:
        raise AdapterError(f"chula_parasite_egg11: unexpected entries under {ctx.raw}: {sorted(extra)}")
    base = ctx.raw / a["root"]
    if not ctx.usable("train"):                        # the training zip is the official training split
        return
    images, counts = load_labels(base, int(a["per_type"]), natives)
    ctx.stats.update({f"labels_json:{k}": v for k, v in counts.items()})
    skip = {str(k): v for k, v in (a.get("skip_images") or {}).items()}
    unknown = sorted(set(skip) - set(images))
    if unknown:
        raise AdapterError(f"chula_parasite_egg11: adapter_args.skip_images names images not in labels.json: {unknown[:3]}")
    for fn in sorted(images):
        info = images[fn]
        path = base / "data" / fn
        assert_not_quarantined(path)
        if not info["boxes"]:
            ctx.stats["skip:no_boxes"] += 1
            continue
        if not (info["w"] and info["h"]):
            from data_engine.adapters.core import image_size
            info["w"], info["h"] = image_size(path)
        w, h = int(info["w"]), int(info["h"])
        inside = min(visible_fraction(b, w, h) for b, _ in info["boxes"])
        if inside < MIN_INSIDE or fn in skip:
            if fn not in skip:
                raise AdapterError(f"chula_parasite_egg11: a box of {fn} is {inside:.2f} inside its {w} x {h} image (less "
                                   f"than {MIN_INSIDE}) and the image is not in adapter_args.skip_images")
            if inside >= MIN_INSIDE:
                raise AdapterError(f"chula_parasite_egg11: adapter_args.skip_images names {fn}, whose boxes are at least "
                                   f"{MIN_INSIDE} inside its image")
            ctx.stats["skip:box_mostly_outside"] += 1
            continue
        boxes, labels = [], []
        for (x, y, bw, bh), lab in info["boxes"]:
            if x < -1 or y < -1 or x + bw > w + 1 or y + bh > h + 1:
                ctx.stats["clipped_box"] += 1
            boxes.append(clip_box([x, y, bw, bh], w, h))
            labels.append(lab)
        ctx.stats[f"type:{info['type']}"] += 1
        yield ctx.record(path, f"{a['root']}/data/{fn}", "train", labels=[info["type"]], boxes=boxes, box_labels=labels,
                         count=len(boxes), size=[w, h])
