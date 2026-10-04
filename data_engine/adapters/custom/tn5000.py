"""TN5000 adapter (registry entry tn5000, download_group tn5000): Pascal VOC thyroid-nodule boxes.

Layout (verified 2026-10-04): TN5000_forReview/Annotations/<id>.xml, JPEGImages/<id>.jpg and
ImageSets/Main/{train,val,trainval,test}.txt with bare six-digit ids (3,500 / 500 / 1,000, pairwise disjoint,
trainval = train + val). Each train/val XML holds one <object> whose <name> is '0' (benign) or '1' (malignant)
and whose <bndbox> is xmin, ymin, xmax, ymax in pixels.
The split comes from the id lists (adapter_args.split_lists) before an item's XML or JPEG is opened. An id in
test.txt, in several lists including test, or in no list is never read. Boxes become [xmin, ymin, xmax - xmin,
ymax - ymin] clipped to the JPEG's real size. An item whose XML <size> disagrees with its JPEG is skipped
(stats: skip:xml_size_mismatch), because its box frame is uncertain. Image-level labels are the set of object
classes; the shard builder feeds ungrounded classification only when exactly one class applies.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Iterator

from data_engine.adapters.core import Context, clip_box, image_size


def _split_index(ctx: Context, root: Path) -> dict[str, str]:
    """id -> official split; an id listed in several lists resolves to test if test is among them."""
    hits: dict[str, set[str]] = {}
    for split, f in (ctx.args.get("split_lists") or {}).items():
        for i in (root / f).read_text().split():
            hits.setdefault(i, set()).add(split)
    return {i: (next(iter(s)) if len(s) == 1 else ("test" if "test" in s else "unknown")) for i, s in hits.items()}


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    root = ctx.raw / a.get("root", "TN5000_forReview")
    images, annotations = a.get("images", "JPEGImages/{id}.jpg"), a.get("annotations", "Annotations/{id}.xml")
    splits = _split_index(ctx, root)
    for img in sorted(root.glob(images.replace("{id}", "*"))):
        iid = img.stem
        split = splits.get(iid, "unknown")
        if not ctx.usable(split):                                  # decided before any file of the item is read
            continue
        xml_path = root / annotations.format(id=iid)
        if not xml_path.exists():
            ctx.stats["skip:no_annotation_file"] += 1
            continue
        ann = ET.parse(xml_path).getroot()
        w, h = image_size(img)
        xw, xh = ann.findtext("size/width"), ann.findtext("size/height")
        if xw and xh and (int(float(xw)), int(float(xh))) != (w, h):
            ctx.stats["skip:xml_size_mismatch"] += 1
            continue
        boxes, box_labels = [], []
        for obj in ann.findall("object"):
            lab = ctx.map_value(obj.findtext("name") or "")
            bb = obj.find("bndbox")
            if lab is None or bb is None:
                continue
            x0, y0, x1, y1 = (float(bb.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax"))
            boxes.append(clip_box([x0, y0, x1 - x0, y1 - y0], w, h))
            box_labels.append(lab)
        if not boxes:
            ctx.stats["skip:no_objects"] += 1
            continue
        labels = sorted(set(box_labels))
        if len(labels) > 1:
            ctx.stats["multi_class_image"] += 1
        rel = img.relative_to(ctx.raw).as_posix()
        yield ctx.record(img, rel, split, labels=labels, boxes=boxes, box_labels=box_labels,
                         count=len(boxes), size=[w, h])
