"""DENTEX adapter (registry entries dentex_diagnosis, dentex_enumeration, dentex_quadrant; download_group dentex).

Layout (verified 2026-10-11): training_data.zip and validation_data.zip are extracted into <raw>/; the validation
labels are <raw>/_downloads/validation_triple.json (organizer HF repo). Labelled image pools, all 8-bit RGB PNG whose
sizes equal the JSON 'images' entries:
  a  training_data/quadrant/xrays/ (693)                     train_quadrant.json: 4 quadrant-region boxes + polygons
     per image, 'category_id' -> 'categories' (names '1'-'4', ids shuffled: id 0 = '2', id 1 = '1')
  b  training_data/quadrant_enumeration/xrays/ (634)         train_quadrant_enumeration.json: EVERY tooth (18,095),
     'category_id_1' -> 'categories_1' (names are JSON integers 1-4) and 'category_id_2' -> 'categories_2' ('1'-'8')
  c  training_data/quadrant-enumeration-disease/xrays/ (705)  train_quadrant_enumeration_disease.json: ABNORMAL teeth
     only (3,529; 27 images have none), category_id_1/_2 as above + 'category_id_3' -> 'categories_3' (diagnosis)
  v  validation_data/quadrant_enumeration_disease/xrays/ (50) validation_triple.json: as c (182 annotations; 4 images
     have none). The stray .ipynb_checkpoints/ copy and training_data/unlabelled/ are never listed, so never read.
Category ids are always mapped by NAME (str(name)). The official test X-rays are never downloaded.

Duplicates: the pools are NOT disjoint. 638 groups of byte-identical files span them (e.g. a/train_0 = b/train_0 =
c/train_239; 20 of the 50 validation X-rays are copies of a/b training files; no c file equals a v file; a and b
also hold internal copies). Thumbnail correlation (64x32 grey, z-scored) finds no re-encoded copies: the best pair of
byte-different files scores 0.96 and is a follow-up exposure of one patient (b/train_150 vs b/train_487, and their a
copies a/train_162, a/train_536); unrelated patients reach 0.94. DENTEX releases no patient ids, so such follow-ups
stay separate groups. The group (split.group_key image) is the physical X-ray: 'xray-' + the file's md5 prefix. Copies share
the holdout side in every DENTEX entry (the holdout is keyed by download_group). Within one entry, an X-ray yields at
most one record per object type ('region' | 'tooth'): sources are read in adapter_args.sources order and a later
copy is skipped (skip:duplicate_xray). md5s are cached in <raw>/_derived/content_md5.json (size + mtime checked).

adapter_args.sources: [{annotations, images, label_field, categories, object, exhaustive}, ...]. The official split
of a source comes from its images path (split_from dir + split_map) and is checked with ctx.usable() before its JSON
or any image is opened.
  exhaustive: true   the source labels every object of the entry's label space in each image: records carry boxes
                     (detection, grounded_box) and polygon segments (grounded_mask)
  exhaustive: false  the source labels a subset only (abnormal teeth carrying a tooth number or quadrant): records
                     carry polygon segments and no boxes, because the shard builder makes every record with boxes a
                     detection target, and such targets would miss the normal teeth
Overlaps (polygon IoU >= overlap_iou, computed only for annotations whose boxes intersect):
  same label         a double annotation of one object: the first annotation (file order) is kept
  different labels   multi_label_objects: true (diagnosis: one tooth may carry e.g. Deep Caries AND Periapical
                     Lesion): both boxes stay (detection stays complete), both polygons are left out of the segments,
                     so a single-class mask never outlines a tooth that also has another diagnosis.
                     multi_label_objects: false (tooth number, quadrant: one tooth cannot have two): an annotation
                     error. An exhaustive source drops the whole image (its detection target would be contradictory);
                     a partial source leaves both polygons out.
Images whose annotations are all filtered away are skipped (skip:no_annotations); the record format has no empty
detection negatives.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image, ImageDraw

from data_engine.adapters.core import AdapterError, Context, clip_box

OBJECTS = ("region", "tooth")


def _md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


class ContentIds:
    """relpath -> md5 of the file bytes, cached in <raw>/_derived/content_md5.json (entries checked by size + mtime)."""

    def __init__(self, raw: Path):
        self.raw = raw
        self.path = raw / "_derived" / "content_md5.json"
        try:
            self.cache = json.loads(self.path.read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            self.cache = {}
        self.dirty = False

    def get(self, rel: str) -> str:
        st = (self.raw / rel).stat()
        ent = self.cache.get(rel)
        if not ent or ent[0] != st.st_size or ent[1] != st.st_mtime_ns:
            ent = [st.st_size, st.st_mtime_ns, _md5(self.raw / rel)]
            self.cache[rel] = ent
            self.dirty = True
        return ent[2]

    def save(self) -> None:
        if not self.dirty:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(f".tmp{os.getpid()}")
        tmp.write_text(json.dumps(self.cache, sort_keys=True))
        os.replace(tmp, self.path)
        self.dirty = False


def _poly_mask(seg: list, x0: int, y0: int, w: int, h: int) -> np.ndarray:
    im = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(im)
    for poly in seg:
        pts = [(poly[i] - x0, poly[i + 1] - y0) for i in range(0, len(poly) - 1, 2)]
        if len(pts) >= 3:
            d.polygon(pts, fill=1, outline=1)
    return np.asarray(im, dtype=bool)


def poly_iou(a: dict, b: dict) -> float:
    """IoU of two COCO polygon annotations, rasterized in the frame of their joint bounding box (0 if boxes are apart)."""
    ax, ay, aw, ah = a["bbox"]
    bx, by, bw, bh = b["bbox"]
    if min(ax + aw, bx + bw) <= max(ax, bx) or min(ay + ah, by + bh) <= max(ay, by):
        return 0.0
    if not (a.get("segmentation") and b.get("segmentation")):          # no polygon: fall back to the box IoU
        inter = (min(ax + aw, bx + bw) - max(ax, bx)) * (min(ay + ah, by + bh) - max(ay, by))
        return inter / (aw * ah + bw * bh - inter)
    x0, y0 = math.floor(min(ax, bx)), math.floor(min(ay, by))
    x1, y1 = math.ceil(max(ax + aw, bx + bw)), math.ceil(max(ay + ah, by + bh))
    ma = _poly_mask(a["segmentation"], x0, y0, x1 - x0 + 1, y1 - y0 + 1)
    mb = _poly_mask(b["segmentation"], x0, y0, x1 - x0 + 1, y1 - y0 + 1)
    union = int((ma | mb).sum())
    return int((ma & mb).sum()) / union if union else 0.0


def resolve(anns: list[tuple[dict, str]], thr: float) -> tuple[list[tuple[dict, str]], set[int], int]:
    """(kept annotations, indices into kept that conflict with a differently labelled annotation, duplicates dropped).
    Same-label pairs with polygon IoU >= thr are double annotations: the earlier one is kept."""
    kept: list[tuple[dict, str]] = []
    dropped = 0
    for an, lab in anns:
        if any(lab == kl and poly_iou(an, ka) >= thr for ka, kl in kept):
            dropped += 1
            continue
        kept.append((an, lab))
    conflict: set[int] = set()
    for i in range(len(kept)):
        for j in range(i + 1, len(kept)):
            if kept[i][1] != kept[j][1] and poly_iou(kept[i][0], kept[j][0]) >= thr:
                conflict.update((i, j))
    return kept, conflict, dropped


def _source_split(ctx: Context, images: str) -> str:
    return ctx.official_split(f"{images.rstrip('/')}/x.png")


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    sources = a.get("sources")
    if not sources:
        raise AdapterError("dentex: adapter_args.sources is required")
    thr = float(a.get("overlap_iou", 0.5))
    multi = bool(a.get("multi_label_objects", False))
    ids = ContentIds(ctx.raw)
    seen: dict[str, set[str]] = {o: set() for o in OBJECTS}
    try:
        for src in sources:
            obj = src.get("object", "tooth")
            if obj not in OBJECTS:
                raise AdapterError(f"dentex: unknown object {obj!r}")
            split = _source_split(ctx, src["images"])
            if not ctx.usable(split):                       # decided from the path, before the JSON or an image is read
                continue
            exhaustive = bool(src.get("exhaustive", False))
            data = json.loads((ctx.raw / src["annotations"]).read_text())
            cats = {c["id"]: str(c["name"]).strip() for c in data[src["categories"]]}
            by_img: dict[int, list[dict]] = {}
            for an in sorted(data["annotations"], key=lambda x: x["id"]):
                by_img.setdefault(an["image_id"], []).append(an)
            tag = f"{obj}:{Path(src['images']).parent.name}"
            for im in sorted(data["images"], key=lambda m: m["file_name"]):
                rel = f"{src['images'].rstrip('/')}/{Path(im['file_name']).name}"
                path = ctx.raw / rel
                if not path.exists():
                    ctx.stats["skip:missing_image"] += 1
                    continue
                anns = []
                for an in by_img.get(im["id"], []):
                    if an.get("iscrowd"):
                        ctx.stats["skip:crowd_annotation"] += 1
                        continue
                    lab = ctx.map_value(cats[an[src["label_field"]]])
                    if lab is not None:
                        anns.append((an, lab))
                if not anns:
                    ctx.stats["skip:no_annotations"] += 1
                    continue
                digest = ids.get(rel)
                if digest in seen[obj]:
                    ctx.stats[f"skip:duplicate_xray:{tag}"] += 1
                    continue
                kept, conflict, dropped = resolve(anns, thr)
                ctx.stats["duplicate_annotations_dropped"] += dropped
                if conflict and not multi and exhaustive:
                    ctx.stats[f"skip:conflicting_labels:{tag}"] += 1     # one object labelled twice (annotation error)
                    continue
                w, h = int(im["width"]), int(im["height"])
                segments = [{"label": lab, "segmentation": an["segmentation"]}
                            for i, (an, lab) in enumerate(kept) if i not in conflict and an.get("segmentation")]
                ctx.stats["segments_left_out_overlap"] += len(conflict)
                fields: dict = {"size": [w, h], "segments": segments or None}
                if exhaustive:
                    boxes, box_labels = [], []
                    for an, lab in kept:
                        b = clip_box(an["bbox"], w, h)
                        if b[2] < 1 or b[3] < 1:
                            ctx.stats["skip:degenerate_box"] += 1
                            continue
                        boxes.append(b)
                        box_labels.append(lab)
                    fields.update(boxes=boxes, box_labels=box_labels, labels=sorted(set(box_labels)), count=len(boxes))
                else:
                    fields.update(labels=sorted({s["label"] for s in segments}))
                if not (fields.get("boxes") or segments):
                    ctx.stats["skip:no_usable_annotation"] += 1
                    continue
                seen[obj].add(digest)
                ctx.stats[f"records:{tag}"] += 1
                yield ctx.record(path, rel, split, group_override=f"xray-{digest[:16]}", **fields)
    finally:
        ids.save()
