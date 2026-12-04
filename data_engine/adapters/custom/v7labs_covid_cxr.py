"""v7labs lung annotations on Kermany training chest X-rays (GitHub v7labs/covid-19-xray-dataset, annotations CC BY 4.0);
registry entry v7labs_kermany_lungs, download_group v7labs_covid_cxr.

Layout (central directory of annotations/all-images-coco.zip at the pinned commit, read 2026-12-03 by HTTP range requests;
no member data): one member, output.json (254,357,983 bytes, CRC-32 9410cec4), a COCO export of the whole V7 dataset
(6,504 images: Kermany images under their Mendeley version-2 file names plus the covid-chestxray-dataset images of Cohen
et al.). `data_engine.download` extracts it into <raw>/. The adapter checks its size and CRC-32 first.
Masks only: the images are the Kermany training radiographs of registry entry adapter_args.images_entry (kermany2018_cxr),
read from that entry's raw folder <raw root>/<its group>/<v3 relpath> or, once that raw folder is released after
compaction, from its compact cache (records.jsonl maps each v3 relpath to the cached file and its stored size).

Image selection, from the COCO image entry's file name alone, before its annotations are used (round-5 ruling R7):
  1. a Mendeley version-2 TEST name (fetch_lists/kermany_v2_v3_names.json v2_test_names) is dropped: never trained;
  2. a version-2 training name that is a later member of a byte-identical group (v2_train_identical_groups) is dropped,
     so one radiograph is used once;
  3. any other name not in v2_train_to_v3 (the Cohen images, renamed files) is skipped;
  4. the remaining names map to their version-3 path (the name the images entry uses); a v3 path that the images entry
     does not hold as an official training record is skipped.
Masks: every annotation of a category in adapter_args.categories ({COCO category name: native}, 'Lung') is a polygon list
in the original image frame (COCO image width / height). It is scaled to the frame of the image that is read: the raw
image must be exactly width x height; a cached image must be the size the compaction gives that frame (longest side
<= the cache's max_side, data_engine.compact), else the image is skipped. Each annotation is one lung piece (its filled
polygons). Member review (2026-12-03): 5,198 of the 5,201 used images carry exactly two pieces side by side (the README's
two lung masks); three carry a third: twice a second outline of one lung (overlapping 87 % and 92 % of the smaller) and
once a 102-px speck. So pieces that overlap by >= adapter_args.merge_overlap of the smaller piece are merged into one lung
(stat merge:duplicate_lung_annotation), and pieces smaller than adapter_args.min_piece_frac of the image's largest piece
are erased (stat drop:lung_speck; the two lungs of an image differ in area at most 2:1). The kept pieces are filled into
one label map (1 = Lung, <raw>/_derived/masks/<v3 stem>.png); one box per kept piece from its scaled polygon points,
kept when >= box_min_area px. Run-length segmentations and other categories (the README's 'Ignore' class for instruments
and markup) are counted in stats, never drawn.
Group: the patient id of the v3 name (as kermany2018_cxr: '<TOKEN>-<patient>-<n>.jpeg'); the train / holdout slice is
hashed under holdout_namespace (kermany2018, the images entry's download group) with the same holdout_frac, so every
patient lands on the same side in both entries.
"""
from __future__ import annotations

import json
import re
import zlib
from collections import Counter
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image, ImageDraw

from data_engine.adapters.core import AdapterError, Context, compact_root, raw_available
from data_engine.guard import assert_not_quarantined

FETCH_LISTS = Path(__file__).resolve().parents[2] / "fetch_lists"
GROUP = re.compile(r"/[A-Z]+-(?P<g>\d+)-\d+\.jpeg$")


def crc32_file(path: Path) -> str:
    crc = 0
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            crc = zlib.crc32(block, crc)
    return f"{crc:08x}"


def stored_size(w: int, h: int, max_side: int) -> tuple[int, int]:
    """The size data_engine.compact stores an image of w x h at (longest side <= max_side)."""
    s = min(1.0, max_side / max(w, h))
    return (max(1, round(w * s)), max(1, round(h * s))) if s < 1.0 else (w, h)


def _holdout(ctx: Context, group: str) -> str:
    ns = ctx.args.get("holdout_namespace")
    return Context({"id": ns}, ctx.raw, ctx.work, ctx.args).assign(group) if ns else ctx.assign(group)


def load_name_map(ctx: Context) -> dict:
    name = ctx.args.get("name_map")
    if not name:
        raise AdapterError("v7labs_covid_cxr: adapter_args.name_map is required (Mendeley v2 -> v3 file names)")
    path = FETCH_LISTS / name
    if not path.exists():
        raise AdapterError(f"v7labs_covid_cxr: name map {path} is missing")
    data = json.loads(path.read_text())
    later = {n for g in data["v2_train_identical_groups"] for n in g[1:]}
    return {"train": data["v2_train_to_v3"], "test": set(data["v2_test_names"]), "later_copies": later}


def image_lookup(ctx: Context):
    """v3 relpath -> (image path, stored size, cache max_side): the raw folder of the images entry (size and max_side
    None: the original frame), else its compact cache."""
    a = ctx.args
    entry_id, group = a.get("images_entry"), a.get("images_group")
    if not entry_id or not group:
        raise AdapterError("v7labs_covid_cxr: adapter_args.images_entry and images_group are required")
    img_raw = ctx.raw.parent / group
    assert_not_quarantined(img_raw)
    if raw_available(img_raw) and (img_raw / a.get("images_root", "CellData/chest_xray/train")).is_dir():
        ctx.stats["images_from_raw"] += 1
        return lambda rel: (img_raw / rel, None, None) if (img_raw / rel).is_file() else None
    cache = compact_root() / entry_id
    mf = cache / "manifest.json"
    if not mf.exists():
        raise AdapterError(f"v7labs_covid_cxr: {entry_id} images unavailable: no raw folder {img_raw} and no compact "
                           f"cache {cache}")
    assert_not_quarantined(cache)
    max_side = int(json.loads(mf.read_text()).get("max_side") or 1280)
    index = {}
    with open(cache / "records.jsonl") as f:
        for line in f:
            r = json.loads(line)
            if r.get("official_split") == "train":
                index[r["relpath"]] = (cache / r["image"], tuple(r["size"]) if r.get("size") else None, max_side)
    ctx.stats["images_from_compact_cache"] += 1
    return lambda rel: index.get(rel)


def _scaled(seg, sx: float, sy: float) -> list[list[tuple[float, float]]]:
    polys = []
    for poly in seg:
        pts = [(float(poly[k]) * sx, float(poly[k + 1]) * sy) for k in range(0, len(poly) - 1, 2)]
        if len(pts) >= 3:
            polys.append(pts)
    return polys


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    cats_wanted = {str(k): v for k, v in (a.get("categories") or {}).items() if v is not None}
    if not cats_wanted or any(v not in natives for v in cats_wanted.values()):
        raise AdapterError(f"v7labs_covid_cxr: categories must map COCO category names to registry natives, got {cats_wanted}")
    if not ctx.usable("train"):                           # every used image is an official training image
        return
    path = ctx.raw / a.get("annotation", "output.json")
    if not path.exists():
        raise AdapterError(f"v7labs_covid_cxr: {path} is missing (extract all-images-coco.zip first)")
    want_bytes, want_crc = a.get("annotation_bytes"), a.get("annotation_crc32")
    if want_bytes is not None and path.stat().st_size != int(want_bytes):
        raise AdapterError(f"v7labs_covid_cxr: {path.name} is {path.stat().st_size} bytes, registered {want_bytes}")
    if want_crc and crc32_file(path) != str(want_crc):
        raise AdapterError(f"v7labs_covid_cxr: {path.name} CRC-32 differs from the registered {want_crc}")
    names = load_name_map(ctx)
    lookup = image_lookup(ctx)
    coco = json.loads(path.read_text())
    cat_name = {c["id"]: c["name"] for c in coco.get("categories", [])}
    if not set(cats_wanted) <= set(cat_name.values()):
        raise AdapterError(f"v7labs_covid_cxr: categories {sorted(set(cats_wanted) - set(cat_name.values()))} not in the "
                           f"COCO file ({sorted(set(cat_name.values()))})")
    by_image: dict = {}
    for ann in coco.get("annotations", []):
        by_image.setdefault(ann["image_id"], []).append(ann)
    out_dir = ctx.raw / "_derived" / "masks"
    out_dir.mkdir(parents=True, exist_ok=True)
    min_area = float(a.get("box_min_area", 16))
    merge_overlap = float(a.get("merge_overlap", 0.5))
    min_piece_frac = float(a.get("min_piece_frac", 0.0))
    seen, yielded = set(), 0
    for img in sorted(coco.get("images", []), key=lambda i: str(i["file_name"])):
        base = Path(str(img["file_name"])).name
        if base in names["test"]:                         # ruling R7: the official test folder, by file name only
            ctx.stats["skip:official_test_name"] += 1
            continue
        if base in names["later_copies"]:
            ctx.stats["drop:identical_copy"] += 1
            continue
        rel = names["train"].get(base)
        if rel is None:
            ctx.stats["skip:not_kermany_train"] += 1
            continue
        if rel in seen:
            ctx.stats["skip:duplicate_coco_image"] += 1
            continue
        seen.add(rel)
        found = lookup(rel)
        if found is None:
            ctx.stats["skip:no_training_image"] += 1
            continue
        image_path, size, cache_side = found
        w0, h0 = int(img["width"]), int(img["height"])
        if size is None:                                  # raw image: must be the COCO frame itself
            with Image.open(image_path) as im:
                size = im.size
            if tuple(size) != (w0, h0):
                ctx.stats["skip:image_size_mismatch"] += 1
                continue
        elif tuple(size) != stored_size(w0, h0, cache_side):
            ctx.stats["skip:image_size_mismatch"] += 1
            continue
        w, h = size
        sx, sy = w / w0, h / h0
        pieces, n_lung = [], 0                            # [(filled mask, scaled polygons)] of one lung each
        for ann in by_image.get(img["id"], []):
            name = cat_name.get(ann.get("category_id"))
            if name not in cats_wanted:
                ctx.stats[f"other_category:{name}"] += 1
                continue
            seg = ann.get("segmentation")
            if not isinstance(seg, list) or not seg:
                ctx.stats["skip_annotation:not_polygon"] += 1
                continue
            polys = _scaled(seg, sx, sy)
            if not polys:
                ctx.stats["skip_annotation:degenerate_polygon"] += 1
                continue
            n_lung += 1
            piece = Image.new("L", (w, h), 0)
            draw = ImageDraw.Draw(piece)
            for pts in polys:
                draw.polygon(pts, fill=1)
            m = np.asarray(piece, dtype=bool)
            for k, (other, ps) in enumerate(pieces):     # a second outline of one lung: merged into it
                inter = int(np.logical_and(other, m).sum())
                if inter and inter >= merge_overlap * min(int(other.sum()), int(m.sum())):
                    pieces[k] = (other | m, ps + polys)
                    ctx.stats["merge:duplicate_lung_annotation"] += 1
                    break
            else:
                pieces.append((m, polys))
        ctx.stats[f"lung_annotations:{n_lung}"] += 1
        largest = max((int(m.sum()) for m, _ in pieces), default=0)
        kept = [(m, ps) for m, ps in pieces if m.any() and m.sum() >= min_piece_frac * largest]
        ctx.stats["drop:lung_speck"] += len(pieces) - len(kept)
        mask = np.zeros((h, w), dtype=bool)
        boxes = []
        for m, polys in kept:
            mask |= m
            xs = [x for pts in polys for x, _ in pts]
            ys = [y for pts in polys for _, y in pts]
            x0, y0 = max(0.0, min(xs)), max(0.0, min(ys))
            x1, y1 = min(float(w), max(xs)), min(float(h), max(ys))
            if (x1 - x0) * (y1 - y0) >= min_area and x1 - x0 >= 1 and y1 - y0 >= 1:
                boxes.append([x0, y0, x1 - x0, y1 - y0])
        if not mask.any():
            ctx.stats["skip:no_lung_mask"] += 1
            continue
        mpath = out_dir / f"{Path(rel).stem}.png"
        Image.fromarray(mask.astype(np.uint8)).save(mpath)
        native = next(iter(cats_wanted.values()))
        m = GROUP.search("/" + rel)
        if not m:
            raise AdapterError(f"v7labs_covid_cxr: no patient id in {rel!r}")
        group = m["g"]
        rec = ctx.record(Path(image_path), rel, "train", group_override=group, labels=[native], mask=str(mpath),
                         mask_values={"1": native}, mask_labels=[native], boxes=boxes, box_labels=[native] * len(boxes),
                         count=len(boxes), size=[int(w), int(h)])
        rec["split"] = _holdout(ctx, group)
        yielded += 1
        yield rec
    want = a.get("expected_records")
    if want is not None and yielded != int(want):
        raise AdapterError(f"v7labs_covid_cxr: {yielded} records, expected_records {want} (recorded at the member review)")
