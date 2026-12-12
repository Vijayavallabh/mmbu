"""AIR-LEISH adapter (registry entry air_leish_infected_macrophages; download_group air_leish).

Layout after the user's download of AIR_LEISH_dataset_v1.zip (Zenodo record 17384855) and `data_engine.download --local`
(fetch_config air_leish: only that archive's members are written; the record's second, smaller archive
AIR-Leish_dataset.zip is an earlier 67-image subset with its own annotation files and is never used):
  <raw>/AIR LEISH dataset/Set<k>/Images/<name>.png        90 + 90 microscopy images, 1,844 x 2,709 px (paper)
  <raw>/AIR LEISH dataset/Set<k>/Masks/<name>.png         semantic masks, one value per class (Set1 has 89: no mask
                                                          for 20250328_CCimage49)
  <raw>/AIR LEISH dataset/Set<k>/_annotations.coco.json   MS COCO export of the Roboflow polygons (instances)
Set1: THP-1-derived macrophages infected with L. major; Set2: human monocyte-derived macrophages with L. infantum.

Per set (adapter_args.sets), the COCO file's images are matched to Images/ by file name: the name itself, the name
with a doubled extension reduced to one ('20250203_CF65.png.png' -> '20250203_CF65.png': Set2's CF37-CF90, 54 of its 90
COCO images, were uploaded to Roboflow under names that kept '.png'; intake 2026-12-11), or the name with a Roboflow
export suffix ('_png.rf.<hash>.<ext>') reduced to '.png'. Every COCO image must match exactly one file, and every file
under Images/ must be in the COCO file (AdapterError otherwise, before any pixel is read). Category names map to
registry natives through adapter_args.label_values; a category mapped to null is dropped, and an unmapped one stops the
run. Roboflow's project row (the category whose supercategory is 'none'; in this release id 0, named 'AM' like the
amastigote class id 1) is never a class: it is dropped by id, and an annotation that uses it stops the run. Crowd
annotations are skipped. The release's images are RGBA PNGs with an opaque alpha channel (intake 2026-12-11); they are
read as RGB.

Tiles: an image is cut into adapter_args.tile_grid [columns, rows] equal tiles (default 2 x 3, about 922 x 903 px), so
that amastigotes stay visible at the 512-px training size. A COCO box belongs to a tile when at least min_box_frac of its
area lies inside; it is clipped to the tile. The mask is cut the same way; mask values map to natives through
mask_values, and only values that cover at least min_mask_px pixels of the tile are listed. Each tile is one record
(image and mask PNGs under <work>/tiles/); a tile with no box and no mask value gives no record.

Split and groups: the release has no partition (the paper's 64 / 17 / 9 per-set split is unpublished; registry
split.disclosure), so every image is official 'train' (split_default) and ctx.usable() is still asked before it is
read. The group is the image (all its tiles), and the holdout hashes it under download_group air_leish.
"""
from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image

from data_engine.adapters.core import AdapterError, Context, clip_box
from data_engine.adapters.masks import load_label_map
from data_engine.guard import assert_not_quarantined

ROBOFLOW = re.compile(r"^(?P<stem>.+)_(?P<ext>png|jpg|jpeg)\.rf\.[0-9a-f]+\.(?:jpg|jpeg|png)$", re.I)
DOUBLED = re.compile(r"^(?P<name>.+\.(?P<ext>png|jpg|jpeg))\.(?P=ext)$", re.I)


def match_file(file_name: str, names: set[str]) -> str:
    base = Path(file_name).name
    if base in names:
        return base
    m = DOUBLED.match(base)
    if m and m["name"] in names:
        return m["name"]
    m = ROBOFLOW.match(base)
    if m and f"{m['stem']}.{m['ext'].lower()}" in names:
        return f"{m['stem']}.{m['ext'].lower()}"
    raise AdapterError(f"air_leish: COCO image {file_name!r} matches no file in Images/")


def tiles(width: int, height: int, cols: int, rows: int) -> list[tuple[int, int, int, int]]:
    """(x0, y0, x1, y1) of cols x rows tiles covering the image; the remainder goes to the last column / row."""
    xs = [round(i * width / cols) for i in range(cols + 1)]
    ys = [round(j * height / rows) for j in range(rows + 1)]
    return [(xs[i], ys[j], xs[i + 1], ys[j + 1]) for j in range(rows) for i in range(cols)]


def box_in_tile(box: list[float], t: tuple[int, int, int, int], min_frac: float) -> list[float] | None:
    x, y, w, h = box
    ix0, iy0 = max(x, t[0]), max(y, t[1])
    ix1, iy1 = min(x + w, t[2]), min(y + h, t[3])
    if ix1 <= ix0 or iy1 <= iy0 or w <= 0 or h <= 0:
        return None
    if (ix1 - ix0) * (iy1 - iy0) < min_frac * w * h:
        return None
    return [ix0 - t[0], iy0 - t[1], ix1 - ix0, iy1 - iy0]


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    label_values = {str(k): v for k, v in (a.get("label_values") or {}).items()}
    mask_values = {int(k): v for k, v in (a.get("mask_values") or {}).items() if v is not None}
    bad = sorted({v for v in [*label_values.values(), *mask_values.values()] if v is not None} - natives)
    if bad:
        raise AdapterError(f"air_leish: label_values / mask_values name {bad}, not registry natives")
    cols, rows = (int(v) for v in a.get("tile_grid", [2, 3]))
    min_frac, min_px = float(a.get("min_box_frac", 0.5)), int(a.get("min_mask_px", 16))
    out_dir = ctx.work / "tiles"
    out_dir.mkdir(parents=True, exist_ok=True)
    for s in a["sets"]:
        root = ctx.raw / s["root"]
        img_dir, mask_dir = root / "Images", root / "Masks"
        names = {p.name for p in img_dir.iterdir() if p.is_file() and not p.name.startswith(".")} \
            if img_dir.is_dir() else set()
        data = json.loads((root / s.get("annotations", "_annotations.coco.json")).read_text())
        anns = defaultdict(list)
        used = Counter()
        for an in data.get("annotations", []):
            anns[an["image_id"]].append(an)
            used[an["category_id"]] += 1
        cats = {}
        for c in data["categories"]:
            if str(c["name"]) not in label_values:
                raise AdapterError(f"air_leish: category {c['name']!r} of {s['root']} is not in label_values")
            if c.get("supercategory") == "none":           # Roboflow's project row: never a class (docstring)
                if used[c["id"]]:
                    raise AdapterError(f"air_leish: {used[c['id']]} annotation(s) of {s['root']} use Roboflow's project "
                                       f"row (category {c['id']} {c['name']!r}, supercategory 'none')")
                cats[c["id"]] = None
                continue
            cats[c["id"]] = label_values[str(c["name"])]
        files = {}
        for im in data["images"]:
            f = match_file(im["file_name"], names)
            if f in files.values():
                raise AdapterError(f"air_leish: two COCO images match {s['root']}/Images/{f}")
            files[im["id"]] = f
        if set(files.values()) != names:
            raise AdapterError(f"air_leish: {len(names - set(files.values()))} image(s) of {s['root']} have no COCO entry")
        for im in sorted(data["images"], key=lambda m: files[m["id"]]):
            fname = files[im["id"]]
            rel = f"{s['root']}/Images/{fname}"
            split = ctx.official_split(rel)
            if not ctx.usable(split):
                continue
            path = ctx.raw / rel
            assert_not_quarantined(path)
            with Image.open(path) as pim:
                img = pim.convert("RGB")
            w, h = img.size
            if (im.get("width"), im.get("height")) not in ((w, h), (None, None)):
                ctx.stats["coco_size_differs_from_file"] += 1
            mpath = mask_dir / fname
            lm = load_label_map(mpath) if mpath.is_file() else None
            if lm is not None and lm.shape != (h, w):
                raise AdapterError(f"air_leish: mask {mpath.name} is {lm.shape[::-1]}, image {(w, h)}")
            if lm is None:
                ctx.stats["images_without_mask"] += 1
            boxes = []
            for an in anns.get(im["id"], []):
                lab = cats.get(an["category_id"])
                if lab is None:
                    continue
                if an.get("iscrowd"):
                    ctx.stats["skip:crowd_annotation"] += 1
                    continue
                boxes.append((clip_box(an["bbox"], w, h), lab))
            stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", f"{Path(s['root']).name}_{Path(fname).stem}")
            for k, t in enumerate(tiles(w, h, cols, rows)):
                tb, tl = [], []
                for b, lab in boxes:
                    cb = box_in_tile(b, t, min_frac)
                    if cb is not None:
                        tb.append(cb)
                        tl.append(lab)
                fields = {"boxes": tb, "box_labels": tl, "count": len(tb), "size": [t[2] - t[0], t[3] - t[1]]}
                mask_file, present = None, {}
                if lm is not None:
                    sub = lm[t[1]:t[3], t[0]:t[2]]
                    present = {v: n for v, n in mask_values.items() if int((sub == v).sum()) >= min_px}
                    if present:
                        keep = np.where(np.isin(sub, list(present)), sub, 0)
                        mask_file = out_dir / f"{stem}_t{k}_mask.png"
                        Image.fromarray(keep.astype(np.uint8 if keep.max() < 256 else np.uint16)).save(mask_file)
                labels = sorted(set(tl) | set(present.values()))
                if not labels:
                    ctx.stats["skip:empty_tile"] += 1
                    continue
                tile_file = out_dir / f"{stem}_t{k}.png"
                img.crop(t).save(tile_file)
                fields.update(labels=labels, mask=str(mask_file) if mask_file else None,
                              mask_values={str(v): n for v, n in present.items()} or None,
                              mask_labels=sorted(set(present.values())))
                yield ctx.record(tile_file, f"{rel}#t{k}", split, group_override=rel, **fields)
