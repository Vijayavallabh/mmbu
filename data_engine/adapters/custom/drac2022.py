"""DRAC 2022 adapter (download_group drac2022): one module for drac2022_lesions (task 1, adapter_args.mode lesions),
drac2022_image_quality (task 2, mode quality) and drac2022_dr_grading (task 3, mode grading).

Layout (verified 2026-11-26; Zenodo record 10280359, received by data_engine.download with fetch_config
drac2022.extract.range_members: only the 1,614 official TRAINING members of fetch_lists/drac2022_members.json were
requested, by HTTP range requests; no test byte was transferred and no archive is stored), below <raw>/:
  A. Segmentation/1. Original Images/a. Training Set/<NNN>.png                    109 images
  A. Segmentation/2. Groundtruths/a. Training Set/1. Intraretinal Microvascular Abnormalities/<NNN>.png   86 masks
  A. Segmentation/2. Groundtruths/a. Training Set/2. Nonperfusion Areas/<NNN>.png                         106 masks
  A. Segmentation/2. Groundtruths/a. Training Set/3. Neovascularization/<NNN>.png                         35 masks
  B. Image Quality Assessment/1. Original Images/a. Training Set/<NNN>.png         665 images
  B. Image Quality Assessment/2. Groundtruths/a. DRAC2022_ Image Quality Assessment_Training Labels.csv
  C. Diabetic Retinopathy Grading/1. Original Images/a. Training Set/<NNN>.png     611 images
  C. Diabetic Retinopathy Grading/2. Groundtruths/a. DRAC2022_ Diabetic Retinopathy Grading_Training Labels.csv
Images are 1024 x 1024 8-bit grey PNGs (mode L). The '1. Original Images/b. Testing Set/' folders were never extracted.
If any folder whose name contains 'testing' appears below a root (its children and grandchildren are checked by name),
the adapter raises before anything is read; nothing inside such a folder is listed or opened. A label table whose name
contains 'Testing' is never opened either.

Splits: the official split comes from the path (adapter_args.split_from / split_map: 'a. Training Set' = train,
'b. Testing Set' = test), decided before an image, mask or table row is used; only train is ever yielded.

Shared image pool and groups: the three tasks name one image pool. Every file name shared by two zips is byte-identical
(1,341 same-name pairs in the central directories; the adapter re-checks equal file sizes on disk), the task-1 and
task-3 training images are subsets of the task-2 training images, and no training name is a test name of any task. A
group is a cluster of near-identical images over the union of the training images of all three roots
(adapter_args.cluster_roots, which must all be on disk): 1023-bit long DCT hashes (data_engine.decontam.hashing) joined
by union-find when their normalized Hamming distance is <= near_dup_max_dist; the cluster's group is its smallest image
stem. Every entry computes the same clusters (cached in <raw>/_derived/near_dup_groups.json, recomputed when the image
list or the threshold changes), and core's holdout hash is keyed by the download group, so an image (or a re-scan of the
same eye) is held out in all three entries or in none. Measured 2026-11-26 on the 665 images: 18 pairs <= 0.05, then a
sparse tail up to 0.39 (same eye in every pair checked visually, the farthest at 0.387, e.g. 144/319) and the bulk from
0.39 on (different eyes, e.g. 027/258 at 0.393); near_dup_max_dist 0.39.

Mode lesions (task 1): a mask file exists only when its lesion is present; masks are 0/255 grey PNGs of the image's size
(any other value or size raises). The three classes overlap (IRMA and nonperfusion areas in 73 of 109 images, 215,065
px; nonperfusion areas and neovascularization in 22, 7,566 px), so one label map with the challenge's values (1 IRMA,
2 nonperfusion areas, 3 neovascularization) is painted in the order of paint_order (largest first: 2, then 1, then 3),
the thin and rare lesions on top; it is written once to <raw>/_derived/lesion_maps/<NNN>.png. mask_labels are the
classes left with pixels in the map (sorted by name). Boxes: per class, the 8-connected components of the class's own
mask (before painting) with >= box_min_area px, largest first, at most max_boxes; detection_ok is true only when no
class of the image has more than max_boxes such components (the box list is then complete). labels [] and count None
(lesion components are not object counts).

Modes quality and grading (tasks 2 and 3): the training table (CRLF CSV, columns image_col / label_col) gives one code
per image; label_codes maps it to the registry native (the challenge Data page's strings). Every row must name a file of
the training folder and every training file must have exactly one row; an unknown code raises.
expected_counts.train_images (and expected_counts per native, when given) must match, else the run stops.
"""
from __future__ import annotations

import csv
import json
import os
import re
from collections import Counter
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.masks import components
from data_engine.guard import assert_not_quarantined

TEST_FOLDER = re.compile(r"testing", re.I)
TRAIN_IMAGES = "1. Original Images/a. Training Set"
IMAGE_NAME = re.compile(r"^\d+\.png$")
MASK_DIRS = {"1. Intraretinal Microvascular Abnormalities": 1, "2. Nonperfusion Areas": 2, "3. Neovascularization": 3}


# ---- pure helpers (unit-tested) ---------------------------------------------------------------------------------
def refuse_test_folders(base: Path) -> None:
    """Raise if a folder whose name contains 'testing' is a child or grandchild of base (names only)."""
    for p in sorted(base.iterdir()):
        subs = [p] + (sorted(p.iterdir()) if p.is_dir() and not TEST_FOLDER.search(p.name) else [])
        for sub in subs:
            if TEST_FOLDER.search(sub.name):
                raise AdapterError(f"official test material on disk: {sub} (must never be extracted; delete it)")


def union_find_groups(names: list[str], dist: np.ndarray, max_dist: float) -> dict[str, str]:
    """{name: group}: names joined when dist <= max_dist (union-find); group = the cluster's first name in list order
    (the smallest name, since callers pass sorted names)."""
    parent = list(range(len(names)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j in zip(*np.nonzero(np.triu(dist <= max_dist, 1))):
        ri, rj = find(int(i)), find(int(j))
        if ri != rj:
            parent[max(ri, rj)] = min(ri, rj)
    return {n: names[find(i)] for i, n in enumerate(names)}


def hamming(bits: np.ndarray) -> np.ndarray:
    """Pairwise normalized Hamming distances of bool hash rows."""
    signs = np.where(bits, 1, -1).astype(np.int32)
    n = signs.shape[1]
    return (n - signs @ signs.T) / (2 * n)


def paint_label_map(masks: dict[int, np.ndarray], order: list[int]) -> np.ndarray:
    """uint8 label map from boolean masks {value: mask}, painted in `order` (later values win)."""
    shape = next(iter(masks.values())).shape
    lm = np.zeros(shape, np.uint8)
    for v in order:
        if v in masks:
            lm[masks[v]] = v
    return lm


def class_boxes(mask: np.ndarray, min_area: int, max_boxes: int) -> tuple[list[list[float]], bool]:
    """(boxes [x, y, w, h] of the largest <= max_boxes 8-connected components >= min_area px, complete)."""
    comps = components(mask.astype(np.uint8), 1, min_area)
    return [[float(t) for t in b] for b in comps[:max_boxes]], len(comps) <= max_boxes


def read_table(path: Path, image_col: str, label_col: str) -> dict[str, str]:
    """{image name: code cell} of a training table; raises on missing columns or duplicate names."""
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if not rows or image_col not in rows[0] or label_col not in rows[0]:
        raise AdapterError(f"{path.name}: columns {image_col!r} / {label_col!r} missing")
    out: dict[str, str] = {}
    for r in rows:
        name = str(r[image_col]).strip()
        if name in out:
            raise AdapterError(f"{path.name}: duplicate row for {name}")
        out[name] = str(r[label_col]).strip()
    return out


# ---- shared steps -----------------------------------------------------------------------------------------------
def _atomic_write(dst: Path, write) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.stem}.{os.getpid()}.tmp{dst.suffix}")
    try:
        write(tmp)
        os.replace(tmp, dst)
    finally:
        tmp.unlink(missing_ok=True)


def training_images(ctx: Context, root: str) -> dict[str, Path]:
    """{file name: path} of a root's training folder, the split decided from each path before the file is used."""
    folder = ctx.raw / root / TRAIN_IMAGES
    if not folder.is_dir():
        raise AdapterError(f"{folder} not found; run `uv run python -m data_engine.download {ctx.entry['id']}`")
    out = {}
    for p in sorted(folder.iterdir()):
        if not p.is_file() or not IMAGE_NAME.match(p.name):
            raise AdapterError(f"unexpected file in {folder}: {p.name}")
        out[p.name] = p
    return out


def near_dup_groups(ctx: Context) -> dict[str, str]:
    """{image name: group} over the union of the training images of adapter_args.cluster_roots (cached)."""
    from data_engine.decontam.hashing import long_hash
    roots = list(ctx.args.get("cluster_roots") or [])
    if not roots:
        raise AdapterError("adapter_args.cluster_roots is empty")
    max_dist = float(ctx.args.get("near_dup_max_dist", 0.39))
    pool: dict[str, Path] = {}
    for root in roots:
        refuse_test_folders(ctx.raw / root)
        for name, p in training_images(ctx, root).items():
            if name in pool and pool[name].stat().st_size != p.stat().st_size:
                raise AdapterError(f"{name}: different files in {pool[name].parent} and {p.parent} (expected one pool)")
            pool.setdefault(name, p)
    names = sorted(pool)
    cache = ctx.raw / "_derived" / "near_dup_groups.json"
    if cache.exists():
        c = json.loads(cache.read_text())
        if c.get("images") == names and c.get("max_dist") == max_dist and c.get("method") == "long_hash" \
                and c.get("group_key") == "stem":
            return c["groups"]
    bits = []
    for n in names:
        with Image.open(pool[n]) as im:
            bits.append(long_hash(im.convert("RGB")))
    groups = {n: Path(g).stem for n, g in union_find_groups(names, hamming(np.stack(bits)), max_dist).items()}
    size = Counter(groups.values())
    payload = {"method": "long_hash", "max_dist": max_dist, "group_key": "stem", "images": names, "groups": groups,
               "clusters": {g: sorted(n for n in names if groups[n] == g) for g, k in sorted(size.items()) if k > 1}}
    _atomic_write(cache, lambda p: p.write_text(json.dumps(payload, indent=0)))
    return groups


def _check_expected(ctx: Context, n_images: int, per_class: Counter) -> None:
    exp = {str(k): int(v) for k, v in (ctx.args.get("expected_counts") or {}).items()}
    if "train_images" in exp and n_images != exp["train_images"]:
        raise AdapterError(f"{ctx.entry['id']}: {n_images} training images, expected {exp['train_images']}")
    for k, v in exp.items():
        if k != "train_images" and per_class.get(k, 0) != v:
            raise AdapterError(f"{ctx.entry['id']}: {per_class.get(k, 0)} images of {k!r}, expected {v}")


# ---- adapter ----------------------------------------------------------------------------------------------------
def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    root = str(a.get("root") or "").strip("/")
    if not root:
        raise AdapterError("adapter_args.root is empty")
    refuse_test_folders(ctx.raw / root)
    groups = near_dup_groups(ctx)
    mode = a.get("mode")
    if mode == "lesions":
        yield from _lesions(ctx, root, groups)
    elif mode in ("quality", "grading"):
        yield from _table(ctx, root, groups)
    else:
        raise AdapterError(f"unknown adapter_args.mode {mode!r}")


def _usable_images(ctx: Context, root: str) -> dict[str, tuple[Path, str, str]]:
    out = {}
    for name, p in training_images(ctx, root).items():
        rel = p.relative_to(ctx.raw).as_posix()
        split = ctx.official_split(rel)
        if split == "test":
            raise AdapterError(f"{rel} resolves to the official test split")
        if ctx.usable(split):
            out[name] = (p, rel, split)
    return out


def _lesions(ctx: Context, root: str, groups: dict[str, str]) -> Iterator[dict]:
    a = ctx.args
    natives = {int(k): v for k, v in (a.get("mask_values") or {}).items()}
    if sorted(natives) != [1, 2, 3]:
        raise AdapterError(f"adapter_args.mask_values must map 1, 2 and 3: {natives}")
    dirs = {str(k): int(v) for k, v in (a.get("mask_dirs") or MASK_DIRS).items()}
    order = [int(v) for v in a.get("paint_order", [2, 1, 3])]
    min_area, max_boxes = int(a.get("box_min_area", 100)), int(a.get("max_boxes", 10))
    gt = ctx.raw / root / "2. Groundtruths" / "a. Training Set"
    found = sorted(p.name for p in gt.iterdir())
    if found != sorted(dirs):
        raise AdapterError(f"{gt}: mask folders {found}, expected {sorted(dirs)}")
    images = _usable_images(ctx, root)
    mask_files: dict[str, dict[int, Path]] = {}
    for d, v in dirs.items():
        for p in sorted((gt / d).iterdir()):
            if p.name not in images:
                raise AdapterError(f"mask without a training image: {d}/{p.name}")
            mask_files.setdefault(p.name, {})[v] = p
    _check_expected(ctx, len(images), Counter())          # before anything is yielded
    derived = ctx.raw / "_derived" / "lesion_maps"
    per_class: Counter = Counter()
    for name, (img, rel, split) in images.items():
        with Image.open(img) as im:
            size = [int(im.size[0]), int(im.size[1])]
        masks = {}
        for v, mp in sorted(mask_files.get(name, {}).items()):
            with Image.open(mp) as m:
                arr = np.asarray(m.convert("L")) if m.mode != "L" else np.asarray(m)
            if [arr.shape[1], arr.shape[0]] != size:
                raise AdapterError(f"{mp}: mask size {arr.shape[::-1]} != image size {size}")
            vals = set(np.unique(arr).tolist())
            if not vals <= {0, 255}:
                raise AdapterError(f"{mp}: mask values {sorted(vals)[:6]} (expected 0/255)")
            if 255 in vals:
                masks[v] = arr == 255
            else:
                ctx.stats[f"empty_mask:{natives[v]}"] += 1
        if not masks:
            ctx.stats["skip:no_lesion"] += 1
            continue
        lm = paint_label_map(masks, order)
        present = [v for v in sorted(masks) if (lm == v).any()]
        for v in sorted(masks):
            if v not in present:
                ctx.stats[f"class_fully_overpainted:{natives[v]}"] += 1
        dst = derived / f"{Path(name).stem}.png"
        old = None
        if dst.exists():
            with Image.open(dst) as m:
                old = np.asarray(m)
        if old is None or not np.array_equal(old, lm):
            _atomic_write(dst, lambda p: Image.fromarray(lm).save(p, format="PNG"))
        boxes, box_labels, complete = [], [], True
        for v in sorted(masks):
            bx, ok = class_boxes(masks[v], min_area, max_boxes)
            complete &= ok
            if not ok:
                ctx.stats[f"boxes_capped:{natives[v]}"] += 1
            boxes += bx
            box_labels += [natives[v]] * len(bx)
        for v in present:
            per_class[natives[v]] += 1
        ctx.stats["overlap_images"] += int(sum(masks[v].sum() for v in masks) > int((lm > 0).sum()))
        yield ctx.record(img, rel, split, labels=[], mask=str(dst), mask_values={str(v): natives[v] for v in present},
                         mask_labels=sorted(natives[v] for v in present), boxes=boxes, box_labels=box_labels,
                         count=None, size=size, detection_ok=complete, group_override=groups[name])
    for k, v in per_class.items():
        ctx.stats[f"images_with:{k}"] += v


def _table(ctx: Context, root: str, groups: dict[str, str]) -> Iterator[dict]:
    a = ctx.args
    table = str(a["table"])
    if TEST_FOLDER.search(Path(table).name) or "Training" not in Path(table).name:
        raise AdapterError(f"label table {table!r} is not a training table; test label files are never opened")
    codes = {str(k).strip(): v for k, v in (a.get("label_codes") or {}).items()}
    if not codes:
        raise AdapterError("adapter_args.label_codes is empty")
    images = _usable_images(ctx, root)
    rows = read_table(ctx.raw / root / table, a["image_col"], a["label_col"])
    missing_files = sorted(set(rows) - set(images))
    missing_rows = sorted(set(images) - set(rows))
    if missing_files or missing_rows:
        raise AdapterError(f"{table}: rows without a training file {missing_files[:3]}, training files without a row "
                           f"{missing_rows[:3]}")
    unknown = sorted({rows[n] for n in images if rows[n] not in codes})
    if unknown:
        raise AdapterError(f"{table}: unknown code(s) {unknown} (label_codes {sorted(codes)})")
    _check_expected(ctx, len(images), Counter(codes[rows[n]] for n in images if codes[rows[n]] is not None))
    for name, (img, rel, split) in images.items():
        native = codes[rows[name]]
        if native is None:
            ctx.stats[f"skip:dropped_code:{rows[name]}"] += 1
            continue
        with Image.open(img) as im:
            size = [int(im.size[0]), int(im.size[1])]
        yield ctx.record(img, rel, split, labels=[native], size=size, group_override=groups[name])
