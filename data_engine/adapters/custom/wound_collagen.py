"""Wound-Healing Collagen Fiber Imaging Dataset adapter (registry entry wound_collagen_shg_timepoint, download_group
wound_collagen; CC BY 4.0; role msv_ood: evaluation only, never trained on).

Layout (data_engine.download with fetch_config wound_collagen.extract.range_members: only the SHG members of the Zenodo zip
were requested; verified 2026-11-26):
  /home/prachh/work/mmbu/raw/wound_collagen/Wound_Healing_Collagen_Dataset/
    README.md                                                   dataset README (both parts; SHG = Part II)
    SHG_dataset/SHG_image_metadata.csv                          header 'class_name,animal_id,image_name,relative_path,
                                                                data_batch'; one row per image (188)
    SHG_dataset/SHG_images/<d>day/mice<n>/<d>day_mice<n>_image<i>.png    RGB PNGs, SHG signal in the green channel
    SHG_dataset/SHG_animal_level_cross_validation_splits/fold<k>_{train,test}.txt   '<relative_path> <class id>' per line
The Masson's trichrome part (MT_dataset/) was never fetched.

Labels: metadata class_name (machine label '0day', '3day', '7day', '10day'; README: 'Directory names use machine-friendly
labels such as 0day ... referred to as Day 0 ...') -> native through adapter_args.label_values; any other value raises.
Checks before any image is read: the header; every row's relative_path is '<class_name>/mice<n>/<image_name>' with
animal_id '<class_name>_mice<n>' and an existing file; no image twice; every PNG under SHG_images/ has a row; per-class
image counts equal adapter_args.expected_counts and the number of animals adapter_args.expected_animals; the fold lists
(cross-check only) assign every image to exactly one test fold with one class id per class_name.
No official split: every record is official 'train' (role msv_ood: build_msv uses every record whatever its group-hash side,
build_shards refuses the entry). Group = animal_id (README: 'construct new splits using animal_id as the grouping variable').
Records keep the original PNG (sizes 1024 x 1024, 4096 x 4096 or 512 x 512 px; compaction downsizes). Extra fields:
data_batch, animal_id, scale_bar (a burned-in light-blue '10 um' bar: pixels with red or blue above scale_bar_level, at
least scale_bar_min_px of them; only on batch-1 4096 px images).
"""
from __future__ import annotations

import csv
import re
from collections import Counter
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image

from data_engine.adapters.core import AdapterError, Context
from data_engine.guard import assert_not_quarantined

HEADER = ["class_name", "animal_id", "image_name", "relative_path", "data_batch"]
REL = re.compile(r"^(?P<c>\d+day)/mice(?P<n>\d+)/(?P<name>(?P=c)_mice(?P=n)_image\d+\.png)$")
FOLD = re.compile(r"^fold(?P<k>\d+)_(?P<part>train|test)\.txt$")


def read_table(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    if not rows or rows[0] != HEADER:
        raise AdapterError(f"{path.name}: header {rows[0] if rows else None!r}, expected {HEADER}")
    return [dict(zip(HEADER, r)) for r in rows[1:] if r]


def check_folds(fold_dir: Path, rows: list[dict]) -> dict:
    """Every image in exactly one test fold; one class id per class_name (cross-check, no split is taken from it)."""
    tests: Counter = Counter()
    ids: dict[str, set] = {}
    by_rel = {r["relative_path"]: r["class_name"] for r in rows}
    files = sorted(p for p in fold_dir.iterdir() if p.is_file())
    for p in files:
        m = FOLD.match(p.name)
        if not m:
            raise AdapterError(f"unexpected fold file {p.name}")
        for line in p.read_text().split("\n"):
            if not line.strip():
                continue
            rel, cid = line.split()
            if rel not in by_rel:
                raise AdapterError(f"{p.name}: {rel!r} is not in the metadata table")
            ids.setdefault(by_rel[rel], set()).add(cid)
            if m["part"] == "test":
                tests[rel] += 1
    if set(tests) != set(by_rel) or set(tests.values()) != {1}:
        raise AdapterError("fold lists: not every image is in exactly one test fold")
    if any(len(v) != 1 for v in ids.values()) or len({next(iter(v)) for v in ids.values()}) != len(ids):
        raise AdapterError(f"fold lists: class ids per class_name are not one-to-one: {ids}")
    return {k: next(iter(v)) for k, v in sorted(ids.items())}


def scale_bar(path: Path, level: int, min_px: int) -> bool:
    a = np.asarray(Image.open(path).convert("RGB"))
    return int(((a[..., 0] > level) | (a[..., 2] > level)).sum()) >= min_px


def iter_records(ctx: Context) -> Iterator[dict]:
    assert_not_quarantined(ctx.raw)
    a = ctx.args
    root = ctx.raw / a["root"]
    images = root / a.get("images", "SHG_images")
    lv = {str(k): v for k, v in (a.get("label_values") or {}).items()}
    if set(lv.values()) != {lab["native"] for lab in ctx.entry["labels"]}:
        raise AdapterError("adapter_args.label_values must map onto exactly the registry natives")
    rows = read_table(root / a.get("table", "SHG_image_metadata.csv"))
    seen, per_class, animals = set(), Counter(), set()
    for r in rows:
        m = REL.match(r["relative_path"])
        if not m or m["c"] != r["class_name"] or m["name"] != r["image_name"] \
                or r["animal_id"] != f"{m['c']}_mice{m['n']}":
            raise AdapterError(f"inconsistent metadata row {r}")
        if r["class_name"] not in lv:
            raise AdapterError(f"class_name {r['class_name']!r} not in adapter_args.label_values")
        if r["relative_path"] in seen:
            raise AdapterError(f"image listed twice: {r['relative_path']}")
        if not (images / r["relative_path"]).is_file():
            raise AdapterError(f"listed image missing on disk: {r['relative_path']}")
        seen.add(r["relative_path"])
        per_class[r["class_name"]] += 1
        animals.add(r["animal_id"])
    on_disk = {p.relative_to(images).as_posix() for p in images.rglob("*") if p.is_file()}
    if on_disk != seen:
        raise AdapterError(f"{len(on_disk - seen)} image(s) on disk without a metadata row, e.g. {sorted(on_disk - seen)[:2]}")
    want = {str(k): int(v) for k, v in (a.get("expected_counts") or {}).items()}
    if want and dict(per_class) != want:
        raise AdapterError(f"images per class {dict(per_class)} differ from adapter_args.expected_counts {want}")
    if a.get("expected_animals") is not None and len(animals) != int(a["expected_animals"]):
        raise AdapterError(f"{len(animals)} animals, adapter_args.expected_animals is {a['expected_animals']}")
    if a.get("folds"):
        ctx.stats.update({f"fold_class_id:{k}={v}": 1 for k, v in check_folds(root / a["folds"], rows).items()})
    level, min_px = int(a.get("scale_bar_level", 30)), int(a.get("scale_bar_min_px", 100))
    for r in rows:
        rel = (images / r["relative_path"]).relative_to(ctx.raw).as_posix()
        if not ctx.usable("train"):                       # no official split: everything is 'train'
            continue
        g = ctx.group(rel)
        if g != r["animal_id"]:
            raise AdapterError(f"group_from gave {g!r} for {rel}, expected {r['animal_id']!r}")
        path = images / r["relative_path"]
        with Image.open(path) as im:
            size = list(im.size)
        bar = scale_bar(path, level, min_px)
        ctx.stats[f"scale_bar:{bar}"] += 1
        ctx.stats[f"size:{size[0]}x{size[1]}"] += 1
        yield ctx.record(path, rel, "train", r, labels=[lv[r["class_name"]]], size=size, group_override=r["animal_id"],
                         animal_id=r["animal_id"], data_batch=r["data_batch"], scale_bar=bar)
