"""CT KIDNEY DATASET adapter (registry ct_kidney_islam2022; download_group ct_kidney_islam2022).

Layout (verified 2026-11-26; Kaggle record nazmul0087/ct-kidney-dataset-normal-cyst-tumor-and-stone v1 through
data_engine.download -> fetchers.kaggle_fetch) under <raw>/_fetch/kaggle/:
  CT-KIDNEY-DATASET-Normal-Cyst-Tumor-Stone/CT-KIDNEY-DATASET-Normal-Cyst-Tumor-Stone/{Cyst,Normal,Stone,Tumor}/
      '<Class>- (<n>).jpg', n = 1..count without gaps (3,709 / 5,077 / 1,377 / 2,283); 8-bit RGB JPEGs whose three
      channels are equal on every pixel of every image (checked on all 12,446: no coloured ROI mark survives), 512 x 512
      or wider PACS exports (e.g. 808 x 654).
  kidneyData.csv   one row per image (image_id '<Class>- (<n>)', Class): a cross-check only, never a label source.
Labels: the class folder (adapter_args.folder_labels), which must equal the file-name prefix and the CSV Class; any
other folder, an unparsed name, a count that differs from adapter_args.expected_counts or a CSV conflict raises.
Splits: no official split, so every image is official 'train' (nothing is test material).
Groups (split.group_key patient_proxy): slice runs. Within each class folder, sorted by n, a new run starts where the
byte sizes of n and n+1 differ by more than run_break_rel_size of their mean (the gap of the bimodal neighbour-size
distribution). run_pixel_check: a break whose two images have a long-hash distance <= run_merge_max_dist (as close as
within-run neighbours) is merged back; only the break pairs are hashed. group = '<Class>/run<first n of the run>'.
holdout_frac 0 (registry decision 2026-10-31: no patient ids, so no MSV-ID items from this entry): every run is train.
With holdout_frac > 0, neighbour_buffer k keeps the k runs before and after each held-out run (same folder) out of
training as well (skipped, counted).
Records: labels [class], size, slice_n (n) and run (the group); one record per image (neighbouring slices are
near-duplicates: downstream sampling is class-uniform and capped by its quota).
"""
from __future__ import annotations

import csv
import re
from collections import Counter
from pathlib import Path
from typing import Iterator

from PIL import Image

from data_engine.adapters.core import AdapterError, Context
from data_engine.guard import assert_not_quarantined

FILE = re.compile(r"^(?P<cls>Cyst|Normal|Stone|Tumor)- \((?P<n>\d+)\)\.jpg$")


def runs_from_sizes(sizes: list[int], rel_break: float) -> list[int]:
    """Indices (into the n-sorted list) where a new run starts, from the neighbour byte-size rule (0 always)."""
    starts = [0]
    for i in range(1, len(sizes)):
        a, b = sizes[i - 1], sizes[i]
        if abs(a - b) / ((a + b) / 2.0) > rel_break:
            starts.append(i)
    return starts


def merge_breaks(starts: list[int], paths: list[Path], max_dist: float, stats: Counter) -> list[int]:
    """Drop a run break whose two neighbouring images are as close as within-run neighbours (long-hash distance)."""
    if max_dist <= 0:
        return starts
    from data_engine.decontam.hashing import long_hash
    keep = [0]
    for i in starts[1:]:
        with Image.open(paths[i - 1]) as a, Image.open(paths[i]) as b:
            d = float((long_hash(a) != long_hash(b)).mean())
        if d <= max_dist:
            stats["run_breaks_merged"] += 1
        else:
            keep.append(i)
    return keep


def csv_classes(path: Path) -> dict[str, str]:
    out = {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            out[row["image_id"].strip()] = row["Class"].strip()
    return out


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    root = ctx.raw / a["root"]
    folders = a["folder_labels"]
    expected = {str(k): int(v) for k, v in (a.get("expected_counts") or {}).items()}
    found = sorted(p.name for p in root.iterdir() if p.is_dir())
    if found != sorted(folders):
        raise AdapterError(f"ct_kidney: class folders {found} differ from adapter_args.folder_labels {sorted(folders)}")
    table = csv_classes(ctx.raw / a["csv"]) if a.get("csv") else None
    frac = float(a.get("holdout_frac", 0.08))
    buffer = int(a.get("neighbour_buffer", 0))
    for folder in sorted(folders):
        native = folders[folder]
        files: dict[int, Path] = {}
        for p in (root / folder).iterdir():
            m = FILE.match(p.name)
            if not m or m["cls"] != folder:
                raise AdapterError(f"ct_kidney: unexpected file {folder}/{p.name}")
            files[int(m["n"])] = p
        ns = sorted(files)
        if ns != list(range(1, len(ns) + 1)) or (folder in expected and len(ns) != expected[folder]):
            raise AdapterError(f"ct_kidney: {folder} holds {len(ns)} files (expected {expected.get(folder)}, 1..n)")
        if table is not None:
            bad = [n for n in ns if table.get(f"{folder}- ({n})") != folder]
            if bad:
                raise AdapterError(f"ct_kidney: kidneyData.csv disagrees with the folder for {len(bad)} {folder} files")
        paths = [files[n] for n in ns]
        starts = runs_from_sizes([p.stat().st_size for p in paths], float(a.get("run_break_rel_size", 0.12)))
        starts = merge_breaks(starts, paths, float(a.get("run_merge_max_dist", 0.15)), ctx.stats)
        bounds = starts + [len(ns)]
        groups = [f"{folder}/run{ns[bounds[k]]}" for k in range(len(starts))]
        ctx.stats[f"runs:{folder}"] += len(groups)
        sides = [ctx.assign(g) for g in groups]
        blocked = set()
        if frac > 0 and buffer:
            for k, s in enumerate(sides):
                if s == "holdout":
                    blocked |= {j for j in range(k - buffer, k + buffer + 1) if 0 <= j < len(sides) and sides[j] == "train"}
        for k, g in enumerate(groups):
            for i in range(bounds[k], bounds[k + 1]):
                n, path = ns[i], paths[i]
                rel = path.relative_to(ctx.raw).as_posix()
                split = ctx.official_split(rel)
                if not ctx.usable(split):
                    continue
                if k in blocked:
                    ctx.stats["skip:neighbour_buffer"] += 1
                    continue
                with Image.open(path) as im:
                    size = [int(im.size[0]), int(im.size[1])]
                yield ctx.record(path, rel, split, labels=[native], size=size, group_override=g, slice_n=n, run=g)
