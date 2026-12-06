"""Tang et al. 2019 amyloid-beta plaque tiles (Nat Commun 10:2173; data Zenodo doi:10.5281/zenodo.1470797, CC BY 4.0);
registry entry tang2019_amyloid_plaques, download_group tang2019_plaques.

Layout (central directory of Tiles.zip, read by HTTP range requests on 2026-12-04; only the members of
fetch_lists/tang2019_members.json are fetched, by range requests, and extracted into <raw>/):
  tiles/train.csv                                       the training tiles' expert labels (one row per tile)
  tiles/train/<WSI>/<WSI>_<row>_<col>_<k>.jpg           61,370 training tiles of 29 WSIs; 3,462 of them are the
  tiles/train/<WSI>/neg_<WSI>_<row>_<col>_<k>.jpg       IHC-negative tiles ('neg_')
The official validation set (tiles/validation/, 4 WSIs) and hold-out test set (tiles/hold-out/, 10 WSIs) and their CSVs
are never fetched; either folder on disk raises before anything is read.

Labels: the CSV columns named by adapter_args.classes (cored, diffuse, CAA) hold the expert's per-tile scores; a class
is present when its score exceeds adapter_args.threshold (0.99, the authors' rule: plaquebox notebook 2.1
'labels = raw_labels > 0.99'); scores are non-negative and may exceed 1. One record per tile with exactly one present class, labels [column name]; tiles with no
present class (negatives, 'not sure', 'flag') or with two or more are counted and skipped (one label per ungrounded row,
docs/compliance.md section 7). Group = WSI (holdout by case).

Checks before any record is yielded: no validation or hold-out folder; the WSI folders and per-WSI tile counts equal
adapter_args.wsi_tiles; every CSV row names exactly one tile on disk and every tile has exactly one row; the per-class
positive counts equal adapter_args.expected_positives (paper Table 2, training row); each image's size equals
adapter_args.expected_size.
"""
from __future__ import annotations

import csv
import re
from collections import Counter
from pathlib import Path
from typing import Iterator

from PIL import Image

from data_engine.adapters.core import AdapterError, Context

TILE = re.compile(r"^(?P<neg>neg_)?(?P<wsi>.+)_(?P<row>\d+)_(?P<col>\d+)_(?P<k>\d+)\.jpg$")
FORBIDDEN = ("validation", "hold-out", "holdout", "test")
IGNORED = {".DS_Store", "Thumbs.db"}


def present(row: dict, classes: list[str], threshold: float, where: str) -> list[str]:
    """The classes whose score in this CSV row exceeds the threshold. Scores must be finite and >= 0; they may exceed 1,
    because the floating-point labels sum the overlap fractions of every labelled box in the image (Wong et al. 2022,
    consensus-learning-paper data_prep.py constructFloatLabels; the plaquebox pipeline it extends)."""
    out = []
    for c in classes:
        raw = (row.get(c) or "").strip()
        try:
            v = float(raw)
        except ValueError:
            raise AdapterError(f"{where}: column {c!r} holds {raw!r}, not a number") from None
        if not (v >= 0.0 and v != float("inf")):
            raise AdapterError(f"{where}: column {c!r} = {v} is negative or not finite")
        if v > threshold:
            out.append(c)
    return out


def read_csv(path: Path, need: list[str]) -> list[dict]:
    if not path.is_file():
        raise AdapterError(f"label table {path} is missing (it is an include_from member)")
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    cols = set(rows[0]) if rows else set()
    missing = [c for c in need if c not in cols]
    if missing:
        raise AdapterError(f"{path.name}: columns {missing} missing (has {sorted(cols)})")
    return rows


def scan(ctx: Context) -> tuple[dict[str, Path], dict[str, str]]:
    """(tile base name -> path, tile base name -> WSI) of the training tiles after the layout and count checks."""
    a = ctx.args
    root = ctx.raw / str(a.get("root") or "tiles")
    if not root.is_dir():
        raise AdapterError(f"tang2019: {root} is missing (fetch the include_from members first)")
    for p in root.iterdir():
        if p.is_dir() and any(f in p.name.lower() for f in FORBIDDEN):
            raise AdapterError(f"tang2019: {p} is official validation or test material; it is never fetched")
    want = {str(k): int(v) for k, v in (a.get("wsi_tiles") or {}).items()}
    if not want:
        raise AdapterError("tang2019: adapter_args.wsi_tiles is empty")
    train = root / "train"
    if not train.is_dir():
        raise AdapterError(f"tang2019: {train} is missing")
    tiles, wsi_of, got = {}, {}, Counter()
    for d in sorted(train.iterdir()):
        if d.name in IGNORED or d.name.startswith("."):
            continue
        if not d.is_dir() or d.name not in want:
            raise AdapterError(f"tang2019: unexpected entry train/{d.name} (registered WSIs: {len(want)})")
        for f in sorted(d.iterdir()):
            if f.name in IGNORED or f.name.startswith("."):
                continue
            m = TILE.match(f.name)
            if not f.is_file() or not m or m["wsi"] != d.name:
                raise AdapterError(f"tang2019: unexpected file train/{d.name}/{f.name}")
            if f.name in tiles:
                raise AdapterError(f"tang2019: tile name {f.name} occurs twice")
            tiles[f.name], wsi_of[f.name] = f, d.name
            got[d.name] += 1
    if dict(got) != want:
        diff = {k: (got.get(k, 0), want.get(k, 0)) for k in sorted(set(got) | set(want)) if got.get(k, 0) != want.get(k, 0)}
        raise AdapterError(f"tang2019: per-WSI tile counts differ from the registry (got, registered): {diff}")
    return tiles, wsi_of


def iter_records(ctx: Context) -> Iterator[dict]:
    split = "train"                                  # the official training tiles only (registry split.official)
    if not ctx.usable(split):                        # before any file is read
        return
    a = ctx.args
    classes = [str(c) for c in a.get("classes") or []]
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    if not classes or set(classes) != natives:
        raise AdapterError(f"tang2019: adapter_args.classes {classes} must equal the registered natives {sorted(natives)}")
    threshold = float(a.get("threshold", 0.99))
    tiles, wsi_of = scan(ctx)
    root = ctx.raw / str(a.get("root") or "tiles")
    rows = read_csv(root / "train.csv", [str(a.get("name_column") or "imagename")] + classes)
    by_name, positives = {}, Counter()
    for i, row in enumerate(rows):
        name = Path((row[str(a.get("name_column") or "imagename")] or "").strip()).name
        if name not in tiles:
            raise AdapterError(f"tang2019: train.csv row {i + 2} names {name!r}, not a training tile on disk")
        if name in by_name:
            raise AdapterError(f"tang2019: train.csv names {name!r} twice")
        by_name[name] = present(row, classes, threshold, f"train.csv row {i + 2}")
        positives.update(by_name[name])
    if len(by_name) != len(tiles):
        raise AdapterError(f"tang2019: {len(tiles) - len(by_name)} training tiles have no train.csv row")
    want = {str(k): int(v) for k, v in (a.get("expected_positives") or {}).items()}
    if want and {c: positives.get(c, 0) for c in want} != want:
        raise AdapterError(f"tang2019: positive tiles per class {dict(positives)} differ from the registry {want}")
    size = tuple(a["expected_size"]) if a.get("expected_size") else None
    for name in sorted(tiles):
        cls = by_name[name]
        if len(cls) != 1:
            ctx.stats["skip:no_class" if not cls else "skip:multi_class"] += 1
            continue
        path = tiles[name]
        with Image.open(path) as im:
            got = im.size
        if size and got != size:
            raise AdapterError(f"tang2019: {name} is {got[0]}x{got[1]}, registered {size[0]}x{size[1]}")
        ctx.stats[f"class:{cls[0]}"] += 1
        yield ctx.record(path, f"train/{wsi_of[name]}/{name}", split, labels=[cls[0]], size=[int(got[0]), int(got[1])],
                         group_override=f"wsi_{wsi_of[name]}")
