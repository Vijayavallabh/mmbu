"""Osteosarcoma-Tumor-Assessment adapter (registry entry osteosarcoma_tumor_assessment; the download group is the entry
id).

Layout (received 2026-11-01 by data_engine.download: the TCIA Faspex public package 752 through fetchers.aspera_fetch,
fetch_config include mode = every file of the package, and the label table through the entry's http ref; every file
matched the package's md5 list):
  <raw>/_downloads/ML_Features_1144.csv   the label table (adapter_args.label_table; 880,995 bytes, CRLF, ASCII, no BOM):
                                          1,144 rows x 69 columns: an unnamed row index, 'image.name', 66 feature and
                                          index columns ('X.x', 'Blue.count', ..., 'Texture_Variance_3_90') and
                                          'classification'
  <raw>/_fetch/aspera/                    the package tree (adapter_args.root)
    Osteosarcoma-UT.sums                  md5 list of the package's 1,167 data files (download check only)
    Training-Set-<k>/set<N>/<tile>.jpg    k = 1 (set1-11, 547 tiles) or 2 (set1-12, 597 tiles): 1,144 RGB baseline JPEGs
                                          of 1024 x 1024 px with a JFIF header only
    Training-Set-<k>/set<N>/PathologistValidation.csv   the set folder's annotation csv (adapter_args.annotation_csv;
                                          no header, rows '<image name>.jpg,<value>')
    .aspera_done, Training-Set-<k>/set<N>/.aspera_done  fetcher markers (ignored)
  <tile> = '<patient>-[<part>-]<slide>-<x>-<y>' (TILE): the patient (Case-3, Case-4, Case-48 or P9), a part token
  (Case-48 only: 'P5'), the slide token and the tile's top-left corner in the slide's 10x pixel frame, e.g.
  Case-3-A10-17206-19249, Case-48-P5-C13-35786-2519, P9-B11-21394-5645. Set folders 3, 6 and 10 of both training folders
  hold tiles of two patients, so the patient is read from the file name, never from the folder. The release has no
  official split and no test material: both folders are training sets.

Checks, on file names and sizes alone and before any record is yielded: tiles are the '<tile>.jpg' files directly in a
'Training-Set-<k>/set<N>' folder. A JPG elsewhere (skip:unexpected_folder), with another name (skip:unexpected_name) or
empty (skip:empty_file, an interrupted transfer) is skipped and counted; a tile name found in two folders raises; and
when adapter_args.expected_tiles is given the tile count must equal it, so a partial or changed raw copy never becomes
a record set (AdapterError).

Labels: the label table's adapter_args.label_col ('classification') value of the tile's row, through label_values,
whose non-null values must be exactly the registry natives (the verbatim table strings). 'viable: non-viable' (53
tiles: tiles of mixed viable and non-viable tumour) maps to null: the tile is dropped and counted
(skip:label_value:viable: non-viable), never merged into a class. A value outside label_values is counted as
unknown_label:<value> and skipped (data_engine.adapters.check fails on it).
  Row to tile: the row's adapter_args.name_col ('image.name') value normalised by tile_key (spaces around a hyphen
  removed, other spaces become hyphens, a trailing '.jpg' dropped: 'Case 48 - P5 C13-35786-2519' ->
  'Case-48-P5-C13-35786-2519') must equal the tile's file stem. Two rows naming one tile raise; a tile without a row is
  skipped (skip:not_in_label_table); rows without a tile are counted (table_rows_without_tile).
  Cross-check: the tile's set-folder annotation csv must give the same single value as the table, else the tile is
  skipped (skip:annotation_csv_disagrees). A tile missing from its folder's csv (annotation_csv_missing_tile), names in
  a csv that match no tile of its folder (annotation_names_without_tile) and exact repeats of a csv row
  (annotation_rows_repeated) are counted. On the 2026-11-01 download all 1,144 tiles agree; every Training-Set-2 csv
  holds one 'zannotated,Non-Tumor' row that names no file (twice in set9 and set12), and four csvs list their rows
  more than once (Training-Set-1 set2 three times, set8 twice; Training-Set-2 set9 and set12 twice).

Split: no official split (registry split.official none), so every tile is official 'train' (core split_default);
ctx.usable() is called before a tile's annotation csv or image is read.

Groups and holdout: the group is the patient token of the file name (TILE). adapter_args.group_from must give the same
token, else AdapterError, so a changed group_from can neither turn the patient holdout into a per-image one nor split
the mixed set folders. Core's group-hash slice is replaced by a whole-patient holdout with class coverage: patients are
taken in core's hash order (sha1('<download_group>::<patient>'), the ordering behind Context.assign: P9 0.1085,
Case-48 0.2202, Case-3 0.5536, Case-4 0.7389), and the first adapter_args.holdout_patients of them are held out whose
own records hold at least adapter_args.holdout_min_per_class records of every native while the patients left for
training keep at least that many of every native too. On the download P9 holds only Non-Tumor tiles (so the hash
slice, which would hold out P9 alone, gives a one-class holdout), Case-48 only 2 Non-Viable-Tumor tiles and Case-3 only
3 Viable tiles, so Case-4 is held out (registry adapter_args.holdout). holdout_patients 0 trains on every patient; too
few qualifying patients raise, and holdout_frac (core's slice) is refused so the two rules cannot be confused. No other
registry entry holds these patients, so there is no holdout_namespace.

Overlapping tiles: 71 pairs of tiles of one slide overlap (the x-y of the names are top-left corners in the tile's own
pixel frame: in four pairs checked, the shared regions correlate at 0.986-0.999). Each pair lies within one patient, so
no overlap crosses the holdout. Five pairs carry different values (three of them involve the dropped mixed value, the
other two overlap by 4-5% of the tile); every tile is kept.
"""
from __future__ import annotations

import csv
import hashlib
import os
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterator

from PIL import Image

from data_engine.adapters.core import AdapterError, Context
from data_engine.guard import assert_not_quarantined

NAME = "osteosarcoma_tumor_assessment"
DEFAULT_ROOT = "_fetch/aspera"
ANNOTATION_CSV = "PathologistValidation.csv"
FOLDER = re.compile(r"^Training-Set-\d+/set\d+$")
TILE = re.compile(r"^(?P<patient>Case-\d+|P\d+)-(?:P\d+-)?[A-Z]+\d+-\d+-\d+\.jpg$")


def tile_key(name: str) -> str:
    """A label-table or annotation-csv image name -> the tile's file stem."""
    s = name.strip()
    if s.lower().endswith(".jpg"):
        s = s[:-4]
    return re.sub(r"\s+", "-", re.sub(r"\s*-\s*", "-", s.strip()))


def list_tiles(root: Path, stats: Counter) -> dict[str, str]:
    """{tile stem: path relative to root} from names and sizes only (no file is opened)."""
    out: dict[str, str] = {}
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        folder = Path(dirpath).relative_to(root).as_posix()
        for fn in sorted(filenames):
            if not fn.lower().endswith(".jpg"):
                continue                  # the .sums, the annotation csvs, fetcher markers and partial transfers
            if not FOLDER.match(folder):
                stats["skip:unexpected_folder"] += 1
                continue
            if not TILE.match(fn):
                stats["skip:unexpected_name"] += 1
                continue
            if os.stat(os.path.join(dirpath, fn)).st_size == 0:
                stats["skip:empty_file"] += 1
                continue
            stem = fn[:-4]
            if stem in out:
                raise AdapterError(f"{NAME}: tile {stem} is in two folders ({out[stem]} and {folder}/{fn})")
            out[stem] = f"{folder}/{fn}"
    return out


def read_label_table(path: Path, name_col: str, label_col: str) -> dict[str, str]:
    """{tile stem: label value} of the label table; two rows naming one tile raise."""
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        missing = [c for c in (name_col, label_col) if c not in (reader.fieldnames or [])]
        if missing:
            raise AdapterError(f"{NAME}: {path.name} has no column(s) {missing}")
        out: dict[str, str] = {}
        for row in reader:
            key = tile_key(row[name_col] or "")
            if not key or key in out:
                raise AdapterError(f"{NAME}: {path.name}: {'an empty' if not key else 'a repeated'} image name "
                                   f"{row[name_col]!r}")
            out[key] = (row[label_col] or "").strip()
    return out


def read_annotations(path: Path) -> tuple[dict[str, set[str]], int]:
    """({tile stem: values}, exact repeats of a row) of one set folder's annotation csv (no header)."""
    values: dict[str, set[str]] = defaultdict(set)
    rows: Counter = Counter()
    with open(path, newline="", encoding="utf-8-sig") as f:
        for row in csv.reader(f):
            cells = [c.strip() for c in row]
            if not any(cells):
                continue
            if len(cells) < 2 or not cells[0] or any(cells[2:]):
                raise AdapterError(f"{NAME}: {path}: unexpected row {row!r}")
            key = tile_key(cells[0])
            rows[(key, cells[1])] += 1
            values[key].add(cells[1])
    return dict(values), sum(n - 1 for n in rows.values())


def patient_order(key: str, patients) -> list[str]:
    """Patients in core's group-hash order: sha1('<key>::<patient>'), the ordering behind Context.assign."""
    return sorted(patients, key=lambda g: (int(hashlib.sha1(f"{key}::{g}".encode()).hexdigest()[:8], 16), g))


def holdout_patients(counts: dict[str, Counter], natives: list[str], key: str, n: int, min_per_class: int) -> list[str]:
    """The first n patients in hash order whose own records hold >= min_per_class records of every native while the
    patients left for training keep >= min_per_class of every native. Fewer than n such patients raise."""
    if n <= 0:
        return []
    total = sum(counts.values(), Counter())
    chosen: list[str] = []
    for g in patient_order(key, counts):
        rest = total - sum((counts[c] for c in [*chosen, g]), Counter())
        if all(counts[g][lab] >= min_per_class and rest[lab] >= min_per_class for lab in natives):
            chosen.append(g)
            if len(chosen) == n:
                return chosen
    per = {g: {lab: counts[g][lab] for lab in natives} for g in patient_order(key, counts)}
    raise AdapterError(f"{NAME}: only {len(chosen)} of {n} patients can be held out with >= {min_per_class} records "
                       f"of every class on both sides ({per}); set adapter_args.holdout_patients 0 to train on all")


def _label_values(ctx: Context, natives: list[str]) -> None:
    values = ctx.args.get("label_values") or {}
    if {v for v in values.values() if v is not None} != set(natives):
        raise AdapterError(f"{NAME}: label_values {values} must map onto exactly the natives {natives}")


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    if "holdout_frac" in a:
        raise AdapterError(f"{NAME}: holdout_frac is not used; whole patients are held out by holdout_patients and "
                           "holdout_min_per_class")
    n_hold = int(a.get("holdout_patients", -1))
    if n_hold < 0 or (n_hold and "holdout_min_per_class" not in a):
        raise AdapterError(f"{NAME}: adapter_args.holdout_patients (0 = no holdout) and, above 0, "
                           "holdout_min_per_class are required")
    natives = sorted(lab["native"] for lab in ctx.entry["labels"])
    _label_values(ctx, natives)
    assert_not_quarantined(ctx.raw)
    top = a.get("root", DEFAULT_ROOT)
    root = ctx.raw / top
    table_path = ctx.raw / a["label_table"]
    assert_not_quarantined(table_path)
    if not table_path.is_file():
        raise AdapterError(f"{NAME}: label table {table_path} is missing")
    table = read_label_table(table_path, a.get("name_col", "image.name"), a.get("label_col", "classification"))
    tiles = list_tiles(root, ctx.stats) if root.is_dir() else {}
    expected = a.get("expected_tiles")
    if expected is not None and len(tiles) != int(expected):
        raise AdapterError(f"{NAME}: {len(tiles)} tiles under {root}, expected {expected} (partial or changed raw copy?)")
    ctx.stats["table_rows_without_tile"] = len(set(table) - set(tiles))
    csv_name = a.get("annotation_csv", ANNOTATION_CSV)
    folders: dict[str, set[str]] = defaultdict(set)
    for stem, rel_in in tiles.items():
        folders[rel_in.rsplit("/", 1)[0]].add(stem)
    annotations: dict[str, dict[str, set[str]] | None] = {}

    def folder_annotations(folder: str) -> dict[str, set[str]] | None:
        if folder not in annotations:
            p = root / folder / csv_name
            if not p.is_file():
                ctx.stats[f"annotation_csv_missing:{folder}"] += 1
                annotations[folder] = None
            else:
                values, repeated = read_annotations(p)
                ctx.stats["annotation_rows_repeated"] += repeated
                ctx.stats["annotation_names_without_tile"] += len(set(values) - folders[folder])
                annotations[folder] = values
        return annotations[folder]

    plan = []
    for stem, rel_in in sorted(tiles.items(), key=lambda t: t[1]):
        rel = f"{top}/{rel_in}"
        split = ctx.official_split(rel)                # no official split: 'train' (split_default)
        if not ctx.usable(split):
            continue
        value = table.get(stem)
        if value is None:
            ctx.stats["skip:not_in_label_table"] += 1
            continue
        ann = folder_annotations(rel_in.rsplit("/", 1)[0])
        if ann is not None:
            got = ann.get(stem)
            if got is None:
                ctx.stats["annotation_csv_missing_tile"] += 1
            elif got != {value}:
                ctx.stats["skip:annotation_csv_disagrees"] += 1
                continue
        label = ctx.map_value(value)
        if label is None:
            ctx.stats[f"skip:label_value:{value}"] += 1
            continue
        if label not in natives:
            ctx.stats[f"unknown_label:{value}"] += 1
            continue
        patient = TILE.match(Path(rel_in).name)["patient"]
        if ctx.group(rel) != patient:                  # group_from must give the patient, else the holdout splits nothing
            raise AdapterError(f"{NAME}: adapter_args.group_from gives {ctx.group(rel)!r} for {rel}, not the patient "
                               f"{patient!r}")
        plan.append((rel, split, label, patient))
    counts: dict[str, Counter] = defaultdict(Counter)
    for _, _, label, g in plan:
        counts[g][label] += 1
    key = (ctx.entry.get("source") or {}).get("download_group") or ctx.entry["id"]
    held = set(holdout_patients(counts, natives, key, n_hold, int(a.get("holdout_min_per_class", 0))))
    for g in sorted(held):
        ctx.stats[f"holdout_patient:{g}"] = 1
    for rel, split, label, g in plan:
        img = ctx.raw / rel
        with Image.open(img) as im:
            size = list(im.size)
            ctx.stats[f"image:{im.mode}:{size[0]}x{size[1]}"] += 1
        rec = ctx.record(img, rel, split, labels=[label], size=size, group_override=g)
        rec["split"] = "holdout" if g in held else "train"
        yield rec
