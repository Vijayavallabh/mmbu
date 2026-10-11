"""GastroVision adapter (registry entry gastrovision, download_group gastrovision).

Layout (OSF 84e7f Gastrovision.zip + the GitHub Split files, verified 2026-10-04): <raw>/Gastrovision/<Class>/<name>.jpg
holds 8,000 JPEGs in 27 class folders whose names equal the registry natives and the 'Class' column of
GastroVision_metadata.csv. Three stray .DS_Store files are ignored by the image walk. The authors' split lists were
fetched to <raw>/_downloads/train.csv (4,757 rows) and validate.csv (1,587 rows), columns Filename,Class. Split/test.csv
was never fetched.

Splits: file names are NOT unique across class folders. 27 JPEG names, e.g. 100H0001.jpg, occur in several folders
(distinct images: no two train/val copies are byte-identical), and train.csv lists 19 of them under several classes. An item's split is therefore looked up by its (class folder, file
name) pair. Matching on base names alone, as the generic `split_from: lists` does, would mark 7 official-test images as
train/val. That reader also expects whitespace-separated names and cannot parse 'Filename,Class' rows.
  - A pair on train.csv / validate.csv takes that split. A pair on both lists would be 'unknown' and skipped (none is).
  - The 5 classes that the paper's 22-class split leaves out (`unsplit_classes`: Angiectasia 17, Erythema 15,
    Esophageal varices 7, Resection margins 25, Ulcer 6 = 70 images) are in no official split. They go to
    `unsplit_split` (train, per registry split.notes). No pair of these classes is on either list.
  - Every other image of the 22 split classes is official test: 1,586 images, equal to the size of test.csv. It is
    skipped before any of its bytes is read.

Labels: the class folder name, which equals the CSV Class of every listed pair (checked 2026-10-04).
Groups: registry group_key 'image'. File names are UUIDs and no patient ids exist, so the group is the relpath.
"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Iterator

from data_engine.adapters.core import AdapterError, Context, walk_images


def read_pairs(path: Path) -> set[tuple[str, str]]:
    """Split list 'Filename,Class' -> {(class, file name)}."""
    with open(path, newline="", encoding="utf-8-sig") as fh:
        return {(row["Class"].strip(), row["Filename"].strip()) for row in csv.DictReader(fh)
                if (row.get("Filename") or "").strip()}


def split_index(ctx: Context) -> dict[tuple[str, str], str]:
    out: dict[tuple[str, str], str] = {}
    for split, rel in (ctx.args.get("split_csvs") or {}).items():
        if split == "test":
            raise AdapterError("gastrovision: the official test list is never read")
        for pair in read_pairs(ctx.raw / rel):
            out[pair] = split if out.get(pair, split) == split else "unknown"     # on two lists: never guessed
    if not out:
        raise AdapterError("gastrovision: adapter_args.split_csvs gave no (class, file) pairs")
    return out


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    prefix = a.get("root", "Gastrovision")
    root = ctx.raw / prefix
    split_of = split_index(ctx)
    unsplit = set(a.get("unsplit_classes") or [])
    listed = unsplit & {cls for cls, _ in split_of}
    if listed:
        raise AdapterError(f"gastrovision: unsplit_classes appear on a split list: {sorted(listed)}")
    for rel_in in walk_images(root):
        parts = Path(rel_in).parts
        if len(parts) != 2:
            ctx.stats["skip:not_in_a_class_folder"] += 1
            continue
        cls, name = parts
        split = split_of.get((cls, name)) or (a.get("unsplit_split", "train") if cls in unsplit else "test")
        if not ctx.usable(split):                    # decided from the folder and the lists; test bytes are never read
            continue
        label = ctx.map_value(cls)
        if label is None:
            continue
        if cls in unsplit:
            ctx.stats["unsplit_class_items"] += 1
        yield ctx.record(root / rel_in, f"{prefix}/{rel_in}", split, labels=[label])
