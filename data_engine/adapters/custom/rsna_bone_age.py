"""RSNA Pediatric Bone Age 2017 adapter (registry entry rsna_bone_age_2017, download_group rsna_bone_age).

Layout (verified 2026-11-27 on the two registered RSNA S3 zips; the training zip's central directory was read before the
download: 12,611 files, all boneage-training-dataset/<id>.png, no validation- or test-named member):
  <raw>/boneage-training-dataset/<id>.png   12,611 8-bit grey PNGs (mode L), 521-3,001 x 640-2,989 px, ids 1377-15610
  <raw>/train.csv                           the training annotations zip's one file: columns id, boneage, male; 12,611 rows,
                                            one per PNG (same id set), boneage = integer months 1-228 (the dataset
                                            description's 'Maximum Value: 216' is exceeded by a few rows: they fall in '192+')
The validation zip and the 200 test images were never fetched. If a validation- or test-named file or folder is ever in the
raw dir, the adapter raises before anything is listed (name check on the raw root only). Every image is official 'train',
decided before any file is opened.

Label (adapter_args.bins): the bone age in months, mapped to its two-year bin (inclusive month ranges; the bins must cover
0-10000 without gaps or overlaps and name exactly the registry natives). A row whose boneage is not a non-negative integer,
an id without its PNG or a PNG without its row raises; so does a row count other than expected_records. The 'male' column is
never read into a record. Measured 2026-11-27: 0-23 91, 24-47 406, 48-71 835, 72-95 1,616, 96-119 1,340, 120-143 2,875,
144-167 3,347, 168-191 1,583, 192+ 518.

Groups (split.group_key image: no patient id is released): near-duplicate clusters, union-find over long-hash pairs within
near_dup_max_dist (data_engine.adapters.custom.longhash_groups; hashes cached in <raw>/_derived/long_hashes.json).
Calibrated 2026-11-27 on the 12,611 training images: nearest-neighbour distances form one mode from 0.154 to 0.45 (median
0.34); there is no low-distance cluster of re-exported copies. The 13 pairs below 0.20 were inspected: different children
(other sex, or bone ages 6-51 months apart, other hand position and technologist marker). near_dup_max_dist 0.12 therefore
links nothing today (every image is its own group) and would group a re-export of one radiograph. Repeat studies of one
child taken months apart look like different images and cannot be linked without patient ids (registry split.notes).
Holdout: core's group hash keyed by the download group.
"""
from __future__ import annotations

import csv
import re
from collections import Counter
from pathlib import Path
from typing import Iterator

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.custom.longhash_groups import link_pairs, long_hashes, union_groups
from data_engine.guard import assert_not_quarantined

ID = re.compile(r"^[1-9]\d*$")
NEVER = re.compile(r"valid|test", re.I)          # official validation / test material: never fetched, never listed


def bin_table(bins: dict) -> list[tuple[int, int, str]]:
    """[(lo, hi, native)] sorted, checked to tile 0..max without gaps or overlaps."""
    out = sorted((int(lo), int(hi), str(n)) for n, (lo, hi) in bins.items())
    if not out or out[0][0] != 0:
        raise AdapterError("rsna_bone_age: bins must start at 0 months")
    for (lo, hi, _), (lo2, _, _) in zip(out, out[1:]):
        if lo2 != hi + 1 or hi < lo:
            raise AdapterError(f"rsna_bone_age: bins leave a gap or overlap at {hi}/{lo2}")
    return out


def to_bin(months: int, table: list[tuple[int, int, str]]) -> str:
    for lo, hi, native in table:
        if lo <= months <= hi:
            return native
    raise AdapterError(f"rsna_bone_age: bone age {months} months is outside every bin")


def read_labels(path: Path, label_column: str) -> dict[str, int]:
    """{id: bone age in months} from the training annotation CSV; only the id and label columns are read."""
    out = {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            i, v = str(row["id"]).strip(), str(row[label_column]).strip()
            if not ID.match(i) or i in out:
                raise AdapterError(f"rsna_bone_age: bad or repeated id {i!r} in {path.name}")
            if not v.isdigit():
                raise AdapterError(f"rsna_bone_age: {label_column} {v!r} of id {i} is not a non-negative integer")
            out[i] = int(v)
    return out


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    bad = sorted(p.name for p in ctx.raw.iterdir() if NEVER.search(p.name)) if ctx.raw.is_dir() else []
    if bad:                                      # names only: such a file or folder is never listed or opened
        raise AdapterError(f"rsna_bone_age: validation/test material on disk: {bad} (it must never be fetched)")
    if not ctx.usable("train"):                  # every image is official train, decided before any file is opened
        return
    table = bin_table(a["bins"])
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    if {n for _, _, n in table} != natives:
        raise AdapterError("rsna_bone_age: adapter_args.bins must name exactly the registry natives")
    labels = read_labels(ctx.raw / a["label_csv"], a.get("label_column", "boneage"))
    img_dir = ctx.raw / a["images"]
    files = {}
    for p in sorted(img_dir.iterdir()):
        if p.suffix != ".png" or not ID.match(p.stem):
            raise AdapterError(f"rsna_bone_age: unexpected file {p}")
        files[p.stem] = p
    if set(files) != set(labels):
        raise AdapterError(f"rsna_bone_age: {len(set(labels) - set(files))} CSV ids without a PNG, "
                           f"{len(set(files) - set(labels))} PNGs without a CSV row")
    if len(files) != int(a["expected_records"]):
        raise AdapterError(f"rsna_bone_age: {len(files)} images, expected {a['expected_records']}")
    rel = {i: p.relative_to(ctx.raw).as_posix() for i, p in files.items()}
    hashes = long_hashes({rel[i]: p for i, p in files.items()}, ctx.raw / "_derived" / "long_hashes.json",
                         int(a.get("workers", 6)))
    pairs = link_pairs(hashes, float(a["near_dup_max_dist"]))
    groups = union_groups(hashes, pairs)
    sizes = Counter(groups.values())
    ctx.stats["near_dup_pairs"] += len(pairs)
    ctx.stats["groups"] += len(sizes)
    ctx.stats["images_in_shared_groups"] += sum(k for k in sizes.values() if k > 1)
    for i in sorted(files, key=int):
        native = to_bin(labels[i], table)
        ctx.stats[f"records:{native}"] += 1
        yield ctx.record(files[i], rel[i], "train", labels=[native], group_override=groups[rel[i]],
                         bone_age_months=labels[i])
