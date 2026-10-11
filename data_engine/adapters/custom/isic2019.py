"""ISIC 2019 Training adapter (registry entry isic2019, download_group isic2019).

Layout (verified 2026-10-04, training files only): ISIC_2019_Training_Input/ holds 25,331 JPEGs named <image>.jpg (2,074
of them end in '_downsampled'), plus ATTRIBUTION.txt and LICENSE.txt. _downloads/ holds
ISIC_2019_Training_GroundTruth.csv, with header 'image,MEL,NV,BCC,AK,BKL,DF,VASC,SCC,UNK' and one-hot cells '1.0' / '0.0'
(exactly one '1.0' per row, UNK never set). It also holds ISIC_2019_Training_Metadata.csv, with header
'image,age_approx,anatom_site_general,lesion_id,sex'. Both tables name exactly the 25,331 image files. The generic csv
adapter reads one table and cannot group by a column of another, hence this module.

Splits: only the official training split is on disk (the official test split is never downloaded), so every item is
official 'train'. split_from is omitted, and ctx.usable is called before the image path is used. No image is opened.

Labels: the registry column (label_cols, verbatim natives MEL ... SCC) whose cell is '1.0'. Rows with no positive
registry column (UNK) or with several are skipped and counted; this release has none.

Groups: split.group_key is case_id, the metadata lesion_id (11,847 lesions: BCN_ 12,413 images, HAM_ 10,015, MSK4_ 819).
The 2,084 rows with an empty lesion_id are ISIC Archive images and are grouped by their ISIC id with '_downsampled'
stripped. A single-image lesion whose prefix is in id_group_prefixes (MSK4) is also keyed by its ISIC id. A group of one
image is the same group under either key, so this changes no grouping within this entry.

Holdout: the train/holdout slice is core's group hash keyed by holdout_namespace 'isic' (holdout_split, shared with
isic2016_task1_3 and isic2016_task2b), not by this entry's id. Every ISIC entry that hashes the same key under that
namespace and holdout_frac therefore puts the image on the same side. The overlaps on disk (training file names,
2026-10-04) are:
  - 859 isic2016 training ids (all with an empty lesion_id here, so keyed 'ISIC_<id>' as there);
  - 2,593 isic2018_task1_2 training ids (1,885 empty lesion_id + 708 MSK4, of which 678 are single-image lesions keyed by
    ISIC id; 30 sit in 15 multi-image MSK4 lesions and keep the lesion key). Measured 2026-10-04: 4 of those 30 are on
    the holdout here but on train in isic2018_task1_2, which keys them by ISIC id: ISIC_0013492 and ISIC_0014178
    (MSK4_0010006), ISIC_0013813 (MSK4_0010019) and ISIC_0014238 (MSK4_0010031). The two entries agree only if
    isic2018_task1_2 keys those 30 images by these lesion ids;
  - all 10,015 isic2018_task3 training ids (HAM_; lesion_ids identical to ISIC2018_Task3_Training_LesionGroupings.csv).
    That entry keys them by lesion_id under the same namespace, so all 10,015 fall on the same side (adapter outputs
    compared 2026-10-04; the 859 shared isic2016 ids, task2b's being a subset, agree as well).

exclude_id_files (optional): text files (absolute, or relative to the raw dir) listing one ISIC id per line. Listed ids,
compared without '_downsampled', are skipped before their files are used. The registry's split.notes ask for this, for
ids that sit in another ISIC challenge's official test split.
"""
from __future__ import annotations

import csv
import re
from collections import Counter
from pathlib import Path
from typing import Iterator

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.custom.isic2016_task2b import holdout_split     # one holdout definition for all ISIC entries

TRUE_CELLS = {"1", "1.0"}


def isic_id(name: str) -> str:
    """'ISIC_0000017_downsampled' -> 'ISIC_0000017' (the id other ISIC challenges use for the same image)."""
    return re.sub(r"_downsampled$", "", name.strip())


def read_table(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def lesion_groups(meta_rows: list[dict], image_col: str, group_col: str, id_prefixes: set[str]) -> dict[str, str]:
    """{image name: group}. The group is the lesion id. Rows with no lesion id, and single-image lesions with a prefix in
    id_prefixes, are keyed by their ISIC id."""
    sizes = Counter((r.get(group_col) or "").strip() for r in meta_rows)
    out: dict[str, str] = {}
    for r in meta_rows:
        name, les = r[image_col].strip(), (r.get(group_col) or "").strip()
        by_id = not les or (sizes[les] == 1 and les.split("_")[0] in id_prefixes)
        out[name] = isic_id(name) if by_id else les
    return out


def excluded_ids(ctx: Context) -> set[str]:
    out: set[str] = set()
    for f in ctx.args.get("exclude_id_files") or []:
        p = Path(f) if Path(f).is_absolute() else ctx.raw / f
        if not p.exists():
            raise AdapterError(f"isic2019: exclude_id_files entry {p} does not exist")
        out |= {isic_id(t) for t in p.read_text().split() if t.strip()}
    return out


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    image_col = a.get("image_col", "image")
    label_cols = list(a["label_cols"])
    prefix = a.get("image_root", "ISIC_2019_Training_Input")
    suffix = a.get("image_suffix", ".jpg")
    meta = read_table(ctx.raw / a["meta_table"])
    groups = lesion_groups(meta, image_col, a.get("group_col", "lesion_id"), set(a.get("id_group_prefixes") or []))
    exclude = excluded_ids(ctx)
    present = {p.name for p in (ctx.raw / prefix).iterdir()}
    for row in read_table(ctx.raw / a["table"]):
        name = row[image_col].strip()
        rel = f"{prefix}/{name}{suffix}"
        split = ctx.official_split(rel, row)
        if not ctx.usable(split):                       # decided before any file of the item is used
            continue
        if isic_id(name) in exclude:
            ctx.stats["skip:excluded_id"] += 1
            continue
        hot = [c for c in label_cols if str(row.get(c, "")).strip() in TRUE_CELLS]
        if len(hot) != 1:
            ctx.stats["skip:no_registry_label" if not hot else "skip:several_labels"] += 1
            continue
        label = ctx.map_value(hot[0])
        if label is None:
            continue
        if name not in groups:
            ctx.stats["skip:no_metadata_row"] += 1
            continue
        if f"{name}{suffix}" not in present:
            ctx.stats["skip:missing_image"] += 1
            continue
        rec = ctx.record(ctx.raw / rel, rel, split, row=row, labels=[label], group_override=groups[name])
        rec["split"] = holdout_split(ctx, rec["group"])
        yield rec
