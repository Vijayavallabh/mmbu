"""LBC Pap smear adapter, Hussain et al. 2019 (registry entry lbc_pap_smear_hussain2019, download_group
lbc_pap_smear_hussain2019).

Layout (verified 2026-10-04): the Mendeley V4 'Download All' zip is extracted into <raw>/ as four class folders named
by Bethesda category: 'Negative for Intraepithelial malignancy' (612 JPG plus Results.csv, a 5-row ImageJ ROI
measurement table, not labels), 'High squamous intra-epithelial lesion' (163), 'Low squamous intra-epithelial lesion'
(113) and 'Squamous cell carcinoma' (74). Every image is a 2048 x 1536 RGB JPEG named '<stem> (k).jpg'. The stems are
NL_<n>_, HSIL_<n>, LSIL_<n> and scc_<n>/SCC_<n>: 61 in all (43 NILM, 10 HSIL, 4 LSIL, 4 SCC). No two files are
byte-identical.

Labels: the leaf folder name, which is the registry native verbatim. The generic imagefolder walk does the work and
skips non-image files. There is no official split, so every image is official 'train' (split_default).
Group (split.group_key case_id): the file-name stem before ' (k)', with trailing underscores stripped
(adapter_args.group_from), e.g. 'NL_14_ (2).jpg' -> 'NL_14'.

Holdout: class-stratified by stem, as split.notes requires. The plain group hash would hold out no HSIL, LSIL or SCC
stem at all. Within each class, stems are ordered by sha1('<download_group>::<stem>'), and the first
max(1, round(holdout_frac * n)) of them go to holdout: 3 NILM stems and 1 each of HSIL, LSIL and SCC at the default
0.08. The stem is only a proxy for the slide (the dataset ships no patient or slide ids), so some leakage stays
possible if one slide spans several stems. A stem whose images sit in two class folders raises an error.
"""
from __future__ import annotations

import hashlib
from collections import defaultdict
from typing import Iterator

from data_engine.adapters.core import DEFAULT_HOLDOUT_FRAC, AdapterError, Context
from data_engine.adapters.generic import imagefolder


def _holdout_groups(key: str, class_of: dict[str, str], frac: float) -> set[str]:
    """Class-stratified holdout: the first max(1, round(frac * n)) groups of each class in sha1 order."""
    by_class: dict[str, list[str]] = defaultdict(list)
    for g, cls in class_of.items():
        by_class[cls].append(g)
    out: set[str] = set()
    for groups in by_class.values():
        groups.sort(key=lambda g: (hashlib.sha1(f"{key}::{g}".encode()).hexdigest(), g))
        out.update(groups[:max(1, round(frac * len(groups)))])
    return out


def iter_records(ctx: Context) -> Iterator[dict]:
    recs = list(imagefolder(ctx))                 # no official split: nothing is skipped; files are not opened here
    classes: dict[str, set[str]] = defaultdict(set)
    for r in recs:
        classes[r["group"]].update(r["labels"])
    mixed = sorted(g for g, c in classes.items() if len(c) != 1)
    if mixed:
        raise AdapterError(f"lbc_pap_smear_hussain2019: stems in several class folders: {mixed[:5]}")
    key = (ctx.entry.get("source") or {}).get("download_group") or ctx.entry["id"]
    frac = float(ctx.args.get("holdout_frac", DEFAULT_HOLDOUT_FRAC))
    holdout = _holdout_groups(key, {g: next(iter(c)) for g, c in classes.items()}, frac)
    ctx.stats["holdout_stems"] = len(holdout)
    for r in recs:
        r["split"] = "holdout" if r["group"] in holdout else "train"
        yield r
