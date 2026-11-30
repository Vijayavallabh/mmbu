"""SARS-CoV-2 CT-scan dataset adapter (registry sars_cov2_ct; download_group sars_cov2_ct).

Layout (verified 2026-11-30 on Kaggle plameneduardo/sarscov2-ctscan-dataset version 2, extracted by
data_engine.fetchers.kaggle_fetch; 2,481 PNG files, the listing of the Kaggle API), below <raw>/_fetch/kaggle/
(adapter_args.root):
  COVID/'Covid (<n>).png'          1,252 files, n = 1..1252 without gaps
  non-COVID/'Non-Covid (<n>).png'  1,229 files, n = 1..1230 except 151 (absent from the record)
Axial chest CT slices in a lung window, cropped to the body by the authors: 182-534 x 119-416 px, 8-bit grey content
saved as RGBA (alpha 255 everywhere; all 1,229 non-COVID and 839 COVID files) or RGB (413 COVID files). Any other folder or
file name, a file whose prefix differs from its folder, or a numbering other than adapter_args.expected_numbers raises.
There is no split marker, so every image is official 'train' (decided before any file is opened).

Labels: the class folder through adapter_args.folder_labels (one patient-level label per image).

Duplicates and groups (split.group_key patient_proxy): no patient, study or series id is published (120 patients per the
preprint). Byte-identical files never cross the classes (a cross-class copy raises); within a class the lowest number is
kept (skip:duplicate_image; 2 pairs on the release: Covid 128 = 129 and 134 = 135). Groups: union-find over the byte
copies and over near_dup_tiers.tiered_pairs with adapter_args.near_dup_tiers [[0.28, null]] (1023-bit long-hash
distance only), cached in <raw>/_derived/near_dup_pairs.json; a group is named by the smallest relpath of its cluster.
Calibration (2026-11-30, all 3,076,440 pairs of the release; pairs per 0.01 band counted, the 40 closest pairs and 12
random pairs of each band 0.19-0.22, 0.22-0.25 and 0.25-0.28 viewed): every viewed pair up to 0.28 shows one patient's
neighbouring slices, a slice exported twice (also with another window) or the same slice in a second series, also across
distant numbers (e.g. Covid 1135 / 1173, Non-Covid 36 / 1225). The closest cross-class pair, necessarily two patients,
lies at 0.307, and cross-class pairs grow from there (1 in 0.30-0.31, 6 in 0.31-0.32, 10 in 0.32-0.33). Neighbouring
slices differ in crop and position, so the hash links only the most similar slices of a patient: the clusters are
patient fragments (2,078 clusters, the largest 14), a conservative unit for the reference-set dedup, which drops a whole
group on a hit. holdout_frac is 0 (the whole release trains), so no group decides a holdout. A near-duplicate link that
joins the two classes raises.
"""
from __future__ import annotations

import hashlib
import re
from collections import Counter
from pathlib import Path
from typing import Iterator

from PIL import Image

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.custom.near_dup_tiers import tiered_pairs, union_groups
from data_engine.guard import assert_not_quarantined

PREFIX = {"COVID": "Covid", "non-COVID": "Non-Covid"}        # class folder -> file-name prefix
NAME = re.compile(r"^(?P<prefix>Covid|Non-Covid) \((?P<n>[1-9]\d*)\)\.png$")
KAGGLE_MARKER = "plameneduardo__sarscov2-ctscan-dataset.done"   # written by fetchers.kaggle_fetch next to the folders


def _md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def list_images(root: Path, folder_labels: dict, expected: dict) -> list[tuple[str, int, Path]]:
    """[(native, n, path)] of <root>/<folder>/'<Prefix> (<n>).png', sorted by folder and n. Raises on a folder outside
    folder_labels, a file name that does not match NAME or its folder's prefix, and a numbering other than
    expected[folder] = [first, last, [missing numbers]]."""
    entries = list(root.iterdir())
    found = sorted(p.name for p in entries if p.is_dir())
    other = sorted(p.name for p in entries if not p.is_dir() and p.name != KAGGLE_MARKER)
    if found != sorted(folder_labels) or other:
        raise AdapterError(f"sars_cov2_ct: entries {found + other} differ from adapter_args.folder_labels "
                           f"{sorted(folder_labels)} (+ the fetcher's {KAGGLE_MARKER})")
    out = []
    for folder in sorted(folder_labels):
        if folder not in PREFIX:
            raise AdapterError(f"sars_cov2_ct: no file-name prefix known for folder {folder!r}")
        nums = {}
        for p in (root / folder).iterdir():
            m = NAME.match(p.name)
            if not m or m["prefix"] != PREFIX[folder] or not p.is_file():
                raise AdapterError(f"sars_cov2_ct: unexpected entry {folder}/{p.name}")
            nums[int(m["n"])] = p
        first, last, missing = expected[folder]
        want = sorted(set(range(int(first), int(last) + 1)) - {int(x) for x in missing})
        if sorted(nums) != want:
            extra, gone = sorted(set(nums) - set(want)), sorted(set(want) - set(nums))
            raise AdapterError(f"sars_cov2_ct: {folder} numbering differs from {first}..{last} without {missing} "
                               f"(unexpected {extra[:5]}, missing {gone[:5]})")
        out += [(folder_labels[folder], n, nums[n]) for n in sorted(nums)]
    return out


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    if not ctx.usable("train"):              # no split marker: every image is official train, decided before any read
        return
    root = ctx.raw / a["root"]
    images = list_images(root, dict(a["folder_labels"]), a["expected_numbers"])
    rel_of = {(nat, n): p.relative_to(ctx.raw).as_posix() for nat, n, p in images}
    native_of = {rel: nat for (nat, _), rel in rel_of.items()}

    first, copies = {}, {}
    for nat, n, p in images:
        rel, h = rel_of[(nat, n)], _md5(p)
        if h in first:
            if native_of[first[h]] != nat:
                raise AdapterError(f"sars_cov2_ct: {rel} is a byte copy of {first[h]} in the other class")
            copies[rel] = first[h]
        else:
            first[h] = rel

    pairs = tiered_pairs({rel_of[(nat, n)]: p for nat, n, p in images}, a["near_dup_tiers"],
                         int(a.get("near_dup_thumb", 64)), ctx.raw / "_derived" / "near_dup_pairs.json")
    cross = [(x, y) for x, y, _, _ in pairs if native_of[x] != native_of[y]]
    if cross:
        raise AdapterError(f"sars_cov2_ct: {len(cross)} near-duplicate links join the two classes, e.g. {cross[:3]}")
    root_of = union_groups(sorted(native_of), [(x, y) for x, y, _, _ in pairs] + list(copies.items()))
    kept = [rel for rel in sorted(native_of) if rel not in copies]
    size = Counter(root_of[rel] for rel in kept)
    ctx.stats["near_dup_pairs"] += len(pairs)
    ctx.stats["groups"] += len(size)
    ctx.stats["largest_group"] = max(ctx.stats["largest_group"], max(size.values(), default=0))
    for nat, n, p in images:
        rel = rel_of[(nat, n)]
        if rel in copies:
            ctx.stats["skip:duplicate_image"] += 1
            continue
        with Image.open(p) as im:
            w, h = im.size
            ctx.stats[f"mode:{nat}:{im.mode}"] += 1
        yield ctx.record(p, rel, "train", labels=[nat], size=[w, h], group_override=root_of[rel], image_n=n,
                         cluster_size=size[root_of[rel]])
