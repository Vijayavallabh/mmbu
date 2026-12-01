"""SARS-CoV-2 CT-scan dataset adapter (registry sars_cov2_ct; download_group sars_cov2_ct).

Layout (verified 2026-11-30 on Kaggle plameneduardo/sarscov2-ctscan-dataset version 2, extracted by
data_engine.fetchers.kaggle_fetch; 2,481 PNG files, the listing of the Kaggle API), below <raw>/_fetch/kaggle/
(adapter_args.root):
  COVID/'Covid (<n>).png'          1,252 files, n = 1..1252 without gaps
  non-COVID/'Non-Covid (<n>).png'  1,229 files, n = 1..1230 except 151 (absent from the record)
Axial chest CT slices in a lung window, cropped to the body by the authors: 182-534 x 119-416 px, 8-bit grey content
saved as RGBA (alpha 255 everywhere; all 1,229 non-COVID and 839 COVID files) or RGB (413 COVID files). Any other folder or
file name, a file whose prefix differs from its folder, or a numbering other than adapter_args.expected_numbers raises.

Official split (found 2026-12-01; the 2026-11-30 build had taken the whole release as training material): the
authors' code repository github.com/Plamen-Eduardo/xDNN-SARS-CoV-2-CT-Scan, linked from the Kaggle description and
the preprint, publishes the preprint's 80/20 split as two MATLAB R2019b ImageDatastores, imdsTrain_SARS.mat (1,986
files) and imdsTest_SARS.mat (496 files). data_engine.download fetches them into <raw>/_downloads/
(adapter_args.split_datastores) and matlab_imds.datastore_files reads their file paths and byte sizes. Their class
folders '0' and '1' are the release's non-COVID and COVID (adapter_args.list_folders; each file-name prefix must agree).
Before any image is opened, the lists must be disjoint, name every number of the release (1..1252 and 1..1230, so
also the absent Non-Covid 151) and hold adapter_args.expected_list_counts per class folder, and every file on disk
must be on one list with the byte size the list gives (a stat, no read). Then:
- A test-list image is official 'test': it is never opened, hashed or yielded (ctx.usable counts skipped_split:test).
- A training image whose byte size equals the size of any test-list image is dropped unopened
  (skip:size_twin_of_test). Every byte copy of a test image has its size, so no copy of a test image trains, and no
  test image has to be read to find one. On the release this drops 9 training images: Covid 134, the byte copy of
  test image Covid 135 (the pair 134 = 135 of the 2026-11-30 build), and 8 others that only share a size.
Only the remaining training images are read below.

Labels: the class folder through adapter_args.folder_labels (one patient-level label per image).

Duplicates and groups (split.group_key patient_proxy): no patient, study or series id is published (120 patients per the
preprint). Byte-identical training files never cross the classes (a cross-class copy raises); within a class the lowest
number is kept (skip:duplicate_image; Covid 128 = 129 on the release). Groups: union-find over the byte copies and over
near_dup_tiers.tiered_pairs with adapter_args.near_dup_tiers [[0.28, null]] (1023-bit long-hash distance only) among
the training images, cached in <raw>/_derived/near_dup_pairs.json; a group is named by the smallest relpath of its
cluster. Calibration (2026-11-30, all 3,076,440 pairs of the release; pairs per 0.01 band counted, the 40 closest
pairs and 12 random pairs of each band 0.19-0.22, 0.22-0.25 and 0.25-0.28 viewed): every viewed pair up to 0.28 shows
one patient's neighbouring slices, a slice exported twice (also with another window) or the same slice in a second
series, also across distant numbers (e.g. Covid 1135 / 1173, Non-Covid 36 / 1225). The closest cross-class pair,
necessarily two patients, lies at 0.307, and cross-class pairs grow from there (1 in 0.30-0.31, 6 in 0.31-0.32, 10 in
0.32-0.33). Neighbouring slices differ in crop and position, so the hash links only the most similar slices of a
patient: the clusters are patient fragments, a conservative unit for the reference-set dedup, which drops a whole
group on a hit. holdout_frac is 0 (the whole training list trains), so no group decides a holdout. A near-duplicate
link that joins the two classes raises.
"""
from __future__ import annotations

import hashlib
import re
from collections import Counter
from pathlib import Path
from typing import Iterator

from PIL import Image

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.custom.matlab_imds import datastore_files
from data_engine.adapters.custom.near_dup_tiers import tiered_pairs, union_groups
from data_engine.guard import assert_not_quarantined

PREFIX = {"COVID": "Covid", "non-COVID": "Non-Covid"}        # class folder -> file-name prefix
NAME = re.compile(r"^(?P<prefix>Covid|Non-Covid) \((?P<n>[1-9]\d*)\)\.png$")
KAGGLE_MARKER = "plameneduardo__sarscov2-ctscan-dataset.done"   # written by fetchers.kaggle_fetch next to the folders
SPLITS = ("train", "test")


def _md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def list_images(root: Path, folder_labels: dict, expected: dict) -> list[tuple[str, int, Path]]:
    """[(native, n, path)] of <root>/<folder>/'<Prefix> (<n>).png', sorted by folder and n. Raises on a folder outside
    folder_labels, a file name that does not match NAME or its folder's prefix, and a numbering other than
    expected[folder] = [first, last, [missing numbers]]. Reads directory entries only."""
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


def read_split_lists(raw: Path, datastores: dict, list_folders: dict) -> dict[str, tuple[str, int]]:
    """{'<class folder>/<file name>': (official split, byte size)} from the authors' ImageDatastores
    (datastores = {split: path below raw}). Raises on a missing or unreadable list, a path outside list_folders, a file
    name whose prefix disagrees with its class folder, and a file on two lists or twice on one."""
    if set(datastores) != set(SPLITS):
        raise AdapterError(f"sars_cov2_ct: adapter_args.split_datastores needs exactly {SPLITS}, got {sorted(datastores)}")
    table: dict[str, tuple[str, int]] = {}
    for split in SPLITS:
        path = raw / datastores[split]
        if not path.is_file():
            raise AdapterError(f"sars_cov2_ct: split list {datastores[split]} is not on disk (data_engine.download "
                               "fetches it with the release)")
        try:
            files = datastore_files(path)
        except ValueError as e:
            raise AdapterError(f"sars_cov2_ct: {datastores[split]}: {e}") from e
        for comps, size in files:
            if len(comps) < 2 or comps[-2] not in list_folders:
                raise AdapterError(f"sars_cov2_ct: {datastores[split]} names {'/'.join(comps[-2:])}, outside the "
                                   f"class folders {sorted(list_folders)}")
            folder, name = list_folders[comps[-2]], comps[-1]
            m = NAME.match(name)
            if folder not in PREFIX or not m or m["prefix"] != PREFIX[folder]:
                raise AdapterError(f"sars_cov2_ct: {datastores[split]} names {comps[-2]}/{name}, not a "
                                   f"{PREFIX.get(folder)} file of {folder}")
            key = f"{folder}/{name}"
            if key in table:
                raise AdapterError(f"sars_cov2_ct: {key} is listed twice ({table[key][0]} and {split})")
            table[key] = (split, int(size))
    return table


def check_lists(table: dict[str, tuple[str, int]], expected_counts: dict, expected_numbers: dict) -> None:
    """The lists hold expected_counts[split][folder] files and together name every number first..last of each folder
    (also the numbers absent from the release)."""
    got = Counter((split, key.split("/")[0]) for key, (split, _) in table.items())
    want = Counter({(split, folder): int(n) for split, per in expected_counts.items() for folder, n in per.items()})
    if got != want:
        raise AdapterError(f"sars_cov2_ct: split list counts {dict(sorted(got.items()))} differ from "
                           f"adapter_args.expected_list_counts {dict(sorted(want.items()))}")
    for folder, (first, last, _) in expected_numbers.items():
        full = set(range(int(first), int(last) + 1))
        nums = {int(NAME.match(k.split("/", 1)[1])["n"]) for k in table if k.split("/")[0] == folder}
        if nums != full:
            raise AdapterError(f"sars_cov2_ct: the split lists do not name every {folder} number {first}..{last} "
                               f"(unlisted {sorted(full - nums)[:5]}, outside {sorted(nums - full)[:5]})")


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    if not ctx.usable("train"):              # nothing of this entry is usable: no list or file is read
        return
    table = read_split_lists(ctx.raw, a["split_datastores"], a["list_folders"])
    check_lists(table, a["expected_list_counts"], a["expected_numbers"])
    images = list_images(ctx.raw / a["root"], dict(a["folder_labels"]), a["expected_numbers"])
    folder_of = {v: k for k, v in a["folder_labels"].items()}
    key_of = {(nat, n): f"{folder_of[nat]}/{p.name}" for nat, n, p in images}
    for nat, n, p in images:                 # sizes from the directory (stat), never from the image bytes
        if key_of[(nat, n)] not in table:
            raise AdapterError(f"sars_cov2_ct: {key_of[(nat, n)]} is on neither split list")
        split, size = table[key_of[(nat, n)]]
        if p.stat().st_size != size:
            raise AdapterError(f"sars_cov2_ct: {key_of[(nat, n)]} has {p.stat().st_size} bytes, the authors' "
                               f"{split} list says {size}")
    ctx.stats["list_absent_on_disk"] += len(set(table) - set(key_of.values()))
    test_sizes = {size for split, size in table.values() if split == "test"}

    train = []                               # decided from the lists and sizes before any image is opened
    for nat, n, p in images:
        split, size = table[key_of[(nat, n)]]
        if not ctx.usable(split):            # official test: never opened, hashed or yielded
            continue
        if size in test_sizes:               # a possible byte copy of a test image: dropped unopened
            ctx.stats["skip:size_twin_of_test"] += 1
            continue
        train.append((nat, n, p))
    rel_of = {(nat, n): p.relative_to(ctx.raw).as_posix() for nat, n, p in train}
    native_of = {rel: nat for (nat, _), rel in rel_of.items()}

    first, copies = {}, {}
    for nat, n, p in train:
        rel, h = rel_of[(nat, n)], _md5(p)
        if h in first:
            if native_of[first[h]] != nat:
                raise AdapterError(f"sars_cov2_ct: {rel} is a byte copy of {first[h]} in the other class")
            copies[rel] = first[h]
        else:
            first[h] = rel

    pairs = tiered_pairs({rel_of[(nat, n)]: p for nat, n, p in train}, a["near_dup_tiers"],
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
    for nat, n, p in train:
        rel = rel_of[(nat, n)]
        if rel in copies:
            ctx.stats["skip:duplicate_image"] += 1
            continue
        with Image.open(p) as im:
            w, h = im.size
            ctx.stats[f"mode:{nat}:{im.mode}"] += 1
        yield ctx.record(p, rel, "train", labels=[nat], size=[w, h], group_override=root_of[rel], image_n=n,
                         cluster_size=size[root_of[rel]])
