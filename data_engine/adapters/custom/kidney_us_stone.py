"""Kidney Ultrasound Images 'Stone' and 'No Stone' adapter (registry kidney_us_stone; download_group kidney_us_stone).

Layout (verified 2026-11-27 on 'kidney US images.zip', Mendeley Data h6jc4xm4py v1: 9,416 file members, all extracted; the
fetch_config exclude guards matched none), below <raw>/'my dataset final 512x512(implemented)'/ (adapter_args.root):
  Normal/Normal_<n>.JPG   4,414 JPEGs, n = 1..4414 without gaps, all 512 x 512 RGB
  stone/Stone_<n>.JPG     5,002 JPEGs, n = 1..5002 without gaps, all 512 x 512 (3,896 RGB, 1,106 grey mode L)
Any other folder or file name, a gap in the numbering or a count other than adapter_args.expected_counts raises. There is
no split marker, so every image is official 'train' (decided before any file is opened).

Labels: the class folder through adapter_args.folder_labels ('stone' -> native 'Stone', the record's spelling).

Patient banners (adapter_args.banner_*): 17 Stone frames (12 patients, Stone_1098 ... Stone_4946) show the scanner's
header banner with the patient's full name, the exam date and time and the scan centre. They are never records
(skip:patient_banner). Detection: the normalized cross-correlation of two static banner regions (the scanner logo and the
'MI / TIs' block, adapter_args.banner_regions as [y0, y1, x0, x1]) with the same regions of a banner frame
(adapter_args.banner_reference) is >= banner_min_ncc in both; measured 2026-11-27 on all 9,416 images: the 17 frames score
>= 0.9, every other image < 0.4 in both regions (a bimodal gap, read off the score histogram and checked visually).

Duplicates and groups (split.group_key near_duplicate_cluster): no patient, study or scanner id is published, and the set
is inflated with augmented copies (brightness, contrast, tint, caliper removed): at long-hash distance <= 0.10, 9,382 of
the 9,416 images have a copy, in 2,946 clusters (Normal mostly pairs, Stone clusters of 4-36). Byte-identical files (907
sets, 1,947 files, never across classes) keep the lowest number (skip:duplicate_image). Groups: union-find over
near_dup_tiers.tiered_pairs with adapter_args.near_dup_tiers [[0.22, null]] (hash only: the copies differ in brightness,
so a thumbnail difference cannot be used), cached in <raw>/_derived/near_dup_pairs.json; a group is named by the
smallest relpath of its cluster. Calibration (2026-11-27, all pairs up to 0.36, samples viewed per band): pairs up to
0.235 were copies or frames of one exam; from 0.25 the shared scanner layout (sector, text, depth scale) links different
kidneys (pair counts per 0.01 jump from about 120 to 263 at 0.24 and 769 at 0.25); no cross-class pair lies below 0.30
(a cross-class link raises). Core's holdout hash (holdout_frac 0.08, keyed by the download group) then holds out whole
clusters.

Label shortcut (registry license.needs_human item 3; training_hold): the two classes come from different export
pipelines. Stone images are full scanner screens (parameter text block at the top left in 93.6% of Stone vs 1.2% of
Normal, depth scale at the right edge 89.2% vs 6.7%, green caliper marks or measurement boxes 14.7% vs 0.3%, greyscale JPEG
22.1% vs 0%), Normal images are tinted sector crops; one such cue marks 99.2% of Stone and 7.7% of Normal images. The
adapter yields the records as they are; the registry's training_hold keeps the entry out of training until the user
decides.
"""
from __future__ import annotations

import hashlib
import re
from collections import Counter
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.custom.near_dup_tiers import tiered_pairs, union_groups
from data_engine.guard import assert_not_quarantined

NAME = re.compile(r"^(?P<cls>Normal|Stone)_(?P<n>[1-9]\d*)\.JPG$")


def _md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def _grey(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("L"), dtype=np.float32)


def ncc(a: np.ndarray, b: np.ndarray) -> float:
    """Normalized cross-correlation of two equal-shape arrays (0 when either is flat)."""
    a, b = a - a.mean(), b - b.mean()
    d = float(np.sqrt((a * a).sum() * (b * b).sum()))
    return float((a * b).sum()) / d if d > 0 else 0.0


def banner_scores(grey: np.ndarray, ref: np.ndarray, regions: dict) -> dict[str, float]:
    """{region: NCC of the region in `grey` with the same region of the banner reference}."""
    return {k: ncc(grey[y0:y1, x0:x1], ref[y0:y1, x0:x1]) for k, (y0, y1, x0, x1) in regions.items()}


def list_images(root: Path, folder_labels: dict, expected: dict) -> list[tuple[str, int, Path]]:
    """[(native, n, path)] of <root>/<folder>/<Class>_<n>.JPG, sorted by folder and n. Raises on a folder outside
    folder_labels, a file name that does not match NAME or its folder's class, and a count or numbering other than
    1..expected[native]."""
    found = sorted(p.name for p in root.iterdir())
    if found != sorted(folder_labels):
        raise AdapterError(f"kidney_us_stone: folders {found} differ from adapter_args.folder_labels {sorted(folder_labels)}")
    out = []
    for folder in sorted(folder_labels):
        native = folder_labels[folder]
        nums = {}
        for p in (root / folder).iterdir():
            m = NAME.match(p.name)
            if not m or m["cls"] != native or not p.is_file():
                raise AdapterError(f"kidney_us_stone: unexpected entry {folder}/{p.name}")
            nums[int(m["n"])] = p
        want = int(expected[native])
        if sorted(nums) != list(range(1, want + 1)):
            raise AdapterError(f"kidney_us_stone: {folder} holds {len(nums)} images, expected 1..{want}")
        out += [(native, n, nums[n]) for n in sorted(nums)]
    return out


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    if not ctx.usable("train"):              # no split marker: every image is official train, decided before any read
        return
    root = ctx.raw / a["root"]
    images = list_images(root, dict(a["folder_labels"]), a["expected_counts"])
    rel_of = {(nat, n): p.relative_to(ctx.raw).as_posix() for nat, n, p in images}
    native_of = {rel: nat for (nat, _), rel in rel_of.items()}

    regions = {k: tuple(int(v) for v in r) for k, r in a["banner_regions"].items()}
    ref = _grey(root / a["banner_reference"])
    min_ncc = float(a["banner_min_ncc"])
    banner, first, copies = set(), {}, {}
    for nat, n, p in images:
        rel = rel_of[(nat, n)]
        if min(banner_scores(_grey(p), ref, regions).values()) >= min_ncc:
            banner.add(rel)
        h = _md5(p)
        if h in first:
            if native_of[first[h]] != nat:
                raise AdapterError(f"kidney_us_stone: {rel} is a byte copy of {first[h]} in the other class")
            copies[rel] = first[h]
        else:
            first[h] = rel

    pairs = tiered_pairs({rel_of[(nat, n)]: p for nat, n, p in images}, a["near_dup_tiers"],
                         int(a.get("near_dup_thumb", 64)), ctx.raw / "_derived" / "near_dup_pairs.json")
    cross = [(x, y) for x, y, _, _ in pairs if native_of[x] != native_of[y]]
    if cross:
        raise AdapterError(f"kidney_us_stone: {len(cross)} near-duplicate links join the two classes, e.g. {cross[:3]}")
    root_of = union_groups(sorted(native_of), [(x, y) for x, y, _, _ in pairs] + list(copies.items()))
    kept = [rel for rel in sorted(native_of) if rel not in banner and rel not in copies]
    size = Counter(root_of[rel] for rel in kept)
    ctx.stats["near_dup_pairs"] += len(pairs)
    ctx.stats["groups"] += len(size)
    ctx.stats["largest_group"] = max(ctx.stats["largest_group"], max(size.values(), default=0))
    ctx.stats["banner_frames"] += len(banner)
    for nat, n, p in images:
        rel = rel_of[(nat, n)]
        if rel in banner:
            ctx.stats["skip:patient_banner"] += 1
            continue
        if rel in copies:
            ctx.stats["skip:duplicate_image"] += 1
            continue
        with Image.open(p) as im:
            w, h = im.size
            ctx.stats[f"mode:{nat}:{im.mode}"] += 1
        yield ctx.record(p, rel, "train", labels=[nat], size=[w, h], group_override=root_of[rel], image_n=n,
                         cluster_size=size[root_of[rel]])
