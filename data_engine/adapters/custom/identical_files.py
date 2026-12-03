"""Byte-identical files inside one release: the rule of the glaucoma entries (chaksu_glaucoma, hygd_gon, keh_glaucoma,
papila_diagnosis; registered 2026-12-02, duplicate-file fixes of the same day after the verifier's findings).

Before the ledger stamp nothing is downloaded, so each entry records the identical files that the release's metadata
shows (equal size and CRC-32 in the zip's central directory, or equal sha256 in a published checksum list) as
adapter_args.identical_groups: a list of groups, each a list of file keys (the adapter's own key, a path below the
folder that holds the images; [] when the metadata shows none). At build time the adapter hashes every image it would
yield (sha256 of the file bytes) and calls apply_rule():
  1. groups: two or more keys with one sha256, each group in natural order (digit runs compare as numbers, so
     'Image102' < 'Image120' and '65_5' < '110_0'), the groups ordered by their first key;
  2. check: the groups must equal adapter_args.identical_groups (compared as sets of sets). A group found but not
     recorded, or recorded but not found, raises AdapterError, so a changed release or a wrong record stops the build;
  3. rule: a group whose members all carry the same labels keeps its first key and drops the others (stat
     drop:identical_copy); a group whose labels differ drops every member (stat drop:identical_label_conflict, and
     identical_label_conflict_groups counts the groups), because the release then gives two answers for one image;
  4. counts: when adapter_args.expected_kept_counts ({native: n}) is set, the label counts of the kept keys must equal
     it. It is set where the metadata alone fixes it (labels from folder names); where the labels come from a table that
     is first read after the stamp, it is recorded at the member review.
components() merges holdout units (patients) that share an identical group into one holdout group, so one photograph
cannot sit on both sides of the holdout under two ids.

Pixel copies (near_copies(), added 2026-12-03 after the near-duplicate check of the build): files that are not
byte-identical but decode to the same picture (a re-saved copy) are recorded as adapter_args.near_copies, a list of groups
of keys found by that check, with adapter_args.near_copy_max_abs, the largest per-channel pixel difference allowed
inside a group. At build time every recorded group is decoded and must have one size and differences within that
bound (otherwise the record or the release changed, and the adapter raises); the rule of step 3 then applies to it
(stats near_copy_groups, drop:near_copy, drop:near_copy_label_conflict), and apply_rule's kept counts include it.
"""
from __future__ import annotations

import hashlib
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from data_engine.adapters.core import AdapterError, Context


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def natural_key(key: str) -> tuple:
    """Digit runs compare as numbers, text as text: 'Bosch/Image102.JPG' < 'Bosch/Image120.JPG', '65_5.jpg' < '110_0.jpg'."""
    return tuple((0, int(t), "") if t.isdigit() else (1, 0, t) for t in re.split(r"(\d+)", key) if t)


def identical_groups(digests: dict[str, str]) -> list[list[str]]:
    """{key: sha256} -> the groups of two or more keys with one digest (module docstring, step 1)."""
    by: dict[str, list[str]] = defaultdict(list)
    for key, digest in digests.items():
        by[digest].append(key)
    groups = [sorted(keys, key=natural_key) for keys in by.values() if len(keys) > 1]
    return sorted(groups, key=lambda g: natural_key(g[0]))


def check_recorded(found: list[list[str]], recorded, who: str) -> None:
    """Raise unless the groups found at build time are exactly adapter_args.identical_groups (step 2)."""
    if recorded is None:
        raise AdapterError(f"{who}: adapter_args.identical_groups is required (the identical files that the release's "
                           "metadata shows; [] when it shows none)")
    want = [frozenset(str(k) for k in g) for g in recorded]
    if any(len(g) < 2 for g in want) or len(set(want)) != len(want) or \
            sum(len(g) for g in want) != len(set().union(*want)):
        raise AdapterError(f"{who}: adapter_args.identical_groups is malformed (each group needs two or more keys, "
                           f"and no key may sit in two groups): {recorded}")
    got = {frozenset(g) for g in found}
    if got != set(want):
        extra = sorted((sorted(g, key=natural_key) for g in got - set(want)), key=lambda g: natural_key(g[0]))
        missing = sorted((sorted(g, key=natural_key) for g in set(want) - got), key=lambda g: natural_key(g[0]))
        raise AdapterError(f"{who}: the identical files differ from adapter_args.identical_groups (recorded from the "
                           f"release's metadata): found but not recorded {extra[:5]}, recorded but not found "
                           f"{missing[:5]}")


def resolve(groups: list[list[str]], labels: dict[str, tuple]) -> dict[str, str]:
    """{dropped key: reason} under the rule of step 3; every other key is kept."""
    drop: dict[str, str] = {}
    for g in groups:
        if len({tuple(labels[k]) for k in g}) == 1:
            drop.update({k: "identical_copy" for k in g[1:]})
        else:
            drop.update({k: "identical_label_conflict" for k in g})
    return drop


def near_copies(ctx: Context, who: str, paths: dict[str, Path], labels: dict[str, tuple]) -> dict[str, str]:
    """{dropped key: reason} for the recorded pixel copies (module docstring, 'Pixel copies'); every recorded group is
    decoded and checked first. paths maps each key to its file."""
    groups = ctx.args.get("near_copies") or []
    tol = int(ctx.args.get("near_copy_max_abs") or 0)
    drop: dict[str, str] = {}
    seen: set[str] = set()
    for g in groups:
        keys = sorted({str(k) for k in g}, key=natural_key)
        if len(keys) < 2 or len(keys) != len(g) or seen & set(keys):
            raise AdapterError(f"{who}: adapter_args.near_copies group {g} is malformed (two or more keys, each once)")
        seen |= set(keys)
        missing = [k for k in keys if k not in paths]
        if missing:
            raise AdapterError(f"{who}: adapter_args.near_copies names files that are not in the release: {missing}")
        arrays = []
        for k in keys:
            with Image.open(paths[k]) as im:
                arrays.append(np.asarray(im.convert("RGB"), np.int16))
        if any(a.shape != arrays[0].shape or int(np.abs(a - arrays[0]).max()) > tol for a in arrays[1:]):
            raise AdapterError(f"{who}: adapter_args.near_copies group {keys} is not a pixel copy (sizes differ or a "
                               f"pixel differs by more than near_copy_max_abs {tol})")
        if len({tuple(labels[k]) for k in keys}) == 1:
            drop.update({k: "near_copy" for k in keys[1:]})
        else:
            drop.update({k: "near_copy_label_conflict" for k in keys})
    ctx.stats["near_copy_groups"] += len(groups)
    return drop


def apply_rule(ctx: Context, who: str, digests: dict[str, str], labels: dict[str, tuple],
               near_drop: dict[str, str] | None = None) -> tuple[set[str], list[list[str]]]:
    """Steps 1-4 of the module docstring for one release: (kept keys, identical groups found). near_drop (from
    near_copies()) is dropped as well, before the kept counts are checked. Stats go to ctx.stats."""
    if set(digests) != set(labels):
        raise AdapterError(f"{who}: every hashed file needs its labels: {sorted(set(digests) ^ set(labels))[:5]}")
    groups = identical_groups(digests)
    check_recorded(groups, ctx.args.get("identical_groups"), who)
    drop = resolve(groups, labels)
    ctx.stats["identical_groups"] += len(groups)
    ctx.stats["identical_files"] += sum(len(g) for g in groups)
    ctx.stats["identical_label_conflict_groups"] += sum(1 for g in groups if drop.get(g[0]) == "identical_label_conflict")
    clash = sorted({k for g in groups for k in g} & set(near_drop or {}))
    if clash:
        raise AdapterError(f"{who}: files in both identical_groups and near_copies: {clash[:5]}")
    drop.update(near_drop or {})
    for reason in drop.values():
        ctx.stats[f"drop:{reason}"] += 1
    kept = set(digests) - set(drop)
    expected = ctx.args.get("expected_kept_counts")
    if expected is not None:
        got = Counter(lab for k in kept for lab in labels[k])
        if dict(got) != {str(k): int(v) for k, v in expected.items()}:
            raise AdapterError(f"{who}: label counts after the identical-file rule {dict(got)} differ from "
                               f"expected_kept_counts {expected}")
    return kept, groups


def components(unit_of: dict[str, str], groups: list[list[str]]) -> dict[str, tuple[str, ...]]:
    """{unit: the sorted units of its component}: units (e.g. patients) are linked when an identical group holds keys of
    both (union-find over every group, whatever its labels). unit_of maps every key to its unit."""
    parent = {u: u for u in unit_of.values()}

    def find(u: str) -> str:
        while parent[u] != u:
            parent[u] = parent[parent[u]]
            u = parent[u]
        return u

    for g in groups:
        units = sorted({unit_of[k] for k in g}, key=natural_key)
        for other in units[1:]:
            a, b = find(units[0]), find(other)
            if a != b:
                parent[max(a, b, key=natural_key)] = min(a, b, key=natural_key)
    members: dict[str, list[str]] = defaultdict(list)
    for u in parent:
        members[find(u)].append(u)
    return {u: tuple(sorted(members[find(u)], key=natural_key)) for u in parent}
