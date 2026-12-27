"""Class-folder images grouped by near-duplicate clusters, byte copies dropped (registry iq_oth_nccd_lung, and
fraiwan_vertebrae_xray through adapter_args.module).

Layout (verified 2026-12-27 on both archives): <raw>/<root>/<class folder>/<image>; label = class folder, verbatim. The
folders and their image counts must equal adapter_args.expected_counts, else the adapter raises before an image is opened
(root "." ignores the folders _downloads and _derived). Neither release has an official split or a patient id.

Groups: union-find over near_dup_tiers.tiered_pairs (adapter_args.near_dup_tiers); group = smallest relpath of the cluster.
adapter_args.sequence_link [gap, max_dist] (optional) also joins images of one folder whose file numbers '(n)' differ by at
most gap and whose long-hash distance is <= max_dist: the numbers follow the slice order of a case, and distant slices of
one case are too different for the plain tiers. These links only widen groups, they never mark a label conflict.
Of byte-identical copies the smallest relpath is kept; a cluster that holds two labels is dropped whole. Both are counted.
"""
from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from typing import Iterator

from data_engine.adapters.core import AdapterError, Context, image_size, walk_images
from data_engine.adapters.custom.near_dup_tiers import linked, tiered_pairs, union_groups
from data_engine.guard import assert_not_quarantined


def _number(rel: str) -> int:
    """n of '... (n).jpg'; a file without it raises (sequence_link needs numbered files)."""
    m = re.search(r"\((\d+)\)\.\w+$", rel)
    if not m:
        raise AdapterError(f"no file number in {rel!r}")
    return int(m[1])


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    if not ctx.usable("train"):              # no official split: every image is training material or our own holdout
        return
    prefix = "" if a["root"] == "." else a["root"] + "/"
    root = ctx.raw / a["root"]
    expected = {k: int(v) for k, v in a["expected_counts"].items()}
    folders = {p.name for p in root.iterdir() if p.is_dir()} - ({"_downloads", "_derived"} if not prefix else set())
    if folders != set(expected):
        raise AdapterError(f"{ctx.entry['id']}: {len(folders)} folders below root, expected {sorted(expected)}")
    label_of, path_of = {}, {}
    for folder in sorted(expected):
        names = list(walk_images(root / folder))
        if len(names) != expected[folder] or any("/" in n for n in names):
            raise AdapterError(f"{ctx.entry['id']}: {len(names)} images in {folder}, expected {expected[folder]}")
        for n in names:
            rel = f"{prefix}{folder}/{n}"
            label_of[rel], path_of[rel] = folder, root / folder / n
    tiers, seq = a["near_dup_tiers"], a.get("sequence_link")
    wide = tiered_pairs(path_of, list(tiers) + ([[float(seq[1]), None]] if seq else []), int(a.get("near_dup_thumb", 64)),
                        ctx.raw / "_derived" / "near_dup_pairs.json")
    pairs = [p for p in wide if linked(p[2], p[3], tiers)]
    in_sequence = [(x, y) for x, y, *_ in wide if seq and label_of[x] == label_of[y]
                   and 0 < abs(_number(x) - _number(y)) <= int(seq[0])]
    first: dict[str, str] = {}
    copies = {}
    for rel in sorted(path_of):
        md5 = hashlib.md5(path_of[rel].read_bytes()).hexdigest()
        if first.setdefault(md5, rel) != rel:
            copies[rel] = first[md5]
    links = [(x, y) for x, y, *_ in pairs] + list(copies.items())
    cluster_of = union_groups(sorted(path_of), links)
    labels_in = defaultdict(set)
    for rel, g in cluster_of.items():
        labels_in[g].add(label_of[rel])
    mixed = {r for r in path_of if len(labels_in[cluster_of[r]]) > 1}       # dropped, so they join no group either
    group_of = union_groups(sorted(set(path_of) - mixed),
                            [(x, y) for x, y in links + in_sequence if x not in mixed and y not in mixed])
    ctx.stats["near_dup_pairs"] += len(pairs)
    ctx.stats["sequence_links"] += len(in_sequence)
    ctx.stats["groups"] += len(set(group_of.values()))
    for rel in sorted(path_of):
        if rel in mixed:
            ctx.stats["skip:conflicting_label_cluster"] += 1
            continue
        if rel in copies:
            ctx.stats["skip:duplicate_image"] += 1
            continue
        yield ctx.record(path_of[rel], rel, "train", labels=[label_of[rel]], size=list(image_size(path_of[rel])),
                         group_override=group_of[rel])
