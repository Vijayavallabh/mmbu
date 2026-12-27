"""Celiac duodenum endoscopy adapter (registry celiac_duodenum, Mendeley t278gdxwzc v2; role msv_ood, test only).

Layout (verified 2026-12-27, 188 members of Celiac_dataset.7z): <root>/{normal 89, celiac 75, Doubtful 24}/<name>.jpg|JPG.
No split, no table, no patient id. Folder set and counts must equal adapter_args.expected_counts, else the adapter raises.
Every image is official 'train' (split.official none); build_msv uses every record of an msv_ood entry.

Groups (split.group_key near_duplicate_cluster): union-find over
  - near-copies: adapter_args.near_dup_tiers on long-hash distance and 64 x 64 grey thumbnail difference
    (near_dup_tiers.tiered_pairs, cached in <raw>/_derived/near_dup_pairs.json);
  - one exam: two files whose EXIF names the same camera and capture times at most adapter_args.exam_gap_s apart (only 26
    files carry a time).
Byte-identical copies keep the first name in sorted order; a group with two labels is dropped whole (none in this release).
"""
from __future__ import annotations

import hashlib
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Iterator

from PIL import Image

from data_engine.adapters.core import IMG_EXTS, AdapterError, Context
from data_engine.adapters.custom.near_dup_tiers import tiered_pairs, union_groups
from data_engine.guard import assert_not_quarantined

MODEL, DATETIME = 272, 306


def capture(path: Path) -> tuple[str, datetime] | None:
    """(camera model, capture time) of the file's EXIF, or None."""
    with Image.open(path) as im:
        e = im.getexif()
    try:
        return str(e[MODEL]).strip("\0 "), datetime.strptime(str(e[DATETIME]).strip("\0 "), "%Y:%m:%d %H:%M:%S")
    except (KeyError, ValueError):
        return None


def exam_links(times: dict[str, tuple[str, datetime]], gap_s: float) -> list[tuple[str, str]]:
    """Links between files of one camera that follow each other within gap_s seconds."""
    order = sorted(times, key=lambda r: (times[r], r))
    return [(a, b) for a, b in zip(order, order[1:])
            if times[a][0] == times[b][0] and (times[b][1] - times[a][1]).total_seconds() <= gap_s]


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    if not ctx.usable("train"):
        return
    root = ctx.raw / a["root"]
    items = {p.relative_to(ctx.raw).as_posix(): p for p in sorted(root.rglob("*")) if p.is_file()}
    odd = [r for r, p in items.items() if p.parent.parent != root or p.suffix.lower() not in IMG_EXTS]
    counts = Counter(p.parent.name for p in items.values())
    if odd or dict(counts) != dict(a["expected_counts"]):
        raise AdapterError(f"celiac_duodenum: unexpected files {odd[:3]} or counts {dict(counts)}")

    first: dict[str, str] = {}
    copies = {}
    for rel, p in items.items():
        keep = first.setdefault(hashlib.md5(p.read_bytes()).hexdigest(), rel)
        if keep != rel:
            copies[rel] = keep
    pairs = tiered_pairs(items, a["near_dup_tiers"], 64, ctx.raw / "_derived" / "near_dup_pairs.json")
    exams = exam_links({r: t for r, p in items.items() if (t := capture(p))}, float(a["exam_gap_s"]))
    group = union_groups(items, [(x, y) for x, y, *_ in pairs] + exams + list(copies.items()))
    labels = defaultdict(set)
    for rel, p in items.items():
        labels[group[rel]].add(p.parent.name)
    ctx.stats["exam_links"] += len(exams)
    for rel, p in items.items():
        if len(labels[group[rel]]) > 1:
            ctx.stats["skip:conflicting_label_cluster"] += 1
        elif rel in copies:
            ctx.stats["skip:duplicate_image"] += 1
        else:
            with Image.open(p) as im:
                size = list(im.size)
            yield ctx.record(p, rel, "train", labels=[p.parent.name], size=size, group_override=group[rel])
