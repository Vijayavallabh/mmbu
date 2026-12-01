"""BiCervi adapter (registry entry bicervi_bethesda; download_group bicervi).

Layout (verified 2026-11-30 on the extracted release; member review in fetch_config bicervi.extract) under <raw>/: one
folder per Bethesda category, the registry natives verbatim (A, AGC, ASC-H, ASC-US, HSIL, LSIL, NILM, SC), holding
<class>_<n>.jpg directly (A, AGC, SC) or in an intermediate folder NEW/ (the other five): 3,000 RGB JPEGs of 2592 x 1944 px.
check_layout() verifies this from the PATHS before any image is opened: a folder that is not a native, a file name of
another class or pattern, or a class count other than adapter_args.expected_counts raises. The class of an image is its
top folder (paper section 4.4: 'organized into class-specific folders').

Copies (adapter_args.near_dup_tiers; data_engine.adapters.custom.near_dup_tiers, cache <raw>/_derived/near_dup_pairs.json):
the release holds many copies of one field. Measured 2026-11-30 on all 3,000 images: 1,023 files in 340 byte-identical
groups (up to 11 copies), plus 120 pairs of re-captured fields at long-hash distance 0.002-0.055; every image's nearest
other image is either at <= 0.055 (1,070 images) or at >= 0.35 (1,930), so the tier [0.2, hash only] separates copies
from different fields with a wide margin. Copies are joined by union-find into clusters: a cluster whose files sit in
more than one class folder carries conflicting labels and is dropped whole (stats skip:conflicting_copies: 160 clusters,
556 files, e.g. one field filed as AGC, ASC-US and NILM in 8 copies); in a cluster of one class only the file with the
lowest index is kept (skip:same_class_copy: 188 clusters, 326 extra files). 2,118 distinct fields remain.
Splits: no official split (README, record, paper); every image is official 'train', decided from its path. Group = the
kept image (a cluster has one record), holdout_frac 0 (registry split notes: the slide is unknown, so the entry is
overlap-prone). Records: image = the JPEG itself (no derivative), relpath = <class>/[NEW/]<file>, labels [class].
"""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterator

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.custom.near_dup_tiers import tiered_pairs, union_groups
from data_engine.guard import assert_not_quarantined

NAME = re.compile(r"^(?P<c>[A-Z][A-Z-]*)/(?:NEW/)?(?P<f>(?P<c2>[A-Z][A-Z-]*)_(?P<n>\d+)\.jpg)$")


def check_layout(raw: Path, natives: list[str], expected: dict) -> dict[str, tuple[str, int]]:
    """{relpath: (class, index)} of every image under the class folders, checked from the paths alone."""
    out: dict[str, tuple[str, int]] = {}
    for top in sorted(p for p in raw.iterdir() if not p.name.startswith(("_", ".")) and p.name != "download_log.jsonl"):
        if not top.is_dir() or top.name not in natives:
            raise AdapterError(f"bicervi: unexpected entry {top.name!r} under {raw} (class folders: {sorted(natives)})")
        for p in sorted(top.rglob("*")):
            if p.is_dir():
                if p.relative_to(raw).as_posix() != f"{top.name}/NEW":
                    raise AdapterError(f"bicervi: unexpected folder {p.relative_to(raw).as_posix()!r}")
                continue
            rel = p.relative_to(raw).as_posix()
            m = NAME.match(rel)
            if not m or m["c"] != m["c2"]:
                raise AdapterError(f"bicervi: unexpected file {rel!r} (expected <class>/[NEW/]<class>_<n>.jpg)")
            out[rel] = (m["c"], int(m["n"]))
    counts = Counter(c for c, _ in out.values())
    if expected and dict(counts) != {str(k): int(v) for k, v in expected.items()}:
        raise AdapterError(f"bicervi: class counts {dict(sorted(counts.items()))} differ from expected_counts")
    return out


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    natives = [lab["native"] for lab in ctx.entry["labels"]]
    files = check_layout(ctx.raw, natives, a.get("expected_counts") or {})
    if not ctx.usable("train"):                      # no official split: every image is training material
        return
    pairs = tiered_pairs({rel: ctx.raw / rel for rel in files}, a["near_dup_tiers"], int(a.get("near_dup_thumb", 64)),
                         ctx.raw / "_derived" / "near_dup_pairs.json")
    root = union_groups(sorted(files), [(p[0], p[1]) for p in pairs])
    clusters: dict[str, list[str]] = defaultdict(list)
    for rel in sorted(files):
        clusters[root[rel]].append(rel)
    ctx.stats["near_dup_links"] += len(pairs)
    for members in clusters.values():
        classes = {files[r][0] for r in members}
        if len(classes) > 1:
            ctx.stats["skip:conflicting_copies"] += len(members)
            ctx.stats["conflicting_clusters"] += 1
            continue
        keep = min(members, key=lambda r: (files[r][1], r))
        if len(members) > 1:
            ctx.stats["skip:same_class_copy"] += len(members) - 1
            ctx.stats["same_class_clusters"] += 1
        cls = files[keep][0]
        ctx.stats[f"label:{cls}"] += 1
        yield ctx.record(ctx.raw / keep, keep, "train", group_override=keep, labels=[cls],
                         copies=len(members) - 1)
