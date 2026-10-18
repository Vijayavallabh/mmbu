"""Kvasir v2 adapter (registry entry kvasir_v2, download_group kvasir_v2).

Layout (kvasir-dataset.zip = Kvasir v1 = the Medico 2017 development half, verified 2026-10-11): <raw>/kvasir-dataset/
<class>/<name>.jpg holds 4,000 JPEGs, 500 in each of 8 class folders whose names are the registry natives verbatim.
The v2 archive (whose extra half is the Medico 2017 test set) was never downloaded, so every file here is official
development (= train) data (split_from omitted -> 'train'). Records: one per image, labelled with its leaf folder.
adapter_args.drop_files are skipped by path before they are read (2164dff2...: filed in both dyed classes in v2).

Groups (split.notes: near-duplicates in one split). Two kinds of links are joined by union-find, and each component
takes the group of its smallest relpath:
  - frames of one video: 115 ulcerative-colitis files are named <video uuid>_<frame>.jpg (5 videos of 9-30 frames).
    Their long-hash distances are 0.27-0.49, so hashing alone would not join them (video_frame_regex);
  - near-duplicates: 1023-bit long DCT hashes (data_engine.decontam.hashing.long_hash) within near_dup_max_dist (0.20)
    of normalized Hamming distance. Measured 2026-10-11: 11 pairs <= 0.016 (the 4 byte-identical pairs of split.notes
    plus 7 re-encoded copies), one at 0.074 and the rest of the 151 pairs in 0.139-0.20. That band mixes true
    near-duplicates (e.g. the same polyp scene at 0.145) with look-alike frames (an esophagitis / pylorus pair at
    0.162), so the threshold over-merges a little (9 mixed-class clusters, the largest 20 images), which is the safe
    direction for the holdout. Hashes and groups are cached in <raw>/_derived/near_dup_groups.json.

Copies in hyperkvasir (holdout_mirror). The entry notes ask to hash-dedup against hyperkvasir, kvasir_seg and
gastrovision and to prefer the CC BY 4.0 HyperKvasir copy of any duplicate. On 2026-10-11, 41 images here had a
HyperKvasir copy within mirror_max_dist (0.15; 39 at <= 0.027, two at 0.086 and 0.129, all checked visually); no
HyperKvasir image lies in 0.15-0.20 and the next ones start at 0.20. The 7 kvasir_seg matches are byte-identical
HyperKvasir polyps among them. Gastrovision has no image within 0.15 (its closest 69, at 0.154-0.20, are different
scenes sharing on-screen overlays). Every image with a copy takes the train/holdout side of the copy's hyperkvasir
record (7 copies are on hyperkvasir's holdout), a near-duplicate cluster takes the side its mirrored members share,
and a cluster whose mirrored members disagree is split into single images. With drop_mirror_copies the images that
have a copy are then not emitted (the HyperKvasir copy is preferred); their cluster mates keep the mirrored side.
One copy carries a conflicting label: esophagitis/022b40a7... is a HyperKvasir 'barretts' image.
The hyperkvasir records come from its compact cache once its raw files are released (images over 1,280 px are
re-encoded there, which long hashes tolerate). Matches are kept in <raw>/_derived/holdout_mirror_map.json by mirror
relpath and recomputed only when our image list, the mirror's record list or the method changes.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image

from data_engine.adapters.core import AdapterError, Context, walk_images
from data_engine.decontam.hashing import long_hash


def _atomic_json(dst: Path, payload: dict) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f"{dst.stem}.{os.getpid()}.tmp{dst.suffix}")
    tmp.write_text(json.dumps(payload, indent=0))
    tmp.replace(dst)


def _signs(paths: list[Path]) -> np.ndarray:
    """+/-1 matrix of long hashes (one row per image)."""
    rows = []
    for p in paths:
        with Image.open(p) as im:
            rows.append(long_hash(im.convert("RGB")))
    return np.where(np.stack(rows), 1, -1).astype(np.float32) if rows else np.zeros((0, 1023), np.float32)


def _dist(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (a.shape[1] - a @ b.T) / (2 * a.shape[1])


def _listing_key(items) -> str:
    return hashlib.sha1(json.dumps(sorted(items)).encode()).hexdigest()


def near_dup_groups(ctx: Context, images: dict[str, Path]) -> dict[str, str]:
    """{relpath: group}: union-find over long-hash pairs within near_dup_max_dist plus frames of one video;
    group = the smallest relpath of the component."""
    a = ctx.args
    t = float(a.get("near_dup_max_dist", 0.20))
    vre = re.compile(a["video_frame_regex"]) if a.get("video_frame_regex") else None
    rels = sorted(images)
    key = _listing_key([[r, images[r].stat().st_size] for r in rels])
    cache = ctx.raw / "_derived" / "near_dup_groups.json"
    if cache.exists():
        c = json.loads(cache.read_text())
        if c.get("images") == key and c.get("max_dist") == t and c.get("video_frame_regex") == a.get("video_frame_regex") \
                and c.get("method") == "long_hash":
            return c["groups"]
    parent = list(range(len(rels)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[max(ri, rj)] = min(ri, rj)          # root = smallest index = smallest relpath

    signs = _signs([images[r] for r in rels])
    d = _dist(signs, signs)
    for i, j in zip(*np.nonzero(np.triu(d <= t, 1))):
        union(int(i), int(j))
    videos: dict[str, list[int]] = defaultdict(list)
    if vre:
        for i, r in enumerate(rels):
            m = vre.search(r)
            if m:
                videos[m.group("v")].append(i)
        for idx in videos.values():
            for j in idx[1:]:
                union(idx[0], j)
    groups = {r: rels[find(i)] for i, r in enumerate(rels)}
    size = Counter(groups.values())
    _atomic_json(cache, {"method": "long_hash", "max_dist": t, "video_frame_regex": a.get("video_frame_regex"),
                         "images": key, "groups": groups, "videos": {v: len(ix) for v, ix in sorted(videos.items())},
                         "clusters": {g: sorted(r for r in rels if groups[r] == g) for g, k in sorted(size.items()) if k > 1}})
    return groups


def mirror_sides(ctx: Context, images: dict[str, Path]) -> tuple[dict[str, str], dict[str, list[str]]]:
    """({relpath: 'train' | 'holdout'}, {relpath: [mirror relpaths]}) for our images that have a copy (long-hash
    distance <= mirror_max_dist) among the records of registry entry `holdout_mirror`; ({}, {}) when none is set.
    An image whose copies sit on both sides of the mirror's holdout stays 'train' (stats)."""
    a = ctx.args
    name = a.get("holdout_mirror")
    if not name:
        return {}, {}
    from data_engine.adapters.core import iter_dataset     # local imports: only needed when a mirror is configured
    from data_engine.download import raw_dir
    from data_engine.guard import assert_not_quarantined
    from data_engine.registry.ledger import load_entries
    entry = load_entries().get(name)
    if entry is None:
        raise AdapterError(f"{ctx.entry['id']}: holdout_mirror entry {name!r} is not in the registry")
    mraw = raw_dir(entry)
    assert_not_quarantined(mraw)
    if not mraw.is_dir():
        raise AdapterError(f"{ctx.entry['id']}: holdout_mirror raw dir {mraw} is missing")
    recs = list(iter_dataset(entry, mraw, None, Counter()))
    if not recs:
        raise AdapterError(f"{ctx.entry['id']}: holdout_mirror entry {name!r} yielded no records")
    sides_by_rel: dict[str, set[str]] = defaultdict(set)
    for r in recs:
        sides_by_rel[r["relpath"]].add(r["split"])
    t = float(a.get("mirror_max_dist", 0.15))
    rels = sorted(images)
    ours = _listing_key([[r, images[r].stat().st_size] for r in rels])
    theirs = _listing_key(list(sides_by_rel))
    cache = ctx.raw / "_derived" / "holdout_mirror_map.json"
    mapping = None
    if cache.exists():
        c = json.loads(cache.read_text())
        if (c.get("mirror"), c.get("method"), c.get("max_dist"), c.get("images"), c.get("mirror_records")) == \
                (name, "long_hash", t, ours, theirs):
            mapping = c["map"]
    if mapping is None:
        mrels = sorted(sides_by_rel)
        first = {}
        for r in recs:
            first.setdefault(r["relpath"], r)

        def mfile(rec: dict) -> Path:                  # the raw source while it exists, else the cached copy
            src = rec.get("image_source")
            return Path(src) if src and Path(src).exists() else Path(rec["image"])

        ms = _signs([mfile(first[m]) for m in mrels])
        os_ = _signs([images[r] for r in rels])
        mapping = {}
        for start in range(0, len(rels), 512):
            d = _dist(os_[start:start + 512], ms)
            for i, j in zip(*np.nonzero(d <= t)):
                mapping.setdefault(rels[start + int(i)], []).append(mrels[int(j)])
        mapping = {r: sorted(v) for r, v in sorted(mapping.items())}
        _atomic_json(cache, {"mirror": name, "method": "long_hash", "max_dist": t, "images": ours,
                             "mirror_records": theirs, "map": mapping})
    out = {}
    for rel, mrels in mapping.items():
        sides = set().union(*(sides_by_rel[m] for m in mrels))
        if len(sides) > 1:
            ctx.stats["holdout_mirror:copy_on_both_sides"] += 1
        out[rel] = sides.pop() if len(sides) == 1 else "train"
    return out, mapping


def resolve_sides(ctx: Context, groups: dict[str, str], mirror: dict[str, str]) -> dict[str, str]:
    """{relpath: side}: a cluster takes the side its mirrored members share, else core's hash of the cluster key; a
    cluster whose mirrored members disagree is split into single images (groups updated in place)."""
    members: dict[str, list[str]] = defaultdict(list)
    for rel, g in groups.items():
        members[g].append(rel)
    side: dict[str, str] = {}
    for g, rels in members.items():
        known = {mirror[r] for r in rels if r in mirror}
        if len(known) > 1:
            ctx.stats["near_dup_cluster_split_by_mirror"] += 1
            for r in rels:
                groups[r] = r
                side[r] = mirror.get(r) or ctx.assign(r)
        else:
            common = next(iter(known)) if known else ctx.assign(g)
            side.update({r: common for r in rels})
    return side


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    prefix = a.get("root", ".")
    root = ctx.raw / prefix
    if not root.is_dir():
        raise AdapterError(f"missing {root}")
    drop = set(a.get("drop_files") or [])
    usable: dict[str, tuple[Path, str, str]] = {}
    for rel_in in walk_images(root):
        parts = Path(rel_in).parent.parts
        if not parts:
            ctx.stats["skip:no_label_dir"] += 1
            continue
        rel = (Path(prefix) / rel_in).as_posix() if prefix not in ("", ".") else rel_in
        split = ctx.official_split(rel)
        if not ctx.usable(split):                      # decided from the path before any file of the item is read
            continue
        if rel_in in drop:
            ctx.stats["skip:drop_files"] += 1
            continue
        usable[rel] = (root / rel_in, rel_in, split)
    images = {rel: v[0] for rel, v in usable.items()}
    groups = near_dup_groups(ctx, images)              # keyed by relpath (the group_from: image key)
    mirror, copies = mirror_sides(ctx, images)
    side = resolve_sides(ctx, groups, mirror)
    cluster_size = Counter(groups.values())
    for rel, (path, rel_in, split) in usable.items():
        if rel in copies:
            ctx.stats["holdout_mirror:matched"] += 1
            if a.get("drop_mirror_copies"):
                ctx.stats["skip:copy_in_holdout_mirror"] += 1
                continue
        label = ctx.map_value(Path(rel_in).parent.parts[int(a.get("label_level", -1))])
        if label is None:
            continue
        if cluster_size[groups[rel]] > 1:
            ctx.stats["near_dup_clustered_images"] += 1
        rec = ctx.record(path, rel, split, labels=[label], group_override=groups[rel])
        rec["split"] = side[rel]
        yield rec
