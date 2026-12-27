"""UIdataGB gallbladder ultrasound adapter (registry uidatagb, download_group uidatagb), and the rotation/flip-aware
near-duplicate links that lus_uganda.py also uses.

Checked on the release 2026-12-27. The adapter raises unless adapter_args.near_dup_calibrated is true (the near-duplicate
cutoff was set on the real files: registry split.notes).

Layout: one folder per class zip below <raw> (fetch_config uidatagb.extract.into_stem), named like the zip = the native
label, with '<letters><number> (<n>).jpg' files at any depth; other file types (a stray nested zip in classes 7 and 9) are
never read. An unknown folder, a picture outside the name pattern or class counts other than expected_counts raise.

The release stores augmented copies (rotations, flips, translations, brightness; data paper) as separate files: 10,692 files,
1,558 clusters. Clusters = union-find over dihedral_links and copy_links (adapter_args: copies beyond the cutoff, confirmed by
feature matching). A cluster with two labels is dropped whole; of every other
cluster at most max_per_cluster files are kept (first in natural name order). Groups for the holdout are wider: clusters
joined with the file-name prefix (e.g. 'a1'), the coarsest link the release gives.

Submodality per picture (metadata_overrides), because about 6% of the clusters hold colour flow: red_blue() counts clearly
red and clearly blue pixels in the middle of the picture at 400 x 300. Fewer than flow_none_below in total: b-mode; at
least flow_min of each: color doppler; anything between (coloured marks, one colour only): no value.
"""
from __future__ import annotations

import json
import os
import re
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image

from data_engine.adapters.core import AdapterError, Context, image_size, walk_images
from data_engine.adapters.custom.identical_files import natural_key
from data_engine.adapters.custom.longhash_groups import union_groups
from data_engine.guard import assert_not_quarantined

NAME = re.compile(r"^(?P<g>[A-Za-z]+\d+) ?\(\d+\)\.jpe?g$", re.I)
STATE = {"_downloads", "_derived", "download_log.jsonl"}


def _eight(path: str) -> np.ndarray:
    """8 x 1023 bool: the long hash of the image and of its seven rotations/flips."""
    from data_engine.decontam.hashing import DIHEDRAL, long_hash
    from data_engine.render import load_image
    im = load_image(path)
    return np.stack([long_hash(im)] + [long_hash(im.transpose(op)) for op in DIHEDRAL.values()])


def dihedral_links(paths: dict[str, Path], max_dist: float, cache: Path, workers: int = 6, block: int = 1024) -> list[list]:
    """[[a, b, distance]] with a < b whose long-hash distance, minimum over the 8 orientations of b, is <= max_dist.
    Cached in `cache` with the settings and every file's size; recomputed when either changes."""
    rels = sorted(paths)
    key = {"max_dist": float(max_dist), "files": [[r, os.stat(paths[r]).st_size] for r in rels]}
    if cache.exists():
        old = json.loads(cache.read_text())
        if old.get("key") == key:
            return old["pairs"]
    if len(rels) < 2:
        return []
    with ProcessPoolExecutor(max(1, min(8, workers))) as ex:
        signs = np.stack(list(ex.map(_eight, [str(paths[r]) for r in rels], chunksize=16)))
    signs = np.where(signs, 1.0, -1.0).astype(np.float32)                       # n x 8 x bits
    n_bits, pairs = signs.shape[2], []
    for i0 in range(0, len(rels), block):
        dot = np.max([signs[i0:i0 + block, 0] @ signs[:, k].T for k in range(signs.shape[1])], axis=0)
        dist = (n_bits - dot) / (2 * n_bits)
        for i, j in zip(*np.nonzero(dist <= max_dist)):
            if i0 + int(i) < int(j):
                pairs.append([rels[i0 + int(i)], rels[int(j)], round(float(dist[i, j]), 4)])
    cache.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_name(f".{cache.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps({"key": key, "pairs": pairs}))
    tmp.replace(cache)
    return pairs


def red_blue(path: str) -> tuple[int, int]:
    """(red, blue): strongly coloured pixels in the middle 70% of the picture resized to 400 x 300."""
    with Image.open(path) as im:
        a = np.asarray(im.convert("RGB").resize((400, 300)), dtype=np.int16)[45:255, 60:340]
    r, g, b, mx, mn = a[..., 0], a[..., 1], a[..., 2], a.max(axis=2), a.min(axis=2)
    strong = (mx - mn > 60) & (mx > 80)
    return int((strong & (r > b + 40) & (r > g + 15)).sum()), int((strong & (b > r + 40)).sum())


def submodality(red: int, blue: int, none_below: int, flow_min: int) -> str | None:
    if red + blue < none_below:
        return "b-mode"
    return "color doppler" if min(red, blue) >= flow_min else None


def label_conflicts(cluster: dict[str, str], label: dict[str, str]) -> set[str]:
    """Clusters whose members carry more than one label."""
    seen = defaultdict(set)
    for r, c in cluster.items():
        seen[c].add(label[r])
    return {c for c, labs in seen.items() if len(labs) > 1}


def check_ready(ctx: Context, tag: str) -> None:
    assert_not_quarantined(ctx.raw)
    if ctx.args.get("near_dup_calibrated") is not True:
        raise AdapterError(f"{tag}: near_dup_max_dist is not calibrated on the release yet (adapter_args.near_dup_calibrated)")


def check_counts(ctx: Context, label: dict[str, str], tag: str) -> None:
    got, want = dict(Counter(label.values())), {str(k): int(v) for k, v in ctx.args["expected_counts"].items()}
    if got != want:
        raise AdapterError(f"{tag}: images per class {got}, expected {want}")


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    check_ready(ctx, "uidatagb")
    if not ctx.usable("train"):                    # no official split: every image is official train
        return
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    folders = sorted(p for p in ctx.raw.iterdir() if p.name not in STATE)
    if {p.name for p in folders} != natives:
        raise AdapterError(f"uidatagb: folders {[p.name for p in folders]} are not the nine class folders")
    paths, label, prefix = {}, {}, {}
    for d in folders:
        for sub in walk_images(d):
            m = NAME.match(Path(sub).name)
            if not m:
                raise AdapterError(f"uidatagb: unexpected file name {d.name}/{sub}")
            rel = f"{d.name}/{sub}"
            paths[rel], label[rel], prefix[rel] = d / sub, d.name, m["g"].lower()
    check_counts(ctx, label, "uidatagb")
    links = dihedral_links(paths, a["near_dup_max_dist"], ctx.raw / "_derived" / "dihedral_links.json")
    extra = [list(p) for p in a.get("copy_links") or []]
    unknown = {r for p in extra for r in p} - set(paths)
    if unknown:
        raise AdapterError(f"uidatagb: copy_links names not in the release: {sorted(unknown)}")
    links = links + extra
    cluster = union_groups(paths, links)
    first: dict[str, str] = {}
    group = union_groups(paths, links + [[first.setdefault(prefix[r], r), r] for r in sorted(paths)])
    conflict = label_conflicts(cluster, label)
    ctx.stats.update(near_dup_links=len(links), near_dup_clusters=len(set(cluster.values())),
                     clusters_label_conflict=len(conflict), groups=len(set(group.values())))
    count: Counter = Counter()
    keep = []
    for rel in sorted(paths, key=natural_key):
        c = cluster[rel]
        if c in conflict:
            ctx.stats["skip:cluster_label_conflict"] += 1
        elif count[c] >= int(a["max_per_cluster"]):
            ctx.stats["skip:cluster_cap"] += 1
        else:
            count[c] += 1
            keep.append(rel)
    with ProcessPoolExecutor(6) as ex:
        flow = list(ex.map(red_blue, [str(paths[r]) for r in keep], chunksize=16))
    for rel, (red, blue) in zip(keep, flow):
        sub = submodality(red, blue, int(a["flow_none_below"]), int(a["flow_min"]))
        ctx.stats[f"submodality:{sub}"] += 1
        extra = {"metadata_overrides": {"submodality": sub}} if sub else {}
        yield ctx.record(paths[rel], rel, "train", labels=[label[rel]], size=list(image_size(paths[rel])),
                         group_override=group[rel], **extra)
