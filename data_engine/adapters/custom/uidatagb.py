"""UIdataGB gallbladder ultrasound adapter (registry uidatagb, download_group uidatagb), and the rotation/flip-aware
near-duplicate links that lus_uganda.py also uses.

WRITTEN BEFORE THE FILES WERE HERE (2026-12-26: data.mendeley.com refuses this server with a browser check). Until the
files are placed, near-duplicate links are calibrated on them and adapter_args.near_dup_calibrated is set to true, the
adapter raises.

Expected layout: one folder per class zip below <raw> (fetch_config uidatagb.extract.into_stem), named like the zip = the
native label, with '<letters><number> (<n>).jpg' files at any depth. An unknown folder, a file outside the name pattern or
class counts other than expected_counts raise.

The release stores augmented copies (rotations, flips, translations, brightness; data paper) of about 1,782 pictures as
10,692 files. Clusters = union-find over dihedral_links. A cluster with two labels is dropped whole; of every other
cluster at most max_per_cluster files are kept (first in natural name order). Groups for the holdout are wider: clusters
joined with the file-name prefix (e.g. 'a1'), the coarsest link the release gives.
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
    cluster = union_groups(paths, links)
    first: dict[str, str] = {}
    group = union_groups(paths, links + [[first.setdefault(prefix[r], r), r] for r in sorted(paths)])
    conflict = label_conflicts(cluster, label)
    ctx.stats.update(near_dup_links=len(links), near_dup_clusters=len(set(cluster.values())),
                     clusters_label_conflict=len(conflict), groups=len(set(group.values())))
    kept: Counter = Counter()
    for rel in sorted(paths, key=natural_key):
        c = cluster[rel]
        if c in conflict:
            ctx.stats["skip:cluster_label_conflict"] += 1
        elif kept[c] >= int(a["max_per_cluster"]):
            ctx.stats["skip:cluster_cap"] += 1
        else:
            kept[c] += 1
            yield ctx.record(paths[rel], rel, "train", labels=[label[rel]], size=list(image_size(paths[rel])),
                             group_override=group[rel])
