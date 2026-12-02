"""APTOS 2019 Blindness Detection adapter (registry entry aptos2019, download_group aptos2019).

Layout (written by data_engine.fetchers.kaggle_competition_fetch under fetch_config aptos2019.kaggle.competition_files),
below <raw>/<root> (adapter_args.root = _fetch/kaggle/aptos2019-blindness-detection):
  train.csv                       header 'id_code,diagnosis', one row per training image, diagnosis 0-4
  train_images/<id_code>.png      the 3,662 training PNGs (id_code = 12 lowercase hex digits)
  _files.json, _complete.json     the fetcher's records (names, sizes, sha256)
Only these names may exist in <root>, and only <12-hex>.png files in train_images/: any other entry (test.csv,
test_images/ or sample_submission.csv above all, which are never requested) raises before the label file or any image is
opened. Every image on disk is therefore official 'train', and ctx.usable('train') is checked before anything is read.

Labels: label_codes[diagnosis] of the image's train.csv row. expected_counts pins the per-code row counts and any
difference raises, as does a code outside label_codes, a duplicated id, a row without its image or an image without a row.

Copies and groups (no patient, eye, visit or camera field exists; split.notes). Per-image hashes (md5, size, the 1023-bit
long hash of data_engine.decontam.hashing and the vessel hash of paraguay_dr_fundus) are cached in
<raw>/_derived/aptos_hashes.json, keyed by id and file size, and computed by up to `workers` (<= 6) processes.
  * Identical copies: images within identical_max_dist (long hash) of each other, or byte-identical, are one photograph
    stored more than once. A photograph whose copies carry different grades is unreliable and none of its copies yields a
    record (skip:identical_copy_conflicting_grade); otherwise only the copy with the smallest id is kept (skip:identical_copy),
    so one photograph is not sampled twice.
  * Groups: union-find over identical copies and over pairs within near_dup_max_dist (long hash) or same_eye_max_dist
    (vessel hash), either link off when its cutoff is null; group = the smallest id of the cluster. Groups drive the
    whole-group reference dedup of build_shards. On APTOS the long hash cannot link near-duplicates: one camera's
    fixed field-of-view mask dominates it, so photographs of different eyes from the same camera lie at 0.11-0.18
    (the IDRiD near-duplicate cutoff 0.18 would chain them), while the vessel hash keeps them >= 0.25 apart. The two
    eyes of one person cannot be linked (no ids), which is why holdout_frac is 0 (every record trains, no MSV-ID
    items; holdout policy 2026-11-29): core's group hash with frac 0 puts every group on the train side.
Measured on the release: see the registry adapter_args (status, verified_counts).

Cross-entry copies: adapter_args.exclude_ids lists APTOS images that are copies of another fundus entry's HOLDOUT images
(none when the list is empty); they are skipped (skip:cross_entry_holdout_copy), so an image never trains here while it is
held out there.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import re
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.custom.paraguay_dr_fundus import vessel_hash
from data_engine.decontam.hashing import long_hash

HASH_VERSION = "aptos/long_hash+vessel_hash/v1"
ROOT_ENTRIES = {"train.csv", "train_images", "_files.json", "_complete.json"}
ID = re.compile(r"[0-9a-f]{12}")
MAX_WORKERS = 6


def check_layout(root: Path) -> list[str]:
    """Sorted ids of train_images/<id>.png; raises on any name outside ROOT_ENTRIES or the id pattern (names only:
    nothing below an unexpected entry is listed or opened)."""
    if not root.is_dir():
        raise AdapterError(f"{root}: not found (run data_engine.download aptos2019)")
    names = {p.name for p in root.iterdir()}
    extra = sorted(names - ROOT_ENTRIES)
    if extra:
        raise AdapterError(f"{root}: unexpected entries {extra[:5]}; only the training files may be on disk")
    if not {"train.csv", "train_images"} <= names:
        raise AdapterError(f"{root}: train.csv or train_images/ missing")
    ids = []
    for p in (root / "train_images").iterdir():
        if not (p.is_file() and p.suffix == ".png" and ID.fullmatch(p.stem)):
            raise AdapterError(f"unexpected entry train_images/{p.name}")
        ids.append(p.stem)
    return sorted(ids)


def read_labels(path: Path, codes: dict[str, str], expected: dict | None) -> dict[str, str]:
    """{id_code: native} from train.csv (header exactly 'id_code,diagnosis')."""
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    if not rows or [c.strip() for c in rows[0]] != ["id_code", "diagnosis"]:
        raise AdapterError(f"{path.name}: header {rows[0] if rows else None!r}, expected ['id_code', 'diagnosis']")
    out, counts = {}, Counter()
    for row in rows[1:]:
        if not row:
            continue
        if len(row) != 2 or not ID.fullmatch(row[0].strip()):
            raise AdapterError(f"{path.name}: bad row {row!r}")
        i, code = row[0].strip(), row[1].strip()
        if i in out:
            raise AdapterError(f"{path.name}: id {i} listed twice")
        if code not in codes:
            raise AdapterError(f"{path.name}: diagnosis {code!r} for {i} is not in label_codes")
        out[i] = codes[code]
        counts[code] += 1
    if expected is not None and {str(k): int(v) for k, v in expected.items()} != dict(counts):
        raise AdapterError(f"{path.name}: per-code counts {dict(sorted(counts.items()))} != expected_counts {expected}")
    return out


def _hash_one(path: str) -> dict:
    data = Path(path).read_bytes()
    with Image.open(io.BytesIO(data)) as im:
        im = im.convert("RGB")
        return {"bytes": len(data), "md5": hashlib.md5(data).hexdigest(), "size": list(im.size),
                "long": np.packbits(long_hash(im)).tobytes().hex(), "vessel": np.packbits(vessel_hash(im)).tobytes().hex()}


def image_hashes(images: dict[str, Path], cache: Path, workers: int = 1) -> dict[str, dict]:
    """{id: {bytes, md5, size, long, vessel}}; entries of the cache whose file size still matches are reused."""
    old = {}
    if cache.exists():
        c = json.loads(cache.read_text())
        if c.get("version") == HASH_VERSION:
            old = c["images"]
    out = {i: old[i] for i, p in images.items() if i in old and old[i]["bytes"] == p.stat().st_size}
    todo = sorted(set(images) - set(out))
    if todo:
        paths = [str(images[i]) for i in todo]
        if workers > 1:
            with ProcessPoolExecutor(min(workers, MAX_WORKERS)) as ex:
                res = list(ex.map(_hash_one, paths, chunksize=8))
        else:
            res = [_hash_one(p) for p in paths]
        out.update(zip(todo, res))
        cache.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache.with_name(f"{cache.stem}.{os.getpid()}.tmp{cache.suffix}")
        tmp.write_text(json.dumps({"version": HASH_VERSION, "images": {i: out[i] for i in sorted(out)}}))
        tmp.replace(cache)
    return out


def _signs(hexes: list[str]) -> np.ndarray:
    bits = np.unpackbits(np.frombuffer(bytes.fromhex("".join(hexes)), dtype=np.uint8).reshape(len(hexes), -1), axis=1)
    return np.where(bits[:, :1023], 1, -1).astype(np.float32)


def distances(hexes: list[str]) -> np.ndarray:
    s = _signs(hexes)
    return (1023 - s @ s.T) / (2 * 1023)


def plan(ids: list[str], native: dict[str, str], hashes: dict[str, dict], identical_max_dist: float,
         near_dup_max_dist: float | None, same_eye_max_dist: float | None) -> tuple[dict[str, str], dict[str, str], dict]:
    """(keep {id: group}, dropped {id: reason}, report). Identical copies: union-find over byte-identical files and long-hash
    pairs <= identical_max_dist; a copy cluster with more than one grade drops all its images, else its smallest id is
    kept. Groups: union-find over the copy links plus long-hash pairs <= near_dup_max_dist and vessel-hash pairs <=
    same_eye_max_dist (either link is off when its cutoff is None); group = smallest id."""
    n = len(ids)
    dl = distances([hashes[i]["long"] for i in ids])
    md5 = [hashes[i]["md5"] for i in ids]

    def components(pairs) -> list[int]:
        parent = list(range(n))

        def find(k: int) -> int:
            while parent[k] != k:
                parent[k] = parent[parent[k]]
                k = parent[k]
            return k
        for a, b in pairs:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[max(ra, rb)] = min(ra, rb)            # root = smallest index = smallest id
        return [find(k) for k in range(n)]
    tri = np.triu(np.ones((n, n), dtype=bool), 1)
    by_md5: dict[str, list[int]] = {}
    for k, h in enumerate(md5):
        by_md5.setdefault(h, []).append(k)
    copy_pairs = [(a, b) for a, b in zip(*np.nonzero(tri & (dl <= identical_max_dist)))]
    copy_pairs += [(ks[0], k) for ks in by_md5.values() for k in ks[1:]]
    copies = components(copy_pairs)
    link = tri & (dl <= near_dup_max_dist) if near_dup_max_dist is not None else np.zeros_like(tri)
    if same_eye_max_dist is not None:
        link |= tri & (distances([hashes[i]["vessel"] for i in ids]) <= same_eye_max_dist)
    groups = components(copy_pairs + list(zip(*np.nonzero(link))))
    keep, dropped = {}, {}
    members: dict[int, list[int]] = {}
    for k in range(n):
        members.setdefault(copies[k], []).append(k)
    conflicts = []
    for root, ks in members.items():
        grades = {native[ids[k]] for k in ks}
        if len(grades) > 1:
            conflicts.append([ids[k] for k in ks])
            for k in ks:
                dropped[ids[k]] = "identical_copy_conflicting_grade"
            continue
        keep[ids[root]] = ids[groups[root]]
        for k in ks[1:]:
            dropped[ids[k]] = "identical_copy"
    sizes = Counter(groups)
    report = {"copy_clusters": sum(len(ks) > 1 for ks in members.values()),
              "copy_images": sum(len(ks) for ks in members.values() if len(ks) > 1),
              "byte_identical_pairs": sum(len(ks) - 1 for ks in by_md5.values()),
              "conflicting_copy_clusters": sorted(conflicts),
              "groups": len(sizes), "multi_image_groups": sum(v > 1 for v in sizes.values()),
              "largest_group": max(sizes.values()) if sizes else 0}
    return keep, dropped, report


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    root_rel = a["root"]
    root = ctx.raw / root_rel
    ids = check_layout(root)                          # names only; raises before anything is opened
    if not ctx.usable("train"):
        return
    native = read_labels(root / "train.csv", {str(k): v for k, v in a["label_codes"].items()}, a.get("expected_counts"))
    missing = sorted(set(native) - set(ids))
    unlabelled = sorted(set(ids) - set(native))
    if missing or unlabelled:
        raise AdapterError(f"train.csv rows without image {missing[:3]} / images without row {unlabelled[:3]}")
    images = {i: root / "train_images" / f"{i}.png" for i in ids}
    hashes = image_hashes(images, ctx.raw / "_derived" / "aptos_hashes.json", int(a.get("workers") or 1))
    keep, dropped, report = plan(ids, native, hashes, float(a["identical_max_dist"]),
                                 None if a.get("near_dup_max_dist") is None else float(a["near_dup_max_dist"]),
                                 None if a.get("same_eye_max_dist") is None else float(a["same_eye_max_dist"]))
    excluded = set(a.get("exclude_ids") or [])
    unknown = sorted(excluded - set(ids))
    if unknown:
        raise AdapterError(f"exclude_ids not in the release: {unknown[:3]}")
    for reason in dropped.values():
        ctx.stats[f"skip:{reason}"] += 1
    ctx.stats["groups"] = report["groups"]
    for i in ids:
        if i not in keep:
            continue
        if i in excluded:
            ctx.stats["skip:cross_entry_holdout_copy"] += 1
            continue
        rel = f"{root_rel}/train_images/{i}.png"
        yield ctx.record(images[i], rel, "train", labels=[native[i]], group_override=keep[i],
                         size=list(hashes[i]["size"]))
