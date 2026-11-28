"""OtitisMediaKPJ adapter (registry otitismediakpj_diagnosis; download_group otitismediakpj).

Layout (verified 2026-11-28 on Dataset.zip, figshare file 67138391: 793 file members, all extracted after the member
review recorded in fetch_config otitismediakpj.extract), below <raw>/'Final Dataset 1992025 - Copy'/:
  <class folder>/Processed_<name>.jpg   793 RGB JPEGs of about 862-880 px square: a circular otoscope field on black
      (a few frames fill the square), AOM 98, CAOM 85, CIOM 103, COMC 62, NORMAL 308, OME 137 (adapter_args).
The release has no split (no split folder, list or split word in any name; the record mentions none), so every image is
official 'train'. Anything else below the root (a seventh folder, a loose file, a name not Processed_*.jpg, a count other
than expected_counts) raises before an image is opened.

Labels: the class folder through adapter_args.label_values (the archive's verbatim folder names = natives).
Byte-identical copies (md5) keep the smallest relpath (skip:duplicate_image): 17 pairs, all within one class (ten
'Processed_22125.<n>.jpg' / 'Processed_22125.<n>(1).jpg' pairs in NORMAL and seven pairs of nearby counters of one date,
e.g. CIOM 28725.15 = 28725.16).

Groups (split.group_key near_duplicate_cluster): no patient, ear or exam id is published. Most names read
Processed_<day><month>25.<counter>.jpg (29 capture dates in 2025 and a counter; recorded per record as `session`), but
one date holds many patients and the counters repeat within a date across class folders (46 names occur in two or more
folders, always different images), so a name identifies neither a patient nor an exam. Images are therefore joined by
union-find over near-duplicate links computed on the CENTRE CROP (the square inscribed in the circular field,
adapter_args.near_dup_crop of the shorter side): on whole frames the shared black corners pull every pair together
(pairs of different classes, always different ears, reach long-hash 0.156 and, below 0.30, a thumbnail MAD of 8.9),
while on the centre crop no pair of different classes lies below 0.297 and none up to 0.45 has a crop MAD below 12.6
(nor below 13.4 up to 0.40). Calibration (2026-11-28,
all 793 images; every same-class pair a tier links above distance 0.30 viewed, plus samples of the closer bands and of
the near misses): linked pairs are consecutive captures of one ear (counter n, n+1 on one date); same-class pairs left
out are different ears that look alike (two sessions with the same device settings). Tiers [0.25, none], [0.40, 12],
[0.45, 11]; the last also joins two pairs of different normal ears (MAD 9.5 and 9.9), which only merges groups. Result:
643 groups for the 776 records, 128 of them with 2-3 records, no link between classes. Links are cached in
<raw>/_derived/near_dup_pairs.json (keyed by every image's relpath and md5 and by the settings).
Conflicting labels: a group whose records carry more than one label is dropped whole and counted
(conflicting_label_clusters, skip:conflicting_label_cluster); none in this release.
Both ears of one patient cannot be joined without an id, so the holdout (core's group hash, holdout_frac 0.08, keyed by
the download group) stays somewhat optimistic.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.custom.near_dup_tiers import BLOCK, _atomic_write, _tiers, linked, union_groups
from data_engine.decontam.hashing import long_hash
from data_engine.guard import assert_not_quarantined

NAME = re.compile(r"^Processed_[^/]+\.jpg$")
SESSION = re.compile(r"^Processed_(?P<s>\d{3,5})[.,]\d+(?:\(1\))?\.jpg$")


def _md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def session_of(name: str) -> str | None:
    """'16325' for Processed_16325.41.jpg (capture date 16 March 2025 as the file names write it), None for the names
    without a date (Processed_IMAGE002.jpg, Processed_I0012.jpg, Processed_3.jpg, ...)."""
    m = SESSION.match(name)
    return m["s"] if m and m["s"].endswith("25") else None


def centre_crop(img: Image.Image, frac: float) -> Image.Image:
    """The centred square of side int(frac x the shorter side) (frac 0.70: the square inscribed in a circular field that
    spans the frame). Truncated as in the calibration: a one-pixel change of the crop moves pairs near a tier bound."""
    w, h = img.size
    s = max(1, int(min(w, h) * frac))
    x0, y0 = (w - s) // 2, (h - s) // 2
    return img.crop((x0, y0, x0 + s, y0 + s))


def crop_pairs(paths: dict[str, Path], md5s: dict[str, str], tiers, thumb: int, frac: float, cache: Path) -> list[list]:
    """near_dup_tiers.tiered_pairs on the centre crop: [[relpath a, relpath b, long-hash distance, thumbnail MAD], ...]
    (a < b) for every pair whose crop distance and thumb x thumb grey crop MAD satisfy one tier [max_dist, max_mad].
    Cached in `cache`, keyed by (relpath, md5) of every image and by the settings."""
    rels = sorted(paths)
    tiers = _tiers(tiers)
    if not 0 < float(frac) <= 1:
        raise ValueError(f"near_dup_crop must be in (0, 1]: {frac!r}")
    settings = {"method": "centre-crop long_hash+thumb_mad tiers", "crop": float(frac),
                "crop_side": "int(crop x shorter side), centred", "tiers": [[d, m] for d, m in tiers], "thumb": int(thumb)}
    images = [[r, md5s[r]] for r in rels]
    if cache.exists():
        c = json.loads(cache.read_text())
        if c.get("images") == images and c.get("settings") == settings:
            return c["pairs"]
    bits, thumbs = [], []
    for r in rels:
        with Image.open(paths[r]) as im:
            crop = centre_crop(im.convert("RGB"), float(frac))
        bits.append(long_hash(crop))
        thumbs.append(np.asarray(crop.convert("L").resize((thumb, thumb), Image.BILINEAR), dtype=np.float32))
    signs = np.where(np.stack(bits), 1.0, -1.0).astype(np.float32) if rels else np.zeros((0, 1), np.float32)
    n_bits = signs.shape[1]
    max_d = max(d for d, _ in tiers)
    pairs = []
    for start in range(0, len(rels), BLOCK):
        dist = (n_bits - signs[start:start + BLOCK] @ signs.T) / (2 * n_bits)
        for i, j in zip(*np.nonzero(dist <= max_d)):
            a, b = start + int(i), int(j)
            if b <= a:
                continue
            d = float(dist[i, j])
            mad = float(np.abs(thumbs[a] - thumbs[b]).mean())
            if linked(d, mad, tiers):
                pairs.append([rels[a], rels[b], round(d, 4), round(mad, 3)])
    _atomic_write(cache, json.dumps({"settings": settings, "images": images, "pairs": pairs}, indent=0))
    return pairs


def list_images(root: Path, label_values: dict, expected: dict) -> list[tuple[str, Path]]:
    """[(native, path)] of <root>/<class folder>/Processed_*.jpg, sorted. Raises on a folder set other than
    label_values, on any entry that is not a Processed_*.jpg file, and on a per-class count other than expected."""
    if not root.is_dir():
        raise AdapterError(f"otitismediakpj: {root} does not exist")
    folders = sorted(p.name for p in root.iterdir())
    if folders != sorted(label_values):
        raise AdapterError(f"otitismediakpj: {root} holds {folders}; expected exactly the class folders "
                           f"{sorted(label_values)}")
    out = []
    for folder in folders:
        native = label_values[folder]
        files = sorted((root / folder).iterdir())
        bad = [p.name for p in files if not (p.is_file() and NAME.match(p.name))]
        if bad:
            raise AdapterError(f"otitismediakpj: unexpected entries in {folder}/: {bad[:5]}")
        if len(files) != int(expected[native]):
            raise AdapterError(f"otitismediakpj: {folder} holds {len(files)} images, expected {expected[native]}")
        out += [(native, p) for p in files]
    return out


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    if not ctx.usable("train"):              # every image is official train (no split in the release)
        return
    images = list_images(ctx.raw / a["root"], dict(a["label_values"]), a["expected_counts"])
    path_of = {p.relative_to(ctx.raw).as_posix(): p for _, p in images}
    native_of = {p.relative_to(ctx.raw).as_posix(): nat for nat, p in images}
    md5s = {rel: _md5(p) for rel, p in path_of.items()}

    first: dict[str, str] = {}
    copies = {}
    for rel in sorted(native_of):            # byte-identical copies: keep the smallest relpath
        if md5s[rel] in first:
            copies[rel] = first[md5s[rel]]
        else:
            first[md5s[rel]] = rel

    pairs = crop_pairs(path_of, md5s, a["near_dup_tiers"], int(a.get("near_dup_thumb", 64)),
                       float(a.get("near_dup_crop", 0.70)), ctx.raw / "_derived" / "near_dup_pairs.json")
    root_of = union_groups(sorted(native_of), [(x, y) for x, y, _, _ in pairs] + list(copies.items()))
    labels_of = defaultdict(set)
    for rel, g in root_of.items():
        labels_of[g].add(native_of[rel])
    conflicted = {g for g, labs in labels_of.items() if len(labs) > 1}
    kept = [rel for rel in native_of if root_of[rel] not in conflicted and rel not in copies]
    size = Counter(root_of[rel] for rel in kept)                                   # records per group
    ctx.stats["near_dup_pairs"] += len(pairs)
    ctx.stats["conflicting_label_clusters"] += len(conflicted)
    ctx.stats["groups"] += len(size)
    ctx.stats["records_in_multi_record_groups"] += sum(k for k in size.values() if k > 1)
    ctx.stats["largest_group"] = max(ctx.stats["largest_group"], max(size.values(), default=0))
    for nat, p in images:
        rel = p.relative_to(ctx.raw).as_posix()
        g = root_of[rel]
        if g in conflicted:
            ctx.stats["skip:conflicting_label_cluster"] += 1
            continue
        if rel in copies:
            ctx.stats["skip:duplicate_image"] += 1
            continue
        with Image.open(p) as im:
            w, h = im.size
        yield ctx.record(p, rel, "train", labels=[nat], size=[w, h], group_override=g, cluster_size=size[g],
                         session=session_of(p.name))
