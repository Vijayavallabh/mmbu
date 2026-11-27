"""Red Lesion Endoscopy adapter (registry entry red_lesion_endoscopy, download_group red_lesion_endoscopy).

Layout (verified 2026-11-27 on the 6,590 Set 1 members range-fetched and decrypted from dataset.zip; fetch_config
red_lesion_endoscopy.extract), below <raw>/Set 1/:
  A/Set1_<n>.<ext>  3,295 RGB frames, n = 1..3295 without gaps, square, in five size runs: 1-1329 PNG 320 x 320, 1330-2108
                    PNG 360 x 360, 2109-2806 JPEG 576 x 576, 2807-2827 JPEG 288 x 288 (except 2825: 648 x 648), 2828-3295
                    BMP 256 x 256 (24-bit)
  B/Set1_<n>.<ext>  3,295 masks with the frame's name and size (no mismatch): RGB PNG for 1-1329, grey PNG for 1330-2108,
                    grey JPEG for 2109-2827, 1-bit BMP for 2828-3295; white = red lesion. Lossless masks hold only 0 and 255;
                    the 21 lesion JPEG masks have 2-16 pixels in 30-225 (the 698 empty JPEG masks are exactly 0)
  Set 2/ (the official evaluation sequence, 600 PNG frames) was never fetched; if it is ever on disk, the adapter raises
  before anything is listed (name check only). Every Set 1 frame is official 'train' (the paper's training set; its
  80/20 training/validation cut is unpublished), decided from the folder before any file is opened.

Labels (adapter_args.label_values): 'Lesion' when the cleaned mask is non-empty, else 'No lesion'. Mask cleaning: grey
value >= mask_threshold (128), then 8-connected components under min_area (64) px are erased. Measured: 1,131 masks are
non-empty and 2,164 empty, exactly the paper's Table 1 (642 PNG, 21 JPEG and all 468 BMP masks are non-empty; the
central-directory guess of 1,122 counted 9 identical BMP masks as empty, but they mark the whole field of view). Only 10
of the 1,388 raw components are smaller than 128 px: eight single pixels (Set1_1334, 3051, 3121), a 25-px sliver between
polygon edges (1334) and a 56-px island inside a mask hole (1327), all erased by min_area; the next smallest are thin
annotated streaks of 148-300 px, kept. The cleaned 0/1 map is written once to <raw>/_derived/masks_t<threshold>_a<min_area>/
Set1_<n>.png (mask_values {1: Lesion}); a new setting gets a new folder. A lesion record carries the mask, one box per
component (largest first; 1-5 per frame, none above 10) and the label; a no-lesion record carries the label only.
Many lesion masks cover the whole blood-filled field of view (largest box >= 85% of the frame in 625 of the 1,129 lesion
records, mostly the 320 x 320 frames); they are kept as annotated.

Duplicates: 56 pairs of byte-identical frames (md5): 55 pairs of empty-mask frames inside Set1_1335-2108 (e.g. 1335 =
1539, 1371 = 2099) and Set1_2823 = 2824 (288 x 288 JPEG). The first copy is kept when the copies' cleaned masks are equal
(skip:duplicate_frame, 55); 2823 and 2824 carry different masks (1,641 vs 14,968 px, IoU 0.03), so both are dropped
(skip:duplicate_mask_conflict, 2).

Groups (split.group_key frame_block): no patient, video or device id is published, so the group is a 50-frame block of
one format ('<format>_<(n - 1) // 50>', 68 blocks), and blocks are merged (union-find) over every byte-identical pair and
every near-identical pair. Near-identical (near_identical_pairs): long-hash distance <= near_dup_max_dist (0.30), the same
size, and a mean absolute grey difference <= near_dup_max_mad (3.0) between 64 x 64 thumbnails. Measured 2026-11-27 (all
cross-block pairs up to hash distance 0.30, sampled visually): the long hash alone does not separate the cases.
Re-exported copies (the BMP run Set1_3218-3246 ~ 3262-3288 at distance 0.010-0.031, MAD 0.1-0.5, with independently drawn
masks of IoU 0.63-0.92; 3029 ~ 3065 at 0.133, MAD 1.4) and the same scene in two blocks (2800/2801 at 0.041, 2600/2601 at
0.078, 3126/3166 at 0.231; MAD 0.9-2.7) are linked, while low-texture lookalikes of different scenes start at
hash distance 0.102 (2336/2399, 2348/2406, 1537/1727) with MAD 22-27. Cross-block pairs at MAD 3-8 are frames of one
sequence with more camera motion (e.g. 2199/2201 at 0.111, MAD 3.2, not linked); a cut above 3 chains whole sequences
(MAD <= 8: one 677-frame JPEG group). Result: 690 near-identical pairs (132 across blocks) and 46 groups, of which 5 are
merged: png_26-png_42 without png_37 (703 records; byte-identical pairs, 34 Lesion / 669 No lesion),
bmp_62-bmp_65 (195), jpg_51-jpg_53 (150), bmp_60+bmp_61 (100) and jpg_55+jpg_56 (75). The holdout is core's group hash
(holdout_frac 0.08): png_10 alone (Set1_501-550, 50 No lesion records); the next group by hash is the 703-record merged
group (0.108).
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
from scipy import ndimage

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.masks import EIGHT, components
from data_engine.decontam.hashing import long_hash
from data_engine.guard import assert_not_quarantined

SET1, SET2 = "Set 1", "Set 2"            # Set 2 = the official evaluation sequence: never fetched, listed or opened
NAME = re.compile(r"^Set1_(?P<n>[1-9]\d*)\.(?P<ext>png|jpg|bmp)$")
FORMAT_ORDER = ("png", "jpg", "bmp")


def _md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_write(dst: Path, write) -> None:
    tmp = dst.with_name(f"{dst.stem}.{os.getpid()}.tmp{dst.suffix}")
    write(tmp)
    tmp.replace(dst)


def block_name(n: int, ext: str, block_size: int) -> str:
    """The frame block of Set1_<n>.<ext>: '<format>_<(n - 1) // block_size>' (split.notes)."""
    return f"{ext}_{(n - 1) // block_size}"


def block_key(name: str) -> tuple[int, int]:
    """Sort key of a block name: format order (png, jpg, bmp), then index."""
    ext, idx = name.rsplit("_", 1)
    return FORMAT_ORDER.index(ext), int(idx)


def list_pairs(root: Path, format_blocks: dict, expected: int) -> list[tuple[int, str, Path, Path]]:
    """[(n, ext, frame path, mask path)] of <root>/A and <root>/B in frame order. Raises on layout drift: a file name
    outside Set1_<n>.<png|jpg|bmp> (also a leftover .part), an extension other than the one of n's format block, a frame
    without its mask (or the reverse), or a count other than `expected`."""
    names = {}
    for sub in ("A", "B"):
        found = {}
        for p in (root / sub).iterdir():
            m = NAME.match(p.name)
            if not m:
                raise AdapterError(f"red_lesion_endoscopy: unexpected file {p}")
            n, ext = int(m["n"]), m["ext"]
            lo, hi = format_blocks[ext]
            if not lo <= n <= hi:
                raise AdapterError(f"red_lesion_endoscopy: {p.name} lies outside the {ext} block {lo}-{hi}")
            found[n] = p
        names[sub] = found
    if {n: p.name for n, p in names["A"].items()} != {n: p.name for n, p in names["B"].items()}:
        raise AdapterError("red_lesion_endoscopy: frame and mask file names differ (incomplete fetch?)")
    if len(names["A"]) != expected:
        raise AdapterError(f"red_lesion_endoscopy: {len(names['A'])} frame/mask pairs, expected {expected}")
    return [(n, names["A"][n].suffix[1:], names["A"][n], names["B"][n]) for n in sorted(names["A"])]


def clean_mask(path: Path, threshold: int, min_area: int) -> np.ndarray:
    """0/1 uint8 lesion map: grey value >= threshold, with 8-connected components under min_area erased."""
    with Image.open(path) as m:
        fg = np.asarray(m.convert("L")) >= threshold
    lab, k = ndimage.label(fg, structure=EIGHT)
    if k:
        areas = np.bincount(lab.ravel())
        fg &= areas[lab] >= min_area
    return fg.astype(np.uint8)


def near_identical_pairs(paths: dict[str, Path], max_dist: float, max_mad: float, thumb: int,
                         cache: Path) -> list[list]:
    """[[relpath a, relpath b, long-hash distance, thumbnail MAD], ...] of near-identical frames: 1023-bit long DCT hash
    (data_engine.decontam.hashing.long_hash) distance <= max_dist, the same pixel size, and a mean absolute grey-level
    difference <= max_mad between their thumb x thumb grey thumbnails (bilinear). The pixel check keeps re-exported or
    consecutive frames and drops the low-texture lookalikes that the hash alone links. Cached in `cache`; recomputed when
    the frame list or a setting changes."""
    rels = sorted(paths)
    settings = {"method": "long_hash+thumb_mad", "max_dist": max_dist, "max_mad": max_mad, "thumb": thumb}
    if cache.exists():
        c = json.loads(cache.read_text())
        if c.get("frames") == rels and c.get("settings") == settings:
            return c["pairs"]
    bits, thumbs, sizes = [], [], []
    for r in rels:
        with Image.open(paths[r]) as im:
            rgb = im.convert("RGB")
        sizes.append(rgb.size)
        bits.append(long_hash(rgb))
        thumbs.append(np.asarray(rgb.convert("L").resize((thumb, thumb), Image.BILINEAR), dtype=np.float32))
    signs = np.where(np.stack(bits), 1.0, -1.0).astype(np.float32)      # +-1 sums stay exact in float32
    n_bits = signs.shape[1]
    dist = (n_bits - signs @ signs.T) / (2 * n_bits)
    pairs = []
    for i, j in zip(*np.nonzero(np.triu(dist <= max_dist, 1))):
        if sizes[i] != sizes[j]:
            continue
        mad = float(np.abs(thumbs[i] - thumbs[j]).mean())
        if mad <= max_mad:
            pairs.append([rels[i], rels[j], round(float(dist[i, j]), 4), round(mad, 3)])
    cache.parent.mkdir(parents=True, exist_ok=True)
    payload = {"settings": settings, "frames": rels, "pairs": pairs}
    _atomic_write(cache, lambda p: p.write_text(json.dumps(payload, indent=0)))
    return pairs


def merge_blocks(block_of: dict[str, str], links) -> dict[str, str]:
    """{block: group}: blocks joined (union-find) over linked frame pairs [(relpath a, relpath b), ...] in different
    blocks. A merged group is named by its blocks in format and index order, joined by '+' ('png_26+png_30+...'); a block
    linked to no other keeps its own name."""
    parent = {b: b for b in block_of.values()}

    def find(b: str) -> str:
        while parent[b] != b:
            parent[b] = parent[parent[b]]
            b = parent[b]
        return b

    for a, b in links:
        ra, rb = find(block_of[a]), find(block_of[b])
        if ra != rb:
            parent[max(ra, rb, key=block_key)] = min(ra, rb, key=block_key)
    joined: dict[str, list[str]] = defaultdict(list)
    for b in parent:
        joined[find(b)].append(b)
    return {b: "+".join(sorted(joined[find(b)], key=block_key)) for b in parent}


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    if (ctx.raw / SET2).exists():            # name check only: the folder is never listed or opened
        raise AdapterError(f"red_lesion_endoscopy: official test folder {ctx.raw / SET2} is on disk (it must never be "
                           "fetched)")
    if not ctx.usable("train"):              # every Set 1 frame is official train, decided before any file is opened
        return
    root = ctx.raw / SET1
    format_blocks = {k: tuple(v) for k, v in a["format_blocks"].items()}
    pairs = list_pairs(root, format_blocks, int(a["expected_frames"]))
    threshold, min_area = int(a.get("mask_threshold", 128)), int(a["min_area"])
    lesion, empty = ctx.map_value("lesion"), ctx.map_value("empty")
    rel_of = {n: p.relative_to(ctx.raw).as_posix() for n, _, p, _ in pairs}
    block_of = {rel_of[n]: block_name(n, ext, int(a.get("block_size", 50))) for n, ext, _, _ in pairs}

    copies: dict[str, list[int]] = defaultdict(list)       # byte-identical frames (md5)
    for n, _, frame, _ in pairs:
        copies[_md5(frame)].append(n)
    links = [(rel_of[ns[0]], rel_of[k]) for ns in copies.values() for k in ns[1:]]
    near = []
    if a.get("near_dup_max_mad") is not None:
        near = near_identical_pairs({rel_of[n]: p for n, _, p, _ in pairs}, float(a["near_dup_max_dist"]),
                                    float(a["near_dup_max_mad"]), int(a.get("near_dup_thumb", 64)),
                                    ctx.raw / "_derived" / "near_identical_pairs.json")
        links += [(x, y) for x, y, _, _ in near]
    group_of = merge_blocks(block_of, links)
    ctx.stats["near_identical_pairs"] += len(near)
    ctx.stats["near_identical_pairs_across_blocks"] += sum(block_of[x] != block_of[y] for x, y, _, _ in near)

    derived = ctx.raw / "_derived" / f"masks_t{threshold}_a{min_area}"    # per-setting folder: never a stale map
    derived.mkdir(parents=True, exist_ok=True)
    mask_of = {n: mask for n, _, _, mask in pairs}

    def label_map(n: int) -> tuple[np.ndarray, Path]:
        dst = derived / f"Set1_{n}.png"
        if dst.exists():
            return np.asarray(Image.open(dst)), dst
        lm = clean_mask(mask_of[n], threshold, min_area)
        _atomic_write(dst, lambda p: Image.fromarray(lm).save(p, format="PNG"))
        return lm, dst

    drop: set[int] = set()
    for ns in copies.values():               # keep the first copy, or none when the copies' cleaned masks differ
        if len(ns) < 2:
            continue
        ctx.stats["duplicate_frame_sets"] += 1
        first = label_map(ns[0])[0]
        if all(np.array_equal(first, label_map(k)[0]) for k in ns[1:]):
            drop.update(ns[1:])
            ctx.stats["skip:duplicate_frame"] += len(ns) - 1
        else:
            drop.update(ns)
            ctx.stats["skip:duplicate_mask_conflict"] += len(ns)
    groups = Counter()
    for n, ext, frame, mask in pairs:
        if n in drop:
            continue
        rel = rel_of[n]
        with Image.open(frame) as im:
            w, h = im.size
        lm, dst = label_map(n)
        if lm.shape != (h, w):
            ctx.stats["skip:mask_size_mismatch"] += 1
            continue
        group = group_of[block_of[rel]]
        groups[group] += 1
        fields = {"size": [w, h], "frame": n, "block": block_of[rel], "group_override": group}
        if lm.any():
            boxes = [[float(t) for t in b] for b in components(lm, 1, min_area)]
            fields.update(labels=[lesion], mask=str(dst), mask_values={"1": lesion}, mask_labels=[lesion], boxes=boxes,
                          box_labels=[lesion] * len(boxes))
            ctx.stats["lesion_components"] += len(boxes)
        else:
            fields["labels"] = [empty]
        ctx.stats[f"frames:{ext}:{w}x{h}"] += 1
        yield ctx.record(frame, rel, "train", **fields)
    ctx.stats["groups"] += len(groups)
    ctx.stats["merged_groups"] += sum("+" in g for g in groups)
    ctx.stats["frames_in_merged_groups"] += sum(k for g, k in groups.items() if "+" in g)
