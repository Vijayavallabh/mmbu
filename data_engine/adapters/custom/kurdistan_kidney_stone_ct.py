"""Axial kidney CT slices, stone / non-stone (registry kurdistan_kidney_stone_ct).

Layout (verified 2026-12-27 on the rar): <raw>/Kindey Stone Dataset/Original/{Stone,Non-Stone}/
P<patient>_<FA|ME|RA>_<M|F>_<S|NS>_I<n>.<jpg|png>, 1,577 + 1,787 images of 201 numbers. The augmented copies are never
extracted. Label = class folder, which must agree with the S / NS code of the name; another folder, name or count raises
before an image is opened. No official split.

Groups: one number holds one class only, but the same examination often occurs under two numbers (once with its Stone and
once with its Non-Stone slices, or twice in one class). Numbers are therefore joined when any two of their images lie
within adapter_args.link_dist (long-hash distance), or within adapter_args.body_link_dist after both are cut to the box of
the body: Rania's images are free crops of the screen, and the same slice in another crop is far away in the plain hash
(P151 and P190: 0.47, body box 0.00). Group = smallest number of the joined ones ('P066').
Dropped and counted: images with coloured pixels (screen texts, almost all in Stone; adapter_args.colour), images with a
white viewer frame (bright pixels in all four corners, all in Non-Stone; adapter_args.frame), images that have a near copy
(either distance <= adapter_args.conflict_dist) under the other label, and byte copies (smallest relpath kept).
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from typing import Iterator

import numpy as np
from PIL import Image

from data_engine.adapters.core import AdapterError, Context, walk_images
from data_engine.adapters.custom.near_dup_tiers import _atomic_write, tiered_pairs, union_groups
from data_engine.decontam.hashing import long_hash
from data_engine.guard import assert_not_quarantined

NAME = re.compile(r"^(?P<label>Stone|Non-Stone)/(?P<p>P\d{3})_(?:FA|ME|RA)_[MF]_(?P<c>N?S)_I\d+\.(?:jpe?g|png)$", re.I)
CODE = {"S": "Stone", "NS": "Non-Stone"}


def body_box(img: Image.Image) -> Image.Image:
    """The image cut to the rows and columns with more than 8% of pixels above grey level 40 (whole image if under 10 px)."""
    g = img.convert("L")
    m = np.asarray(g) > 40
    r, c = np.nonzero(m.mean(1) > 0.08)[0], np.nonzero(m.mean(0) > 0.08)[0]
    if len(r) < 10 or len(c) < 10:
        return g
    return g.crop((int(c[0]), int(r[0]), int(c[-1]) + 1, int(r[-1]) + 1))


def body_pairs(paths: dict, max_dist: float, cache) -> list[list]:
    """[[relpath a, relpath b, long-hash distance of the body boxes], ...] up to max_dist, a < b; cached like tiered_pairs."""
    rels = sorted(paths)
    if cache.exists():
        c = json.loads(cache.read_text())
        if c.get("images") == rels and c.get("max_dist") == max_dist:
            return c["pairs"]
    bits = []
    for r in rels:
        with Image.open(paths[r]) as im:
            bits.append(long_hash(body_box(im).resize((256, 256)).convert("RGB")))
    s = np.where(np.stack(bits), 1.0, -1.0).astype(np.float32)
    dist = (s.shape[1] - s @ s.T) / (2 * s.shape[1])
    pairs = [[rels[i], rels[j], round(float(dist[i, j]), 4)] for i, j in zip(*np.nonzero(dist <= max_dist)) if i < j]
    _atomic_write(cache, json.dumps({"max_dist": max_dist, "images": rels, "pairs": pairs}, indent=0))
    return pairs


def coloured_pixels(img: Image.Image, spread: int) -> int:
    """Pixels whose largest and smallest RGB values differ by more than `spread` grey levels."""
    a = np.asarray(img.convert("RGB")).astype(np.int16)
    return int((a.max(2) - a.min(2) > spread).sum())


def has_frame(img: Image.Image, level: int, min_px: int) -> bool:
    """True when each of the four corner boxes (15% of the width and height) holds min_px pixels brighter than level."""
    g = np.asarray(img.convert("L"))
    y, x = int(g.shape[0] * 0.15), int(g.shape[1] * 0.15)
    return all(int((c > level).sum()) >= min_px for c in (g[:y, :x], g[:y, -x:], g[-y:, :x], g[-y:, -x:]))


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    if not ctx.usable("train"):              # no official split
        return
    root = ctx.raw / a["root"]
    path_of, label_of, number_of = {}, {}, {}
    for r in walk_images(root):
        m = NAME.match(r)
        if not m or CODE[m["c"].upper()] != m["label"]:
            raise AdapterError(f"kurdistan_kidney_stone_ct: unexpected file {r}")
        rel = f"{a['root']}/{r}"
        path_of[rel], label_of[rel], number_of[rel] = root / r, m["label"], m["p"].upper()
    counts = dict(Counter(label_of.values()))
    if counts != {k: int(v) for k, v in a["expected_counts"].items()}:
        raise AdapterError(f"kurdistan_kidney_stone_ct: class folders {counts}, expected {a['expected_counts']}")
    pairs = tiered_pairs(path_of, [[float(a["link_dist"]), None]], 64, ctx.raw / "_derived" / "near_dup_pairs.json")
    pairs = [p[:3] for p in pairs] + body_pairs(path_of, float(a["body_link_dist"]), ctx.raw / "_derived" / "body_pairs.json")
    group_of = union_groups(sorted(set(number_of.values())), [(number_of[x], number_of[y]) for x, y, _ in pairs])
    conflict = {r for x, y, d in pairs if label_of[x] != label_of[y] and d <= float(a["conflict_dist"]) for r in (x, y)}
    ctx.stats["patient_numbers"] += len(group_of)
    ctx.stats["groups"] += len(set(group_of.values()))
    spread, min_px = (int(v) for v in a["colour"])
    level, frame_px = (int(v) for v in a["frame"])
    seen: set[str] = set()
    for rel in sorted(path_of):
        if rel in conflict:
            ctx.stats["skip:conflicting_label"] += 1
            continue
        md5 = hashlib.md5(path_of[rel].read_bytes()).hexdigest()
        if md5 in seen:
            ctx.stats["skip:duplicate_image"] += 1
            continue
        seen.add(md5)
        with Image.open(path_of[rel]) as im:
            size = list(im.size)
            if coloured_pixels(im, spread) >= min_px:
                ctx.stats["skip:coloured_mark"] += 1
                continue
            if has_frame(im, level, frame_px):
                ctx.stats["skip:viewer_frame"] += 1
                continue
        yield ctx.record(path_of[rel], rel, "train", labels=[label_of[rel]], size=size,
                         group_override=group_of[number_of[rel]], patient_number=number_of[rel])
