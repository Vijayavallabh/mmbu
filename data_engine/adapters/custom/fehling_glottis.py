"""Fehling et al. 2020 adapter (registry fehling_glottis; download_group fehling_glottis).

Layout (verified 2026-11-30 on version_1-1.zip of Zenodo 7395763, version 1.1; member review in fetch_config
fehling_glottis.extract): only the official training folder is extracted,
  <raw>/version_1-1/dataset/train/<n>_rgb.png   the high-speed videoendoscopy frame, n = 00001..10000 (RGB, 256 x 256)
  <raw>/version_1-1/dataset/train/<n>_mask.png  its reference mask (8-bit grey, 256 x 256): 0 background, 1 glottis,
                                                2 right vocal fold, 3 left vocal fold (dataset/README_dataset.txt)
The release's INFO_subjects.xlsx (read at the review, not extracted) gives the 100 training sequences as frames
100k+1..100k+100 (k = 0..99), one subject each, 100 consecutive frames at 4,000 fps. The validation and test folders, the
authors' network and its predictions, code and documentation are never extracted; anything below <raw> other than the
training folder (adapter_args.never_open, or any other entry) raises before a mask is read, as does a missing or extra file
in the training folder, a frame or mask size other than adapter_args.size, or a mask value outside 0-3.

Labels (adapter_args.mask_values): the three structures of each mask. In every training mask the right vocal fold (2) lies
left of the left vocal fold (3) in the image (the usual laryngoscopic mirror view; checked on all 10,000 masks at the
review), the glottis between them. A frame is usable when both vocal folds have a component of at least adapter_args.min_area
px and the glottis is either closed (no pixel of value 1: 1,097 frames) or has such a component (skip:glottis_below_min_area
otherwise: a sliver of a closing glottis). Boxes: the 8-connected components of at least min_area px of each structure
present, largest first per structure; count = number of boxes.

Frames per sequence (adapter_args.max_per_sequence): 100 consecutive frames span about five glottal cycles, so at most k
usable frames per sequence are kept, spread over the sequence's range of glottal area: sorted by (glottal area, frame
number) and taken at evenly spaced ranks (closed and widest opening included). Group = the sequence ('seq<001-100>', the
INFO_subjects.xlsx row order; split.group_key video_id); train / holdout = core's group hash (holdout_frac).
"""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.masks import components
from data_engine.guard import assert_not_quarantined

ALLOWED_TOP_LEVEL = {"_downloads", "_derived", "download_log.jsonl"}


def check_layout(raw: Path, root: str, n_frames: int, never_open: list[str]) -> Path:
    """<raw>/<root> after the guards: no never_open path below <raw> or <raw>/_downloads, nothing beside the folders of
    <root> on the way down from <raw>, and exactly the n_frames frame / mask pairs in <root>."""
    for name in never_open:
        name = name.rstrip("/")
        if (raw / name).exists() or (raw / "_downloads" / name).exists():
            raise AdapterError(f"fehling_glottis: {name} is under {raw}: official validation / test or never-used "
                               "material, never read")
    parts = Path(root).parts
    here = raw
    for i, part in enumerate(parts):
        top = {p.name for p in here.iterdir()}
        allowed = {part} | (ALLOWED_TOP_LEVEL if i == 0 else set())
        if part not in top or top - allowed:
            raise AdapterError(f"fehling_glottis: {here} holds {sorted(top)}; expected only {sorted(allowed)}")
        here = here / part
    names = {p.name for p in here.iterdir()}
    want = {f"{n:05d}_{s}.png" for n in range(1, n_frames + 1) for s in ("rgb", "mask")}
    if names != want:
        raise AdapterError(f"fehling_glottis: {here} differs from {n_frames} frame / mask pairs: extra "
                           f"{sorted(names - want)[:5]}, missing {sorted(want - names)[:5]}")
    return here


def scan_frame(base: Path, n: int, size: tuple[int, int], values: dict[int, str], min_area: int) -> dict:
    """Areas and boxes per structure of frame n; raises on a size other than `size` or a value outside 0 / values."""
    with Image.open(base / f"{n:05d}_rgb.png") as im:
        isz = im.size
    with Image.open(base / f"{n:05d}_mask.png") as m:
        msz, mode = m.size, m.mode
        a = np.asarray(m)
    if isz != size or msz != size:
        raise AdapterError(f"fehling_glottis: frame {n:05d} is {isz}, its mask {msz}; expected {size}")
    if mode != "L":
        raise AdapterError(f"fehling_glottis: mask {n:05d}_mask.png has mode {mode} (expected 8-bit grey)")
    vals = set(np.unique(a).tolist())
    if not vals <= {0} | set(values):
        raise AdapterError(f"fehling_glottis: mask {n:05d}_mask.png holds values {sorted(vals)}")
    areas = {v: int((a == v).sum()) for v in values}
    boxes = {v: [[float(t) for t in b] for b in components(a, v, min_area)] if areas[v] else [] for v in values}
    return {"n": n, "areas": areas, "boxes": boxes}


def pick_frames(frames: list[dict], k: int, glottis: int) -> list[dict]:
    """At most k frames spread over the glottal-area range: sorted by (glottal area, n), the ones at evenly spaced ranks."""
    order = sorted(frames, key=lambda f: (f["areas"][glottis], f["n"]))
    m = len(order)
    if m <= k:
        return order
    if k == 1:
        return [order[m // 2]]
    return [order[round(i * (m - 1) / (k - 1))] for i in range(k)]


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    if not ctx.usable("train"):              # only the official training folder is ever extracted
        return
    n_frames, per_seq = int(a["expected_frames"]), int(a["frames_per_sequence"])
    if n_frames % per_seq:
        raise AdapterError(f"fehling_glottis: {n_frames} frames are not whole sequences of {per_seq}")
    values = {int(k): v for k, v in a["mask_values"].items()}
    glottis = int(a.get("glottis_value", 1))
    folds = [v for v in values if v != glottis]
    size = tuple(int(t) for t in a.get("size", [256, 256]))
    min_area = int(a.get("min_area", 16))
    base = check_layout(ctx.raw, a["root"], n_frames, list(a.get("never_open") or []))
    with ThreadPoolExecutor(int(a.get("workers", 8))) as ex:
        frames = list(ex.map(lambda n: scan_frame(base, n, size, values, min_area), range(1, n_frames + 1)))
    k = int(a["max_per_sequence"])
    picked = []
    for s in range(n_frames // per_seq):
        seq = frames[s * per_seq:(s + 1) * per_seq]
        usable = []
        for f in seq:
            if any(not f["boxes"][v] for v in folds):
                ctx.stats["skip:vocal_fold_below_min_area"] += 1
            elif f["areas"][glottis] and not f["boxes"][glottis]:
                ctx.stats["skip:glottis_below_min_area"] += 1
            else:
                usable.append(f)
        chosen = pick_frames(usable, k, glottis)
        ctx.stats["skip:not_sampled"] += len(usable) - len(chosen)
        ctx.stats["sequences_under_max_per_sequence"] += int(len(chosen) < k)
        picked += [(s + 1, f) for f in chosen]
    ctx.stats["sequences"] += n_frames // per_seq
    ctx.stats["frames"] += n_frames
    ctx.stats["frames_glottis_closed"] += sum(1 for f in frames if not f["areas"][glottis])
    root = a["root"].rstrip("/")
    for seq, f in picked:
        n = f["n"]
        present = [v for v in sorted(values) if f["areas"][v]]
        boxes, box_labels = [], []
        for v in present:
            boxes += f["boxes"][v]
            box_labels += [values[v]] * len(f["boxes"][v])
        labels = sorted({values[v] for v in present})
        ctx.stats["boxes"] += len(boxes)
        ctx.stats.update(Counter(f"label:{lab}" for lab in labels))
        yield ctx.record(base / f"{n:05d}_rgb.png", f"{root}/{n:05d}_rgb.png", "train",
                         mask=str(base / f"{n:05d}_mask.png"), mask_values={str(v): values[v] for v in present},
                         mask_labels=labels, labels=labels, boxes=boxes, box_labels=box_labels, count=len(boxes),
                         size=list(size), group_override=f"seq{seq:03d}", sequence=seq, frame=n,
                         glottal_area_px=f["areas"][glottis])
