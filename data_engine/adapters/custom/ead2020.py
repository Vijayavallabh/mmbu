"""EAD2019/EAD2020 artefact adapter (registry entry ead2020_artefacts, download_group ead2020).

Layout (Mendeley c7fjbxcgj9 v4 zip, verified 2026-10-11), under <raw>/<root>/:
  - allDetection_training/bbox_images/<name>.jpg + <name>.txt: 2,531 RGB frames (81 sizes, 384x288 to 1920x1080) with
    YOLO lines 'class cx cy w h' (normalised; class = 0-based line of class_list.txt: specularity, saturation, artifact,
    blur, contrast, bubbles, instrument, blood). 31,069 boxes, no empty label file. Names: EAD2020_frameOnly_00001-02200
    (single frames), EAD2020_MP10000-10098 (the 99-frame phase-II release), and sequence frames 1445-03_clipSB_avi_<k>
    (74), EDD2020_SA144510<k> (50 = sequence 1445-01), EDD2020_M144520<k> (20 = 1445-02), Pylseg2_<k> (60 = PYL-02),
    Pylseg4_<k> (28 = PYL-N-02). EAD2020_dataType_framesOnly/frames+gt_bbox, sequence_onlyData_Detection/ and
    EAD2020-Phase-II_dataType_sequence/Detection/ are byte-identical copies (md5) and are not read.
  - Segmentation (`seg_sources`): 474 EAD2020_semantic_<k>.jpg + <k>.tif (framesOnly), 99 EAD2020_MP1<k>.jpg +
    <stem>_mask.tif (99Frames) and 70 sequence frames + <seq>_masks/<stem>_mask.tif. Every segmentation image is a
    byte-identical copy of a detection frame (the 474 EAD2020_semantic_* under other names, matched by md5), so a mask is
    attached to the detection record of its frame: one frame = one record = one holdout group.
There is no official split (the challenge test sets were never released): every frame is official 'train'.

Masks: multi-page TIFFs, one 8-bit page per class in `mask_channels` order (class_list_semantic.txt: Instrument,
Specularity, Artefact, Bubbles, Saturation, then blood; the 474 framesOnly masks have no blood page). Pages are
thresholded at mask_threshold (128): 209 framesOnly masks carry soft values 1-254 at region edges. 210 framesOnly masks
also have their whole bottom row set in EVERY page (an export artefact that makes empty classes look present); when the
last row is fully set in all pages it is cleared. Components under mask_min_area px are erased. Classes overlap (187 of
474, 68 of 99 and 68 of 70 masks), which one label map cannot hold, so each present class becomes a segment
{"label", "segmentation": uncompressed column-major COCO RLE}. Segments are ordered by decreasing area: the compact cache
flattens segments into one instance map in list order (later wins), and this order keeps every small class visible.
Measured 2026-10-11 on the 642 masks: flattening costs a class 1.5-5% of its pixels on average (21 of 1,453 class
instances lose more than half), and one 'artifact' instance lies wholly under smaller classes and vanishes from the map
while staying in mask_labels.

Boxes: every YOLO box, clipped to the frame; boxes under 1 px after clipping (4) are dropped and same-class duplicates
(IoU >= dup_iou, 12) are merged. The annotation protocol draws one box per class on a region that shows several classes
(arXiv:1905.03209), and the registry's grounded_box task asks to skip such boxes. The renderer picks grounded boxes from
the same list that detection uses, so they are kept for detection, and their indices (IoU >= coincide_iou with a box of
another class: 1,589 of 31,053 boxes, most often blur 12.5% and instrument 11%) are listed in rec['grounded_box_skip']
for a grounded-box sampler to honour; data_engine/render.py does not read that list yet. count is None: the registry
registers no counting task (many small boxes per artefact region).

Groups: core group_from (registry regex) gives '1445', 'Pylseg', 'EAD2020_MP1' or the frame's own name. Frames are then
linked (union-find over 1023-bit long DCT hashes, data_engine.decontam.hashing.long_hash, normalised Hamming distance):
  - any two frames within near_dup_max_dist (0.10): near-copies anywhere in the set. Measured 2026-10-11: pair distances
    have a mode at 0.00-0.02 and a trough at 0.03-0.06; same-scene pairs far apart in the numbering reach ~0.09; above
    0.10 featureless red/grey frames chain unrelated scenes (largest cluster 50 at 0.10, 127 at 0.12, 272 at 0.15).
  - number-adjacent EAD2020_frameOnly_<n>/<n+1> of equal size within adjacent_max_dist (0.25). Frames 1-1306 are almost
    all 512x512 and follow video order (e.g. 270-340 is one continuous oesophagus pass, 60-107 one gastroscopy sampled
    sparsely); 1307-2200 mix 53 sizes and are mostly unordered. Consecutive frames of one pass differ by camera motion, so their
    distances (0.03-0.26 measured inside 270-340) exceed the global threshold: without this rule 306 number-adjacent pairs
    straddled train/holdout (e.g. 281-282 and 310 holdout, 280 and 283 train). Adjacent pairs at 0.20-0.25 are mostly the
    same scene, pairs at 0.25-0.30 mix near-copies and view changes, and 0.30 would chain a 510-frame group.
A merged group takes the sequence key if it has one, else its smallest frame name. Pairs within 0.15 and all adjacent
equal-size pairs are cached in <raw>/_derived/near_dup_pairs.json and recomputed when the frame list changes. Videos are
not identifiable beyond this (no video ids; sparse sampling breaks the adjacency chain at view changes), so frames of one
video separated by an abrupt view change can still sit on both sides of the holdout.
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

from data_engine.adapters.core import AdapterError, Context, image_size
from data_engine.adapters.masks import EIGHT
from data_engine.decontam.hashing import long_hash

PAIR_CACHE_MAX = 0.15
PAIR_CACHE_VERSION = 2                 # 2: adjacent equal-size frameOnly pairs cached as well
FRAME_NO = re.compile(r"EAD2020_frameOnly_(\d+)")


def _atomic_write_text(dst: Path, text: str) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f"{dst.stem}.{os.getpid()}.tmp{dst.suffix}")
    tmp.write_text(text)
    tmp.replace(dst)


def _md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def rle_encode(mask: np.ndarray) -> dict:
    """HxW bool -> uncompressed COCO RLE (column-major run lengths starting with a possibly empty background run)."""
    flat = np.asarray(mask, dtype=bool).ravel(order="F")
    change = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    runs = np.diff(np.concatenate(([0], change, [flat.size]))).tolist()
    return {"size": [int(mask.shape[0]), int(mask.shape[1])], "counts": ([0] if flat[0] else []) + runs}


def _iou(a, b) -> float:
    ix = max(0.0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


# ---- groups ------------------------------------------------------------------------------------------------------
def near_dup_pairs(images: dict[str, Path], cache: Path) -> tuple[list[tuple[str, str, float]], list[tuple[str, str, float]]]:
    """Normalised Hamming distances (cached): every pair within PAIR_CACHE_MAX, and every number-adjacent pair of
    EAD2020_frameOnly_<n> / <n+1> frames of equal size (any distance)."""
    stems = sorted(images)
    if cache.exists():
        c = json.loads(cache.read_text())
        if c.get("version") == PAIR_CACHE_VERSION and c.get("method") == "long_hash" and c.get("images") == stems \
                and c.get("max_dist") == PAIR_CACHE_MAX:
            return [tuple(p) for p in c["pairs"]], [tuple(p) for p in c["adjacent"]]
    bits, sizes = [], {}
    for s in stems:
        with Image.open(images[s]) as im:
            sizes[s] = im.size
            bits.append(long_hash(im.convert("RGB")))
    signs = np.where(np.stack(bits), 1, -1).astype(np.int32)
    n_bits = signs.shape[1]
    dist = (n_bits - signs @ signs.T) / (2 * n_bits)
    pairs = [(stems[i], stems[j], round(float(dist[i, j]), 5))
             for i, j in zip(*np.nonzero(np.triu(dist <= PAIR_CACHE_MAX, 1)))]
    pos = {s: i for i, s in enumerate(stems)}
    numbered = sorted((int(m.group(1)), s) for s in stems if (m := FRAME_NO.fullmatch(s)))
    adjacent = [(a, b, round(float(dist[pos[a], pos[b]]), 5)) for (na, a), (nb, b) in zip(numbered, numbered[1:])
                if nb == na + 1 and sizes[a] == sizes[b]]
    _atomic_write_text(cache, json.dumps({"version": PAIR_CACHE_VERSION, "method": "long_hash", "max_dist": PAIR_CACHE_MAX,
                                          "images": stems, "pairs": pairs, "adjacent": adjacent}))
    return pairs, adjacent


def resolve_groups(ctx: Context, usable: dict[str, tuple[Path, str, str]]) -> dict[str, str]:
    """{stem: group}: core's group_from key per frame, merged across near-duplicate frames and across number-adjacent
    similar frameOnly frames (union-find)."""
    base = {stem: ctx.group(rel) for stem, (_, rel, _) in usable.items()}
    parent = {g: g for g in base.values()}

    def find(g: str) -> str:
        while parent[g] != g:
            parent[g] = parent[parent[g]]
            g = parent[g]
        return g

    def rank(g: str) -> tuple[bool, str]:          # sequence keys name a merged group before single-frame keys
        return (g.startswith("EAD2020_frameOnly_"), g)

    def union(a: str, b: str, stat: str) -> None:
        ra, rb = find(base[a]), find(base[b])
        if ra != rb:
            lo, hi = sorted((ra, rb), key=rank)
            parent[hi] = lo
            ctx.stats[stat] += 1

    max_dist = float(ctx.args.get("near_dup_max_dist", 0.10))
    adj_dist = float(ctx.args.get("adjacent_max_dist", 0.0))
    if max_dist > PAIR_CACHE_MAX:
        raise AdapterError(f"ead2020: near_dup_max_dist {max_dist} exceeds the cached pair range {PAIR_CACHE_MAX}")
    pairs, adjacent = near_dup_pairs({s: v[0] for s, v in usable.items()}, ctx.raw / "_derived" / "near_dup_pairs.json")
    for a, b, d in pairs:
        if d <= max_dist:
            union(a, b, "near_dup_links")
    for a, b, d in adjacent:
        if d <= adj_dist:
            union(a, b, "adjacent_frame_links")
    groups = {stem: find(g) for stem, g in base.items()}
    size = Counter(groups.values())
    ctx.stats["near_dup_clustered_frames"] += sum(1 for s, g in groups.items() if size[g] > 1 and base[s] == s)
    return groups


# ---- segmentation ------------------------------------------------------------------------------------------------
def match_segmentation(ctx: Context, root: Path, det: dict[str, Path]) -> dict[str, Path]:
    """{detection stem: mask path} for every segmentation image that is a byte-identical copy of a detection frame."""
    by_size = defaultdict(list)
    for stem, p in det.items():
        by_size[p.stat().st_size].append(stem)
    det_md5: dict[str, str] = {}
    out: dict[str, Path] = {}
    for src in ctx.args.get("seg_sources") or []:
        for img in sorted(root.glob(src["images"])):
            mask = root / src["mask"].format(stem=img.stem, parent=img.parent.name)
            if not mask.exists():
                ctx.stats["seg:no_mask_file"] += 1
                continue
            cands = by_size.get(img.stat().st_size, [])
            h = _md5(img) if cands else None
            hits = []
            for s in cands:
                if s not in det_md5:
                    det_md5[s] = _md5(det[s])
                if det_md5[s] == h:
                    hits.append(s)
            if len(hits) != 1:
                ctx.stats["seg:no_unique_detection_copy"] += 1
                continue
            if hits[0] in out:
                ctx.stats["seg:second_mask_for_frame"] += 1
                continue
            out[hits[0]] = mask
    return out


def mask_segments(path: Path, channels: list[str | None], threshold: int, min_area: int, size: tuple[int, int],
                  stats: Counter) -> list[dict] | None:
    """Per-class segments (largest first) from a multi-page TIFF, or None when the mask does not fit the frame."""
    pages = []
    with Image.open(path) as im:
        for i in range(getattr(im, "n_frames", 1)):
            im.seek(i)
            pages.append(np.asarray(im.convert("L")) >= threshold)
    if len(pages) > len(channels):
        stats["seg:extra_pages"] += 1
        return None
    fg = np.stack(pages)
    if fg.shape[1:] != (size[1], size[0]):
        stats["seg:size_mismatch"] += 1
        return None
    if fg[:, -1, :].all():                     # export artefact: the bottom row is set in every page
        fg[:, -1, :] = False
        stats["seg:bottom_row_cleared"] += 1
    segs = []
    for i, page in enumerate(fg):
        label = channels[i]
        if label is None or not page.any():
            continue
        lab, n = ndimage.label(page, structure=EIGHT)
        if n:
            page &= np.bincount(lab.ravel())[lab] >= min_area
        if page.any():
            segs.append((int(page.sum()), label, page))
    segs.sort(key=lambda t: (-t[0], t[1]))
    return [{"label": label, "segmentation": rle_encode(page)} for _, label, page in segs]


# ---- boxes -------------------------------------------------------------------------------------------------------
def read_boxes(ctx: Context, txt: Path, names: dict[int, str], w: int, h: int) -> tuple[list, list]:
    a = ctx.args
    dup_iou = float(a.get("dup_iou", 0.95))
    boxes, labels = [], []
    for line in txt.read_text().splitlines():
        vals = line.split()
        if not vals:
            continue
        if len(vals) != 5:
            ctx.stats["box:bad_line"] += 1
            continue
        lab = ctx.map_value(names[int(float(vals[0]))])
        if lab is None:
            continue
        cx, cy, bw, bh = (float(v) for v in vals[1:])
        x0, y0 = max(0.0, (cx - bw / 2) * w), max(0.0, (cy - bh / 2) * h)
        x1, y1 = min(float(w), (cx + bw / 2) * w), min(float(h), (cy + bh / 2) * h)
        box = [x0, y0, x1 - x0, y1 - y0]
        if box[2] < 1 or box[3] < 1:
            ctx.stats["box:dropped_degenerate"] += 1
            continue
        if any(lb == lab and _iou(b, box) >= dup_iou for b, lb in zip(boxes, labels)):
            ctx.stats["box:dropped_same_class_duplicate"] += 1
            continue
        boxes.append(box)
        labels.append(lab)
    return boxes, labels


def coinciding(boxes: list, labels: list, iou: float) -> list[int]:
    """Indices of boxes that overlap a box of ANOTHER class with IoU >= iou (ambiguous as grounded-box regions)."""
    hit = set()
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            if labels[i] != labels[j] and _iou(boxes[i], boxes[j]) >= iou:
                hit.update((i, j))
    return sorted(hit)


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    root = ctx.raw / a["root"]
    det_root = root / a["images_root"]
    names = {int(k): v for k, v in (dict(enumerate(a["names"])) if isinstance(a["names"], list) else a["names"]).items()}
    channels = list(a.get("mask_channels") or [])
    threshold, min_area = int(a.get("mask_threshold", 128)), int(a.get("mask_min_area", 5))
    coincide_iou = float(a.get("coincide_iou", 0.5))
    usable: dict[str, tuple[Path, str, str]] = {}
    for img in sorted(det_root.glob("*.jpg")):
        rel = img.relative_to(ctx.raw).as_posix()
        split = ctx.official_split(rel)
        if not ctx.usable(split):                       # decided from the path before any file of the frame is read
            continue
        usable[img.stem] = (img, rel, split)
    if not usable:
        raise AdapterError(f"ead2020: no frames under {det_root}")
    groups = resolve_groups(ctx, usable)
    masks = match_segmentation(ctx, root, {s: v[0] for s, v in usable.items()})
    for stem, (img, rel, split) in usable.items():
        txt = img.with_suffix(".txt")
        w, h = image_size(img)
        boxes, box_labels = read_boxes(ctx, txt, names, w, h) if txt.exists() else ([], [])
        segments = None
        if stem in masks:
            segments = mask_segments(masks[stem], channels, threshold, min_area, (w, h), ctx.stats) or None
            ctx.stats["with_segmentation" if segments else "seg:empty_or_unusable"] += 1
        mask_labels = sorted({s["label"] for s in segments or []})
        if not boxes and not mask_labels:
            ctx.stats["skip:no_annotation"] += 1
            continue
        skip = coinciding(boxes, box_labels, coincide_iou)
        ctx.stats["box:coinciding_other_class"] += len(skip)
        yield ctx.record(img, rel, split, labels=sorted(set(box_labels) | set(mask_labels)), boxes=boxes,
                         box_labels=box_labels, segments=segments, mask_labels=mask_labels, count=None, size=[w, h],
                         grounded_box_skip=skip, group_override=groups[stem])
