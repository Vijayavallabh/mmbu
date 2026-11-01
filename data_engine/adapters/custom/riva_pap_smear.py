"""RIVA conventional Pap smear adapter (registry entry riva_pap_smear_cells, download_group riva_pap_smear).

Layout (Zenodo riva_1.0.zip, md5 verified and extracted 2026-10-19): <raw>/images/<stem>.png, 959 RGB 1024 x 1024
mini-patches named '<sample-category>_<sample-number>_<mini-patch-number>.png' (111 slides; slide id = category +
number, e.g. HSIL_LSIL_1_20 -> HSIL_LSIL_1), and <raw>/annotations/annotations.json (+ license.txt, CC BY-NC 4.0).
annotations.json = {image stem: {'annotator_<k>': [{'x', 'y', 'keypointlabels'}, ...]}}: Label Studio nucleus keypoints,
x and y in percent of the image side, 'keypointlabels' always one string. Its 959 keys are exactly the 959 PNG stems;
573 patches carry one annotator key and 386 carry all four (16 of those lists are empty). The 26,158 keypoints use
only the eight registry strings (SCC 1,586, HSIL 1,835, ASCH 416, LSIL 3,048, ASCUS 356, INFL 8,190, ENDO 1,270,
NILM 9,457, exactly the paper's counts); any other string raises AdapterError. The record holds no test material (the
ISBI 2026 challenge test sets are separate releases), so every patch is official 'train' and the MSV holdout is core's
group hash by slide under holdout_namespace.

Cells (adapter_args.consensus):
  * single-annotator patches: one cell per keypoint, label = that keypoint's class;
  * four-annotator patches: the paper's clustering (authors' Raw annotations and clustering/generate_clustering.py):
    MeanShift (flat kernel, every keypoint a seed, as sklearn.cluster.MeanShift with default arguments; re-implemented
    here in numpy) over all keypoints of the patch in percent units with bandwidth cluster_bandwidth_pct (2.0, the
    authors' value, = 20.5 px); a cluster holding two keypoints of one annotator is re-clustered alone with half the
    bandwidth (the authors' second pass uses 1.0), halving again while a conflict remains. Position = the cluster's
    keypoint closest to its MeanShift centre ('the most centrally located annotation'); label = the class with a
    strict majority of the cluster's votes (1/1, 2/2, 2/3, 3/3, 3/4, 4/4), else the cell has no label (dropped from the
    records, counted as cells_no_majority, but it still counts as an annotated nucleus in the purity tests below).
  On the 959 patches this gives 15,954 cells, 70.6% of them marked by one annotator (paper: 15,949 cells, 71%); 1,649
  of them have no strict majority.

Excluded patches (adapter_args.exclude_patches, {stem: reason}): skipped before any of their files is read and counted
as skip:excluded_patch; a listed stem that is not in images/ raises AdapterError. HSIL_15_18 is excluded because its
keypoints lie in a frame rotated by 90 degrees relative to the stored PNG (adapter_args.alignment_check).

Records:
  * one patch record per patch (relpath 'images/<stem>.png', the 1024-px PNG): a point_box-px square centred on each
    labelled nucleus (clipped to the image) with its class, for box-grounded classification only: count is None and
    detection_ok False (the boxes are synthetic and annotation is not exhaustive), and labels is empty (a patch is not a
    classification unit). With box_pure, a box is kept only when every other annotated nucleus whose centre lies inside
    it has the same class (skip:box_impure). Fields n_annotators, nuclei ([x, y] px of the 1024-px patch, aligned
    with boxes; compaction keeps that frame because 1024 <= its max_side) and cell_votes ({class: votes}, aligned with
    boxes).
  * crop records (ungrounded classification): crop_size-px squares around a labelled nucleus, centred and shifted
    inward at the image border (never padded), written once to <raw>/_derived/crops<size>_q<quality>/<slide>/
    <stem>_x<x0>_y<y0>.jpg (JPEG, 4:4:4) and named by their window, so a changed geometry never reuses a stale file. A
    crop is a candidate when every other annotated nucleus inside it has the same class (skip:crop_impure). Per patch,
    candidates are taken rarest class first (dataset-wide labelled-cell counts), then by votes for the class, then by
    a hash of the position, keeping at most max_crops_per_class per class (skip:crop_quota) and windows overlapping an
    already kept one by IoU <= crop_max_iou (skip:crop_overlap). relpath 'images/<stem>.png#crop<size>_x<x0>_y<y0>',
    group = the source patch's slide, labels [class], fields crop_box, nucleus_xy (crop frame), cell_votes,
    n_annotators, source_patch and context_override (for consumers that honour per-record contexts).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image

from data_engine.adapters.core import AdapterError, Context, clip_box

STEM_RE = re.compile(r"^(?P<slide>[A-Z]+(?:_[A-Z]+)?_\d+)_(?P<patch>\d+)$")


@dataclass
class Cell:
    x: float                                        # nucleus centre, pixels of the patch
    y: float
    label: str | None                               # strict-majority class, None when there is none
    votes: dict = field(default_factory=dict)       # {class: number of annotators}


def slide_of(stem: str) -> str:
    m = STEM_RE.match(stem)
    if not m:
        raise AdapterError(f"unexpected RIVA image name {stem!r} (expected <category>_<sample>_<patch>)")
    return m.group("slide")


def mean_shift(X: np.ndarray, bandwidth: float, max_iter: int = 300) -> tuple[np.ndarray, np.ndarray]:
    """sklearn.cluster.MeanShift(bandwidth=bandwidth).fit(X) with its defaults (every point a seed, flat kernel,
    cluster_all): (cluster centres, label per point)."""
    X = np.asarray(X, dtype=np.float64).reshape(-1, 2)
    stop = 1e-3 * bandwidth
    intensity: dict[tuple[float, float], int] = {}
    for seed in X:
        mean, n_within, it = seed.copy(), 0, 0
        while True:
            within = X[np.sqrt(((X - mean) ** 2).sum(axis=1)) <= bandwidth]
            if len(within) == 0:
                break
            old, mean, n_within = mean, within.mean(axis=0), len(within)
            if np.linalg.norm(mean - old) <= stop or it == max_iter:
                break
            it += 1
        if n_within:
            intensity[(float(mean[0]), float(mean[1]))] = n_within
    ranked = sorted(intensity.items(), key=lambda t: (t[1], t[0]), reverse=True)
    centres = np.array([c for c, _ in ranked], dtype=np.float64).reshape(-1, 2)
    unique = np.ones(len(centres), dtype=bool)
    for i, c in enumerate(centres):                  # drop centres within one bandwidth of a stronger one
        if unique[i]:
            unique[np.sqrt(((centres - c) ** 2).sum(axis=1)) <= bandwidth] = False
            unique[i] = True
    centres = centres[unique]
    labels = ((X[:, None, :] - centres[None, :, :]) ** 2).sum(axis=2).argmin(axis=1)
    return centres, labels


def cluster_keypoints(X: np.ndarray, who: list[str], bandwidth: float, min_bandwidth: float,
                      stats: Counter | None = None) -> list[tuple[np.ndarray, np.ndarray]]:
    """[(point indices, MeanShift centre)] such that no cluster holds two points of one annotator: a conflicting
    cluster is re-clustered alone with half the bandwidth, recursively."""
    X = np.asarray(X, dtype=np.float64).reshape(-1, 2)
    if len(X) == 0:
        return []
    centres, labels = mean_shift(X, bandwidth)
    out = []
    for k in range(len(centres)):
        idx = np.flatnonzero(labels == k)
        if len(idx) == 0:
            continue
        names = [who[i] for i in idx]
        if len(set(names)) == len(names):
            out.append((idx, centres[k]))
            continue
        if stats is not None:
            stats[f"cluster_conflicts_bw{bandwidth:g}"] += 1
        if bandwidth / 2 < min_bandwidth:
            raise AdapterError(f"cannot separate keypoints of one annotator below bandwidth {bandwidth:g}")
        for sub, c in cluster_keypoints(X[idx], names, bandwidth / 2, min_bandwidth, stats):
            out.append((idx[sub], c))
    return out


def majority(votes: list[str]) -> str | None:
    """The class with a strict majority of the votes, else None."""
    if not votes:
        return None
    top, n = Counter(votes).most_common(1)[0]
    return top if 2 * n > len(votes) else None


def patch_cells(ann: dict, width: int, height: int, label_values: dict, bandwidth: float, min_bandwidth: float,
                stats: Counter | None = None) -> tuple[list[Cell], int]:
    """(cells in raster order, number of annotators) of one patch's annotations {annotator: [keypoints]}."""
    xy, who, labs = [], [], []
    for annotator in sorted(ann):
        for p in ann[annotator]:
            raw = p["keypointlabels"]
            raw = raw[0] if isinstance(raw, list) and len(raw) == 1 else raw
            if not isinstance(raw, str) or raw.strip() not in label_values:
                raise AdapterError(f"unknown keypoint label {raw!r}")
            xy.append((float(p["x"]), float(p["y"])))
            who.append(annotator)
            labs.append(label_values[raw.strip()])
    X = np.array(xy, dtype=np.float64).reshape(-1, 2)
    scale = np.array([width / 100.0, height / 100.0])
    cells = []
    if len(ann) == 1:                                # one annotator: one cell per keypoint
        for (x, y), lab in zip(X * scale, labs):
            cells.append(Cell(float(x), float(y), lab, {lab: 1}))
    else:
        for idx, centre in cluster_keypoints(X, who, bandwidth, min_bandwidth, stats):
            rep = idx[int(np.argmin(((X[idx] - centre) ** 2).sum(axis=1)))]
            votes = [labs[i] for i in idx]
            x, y = X[rep] * scale
            cells.append(Cell(float(x), float(y), majority(votes), dict(sorted(Counter(votes).items()))))
    cells.sort(key=lambda c: (c.y, c.x))
    return cells, len(ann)


def square(cx: float, cy: float, side: float, width: int, height: int) -> list[float]:
    """A side-px square centred on (cx, cy), clipped to the image: [x, y, w, h]."""
    return clip_box([cx - side / 2, cy - side / 2, side, side], width, height)


def crop_window(cx: float, cy: float, side: int, width: int, height: int) -> tuple[int, int] | None:
    """Integer origin of a side-px window centred on (cx, cy) and shifted inward at the border; None if it cannot fit."""
    if side > width or side > height:
        return None
    x0 = int(round(min(max(cx - side / 2, 0.0), width - side)))
    y0 = int(round(min(max(cy - side / 2, 0.0), height - side)))
    return x0, y0


def pure(i: int, cells: list[Cell], x0: float, y0: float, w: float, h: float) -> bool:
    """True when cell i has a class and every other annotated nucleus centred inside [x0, x0+w) x [y0, y0+h) has the
    same class (a nucleus without a majority class never matches)."""
    lab = cells[i].label
    if lab is None:
        return False
    for j, c in enumerate(cells):
        if j != i and x0 <= c.x < x0 + w and y0 <= c.y < y0 + h and c.label != lab:
            return False
    return True


def iou(a: tuple[int, int], b: tuple[int, int], side: int) -> float:
    ix = max(0, min(a[0], b[0]) + side - max(a[0], b[0]))
    iy = max(0, min(a[1], b[1]) + side - max(a[1], b[1]))
    inter = ix * iy
    return inter / (2 * side * side - inter)


def select_crops(stem: str, cells: list[Cell], width: int, height: int, side: int, max_per_class: int,
                 max_iou: float, rank: dict, stats: Counter | None = None) -> list[tuple[int, tuple[int, int]]]:
    """[(cell index, window origin)] of the crops kept for one patch (see the module docstring)."""
    stats = stats if stats is not None else Counter()
    cand = []
    for i, c in enumerate(cells):
        if c.label is None:
            continue
        win = crop_window(c.x, c.y, side, width, height)
        if win is None:
            stats["skip:crop_too_small_image"] += 1
            continue
        if not pure(i, cells, win[0], win[1], side, side):
            stats["skip:crop_impure"] += 1
            continue
        tie = hashlib.sha1(f"{stem}:{c.x:.3f}:{c.y:.3f}".encode()).hexdigest()
        cand.append((rank.get(c.label, len(rank)), -c.votes.get(c.label, 0), tie, i, win))
    cand.sort()
    kept: list[tuple[int, tuple[int, int]]] = []
    per_class: Counter = Counter()
    for *_, i, win in cand:
        lab = cells[i].label
        if per_class[lab] >= max_per_class:
            stats["skip:crop_quota"] += 1
            continue
        if any(iou(win, w2, side) > max_iou for _, w2 in kept):
            stats["skip:crop_overlap"] += 1
            continue
        kept.append((i, win))
        per_class[lab] += 1
    return kept


def _write_crop(src: Image.Image, win: tuple[int, int], side: int, dst: Path, quality: int) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.stem}.{os.getpid()}.tmp.jpg")
    src.crop((win[0], win[1], win[0] + side, win[1] + side)).save(tmp, format="JPEG", quality=quality, subsampling=0)
    os.replace(tmp, dst)


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    label_values = {str(k): v for k, v in (a.get("label_values") or {n: n for n in natives}).items()}
    if set(label_values.values()) - natives:
        raise AdapterError(f"label_values map to non-registry labels {sorted(set(label_values.values()) - natives)}")
    images = ctx.raw / a.get("images", "images")
    ann_all = json.loads((ctx.raw / a.get("annotations", "annotations/annotations.json")).read_text())
    bandwidth = float(a.get("cluster_bandwidth_pct", 2.0))
    min_bandwidth = float(a.get("min_bandwidth_pct", 1 / 64))
    box_side = float(a.get("point_box", 100))
    box_pure = bool(a.get("box_pure", True))
    detection_ok = bool(a.get("detection_ok", False))
    side = int(a.get("crop_size", 256))
    max_per_class = int(a.get("max_crops_per_class", 3))
    max_iou = float(a.get("crop_max_iou", 0.25))
    quality = int(a.get("jpeg_quality", 95))
    ns = a.get("holdout_namespace")
    crop_root = ctx.raw / "_derived" / f"crops{side}_q{quality}"

    stems = sorted(p.stem for p in images.glob("*.png"))
    orphans = len(set(ann_all) - set(stems))
    if orphans:
        ctx.stats["skip:annotations_without_image"] += orphans
    exclude = {str(k) for k in (a.get("exclude_patches") or {})}
    if exclude - set(stems):
        raise AdapterError(f"exclude_patches names patches that are not in {images}: {sorted(exclude - set(stems))}")
    plan = []
    for stem in stems:
        rel = f"{images.relative_to(ctx.raw).as_posix()}/{stem}.png"
        split = ctx.official_split(rel)
        if not ctx.usable(split):                    # no official test material exists; kept for split_from overrides
            continue
        if stem in exclude:                          # annotations not aligned with the stored pixels (see the YAML)
            ctx.stats["skip:excluded_patch"] += 1
            continue
        if stem not in ann_all:
            ctx.stats["skip:image_without_annotations"] += 1
            continue
        plan.append((stem, rel, split))

    # pass 1: cells of every patch (annotations only) and the dataset-wide class frequencies for crop priority
    cells_of, sizes = {}, {}
    freq: Counter = Counter()
    for stem, rel, _ in plan:
        with Image.open(images / f"{stem}.png") as im:
            sizes[stem] = im.size
        try:
            cells_of[stem] = patch_cells(ann_all[stem], *sizes[stem], label_values, bandwidth, min_bandwidth, ctx.stats)
        except AdapterError as e:
            raise AdapterError(f"{stem}: {e}") from None
        freq.update(c.label for c in cells_of[stem][0] if c.label)
    rank = {lab: r for r, (lab, _) in enumerate(sorted(freq.items(), key=lambda t: (t[1], t[0])))}

    # pass 2: records
    for stem, rel, split in plan:
        cells, n_ann = cells_of[stem]
        width, height = sizes[stem]
        slide = slide_of(stem)
        ctx.stats["patches"] += 1
        ctx.stats[f"patches_annotators:{n_ann}"] += 1
        ctx.stats["cells"] += len(cells)
        ctx.stats["cells_no_majority"] += sum(c.label is None for c in cells)
        boxes, box_labels, nuclei, votes = [], [], [], []
        for i, c in enumerate(cells):
            if c.label is None:
                continue
            box = square(c.x, c.y, box_side, width, height)
            if box_pure and not pure(i, cells, *box):
                ctx.stats["skip:box_impure"] += 1
                continue
            boxes.append(box)
            box_labels.append(c.label)
            nuclei.append([round(c.x, 2), round(c.y, 2)])
            votes.append(c.votes)
        if boxes:
            rec = ctx.record(images / f"{stem}.png", rel, split, labels=[], boxes=boxes, box_labels=box_labels,
                             count=None, size=[width, height], detection_ok=detection_ok, n_annotators=n_ann,
                             nuclei=nuclei, cell_votes=votes)
            if rec["group"] != slide:
                raise AdapterError(f"group_from gave {rec['group']!r} for {rel!r}, expected {slide!r}")
            if ns:                                   # hash under the shared namespace (riva_pap_smear)
                rec["split"] = Context({"id": ns}, ctx.raw, ctx.work, a).assign(rec["group"])
            ctx.stats["patch_records"] += 1
            yield rec
        else:
            ctx.stats["skip:patch_without_box"] += 1

        picks = select_crops(stem, cells, width, height, side, max_per_class, max_iou, rank, ctx.stats)
        if not picks:
            continue
        src = None
        for i, win in picks:
            c = cells[i]
            dst = crop_root / slide / f"{stem}_x{win[0]:04d}_y{win[1]:04d}.jpg"
            if not dst.exists():
                if src is None:
                    with Image.open(images / f"{stem}.png") as im:
                        src = im.convert("RGB")
                _write_crop(src, win, side, dst, quality)
                ctx.stats["crops_written"] += 1
            crel = f"{rel}#crop{side}_x{win[0]}_y{win[1]}"
            rec = ctx.record(dst, crel, split, group_override=ctx.group(rel), labels=[c.label], count=None,
                             size=[side, side], detection_ok=detection_ok, n_annotators=n_ann,
                             crop_box=[win[0], win[1], side, side],
                             nucleus_xy=[round(c.x - win[0], 2), round(c.y - win[1], 2)], cell_votes=dict(c.votes),
                             source_patch=rel)
            if a.get("context_override"):
                rec["context_override"] = a["context_override"]
            if rec["group"] != slide:
                raise AdapterError(f"group_from gave {rec['group']!r} for {rel!r}, expected {slide!r}")
            if ns:
                rec["split"] = Context({"id": ns}, ctx.raw, ctx.work, a).assign(rec["group"])
            ctx.stats["crop_records"] += 1
            yield rec
