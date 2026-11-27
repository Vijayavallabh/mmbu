"""LLD-MMRI adapter (registry entries lld_mmri_lesion_type and lld_mmri_phase; download_group lld_mmri).

Data: HF wanglab/LLD-MMRI-MedSAM2 @ b7e8da56 under <raw>/<adapter_args.hf_root>/, fetched by data_engine.download through
fetch_config lld_mmri.hf.allow_from with the patients of the official training list only (user decision 2026-11-27:
train only; the validation and test patients are never fetched):
images/<case>_<k>_<phase>_0000.nii.gz and labels/<case>_<k>_<phase>.nii.gz (MedSAM2 lesion masks); <case> is 'MR<digits>'
or 'MR-<digits>' like the annotation keys, <phase> one of C-pre, C+A, C+V, C+Delay, T2WI, DWI, InPhase, OutPhase, and <k>
a class index that is never used as a label (the annotation is authoritative; agreement is counted in the stats).
Annotation: <raw>/<adapter_args.annotation_file> (LLD_MMRI_Annotation.json). Structure read 2026-11-26 (no labels
printed): 498 cases x 8 phase items {phase ('In Phase' / 'Out Phase' with a space), pixel_spacing, slice_spacing,
annotation.lesion.'0' {category 0-6, bbox.2D_box: per-slice boxes {slice_idx, x_min, y_min, x_max, y_max, area}}}; one
lesion per item and one category per case; area = (x_max - x_min) * (y_max - y_min), so boxes are pixel-edge coordinates;
some lists repeat a slice (its boxes are united). Category_info maps the names to 0-6 and must equal label_values.
Box axes (LLD-MMRI2023 crop_roi.py on SimpleITK arrays [z, y, x]): x = voxel index i (first NIfTI axis), y = j,
slice_idx = k. On every annotated slice the MedSAM2 mask is compared with the box (IoU stats, also with x and y swapped);
a record keeps its mask only when the mask box and the annotation box overlap by at least adapter_args.min_mask_box_iou.

Splits (docs/compliance.md section 4): the official split lists of the original release (labels.zip, members reviewed
and extracted by the coordinator into <raw>/_fetch/split_lists/labels/ on 2026-11-27; adapter_args.split_lists:
training train.txt, validation val.txt, optional test test.txt; one case per line, 'MR<digits> <category>' or
'MR-<digits> <category>', matched by the digits, which are unique across the 498 cases). Only the training list's
category is parsed (compared with the annotation in the stats); of the validation and test lists only the case ids are
read. The adapter refuses to run without the training and validation lists, with a case on two lists, counts other than
adapter_args.expected_counts (316 / 78 / 104), a listed id that is not an annotation key, or a test list that does not
complete the 498. A volume's split is decided from its case digits before any file or annotation item of the case is
read; test and unlisted cases are skipped, and so are validation cases while the registry split.use is [train] (user
decision 2026-11-27). With val in split.use, validation cases would be tagged official_split=val (evaluation only).

Modes (adapter_args.mode):
  lesion_type  per selected lesion slice: labels [category native], boxes [the annotation box of the slice], box_labels,
               the lesion mask when it agrees with the box (mask_values {'1': native}), count None (other lesions of the
               liver are not annotated), context_override = the part's context. adapter_args.parts run one phase each.
  phase        per selected lesion slice of every phase volume: labels [phase native] (label_values maps the file-name
               phase), no boxes or masks; the entry's question context names no phase.
Detection (audit 2026-11-27): every record of both modes carries detection_ok False. Only one lesion per patient is
annotated, so in a multi-lesion liver a slice's box is not its complete lesion set, and a 'detect all lesions' answer
with that one box would teach false negatives. The box and the mask serve the single-target grounded_box and
grounded_mask tasks only (the drawn region is classified; data_engine.build_shards.eligible keeps detection_ok False
records out of detection). The adapter refuses adapter_args.detection_ok true before reading anything.
Slices: the annotated slices of the phase whose box area reaches min_area_frac of the largest, evenly spaced up to
max_slices, always with the largest (the only one with msv_ok). Rendering: the slice is put in radiological display from
the NIfTI affine (the closest canonical RAS slice, as nibabel.as_closest_canonical, then the generic _display: patient
right on the viewer's left, anterior / superior up), resampled to square pixels, the longer side scaled to
adapter_args.canvas and centred on a square canvas (matrix size and spacing differ between phases, so the image geometry
must not give the phase away), with one MRI percentile window per volume seeded by case and phase (both entries write the
same PNG). Box and mask go through the same transform. PNGs: <raw>/_derived/lld_mmri_<render params hash>/.
Group = the case (one annotated lesion per patient); holdout = core's group hash under download_group lld_mmri (same
patients in both entries). Volumes are rendered by a small process pool (adapter_args.workers, at most 4: shared node).

CLI: `uv run python -m data_engine.adapters.custom.lld_mmri allow-list` checks the same split files and writes fetch_config
lld_mmri.hf.allow_from (training patients only, both case-name forms) for data_engine.download.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
import random
import re
import sys
import time
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.generic import _display
from data_engine.guard import assert_not_quarantined

RAW = Path("/home/prachh/work/mmbu/raw/lld_mmri")
CASE_ID = re.compile(r"MR-?(\d+)", re.I)
IMG = re.compile(r"^(?P<case>MR-?\d+)_(?P<k>\d+)_(?P<phase>[^_/]+)_0000\.nii\.gz$")
PLANES = {0: "sagittal", 1: "coronal", 2: "axial"}
SPLITS = ("train", "val", "test")
ALLOW_SPLITS = ("train",)            # the only patients ever fetched (user decision 2026-11-27: train only)
MAX_WORKERS = 4
RENDER_VERSION = 1


# ---- official split lists ------------------------------------------------------------------------------------------
def read_split_list(path: Path, values: bool = True) -> list[tuple[str, int | None]]:
    """[(case digits, first integer after the id or None)] per line holding an 'MR<digits>' id (e.g. 'MR207602 0'; the
    challenge release wrote -1 where a label was withheld). Lines without an id (headers, blanks) are skipped. With
    values=False only the ids are taken (every value None): the validation and test lists' labels are never parsed."""
    out = []
    for line in path.read_text(errors="replace").splitlines():
        m = CASE_ID.search(line)
        if m:
            rest = re.findall(r"-?\d+", line[m.end():]) if values else []
            out.append((m.group(1), int(rest[0]) if rest else None))
    return out


def _resolve(raw: Path, rel: str | None) -> Path | None:
    """The configured file, else the single file of that name below its folder (a copy that kept the release's
    sub-folders), else None."""
    if not rel:
        return None
    p = raw / rel
    if p.is_file():
        return p
    hits = sorted(h for h in p.parent.rglob(p.name) if h.is_file()) if p.parent.is_dir() else []
    if len(hits) > 1:
        raise AdapterError(f"lld_mmri: {len(hits)} files named {p.name} below {p.parent}; keep one")
    return hits[0] if hits else None


def annotation_keys(path: Path) -> tuple[dict, dict[str, str]]:
    """(annotation JSON, case digits -> annotation key). Only the keys are looked at here."""
    if not path.is_file():
        raise AdapterError(f"lld_mmri: annotation file {path} not found")
    ann = json.loads(path.read_text())
    keys: dict[str, str] = {}
    for k in ann["Annotation_info"]:
        d = re.sub(r"\D", "", k)
        if not CASE_ID.fullmatch(k) or d in keys:
            raise AdapterError(f"lld_mmri: unexpected or duplicate annotation key {k!r}")
        keys[d] = k
    return ann, keys


def load_splits(raw: Path, args: dict, keys: dict[str, str]) -> tuple[dict[str, str], dict[str, int | None], dict]:
    """(case digits -> 'train' | 'val' | 'test', training-list label per training case, {split: file}) from the official
    split files of adapter_args.split_lists, with the checks of the module docstring."""
    lists = args.get("split_lists") or {}
    paths = {s: _resolve(raw, lists.get(s)) for s in SPLITS}
    missing = [s for s in ("train", "val") if paths[s] is None]
    if missing:
        raise AdapterError(f"lld_mmri: official split list(s) {missing} not found under {raw} "
                           f"({ {s: lists.get(s) for s in missing} }); refusing to run without them "
                           "(docs/manual_downloads_2026-11-26.md D8)")
    split: dict[str, str] = {}
    train_labels: dict[str, int | None] = {}
    counts = {}
    for s in SPLITS:
        if paths[s] is None:
            continue
        rows = read_split_list(paths[s], values=s == "train")
        ids = [d for d, _ in rows]
        if len(ids) != len(set(ids)):
            raise AdapterError(f"lld_mmri: repeated ids in the {s} list {paths[s].name}")
        for d, value in rows:
            if d in split:
                raise AdapterError(f"lld_mmri: case {d} is on the {split[d]} and the {s} list")
            split[d] = s
            if s == "train":
                train_labels[d] = value
        counts[s] = len(ids)
    expected = {s: int(n) for s, n in (args.get("expected_counts") or {}).items()}
    bad = {s: n for s, n in counts.items() if s in expected and n != expected[s]}
    if bad:
        raise AdapterError(f"lld_mmri: split list counts {bad} differ from adapter_args.expected_counts {expected}")
    unknown = sorted(d for d in split if d not in keys)
    if unknown:
        raise AdapterError(f"lld_mmri: {len(unknown)} listed ids are not annotation keys, e.g. {unknown[:3]}")
    if paths["test"] is not None and set(split) != set(keys):
        raise AdapterError(f"lld_mmri: the train, val and test lists cover {len(split)} of the {len(keys)} annotated cases")
    return split, train_labels, paths


# ---- slices, orientation and rendering ------------------------------------------------------------------------------
def slice_boxes(item: dict) -> dict[int, list[float]]:
    """slice index -> [x_min, y_min, x_max, y_max] of the item's single lesion (repeated slices united)."""
    lesions = item["annotation"]["lesion"]
    if len(lesions) != 1:
        raise ValueError(f"{len(lesions)} lesions")
    out: dict[int, list[float]] = {}
    for b in next(iter(lesions.values()))["bbox"]["2D_box"]:
        z, box = int(b["slice_idx"]), [float(b["x_min"]), float(b["y_min"]), float(b["x_max"]), float(b["y_max"])]
        if z in out:
            o = out[z]
            box = [min(o[0], box[0]), min(o[1], box[1]), max(o[2], box[2]), max(o[3], box[3])]
        out[z] = box
    return out


def choose_slices(boxes: dict[int, list[float]], k: int, min_area_frac: float) -> tuple[list[int], int | None]:
    """(slices to render, the largest-area slice): slices whose box area reaches min_area_frac of the largest, evenly
    spaced up to k, the largest always among them."""
    area = {z: max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1]) for z, b in boxes.items()}
    if not area or max(area.values()) <= 0:
        return [], None
    best = max(sorted(area), key=lambda z: area[z])
    cand = sorted(z for z, a in area.items() if a > 0 and a >= min_area_frac * area[best])
    if len(cand) > k:
        pick = [cand[round(j * (len(cand) - 1) / (k - 1))] for j in range(k)] if k > 1 else [best]
        if best not in pick:
            pick[min(range(len(pick)), key=lambda i: (abs(pick[i] - best), i))] = best
        cand = sorted(set(pick))
    return cand, best


def to_display(a2d: np.ndarray, ornt) -> np.ndarray:
    """A raw slice [i, j] (fixed k) -> radiological display: flip each in-plane axis that runs toward L / P / I, order
    the two axes by world axis (the closest canonical RAS slice), then the generic _display."""
    (wi, di), (wj, dj) = ornt[0], ornt[1]
    a = a2d[::-1, :] if di < 0 else a2d
    a = a[:, ::-1] if dj < 0 else a
    return _display(a.T if wi > wj else a)


def display_spacing(zooms, ornt) -> tuple[float, float]:
    """(row, column) pixel spacing of to_display's output: display rows run along the world-higher in-plane axis."""
    zi, zj = float(zooms[0]), float(zooms[1])
    lower, higher = (zj, zi) if ornt[0][0] > ornt[1][0] else (zi, zj)
    return higher, lower


def render_slice(img8: np.ndarray, code: np.ndarray, row_sp: float, col_sp: float, canvas: int, pad: bool):
    """uint8 image + uint8 code map (bit 1 lesion mask, bit 2 annotation box) -> square pixels, the longer side scaled
    to canvas (0 = keep), centred on a canvas x canvas square when pad."""
    t = min(row_sp, col_sp)
    h, w = img8.shape
    nh, nw = max(1, round(h * row_sp / t)), max(1, round(w * col_sp / t))
    if canvas:
        s = canvas / max(nh, nw)
        nh, nw = max(1, round(nh * s)), max(1, round(nw * s))
    if (nh, nw) != (h, w):
        img8 = np.asarray(Image.fromarray(img8).resize((nw, nh), Image.BILINEAR))
        code = np.asarray(Image.fromarray(code).resize((nw, nh), Image.NEAREST))
    if canvas and pad and (nh, nw) != (canvas, canvas):
        top, left = (canvas - nh) // 2, (canvas - nw) // 2
        im, cd = np.zeros((canvas, canvas), np.uint8), np.zeros((canvas, canvas), np.uint8)
        im[top:top + nh, left:left + nw], cd[top:top + nh, left:left + nw] = img8, code
        img8, code = im, cd
    return img8, code


def bbox(mask2d: np.ndarray) -> list[float] | None:
    """[x, y, w, h] (pixel-edge frame) of the nonzero pixels, or None."""
    ys, xs = np.nonzero(mask2d)
    if not len(xs):
        return None
    return [float(xs.min()), float(ys.min()), float(xs.max() - xs.min() + 1), float(ys.max() - ys.min() + 1)]


def iou_xyxy(a, b) -> float:
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _xywh_to_xyxy(b):
    return [b[0], b[1], b[0] + b[2], b[1] + b[3]]


def _safe(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", s)


def _save_png(arr: np.ndarray, path: Path) -> None:
    if path.exists():
        return
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    Image.fromarray(arr).save(tmp, format="PNG")
    os.replace(tmp, path)


def _volume_job(job: dict) -> tuple[list[dict], dict]:
    """Worker: one phase volume -> rendered slices [{image, mask?, z, box, size, msv_ok, plane, mask_box_iou?}] + stats."""
    import nibabel as nib
    p, stats = job["params"], Counter()
    vol = nib.load(job["image"])
    data = np.asanyarray(vol.dataobj)
    if data.ndim == 4 and data.shape[3] == 1:
        data = data[..., 0]
    if data.ndim != 3:
        stats["skip:not_a_3d_volume"] += 1
        return [], dict(stats)
    nx, ny, nz = data.shape
    boxes = {int(z): b for z, b in job["boxes"].items()}
    if any(not 0 <= z < nz for z in boxes) or any(b[0] < -0.5 or b[1] < -0.5 or b[2] > nx + 0.5 or b[3] > ny + 0.5
                                                    for b in boxes.values()):
        stats["skip:annotation_box_outside_volume"] += 1
        return [], dict(stats)
    zooms = vol.header.get_zooms()[:3]
    ps = job.get("pixel_spacing")
    if ps and not np.allclose(sorted(float(v) for v in ps), sorted(float(v) for v in zooms[:2]), rtol=0.02, atol=0.01):
        stats["geom:pixel_spacing_differs_from_annotation"] += 1
    lab = None
    if job.get("label"):
        seg = nib.load(job["label"])
        lab = np.asanyarray(seg.dataobj)
        if lab.ndim == 4 and lab.shape[3] == 1:
            lab = lab[..., 0]
        if lab.shape != data.shape or not np.allclose(seg.affine, vol.affine, atol=1e-3):
            stats["mask:grid_differs_from_image"] += 1
            lab = None
        else:
            stats["mask_values:" + ",".join(str(int(v)) for v in np.unique(lab)[:6])] += 1
            ious, swapped = [], []
            for z, b in boxes.items():
                ii, jj = np.nonzero(lab[:, :, z])
                if not len(ii):
                    stats["agree:mask_empty_on_annotated_slice"] += 1
                    continue
                mb = [float(ii.min()), float(jj.min()), float(ii.max() + 1), float(jj.max() + 1)]
                ious.append(iou_xyxy(b, mb))
                swapped.append(iou_xyxy([b[1], b[0], b[3], b[2]], mb))
            if ious:
                stats["agree:volumes"] += 1
                stats["agree:median_iou_ge_0.5"] += int(float(np.median(ious)) >= 0.5)
                stats["agree:swapped_axes_fit_better"] += int(float(np.median(swapped)) > float(np.median(ious)) + 0.1)
    flat = np.asarray(data).ravel()
    vmin = float(flat.min())
    sample = flat[flat > vmin][::7].astype(np.float32)
    if not sample.size:
        stats["skip:constant_volume"] += 1
        return [], dict(stats)
    rng = random.Random(job["seed"])
    lo = float(np.percentile(sample, rng.uniform(*p["mri_percentiles"][0])))
    hi = float(np.percentile(sample, rng.uniform(*p["mri_percentiles"][1])))
    hi = hi if hi > lo else lo + 1.0
    ornt = nib.orientations.io_orientation(vol.affine)
    plane = PLANES[int(ornt[2][0])]
    row_sp, col_sp = display_spacing(zooms, ornt)
    chosen, best = choose_slices(boxes, p["max_slices"], p["min_area_frac"])
    out_dir = Path(job["out_dir"])
    out = []
    for z in chosen:
        img2d = to_display(np.asarray(data[:, :, z], dtype=np.float32), ornt)
        img8 = (np.clip((img2d - lo) / (hi - lo), 0, 1) * 255).round().astype(np.uint8)
        code = np.zeros((nx, ny), np.uint8)
        b = boxes[z]
        i0, i1 = max(0, math.floor(b[0])), min(nx, math.ceil(b[2]))
        j0, j1 = max(0, math.floor(b[1])), min(ny, math.ceil(b[3]))
        code[i0:i1, j0:j1] |= 2
        if lab is not None:
            code[np.asarray(lab[:, :, z]) > 0] |= 1
        im, cd = render_slice(np.ascontiguousarray(img8), np.ascontiguousarray(to_display(code, ornt)), row_sp, col_sp,
                              p["canvas"], p["pad_square"])
        box = bbox(cd & 2)
        if box is None:
            stats["skip:box_lost_in_rendering"] += 1
            continue
        stem = f"{_safe(job['case'])}_{_safe(job['phase'])}_z{z:03d}"
        ipath = out_dir / f"{stem}.png"
        _save_png(im, ipath)
        rec = {"image": str(ipath), "z": z, "box": box, "size": [int(im.shape[1]), int(im.shape[0])],
               "msv_ok": z == best, "plane": plane}
        if p["masks"]:
            mbox = bbox(cd & 1)
            if mbox is None:
                stats["mask:empty_on_slice"] += 1
            else:
                rec["mask_box_iou"] = round(iou_xyxy(_xywh_to_xyxy(box), _xywh_to_xyxy(mbox)), 3)
                if rec["mask_box_iou"] >= p["min_mask_box_iou"]:
                    mpath = out_dir / f"{stem}_mask.png"
                    _save_png((cd & 1).astype(np.uint8), mpath)
                    rec["mask"] = str(mpath)
                else:
                    stats["mask:dropped_low_iou_with_box"] += 1
        out.append(rec)
    return out, dict(stats)


def _run(jobs: list[dict], workers: int):
    """(job, result) in job order; at most 2 x workers volumes in flight, pending ones cancelled on early exit."""
    if workers <= 1:
        for job in jobs:
            yield job, _volume_job(job)
        return
    ex = ProcessPoolExecutor(max_workers=workers)
    try:
        it = iter(jobs)
        pending = deque((job, ex.submit(_volume_job, job)) for job in itertools.islice(it, 2 * workers))
        while pending:
            job, fut = pending.popleft()
            res = fut.result()
            nxt = next(it, None)
            if nxt is not None:
                pending.append((nxt, ex.submit(_volume_job, nxt)))
            yield job, res
    finally:
        ex.shutdown(wait=True, cancel_futures=True)


def params(args: dict, mode: str) -> dict:
    return {"max_slices": int(args.get("max_slices", 6)), "min_area_frac": float(args.get("min_area_frac", 0.25)),
            "canvas": int(args.get("canvas", 512)), "pad_square": bool(args.get("pad_square", True)),
            "mri_percentiles": [list(x) for x in args.get("mri_percentiles", [[0.0, 1.0], [99.0, 99.9]])],
            "masks": mode == "lesion_type", "min_mask_box_iou": float(args.get("min_mask_box_iou", 0.3))}


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    mode = a.get("mode")
    if mode not in ("lesion_type", "phase"):
        raise AdapterError(f"lld_mmri: adapter_args.mode must be lesion_type or phase, got {mode!r}")
    if a.get("detection_ok", False):
        raise AdapterError("lld_mmri: adapter_args.detection_ok must be false: one lesion per patient is annotated, so a "
                           "slice's box is not its complete lesion set (detection would teach false negatives)")
    ann, keys = annotation_keys(ctx.raw / a["annotation_file"])
    split, train_labels, _ = load_splits(ctx.raw, a, keys)          # refuses to run without the official lists
    names = {int(v): k for k, v in ann["Category_info"].items() if isinstance(v, int) and v >= 0}
    if mode == "lesion_type" and {int(k): v for k, v in a["label_values"].items()} != names:
        raise AdapterError(f"lld_mmri: adapter_args.label_values differ from the annotation Category_info {names}")
    info = ann["Annotation_info"]
    root = ctx.raw / a.get("hf_root", "_hf/wanglab__LLD-MMRI-MedSAM2")
    only_phase, phase_map = a.get("phase"), a.get("phase_name_map") or {}
    p = params(a, mode)
    render_key = {k: p[k] for k in ("canvas", "pad_square", "mri_percentiles")} | {"version": RENDER_VERSION}
    out_dir = ctx.raw / "_derived" / ("lld_mmri_" + hashlib.sha1(json.dumps(render_key, sort_keys=True).encode())
                                      .hexdigest()[:10])
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = []
    for img in sorted((root / "images").glob("*.nii.gz")) if (root / "images").is_dir() else []:
        m = IMG.match(img.name)
        if not m:
            ctx.stats["skip:unparsed_name"] += 1
            continue
        phase = m["phase"]
        if only_phase and phase != only_phase:                      # another part's phase (decided from the name)
            continue
        d = re.sub(r"\D", "", m["case"])
        s = split.get(d, "unknown")
        if not ctx.usable(s):                                       # decided from the case id, before any read
            continue
        key = keys[d]
        items = [it for it in info[key] if it.get("phase") == phase_map.get(phase, phase)]
        if len(items) != 1:
            ctx.stats["skip:no_annotation_item_for_phase"] += 1
            continue
        try:
            boxes = slice_boxes(items[0])
        except (ValueError, KeyError, TypeError):
            ctx.stats["skip:not_one_annotated_lesion"] += 1
            continue
        cat = int(next(iter(items[0]["annotation"]["lesion"].values()))["category"])
        ctx.stats["name_k_equals_category" if int(m["k"]) == cat else "name_k_differs_from_category"] += 1
        if s == "train" and train_labels.get(d) is not None:
            ctx.stats["train_list_label_equals_category" if train_labels[d] == cat else
                      "train_list_label_differs_from_category"] += 1
        native = ctx.map_value(str(cat) if mode == "lesion_type" else phase)
        label = root / "labels" / img.name.replace("_0000.nii.gz", ".nii.gz") if p["masks"] else None
        if label is not None and not label.exists():
            ctx.stats["mask:file_missing"] += 1
            label = None
        jobs.append({"image": str(img), "label": str(label) if label else None, "case": key, "phase": phase,
                     "boxes": {str(z): b for z, b in boxes.items()}, "pixel_spacing": items[0].get("pixel_spacing"),
                     "seed": f"lld_mmri::{key}::{phase}", "params": p, "out_dir": str(out_dir),
                     "meta": {"split": s, "native": native, "phase_native": items[0].get("phase")}})
    for job, (slices, stats) in _run(jobs, min(MAX_WORKERS, int(a.get("workers", MAX_WORKERS)))):
        ctx.stats.update(stats)
        meta = job["meta"]
        ctx.stats[f"volumes:{meta['split']}"] += 1
        rel = Path(job["image"]).relative_to(ctx.raw).as_posix()
        for f in slices:
            fields = {"group_override": job["case"], "labels": [meta["native"]], "size": f["size"], "case": job["case"],
                      "phase": meta["phase_native"], "plane": f["plane"], "slice_index": f["z"], "msv_ok": f["msv_ok"],
                      "detection_ok": False}                      # one annotated lesion per patient (module docstring)
            if mode == "lesion_type":
                fields.update(boxes=[f["box"]], box_labels=[meta["native"]], count=None,
                              mask_box_iou=f.get("mask_box_iou"))
                if f.get("mask"):
                    fields.update(mask=f["mask"], mask_values={"1": meta["native"]}, mask_labels=[meta["native"]])
                if a.get("context"):
                    fields["context_override"] = a["context"]
            yield ctx.record(Path(f["image"]), f"{rel}#z{f['z']}", meta["split"], **fields)


# ---- allow list for data_engine.download (fetch_config lld_mmri.hf.allow_from) ---------------------------------------
def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_allow_list(raw: Path = RAW, entry: dict | None = None, out: Path | None = None) -> dict:
    """Check the official split files (load_splits) and write the patients of ALLOW_SPLITS (the official training list
    only), each in both case-name forms ('MR<digits>', 'MR-<digits>'), to fetch_config lld_mmri.hf.allow_from (relative
    to the raw dir). Validation, test and unlisted patients are never written, so data_engine.download never requests
    their files."""
    from data_engine.fetchers import load_config
    from data_engine.registry.ledger import load_entries
    assert_not_quarantined(raw)
    entry = entry or load_entries()["lld_mmri_lesion_type"]
    a = entry["adapter_args"]
    _, keys = annotation_keys(raw / a["annotation_file"])
    split, _, paths = load_splits(raw, a, keys)
    use = sorted(d for d, s in split.items() if s in ALLOW_SPLITS)
    out = out or raw / load_config()["lld_mmri"]["hf"]["allow_from"]
    data = {"ids": sorted({f"MR{d}" for d in use} | {f"MR-{d}" for d in use}), "patients": len(use),
            "split_counts": dict(sorted(Counter(split.values()).items())),
            "rule": "training patients of the official split lists only (user decision 2026-11-27: train only), each id "
                    "in both case-name forms",
            "sources": {pth.relative_to(raw).as_posix(): _sha256(pth) for pth in paths.values() if pth is not None},
            "built": time.strftime("%Y-%m-%dT%H:%M:%S")}
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".part")
    tmp.write_text(json.dumps(data, indent=1) + "\n")
    tmp.rename(out)
    return data


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="LLD-MMRI helpers")
    ap.add_argument("command", choices=["allow-list"])
    ap.add_argument("--raw", type=Path, default=RAW)
    a = ap.parse_args(argv)
    try:
        data = build_allow_list(a.raw)
    except AdapterError as e:                       # e.g. the official split lists are not there yet: nothing written
        print(f"not written: {e}", file=sys.stderr)
        return 1
    print(json.dumps({k: v for k, v in data.items() if k != "ids"} | {"ids": len(data["ids"])}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
