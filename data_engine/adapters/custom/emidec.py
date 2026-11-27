"""EMIDEC adapter (registry entry emidec_structures; download_group emidec).

Layout (verified 2026-11-27 on emidec-dataset-1.0.1.zip, 63,830,149 bytes, sha256 9270495a...; all 301 members
extracted, fetch_config emidec.extract), below <raw>/emidec-dataset-1.0.1/:
  Readme.txt                                   '100 cases: 33 normal cases (... 'N') and 67 pathological cases'
  Case <L><NNN>.txt                            clinical text file of each case (100; never read)
  Case_<L><NNN>/Images/Case_<L><NNN>.nii.gz    delayed-enhancement short-axis stack (X, Y, Z), float64 0..4095, Z = 4-10
  Case_<L><NNN>/Contours/Case_<L><NNN>.nii.gz  label map on the same voxel grid: uint8 (86 cases) or uint16 (14 cases)
  L is N for 33 case ids (N006 ... N089) and P for 67 (P001 ... P100); the ids 001-100 are shared out without gaps.
Only the training release was downloaded; the 50-case test set is a separate download that was never fetched. The
adapter accepts exactly these names: any other entry of the release folder (a test case, a test-named folder, a stray
file) raises before anything is opened, as does a case count other than adapter_args.expected_cases. Every case is
official 'train', decided (ctx.usable) before any file is read. split.use also names val, but EMIDEC has no official
validation set, so no record ever carries official_split 'val'; the case-level carve-out split.notes asks for is the
holdout below.

Labels (np.unique on all 100 maps): values {0, 1, 2, 3, 4} only; N cases hold {0, 1, 2}, P cases {0, 1, 2, 3} (27) or
{0, 1, 2, 3, 4} (40). The value meaning of https://emidec.com/dataset (1 cavity, 2 normal myocardium, 3 myocardial
infarction, 4 no-reflow; Readme.txt names the areas without values) holds on the maps: label 1 is enclosed (2 of its
82,894 in-plane boundary pixel pairs touch background), label 2 is the outer ring (55% of its boundary pairs are
background), label 4 borders 3 (6,008 pairs) and 1 (2,837) and hardly ever background (112): a core inside the infarct
at the endocardium. On the images (values offset to mid-range: the median of a case's nonzero voxels is 2,068-2,699),
the mean of label 3 exceeds that of label 2 in all 67 P cases, label 1 exceeds label 2 in all 100 cases, and label 4 is
darker than label 3 in 39 of the 40 cases that have it (a hypo-enhanced core).

Geometry: the image header is a bare sform diag(-1, -1, 1) (sform_code 2, qform_code 0) without zooms; the 14 uint16
maps carry diag(-sx, -sy, sz) (qform 2, sform 1) on the same voxel grid, so headers are not compared; shape and pixdim
agree in every case (a mismatch raises). As for ACDC (same Dijon release style) the header has no anatomical meaning:
slices are cut along the last axis and shown as data[:, :, z].T, which is also what generic nifti_seg gives for these
headers. A visual check of five cases (P004, P076, P091, N006, N033) shows the conventional short-axis view: chest wall
at the top, liver at the lower left, the right ventricle left of the LV, and every label on its structure (also for
the uint16 maps). In-plane pixels are square (1.367-1.875 mm; non-square pixels raise), pixdim z 8-13 mm. Each slice
is windowed by percentiles (generic._to_uint8 'mri', seeded by download group + volume + slice) and upscaled by the
integer factor that brings its longer side to display_min_side without passing display_max_side (bicubic image, nearest
labels). Areas in adapter_args are native pixels. Slice PNGs go to <raw>/_derived/slices/, label maps to
<raw>/_derived/masks/<entry id>/ (atomic writes, rewritten on every run).

Records: each case's short-axis slices with >= min_area labelled pixels, at most max_slices evenly spaced (every one of
the 708 slices is labelled, 4-10 per case, so all are kept). Components of a class smaller than box_min_area native px
are erased from the slice's label map (stat stray_components_removed), so a listed class is visible; every remaining
component gets a box (classes in value order, components largest first). labels = mask_labels = the classes present.
Records carry 'slice' (z index). count is None (no counting task).

Groups and holdout: the group is the case folder (one exam per patient, results paper sec. 2.1; adapter_args.group_from
must give exactly that name, else AdapterError). The holdout is stratified by the N/P letter, as split.notes asks:
within each letter the cases are ordered by core's group hash (sha1('<download_group>::<case>'), the quantity behind
Context.assign) and the first max(1, round(holdout_frac * n)) are held out: at the default 0.08, 3 of the 33 N cases
(N016, N024, N070) and 5 of the 67 P cases (P004, P009, P091, P092, P097). The assignment depends only on the case
list, so a later label space of this download group (e.g. a case-level diagnosis entry run by this module) holds out
the same cases.
"""
from __future__ import annotations

import hashlib
import math
import os
import random
import re
from pathlib import Path
from typing import Iterator

import nibabel as nib
import numpy as np
from PIL import Image
from scipy import ndimage

from data_engine.adapters.core import DEFAULT_HOLDOUT_FRAC, AdapterError, Context
from data_engine.adapters.generic import _to_uint8
from data_engine.adapters.masks import EIGHT, components
from data_engine.guard import assert_not_quarantined

ROOT = "emidec-dataset-1.0.1"
CASE = re.compile(r"^Case_(?P<letter>[NP])(?P<num>\d{3})$")
CLINICAL = re.compile(r"^Case (?P<letter>[NP])(?P<num>\d{3})\.txt$")
OTHER_OK = {"Readme.txt"}
K_MAX_BOXES = 10


def _write_png(arr: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.{os.getpid()}.tmp.png")
    Image.fromarray(arr).save(tmp)
    tmp.replace(path)


def list_cases(root: Path, expected: dict[str, int]) -> list[str]:
    """Case folder names of the release folder, sorted. Every entry must be a Case_<L><NNN> folder, its
    'Case <L><NNN>.txt' file or Readme.txt (name check only, nothing is opened); the per-letter counts must equal
    `expected`."""
    cases, texts = [], set()
    for p in sorted(root.iterdir()):
        if p.is_dir() and CASE.match(p.name):
            cases.append(p.name)
        elif p.is_file() and (CLINICAL.match(p.name) or p.name in OTHER_OK):
            texts.add(p.name)
        else:
            raise AdapterError(f"emidec: unexpected entry {p} in the training release")
    counts = {k: sum(c[5] == k for c in cases) for k in expected}
    if counts != expected or len(cases) != sum(expected.values()):
        raise AdapterError(f"emidec: {counts} cases per letter in {root}, expected {expected}")
    missing = [c for c in cases if f"Case {c[5:]}.txt" not in texts]
    if missing:
        raise AdapterError(f"emidec: cases without their clinical text file: {missing[:5]}")
    return cases


def case_order(key: str, cases) -> list[str]:
    """Cases in core's group-hash order: sha1('<key>::<case>'), the quantity behind Context.assign."""
    return sorted(cases, key=lambda c: (int(hashlib.sha1(f"{key}::{c}".encode()).hexdigest()[:8], 16), c))


def holdout_cases(key: str, cases: list[str], frac: float) -> set[str]:
    """Per N/P letter, the first max(1, round(frac * n)) cases in core's group-hash order (frac 0: no holdout)."""
    if frac <= 0:
        return set()
    out: set[str] = set()
    for letter in sorted({c[5] for c in cases}):
        mine = [c for c in cases if c[5] == letter]
        out.update(case_order(key, mine)[:max(1, round(frac * len(mine)))])
    return out


def display_factor(h: int, w: int, lo: int, hi: int) -> int:
    """Integer upscale bringing the longer side to `lo` px without passing `hi` (1 when `lo` is 0)."""
    f = max(1, math.ceil(lo / max(h, w))) if lo else 1
    while f > 1 and max(h, w) * f > hi:
        f -= 1
    return f


def erase_small(lm: np.ndarray, values: list[int], min_px: int) -> tuple[np.ndarray, int]:
    """Label map without the 8-connected components of each value smaller than min_px; (map, components erased)."""
    out, n_removed = lm.copy(), 0
    for v in values:
        lab, n = ndimage.label(lm == v, structure=EIGHT)
        if n:
            small = np.nonzero(np.bincount(lab.ravel())[1:] < min_px)[0] + 1
            if len(small):
                out[np.isin(lab, small)] = 0
                n_removed += int(len(small))
    return out, n_removed


def evenly(idx: list[int], k: int) -> list[int]:
    if len(idx) > k:
        idx = [idx[round(j * (len(idx) - 1) / (k - 1))] for j in range(k)] if k > 1 else [idx[len(idx) // 2]]
    return idx


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    values = {int(k): v for k, v in a["mask_values"].items()}
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    if set(values.values()) != natives:
        raise AdapterError(f"emidec: mask_values {sorted(values.values())} must name exactly the natives "
                           f"{sorted(natives)}")
    if not ctx.usable("train"):                  # every case is official train; decided before anything is listed
        return
    root = ctx.raw / a.get("root", ROOT)
    if not root.is_dir():
        raise AdapterError(f"emidec: release folder {root} is missing")
    cases = list_cases(root, {k: int(v) for k, v in a["expected_cases"].items()})
    key = (ctx.entry.get("source") or {}).get("download_group") or ctx.entry["id"]
    held = holdout_cases(key, cases, float(a.get("holdout_frac", DEFAULT_HOLDOUT_FRAC)))
    min_area, box_min = int(a.get("min_area", 10)), int(a.get("box_min_area", 9))
    max_slices = int(a.get("max_slices", 10))
    lo, hi = int(a.get("display_min_side", 0)), int(a.get("display_max_side", 512))
    vals = sorted(values)
    derived = ctx.raw / "_derived"
    for case in cases:
        img_path = root / case / "Images" / f"{case}.nii.gz"
        lab_path = root / case / "Contours" / f"{case}.nii.gz"
        vrel = img_path.relative_to(ctx.raw).as_posix()
        if ctx.group(vrel) != case:
            raise AdapterError(f"emidec: adapter_args.group_from must give the case folder {case!r}, "
                               f"not {ctx.group(vrel)!r}")
        if not (img_path.is_file() and lab_path.is_file()):
            raise AdapterError(f"emidec: {case} lacks its image or label volume")
        img, seg = nib.load(str(img_path)), nib.load(str(lab_path))
        zooms = [float(z) for z in img.header.get_zooms()[:3]]
        if img.shape != seg.shape or len(img.shape) != 3 or \
                not np.allclose(zooms, [float(z) for z in seg.header.get_zooms()[:3]], atol=1e-3):
            raise AdapterError(f"emidec: {case} image {img.shape} {zooms} and label map {seg.shape} disagree")
        if abs(zooms[0] - zooms[1]) > 1e-3:
            raise AdapterError(f"emidec: {case} has non-square pixels {zooms[:2]}")
        data = np.asanyarray(img.dataobj).astype(np.float32)
        lab = np.asanyarray(seg.dataobj).astype(np.int32)
        stray = set(np.unique(lab).tolist()) - set(vals) - {0}
        if stray:
            raise AdapterError(f"emidec: {case} label map holds values {sorted(stray)} outside mask_values")
        area = (lab > 0).sum(axis=(0, 1))
        zs = evenly([z for z in range(lab.shape[2]) if area[z] >= min_area], max_slices)
        ctx.stats["slices_skipped:small_or_unlabelled"] += lab.shape[2] - len(zs)
        side = "holdout" if case in held else "train"
        ctx.stats[f"cases:{side}:{case[5]}"] += 1
        for z in zs:
            rng = random.Random(f"{key}::{vrel}::{z}")
            img8 = _to_uint8(np.ascontiguousarray(data[:, :, z].T), "mri", rng, [])
            lm, n_removed = erase_small(np.ascontiguousarray(lab[:, :, z].T), vals, box_min)
            ctx.stats["stray_components_removed"] += n_removed
            present = [v for v in vals if (lm == v).any()]
            if not present:
                ctx.stats["skip:slice_empty_after_cleaning"] += 1
                continue
            f = display_factor(*img8.shape, lo, hi)
            if f > 1:
                img8 = np.asarray(Image.fromarray(img8).resize((img8.shape[1] * f, img8.shape[0] * f), Image.BICUBIC))
                lm = np.repeat(np.repeat(lm, f, axis=0), f, axis=1)
            stem = f"{case}_sax{z:02d}_x{f}"
            ipath, mpath = derived / "slices" / f"{stem}.png", derived / "masks" / ctx.entry["id"] / f"{stem}.png"
            _write_png(np.ascontiguousarray(img8), ipath)
            _write_png(lm.astype(np.uint8), mpath)
            boxes, box_labels = [], []
            for v in present:
                bs = components(lm, v, box_min * f * f)
                boxes += [[float(t) for t in b] for b in bs]
                box_labels += [values[v]] * len(bs)
                ctx.stats[f"components:{values[v]}"] += len(bs)
            labels = sorted(values[v] for v in present)
            detection_ok = max(box_labels.count(values[v]) for v in present) <= K_MAX_BOXES
            ctx.stats[f"slices:{side}"] += 1
            yield ctx.record(ipath, f"{vrel}#sax{z}", "train", labels=labels, boxes=boxes, box_labels=box_labels,
                             mask=str(mpath), mask_values={str(v): values[v] for v in present}, mask_labels=labels,
                             count=None, size=[int(img8.shape[1]), int(img8.shape[0])], group_override=case,
                             split=side, slice=z, detection_ok=detection_ok)
