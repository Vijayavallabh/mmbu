"""KiTS23 adapter (registry entries kits23_segmentation and kits23_histology; download_group kits23). One module serves
both entries: adapter_args.mode (segmentation | histology) selects the label space, and each entry emits only its own
labels. Both modes share the case split, the speck cleanup and the rendered slice PNGs (same window per slice), so a
slice used by both entries is one image file. The window and cleanup args must stay identical across the two YAMLs.

Layout (verified 2026-10-18) under <raw> = /home/prachh/work/mmbu/raw/kits23 (adapter_args.root, images, labels):
  _hf/neheller__KiTS-Challenge-Imaging/images/case_NNNNN.nii.gz         489 CT volumes, float64 HU (integral values,
      -1024..>1000), shape (slices, rows, columns) with an sform whose axis codes are I, P, L in every case: axis 0 is
      the axial slice index, rows run anterior -> posterior and columns run from the patient's right to the patient's
      left. A stored axial slice is therefore already in radiological display (anterior up, patient right on the
      viewer's left) and is never flipped (visually confirmed: liver on the viewer's left, spine posterior). In-plane
      pixels are square (0.39-1.04 mm), slices 0.5-5 mm. A case with other axis codes would be skipped (none).
  _hf/neheller__KiTS-Challenge-Imaging/segmentations/case_NNNNN.nii.gz  489 uint8 label maps, same shape and affine,
      values 0 background, 1 kidney, 2 tumor, 3 cyst (adapter_args.mask_values = the registry natives verbatim).
  _downloads/kits23.json   489 clinical records keyed by case_id (tumor_histologic_subtype; histology mode only).
  The legacy interpolated/ volumes were deleted after download and the HF cache metadata (.cache/) is never read.
Cases present: case_00000-case_00299 and case_00400-case_00588. The official test cases (case_00589-case_00698,
kits23/__init__.py TESTING_CASE_NUMBERS) were never downloaded.

Splits and groups: the official split is decided from the case number in the file name before any file of the case is
opened: numbers in adapter_args.training_cases (kits23/__init__.py TRAINING_CASE_NUMBERS = list(range(300)) +
list(range(400, 589))) are 'train', every other number is 'test' and is never read. The adapter refuses
training_cases that overlap adapter_args.test_cases. One case is one patient (split.group_key case_id): group =
'case_NNNNN', and the train/holdout side is core's group hash keyed by the download group, so both entries hold out the
same patients. No other registry entry contains KiTS patients (checked 2026-10-18: no C4KC-KiTS, KiTS19/21, ULS23 or
AbdomenCT-1K entry; FLARE22 images are MSD pancreas scans, CT-ORG is LiTS + others), so holdout_namespace is unset; if
set, the side is hashed under that namespace instead (for a future entry that shares these patients).

Labels: voxel value -> adapter_args.mask_values. Natives are never merged or split, and no side is added: the kidney
label covers both kidneys, and the image orientation is only displayed, never encoded in a label.
Volume cleanup (both modes, before anything else): each 26-connected 3D component of a label smaller than
instance_min_mm3[label] takes the most common value of its 26-neighbour ring (background when the ring is mostly
background). The KiTS masks come from a HU-threshold post-processing of 2D contours and carry stray voxels: over the
489 cases every second-largest tumor component is either <= 34 mm3 (mostly 1-8 voxels) or >= 85 mm3.
Slice cleanup (both modes; the label map is resampled with the image to square pixels, nearest neighbour): each
8-connected component of a label smaller than speck_area px, and each enclosed 4-connected background hole smaller than
speck_area px, takes the most common value of its one-pixel ring, so an embedded speck merges into the region around it
and an isolated one is erased.

Boxes (one per instance): a tumor or a cyst instance is a 3D component of its label; a kidney is a 3D component of the
kidney region (kidney + tumor + cyst, so a kidney cut in two by its tumor stays one kidney) with >= kidney_main_mm3,
and a smaller kidney-region component (a fragment beside a kidney) joins the nearest kidney. On a slice, the 2D
components of a label are grouped by the instance most of their pixels belong to; an instance gets one box, around its
largest 2D component, when that component holds at least 1 - max_outside_frac of the instance's pixels on the slice and
has >= box_min_area px. When some instance of a label fails (kidney parenchyma split around a tumor, a cyst cut into
several pieces, a cross-section under box_min_area px), the slice gets no box for that label, so a label's boxes always
cover every instance of it (detection targets are complete) and no box is tiny; the label stays mask-grounded. count is
None (a per-slice instance count is not an object count, and the entries have no counting task).

Slices:
  segmentation  per class in adapter_args.class_priority order (rarest first), the candidate slices are those with
                >= class_min_mm2 of it, and slices_per_class of them are taken at the centres of equal parts of the
                candidate list; a pick is skipped when an already chosen slice closer than min_gap_mm shows the class
                (so small structures on thin-slice scans are not sampled twice at nearly the same level).
  histology     cases whose tumor label is exactly one 3D component after the volume cleanup
                (adapter_args.single_tumor_filter; the subtype is a case-level pathology label and a multi-tumor
                report does not say which tumor it describes) and whose
                kits23.json tumor_histologic_subtype is a usable native (null and exclude_values are skipped before any
                volume is opened). Candidate slices show the tumor with >= max(tumor_min_mm2, largest_frac x its
                largest cross-section) and one box (rule above); max_slices of them are taken at the centres of equal
                parts, then thinned to min_gap_mm. A record has labels [subtype] and the tumor box labelled with the
                subtype (grounded_box asks the subtype of the boxed mass).
Window: one of ct_windows per slice, drawn by a generator seeded with (download group, case, slice index), so every
entry and every rerun renders a slice identically. Slice PNGs are written once by atomic rename to
<raw>/_derived/slices/<case>/<case>_axi<z>_c<center>_w<width>.png (the window is part of the name); delete that tree
after changing the rendering code. Segmentation label maps are rewritten atomically on every run under
<raw>/_derived/masks/<entry id>/<case>/. The image volume is decompressed only when a chosen slice has no PNG yet.
Cases are processed by a process pool (adapter_args.workers, capped at 12: the node is shared) and yielded in case order.
"""
from __future__ import annotations

import itertools
import json
import math
import os
import random
import re
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image
from scipy import ndimage

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.masks import EIGHT
from data_engine.guard import assert_not_quarantined

MODES = ("segmentation", "histology")
MAX_WORKERS = 12
CASE = re.compile(r"^case_(\d{5})\.nii\.gz$")
TRAINING_CASES = ((0, 299), (400, 588))          # kits23/__init__.py TRAINING_CASE_NUMBERS
TEST_CASES = (589, 698)                          # kits23/__init__.py TESTING_CASE_NUMBERS (never downloaded)
DISPLAY_CODES = ("I", "P", "L")                  # axial index, rows anterior -> posterior, columns patient R -> L
KIDNEY, TUMOR, CYST = 1, 2, 3
CUBE = np.ones((3, 3, 3), bool)
FOUR = ndimage.generate_binary_structure(2, 1)


# ---- splits --------------------------------------------------------------------------------------------------------
def case_numbers(ranges) -> frozenset[int]:
    """Inclusive [lo, hi] ranges -> set of case numbers."""
    out: set[int] = set()
    for lo, hi in ranges:
        lo, hi = int(lo), int(hi)
        if lo > hi:
            raise AdapterError(f"kits23: bad case range [{lo}, {hi}]")
        out.update(range(lo, hi + 1))
    return frozenset(out)


def training_numbers(args: dict) -> frozenset[int]:
    """Case numbers of the official training set; refuses ranges that reach into the official test numbers."""
    train = case_numbers(args.get("training_cases") or TRAINING_CASES)
    lo, hi = (int(v) for v in args.get("test_cases") or TEST_CASES)
    clash = sorted(n for n in train if lo <= n <= hi)
    if clash:
        raise AdapterError(f"kits23: training_cases overlap the official test cases {lo}-{hi}: {clash[:5]}")
    return train


def case_split(name: str, train: frozenset[int]) -> tuple[str | None, str]:
    """(case id, official split) from a file name alone: 'train' for a training case number, 'test' for any other
    number, (None, 'unknown') for a name that is not case_NNNNN.nii.gz."""
    m = CASE.match(name)
    if not m:
        return None, "unknown"
    return f"case_{m.group(1)}", ("train" if int(m.group(1)) in train else "test")


# ---- slice selection -----------------------------------------------------------------------------------------------
def even_picks(cands: list[int], n: int) -> list[int]:
    """n items at the centres of n equal parts of `cands` (all of them when there are at most n)."""
    m = len(cands)
    if n <= 0 or m == 0:
        return []
    if m <= n:
        return list(cands)
    return [cands[int((j + 0.5) * m / n)] for j in range(n)]


def select_slices(areas: dict[int, np.ndarray], plan: list[tuple[int, float, int]], gap: float) -> list[int]:
    """Segmentation slices of one case. areas: mask value -> labelled px per axial slice; plan: [(mask value, min px,
    n), ...] in priority order. Per class, n targets are spread evenly (even_picks) over the slices with >= min px of it; a
    target is skipped when an already chosen slice closer than `gap` slices shows the class with >= min px."""
    chosen: list[int] = []
    for cls, min_px, n in plan:
        a = areas.get(cls)
        if a is None:
            continue
        for t in even_picks([int(z) for z in np.flatnonzero(a >= min_px)], n):
            if any(abs(c - t) < gap and a[c] >= min_px for c in chosen):
                continue
            chosen.append(t)
    return sorted(set(chosen))


def histology_slices(area: np.ndarray, boxable: np.ndarray, n: int, frac: float, min_px: float, gap: float) -> list[int]:
    """Subtype slices of one single-tumor case: cross-sections of >= max(min_px, frac x the largest one) whose tumor
    pixels form one box (`boxable`), n of them spread evenly (even_picks), then thinned so no two are closer than
    `gap` slices."""
    if area.size == 0 or float(area.max()) <= 0:
        return []
    thr = max(float(min_px), frac * float(area.max()))
    out: list[int] = []
    for z in even_picks([int(z) for z in np.flatnonzero((area >= thr) & boxable)], n):
        if all(abs(z - c) >= gap for c in out):
            out.append(z)
    return out


# ---- labels --------------------------------------------------------------------------------------------------------
def histology_label(value, natives: set[str], exclude: set[str]) -> tuple[str | None, str]:
    """kits23.json tumor_histologic_subtype -> (native, 'ok') or (None, reason): null, an excluded value (e.g. the
    'other' catch-all) or a value the registry does not list (counted as an unknown label, never renamed)."""
    if value is None or (isinstance(value, str) and not value.strip()):
        return None, "null"
    v = str(value).strip()
    if v in exclude:
        return None, f"excluded:{v}"
    if v not in natives:
        return None, f"unknown_label:{v}"
    return v, "ok"


def instance_count(mask: np.ndarray, min_voxels: int = 1) -> tuple[int, list[int]]:
    """26-connected 3D components of `mask` with >= min_voxels voxels: (count, sizes largest first)."""
    lab, n = ndimage.label(mask, structure=CUBE)
    if not n:
        return 0, []
    sizes = sorted((int(s) for s in np.bincount(lab.ravel())[1:]), reverse=True)
    kept = [s for s in sizes if s >= min_voxels]
    return len(kept), kept


# ---- volume cleanup and instances ----------------------------------------------------------------------------------
def absorb_small_3d(vol: np.ndarray, min_voxels: dict[int, int]) -> tuple[np.ndarray, Counter]:
    """Each 26-connected 3D component of a value smaller than min_voxels[value] takes the most common value of its
    26-neighbour ring (background when the ring is mostly background), values processed in the given order. Returns
    (volume, components absorbed per value); the input is not modified."""
    out, n = vol, Counter()
    for v, k in min_voxels.items():
        if k <= 1:
            continue
        comp, num = ndimage.label(out == v, structure=CUBE)
        if not num:
            continue
        sizes = np.bincount(comp.ravel())
        small = [i for i in range(1, num + 1) if sizes[i] < k]
        if not small:
            continue
        objs = ndimage.find_objects(comp)
        if out is vol:
            out = vol.copy()
        for i in small:
            win = tuple(slice(max(0, s.start - 1), s.stop + 1) for s in objs[i - 1])
            sp = comp[win] == i
            ring = ndimage.binary_dilation(sp, CUBE) & ~sp
            vals = out[win][ring]
            out[win][sp] = int(np.bincount(vals).argmax()) if vals.size else 0
            n[v] += 1
    return out, n


def kidney_instances(region: np.ndarray, zooms: list[float], main_min_voxels: int) -> tuple[np.ndarray, int]:
    """Instance id per voxel of the kidney region (kidney + tumor + cyst, `region` bool): its 26-connected components
    with >= main_min_voxels voxels are the kidneys, and every smaller component (a fragment beside a kidney) joins the
    kidney whose centroid is nearest in mm. Without any component that big, every component is its own instance.
    Returns (ids, number of instances)."""
    comp, num = ndimage.label(region, structure=CUBE)
    if not num:
        return comp, 0
    sizes = np.bincount(comp.ravel())
    idx = np.arange(1, num + 1)
    main = [int(i) for i in idx if sizes[i] >= main_min_voxels]
    if not main:
        return comp, int(num)
    cent = np.array(ndimage.center_of_mass(region, comp, idx)) * np.asarray(zooms, float)
    remap = np.zeros(num + 1, np.int32)
    for i in idx:
        d = [float(np.linalg.norm(cent[i - 1] - cent[j - 1])) for j in main]
        remap[i] = main[int(np.argmin(d))]
    return remap[comp], len(main)


# ---- slice cleanup and boxes ---------------------------------------------------------------------------------------
def absorb_specks(lm: np.ndarray, values: list[int], speck_area: int, fill_holes: bool = True,
                  passes: int = 4) -> tuple[np.ndarray, int]:
    """Each 8-connected component of a value in `values` smaller than speck_area px, and (fill_holes) each 4-connected
    background component smaller than speck_area px that does not touch the border, takes the most common value of its
    one-pixel ring (background when the ring is mostly background). Repeats while something changes (<= passes).
    Returns (label map, components absorbed)."""
    out, n = lm, 0
    targets = list(values) + ([0] if fill_holes else [])
    h, w = lm.shape
    for _ in range(passes):
        changed = False
        for v in targets:
            comp, k = ndimage.label(out == v, structure=FOUR if v == 0 else EIGHT)
            if not k:
                continue
            sizes = np.bincount(comp.ravel())
            for i, sl in enumerate(ndimage.find_objects(comp), start=1):
                if sl is None or sizes[i] >= speck_area:
                    continue
                if v == 0 and (sl[0].start == 0 or sl[1].start == 0 or sl[0].stop == h or sl[1].stop == w):
                    continue                                    # background reaching the border is not a hole
                win = tuple(slice(max(0, s.start - 1), s.stop + 1) for s in sl)
                sp = comp[win] == i
                ring = ndimage.binary_dilation(sp, EIGHT) & ~sp
                if out is lm:
                    out = lm.copy()
                vals = out[win][ring]
                new = int(np.bincount(vals).argmax()) if vals.size else 0
                if new == v:
                    continue
                out[win][sp] = new
                n += 1
                changed = True
        if not changed:
            break
    return out, n


def instance_boxes(lm: np.ndarray, value: int, inst: np.ndarray, min_area: int,
                   max_outside: float) -> tuple[list[list[float]] | None, str]:
    """Boxes of `value` on a slice, one per instance (inst: instance id per pixel, 0 = none). The 2D components of the
    value are grouped by the instance most of their pixels belong to (a component without instance pixels is its own
    instance); an instance is boxed around its largest component when that component holds >= 1 - max_outside of the
    instance's pixels and >= min_area px. Returns (boxes largest first, 'ok'), ([], 'absent') or (None, reason) when
    some instance cannot be boxed."""
    comp, k = ndimage.label(lm == value, structure=EIGHT)
    if not k:
        return [], "absent"
    sizes = np.bincount(comp.ravel())
    groups: dict[int, list[tuple[int, tuple[slice, slice]]]] = {}
    for i, sl in enumerate(ndimage.find_objects(comp), start=1):
        if sl is None:
            continue
        ids = inst[sl][comp[sl] == i]
        ids = ids[ids > 0]
        key = int(np.bincount(ids).argmax()) if ids.size else -i
        groups.setdefault(key, []).append((int(sizes[i]), sl))
    boxes = []
    for parts in groups.values():
        parts.sort(key=lambda t: -t[0])
        size, (ys, xs) = parts[0]
        if size < (1.0 - max_outside) * sum(p[0] for p in parts):
            return None, "split_instance"
        if size < min_area:
            return None, "small_instance"
        boxes.append([float(xs.start), float(ys.start), float(xs.stop - xs.start), float(ys.stop - ys.start)])
    boxes.sort(key=lambda b: (-(b[2] * b[3]), b[1], b[0]))
    return boxes, "ok"


# ---- rendering -----------------------------------------------------------------------------------------------------
def _square_shape(shape: tuple[int, int], row_sp: float, col_sp: float) -> tuple[int, int]:
    t = min(row_sp, col_sp)
    return max(1, round(shape[0] * row_sp / t)), max(1, round(shape[1] * col_sp / t))


def _resize(arr: np.ndarray, shape: tuple[int, int], nearest: bool) -> np.ndarray:
    if arr.shape == shape:
        return arr
    if nearest:
        return np.asarray(Image.fromarray(arr.astype(np.int32)).resize(shape[::-1], Image.NEAREST)).astype(np.int32)
    return np.asarray(Image.fromarray(arr).resize(shape[::-1], Image.BILINEAR))


def _write_png(arr: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.{os.getpid()}.tmp.png")
    Image.fromarray(arr).save(tmp)
    os.replace(tmp, path)


def window_for(seed_key: str, case: str, z: int, windows: list[list[float]]) -> tuple[float, float]:
    c, w = random.Random(f"{seed_key}::{case}::{z}").choice(windows)
    return float(c), float(w)


def slice_png(out_dir: Path, case: str, z: int, window: tuple[float, float]) -> Path:
    return out_dir / case / f"{case}_axi{z:04d}_c{window[0]:g}_w{window[1]:g}.png"


# ---- per-case worker -----------------------------------------------------------------------------------------------
def _clean_slice(lab: np.ndarray, z: int, shape: tuple[int, int], p: dict) -> tuple[np.ndarray, int]:
    lm = _resize(np.ascontiguousarray(lab[z]).astype(np.int32), shape, nearest=True)
    return absorb_specks(lm, p["values"], p["speck_area"])


def _process_case(job: dict) -> tuple[list[dict], dict]:
    """Choose, clean and render the axial slices of one case (runs in a worker process)."""
    import nibabel as nib
    p, stats = job["params"], Counter()
    seg = nib.load(job["label"])
    img = nib.load(job["image"])                                    # header only until the data is needed
    codes = tuple(nib.aff2axcodes(seg.affine))
    if codes != DISPLAY_CODES or tuple(nib.aff2axcodes(img.affine)) != DISPLAY_CODES:
        stats[f"skip:orientation_{''.join(codes)}"] += 1
        return [], dict(stats)
    if img.shape != seg.shape or len(seg.shape) != 3 or not np.allclose(img.affine, seg.affine, atol=1e-4):
        stats["skip:image_label_mismatch"] += 1
        return [], dict(stats)
    lab = np.asanyarray(seg.dataobj)
    if lab.dtype != np.uint8:
        lab = lab.astype(np.int16)
    present = {int(v) for v in np.unique(lab)}
    if present - {0} - set(p["values"]):
        stats["skip:unlisted_mask_values"] += 1
        return [], dict(stats)
    zooms = [float(x) for x in seg.header.get_zooms()[:3]]
    shape = _square_shape(lab.shape[1:], zooms[1], zooms[2])
    px_mm2 = zooms[1] * zooms[2]                                    # area of an original in-plane pixel
    vox_mm3 = px_mm2 * zooms[0]
    gap = p["min_gap_mm"] / zooms[0]
    zs, ys, xs = (np.flatnonzero(lab.any(axis=ax)) for ax in ((1, 2), (0, 2), (0, 1)))
    if not zs.size:
        stats["skip:no_labelled_voxels"] += 1
        return [], dict(stats)
    box = (slice(max(0, zs[0] - 1), zs[-1] + 2), slice(max(0, ys[0] - 1), ys[-1] + 2),
           slice(max(0, xs[0] - 1), xs[-1] + 2))
    crop, absorbed3d = absorb_small_3d(lab[box], {v: math.ceil(p["instance_min_mm3"][v] / vox_mm3) for v in p["values"]})
    for v, k in absorbed3d.items():
        stats[f"components_absorbed_3d:{p['names'][v]}"] += k
    if absorbed3d:                                                  # the cleaned volume is used from here on
        lab = lab.copy()
        lab[box] = crop
    area = {v: np.zeros(lab.shape[0], np.int64) for v in p["values"]}
    for v in p["values"]:
        area[v][box[0]] = (crop == v).sum(axis=(1, 2))
        if area[v].any():
            stats[f"cases_with:{p['names'][v]}"] += 1
    out_dir, case = Path(job["out_dir"]), job["case"]
    picks: list[tuple[int, dict]] = []                             # (z, record fields)
    if p["mode"] == "segmentation":
        kid, n_kid = kidney_instances(crop > 0, zooms, math.ceil(p["kidney_main_mm3"] / vox_mm3))
        stats[f"kidneys_per_case:{n_kid}"] += 1
        inst = {KIDNEY: kid, TUMOR: ndimage.label(crop == TUMOR, structure=CUBE)[0],
                CYST: ndimage.label(crop == CYST, structure=CUBE)[0]}
        plan = [(p["by_name"][n], p["class_min_mm2"][n] / px_mm2, p["slices_per_class"][n]) for n in p["class_priority"]]
        chosen = select_slices({v: area[v] for v in p["values"]}, plan, gap)
        for z in chosen:
            lm, absorbed = _clean_slice(lab, z, shape, p)
            stats["specks_absorbed"] += absorbed
            boxes, box_labels, present2d = [], [], []
            for v in p["values"]:
                if not (lm == v).any():
                    if area[v][z]:
                        stats[f"label_dropped_as_speck:{p['names'][v]}"] += 1
                    continue
                present2d.append(v)
                full = np.zeros(lab.shape[1:], np.int32)
                full[box[1], box[2]] = inst[v][z - box[0].start] if box[0].start <= z < box[0].stop else 0
                b, why = instance_boxes(lm, v, _resize(full, shape, nearest=True), p["box_min_area"], p["max_outside"])
                if b is None:
                    stats[f"slices_without_box:{p['names'][v]}:{why}"] += 1
                    continue
                boxes += b
                box_labels += [p["names"][v]] * len(b)
            if not present2d:
                stats["skip:empty_slice"] += 1
                continue
            names = sorted(p["names"][v] for v in present2d)
            picks.append((z, {"lm": lm, "mask_values": {str(v): p["names"][v] for v in present2d},
                              "mask_labels": names, "labels": names, "boxes": boxes, "box_labels": box_labels}))
    else:
        n_inst, _ = instance_count(crop == TUMOR)                  # after the 3D cleanup: components >= instance_min
        stats[f"tumor_components:{min(n_inst, 5)}{'+' if n_inst >= 5 else ''}"] += 1
        if n_inst != 1:
            stats["skip:not_single_tumor"] += 1
            return [], dict(stats)
        a = area[TUMOR]
        thr = max(p["tumor_min_mm2"] / px_mm2, p["largest_frac"] * float(a.max()))
        boxable = np.zeros(a.shape, bool)
        found: dict[int, list[float]] = {}
        for z in np.flatnonzero(a >= thr):
            lm, _ = _clean_slice(lab, int(z), shape, p)
            b, why = instance_boxes(lm, TUMOR, (lm == TUMOR).astype(np.int32), p["box_min_area"], p["max_outside"])
            if b and len(b) == 1:
                boxable[z] = True
                found[int(z)] = b[0]
            else:
                stats[f"candidate_slices_without_box:{why}"] += 1
        for z in histology_slices(a, boxable, p["max_slices"], p["largest_frac"], p["tumor_min_mm2"] / px_mm2, gap):
            label = job["subtype"]
            picks.append((z, {"labels": [label], "boxes": [found[z]], "box_labels": [label],
                              "tumor_area_px": int(a[z])}))
        if not picks:
            stats["skip:no_boxable_tumor_slice"] += 1
    vol = None
    out = []
    for z, f in picks:
        win = window_for(p["seed_key"], case, z, p["windows"])
        ipath = slice_png(out_dir, case, z, win)
        if not ipath.exists():
            if vol is None:
                vol = np.asanyarray(img.dataobj)
            hu = np.asarray(vol[z], dtype=np.float32)
            img8 = (np.clip((hu - (win[0] - win[1] / 2)) / win[1], 0, 1) * 255).round().astype(np.uint8)
            _write_png(np.ascontiguousarray(_resize(img8, shape, nearest=False)), ipath)
            stats["slice_pngs_written"] += 1
        rec = {"image": str(ipath), "z": int(z), "ct_window": list(win), "size": [shape[1], shape[0]],
               "slice_mm": zooms[0]}
        lm = f.pop("lm", None)
        if lm is not None:
            mpath = Path(job["mask_dir"]) / case / f"{case}_axi{z:04d}.png"
            _write_png(lm.astype(np.uint8), mpath)
            rec["mask"] = str(mpath)
        rec.update(f)
        out.append(rec)
    return out, dict(stats)


def _run(jobs: list[dict], workers: int):
    """(job, _process_case(job)) in job order; at most 2 x workers cases in flight, the rest cancelled on early exit."""
    if workers <= 1:
        for job in jobs:
            yield job, _process_case(job)
        return
    ex = ProcessPoolExecutor(max_workers=workers)
    try:
        it = iter(jobs)
        pending = deque((job, ex.submit(_process_case, job)) for job in itertools.islice(it, 2 * workers))
        while pending:
            job, fut = pending.popleft()
            res = fut.result()
            nxt = next(it, None)
            if nxt is not None:
                pending.append((nxt, ex.submit(_process_case, nxt)))
            yield job, res
    finally:
        ex.shutdown(wait=True, cancel_futures=True)


# ---- entry point ---------------------------------------------------------------------------------------------------
def _holdout(ctx: Context, group: str) -> str:
    ns = ctx.args.get("holdout_namespace")
    return Context({"id": ns}, ctx.raw, ctx.work, ctx.args).assign(group) if ns else ctx.assign(group)


def _params(ctx: Context, mode: str) -> dict:
    a = ctx.args
    values = ctx.mask_value_map()
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    if mode == "segmentation" and set(values.values()) != natives:
        raise AdapterError(f"kits23: mask_values {sorted(values.values())} differ from the entry's natives {sorted(natives)}")
    if sorted(values) != [KIDNEY, TUMOR, CYST]:
        raise AdapterError(f"kits23: mask_values must map 1, 2, 3 (kidney, tumor, cyst), got {values}")
    by_name = {n: v for v, n in values.items()}
    p = {"mode": mode, "values": sorted(values), "names": values, "by_name": by_name,
         "windows": [[float(c), float(w)] for c, w in a.get("ct_windows") or [[40, 400], [50, 350]]],
         "speck_area": int(a.get("speck_area", 16)), "box_min_area": int(a.get("box_min_area", 50)),
         "max_outside": float(a.get("max_outside_frac", 0.1)), "min_gap_mm": float(a.get("min_gap_mm", 5.0)),
         "seed_key": (ctx.entry.get("source") or {}).get("download_group") or ctx.entry["id"]}
    imm = a.get("instance_min_mm3") or {"kidney": 50, "tumor": 50, "cyst": 20}
    if set(imm) != set(by_name):
        raise AdapterError(f"kits23: adapter_args.instance_min_mm3 must name exactly {sorted(by_name)}, got {sorted(imm)}")
    p["instance_min_mm3"] = {by_name[n]: float(v) for n, v in imm.items()}
    p["kidney_main_mm3"] = float(a.get("kidney_main_mm3", 10000.0))
    if mode == "segmentation":
        p["class_priority"] = list(a.get("class_priority") or ["cyst", "tumor", "kidney"])
        p["slices_per_class"] = {n: int(k) for n, k in
                                 (a.get("slices_per_class") or {"kidney": 6, "tumor": 6, "cyst": 3}).items()}
        p["class_min_mm2"] = {n: float(k) for n, k in
                              (a.get("class_min_mm2") or {"kidney": 200, "tumor": 50, "cyst": 30}).items()}
        for key in ("class_priority", "slices_per_class", "class_min_mm2"):
            names = set(p[key])
            if names != set(by_name):
                raise AdapterError(f"kits23: adapter_args.{key} must name exactly {sorted(by_name)}, got {sorted(names)}")
    else:
        p.update(max_slices=int(a.get("max_slices", 5)), largest_frac=float(a.get("largest_frac", 0.5)),
                 tumor_min_mm2=float(a.get("tumor_min_mm2", 50.0)))
        if (a.get("single_tumor_filter") or "components") != "components":
            raise AdapterError("kits23: single_tumor_filter supports only 'components' (3D components of label 2)")
    return p


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    mode = a.get("mode")
    if mode not in MODES:
        raise AdapterError(f"kits23: adapter_args.mode must be one of {MODES}, not {mode!r}")
    assert_not_quarantined(ctx.raw)
    train = training_numbers(a)
    root = ctx.raw / a.get("root", "_hf/neheller__KiTS-Challenge-Imaging")
    img_dir, lab_dir = root / a.get("images", "images"), root / a.get("labels", "segmentations")
    for d in (img_dir, lab_dir):
        assert_not_quarantined(d)
    params = _params(ctx, mode)
    cases = []
    for f in sorted(img_dir.glob("case_*.nii.gz")):
        case, split = case_split(f.name, train)
        if case is None:
            ctx.stats["skip:unparsed_name"] += 1
            continue
        if not ctx.usable(split):                              # decided from the case number, before any read
            continue
        lab = lab_dir / f.name
        if not lab.exists():
            ctx.stats["skip:no_label_volume"] += 1
            continue
        cases.append((case, f, lab, split))
    subtype: dict[str, str] = {}
    if mode == "histology":
        js = ctx.raw / a.get("labels_json", "_downloads/kits23.json")
        assert_not_quarantined(js)
        field, key = a.get("label_field", "tumor_histologic_subtype"), a.get("case_key", "case_id")
        usable = {c for c, *_ in cases}
        recs = {}
        for r in json.loads(js.read_text()):
            if r.get(key) in usable:                             # records of other case numbers are never looked at
                recs[r[key]] = r
        natives = {lab["native"] for lab in ctx.entry["labels"]}
        exclude = {str(x) for x in a.get("exclude_values") or [] if x is not None}
        kept = []
        for c in cases:
            r = recs.get(c[0])
            if r is None:
                ctx.stats["skip:no_clinical_record"] += 1
                continue
            label, why = histology_label(r.get(field), natives, exclude)
            if label is None:
                ctx.stats[why if why.startswith("unknown_label") else f"skip:subtype_{why}"] += 1
                continue
            subtype[c[0]] = label
            kept.append(c)
        cases = kept
    out_dir = ctx.raw / "_derived" / "slices"
    mask_dir = ctx.raw / "_derived" / "masks" / ctx.entry["id"]
    jobs = [{"case": c, "image": str(img), "label": str(lab), "split": split, "subtype": subtype.get(c),
             "params": params, "out_dir": str(out_dir), "mask_dir": str(mask_dir)} for c, img, lab, split in cases]
    workers = max(1, min(MAX_WORKERS, int(a.get("workers", 8))))
    for job, (slices, st) in _run(jobs, workers):
        ctx.stats.update(st)
        ctx.stats[f"cases:{job['split']}"] += 1
        if not slices:
            ctx.stats["cases_without_records"] += 1
            continue
        ctx.stats["cases_with_records"] += 1
        case = job["case"]
        rel = Path(job["image"]).relative_to(ctx.raw).as_posix()
        side = _holdout(ctx, case)
        for s in slices:
            z = s.pop("z")
            image = Path(s.pop("image"))
            rec = ctx.record(image, f"{rel}#axial{z}", job["split"], group_override=case, count=None, **s)
            rec["split"] = side
            yield rec
