"""HNTS-MRG 2024 adapter (registry entry hntsmrg2024_gtv; download_group hntsmrg2024).

Layout (read on disk 2026-10-19, all 300 scans) under <raw> = /home/prachh/work/mmbu/raw/hntsmrg2024
(adapter_args.root): the Zenodo record 11199559 archive HNTSMRG24_train.zip (md5 verified by the downloader), extracted
without its 300 '*_registered.nii.gz' members (fetch_config.yaml hntsmrg2024.extract.exclude: the pre-RT scan and mask
warped into mid-RT space, unused), then deleted:
  HNTSMRG24_train/<ID>/preRT/<ID>_preRT_T2.nii.gz + <ID>_preRT_mask.nii.gz
  HNTSMRG24_train/<ID>/midRT/<ID>_midRT_T2.nii.gz + <ID>_midRT_mask.nii.gz    150 patient folders (IDs 2-201, exactly
      adapter_args.train_ids), 600 files and nothing else
  T2 volumes are float32 (minimum 0, maximum 162-9,887: no common scale), masks uint8 with values 0 (background),
  1 (GTVp), 2 (GTVn) (README): {0, 1, 2} in 212 scans, {0, 2} in 47, {0, 1} in 37 and {0} in 4 (the empty mid-RT masks
  of patients 21, 25, 29, 42). Image and mask of a scan share shape and affine. Every volume has axis codes L, P, S
  (axis 0 toward the patient's left, axis 1 posterior, axis 2 superior), no obliquity and square in-plane pixels.
  Twelve acquisition grids: 0.4-0.985 mm pixels, 1.0-2.5 mm slices, 57-168 slices. 238 scans have a 240-256 mm field
  of view (512 x 512 at 0.5 mm with 2 mm slices: 220; 640 x 640 at 0.4 mm: 10), 62 a wider one of 280-520 mm (the
  MR-Linac grid 528 x 528 at 0.985 mm: 50; 640 x 640 at 0.8125 mm, 768 x 768 at 0.677 mm, 560 x 560 at 0.5 mm,
  480 x 480 at 0.833 or 0.673 mm), where 48-89% of the voxels are exactly 0 outside the reconstructed region.
  _downloads/: the record's README.md and LICENSE.txt (md5 as registered).

Splits: the official split is decided from the path alone, before any file of the scan is opened: a T2 volume
'HNTSMRG24_train/<ID>/<tp>/<ID>_<tp>_T2.nii.gz' is 'train' when <ID> is in adapter_args.train_ids (the 150 patient
folders of the archive's central directory) and 'test' for any other number; any other path (masks, registered
volumes, other layouts, folder and file names that disagree) is 'unknown'. Both are refused by ctx.usable() and never
opened. The 52 held-out challenge cases were never released (registry split.official.test).
Groups and holdout: one group per patient (adapter_args.group_from must yield the patient number; the adapter refuses
anything else), so the pre-RT and mid-RT scans of a patient always fall on the same side of core's group-hash holdout
(keyed by the download group, or by holdout_namespace when set).

Labels: mask voxel value -> adapter_args.mask_values (the registry natives verbatim). A scan whose mask holds other
values, or non-integral ones, is skipped (stats). Natives are never merged or split.
Volume cleanup: each 26-connected 3D component of a label smaller than instance_min_mm3, except the label's largest,
takes the most common value of its 26-neighbour ring (background when the ring is mostly background): the 18 GTVn
specks of 0.5-5 mm3 on disk; the smallest other non-largest components are 29.5 mm3 (GTVp) and 39.4 mm3 (GTVn).
Instances: GTVp is one instance per scan (README: at most one primary tumor per patient); GTVn instances are the
26-connected 3D components of value 2. Nodes that touch in 3D therefore form one instance (README: 'in the case of
multiple lymph nodes, they are concatenated into one single label'), so box counts never exceed the true count.
Slices: per class in adapter_args.class_priority order, the candidates are the axial slices with >= class_min_mm2 of
it, and slices_per_class of them are taken at the centres of equal parts of the candidate list; a pick is skipped when
an already chosen slice closer than min_gap_mm shows the class. A scan with an empty mask yields nothing.
Display: volume and mask are reoriented to RAS (nibabel io_orientation) and each axial slice is shown in radiological
convention (anterior up, patient right on the viewer's left), resampled to square pixels when needed (image bilinear,
labels nearest). Window: one per volume, the percentiles lo ~ U(mri_percentiles.lo) and hi ~ U(mri_percentiles.hi)
of the voxels above the volume minimum (every window_stride-th voxel), drawn with a generator seeded by download group,
patient and timepoint, so every run renders a slice identically.
Crop and upscale: a scan whose field of view is wider than crop_fov_mm (the 62 scans of 280-520 mm) is cropped, the
same way on every slice, to a crop_fov_mm square centred on the bounding box of the neck: the largest 8-connected
region where the body (voxels above lo + body_frac x (hi - lo)) is present in at least half of the slices. The window
is moved (or widened) only when it would cut a labelled voxel of the scan, which never happens on these data (all 61
cropped scans with labels: crop:ok). Then the slice is enlarged by the integer factor that brings its longer side to
display_min_side without passing display_max_side (image bicubic, label map by pixel repetition, boxes scaled): the
260-380 px crops of the 0.67-0.985 mm scans are doubled to 520-760 px, so every scan shows a 240-256 mm field of view
at 512-760 px. The 240-256 mm scans are neither cropped nor enlarged.
Slice cleanup (before enlarging; thresholds in mm2 converted with the pixel size): each 8-connected component of a
label smaller than speck_mm2, and each enclosed 4-connected background hole smaller than speck_mm2, takes the most
common value of its one-pixel ring.
Boxes (one per instance): on a slice, the 2D components of a label are grouped by the instance most of their pixels
belong to; an instance gets one box, around its largest 2D component, when that component holds at least
1 - max_outside_frac of the instance's pixels on the slice and covers >= box_min_mm2. When some instance of a label
fails (a primary tumor or a node conglomerate cut into separate pieces on the slice, a cross-section under
box_min_mm2), the slice gets no box for that label, so a label's boxes always cover every instance of it (detection
targets are complete); the label stays mask-grounded. count is None (no counting task).
Files: slice PNGs <raw>/_derived/slices/<ID>/<ID>_<tp>_axi<z>.png and label maps
<raw>/_derived/masks/<entry id>/<ID>/<ID>_<tp>_axi<z>.png (z = axial index in the RAS-reoriented volume, i.e. counted
from the inferior end), rewritten by atomic rename on every run. Records carry timepoint, window, pixel_mm and crop
([x, y, w, h] in the squared slice before enlarging). Scans are processed by a process pool (adapter_args.workers,
capped at 6: the node is shared) and yielded in patient, then timepoint order.
"""
from __future__ import annotations

import glob
import itertools
import math
import multiprocessing
import os
import random
import re
import threading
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

MAX_WORKERS = 6                                   # shared node: at most 6 worker processes per adapter run
TIMEPOINTS = ("preRT", "midRT")
GTVP, GTVN = 1, 2                                 # README: background = 0, GTVp = 1, GTVn = 2
SCAN = re.compile(r"^HNTSMRG24_train/([1-9]\d*)/(preRT|midRT)/([1-9]\d*)_(preRT|midRT)_T2\.nii\.gz$")
CUBE = np.ones((3, 3, 3), bool)
FOUR = ndimage.generate_binary_structure(2, 1)


# ---- splits --------------------------------------------------------------------------------------------------------
def train_id_set(args: dict) -> frozenset[int]:
    """adapter_args.train_ids (the patient folders of the released training archive) as a set; refuses duplicates and a
    count that differs from adapter_args.expected_patients."""
    ids = args.get("train_ids")
    if not ids:
        raise AdapterError("hntsmrg2024: adapter_args.train_ids is required (the released training patients)")
    out = frozenset(int(i) for i in ids)
    if len(out) != len(ids) or min(out) < 1:
        raise AdapterError("hntsmrg2024: adapter_args.train_ids must be distinct positive patient numbers")
    want = args.get("expected_patients")
    if want is not None and len(out) != int(want):
        raise AdapterError(f"hntsmrg2024: {len(out)} train_ids, expected_patients says {want}")
    return out


def scan_split(rel: str, train: frozenset[int]) -> tuple[str | None, str | None, str]:
    """(patient, timepoint, official split) of an original T2 volume, from its relative path alone:
    'HNTSMRG24_train/<ID>/<tp>/<ID>_<tp>_T2.nii.gz' is 'train' when <ID> is a released training patient and 'test' for
    any other number; any other path (masks, registered volumes, other layouts, folder and file names that disagree)
    is (None, None, 'unknown')."""
    m = SCAN.match(rel)
    if not m or m.group(1) != m.group(3) or m.group(2) != m.group(4):
        return None, None, "unknown"
    return m.group(1), m.group(2), ("train" if int(m.group(1)) in train else "test")


# ---- volume handling -----------------------------------------------------------------------------------------------
def canonical_zooms(zooms, ornt) -> list[float]:
    """Voxel sizes in the order of the RAS-reoriented array (ornt from nibabel io_orientation)."""
    out = [0.0, 0.0, 0.0]
    for src, (dst, _) in enumerate(ornt):
        out[int(dst)] = float(zooms[src])
    return out


def label_volume(arr: np.ndarray, values: list[int]) -> tuple[np.ndarray | None, str]:
    """Mask array -> uint8 label volume, or (None, reason) when it holds non-integral values or values other than 0 and
    `values`."""
    a = np.asarray(arr)
    if not np.issubdtype(a.dtype, np.integer):
        if not np.all(np.isfinite(a)) or not np.array_equal(a, np.round(a)):
            return None, "non_integral_mask"
    present = {int(v) for v in np.unique(a)}
    if present - {0} - set(values):
        return None, "unlisted_mask_values"
    return a.astype(np.uint8), "ok"


def display(slice2d: np.ndarray) -> np.ndarray:
    """Axial slice of a RAS array (rows = x toward the patient's right, columns = y toward anterior) -> radiological
    display: anterior up, patient right on the viewer's left."""
    return slice2d.T[::-1, ::-1]


def square_shape(shape: tuple[int, int], row_sp: float, col_sp: float) -> tuple[int, int]:
    t = min(row_sp, col_sp)
    return max(1, round(shape[0] * row_sp / t)), max(1, round(shape[1] * col_sp / t))


def resize(arr: np.ndarray, shape: tuple[int, int], nearest: bool) -> np.ndarray:
    if arr.shape == shape:
        return arr
    if nearest:
        return np.asarray(Image.fromarray(arr.astype(np.int32)).resize(shape[::-1], Image.NEAREST)).astype(np.int32)
    return np.asarray(Image.fromarray(arr).resize(shape[::-1], Image.BILINEAR))


def volume_window(data: np.ndarray, rng: random.Random, lo_pct, hi_pct, stride: int = 1) -> tuple[float, float]:
    """One intensity window per volume: percentiles of the voxels above the volume minimum (every stride-th row and
    column of every slice), lo at a percentile drawn from lo_pct and hi from hi_pct."""
    k = max(1, int(stride))
    flat = np.asarray(data[::k, ::k, :] if data.ndim == 3 else data, np.float32).ravel()
    nz = flat[flat > flat.min()] if (flat > flat.min()).any() else flat
    lo = float(np.percentile(nz, rng.uniform(*lo_pct)))
    hi = float(np.percentile(nz, rng.uniform(*hi_pct)))
    return lo, (hi if hi > lo else lo + 1.0)


def to_uint8(img2d: np.ndarray, lo: float, hi: float) -> np.ndarray:
    x = np.asarray(img2d, np.float32)
    return (np.clip((x - lo) / (hi - lo), 0, 1) * 255).round().astype(np.uint8)


def _span(center: float, side: int, n: int, need: tuple[int, int] | None) -> tuple[int, int, str]:
    """[start, stop) of length min(side, n) along an axis of n pixels, centred on `center` and kept inside the image;
    moved to cover the pixel range need = (first, last) when given, or, when that range is longer than the window,
    widened to it plus a margin of side // 10 on each side (within the image)."""
    s = min(side, n)
    start = int(min(max(round(center - s / 2), 0), n - s))
    why = "ok"
    if need is not None and (need[0] < start or need[1] >= start + s):
        length = need[1] - need[0] + 1
        if length <= s:
            start = int(min(max(start, need[1] + 1 - s), need[0]))
            why = "shifted_for_labels"
        else:
            s = min(n, length + 2 * max(1, side // 10))
            start = int(min(max(round((need[0] + need[1] + 1) / 2 - s / 2), 0), n - s))
            why = "widened_for_labels"
    return start, start + s, why


def crop_box(core: np.ndarray, labels: np.ndarray, side: int) -> tuple[tuple[slice, slice], str]:
    """A side x side px crop (display frame) centred on the bounding box of the largest 8-connected component of `core`
    (the neck: body in at least half of the slices; the image centre when there is none), kept inside the image, and
    moved or widened so that every labelled pixel (`labels`, any slice) stays inside. Returns (slices, reason)."""
    h, w = core.shape
    comp, k = ndimage.label(core, structure=EIGHT)
    if k:
        big = int(np.argmax(np.bincount(comp.ravel())[1:])) + 1
        ys, xs = np.nonzero(comp == big)
        cy, cx = (ys.min() + ys.max() + 1) / 2, (xs.min() + xs.max() + 1) / 2
        why = "ok"
    else:
        cy, cx, why = h / 2, w / 2, "no_body"
    ly, lx = np.nonzero(labels)
    need_y = (int(ly.min()), int(ly.max())) if ly.size else None
    need_x = (int(lx.min()), int(lx.max())) if lx.size else None
    r0, r1, wy = _span(cy, side, h, need_y)
    c0, c1, wx = _span(cx, side, w, need_x)
    for got in (wy, wx):
        if got != "ok":
            why = got
    return (slice(r0, r1), slice(c0, c1)), why


def upscale_factor(h: int, w: int, min_side: int, max_side: int) -> int:
    """Integer factor that brings the longer side to at least min_side without passing max_side (1 when off)."""
    if not min_side:
        return 1
    f = max(1, math.ceil(min_side / max(h, w)))
    while f > 1 and max(h, w) * f > max_side:
        f -= 1
    return f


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
    """Axial slices of one scan. areas: mask value -> labelled voxels per slice; plan: [(mask value, min voxels, n)] in
    priority order. Per class, n targets are spread evenly (even_picks) over the slices with >= min voxels of it; a
    target is skipped when an already chosen slice closer than `gap` slices shows the class with >= min voxels."""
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


# ---- cleanup and boxes ---------------------------------------------------------------------------------------------
def absorb_small_3d(vol: np.ndarray, min_voxels: dict[int, int]) -> tuple[np.ndarray, Counter]:
    """Each 26-connected 3D component of a value smaller than min_voxels[value], except the value's largest component
    (a small residual tumor is never erased), takes the most common value of its 26-neighbour ring (background when
    the ring is mostly background). Returns (volume, components absorbed per value); the input is not modified."""
    out, n = vol, Counter()
    for v, k in min_voxels.items():
        if k <= 1:
            continue
        comp, num = ndimage.label(out == v, structure=CUBE)
        if num < 2:
            continue
        sizes = np.bincount(comp.ravel())
        largest = int(np.argmax(sizes[1:])) + 1
        small = [i for i in range(1, num + 1) if sizes[i] < k and i != largest]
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


def absorb_specks(lm: np.ndarray, values: list[int], speck_area: int, fill_holes: bool = True,
                  passes: int = 4) -> tuple[np.ndarray, int]:
    """Each 8-connected component of a value in `values` smaller than speck_area px, and (fill_holes) each 4-connected
    background component smaller than speck_area px that does not touch the border, takes the most common value of its
    one-pixel ring (background when the ring is mostly background). Repeats while something changes (<= passes).
    Returns (label map, components absorbed); the input is not modified."""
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


# ---- per-scan worker -----------------------------------------------------------------------------------------------
def _write_png(arr: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.{os.getpid()}.tmp.png")
    Image.fromarray(arr).save(tmp)
    os.replace(tmp, path)


def _process_scan(job: dict) -> tuple[list[dict], dict]:
    """Choose, clean, box and render the axial slices of one scan (runs in a worker process)."""
    import nibabel as nib
    p, stats = job["params"], Counter()
    img, seg = nib.load(job["image"]), nib.load(job["mask"])
    if len(img.shape) != 3 or img.shape != seg.shape:
        stats["skip:image_mask_shape_mismatch"] += 1
        return [], dict(stats)
    if not np.allclose(img.affine, seg.affine, atol=p["affine_atol"]):
        stats["skip:image_mask_affine_mismatch"] += 1
        return [], dict(stats)
    ornt = nib.orientations.io_orientation(img.affine)
    stats[f"orientation:{''.join(nib.aff2axcodes(img.affine))}"] += 1
    lab, why = label_volume(np.asanyarray(seg.dataobj), p["values"])
    if lab is None:
        stats[f"skip:{why}"] += 1
        return [], dict(stats)
    lab = np.ascontiguousarray(nib.orientations.apply_orientation(lab, ornt))
    if not lab.any():
        stats["skip:empty_mask"] += 1
        return [], dict(stats)
    zooms = canonical_zooms(img.header.get_zooms()[:3], ornt)
    vox_mm3 = zooms[0] * zooms[1] * zooms[2]
    px_mm2 = zooms[0] * zooms[1]                                    # area of an original in-plane voxel
    box = tuple(slice(max(0, int(ix[0]) - 1), int(ix[-1]) + 2)     # labelled bounding box + 1 voxel
                for ix in (np.flatnonzero(lab.any(axis=ax)) for ax in ((1, 2), (0, 2), (0, 1))))
    sub, absorbed = absorb_small_3d(lab[box], {v: math.ceil(p["instance_min_mm3"][v] / vox_mm3) for v in p["values"]})
    for v, k in absorbed.items():
        stats[f"components_absorbed_3d:{p['names'][v]}"] += k
    if absorbed:                                                    # the cleaned volume is used from here on
        lab = lab.copy()
        lab[box] = sub
    nodes, n_nodes = ndimage.label(sub == GTVN, structure=CUBE)   # GTVn instances: 26-connected 3D components
    inst_box = {GTVP: (sub == GTVP).astype(np.int32), GTVN: nodes}   # one GTVp per patient (README); box-local
    stats[f"gtvn_components:{min(n_nodes, 5)}{'+' if n_nodes >= 5 else ''}"] += 1
    area = {v: np.zeros(lab.shape[2], np.int64) for v in p["values"]}
    for v in p["values"]:
        area[v][box[2]] = (sub == v).sum(axis=(0, 1))

    def inst_slice(v: int, z: int) -> np.ndarray:
        full = np.zeros(lab.shape[:2], np.int32)
        if box[2].start <= z < box[2].stop:
            full[box[0], box[1]] = inst_box[v][:, :, z - box[2].start]
        return full
    for v in p["values"]:
        if area[v].any():
            stats[f"scans_with:{p['names'][v]}"] += 1
    plan = [(p["by_name"][n], p["class_min_mm2"][n] / px_mm2, p["slices_per_class"][n]) for n in p["class_priority"]]
    chosen = select_slices(area, plan, p["min_gap_mm"] / zooms[2])
    if not chosen:
        stats["skip:no_slice_reaches_class_min"] += 1
        return [], dict(stats)
    row_sp, col_sp = zooms[1], zooms[0]                             # display rows run along y, columns along x
    shape = square_shape((lab.shape[1], lab.shape[0]), row_sp, col_sp)
    t = min(row_sp, col_sp)                                         # mm per pixel after squaring
    speck_px = math.ceil(p["speck_mm2"] / (t * t))
    box_px = math.ceil(p["box_min_mm2"] / (t * t))
    data = np.asanyarray(img.dataobj)
    data = np.asarray(nib.orientations.apply_orientation(data, ornt), np.float32)
    rng = random.Random(f"{p['seed_key']}::{job['patient']}::{job['timepoint']}")
    lo, hi = volume_window(data, rng, p["lo_pct"], p["hi_pct"], p["window_stride"])
    crop = (slice(0, shape[0]), slice(0, shape[1]))
    side = round(p["crop_fov_mm"] / t) if p["crop_fov_mm"] else 0
    if side and max(shape) > side:                                  # field of view wider than crop_fov_mm
        body = (data > lo + p["body_frac"] * (hi - lo)).mean(axis=2) >= 0.5      # body in >= half of the slices
        core = resize(np.ascontiguousarray(display(body)).astype(np.int32), shape, nearest=True) > 0
        labs = resize(np.ascontiguousarray(display(lab.any(axis=2))).astype(np.int32), shape, nearest=True) > 0
        crop, why = crop_box(core, labs, side)
        stats[f"crop:{why}"] += 1
    ch, cw = crop[0].stop - crop[0].start, crop[1].stop - crop[1].start
    f = upscale_factor(ch, cw, p["display_min_side"], p["display_max_side"])
    stats[f"pixel_mm:{t:.2f}x{f}"] += 1
    out = []
    for z in chosen:
        lm = resize(np.ascontiguousarray(display(lab[:, :, z])).astype(np.int32), shape, nearest=True)[crop]
        lm, n = absorb_specks(lm, p["values"], speck_px)
        stats["specks_absorbed"] += n
        boxes, box_labels, present = [], [], []
        for v in p["values"]:
            if not (lm == v).any():
                if area[v][z]:
                    stats[f"label_dropped_as_speck:{p['names'][v]}"] += 1
                continue
            present.append(v)
            iv = resize(np.ascontiguousarray(display(inst_slice(v, z))), shape, nearest=True)[crop]
            b, why = instance_boxes(lm, v, iv, box_px, p["max_outside"])
            if b is None:
                stats[f"slices_without_box:{p['names'][v]}:{why}"] += 1
                continue
            boxes += [[c * f for c in bb] for bb in b]
            box_labels += [p["names"][v]] * len(b)
        if not present:
            stats["skip:empty_slice"] += 1
            continue
        img8 = resize(to_uint8(np.ascontiguousarray(display(data[:, :, z])), lo, hi), shape, nearest=False)[crop]
        if f > 1:                                                   # image bicubic, label map nearest (pixel copies)
            img8 = np.asarray(Image.fromarray(np.ascontiguousarray(img8)).resize((cw * f, ch * f), Image.BICUBIC))
            lm = np.repeat(np.repeat(lm, f, axis=0), f, axis=1)
        name = f"{job['patient']}_{job['timepoint']}_axi{z:04d}.png"
        ipath = Path(job["out_dir"]) / job["patient"] / name
        mpath = Path(job["mask_dir"]) / job["patient"] / name
        _write_png(np.ascontiguousarray(img8), ipath)
        _write_png(np.ascontiguousarray(lm).astype(np.uint8), mpath)
        names = sorted(p["names"][v] for v in present)
        out.append({"image": str(ipath), "mask": str(mpath), "z": int(z), "size": [cw * f, ch * f],
                    "mask_values": {str(v): p["names"][v] for v in present}, "mask_labels": names, "labels": names,
                    "boxes": boxes, "box_labels": box_labels, "window": [round(lo, 3), round(hi, 3)],
                    "pixel_mm": round(t / f, 4), "crop": [crop[1].start, crop[0].start, cw, ch]})
    return out, dict(stats)


def mp_context():
    """'fork' while this process runs a single Python thread; 'forkserver' when other threads run (compact feeds these
    records to its own process pool), because a child forked from a multi-threaded process can deadlock on a lock that
    another thread held at fork time."""
    return multiprocessing.get_context("fork" if threading.active_count() == 1 else "forkserver")


def _run(jobs: list[dict], workers: int):
    """(job, _process_scan(job)) in job order; at most 2 x workers scans in flight, the rest cancelled on early exit."""
    if workers <= 1:
        for job in jobs:
            yield job, _process_scan(job)
        return
    ex = ProcessPoolExecutor(max_workers=workers, mp_context=mp_context())
    try:
        it = iter(jobs)
        pending = deque((job, ex.submit(_process_scan, job)) for job in itertools.islice(it, 2 * workers))
        while pending:
            job, fut = pending.popleft()
            res = fut.result()
            nxt = next(it, None)
            if nxt is not None:
                pending.append((nxt, ex.submit(_process_scan, nxt)))
            yield job, res
    finally:
        ex.shutdown(wait=True, cancel_futures=True)


# ---- entry point ---------------------------------------------------------------------------------------------------
def _holdout(ctx: Context, group: str) -> str:
    ns = ctx.args.get("holdout_namespace")
    return Context({"id": ns}, ctx.raw, ctx.work, ctx.args).assign(group) if ns else ctx.assign(group)


def _params(ctx: Context) -> dict:
    a = ctx.args
    values = ctx.mask_value_map()
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    if sorted(values) != [GTVP, GTVN] or set(values.values()) != natives:
        raise AdapterError(f"hntsmrg2024: mask_values must map 1 and 2 to the entry's natives {sorted(natives)}, "
                           f"got {values}")
    by_name = {n: v for v, n in values.items()}
    p = {"values": sorted(values), "names": values, "by_name": by_name,
         "speck_mm2": float(a.get("speck_mm2", 4.0)), "box_min_mm2": float(a.get("box_min_mm2", 16.0)),
         "max_outside": float(a.get("max_outside_frac", 0.1)), "min_gap_mm": float(a.get("min_gap_mm", 4.0)),
         "affine_atol": float(a.get("affine_atol", 1e-3)), "window_stride": int(a.get("window_stride", 4)),
         "crop_fov_mm": float(a.get("crop_fov_mm") or 0.0), "body_frac": float(a.get("body_frac", 0.1)),
         "display_min_side": int(a.get("display_min_side") or 0), "display_max_side": int(a.get("display_max_side", 1024)),
         "seed_key": (ctx.entry.get("source") or {}).get("download_group") or ctx.entry["id"]}
    pct = a.get("mri_percentiles") or {"lo": [0.0, 1.0], "hi": [99.0, 99.9]}
    p["lo_pct"], p["hi_pct"] = [float(x) for x in pct["lo"]], [float(x) for x in pct["hi"]]
    for key, default in (("instance_min_mm3", {n: 0.0 for n in by_name}),
                         ("class_min_mm2", {n: 30.0 for n in by_name}),
                         ("slices_per_class", {n: 6 for n in by_name})):
        got = a.get(key) or default
        if set(got) != set(by_name):
            raise AdapterError(f"hntsmrg2024: adapter_args.{key} must name exactly {sorted(by_name)}, got {sorted(got)}")
        p[key] = got
    p["instance_min_mm3"] = {by_name[n]: float(v) for n, v in p["instance_min_mm3"].items()}
    p["class_min_mm2"] = {n: float(v) for n, v in p["class_min_mm2"].items()}
    p["slices_per_class"] = {n: int(v) for n, v in p["slices_per_class"].items()}
    p["class_priority"] = list(a.get("class_priority") or sorted(by_name))
    if sorted(p["class_priority"]) != sorted(by_name):
        raise AdapterError(f"hntsmrg2024: adapter_args.class_priority must list {sorted(by_name)} once each")
    return p


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    train = train_id_set(a)
    timepoints = tuple(a.get("timepoints") or TIMEPOINTS)
    if set(timepoints) - set(TIMEPOINTS):
        raise AdapterError(f"hntsmrg2024: timepoints must be among {TIMEPOINTS}, got {timepoints}")
    params = _params(ctx)
    root = a.get("root", "HNTSMRG24_train")
    scans = []
    for img in ctx.raw.glob(f"{glob.escape(root)}/*/*/*_T2.nii.gz"):
        rel = img.relative_to(ctx.raw).as_posix()
        patient, tp, split = scan_split(rel, train)
        if patient is None:
            ctx.stats["skip:unparsed_path"] += 1
            continue
        if not ctx.usable(split):                              # decided from the path, before any file is opened
            continue
        if tp not in timepoints:
            ctx.stats[f"skip:timepoint_{tp}"] += 1
            continue
        group = ctx.group(rel)
        if group != patient:
            raise AdapterError(f"hntsmrg2024: group_from gave {group!r} for {rel!r}; the group must be the patient "
                               f"({patient!r})")
        mask = img.with_name(f"{patient}_{tp}_mask.nii.gz")
        if not mask.exists():
            ctx.stats["skip:no_mask"] += 1
            continue
        assert_not_quarantined(img)
        assert_not_quarantined(mask)
        scans.append((int(patient), TIMEPOINTS.index(tp), patient, tp, img, mask, split))
    scans.sort()
    out_dir = ctx.raw / "_derived" / "slices"
    mask_dir = ctx.raw / "_derived" / "masks" / ctx.entry["id"]
    jobs = [{"patient": pid, "timepoint": tp, "image": str(img), "mask": str(mask), "split": split, "params": params,
             "rel": img.relative_to(ctx.raw).as_posix(), "out_dir": str(out_dir), "mask_dir": str(mask_dir)}
            for _, _, pid, tp, img, mask, split in scans]
    workers = max(1, min(MAX_WORKERS, int(a.get("workers", MAX_WORKERS))))
    for job, (slices, st) in _run(jobs, workers):
        ctx.stats.update(st)
        ctx.stats[f"scans:{job['timepoint']}"] += 1
        if not slices:
            ctx.stats["scans_without_records"] += 1
            continue
        side = _holdout(ctx, job["patient"])
        for s in slices:
            z = s.pop("z")
            image = Path(s.pop("image"))
            rec = ctx.record(image, f"{job['rel']}#axial{z}", job["split"], group_override=job["patient"], count=None,
                             **s)
            rec["split"], rec["timepoint"] = side, job["timepoint"]
            yield rec
