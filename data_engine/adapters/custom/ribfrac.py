"""RibFrac adapter (registry entries ribfrac_fracture and ribfrac_fracture_type; download_group ribfrac). One module
serves both entries: adapter_args.mode (fracture | type) selects the label space, and each entry emits only its own
labels. Both modes share the split rule, the volume checks, the slice selection and the rendered slice PNGs (same window
per slice), so a slice used by both entries is one image file carrying the same instances. The split, selection and
window args must therefore stay identical across the two YAMLs.

Layout (verified 2026-10-19) under <raw> = /home/prachh/work/mmbu/raw/ribfrac:
  Part1/RibFrac<N>-image.nii.gz, Part1/RibFrac<N>-label.nii.gz      N = 1..300   (Zenodo 3893508 'Training Set Part 1')
  Part2/RibFrac<N>-image.nii.gz, Part2/RibFrac<N>-label.nii.gz      N = 301..420 (Zenodo 3893498 'Training Set Part 2')
  ribfrac-val-images/RibFrac<N>-image.nii.gz, ribfrac-val-labels/RibFrac<N>-label.nii.gz   N = 421..500 (Zenodo 3893496
      'Tuning Set'). The image and label zips of a part extract into the same top folder; the val labels have their own.
  _downloads/ribfrac-train-info-1.csv (N 1-300), ribfrac-train-info-2.csv (301-420), ribfrac-val-info.csv (421-500):
      header public_id,label_id,label_code; one row per label id of a case, label_id 0 with label_code 0 = background,
      label_id 1..n contiguous. The official test images (RibFrac501-660, Zenodo 3993380) were never downloaded.
  Volumes: NIfTI-1, int16 or int32 HU (scl_slope unset; -1024 or -3024 outside the reconstruction circle), label maps
  uint8/int16/int32 with the image's shape and affine; diagonal affines, axis codes L, P, S except RibFrac491 (R, A, S);
  in-plane pixels square (0.56-0.98 mm); slices 0.625-1.5 mm (mostly 1 or 1.25 mm).

Splits and groups: the official split comes from the top folder and the public id number in the file name, decided
before any file of the case is opened (adapter_args.folders: folder -> [split, first id, last id]; any id in
adapter_args.test_ids, or a folder/id outside the table, is test/unknown and never opened). The info-CSV rows are
filtered by the same rule as they are read. One CT per patient, so group = 'RibFrac<N>' and the train/holdout side is
core's group hash keyed by the download group: both entries hold out the same patients (no other registry entry holds
RibFrac patients, so holdout_namespace is unset; if set, the side is hashed under it instead).

Volume checks (case skipped and counted otherwise): image and label share shape and affine (atol 1e-3), the affine is
diagonal (no oblique scan), label values are non-negative integers, the case has info-CSV rows with exactly one row per
label id, background row 0/0, every label_code is one of adapter_args.instance_codes, and the non-zero label ids of the
volume equal the CSV's label ids >= 1.

Instances: every label id >= 1 is one fracture instance (one 26-connected VOI in every case, checked 2026-10-19).
Mode fracture uses all of them under the one native 'rib fracture' (label_code 1-4 and -1, as the challenge's Task 1
ground truth). Mode type maps label_code through adapter_args.label_values (1 Displaced, 2 Nondisplaced, 3 Buckle,
4 Segmental; -1 'type undefined' and 0 background map to null): typed instances are labelled, -1 instances are never
labelled but still block detection and ungrounded crops (see below).
Slice selection (shared): per instance, the axial slices with >= min_area of its voxels form its extent; it contributes
its largest cross-section (first on ties) plus slices at the centres of equal parts of the extent, max_slices_per_instance
in all (the even pick nearest to the largest one is replaced by it; short extents give all their slices). The selected
set is the union over all instances of the case (any label_code). On a selected slice an instance is 'present' with
>= min_area voxels and 'ambiguous' with 1..min_area-1.
Display: the slice is cut along the S/I axis and shown in radiological convention (rows anterior -> posterior, columns
patient right -> left: L,P,S volumes are transposed only, R,A,S ones also flipped in both directions), resampled to square
pixels if needed (image bilinear, labels nearest). Window: one of ct_windows per slice, drawn with a generator seeded
by (download group, case, slice index), so both entries and every rerun render a slice identically. Slice PNGs are
written once by atomic rename to <raw>/_derived/slices/<case>/<case>_axi<z>_c<center>_w<width>.png (z = index along the
volume's S/I axis); delete that tree after changing the rendering code. The image volume is decompressed only when a
selected slice (or crop) has no PNG yet.
Boxes: one per present instance, the bounding box of all its pixels on the slice even when its cross-section has
several components (fracture ends); never one box per component.

Records:
  fracture  one per selected slice: labels ['rib fracture'], every present instance boxed (box_labels), the label map
            of the present instances (value = label id, mask_values id -> 'rib fracture') under
            <raw>/_derived/masks/ribfrac_fracture/<case>/, count = number of present instances unless some instance is
            ambiguous on the slice (count None), detection_ok False when an instance is ambiguous or more than max_boxes
            are present.
  type      (a) one per selected slice with a present typed instance: labels [] (a whole slice is never an ungrounded
            item: other, possibly unclassified fractures may be on it), every present typed instance boxed and in the
            label map (value = label id, mask_values id -> type), detection_ok only when no label_code -1 instance has
            any voxel on the slice (an unclassified fracture could be of the asked type), no typed instance is
            ambiguous, and no type has more than max_boxes instances; count None.
            (b) ungrounded crops: per typed instance whose native is not in crop_exclude, on each of its own picked
            slices, a square crop of crop_mm centred on the centroid of its pixels (shifted to stay inside the slice),
            used only when the instance fits inside the crop and no other instance (any label_code, any voxel count)
            has a pixel inside it; upscaled by the integer factor that brings the side to >= display_min_side without
            passing display_max_side (bicubic) and written once to <raw>/_derived/crops/<case>/...png. labels [type],
            no box, no mask; records carry crop [x0, y0, side] in the slice frame and the instance id.
  Every record carries z, ct_window, slice_mm, pixel_mm, instances (label ids present), codes (their label_codes),
  largest_section (the slice is the largest cross-section of a present instance; crops: of their instance) and msv_ok
  (largest_section, and in type mode no Segmental instance on the item: one VOI per fracture site, so one slice cannot
  show the second break that defines a segmental fracture). build_msv does not read msv_ok yet.
Cases are processed by a process pool (adapter_args.workers, capped at 6: the node is shared) and yielded in case order.
"""
from __future__ import annotations

import csv
import itertools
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
from data_engine.guard import assert_not_quarantined

MODES = ("fracture", "type")
MAX_WORKERS = 6
NAME = re.compile(r"^RibFrac(\d+)-(image|label)\.nii\.gz$")
FOLDERS = {"Part1": ("train", 1, 300), "Part2": ("train", 301, 420),
           "ribfrac-val-images": ("val", 421, 500), "ribfrac-val-labels": ("val", 421, 500)}
LABEL_FOLDERS = {"ribfrac-val-images": "ribfrac-val-labels"}
TEST_IDS = (501, 660)
INSTANCE_CODES = (1, 2, 3, 4, -1)
CSV_COLUMNS = ("public_id", "label_id", "label_code")
FRACTURE = "rib fracture"
SEGMENTAL = "Segmental"


# ---- splits and info tables ----------------------------------------------------------------------------------------
def case_number(name: str) -> tuple[int | None, str | None]:
    """'RibFrac12-image.nii.gz' -> (12, 'image'); other names -> (None, None)."""
    m = NAME.match(name)
    return (int(m.group(1)), m.group(2)) if m else (None, None)


def id_split(n: int, folder: str | None, folders: dict, test_ids: tuple[int, int]) -> str:
    """Official split of public id n found in `folder` (None: the id alone, e.g. an info-CSV row): 'test' for an id in
    test_ids, the split of the folder (or of the folder range holding n) when n lies in its id range, else 'unknown'."""
    if test_ids[0] <= n <= test_ids[1]:
        return "test"
    if folder is not None and folder not in folders:
        return "unknown"
    specs = [folders[folder]] if folder is not None else list(folders.values())
    for split, lo, hi in specs:
        if lo <= n <= hi:
            return split
    return "unknown"


def volume_split(relpath: str, folders: dict, test_ids: tuple[int, int]) -> tuple[str | None, str]:
    """(case 'RibFrac<N>' or None, official split) from a raw-relative path '<folder>/RibFrac<N>-image|label.nii.gz'
    alone, before the file is opened."""
    parts = relpath.split("/")
    n, _ = case_number(parts[-1])
    if n is None or len(parts) != 2:
        return None, "unknown"
    return f"RibFrac{n}", id_split(n, parts[0], folders, test_ids)


def read_info(paths: dict, raw: Path, folders: dict, test_ids: tuple[int, int], use: set[str], columns=CSV_COLUMNS,
              stats: Counter | None = None) -> dict[str, dict[int, int]]:
    """{'RibFrac<N>': {label_id: label_code}} from the info CSVs ({split: [relpath, ...]}). A row is kept only when its
    public id belongs to the CSV's split by the id ranges (never a test id) and that split is in `use`; the header
    must be `columns`; a repeated (public_id, label_id) raises."""
    stats = stats if stats is not None else Counter()
    out: dict[str, dict[int, int]] = {}
    for split, files in sorted(paths.items()):
        for rel in files:
            with open(raw / rel, newline="", encoding="utf-8-sig") as f:
                reader = csv.reader(f)
                header = tuple(c.strip() for c in next(reader))
                if header != tuple(columns):
                    raise AdapterError(f"ribfrac: {rel} header {header} != {tuple(columns)}")
                for row in reader:
                    if not row or not "".join(row).strip():
                        continue
                    m = re.fullmatch(r"RibFrac(\d+)", row[0].strip())
                    if not m:
                        stats["info_rows_unparsed"] += 1
                        continue
                    n = int(m.group(1))
                    if id_split(n, None, folders, test_ids) != split or split not in use:
                        stats[f"info_rows_skipped:{id_split(n, None, folders, test_ids)}"] += 1
                        continue
                    lid, code = int(row[1]), int(row[2])
                    case = out.setdefault(f"RibFrac{n}", {})
                    if lid in case:
                        raise AdapterError(f"ribfrac: repeated row RibFrac{n} label_id {lid} in {rel}")
                    case[lid] = code
                    stats["info_rows"] += 1
    return out


def info_problem(rows: dict[int, int] | None, volume_ids: set[int], codes: set[int]) -> str | None:
    """Why a case's info rows do not describe its label volume (None when they do)."""
    if not rows:
        return "no_info_rows"
    if rows.get(0, 0) != 0 or 0 not in rows:
        return "background_row_missing"
    if any(lid < 0 for lid in rows):
        return "negative_label_id"
    bad = sorted(c for lid, c in rows.items() if lid >= 1 and c not in codes)
    if bad:
        return f"unknown_label_code_{bad[0]}"
    if {lid for lid in rows if lid >= 1} != volume_ids:
        return "label_ids_differ_from_info"
    return None


# ---- geometry ------------------------------------------------------------------------------------------------------
def display_plan(axcodes) -> tuple[int, bool, bool, bool]:
    """(slice axis, transpose, flip rows, flip columns) turning np.take(volume, z, axis) into radiological display:
    rows anterior -> posterior, columns patient right -> left. L,P,S -> (2, True, False, False); R,A,S -> (2, True,
    True, True). Raises AdapterError when the axes are not one each of S/I, A/P and L/R."""
    codes = tuple(str(c) for c in axcodes)
    try:
        k = next(i for i, c in enumerate(codes) if c in ("S", "I"))
        r = next(i for i, c in enumerate(codes) if c in ("A", "P"))
        c = next(i for i, c in enumerate(codes) if c in ("L", "R"))
    except StopIteration:
        raise AdapterError(f"ribfrac: unsupported axis codes {codes}") from None
    rem = [i for i in range(3) if i != k]
    return k, rem.index(r) != 0, codes[r] == "A", codes[c] == "R"


def take_slice(vol, z: int, axis: int) -> np.ndarray:
    """Slice z along `axis` by basic indexing (a view; np.take would copy a whole Fortran-ordered NIfTI volume)."""
    return vol[tuple(z if d == axis else slice(None) for d in range(vol.ndim))]


def to_display(a2d: np.ndarray, plan: tuple[int, bool, bool, bool]) -> np.ndarray:
    _, transpose, flip_rows, flip_cols = plan
    out = a2d.T if transpose else a2d
    if flip_rows:
        out = out[::-1, :]
    if flip_cols:
        out = out[:, ::-1]
    return np.ascontiguousarray(out)


def square_shape(shape: tuple[int, int], row_sp: float, col_sp: float) -> tuple[int, int]:
    t = min(row_sp, col_sp)
    return max(1, round(shape[0] * row_sp / t)), max(1, round(shape[1] * col_sp / t))


def resize(arr: np.ndarray, shape: tuple[int, int], nearest: bool) -> np.ndarray:
    if arr.shape == tuple(shape):
        return arr
    if nearest:
        return np.asarray(Image.fromarray(arr.astype(np.int32)).resize(shape[::-1], Image.NEAREST)).astype(np.int32)
    return np.asarray(Image.fromarray(arr).resize(shape[::-1], Image.BILINEAR))


def is_diagonal(affine: np.ndarray, tol: float = 1e-3) -> bool:
    m = np.asarray(affine, float)[:3, :3]
    return float(np.abs(m - np.diag(np.diag(m))).max()) <= tol * max(1.0, float(np.abs(m).max()))


# ---- instances and slices ------------------------------------------------------------------------------------------
def instance_areas(lab: np.ndarray, axis: int) -> dict[int, np.ndarray]:
    """{label id: voxels of that id per slice along `axis`} for every id >= 1 of an integer label volume."""
    out = {}
    n = lab.shape[axis]
    for i, sl in enumerate(ndimage.find_objects(lab), start=1):
        if sl is None:
            continue
        sub = lab[sl] == i
        a = np.zeros(n, np.int64)
        a[sl[axis]] = sub.sum(axis=tuple(d for d in range(3) if d != axis))
        out[i] = a
    return out


def even_picks(cands: list[int], n: int) -> list[int]:
    """n items at the centres of n equal parts of `cands` (all of them when there are at most n)."""
    m = len(cands)
    if n <= 0 or m == 0:
        return []
    if m <= n:
        return list(cands)
    return [cands[int((j + 0.5) * m / n)] for j in range(n)]


def instance_picks(area: np.ndarray, min_area: int, k: int) -> tuple[list[int], int | None]:
    """(picked slices, largest cross-section) of one instance: its extent = slices with >= min_area voxels; the
    largest cross-section (first on ties) plus slices at the centres of equal parts of the extent, k in all (the even
    pick nearest to the largest one is replaced by it). ([], None) when no slice reaches min_area."""
    ext = [int(z) for z in np.flatnonzero(area >= min_area)]
    if not ext or k <= 0:
        return [], None
    top = int(np.argmax(area))
    if k == 1:
        return [top], top
    picks = even_picks(ext, k)
    if top not in picks:
        j = min(range(len(picks)), key=lambda i: (abs(picks[i] - top), i))
        picks[j] = top
    return sorted(set(picks)), top


def instance_box(lm: np.ndarray, lid: int) -> list[float] | None:
    """[x, y, w, h] around every pixel of label id `lid` on a 2D label map (None when absent)."""
    ys, xs = np.nonzero(lm == lid)
    if not ys.size:
        return None
    return [float(xs.min()), float(ys.min()), float(xs.max() - xs.min() + 1), float(ys.max() - ys.min() + 1)]


def crop_window(lm: np.ndarray, lid: int, side: int) -> tuple[tuple[int, int] | None, str]:
    """((y0, x0) of a side x side window centred on the centroid of `lid`'s pixels, shifted to lie inside the map,
    'ok') or (None, reason): the map is smaller than the window, the instance does not fit inside it, or another
    non-zero label has a pixel inside it."""
    h, w = lm.shape
    if side > h or side > w or side <= 0:
        return None, "slice_smaller_than_crop"
    ys, xs = np.nonzero(lm == lid)
    if not ys.size:
        return None, "instance_absent"
    y0 = min(max(0, int(math.floor(float(ys.mean()) - side / 2 + 0.5))), h - side)
    x0 = min(max(0, int(math.floor(float(xs.mean()) - side / 2 + 0.5))), w - side)
    if ys.min() < y0 or xs.min() < x0 or ys.max() >= y0 + side or xs.max() >= x0 + side:
        return None, "instance_exceeds_crop"
    win = lm[y0:y0 + side, x0:x0 + side]
    if np.any((win != 0) & (win != lid)):
        return None, "other_instance_in_crop"
    return (y0, x0), "ok"


def upscale_factor(side: int, min_side: int, max_side: int) -> int:
    """Integer factor bringing `side` to >= min_side without passing max_side (1 when side >= min_side)."""
    if side <= 0 or side >= min_side:
        return 1
    f = math.ceil(min_side / side)
    while f > 1 and side * f > max_side:
        f -= 1
    return f


# ---- rendering -----------------------------------------------------------------------------------------------------
def window_for(seed_key: str, case: str, z: int, windows: list[list[float]]) -> tuple[float, float]:
    c, w = random.Random(f"{seed_key}::{case}::{z}").choice(windows)
    return float(c), float(w)


def window_u8(hu: np.ndarray, window: tuple[float, float]) -> np.ndarray:
    c, w = window
    return (np.clip((np.asarray(hu, np.float32) - (c - w / 2)) / w, 0, 1) * 255).round().astype(np.uint8)


def slice_png(out_dir: Path, case: str, z: int, window: tuple[float, float]) -> Path:
    return out_dir / case / f"{case}_axi{z:04d}_c{window[0]:g}_w{window[1]:g}.png"


def crop_png(out_dir: Path, case: str, z: int, lid: int, window: tuple[float, float], crop_mm: float, factor: int) -> Path:
    return out_dir / case / f"{case}_axi{z:04d}_i{lid:02d}_c{window[0]:g}_w{window[1]:g}_{crop_mm:g}mm_x{factor}.png"


def _write_png(arr: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.{os.getpid()}.tmp.png")
    Image.fromarray(arr).save(tmp)
    os.replace(tmp, path)


# ---- per-case worker -----------------------------------------------------------------------------------------------
def _process_case(job: dict) -> tuple[list[dict], dict]:
    """Volume checks, slice selection, rendering and record fields of one case (runs in a worker process)."""
    import nibabel as nib
    p, stats = job["params"], Counter()
    seg = nib.load(job["label"])
    img = nib.load(job["image"])                                    # header only until pixels are needed
    if len(seg.shape) != 3 or img.shape != seg.shape or not np.allclose(img.affine, seg.affine, atol=1e-3):
        stats["skip:image_label_mismatch"] += 1
        return [], dict(stats)
    if not is_diagonal(seg.affine):
        stats["skip:oblique_affine"] += 1
        return [], dict(stats)
    try:
        plan = display_plan(nib.aff2axcodes(seg.affine))
    except AdapterError:
        stats["skip:axis_codes"] += 1
        return [], dict(stats)
    stats["axis_codes:" + "".join(nib.aff2axcodes(seg.affine))] += 1
    lab = np.asanyarray(seg.dataobj)
    if lab.dtype.kind == "f":
        if not np.all(np.mod(lab, 1) == 0):
            stats["skip:non_integer_labels"] += 1
            return [], dict(stats)
    lab = lab.astype(np.int32) if lab.dtype != np.int32 else lab
    if lab.min(initial=0) < 0:
        stats["skip:negative_labels"] += 1
        return [], dict(stats)
    areas = instance_areas(lab, plan[0])
    why = info_problem(job["info"], set(areas), set(p["instance_codes"]))
    if why:
        stats[f"skip:{why}"] += 1
        return [], dict(stats)
    codes = {lid: c for lid, c in job["info"].items() if lid >= 1}
    if not areas:
        stats["cases_without_fractures"] += 1
        return [], dict(stats)
    for lid in areas:
        stats[f"instances:code_{codes[lid]}"] += 1
    k = plan[0]
    zooms = [float(x) for x in seg.header.get_zooms()[:3]]
    rem = [d for d in range(3) if d != k]
    row_ax, col_ax = (rem[1], rem[0]) if plan[1] else (rem[0], rem[1])
    row_sp, col_sp = zooms[row_ax], zooms[col_ax]
    shape2d = tuple(lab.shape[d] for d in (row_ax, col_ax))
    shape = square_shape(shape2d, row_sp, col_sp)
    px_mm = min(row_sp, col_sp)
    min_area, kmax = p["min_area"], p["max_slices_per_instance"]
    picks, largest = {}, {}
    for lid, a in areas.items():
        pk, top = instance_picks(a, min_area, kmax)
        if not pk:
            stats[f"instances_below_min_area:code_{codes[lid]}"] += 1
            continue
        picks[lid], largest[lid] = pk, top
    chosen = sorted({z for pk in picks.values() for z in pk})
    stats["slices_selected"] += len(chosen)
    natives = p["natives"]                                          # code -> native (type mode) or None
    out_dir, case, mode = Path(job["out_dir"]), job["case"], p["mode"]
    vol = None

    def u8_slice(z: int, win: tuple[float, float]) -> np.ndarray:
        nonlocal vol
        ipath = slice_png(out_dir, case, z, win)
        if ipath.exists():
            return np.asarray(Image.open(ipath).convert("L"))
        if vol is None:
            vol = np.asanyarray(img.dataobj)
        hu = to_display(take_slice(vol, z, k), plan)
        arr = resize(window_u8(hu, win), shape, nearest=False)
        _write_png(arr, ipath)
        stats["slice_pngs_written"] += 1
        return arr

    recs = []
    for z in chosen:
        lm = resize(to_display(take_slice(lab, z, k), plan), shape, nearest=True)
        on = {lid: int(a[z]) for lid, a in areas.items() if a[z] > 0}
        present = sorted(lid for lid, n in on.items() if n >= min_area)
        ambiguous = sorted(lid for lid, n in on.items() if n < min_area)
        win = window_for(p["seed_key"], case, z, p["windows"])
        ipath = slice_png(out_dir, case, z, win)
        need_crop = []
        if mode == "type":
            for lid in present:
                nat = natives.get(codes[lid])
                if nat is None or z not in picks.get(lid, ()):
                    continue
                if nat in p["crop_exclude"]:
                    stats[f"crop_skip:excluded_label:{nat}"] += 1
                    continue
                need_crop.append(lid)
        base = {"image": str(ipath), "z": int(z), "ct_window": list(win), "size": [shape[1], shape[0]],
                "slice_mm": zooms[k], "pixel_mm": round(px_mm, 4)}
        if mode == "fracture":
            keep = present
            boxes = [instance_box(lm, lid) for lid in keep]
            detect = not ambiguous and len(keep) <= p["max_boxes"]
            stats["detection_ok" if detect else ("detection_off:ambiguous_instance" if ambiguous
                                                  else "detection_off:too_many_instances")] += 1
            large = any(largest.get(lid) == z for lid in keep)
            rec = dict(base, labels=[FRACTURE], boxes=boxes, box_labels=[FRACTURE] * len(keep),
                       mask_values={str(lid): FRACTURE for lid in keep}, mask_labels=[FRACTURE],
                       count=None if ambiguous else len(keep), detection_ok=detect, instances=keep,
                       codes=[codes[lid] for lid in keep], largest_section=large, msv_ok=large)
            if ambiguous:
                stats["count_off:ambiguous_instance"] += 1
        else:
            keep = [lid for lid in present if natives.get(codes[lid]) is not None]
            if not keep:
                stats["slices_without_typed_instance"] += 1
                rec = None
            else:
                types = [natives[codes[lid]] for lid in keep]
                untyped_on = any(natives.get(codes[lid]) is None for lid in on)
                typed_amb = any(natives.get(codes[lid]) is not None for lid in ambiguous)
                over = max(Counter(types).values()) > p["max_boxes"]
                detect = not (untyped_on or typed_amb or over)
                stats["detection_ok" if detect else ("detection_off:untyped_instance_on_slice" if untyped_on else
                                                     "detection_off:ambiguous_typed_instance" if typed_amb else
                                                     "detection_off:too_many_instances")] += 1
                large = any(largest.get(lid) == z for lid in keep)
                rec = dict(base, labels=[], boxes=[instance_box(lm, lid) for lid in keep], box_labels=types,
                           mask_values={str(lid): t for lid, t in zip(keep, types)}, mask_labels=sorted(set(types)),
                           count=None, detection_ok=detect, instances=keep, codes=[codes[lid] for lid in keep],
                           largest_section=large, msv_ok=large and SEGMENTAL not in types)
                for t in types:
                    stats[f"slice_instances:{t}"] += 1
        if (rec is not None and not ipath.exists()) or need_crop:      # rendered once, only when something uses it
            u8 = u8_slice(z, win)
        if rec is not None:
            mvals = np.array(rec["instances"], np.int32)
            mlm = np.where(np.isin(lm, mvals), lm, 0)
            mpath = Path(job["mask_dir"]) / case / f"{case}_axi{z:04d}.png"
            _write_png(mlm.astype(np.uint8 if mlm.max(initial=0) <= 255 else np.uint16), mpath)
            rec["mask"] = str(mpath)
            rec["kind"] = "slice"
            recs.append(rec)
        for lid in need_crop:
            nat = natives[codes[lid]]
            side = max(1, round(p["crop_mm"] / px_mm))
            where, why = crop_window(lm, lid, side)
            if where is None:
                stats[f"crop_skip:{why}"] += 1
                continue
            f = upscale_factor(side, p["display_min_side"], p["display_max_side"])
            cpath = crop_png(Path(job["crop_dir"]), case, z, lid, win, p["crop_mm"], f)
            if not cpath.exists():
                y0, x0 = where
                cr = Image.fromarray(np.ascontiguousarray(u8[y0:y0 + side, x0:x0 + side]))
                if f > 1:
                    cr = cr.resize((side * f, side * f), Image.BICUBIC)
                _write_png(np.asarray(cr), cpath)
                stats["crop_pngs_written"] += 1
            large = largest.get(lid) == z
            recs.append({"image": str(cpath), "z": int(z), "ct_window": list(win), "size": [side * f, side * f],
                         "slice_mm": zooms[k], "pixel_mm": round(px_mm / f, 4), "labels": [nat], "boxes": [],
                         "box_labels": [], "mask": None, "mask_values": None, "mask_labels": [], "count": None,
                         "instances": [lid], "codes": [codes[lid]], "instance": lid, "crop": [where[1], where[0], side],
                         "largest_section": large, "msv_ok": large and nat != SEGMENTAL, "kind": "crop"})
            stats[f"crops:{nat}"] += 1
    return recs, dict(stats)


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


def _folders(a: dict) -> dict:
    raw = a.get("folders")
    if not raw:
        return dict(FOLDERS)
    out = {}
    for name, spec in raw.items():
        split, lo, hi = spec
        if split not in ("train", "val") or int(lo) > int(hi):
            raise AdapterError(f"ribfrac: bad folders entry {name}: {spec}")
        out[str(name)] = (str(split), int(lo), int(hi))
    return out


def _params(ctx: Context, mode: str) -> dict:
    a = ctx.args
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    codes = [int(c) for c in a.get("instance_codes") or INSTANCE_CODES]
    p = {"mode": mode, "instance_codes": codes, "min_area": int(a.get("min_area", 20)),
         "max_slices_per_instance": int(a.get("max_slices_per_instance", 3)), "max_boxes": int(a.get("max_boxes", 10)),
         "windows": [[float(c), float(w)] for c, w in a.get("ct_windows") or [[400, 1200], [450, 1500], [500, 2000]]],
         "seed_key": (ctx.entry.get("source") or {}).get("download_group") or ctx.entry["id"],
         "crop_mm": float(a.get("crop_mm", 80)), "display_min_side": int(a.get("display_min_side", 256)),
         "display_max_side": int(a.get("display_max_side", 512)), "crop_exclude": list(a.get("crop_exclude") or [])}
    if p["min_area"] < 1 or p["max_slices_per_instance"] < 1 or not p["windows"]:
        raise AdapterError("ribfrac: min_area and max_slices_per_instance must be >= 1 and ct_windows non-empty")
    if mode == "fracture":
        if natives != {FRACTURE}:
            raise AdapterError(f"ribfrac: fracture mode needs the single native {FRACTURE!r}, got {sorted(natives)}")
        p["natives"] = {c: FRACTURE for c in codes}
    else:
        lv = {int(k): v for k, v in (a.get("label_values") or {}).items()}
        named = {v for v in lv.values() if v is not None}
        if named != natives:
            raise AdapterError(f"ribfrac: label_values natives {sorted(named)} differ from the entry's {sorted(natives)}")
        if set(codes) - set(lv):
            raise AdapterError(f"ribfrac: label_values must map every instance code {codes}")
        if set(p["crop_exclude"]) - natives:
            raise AdapterError(f"ribfrac: crop_exclude {p['crop_exclude']} names labels the entry does not have")
        p["natives"] = {c: lv[c] for c in codes}
    return p


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    mode = a.get("mode")
    if mode not in MODES:
        raise AdapterError(f"ribfrac: adapter_args.mode must be one of {MODES}, not {mode!r}")
    assert_not_quarantined(ctx.raw)
    folders = _folders(a)
    label_folders = dict(a.get("label_folders") or LABEL_FOLDERS)
    test_ids = tuple(int(x) for x in a.get("test_ids") or TEST_IDS)
    params = _params(ctx, mode)
    use = set(ctx.entry["split"].get("use", ["train", "val"])) - {"test"}
    cases = []
    for img in sorted(ctx.raw.glob("*/RibFrac*-image.nii.gz"), key=lambda q: (case_number(q.name)[0] or 0, str(q))):
        rel = img.relative_to(ctx.raw).as_posix()
        if rel.startswith("_"):
            continue
        case, split = volume_split(rel, folders, test_ids)
        if case is None:
            ctx.stats["skip:unparsed_name"] += 1
            continue
        if not ctx.usable(split):                                  # decided from folder and id, before any read
            continue
        folder = rel.split("/")[0]
        lab_rel = f"{label_folders.get(folder, folder)}/{case}-label.nii.gz"
        if volume_split(lab_rel, folders, test_ids) != (case, split):
            ctx.stats["skip:label_folder_split_differs"] += 1
            continue
        lab = ctx.raw / lab_rel
        if not lab.exists():
            ctx.stats["skip:no_label_volume"] += 1
            continue
        cases.append((case, img, lab, split))
    info_paths = a.get("info_csv") or {}
    for files in info_paths.values():
        for rel in files:
            assert_not_quarantined(ctx.raw / rel)
    info = read_info(info_paths, ctx.raw, folders, test_ids, use, a.get("csv_columns") or CSV_COLUMNS, ctx.stats)
    out_dir = ctx.raw / "_derived" / "slices"
    crop_dir = ctx.raw / "_derived" / "crops"
    mask_dir = ctx.raw / "_derived" / "masks" / ctx.entry["id"]
    jobs = [{"case": c, "image": str(img), "label": str(lab), "split": split, "info": info.get(c),
             "params": params, "out_dir": str(out_dir), "crop_dir": str(crop_dir), "mask_dir": str(mask_dir)}
            for c, img, lab, split in cases]
    workers = max(1, min(MAX_WORKERS, int(a.get("workers", 6))))
    for job, (recs, st) in _run(jobs, workers):
        ctx.stats.update(st)
        ctx.stats[f"cases:{job['split']}"] += 1
        if not recs:
            ctx.stats["cases_without_records"] += 1
            continue
        ctx.stats["cases_with_records"] += 1
        case = job["case"]
        rel = Path(job["image"]).relative_to(ctx.raw).as_posix()
        side = _holdout(ctx, case)
        for r in recs:
            z = r.pop("z")
            image = Path(r.pop("image"))
            relpath = f"{rel}#axial{z}" + (f"#i{r['instance']}" if r["kind"] == "crop" else "")
            rec = ctx.record(image, relpath, job["split"], group_override=case, **r)
            rec["split"] = side
            rec["z"] = z
            yield rec
