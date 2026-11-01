"""HCC-TACE-Seg adapter (registry entry hcc_tace_seg; download_group hcc_tace_seg).

Layout (verified 2026-10-19) under <raw> = /home/prachh/work/mmbu/raw/hcc_tace_seg:
  _fetch/tcia/HCC_NNN/<SeriesInstanceUID>/NNNNNNNN.dcm (+ .done, LICENSE)   212 series of the 105 patients
      HCC_001-HCC_105, fetched by data_engine.download with the series allowlist fetch_lists/hcc_tace_seg_series.json:
      the 105 SEG series (one single-file multi-frame SEG per patient, in the earliest = pre-TACE study) and the CT series
      each SEG's ReferencedSeriesSequence names (104), plus the three pre-TACE CT series of HCC_048, whose SEG names none.
      CT: uncompressed, 512 x 512, square pixels, ImageOrientationPatient [1,0,0,0,1,0] and PatientPosition FFS in all
      107 series, so the stored array is already the radiological display (anterior up, patient right on the viewer's
      left; checked visually). _fetch/tcia/_manifests/ is not read.
  SEGs (dcmqi 'QIICR', BINARY, 1 bit): 104 with the segments 1 Liver, 2 Mass, 3 Portal vein, 4 Abdominal aorta; HCC_017
      with 1 Liver, 2 Mass, 3 Necrosis, 4 Portal vein, 5 Abdominal aorta. SegmentLabel and the SegmentedPropertyType
      CodeMeaning are the same strings in every SEG (the registry natives). Every segment has a frame at every position
      of the annotated NIfTI grid, empty or not, so the frame positions are that grid. Segments never overlap.

Frames -> CT slices (adapter_args.z_tol_mm, xy_tol_mm, max_grid_shift_mm). A frame names its source CT instances in
DerivationImageSequence -> SourceImageSequence; only those instances are ever used (no matching by file order or by
geometry alone). The instance must lie within z_tol_mm of the frame along z (exact for most patients; 0.53 mm for
HCC_015/HCC_016 and 1.0 mm for HCC_024/HCC_028/HCC_043, whose NIfTI origins were rounded), and the SEG pixel grid must
map onto the instance's pixel grid by flips plus at most max_grid_shift_mm of in-plane translation (grid_map, place;
DICOM SEG semantics: the frame's own plane position is authoritative). Identity in 102 patients; HCC_003's SEG is
stored rotated by 180 degrees (IOP [-1,0,0,0,-1,0] with its origin on the CT grid's far corner); HCC_019's SEG grid lies
25.0 mm (35.56 px) posterior of its CT grid and is placed 36 rows up (nearest pixel). Visually checked: the physical
placement fits liver, tumour and aorta; a slice whose labels would leave the CT grid is never used. Per frame position
the closest such cited instance(s) are its candidates. Combined-phase series: dcmqi matched each NIfTI slice to EVERY
instance near its position, so in 23 patients' series a frame cites two or three instances of different acquisitions
(AcquisitionNumber). One acquisition per patient is used: the one that is a closest candidate at the most frame
positions (HCC_001's acquisition 2; offset acquisitions resolve here too: HCC_068, 091, 092, 094, 095, 097, 099, 101,
102, 103 have one acquisition on the frame grid and another 0.25-1.25 mm away or on fewer positions). When several
acquisitions tie (co-located phases: HCC_002, 003, 007, 008, 010, 011, 030, 093, 096, 100, 104, 105), the masks decide
(adapter_args.acquisition_tie_break): per acquisition, the median HU under the vessel segment minus the median HU under
the reference segment; the highest wins if it beats every other by >= min_margin_hu, else the patient is skipped
(skip:ambiguous_acquisition). Measured 2026-10-19: chosen 45-82 HU, the others 1-50 HU (arterial acquisitions: aorta
240-546 HU); HCC_010 (6 vs 4) and HCC_030 (22 vs 10) stay ambiguous and are skipped. Frame positions without a cited
instance of the chosen acquisition stay in the 3D volume but are never rendered (counted): HCC_001's documented missing
CT instance, HCC_041's two NIfTI slices beyond its series, HCC_095's lowest slice. A patient none of whose frames cites
a fetched instance is skipped (HCC_048: no references at all, another frame of reference and a 1-pixel x/y origin
offset), as is one whose chosen acquisition covers < min_coverage_frac of the frame positions (HCC_089: its frame grid
lies above the cited series' z range). adapter_args.exclude_patients are skipped by folder name before any file is read
(HCC_012: its referenced series is arterial phase; HCC_005, 009, 016, 027, 043: their SEG does not fit the instances it
cites, which the frame references cannot reveal; registry adapter_args.exclude_reason and alignment_check).

Labels: segment_label_attr names the segment's label (dotted path, [i] indexes sequences); segment_map maps it to a
registry native, or to null for a segment that is dropped on purpose (HCC_017's 4-voxel 'Necrosis', inside a hole of
its Mass outline). A slice where a dropped segment has pixels is never used; a patient with an unmapped non-empty
segment is skipped. hold_out_classes ('Portal vein': the segment is not consistently the portal vein, registry
adapter_args.vessel_check) are decoded and used for the tie-break and the liver's box region, but never emitted: their
pixels stay in the label map PNG with no mask_values entry, and they never get boxes.
Label map values = 1 + the index of the native in the registry label list.
Volume cleanup: each 26-connected 3D component of a class in instance_min_mm3 smaller than that volume takes the most
common value of its 26-neighbour ring (dcmqi/STAPLE specks). Classes covering < mask_min_px pixels of a slice are set
to 0 in that slice's label map, so labels, masks and boxes agree.

Boxes (box_classes): Mass instances are its 3D components after the cleanup. Liver and Abdominal aorta
(single_box_classes) are one instance per slice: the aorta's 2D components; the liver's pixels grouped by the 2D
components of the region of region_classes (liver + mass + vessels, so a liver cut by its tumour or by a vessel stays
one liver). An instance is boxed around its largest part when that part holds >= 1 - max_outside_frac of the instance's
pixels on the slice and >= box_min_area px (the liver box spans the liver pixels of its region component). When some
instance of a class cannot be boxed, the slice gets no box of that class (its box set would be incomplete); the class
stays mask-grounded. count is None (no counting task).
Slices: per class in class_priority order, slices_per_class targets at the centres of equal parts of the positions with
>= class_min_mm2 of the class (kits23 rule); a target is skipped when a chosen slice closer than min_gap_mm shows the
class. Only positions with a cited instance of the chosen acquisition, no overlapping segments and no dropped segment
are candidates.
Rendering: HU = stored value x RescaleSlope + RescaleIntercept, one of ct_windows per slice (seeded by download group,
patient and slice position), resampled to square pixels if needed, written once by atomic rename to
<raw>/_derived/slices/HCC_NNN/HCC_NNN_z<z mm>_<hash of the CT relpath>_c<center>_w<width>.png (source instance and
window in the name, so a change of acquisition or window never reuses a stale file; delete the tree after changing the
rendering code). Label maps are rewritten atomically on every run under <raw>/_derived/masks/<entry id>/HCC_NNN/.
Splits and groups: no official split; group = patient ID 'HCC_NNN', holdout by core's group hash keyed by the download
group (holdout_namespace, if set, hashes under that key instead). Patients are processed by a process pool
(adapter_args.workers, capped at 6: the node is shared) and yielded in patient order.
"""
from __future__ import annotations

import hashlib
import itertools
import math
import os
import random
import re
from collections import Counter, defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image
from scipy import ndimage

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.masks import EIGHT
from data_engine.guard import assert_not_quarantined

MAX_WORKERS = 6
PATIENT = re.compile(r"^HCC_\d{3}$")
CUBE = np.ones((3, 3, 3), bool)
CT_TAGS = ["SOPInstanceUID", "SeriesInstanceUID", "Modality", "AcquisitionNumber", "ImagePositionPatient",
           "ImageOrientationPatient", "PixelSpacing", "Rows", "Columns", "InstanceNumber"]
DROPPED = 255                                   # label-map marker of a segment mapped to null (never written out)


# ---- SEG ------------------------------------------------------------------------------------------------------------
def segment_name(item, attr: str) -> str:
    """Value of a dotted attribute path on a SegmentSequence item, e.g. 'SegmentLabel' or
    'SegmentedPropertyTypeCodeSequence[0].CodeMeaning'; '' when absent."""
    parts = [re.fullmatch(r"(\w+)(?:\[(\d+)\])?", part) for part in attr.split(".")]
    if not all(parts):
        raise AdapterError(f"hcc_tace_seg: bad segment_label_attr {attr!r}")
    cur = item
    for m in parts:
        cur = cur.get(m.group(1)) if hasattr(cur, "get") else None
        if cur is None:
            return ""
        if m.group(2) is not None:
            i = int(m.group(2))
            cur = cur[i] if len(cur) > i else None
            if cur is None:
                return ""
    return str(cur).strip()


def _first(fr, shared, seq: str):
    """Functional group `seq` of a frame, falling back to the shared functional groups."""
    for src in (fr, shared):
        if src is not None and src.get(seq):
            return src.get(seq)[0]
    return None


def read_seg(path: Path, attr: str):
    """(dataset, segments {number: name}, frames [{index, segment, ipp, iop, spacing, sources}])."""
    import pydicom
    ds = pydicom.dcmread(path)
    if ds.Modality != "SEG":
        raise AdapterError(f"{path}: not a SEG")
    segs = {int(s.SegmentNumber): segment_name(s, attr) for s in ds.SegmentSequence}
    labels = {int(s.SegmentNumber): str(s.get("SegmentLabel", "")).strip() for s in ds.SegmentSequence}
    shared = (ds.get("SharedFunctionalGroupsSequence") or [None])[0]
    frames = []
    for i, fr in enumerate(ds.PerFrameFunctionalGroupsSequence):
        po, pm = _first(fr, shared, "PlaneOrientationSequence"), _first(fr, shared, "PixelMeasuresSequence")
        pp = _first(fr, shared, "PlanePositionSequence")
        if po is None or pm is None or pp is None:
            raise AdapterError(f"{path}: frame {i} without plane orientation/position or pixel measures")
        srcs = [str(s.ReferencedSOPInstanceUID) for d in fr.get("DerivationImageSequence") or []
                for s in d.get("SourceImageSequence") or []]
        frames.append({"index": i, "segment": int(fr.SegmentIdentificationSequence[0].ReferencedSegmentNumber),
                       "ipp": np.array([float(v) for v in pp.ImagePositionPatient]),
                       "iop": np.array([float(v) for v in po.ImageOrientationPatient]),
                       "spacing": (float(pm.PixelSpacing[0]), float(pm.PixelSpacing[1])), "sources": srcs})
    return ds, segs, labels, frames


def grid_map(seg_geom: tuple, ct_geom: tuple, rows: int, cols: int, tol: float = 0.05,
             max_shift_mm: float = 0.0) -> tuple[bool, bool, int, int] | None:
    """(flip rows, flip cols, row shift, col shift) that carry a SEG frame's pixel grid onto a CT slice's pixel grid of
    the same size: SEG pixel (r, c), flipped to (r2, c2), lands on CT pixel (r2 + row shift, c2 + col shift). geom =
    (ipp, iop, (row spacing, column spacing)); DICOM: pixel (r, c) lies at ipp + c x col spacing x iop[:3] + r x row
    spacing x iop[3:]. Only flips and in-plane translations are accepted (same spacing, no transpose, no scaling: the
    shift must agree within tol mm at all four corners). A correspondence within tol mm needs no shift; a larger
    translation of at most max_shift_mm is rounded to whole CT pixels (nearest-neighbour placement, error <= half a
    pixel). None when nothing fits. The offset along the slice normal is not checked here (closest_sources does)."""
    (ipp_s, iop_s, sp_s), (ipp_c, iop_c, sp_c) = seg_geom, ct_geom
    ipp_s, iop_s = np.asarray(ipp_s, float), np.asarray(iop_s, float)
    ipp_c, iop_c = np.asarray(ipp_c, float), np.asarray(iop_c, float)

    def ct_pixel(r: int, c: int) -> tuple[float, float]:
        """Fractional CT (row, col) of SEG pixel (r, c)."""
        d = ipp_s + c * sp_s[1] * iop_s[:3] + r * sp_s[0] * iop_s[3:] - ipp_c
        return float(d @ iop_c[3:]) / sp_c[0], float(d @ iop_c[:3]) / sp_c[1]
    corners = [(0, 0), (0, cols - 1), (rows - 1, 0), (rows - 1, cols - 1)]
    for fr, fc in ((False, False), (True, True), (True, False), (False, True)):
        shift_mm = []
        for r, c in corners:
            rr, cc = ct_pixel(r, c)
            shift_mm.append(((rr - (rows - 1 - r if fr else r)) * sp_c[0], (cc - (cols - 1 - c if fc else c)) * sp_c[1]))
        sh = np.array(shift_mm)
        if np.abs(sh - sh[0]).max() > tol:             # not this flip plus a translation
            continue
        dr_mm, dc_mm = sh.mean(axis=0)
        if max(abs(dr_mm), abs(dc_mm)) <= tol:
            return fr, fc, 0, 0
        if max(abs(dr_mm), abs(dc_mm)) <= max_shift_mm:
            return fr, fc, int(round(dr_mm / sp_c[0])), int(round(dc_mm / sp_c[1]))
        return None
    return None


def place(mask: np.ndarray, fl: tuple) -> tuple[np.ndarray, int]:
    """A SEG frame mask carried onto the CT pixel grid (same size) by grid_map's (flip rows, flip cols, row shift, col
    shift). Returns (mask on the CT grid, labelled pixels that fall outside it)."""
    fr, fc, dr, dc = fl
    m = mask[::-1] if fr else mask
    m = m[:, ::-1] if fc else m
    if not dr and not dc:
        return m, 0
    rows, cols = m.shape
    out = np.zeros_like(m)
    out[max(0, dr):rows + min(0, dr), max(0, dc):cols + min(0, dc)] = \
        m[max(0, -dr):rows - max(0, dr), max(0, -dc):cols - max(0, dc)]
    return out, int(np.count_nonzero(m)) - int(np.count_nonzero(out))


def display_flips(iop) -> tuple[bool, bool] | None:
    """(flip rows, flip cols) that bring a stored axial CT slice to the radiological display (anterior up, patient
    right on the viewer's left), or None for a non-axial slice."""
    row_dir, col_dir = np.asarray(iop[:3], float), np.asarray(iop[3:], float)
    if int(np.argmax(np.abs(row_dir))) != 0 or int(np.argmax(np.abs(col_dir))) != 1:
        return None
    return bool(col_dir[1] < 0), bool(row_dir[0] < 0)


# ---- frames -> one acquisition --------------------------------------------------------------------------------------
def closest_sources(frame_z: float, cands: list[tuple[str, float]], z_tol: float) -> list[str]:
    """Cited instances (uid, z) of one frame position that lie within z_tol of it and are closest (ties within 0.01 mm)."""
    near = [(abs(z - frame_z), u) for u, z in cands if abs(z - frame_z) <= z_tol]
    if not near:
        return []
    best = min(d for d, _ in near)
    return sorted(u for d, u in near if d <= best + 0.01)


def acquisition_candidates(coverage: dict[str, set]) -> list[str]:
    """Acquisitions that are a closest source at the most frame positions (several = a tie between co-located ones)."""
    if not coverage:
        return []
    top = max(len(v) for v in coverage.values())
    return sorted(a for a, v in coverage.items() if len(v) == top and top > 0)


def break_tie(contrast: dict[str, float], margin: float) -> str | None:
    """The acquisition whose vessel contrast beats every other by >= margin HU, else None."""
    vals = sorted(((v, a) for a, v in contrast.items() if v is not None and not math.isnan(v)), reverse=True)
    if len(vals) != len(contrast) or not vals:
        return None
    if len(vals) == 1:
        return vals[0][1]
    return vals[0][1] if vals[0][0] - vals[1][0] >= margin else None


# ---- cleanup, slices and boxes --------------------------------------------------------------------------------------
def absorb_small_3d(vol: np.ndarray, min_voxels: dict[int, int]) -> tuple[np.ndarray, Counter]:
    """Each 26-connected 3D component of a value smaller than min_voxels[value] takes the most common value of its
    26-neighbour ring (background when the ring is mostly background). Returns (volume, components absorbed per value);
    the input is not modified."""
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


def even_picks(cands: list[int], n: int) -> list[int]:
    """n items at the centres of n equal parts of `cands` (all of them when there are at most n)."""
    m = len(cands)
    if n <= 0 or m == 0:
        return []
    if m <= n:
        return list(cands)
    return [cands[int((j + 0.5) * m / n)] for j in range(n)]


def select_slices(areas: dict[int, np.ndarray], usable: np.ndarray, plan: list[tuple[int, float, int]],
                  gap: float) -> list[int]:
    """Slice indices of one patient. areas: label value -> labelled px per slice; usable: bool per slice; plan: [(value,
    min px, n)] in priority order. Per class, n targets spread evenly over the usable slices with >= min px of it; a
    target is skipped when an already chosen slice closer than `gap` slices shows the class with >= min px."""
    chosen: list[int] = []
    for v, min_px, n in plan:
        a = areas.get(v)
        if a is None:
            continue
        for t in even_picks([int(z) for z in np.flatnonzero((a >= min_px) & usable)], n):
            if any(abs(c - t) < gap and a[c] >= min_px for c in chosen):
                continue
            chosen.append(t)
    return sorted(set(chosen))


def _bbox(mask: np.ndarray) -> list[float]:
    ys, xs = np.nonzero(mask)
    return [float(xs.min()), float(ys.min()), float(xs.max() - xs.min() + 1), float(ys.max() - ys.min() + 1)]


def instance_boxes(lm: np.ndarray, value: int, inst: np.ndarray, min_area: int, max_outside: float):
    """Boxes of `value` on a slice, one per instance (inst: instance id per pixel, 0 = none). The 2D components of the
    value are grouped by the instance most of their pixels belong to (a component without instance pixels is its own
    instance); an instance is boxed around its largest component when that holds >= 1 - max_outside of the instance's
    pixels on the slice and >= min_area px. Returns (boxes largest first, 'ok'), ([], 'absent') or (None, reason)."""
    comp, k = ndimage.label(lm == value, structure=EIGHT)
    if not k:
        return [], "absent"
    sizes = np.bincount(comp.ravel())
    groups: dict[int, list[tuple[int, int]]] = {}
    for i, sl in enumerate(ndimage.find_objects(comp), start=1):
        if sl is None:
            continue
        ids = inst[sl][comp[sl] == i]
        ids = ids[ids > 0]
        key = int(np.bincount(ids).argmax()) if ids.size else -i
        groups.setdefault(key, []).append((int(sizes[i]), i))
    boxes = []
    for parts in groups.values():
        parts.sort(key=lambda t: -t[0])
        size, i = parts[0]
        if size < (1.0 - max_outside) * sum(p[0] for p in parts):
            return None, "split_instance"
        if size < min_area:
            return None, "small_instance"
        boxes.append(_bbox(comp == i))
    boxes.sort(key=lambda b: (-(b[2] * b[3]), b[1], b[0]))
    return boxes, "ok"


def single_box(lm: np.ndarray, value: int, region_values: list[int], min_area: int, max_outside: float):
    """One box for a class that is a single object on the slice (liver, aorta). Its pixels are grouped by the 2D
    components of the region of region_values (the class alone when empty); the group holding the most pixels must hold
    >= 1 - max_outside of them and >= min_area px, and the box spans that group's pixels of the class.
    Returns (box, 'ok'), (None, 'absent') or (None, reason)."""
    px = lm == value
    total = int(px.sum())
    if not total:
        return None, "absent"
    region = np.isin(lm, list(region_values)) | px if region_values else px
    comp, k = ndimage.label(region, structure=EIGHT)
    counts = np.bincount(comp[px], minlength=k + 1)
    best = int(counts[1:].argmax()) + 1
    if counts[best] < (1.0 - max_outside) * total:
        return None, "split_instance"
    if counts[best] < min_area:
        return None, "small_instance"
    return _bbox(px & (comp == best)), "ok"


def window_for(seed_key: str, patient: str, z: float, windows: list[list[float]]) -> tuple[float, float]:
    c, w = random.Random(f"{seed_key}::{patient}::{z:.2f}").choice(windows)
    return float(c), float(w)


def slice_png(out_dir: Path, patient: str, z: float, window: tuple[float, float], source: str) -> Path:
    """Rendered slice path; `source` (the CT instance's relpath) is hashed into the name, so a slice rendered from
    another instance (e.g. another acquisition after a change) never reuses this file."""
    key = hashlib.sha1(source.encode()).hexdigest()[:8]
    return out_dir / patient / f"{patient}_z{z:+08.2f}_{key}_c{window[0]:g}_w{window[1]:g}.png"


def _write_png(arr: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.{os.getpid()}.tmp.png")
    Image.fromarray(arr).save(tmp)
    os.replace(tmp, path)


def _square(arr: np.ndarray, row_sp: float, col_sp: float, nearest: bool) -> np.ndarray:
    t = min(row_sp, col_sp)
    shape = (max(1, round(arr.shape[0] * row_sp / t)), max(1, round(arr.shape[1] * col_sp / t)))
    if shape == arr.shape:
        return arr
    if nearest:
        return np.asarray(Image.fromarray(arr.astype(np.int32)).resize(shape[::-1], Image.NEAREST)).astype(arr.dtype)
    return np.asarray(Image.fromarray(arr).resize(shape[::-1], Image.BILINEAR))


# ---- per-patient worker ---------------------------------------------------------------------------------------------
def _index_ct(pdir: Path, stats: Counter) -> tuple[list[Path], dict[str, dict]]:
    """(SEG files, {SOPInstanceUID: header facts}) of a patient folder; series without a .done marker are skipped."""
    import pydicom
    segs, inst = [], {}
    for sdir in sorted(d for d in pdir.iterdir() if d.is_dir()):
        if not (sdir / ".done").exists():
            stats["skip:series_download_incomplete"] += 1
            continue
        files = sorted(sdir.glob("*.dcm"))
        if not files:
            continue
        first = pydicom.dcmread(files[0], stop_before_pixels=True, specific_tags=["Modality"])
        if first.Modality == "SEG":
            segs += files
            continue
        if first.Modality != "CT":
            stats[f"series_other_modality:{first.Modality}"] += 1
            continue
        for f in files:
            d = pydicom.dcmread(f, stop_before_pixels=True, specific_tags=CT_TAGS)
            if str(d.get("SeriesInstanceUID", "")) != sdir.name:
                stats["skip:ct_series_uid_differs_from_folder"] += 1
                continue
            inst[str(d.SOPInstanceUID)] = {
                "file": f, "series": sdir.name, "acq": f"{sdir.name}#{d.get('AcquisitionNumber', '')}",
                "ipp": np.array([float(v) for v in d.ImagePositionPatient]),
                "iop": np.array([float(v) for v in d.ImageOrientationPatient]),
                "spacing": (float(d.PixelSpacing[0]), float(d.PixelSpacing[1])), "rows": int(d.Rows),
                "cols": int(d.Columns)}
    return segs, inst


def _hu(path: Path) -> np.ndarray:
    import pydicom
    ds = pydicom.dcmread(path)
    return ds.pixel_array.astype(np.float32) * float(ds.get("RescaleSlope", 1) or 1) + \
        float(ds.get("RescaleIntercept", 0) or 0)


def _vessel_contrast(acq: str, positions: list[dict], vessel: int, reference: int, step: int = 2) -> float:
    """Median HU under the vessel label minus median HU under the reference label, over every `step`-th position that
    has an instance of `acq` (label maps already in that instance's grid)."""
    ves, ref = [], []
    for p in [p for p in positions if acq in p["by_acq"]][::step]:
        hu = _hu(p["by_acq"][acq]["file"])
        lm = p["lm"]
        if hu.shape != lm.shape:
            continue
        ves.append(hu[lm == vessel])
        ref.append(hu[lm == reference])
    v, r = np.concatenate(ves) if ves else np.zeros(0), np.concatenate(ref) if ref else np.zeros(0)
    return float(np.median(v) - np.median(r)) if v.size and r.size else float("nan")


def process_patient(job: dict) -> tuple[list[dict], dict]:
    """Resolve, clean, select and render the slices of one patient (runs in a worker process)."""
    p, stats, pid = job["params"], Counter(), job["patient"]
    segs, inst = _index_ct(Path(job["dir"]), stats)
    if len(segs) != 1:
        stats["skip:not_one_seg_file"] += 1
        return [], dict(stats)
    ds, seg_names, seg_labels, frames = read_seg(segs[0], p["segment_label_attr"])
    if str(ds.get("PatientID", "")) != pid:
        stats["skip:seg_patient_differs_from_folder"] += 1
        return [], dict(stats)
    for n, name in seg_names.items():
        if seg_labels.get(n) != name:
            stats["segment_label_differs_from_attr"] += 1
    rows, cols = int(ds.Rows), int(ds.Columns)
    px = ds.pixel_array
    if px.ndim == 2:                                # a single-frame SEG decodes to rows x cols
        px = px[None]
    seg_value: dict[int, int] = {}
    for n, name in seg_names.items():
        if name in p["segment_map"]:
            native = p["segment_map"][name]
            seg_value[n] = DROPPED if native is None else p["value_of"][native]
            continue
        if any(px[f["index"]].any() for f in frames if f["segment"] == n):
            stats["skip:unmapped_segment"] += 1
            return [], dict(stats)
        seg_value[n] = 0
    # frame positions (the annotated grid), sorted along z
    by_pos: dict[float, list[dict]] = defaultdict(list)
    for f in frames:
        if np.abs(f["iop"] - frames[0]["iop"]).max() > 1e-4:
            stats["skip:seg_orientation_varies"] += 1
            return [], dict(stats)
        by_pos[round(float(f["ipp"][2]), 2)].append(f)
    zs = sorted(by_pos)
    positions = []
    coverage: dict[str, set] = defaultdict(set)
    for z in zs:
        fs = by_pos[z]
        cited = {u for f in fs for u in f["sources"] if u in inst}
        cands = []
        for u in sorted(cited):
            c = inst[u]
            if (c["rows"], c["cols"]) != (rows, cols):
                continue
            fl = grid_map((fs[0]["ipp"], fs[0]["iop"], fs[0]["spacing"]), (c["ipp"], c["iop"], c["spacing"]),
                          rows, cols, p["xy_tol_mm"], p["max_shift_mm"])
            if fl is None:
                stats["cited_instance_grid_mismatch"] += 1
                continue
            cands.append((u, float(c["ipp"][2]), fl))
        best = closest_sources(z, [(u, cz) for u, cz, _ in cands], p["z_tol_mm"])
        flips = {u: fl for u, _, fl in cands}
        by_acq = {}
        for u in best:
            a = inst[u]["acq"]
            if a in by_acq:                       # two instances of one acquisition at one position: ambiguous
                by_acq[a] = None
            else:
                by_acq[a] = {"uid": u, "file": inst[u]["file"], "flips": flips[u]}
        for a, v in by_acq.items():
            if v is not None:
                coverage[a].add(z)
        positions.append({"z": z, "frames": fs, "by_acq": {a: v for a, v in by_acq.items() if v is not None},
                          "cited": bool(cited)})
    stats["frame_positions"] += len(zs)
    if not any(pos["cited"] for pos in positions):
        stats["skip:no_cited_instance_fetched"] += 1
        return [], dict(stats)
    cand = acquisition_candidates(coverage)
    if not cand:
        stats["skip:no_cited_instance_on_grid"] += 1
        return [], dict(stats)

    def label_map(pos: dict, fl: tuple) -> tuple[np.ndarray | None, str]:
        """Label map of one position carried onto the CT pixel grid (fl: grid_map result), or (None, reason)."""
        lm = np.zeros((rows, cols), np.uint8)
        for f in pos["frames"]:
            v = seg_value.get(f["segment"], 0)
            if not v:
                continue
            m, lost = place(px[f["index"]] > 0, fl)
            if lost:
                return None, "labels_outside_ct_grid"
            if (lm[m] > 0).any():
                return None, "overlapping_segments"
            lm[m] = v
        return lm, "ok"
    if len(cand) > 1:
        tb = p["tie_break"]
        contrast = {}
        for a in cand:
            pos_a = []
            for pos in positions:
                if a in pos["by_acq"]:
                    lm, _ = label_map(pos, pos["by_acq"][a]["flips"])
                    if lm is not None:
                        pos_a.append({"by_acq": pos["by_acq"], "lm": lm})
            contrast[a] = _vessel_contrast(a, pos_a, tb["vessel"], tb["reference"])
        acq = break_tie(contrast, tb["min_margin_hu"])
        stats[f"acquisition_tie:{len(cand)}"] += 1
        if acq is None:
            stats["skip:ambiguous_acquisition"] += 1
            return [], dict(stats)
        stats["acquisition_chosen_by_vessel_contrast"] += 1
    else:
        acq = cand[0]
    if len(coverage[acq]) < p["min_coverage"] * len(positions):
        stats["skip:acquisition_covers_too_few_positions"] += 1
        return [], dict(stats)
    # label volume over the whole frame grid, in the chosen acquisition's pixel grid
    maps = {pos["by_acq"][acq]["flips"] for pos in positions if acq in pos["by_acq"]}
    if len(maps) != 1:
        stats["skip:flips_vary_within_acquisition"] += 1
        return [], dict(stats)
    fl_acq = maps.pop()
    if fl_acq[2] or fl_acq[3]:
        stats[f"grid_shift_px:{fl_acq[2]},{fl_acq[3]}"] += 1
    vol = np.zeros((len(positions), rows, cols), np.uint8)
    usable = np.zeros(len(positions), bool)
    for k, pos in enumerate(positions):
        lm, why = label_map(pos, fl_acq)
        if lm is None:
            stats[f"slices_with_{why}"] += 1
            continue
        vol[k] = lm
        if acq not in pos["by_acq"]:
            stats["frame_positions_without_instance_of_acquisition"] += 1
            continue
        if (lm == DROPPED).any():
            stats["slices_with_dropped_segment"] += 1
            continue
        usable[k] = True
    first = next(pos["by_acq"][acq] for pos in positions if acq in pos["by_acq"])
    ct0 = inst[first["uid"]]
    disp = display_flips(ct0["iop"])
    if disp is None:
        stats["skip:non_axial_ct"] += 1
        return [], dict(stats)
    vol[vol == DROPPED] = 0
    zs_arr = np.array([pos["z"] for pos in positions])
    dz = float(np.median(np.diff(zs_arr))) if len(zs_arr) > 1 else 2.5
    row_sp, col_sp = ct0["spacing"]
    vox_mm3, px_mm2 = row_sp * col_sp * dz, row_sp * col_sp
    vol, absorbed = absorb_small_3d(vol, {v: math.ceil(mm3 / vox_mm3) for v, mm3 in p["instance_min_mm3"].items()})
    for v, k in absorbed.items():
        stats[f"components_absorbed_3d:{p['names'][v]}"] += k
    inst3d = {v: ndimage.label(vol == v, structure=CUBE)[0] for v in p["instance_classes"]}
    areas = {v: (vol == v).sum(axis=(1, 2)) for v in p["emitted"]}
    plan = [(p["value_of"][n], p["class_min_mm2"][n] / px_mm2, p["slices_per_class"][n]) for n in p["class_priority"]]
    chosen = select_slices(areas, usable, plan, p["min_gap_mm"] / dz)
    out = []
    for k in chosen:
        pos = positions[k]
        meta = pos["by_acq"][acq]
        lm = vol[k].copy()
        for v in list(p["names"]):
            if v not in p["emitted"] and v not in p["held_out"]:
                lm[lm == v] = 0
        present = []
        for v in p["emitted"]:
            n_px = int((lm == v).sum())
            if n_px and n_px < p["mask_min_px"]:
                lm[lm == v] = 0
                stats[f"class_dropped_below_mask_min_px:{p['names'][v]}"] += 1
            elif n_px:
                present.append(v)
        if not present:
            stats["skip:empty_slice"] += 1
            continue
        hu = _hu(meta["file"])
        if hu.shape != lm.shape:
            stats["skip:pixel_shape_differs"] += 1
            continue
        if disp[0]:
            hu, lm = hu[::-1], lm[::-1]
        if disp[1]:
            hu, lm = hu[:, ::-1], lm[:, ::-1]
        win = window_for(p["seed_key"], pid, pos["z"], p["windows"])
        img8 = (np.clip((hu - (win[0] - win[1] / 2)) / win[1], 0, 1) * 255).round().astype(np.uint8)
        img8 = _square(np.ascontiguousarray(img8), row_sp, col_sp, nearest=False)
        lm = _square(np.ascontiguousarray(lm), row_sp, col_sp, nearest=True)
        rel = Path(meta["file"]).relative_to(Path(job["raw"])).as_posix()
        ipath = slice_png(Path(job["out_dir"]), pid, pos["z"], win, rel)
        if not ipath.exists():
            _write_png(img8, ipath)
            stats["slice_pngs_written"] += 1
        boxes, box_labels = [], []
        for v in p["box_values"]:
            if v not in present:
                continue
            if v in p["single_values"]:
                b, why = single_box(lm, v, p["region_values"].get(v, []), p["box_min_area"], p["max_outside"])
                b = [b] if b is not None else None
            else:
                il = inst3d[v][k]
                if disp[0]:
                    il = il[::-1]
                if disp[1]:
                    il = il[:, ::-1]
                il = _square(np.ascontiguousarray(il), row_sp, col_sp, nearest=True)
                b, why = instance_boxes(lm, v, il, p["box_min_area"], p["max_outside"])
            if b is None:
                stats[f"slices_without_box:{p['names'][v]}:{why}"] += 1
                continue
            boxes += b
            box_labels += [p["names"][v]] * len(b)
        mpath = Path(job["mask_dir"]) / pid / f"{pid}_z{pos['z']:+08.2f}.png"
        _write_png(lm.astype(np.uint8), mpath)
        names = sorted(p["names"][v] for v in present)
        out.append({"image": str(ipath), "mask": str(mpath), "relpath": rel,
                    "mask_values": {str(v): p["names"][v] for v in present}, "mask_labels": names, "labels": names,
                    "boxes": boxes, "box_labels": box_labels, "size": [int(lm.shape[1]), int(lm.shape[0])],
                    "ct_window": list(win), "z_mm": pos["z"], "series_uid": inst[meta["uid"]]["series"],
                    "acquisition": acq.split("#", 1)[1]})
        for v in present:
            stats[f"slices_with:{p['names'][v]}"] += 1
    stats["patients_with_records" if out else "patients_without_records"] += 1
    return out, dict(stats)


def _run(jobs: list[dict], workers: int):
    """(job, process_patient(job)) in job order; at most 2 x workers patients in flight, the rest cancelled on early
    exit."""
    if workers <= 1:
        for job in jobs:
            yield job, process_patient(job)
        return
    ex = ProcessPoolExecutor(max_workers=workers)
    try:
        it = iter(jobs)
        pending = deque((job, ex.submit(process_patient, job)) for job in itertools.islice(it, 2 * workers))
        while pending:
            job, fut = pending.popleft()
            res = fut.result()
            nxt = next(it, None)
            if nxt is not None:
                pending.append((nxt, ex.submit(process_patient, nxt)))
            yield job, res
    finally:
        ex.shutdown(wait=True, cancel_futures=True)


# ---- entry point ----------------------------------------------------------------------------------------------------
def _params(ctx: Context) -> dict:
    a = ctx.args
    natives = [lab["native"] for lab in ctx.entry["labels"]]
    value_of = {n: i + 1 for i, n in enumerate(natives)}
    names = {i + 1: n for i, n in enumerate(natives)}
    smap = dict(a.get("segment_map") or {})
    bad = {v for v in smap.values() if v is not None and v not in value_of}
    if not smap or bad:
        raise AdapterError(f"hcc_tace_seg: segment_map must map segment names to registry natives or null; unknown {bad}")
    held = set(a.get("hold_out_classes") or [])
    for key, vals in (("hold_out_classes", held), ("box_classes", a.get("box_classes") or []),
                      ("single_box_classes", a.get("single_box_classes") or []),
                      ("class_priority", a.get("class_priority") or [])):
        unknown = set(vals) - set(natives)
        if unknown:
            raise AdapterError(f"hcc_tace_seg: adapter_args.{key} names unknown classes {sorted(unknown)}")
    emitted = [n for n in natives if n not in held]
    if set(a.get("class_priority") or []) - set(emitted) or set(a.get("box_classes") or []) & held:
        raise AdapterError("hcc_tace_seg: held-out classes cannot be in class_priority or box_classes")
    tb = a.get("acquisition_tie_break") or {}
    if tb.get("vessel") not in value_of or tb.get("reference") not in value_of:
        raise AdapterError("hcc_tace_seg: acquisition_tie_break needs vessel and reference natives")
    imm = a.get("instance_min_mm3") or {}
    plan_keys = ("class_priority", "slices_per_class", "class_min_mm2")
    prio = list(a.get("class_priority") or [])
    for key in plan_keys[1:]:
        if set(a.get(key) or {}) != set(prio):
            raise AdapterError(f"hcc_tace_seg: adapter_args.{key} must name exactly the class_priority classes")
    windows = [[float(c), float(w)] for c, w in a.get("ct_windows") or [[50, 350], [40, 400]]]
    if any(w <= 0 for _, w in windows):
        raise AdapterError("hcc_tace_seg: ct_windows need width > 0")
    return {"segment_label_attr": a.get("segment_label_attr", "SegmentLabel"), "segment_map": smap,
            "value_of": value_of, "names": names, "emitted": [value_of[n] for n in emitted],
            "held_out": [value_of[n] for n in held],
            "box_values": [value_of[n] for n in a.get("box_classes") or []],
            "single_values": {value_of[n] for n in a.get("single_box_classes") or []},
            "region_values": {value_of[n]: [value_of[r] for r in rs]
                              for n, rs in (a.get("region_classes") or {}).items()},
            "instance_classes": [value_of[n] for n in a.get("box_classes") or []
                                 if n not in (a.get("single_box_classes") or [])],
            "instance_min_mm3": {value_of[n]: float(v) for n, v in imm.items()},
            "tie_break": {"vessel": value_of[tb["vessel"]], "reference": value_of[tb["reference"]],
                          "min_margin_hu": float(tb.get("min_margin_hu", 25))},
            "z_tol_mm": float(a.get("z_tol_mm", 1.25)), "xy_tol_mm": float(a.get("xy_tol_mm", 0.05)),
            "max_shift_mm": float(a.get("max_grid_shift_mm", 0.0)),
            "min_coverage": float(a.get("min_coverage_frac", 0.9)),
            "class_priority": prio, "slices_per_class": {n: int(k) for n, k in (a.get("slices_per_class") or {}).items()},
            "class_min_mm2": {n: float(k) for n, k in (a.get("class_min_mm2") or {}).items()},
            "min_gap_mm": float(a.get("min_gap_mm", 5.0)), "mask_min_px": int(a.get("mask_min_px", 16)),
            "box_min_area": int(a.get("box_min_area", 50)), "max_outside": float(a.get("max_outside_frac", 0.1)),
            "windows": windows, "seed_key": (ctx.entry.get("source") or {}).get("download_group") or ctx.entry["id"]}


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    if not ctx.usable("train"):                    # no official split: every patient is train/val
        return
    params = _params(ctx)
    root = ctx.raw / a.get("root", "_fetch/tcia")
    assert_not_quarantined(root)
    if not root.is_dir():
        raise AdapterError(f"hcc_tace_seg: missing {root}")
    excluded = set(a.get("exclude_patients") or [])
    jobs = []
    for pdir in sorted(root.glob(a.get("patient_glob", "HCC_[0-9][0-9][0-9]"))):
        if not pdir.is_dir() or not PATIENT.match(pdir.name):
            continue
        if pdir.name in excluded:                  # decided from the folder name, before any file is read
            ctx.stats["skip:excluded_patient"] += 1
            continue
        jobs.append({"patient": pdir.name, "dir": str(pdir), "raw": str(ctx.raw), "params": params,
                     "out_dir": str(ctx.raw / "_derived" / "slices"),
                     "mask_dir": str(ctx.raw / "_derived" / "masks" / ctx.entry["id"])})
    workers = max(1, min(MAX_WORKERS, int(a.get("workers", MAX_WORKERS))))
    ns = a.get("holdout_namespace")
    for job, (slices, st) in _run(jobs, workers):
        ctx.stats.update(st)
        pid = job["patient"]
        side = Context({"id": ns}, ctx.raw, ctx.work, a).assign(pid) if ns else ctx.assign(pid)
        for s in slices:
            image, rel = Path(s.pop("image")), s.pop("relpath")
            rec = ctx.record(image, rel, "train", group_override=pid, count=None, **s)
            rec["split"] = side
            yield rec
