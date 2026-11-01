"""Prostate-Anatomical-Edge-Cases adapter (registry entry prostate_aec_anatomy; download_group prostate_aec).

Layout (verified 2026-10-19 on all 131 patients) under <raw> = /home/prachh/work/mmbu/raw/prostate_aec, adapter_args.root
'_fetch/tcia':
  Prostate-AEC-NNN/<SeriesInstanceUID>/   one CT series (NNNNNNNN.dcm, one file per axial slice; the names are the NBIA
      download order, so slices are ordered by ImagePositionPatient along the slice normal) and one RTSTRUCT series
      (one file) per patient, each with the fetcher's .done marker ({"PatientID", "SeriesDescription", "Modality",
      "ImageCount"}) and the NBIA LICENSE file. _manifests/ (the .tcia manifest) is never read.
  CT: HFS, ImageOrientationPatient [1,0,0,0,1,0], 512 x 512 (112 series) or 1024 x 1024 (19), square pixels, slices
      1 / 2 / 3 mm apart, uncompressed, RescaleSlope 1 / RescaleIntercept -1000.
Pairing: a patient is used only with exactly one finished CT and one finished RTSTRUCT series, and only when the
structure set's ReferencedFrameOfReferenceSequence > RTReferencedStudySequence > RTReferencedSeriesSequence names
exactly that CT series and its ROIs name the CT's FrameOfReferenceUID (stats skip:... otherwise; all 131 pass).

Labels: StructureSetROISequence ROIName is the registry native verbatim (adapter_args.mask_values {pixel value:
native}); an ROI is never renamed, merged or split. An ROIName that is neither a native nor listed in
adapter_args.ignore_rois is counted as unknown_label:<name>, which fails the adapter check until it is reviewed.
An ROI without contours is simply absent for that patient (stats roi_without_contours:<name>).
Contours: only CLOSED_PLANAR contours define areas (other types are counted and ignored). A contour lies on the CT
slice its ContourImageSequence names when all its points are within z_tol_frac x the slice spacing of that slice's
plane (along the slice normal); without a usable reference it goes to the slice whose plane holds it. A contour that is
not planar or off every slice plane drops the whole patient (skip:contour_...).
Rasterisation: contour points (patient LPS mm) -> continuous pixel coordinates of the output grid (pixel centres at
integers) via ImagePositionPatient, ImageOrientationPatient and PixelSpacing; all contours of one ROI on one slice are
filled together by the even-odd rule at pixel centres, so a contour nested in another is a hole (e.g. Prostate-AEC-023:
the Bladder ROI has a hole where the intravesical prostate is contoured). Then 8-connected pieces smaller than
speck_area px are removed and enclosed holes smaller than speck_area px are filled (the planning system left
degenerate 4-point contours of about 0 mm2). Slices larger than max_side are reduced by an integer factor (HU block
mean; contours are rasterised directly on the reduced grid).
Per patient and ROI checks (on every contoured slice, before sampling); a failing ROI is dropped for the whole patient
(stats roi_dropped:<reason>:<ROI>:<patient>, and the records carry rois_dropped):
  metal       for the ROIs in metal_check_rois (the femoral heads): an ROI is a hip prosthesis, not a femoral head,
              when >= metal_max_frac of its pixels exceed metal_hu HU (the ROI encloses the implant), or when >=
              metal_hole_cc cm3 of metal lies in its holes (the ROI wraps the implant, which the planner cut out).
  extent      the ROI's z extent exceeds max_extent_mm[ROI] (a femoral-head ROI drawn down the femoral shaft).
  laterality  DICOM LPS: +x is the patient's left, so the Femur_Head_L centroid must have a larger x than the
              Femur_Head_R centroid; otherwise both femoral-head ROIs are dropped.
Overlaps: pixels shared by each pair of ROIs are counted (stats overlap_px:<a>&<b>, with roi_px:<name> per ROI).
Label map: ROIs are painted in adapter_args.paint_order (largest first), so a smaller structure keeps the pixels it
shares with a larger one. Boxes come from each ROI's own mask (before painting): one box per ROI and slice, around its
largest 8-connected piece when that piece holds >= 1 - max_outside_frac of the ROI's pixels on the slice and >=
box_min_area px; otherwise the ROI has no box on that slice (mask only; e.g. a femoral head cut apart from its greater
trochanter), so a label's boxes always cover the whole structure and detection never holds two boxes for one organ.
count is None.
Label band (coordinator decision 2026-10-24): an ROI listed in adapter_args.label_band_mm (the femoral heads, 50 mm) is
labelled only on the slices whose patient z (LPS, + = superior) lies at most that many mm below the ROI's superior
extent (the highest slice its rasterised contours reach, before the per-ROI checks). Below the band the ROI stays
unlabelled on the slice: no label, no label-map pixels, no box (records list it in rois_below_band), and it is not
sampled there. The per-ROI checks below still see the whole ROI. Stats band_slices_in / band_slices_out:<ROI> count
every contoured slice of a kept ROI, slices_below_band:<ROI> the chosen slices where it stays unlabelled.
Slices: per ROI in class_priority order, the candidate slices are those with >= class_min_mm2 of it (inside its label
band), and slices_per_class of them are taken at the centres of equal parts of the candidate list; a pick is skipped
when an already chosen slice closer than min_gap_mm shows the ROI with >= class_min_mm2. Every kept ROI present on a
chosen slice (inside its label band) is labelled.
Display: radiological convention from ImageOrientationPatient (anterior up, patient right on the viewer's left):
rows running toward the patient's right (row cosine x < 0) are flipped left-right, columns running toward anterior
(column cosine y < 0) up-down, whatever PatientPosition says; masks and boxes follow the image. Non-axial series are
skipped. Window: HU = pixel x RescaleSlope + RescaleIntercept, one of ct_windows per slice, drawn with a generator
seeded by (download group, patient, SOPInstanceUID). Slice PNGs are written once by atomic rename to
<raw>/_derived/slices/<PatientID>/<file stem>_c<center>_w<width>[_fx|_fy|_rot180][_d<factor>].png (delete that tree
after changing the rendering code); label maps are rewritten atomically on every run under
<raw>/_derived/masks/<entry id>/<PatientID>/.
Splits and groups: no official split (registry split.official none), so every patient is train/val; group = PatientID
(one CT per patient, so patient = case) and the holdout is core's group hash keyed by the download group, or by
adapter_args.holdout_namespace when set (for a future entry sharing these patients). Patients in exclude_patients are
skipped before any of their files is read. Patients are processed by a process pool (adapter_args.workers, capped at
6: the node is shared) and yielded in patient order.

Patient-level hash sweep (coordinator decision 2026-10-24; required before the group's raw files are released):
  uv run python -m data_engine.adapters.custom.prostate_aec --hash-sweep [--orientations all|displayed] [--workers 6]
For EVERY patient (exclude_patients is ignored) it renders every CT slice that carries a contour of any ROI (any
ROIName or contour type, before any check, band or sampling: the slices the contours' ContourImageSequence names plus
the slice nearest to each contour's plane), in every ct_window, exactly as the adapter renders a slice, and hashes it
with data_engine.decontam.hashing.hash_image on the candidate side (the Deduper's hashes). --orientations all (the
default) also hashes the 7 other flips / rotations of each rendering, since a benchmark builder may store a slice
transposed or mirrored. Every hash is matched with data_engine.decontam.index.RefIndex.match (the Deduper's rule)
against ALL reference sets in /home/prachh/work/mmbu/reference_hashes (refused when one that build_shards requires is
missing). Only counts are written (per patient: slices, images, hit images per orientation class and reference set,
the smallest long-hash distance), to /home/prachh/work/mmbu/logs/hash_sweep/<entry>_<time>.json. Every patient with any
hit is then listed by hand in adapter_args.exclude_patients, with the reason in exclude_reason.
"""
from __future__ import annotations

import itertools
import json
import math
import os
import random
import re
import time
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

MAX_WORKERS = 6
PATIENT = re.compile(r"^Prostate-AEC-\d{3}$")
CLOSED = "CLOSED_PLANAR"
AXIAL_MIN = 0.9                       # |row cosine x| and |column cosine y| of an axial slice
FOUR = ndimage.generate_binary_structure(2, 1)
BAND_EPS_MM = 1e-3                    # a slice exactly label_band_mm below the ROI's top is inside the band
REF_DIR = Path("/home/prachh/work/mmbu/reference_hashes")
SWEEP_DIR = Path("/home/prachh/work/mmbu/logs/hash_sweep")
ORIENTATIONS = ("displayed", "fx", "fy", "rot180", "transpose", "rot90", "rot270", "antitranspose")


# ---- series and structure set -----------------------------------------------------------------------------------
def patient_series(pdir: Path) -> tuple[dict[str, list[Path]], int]:
    """(Modality -> finished series directories of one patient, number of series directories without a .done marker),
    from the fetcher's markers."""
    out: dict[str, list[Path]] = {}
    unfinished = 0
    for d in sorted(p for p in pdir.iterdir() if p.is_dir()):
        marker = d / ".done"
        if not marker.exists():
            unfinished += 1
            continue
        out.setdefault(str(json.loads(marker.read_text()).get("Modality")), []).append(d)
    return out, unfinished


def read_structure_set(path: Path) -> dict:
    """RTSTRUCT file -> {"sop", "series" (referenced CT series UIDs), "rois" {number: ROIName}, "frames" {number: frame
    of reference UID}, "contours" {number: [{"type", "points" (N, 3) LPS mm, "sops" [referenced image UIDs]}]}}, or
    {"error": reason}."""
    import pydicom
    ds = pydicom.dcmread(path)
    if str(ds.get("Modality", "")) != "RTSTRUCT":
        return {"error": "not_rtstruct"}
    refs = [str(se.SeriesInstanceUID) for fr in ds.get("ReferencedFrameOfReferenceSequence", []) or []
            for st in fr.get("RTReferencedStudySequence", []) or [] for se in st.get("RTReferencedSeriesSequence", []) or []]
    rois, frames = {}, {}
    for r in ds.get("StructureSetROISequence", []) or []:
        rois[int(r.ROINumber)] = str(r.ROIName).strip()
        frames[int(r.ROINumber)] = str(r.get("ReferencedFrameOfReferenceUID", ""))
    contours: dict[int, list[dict]] = {}
    for rc in ds.get("ROIContourSequence", []) or []:
        lst = contours.setdefault(int(rc.ReferencedROINumber), [])
        for cs in rc.get("ContourSequence", []) or []:
            pts = np.asarray([float(v) for v in cs.ContourData], dtype=np.float64).reshape(-1, 3)
            sops = [str(x.ReferencedSOPInstanceUID) for x in cs.get("ContourImageSequence", []) or []]
            lst.append({"type": str(cs.get("ContourGeometricType", "")), "points": pts, "sops": sops})
    return {"sop": str(ds.get("SOPInstanceUID", "")), "series": refs, "rois": rois, "frames": frames,
            "contours": contours}


def ct_index(series_dir: Path) -> dict:
    """Header-only read of a CT series -> {"slices" sorted along the slice normal [{"file", "sop", "ipp", "pos",
    "slope", "intercept"}], "iop", "row_sp", "col_sp", "shape" (rows, columns), "frame", "spacing"} or {"error"}."""
    import pydicom
    slices, geo = [], None
    for p in sorted(series_dir.glob("*.dcm")):
        ds = pydicom.dcmread(p, stop_before_pixels=True)
        if str(ds.get("Modality", "")) != "CT":
            return {"error": "non_ct_file"}
        ipp, iop, ps = ds.get("ImagePositionPatient"), ds.get("ImageOrientationPatient"), ds.get("PixelSpacing")
        if not (ipp and iop and ps and len(ipp) == 3 and len(iop) == 6 and len(ps) == 2):
            return {"error": "slice_without_geometry"}
        if int(ds.get("SamplesPerPixel", 1) or 1) != 1 or str(ds.get("PhotometricInterpretation", "")) != "MONOCHROME2":
            return {"error": "not_monochrome2"}
        g = (tuple(round(float(x), 4) for x in iop), round(float(ps[0]), 5), round(float(ps[1]), 5),
             int(ds.Rows), int(ds.Columns), str(ds.get("FrameOfReferenceUID", "")))
        if geo is None:
            geo = g
        elif g != geo:
            return {"error": "mixed_geometry"}
        slices.append({"file": p.name, "sop": str(ds.SOPInstanceUID), "ipp": [float(x) for x in ipp],
                       "slope": float(ds.get("RescaleSlope", 1) or 1),
                       "intercept": float(ds.get("RescaleIntercept", 0) or 0)})
    if not slices:
        return {"error": "no_slices"}
    normal = slice_normal(geo[0])
    for s in slices:
        s["pos"] = float(np.dot(s["ipp"], normal))
    slices.sort(key=lambda s: (s["pos"], s["file"]))
    gaps = np.diff([s["pos"] for s in slices])
    if gaps.size and float(gaps.min()) < 1e-3:
        return {"error": "duplicate_slice_position"}
    return {"slices": slices, "iop": list(geo[0]), "row_sp": geo[1], "col_sp": geo[2], "shape": (geo[3], geo[4]),
            "frame": geo[5], "spacing": float(np.median(gaps)) if gaps.size else 1.0}


# ---- geometry -----------------------------------------------------------------------------------------------------
def slice_normal(iop) -> np.ndarray:
    v = np.asarray([float(x) for x in iop], float)
    return np.cross(v[:3], v[3:])


def place_contour(points: np.ndarray, normal: np.ndarray, positions: np.ndarray, sop_index: dict[str, int],
                  sops: list[str], tol: float) -> tuple[int | None, str]:
    """(slice index, how) of a planar contour: the slice its ContourImageSequence names when every point lies within
    tol mm of that slice's plane ('sop'); without a usable reference, the slice whose plane holds every point
    ('position'). (None, reason) for a contour that is not planar, lies off every plane, or sits off its named slice."""
    d = points @ normal
    if float(d.max() - d.min()) > tol:
        return None, "not_planar"
    mid = float(d.mean())
    if sops and sops[0] in sop_index:
        k = sop_index[sops[0]]
        return (k, "sop") if abs(positions[k] - mid) <= tol else (None, "off_named_slice")
    k = int(np.argmin(np.abs(positions - mid)))
    return (k, "position") if abs(positions[k] - mid) <= tol else (None, "off_plane")


def to_pixels(points: np.ndarray, ipp, iop, row_sp: float, col_sp: float, factor: int = 1) -> np.ndarray:
    """(N, 3) patient LPS mm on one slice -> (N, 2) continuous (column, row) on the output grid, pixel centres at
    integers. DICOM: PixelSpacing = (row spacing along the column cosine, column spacing along the row cosine). With a
    reduction factor f, output pixel k covers input pixels f*k .. f*k + f - 1 (centre f*k + (f - 1) / 2)."""
    v = np.asarray([float(x) for x in iop], float)
    rel = points - np.asarray(ipp, float)
    col = rel @ v[:3] / col_sp
    row = rel @ v[3:] / row_sp
    off = (factor - 1) / 2.0
    return np.stack([(col - off) / factor, (row - off) / factor], axis=1)


def pixel_x_mm(col: float, row: float, ipp, iop, row_sp: float, col_sp: float, factor: int = 1) -> float:
    """Patient x (LPS, + = patient left) of a continuous output-grid position (inverse of to_pixels)."""
    v = np.asarray([float(x) for x in iop], float)
    off = (factor - 1) / 2.0
    c, r = col * factor + off, row * factor + off
    return float(ipp[0] + c * col_sp * v[0] + r * row_sp * v[3])


def rasterize_even_odd(polygons: list[np.ndarray], shape: tuple[int, int]) -> np.ndarray:
    """HxW bool: pixels whose centre lies inside an odd number of the closed polygons ((N, 2) arrays of (column, row),
    pixel centres at integers). Even-odd over all polygons together, so a contour nested in another makes a hole; a
    pixel centre on a left/top edge is inside, on a right/bottom edge outside (no pixel is counted twice)."""
    h, w = shape
    toggle = np.zeros((h, w + 1), np.uint8)
    for poly in polygons:
        poly = np.asarray(poly, float)
        if len(poly) < 3:
            continue
        x0, y0 = poly[:, 0], poly[:, 1]
        x1, y1 = np.roll(x0, -1), np.roll(y0, -1)
        keep = y0 != y1
        x0, y0, x1, y1 = x0[keep], y0[keep], x1[keep], y1[keep]
        if not x0.size:
            continue
        r0 = np.clip(np.ceil(np.minimum(y0, y1)), 0, h).astype(np.int64)        # rows lo <= i < hi of each edge
        r1 = np.clip(np.ceil(np.maximum(y0, y1)), 0, h).astype(np.int64)
        n = r1 - r0
        if int(n.sum()) <= 0:
            continue
        e = np.repeat(np.arange(n.size), n)
        rows = np.arange(int(n.sum())) - np.repeat(np.cumsum(n) - n, n) + r0[e]
        xs = x0[e] + (rows - y0[e]) * (x1[e] - x0[e]) / (y1[e] - y0[e])
        cols = np.clip(np.ceil(xs), 0, w).astype(np.int64)
        np.bitwise_xor.at(toggle, (rows, cols), 1)
    return (np.cumsum(toggle, axis=1, dtype=np.int32)[:, :w] & 1).astype(bool)


def clean_mask(mask: np.ndarray, min_px: int) -> tuple[np.ndarray, int, int]:
    """Remove the 8-connected pieces smaller than min_px pixels and fill the enclosed (4-connected, not touching the
    border) background holes smaller than min_px. Returns (mask, pieces removed, holes filled)."""
    if min_px <= 1 or not mask.any():
        return mask, 0, 0
    lab, _ = ndimage.label(mask, structure=EIGHT)
    sizes = np.bincount(lab.ravel())
    small = np.flatnonzero(sizes < min_px)
    small = small[small > 0]
    out = mask & ~np.isin(lab, small) if small.size else mask.copy()
    bg, _ = ndimage.label(~out, structure=FOUR)
    border = set(np.unique(np.concatenate([bg[0], bg[-1], bg[:, 0], bg[:, -1]]))) - {0}
    hsz = np.bincount(bg.ravel())
    holes = [i for i in np.flatnonzero(hsz < min_px) if i > 0 and i not in border]
    if holes:
        out |= np.isin(bg, holes)
    return out, int(small.size), len(holes)


def display_flips(iop) -> tuple[bool, bool] | None:
    """(flip_x, flip_y) bringing a stored axial slice into radiological display (anterior up, patient right on the
    viewer's left), or None for a non-axial slice: rows running toward the patient's right (row cosine x < 0) are
    flipped left-right, columns running toward anterior (column cosine y < 0) up-down."""
    r, c = [float(x) for x in iop[:3]], [float(x) for x in iop[3:6]]
    if abs(r[0]) < AXIAL_MIN or abs(c[1]) < AXIAL_MIN:
        return None
    return r[0] < 0, c[1] < 0


def display_tag(flip_x: bool, flip_y: bool) -> str:
    return {(False, False): "", (True, False): "_fx", (False, True): "_fy", (True, True): "_rot180"}[(flip_x, flip_y)]


def flip(a: np.ndarray, flip_x: bool, flip_y: bool) -> np.ndarray:
    if flip_x:
        a = a[:, ::-1]
    if flip_y:
        a = a[::-1, :]
    return np.ascontiguousarray(a)


def reduce_factor(shape: tuple[int, int], max_side: int) -> int:
    """Smallest integer factor bringing the longest side to <= max_side (1 when it already fits)."""
    return max(1, math.ceil(max(shape) / max_side)) if max_side > 0 else 1


def block_mean(a: np.ndarray, f: int) -> np.ndarray:
    """Mean over f x f blocks (the image is cropped to a multiple of f; f = 1 returns it unchanged)."""
    if f <= 1:
        return a
    h, w = (a.shape[0] // f) * f, (a.shape[1] // f) * f
    return a[:h, :w].reshape(h // f, f, w // f, f).mean(axis=(1, 3))


def slice_hu(path: Path, s: dict, f: int) -> np.ndarray:
    """One stored CT slice in HU (pixel x RescaleSlope + RescaleIntercept), reduced by f (HU block mean), float32."""
    import pydicom
    a = pydicom.dcmread(path).pixel_array.astype(np.float32)
    return block_mean(a * s["slope"] + s["intercept"], f).astype(np.float32)


def window_u8(hu: np.ndarray, win) -> np.ndarray:
    """HU -> 8-bit grey with window [center, width] (the stored orientation; flip() brings it into display)."""
    c, w = float(win[0]), float(win[1])
    return (np.clip((hu - (c - w / 2)) / w, 0, 1) * 255).round().astype(np.uint8)


def orient(a: np.ndarray, name: str) -> np.ndarray:
    """One of the 8 flips / rotations of a 2-D array (ORIENTATIONS; 'displayed' returns it unchanged)."""
    if name not in ORIENTATIONS:
        raise ValueError(f"unknown orientation {name!r}")
    out = {"displayed": a, "fx": a[:, ::-1], "fy": a[::-1, :], "rot180": a[::-1, ::-1], "transpose": a.T,
           "rot90": np.rot90(a, 1), "rot270": np.rot90(a, 3), "antitranspose": np.rot90(a, 2).T}[name]
    return np.ascontiguousarray(out)


# ---- per-ROI checks ------------------------------------------------------------------------------------------------
def is_prosthesis(metal_in_px: int, roi_px: int, metal_hole_cc: float, max_frac: float, hole_cc: float) -> bool:
    """A femoral-head ROI that is really a hip implant: >= max_frac of its pixels are metal (it encloses the implant), or
    >= hole_cc cm3 of metal sits in its holes (it wraps the implant, which the planner cut out)."""
    return (roi_px > 0 and metal_in_px / roi_px >= max_frac) or metal_hole_cc >= hole_cc


def laterality_ok(x_left: float | None, x_right: float | None) -> bool | None:
    """LPS: +x is the patient's left, so Femur_Head_L must lie at a larger x than Femur_Head_R. None when one is absent."""
    if x_left is None or x_right is None:
        return None
    return x_left > x_right


def label_band(z: np.ndarray, present: np.ndarray, band_mm: float) -> np.ndarray:
    """Per slice: True where an ROI may be labelled, i.e. the slice lies at most band_mm below the ROI's superior extent.
    z: patient z (LPS, + = superior) of each slice, in any slice order; present: the slices showing the ROI. All False
    when the ROI is absent."""
    z, present = np.asarray(z, float), np.asarray(present, bool)
    if not present.any():
        return np.zeros(z.shape, bool)
    return float(z[present].max()) - z <= band_mm + BAND_EPS_MM


# ---- slice selection and boxes ------------------------------------------------------------------------------------
def even_picks(cands: list[int], n: int) -> list[int]:
    """n items at the centres of n equal parts of `cands` (all of them when there are at most n)."""
    m = len(cands)
    if n <= 0 or m == 0:
        return []
    if m <= n:
        return list(cands)
    return [cands[int((j + 0.5) * m / n)] for j in range(n)]


def select_slices(areas: dict[str, np.ndarray], plan: list[tuple[str, float, int]], gap: float) -> list[int]:
    """Slices of one patient. areas: ROI -> pixels per slice; plan: [(ROI, min px, n), ...] in priority order. Per ROI,
    n targets are spread evenly (even_picks) over the slices with >= min px of it; a target is skipped when an already
    chosen slice closer than `gap` slices shows the ROI with >= min px."""
    chosen: list[int] = []
    for name, min_px, n in plan:
        a = areas.get(name)
        if a is None:
            continue
        for t in even_picks([int(z) for z in np.flatnonzero(a >= min_px)], n):
            if any(abs(c - t) < gap and a[c] >= min_px for c in chosen):
                continue
            chosen.append(t)
    return sorted(set(chosen))


def structure_box(mask: np.ndarray, min_area: int, max_outside: float) -> tuple[list[float] | None, str]:
    """One box per ROI and slice (an ROI is one organ): around its largest 8-connected piece when that piece holds
    >= 1 - max_outside of the ROI's pixels on the slice and >= min_area px. Returns ([x, y, w, h], 'ok') or (None,
    'absent' | 'split' | 'small')."""
    lab, n = ndimage.label(mask, structure=EIGHT)
    if not n:
        return None, "absent"
    sizes = np.bincount(lab.ravel())[1:]
    i = int(np.argmax(sizes))
    if sizes[i] < (1.0 - max_outside) * float(sizes.sum()):
        return None, "split"
    if sizes[i] < min_area:
        return None, "small"
    ys, xs = ndimage.find_objects(lab)[i]
    return [float(xs.start), float(ys.start), float(xs.stop - xs.start), float(ys.stop - ys.start)], "ok"


def window_for(seed_key: str, patient: str, sop: str, windows: list[list[float]]) -> tuple[float, float]:
    c, w = random.Random(f"{seed_key}::{patient}::{sop}").choice(windows)
    return float(c), float(w)


def _write_png(arr: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.{os.getpid()}.tmp.png")
    Image.fromarray(arr).save(tmp)
    os.replace(tmp, path)


# ---- per-patient worker -------------------------------------------------------------------------------------------
def _contour_polygons(rs: dict, ix: dict, p: dict, f: int, stats: Counter) -> dict | None:
    """Native ROI -> {slice index: [polygons on the output grid]}; None when a contour cannot be placed."""
    slices, normal = ix["slices"], slice_normal(ix["iop"])
    positions = np.array([s["pos"] for s in slices])
    sop_index = {s["sop"]: k for k, s in enumerate(slices)}
    tol = p["z_tol_frac"] * ix["spacing"]
    polys: dict[str, dict[int, list[np.ndarray]]] = {}
    seen: set[str] = set()
    for num, name in sorted(rs["rois"].items()):
        if name not in p["names"]:
            stats[f"roi_ignored:{name}" if name in p["ignore_rois"] else f"unknown_label:{name}"] += 1
            continue
        if name in seen:
            stats["skip:duplicate_roi_name"] += 1
            return None
        seen.add(name)
        cs = rs["contours"].get(num) or []
        if not cs:
            stats[f"roi_without_contours:{name}"] += 1
            continue
        per: dict[int, list[np.ndarray]] = {}
        for c in cs:
            if c["type"] != CLOSED:
                stats[f"contours_ignored:{c['type'] or 'no_type'}"] += 1
                continue
            k, how = place_contour(c["points"], normal, positions, sop_index, c["sops"], tol)
            if k is None:
                stats[f"skip:contour_{how}"] += 1
                return None
            stats[f"contours_placed_by:{how}"] += 1
            per.setdefault(k, []).append(to_pixels(c["points"], slices[k]["ipp"], ix["iop"], ix["row_sp"],
                                                   ix["col_sp"], f))
        if per:
            polys[name] = per
    return polys


def process_patient(job: dict) -> tuple[dict | None, dict]:
    """Checks, rasterised ROIs, sampled slices and their PNGs for one patient (runs in a worker process)."""
    p, stats, pid = job["params"], Counter(), job["patient"]
    rs = read_structure_set(Path(job["rtstruct"]))
    if "error" in rs:
        stats[f"skip:{rs['error']}"] += 1
        return None, dict(stats)
    if rs["series"] != [job["ct_uid"]]:
        stats["skip:rtstruct_references_other_series"] += 1
        return None, dict(stats)
    ix = ct_index(Path(job["ct_dir"]))
    if "error" in ix:
        stats[f"skip:ct_{ix['error']}"] += 1
        return None, dict(stats)
    if set(rs["frames"].values()) - {ix["frame"]}:
        stats["skip:frame_of_reference_differs"] += 1
        return None, dict(stats)
    flips = display_flips(ix["iop"])
    if flips is None:
        stats["skip:ct_not_axial"] += 1
        return None, dict(stats)
    if abs(ix["row_sp"] - ix["col_sp"]) > 1e-3:
        stats["skip:ct_pixels_not_square"] += 1
        return None, dict(stats)
    names, slices = p["names"], ix["slices"]
    f = reduce_factor(ix["shape"], p["max_side"])
    shape = (ix["shape"][0] // f, ix["shape"][1] // f)
    px_mm = ix["row_sp"] * f
    vox_cc = px_mm * px_mm * ix["spacing"] / 1000.0
    if f > 1:
        stats[f"ct_reduced_by:{f}"] += 1
    polys = _contour_polygons(rs, ix, p, f, stats)
    if polys is None:
        return None, dict(stats)
    if not polys:
        stats["skip:no_native_contours"] += 1
        return None, dict(stats)
    hu_cache: dict[int, np.ndarray] = {}

    def hu(k: int) -> np.ndarray:
        if k not in hu_cache:
            hu_cache[k] = slice_hu(Path(job["ct_dir"]) / slices[k]["file"], slices[k], f)
        return hu_cache[k]

    # pass 1: every contoured slice of every ROI -> area, centroid x, pairwise overlap, metal in and around the ROI
    areas = {n: np.zeros(len(slices), np.int64) for n in polys}
    cx_sum: Counter = Counter()
    metal = {n: [0, 0] for n in polys if n in p["metal_check_rois"]}         # [metal px in ROI, metal px in holes]
    for k in sorted({k for per in polys.values() for k in per}):
        masks = {}
        for name, per in polys.items():
            if k in per:
                m = rasterize_even_odd(per[k], shape)
                if m.any():
                    masks[name] = m
        for name, m in masks.items():
            n_px = int(m.sum())
            areas[name][k] = n_px
            stats[f"roi_px:{name}"] += n_px
            rows, cols = np.nonzero(m)
            cx_sum[name] += pixel_x_mm(float(cols.mean()), float(rows.mean()), slices[k]["ipp"], ix["iop"],
                                       ix["row_sp"], ix["col_sp"], f) * n_px
            if name in metal:
                hot = hu(k) > p["metal_hu"]
                metal[name][0] += int((hot & m).sum())
                metal[name][1] += int((hot & ndimage.binary_fill_holes(m) & ~m).sum())
        for a_, b_ in itertools.combinations(sorted(masks), 2):
            ov = int((masks[a_] & masks[b_]).sum())
            if ov:
                stats[f"overlap_px:{a_}&{b_}"] += ov
        hu_cache.clear()
    present = {n for n in polys if areas[n].any()}
    dropped: dict[str, str] = {}
    for name in sorted(present):
        if name in metal:
            in_px, hole_px = metal[name]
            if is_prosthesis(in_px, int(areas[name].sum()), hole_px * vox_cc, p["metal_max_frac"], p["metal_hole_cc"]):
                dropped[name] = "metal"
                continue
        zs = np.flatnonzero(areas[name])
        if name in p["max_extent_mm"] and (zs[-1] - zs[0] + 1) * ix["spacing"] > p["max_extent_mm"][name]:
            dropped[name] = "extent"
    centroid = {n: cx_sum[n] / float(areas[n].sum()) for n in present}
    lat = laterality_ok(centroid.get(p["left"]), centroid.get(p["right"]))
    if lat is False:
        for name in (p["left"], p["right"]):
            dropped.setdefault(name, "laterality")
    elif lat is None:
        stats["laterality_not_checked:one_side_absent"] += 1
    for name, why in sorted(dropped.items()):
        stats[f"roi_dropped:{why}:{name}:{pid}"] += 1
    for name in sorted(set(names) - present):
        stats[f"patients_without:{name}"] += 1
    keep = sorted(present - set(dropped))
    if not keep:
        stats["skip:no_usable_roi"] += 1
        return None, dict(stats)
    zpat = np.array([s["ipp"][2] for s in slices])                     # LPS z: + = superior
    band = {n: label_band(zpat, areas[n] > 0, p["band_mm"][n]) for n in keep if n in p["band_mm"]}
    for name, ok in band.items():
        stats[f"band_slices_in:{name}"] += int((ok & (areas[name] > 0)).sum())
        stats[f"band_slices_out:{name}"] += int((~ok & (areas[name] > 0)).sum())
    px_mm2 = px_mm * px_mm
    plan = [(n, p["class_min_mm2"][n] / px_mm2, p["slices_per_class"][n]) for n in p["class_priority"] if n in keep]
    chosen = select_slices({n: np.where(band[n], areas[n], 0) if n in band else areas[n] for n in keep}, plan,
                           p["min_gap_mm"] / ix["spacing"])
    if not chosen:
        stats["skip:no_slice_reaches_class_min"] += 1
        return None, dict(stats)
    tag = display_tag(*flips)
    stats[f"display:{tag.strip('_') or 'as_stored'}"] += 1
    out_dir, mask_dir = Path(job["out_dir"]), Path(job["mask_dir"])
    out = []
    for k in chosen:
        s = slices[k]
        own, below = {}, []
        for name in keep:
            if k not in polys[name]:
                continue
            if name in band and not band[name][k]:          # contoured here, but below its label band: unlabelled
                if areas[name][k]:
                    below.append(name)
                    stats[f"slices_below_band:{name}"] += 1
                continue
            m, removed, filled = clean_mask(rasterize_even_odd(polys[name][k], shape), p["speck_area"])
            stats["specks_removed"] += removed
            stats["holes_filled"] += filled
            if m.any():
                own[name] = flip(m, *flips)
        if not own:
            stats["skip:empty_slice"] += 1
            continue
        lm = np.zeros(shape, np.uint8)
        for name in p["paint_order"]:
            if name in own:
                lm[own[name]] = names[name]
        present2d = {int(v) for v in np.unique(lm)} - {0}
        labels = sorted(n for n, v in names.items() if v in present2d)
        for name in own:
            if names[name] not in present2d:
                stats[f"label_hidden_by_paint_order:{name}"] += 1
        boxes, box_labels = [], []
        for name in sorted(own, key=lambda n: names[n]):
            b, why = structure_box(own[name], p["box_min_area"], p["max_outside"])
            if b is None:
                stats[f"slices_without_box:{name}:{why}"] += 1
                continue
            boxes.append(b)
            box_labels.append(name)
        win = window_for(p["seed_key"], pid, s["sop"], p["windows"])
        stem = f"{Path(s['file']).stem}_c{win[0]:g}_w{win[1]:g}{tag}" + (f"_d{f}" if f > 1 else "")
        ipath = out_dir / pid / f"{stem}.png"
        if not ipath.exists():
            _write_png(flip(window_u8(hu(k), win), *flips), ipath)
            stats["slice_pngs_written"] += 1
        hu_cache.clear()
        mpath = mask_dir / pid / f"{Path(s['file']).stem}.png"
        _write_png(lm, mpath)
        out.append({"image": str(ipath), "mask": str(mpath), "file": s["file"], "slice": k,
                    "pos_mm": round(s["pos"], 3), "ct_window": list(win), "labels": labels,
                    "mask_values": {str(v): n for n, v in sorted(names.items(), key=lambda t: t[1]) if v in present2d},
                    "boxes": boxes, "box_labels": box_labels, "below_band": sorted(below)})
    res = {"size": [shape[1], shape[0]], "slices": out, "display": tag.strip("_") or "as_stored", "factor": f,
           "pixel_mm": round(px_mm, 5), "slice_mm": round(ix["spacing"], 3), "dropped": dropped}
    return res, dict(stats)


def _run(jobs: list[dict], workers: int, fn=process_patient):
    """(job, fn(job)) in job order; at most 2 x workers patients in flight, the rest cancelled on exit."""
    if workers <= 1:
        for job in jobs:
            yield job, fn(job)
        return
    ex = ProcessPoolExecutor(max_workers=workers)
    try:
        it = iter(jobs)
        pending = deque((job, ex.submit(fn, job)) for job in itertools.islice(it, 2 * workers))
        while pending:
            job, fut = pending.popleft()
            res = fut.result()
            nxt = next(it, None)
            if nxt is not None:
                pending.append((nxt, ex.submit(fn, nxt)))
            yield job, res
    finally:
        ex.shutdown(wait=True, cancel_futures=True)


# ---- entry point --------------------------------------------------------------------------------------------------
def _holdout(ctx: Context, group: str) -> str:
    ns = ctx.args.get("holdout_namespace")
    return Context({"id": ns}, ctx.raw, ctx.work, ctx.args).assign(group) if ns else ctx.assign(group)


def _params(ctx: Context) -> dict:
    a = ctx.args
    values = ctx.mask_value_map()
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    if set(values.values()) != natives or len(values) != len(natives):
        raise AdapterError(f"prostate_aec: mask_values {sorted(values.values())} must name each native "
                           f"{sorted(natives)} once")
    if max(values) > 255 or min(values) < 1:
        raise AdapterError("prostate_aec: mask_values must be 1..255")
    lat = a.get("laterality") or {}
    p = {"names": {n: v for v, n in values.items()}, "ignore_rois": set(a.get("ignore_rois") or []),
         "paint_order": list(a.get("paint_order") or []), "class_priority": list(a.get("class_priority") or []),
         "slices_per_class": {n: int(k) for n, k in (a.get("slices_per_class") or {}).items()},
         "class_min_mm2": {n: float(k) for n, k in (a.get("class_min_mm2") or {}).items()},
         "min_gap_mm": float(a.get("min_gap_mm", 6.0)), "z_tol_frac": float(a.get("z_tol_frac", 0.1)),
         "max_side": int(a.get("max_side", 512)), "speck_area": int(a.get("speck_area", 16)),
         "box_min_area": int(a.get("box_min_area", 50)), "max_outside": float(a.get("max_outside_frac", 0.1)),
         "metal_hu": float(a.get("metal_hu", 2000)), "metal_max_frac": float(a.get("metal_max_frac", 0.1)),
         "metal_hole_cc": float(a.get("metal_hole_cc", 2.0)),
         "metal_check_rois": set(a.get("metal_check_rois") or []),
         "max_extent_mm": {n: float(v) for n, v in (a.get("max_extent_mm") or {}).items()},
         "band_mm": {n: float(v) for n, v in (a.get("label_band_mm") or {}).items()},
         "left": lat.get("left", "Femur_Head_L"), "right": lat.get("right", "Femur_Head_R"),
         "windows": [[float(c), float(w)] for c, w in a.get("ct_windows") or [[40, 400], [50, 350]]],
         "seed_key": (ctx.entry.get("source") or {}).get("download_group") or ctx.entry["id"]}
    for key in ("paint_order", "class_priority", "slices_per_class", "class_min_mm2"):
        if set(p[key]) != natives or len(p[key]) != len(natives):
            raise AdapterError(f"prostate_aec: adapter_args.{key} must name each native once, got {sorted(p[key])}")
    if p["ignore_rois"] & natives or not p["metal_check_rois"] <= natives or not set(p["max_extent_mm"]) <= natives:
        raise AdapterError("prostate_aec: ignore_rois may not name a native; metal_check_rois and max_extent_mm "
                           "must name natives")
    if not {p["left"], p["right"]} <= natives:
        raise AdapterError("prostate_aec: laterality left/right must be natives")
    if not set(p["band_mm"]) <= natives or any(v <= 0 for v in p["band_mm"].values()):
        raise AdapterError("prostate_aec: label_band_mm must map natives to a positive number of mm")
    if not 0 < p["z_tol_frac"] < 0.5 or not 0 <= p["max_outside"] < 0.5 or not p["windows"]:
        raise AdapterError("prostate_aec: need 0 < z_tol_frac < 0.5, 0 <= max_outside_frac < 0.5 and ct_windows")
    return p


def find_patients(root: Path, pattern: str, exclude: set[str], stats: Counter) -> list[dict]:
    """[{"patient", "ct_dir", "ct_uid", "rtstruct"}] of the patient dirs holding exactly one finished CT series and one
    finished RTSTRUCT series (one file), in patient order. Patients in `exclude` are skipped before any of their files is
    read."""
    jobs = []
    for pdir in sorted(root.glob(pattern)):
        if not pdir.is_dir():
            continue
        pid = pdir.name
        if not PATIENT.match(pid):
            stats["skip:unparsed_patient_dir"] += 1
            continue
        if pid in exclude:                         # before any file of the patient is read
            stats["skip:excluded_patient"] += 1
            continue
        series, unfinished = patient_series(pdir)
        if unfinished:
            stats["skip:series_download_incomplete"] += 1
            continue
        cts, rss = series.get("CT", []), series.get("RTSTRUCT", [])
        other = sorted(set(series) - {"CT", "RTSTRUCT"})
        if len(cts) != 1 or len(rss) != 1 or other:
            stats[f"skip:series_ct{len(cts)}_rtstruct{len(rss)}{'_other' if other else ''}"] += 1
            continue
        rs_files = sorted(rss[0].glob("*.dcm"))
        if len(rs_files) != 1:
            stats["skip:rtstruct_files_not_one"] += 1
            continue
        jobs.append({"patient": pid, "ct_dir": str(cts[0]), "ct_uid": cts[0].name, "rtstruct": str(rs_files[0])})
    return jobs


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    if not ctx.usable("train"):                    # no official split: every patient is train/val
        return
    params = _params(ctx)
    root = ctx.raw / a.get("root", "_fetch/tcia")
    assert_not_quarantined(root)
    exclude = set(a.get("exclude_patients") or [])
    jobs = [{**j, "params": params, "out_dir": str(ctx.raw / "_derived" / "slices"),
             "mask_dir": str(ctx.raw / "_derived" / "masks" / ctx.entry["id"])}
            for j in find_patients(root, a.get("patient_glob", "Prostate-AEC-*"), exclude, ctx.stats)]
    ctx.stats["patients:jobs"] = len(jobs)
    workers = max(1, min(MAX_WORKERS, int(a.get("workers", MAX_WORKERS))))
    for job, (res, st) in _run(jobs, workers):
        ctx.stats.update(st)
        if res is None:
            continue
        pid = job["patient"]
        ctx.stats["patients:with_records"] += 1
        side = _holdout(ctx, pid)
        rel = Path(job["ct_dir"]).relative_to(ctx.raw).as_posix()
        for sl in res["slices"]:
            rec = ctx.record(Path(sl["image"]), f"{rel}/{sl['file']}", "train", group_override=pid,
                             labels=sl["labels"], boxes=sl["boxes"], box_labels=sl["box_labels"], mask=sl["mask"],
                             mask_values=sl["mask_values"], mask_labels=sl["labels"], count=None, size=res["size"])
            rec.update(split=side, series_uid=job["ct_uid"], slice_index=sl["slice"], slice_pos_mm=sl["pos_mm"],
                       ct_window=sl["ct_window"], display=res["display"], reduce_factor=res["factor"],
                       pixel_mm=res["pixel_mm"], slice_mm=res["slice_mm"], rois_dropped=res["dropped"],
                       rois_below_band=sl["below_band"])
            yield rec


# ---- patient-level hash sweep (module docstring) ------------------------------------------------------------------
DIST_BINS = (0.0, 0.1, 0.15, 0.2, 0.25, 0.28, 0.3, 0.35, 0.4, 0.5)


def contoured_slices(rs: dict, ix: dict) -> list[int]:
    """Indices of every CT slice that carries a contour of any ROI of the structure set (any ROIName, any contour type,
    before any check): the slices a contour's ContourImageSequence names, plus the slice nearest to the contour's mean
    position along the slice normal."""
    slices = ix["slices"]
    normal = slice_normal(ix["iop"])
    positions = np.array([s["pos"] for s in slices])
    sop_index = {s["sop"]: k for k, s in enumerate(slices)}
    out: set[int] = set()
    for cs in rs["contours"].values():
        for c in cs:
            out.update(sop_index[u] for u in c["sops"] if u in sop_index)
            if len(c["points"]):
                out.add(int(np.argmin(np.abs(positions - float((c["points"] @ normal).mean())))))
    return sorted(out)


def sweep_patient(job: dict) -> dict:
    """Candidate-side hashes (hash_image(..., reference=False)[0], as the Deduper hashes a record image) of every
    contoured slice of one patient, rendered as process_patient renders a slice (HU block mean, window, display flips),
    in each of job["windows"] and job["orientations"]: {"patient", "slices", "ct_slices", "rows" [(slice, window index,
    orientation index)], "ph", "dh", "lh"}, or {"patient", "error"}. Runs in a worker process."""
    from data_engine.decontam.hashing import hash_image
    pid = job["patient"]
    rs = read_structure_set(Path(job["rtstruct"]))
    if "error" in rs:
        return {"patient": pid, "error": rs["error"]}
    ix = ct_index(Path(job["ct_dir"]))
    if "error" in ix:
        return {"patient": pid, "error": f"ct_{ix['error']}"}
    flips = display_flips(ix["iop"])
    if flips is None:
        return {"patient": pid, "error": "ct_not_axial"}
    f = reduce_factor(ix["shape"], job["max_side"])
    ks = contoured_slices(rs, ix)
    rows, ph, dh, lh = [], [], [], []
    for k in ks:
        s = ix["slices"][k]
        hu = slice_hu(Path(job["ct_dir"]) / s["file"], s, f)
        for wi, win in enumerate(job["windows"]):
            img = flip(window_u8(hu, win), *flips)
            for oi, name in enumerate(job["orientations"]):
                _, p_, d_, l_ = hash_image(Image.fromarray(orient(img, name)), reference=False)[0]
                rows.append((k, wi, oi))
                ph.append(p_)
                dh.append(d_)
                lh.append(l_)
    return {"patient": pid, "slices": len(ks), "ct_slices": len(ix["slices"]), "rows": rows,
            "ph": np.array(ph, dtype=np.uint64), "dh": np.array(dh, dtype=np.uint64),
            "lh": np.stack(lh) if lh else np.zeros((0, 128), np.uint8)}


def _hist(values: list[float]) -> list[int]:
    """Counts per DIST_BINS interval [b_i, b_i+1) (the last one closed)."""
    return np.histogram(np.clip(values, 0.0, DIST_BINS[-1]), bins=DIST_BINS)[0].astype(int).tolist() if values else \
        [0] * (len(DIST_BINS) - 1)


def hash_sweep(entry: dict, raw: Path, ref_dir: Path = REF_DIR, workers: int = MAX_WORKERS,
               orientations: tuple[str, ...] = ORIENTATIONS, chunk: int = 1024) -> dict:
    """Patient-level hash sweep of every patient of the entry (exclude_patients ignored; module docstring). Matching is
    RefIndex.match (the Deduper's rule) against all reference sets in ref_dir; 'min_distance' is the smallest
    normalized long-hash distance to any reference row, min(d, 1 - d) (an inverted copy also matches). Returns the
    counts-only report; hit_patients lists every patient with any hit in any window or orientation."""
    from data_engine.build_shards import required_reference_sets
    from data_engine.decontam import index as dedup
    orientations = tuple(orientations)
    if not orientations or orientations[0] != "displayed" or set(orientations) - set(ORIENTATIONS):
        raise AdapterError(f"prostate_aec hash sweep: orientations must start with 'displayed', got {orientations}")
    refs = sorted(Path(ref_dir).glob("*.npz"))
    missing = sorted(required_reference_sets() - {p.stem for p in refs})
    if missing:
        raise AdapterError(f"prostate_aec hash sweep: reference hashes missing for {missing}; a partial sweep is refused")
    index = dedup.RefIndex.load(refs)
    a = entry.get("adapter_args") or {}
    params = _params(Context(entry, Path(raw), Path(raw), a))
    root = Path(raw) / a.get("root", "_fetch/tcia")
    assert_not_quarantined(root)
    found: Counter = Counter()
    jobs = [{**j, "windows": params["windows"], "max_side": params["max_side"], "orientations": list(orientations)}
            for j in find_patients(root, a.get("patient_glob", "Prostate-AEC-*"), set(), found)]
    per: dict[str, dict] = {}
    for job, res in _run(jobs, max(1, min(MAX_WORKERS, int(workers))), sweep_patient):
        if "error" in res:
            per[job["patient"]] = {"error": res["error"]}
            continue
        rows = res["rows"]
        disp = np.array([oi == 0 for _, _, oi in rows], bool)
        hit = np.zeros(len(rows), bool)
        eff = np.ones(len(rows))
        sets: Counter = Counter()
        for s in range(0, len(rows), chunk):
            e = min(s + chunk, len(rows))
            for i, m in enumerate(index.match(res["ph"][s:e], res["dh"][s:e], res["lh"][s:e]), start=s):
                if m:
                    hit[i] = True
                    sets.update(sorted(set(index.ref_set[m].tolist())))
            d = index.long_distances(res["lh"][s:e])
            eff[s:e] = np.minimum(d, 1.0 - d).min(axis=1)
        per[job["patient"]] = {
            "slices": res["slices"], "ct_slices": res["ct_slices"], "images": len(rows),
            "hit_images_displayed": int((hit & disp).sum()), "hit_images_other_orientations": int((hit & ~disp).sum()),
            "hit_slices": len({rows[i][0] for i in np.flatnonzero(hit)}),
            "hit_images_by_reference_set": dict(sorted(sets.items())),
            "min_distance_displayed": round(float(eff[disp].min()), 4) if disp.any() else None,
            "min_distance_all": round(float(eff.min()), 4) if len(rows) else None}
    ok = {p: r for p, r in per.items() if "error" not in r}
    names, counts = np.unique(index.ref_set, return_counts=True)
    return {
        "entry": entry["id"], "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "windows": params["windows"],
        "orientations": list(orientations), "max_side": params["max_side"],
        "match_rule": {"long_t": dedup.LONG_T, "p_exact": dedup.P_EXACT, "d_exact": dedup.D_EXACT},
        "reference_sets": {str(n): int(c) for n, c in zip(names, counts)},
        "patients": len(jobs), "discovery_stats": dict(found),
        "patients_with_error": sorted(p for p, r in per.items() if "error" in r),
        "slices_hashed": sum(r["slices"] for r in ok.values()), "images_hashed": sum(r["images"] for r in ok.values()),
        "hit_patients": sorted(p for p, r in ok.items() if r["hit_images_displayed"] or r["hit_images_other_orientations"]),
        "hit_patients_displayed": sorted(p for p, r in ok.items() if r["hit_images_displayed"]),
        "hit_patients_other_orientations_only": sorted(p for p, r in ok.items()
                                                       if r["hit_images_other_orientations"] and not r["hit_images_displayed"]),
        "min_distance_histogram": {"bins": list(DIST_BINS),
                                   "displayed": _hist([r["min_distance_displayed"] for r in ok.values()
                                                       if r["min_distance_displayed"] is not None]),
                                   "all": _hist([r["min_distance_all"] for r in ok.values()
                                                 if r["min_distance_all"] is not None])},
        "excluded_in_registry": sorted(a.get("exclude_patients") or []),
        "per_patient": per}


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="python -m data_engine.adapters.custom.prostate_aec",
                                 description="Patient-level hash sweep of the Prostate-AEC patients (module docstring)")
    ap.add_argument("--hash-sweep", action="store_true", help="run the sweep (the only action)")
    ap.add_argument("--entry", default="prostate_aec_anatomy")
    ap.add_argument("--orientations", choices=("all", "displayed"), default="all")
    ap.add_argument("--workers", type=int, default=MAX_WORKERS)
    ap.add_argument("--out", default=None, help="report path (default: logs/hash_sweep/<entry>_<time>.json)")
    a = ap.parse_args(argv)
    if not a.hash_sweep:
        ap.error("nothing to do: pass --hash-sweep")
    from data_engine.download import raw_dir
    from data_engine.registry.ledger import load_entries
    entry = load_entries()[a.entry]
    rep = hash_sweep(entry, raw_dir(entry), workers=a.workers,
                     orientations=ORIENTATIONS if a.orientations == "all" else ("displayed",))
    out = Path(a.out) if a.out else SWEEP_DIR / f"{entry['id']}_{time.strftime('%Y%m%d-%H%M%S')}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: v for k, v in rep.items() if k != "per_patient"}, indent=1))
    print(f"report: {out}")
    return 0


if __name__ == "__main__":
    from data_engine.adapters.custom import prostate_aec as _module     # the importable copy, so workers can pickle its jobs
    raise SystemExit(_module.main())
