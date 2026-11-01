"""NSCLC-Radiomics (Lung1) adapter (registry entries nsclc_radiomics_structures and nsclc_radiomics_histology;
download_group nsclc_radiomics). One module serves both entries: adapter_args.mode (structures | histology) selects the
label space, and each entry emits only its own labels. Both modes share the series pairing, the contour placement and
rasterisation, the GTV-1 instances and boxes, and the rendered slice PNGs (same window per slice), so a slice used by
both entries is one image file. The geometry, cleanup and window args must stay identical across the two YAMLs.

Layout (fetched 2026-10-19 through data_engine.download; series allowlist fetch_lists/nsclc_radiomics_series.json) under
<raw> = /home/prachh/work/mmbu/raw/nsclc_radiomics, adapter_args.root '_fetch/tcia':
  LUNG1-NNN/<SeriesInstanceUID>/   one CT series (NNNNNNNN.dcm, one file per axial slice) and one RTSTRUCT series
      (00000001.dcm) per patient, each with the fetcher's .done marker ({"PatientID", "SeriesDescription", "Modality",
      "ImageCount"}) and the NBIA LICENSE file. _manifests/ (the .tcia manifest) is never read. The SEG series of the
      manifest are not fetched.
  _downloads/NSCLC-Radiomics-Lung1.clinical-version3-Oct-2019.csv   one row per PatientID (histology mode only).
Pairing: a patient is used only with exactly one finished CT and one finished RTSTRUCT series, and only when the
structure set's ReferencedFrameOfReferenceSequence > RTReferencedStudySequence > RTReferencedSeriesSequence names
exactly that CT series and its native ROIs name the CT's FrameOfReferenceUID (stats skip:... otherwise). Patients in
adapter_args.exclude_patients are skipped before any of their files is read. CT slices at one position are merged when
they are exact duplicates (same pixel data and rescale under two SOP UIDs: LUNG1-246), and a contour naming the dropped
copy goes to the kept one (stats ct_duplicate_slices_merged); differing slices at one position skip the patient.

Labels: an ROI is used only when its StructureSetROISequence ROIName equals a registry native verbatim
(adapter_args.mask_values {pixel value: native}); an ROI is never renamed, merged or split. Every other ROIName (gtv-2,
gtv-3, node stations, ...) is ignored and counted (roi_ignored:<name>); a name that matches a native only after case and
punctuation folding is counted as roi_ignored_near_native:<name> for review.
Contours: only CLOSED_PLANAR contours define areas (others are counted and ignored). A contour lies on the CT slice its
ContourImageSequence names when all its points are within z_tol_frac x the slice spacing of that slice's plane (along
the slice normal); without a usable reference it goes to the slice whose plane holds it. A contour on a plane that no
slice of the series holds is dropped and counted (contours_dropped_no_slice:<ROI>), whatever slice it names: LUNG1-014,
-021, -085 and -194 lack CT slices (6 mm gaps), and LUNG1-194's contours at its missing plane name the neighbouring
slice. A contour that is not planar, or lies on another slice than the one it names, drops the whole patient
(skip:contour_...).
Rasterisation: contour points (patient LPS mm) -> continuous pixel coordinates (pixel centres at integers) via
ImagePositionPatient, ImageOrientationPatient and PixelSpacing; all contours of one ROI on one slice are filled together
by the even-odd rule at pixel centres (a contour nested in another is a hole), then 8-connected pieces smaller than
speck_area px are removed. On a rendered slice an ROI with fewer than mask_min_px px is not labelled (counted).
GTV-1 instances: the 26-connected components of the GTV-1 voxels over its contoured slices. On a slice, every instance
gets one box around its largest 8-connected piece when that piece holds >= 1 - max_outside_frac of the instance's
pixels on the slice and >= box_min_area px; when some instance fails, the slice has no GTV-1 box (mask only), so the
GTV-1 boxes of a slice always cover every GTV-1 instance on it and one tumour never gets two boxes.

Modes:
  structures  ROIs: the seven natives. Per patient checks on every contoured slice (structures only):
                laterality  DICOM LPS: +x is the patient's left. Lung-Left's centroid must lie at a larger x than
                            Lung-Right's, and each at the patient's side of the Spinal-Cord centroid when the cord is
                            contoured; otherwise both lateral lung ROIs are dropped for the patient (stats).
                lungs_total Lungs-Total must hold >= lungs_total_min_side_frac of its pixels on each side of the
                            midline (both lungs); otherwise it is dropped for the patient (stats). The midline is the
                            Spinal-Cord centroid, or the Esophagus centroid when the cord is not contoured (MIDLINE;
                            over the 95 patients with both, the two give side fractions within 0.006 of each other);
                            without either the check cannot run and the ROI is dropped (stats). The same rule holds
                            per slice: a slice whose Lungs-Total piece has < lungs_total_min_side_frac of its pixels
                            on one side shows one lung only (the bases and apices sit at different heights), so it is
                            never a Lungs-Total candidate and Lungs-Total is not labelled there ('both lungs' would
                            be false); stats lungs_total_slices_one_sided / labels_one_sided_slice. It holds again
                            after painting: when a structure painted later (GTV-1) covers all of one lung's part of a
                            chosen slice, so that the Lungs-Total pixels left in the label map have <
                            lungs_total_min_side_frac on one side, the label and those pixels are dropped from that
                            slice (stats labels_one_sided_after_paint).
                overlap     pixels shared by each pair of ROIs (stats overlap_px:<a>&<b>, with roi_px:<name> per ROI).
              Slices: per ROI in class_priority order, the candidate slices are those with >= min_area px of it, and
              slices_per_class of them are taken at the centres of equal parts of the candidate list; a pick is
              skipped when an already chosen slice closer than min_gap_mm shows the ROI with >= min_area px. Every
              kept ROI present on a chosen slice is labelled: label map painted in paint_order (largest first, GTV-1
              last), so a smaller structure keeps the pixels it shares with a larger one, and a label hidden entirely
              by the paint order is dropped from the slice (stats). Boxes come from each ROI's own mask (before
              painting): GTV-1 by the instance rule above; Lung-Left, Lung-Right, Heart, Esophagus and Spinal-Cord
              (single_box_classes: one organ = one box) around the largest 8-connected piece when it holds >= 1 -
              max_outside_frac of the ROI's pixels on the slice and >= box_min_area px, otherwise no box for the ROI
              on that slice; Lungs-Total (mask_only_classes) is never boxed. A missing ROI means 'not contoured', so
              a slice's labels are the structures contoured on it, never a claim that the others are absent.
  histology   label: the patient's 'Histology' value in the clinical CSV (label_values: raw value -> native, null =
              skipped before any DICOM file of the patient is read; a value not listed stops the run). Only GTV-1 is
              read. Candidate slices show GTV-1 with >= max(min_area, largest_frac x the largest GTV-1 cross-section)
              px and complete GTV-1 boxes; max_slices of them are taken at the centres of equal parts, then thinned so
              no two are closer than min_gap_mm. Record: labels [histology] (ungrounded_classification) and every
              GTV-1 instance box labelled with it (grounded_box asks the type of the boxed tumour).
Display: radiological convention from ImageOrientationPatient (anterior up, patient right on the viewer's left): rows
running toward the patient's right (row cosine x < 0) are flipped left-right, columns running toward anterior (column
cosine y < 0) up-down, whatever PatientPosition says; masks and boxes follow the image. Non-axial series and series
with non-square pixels are skipped. Window: HU = pixel x RescaleSlope + RescaleIntercept, one of ct_windows per slice,
drawn with a generator seeded by (download group, patient, SOPInstanceUID), so both entries render a slice identically.
Slice PNGs are written once by atomic rename to <raw>/_derived/slices/<PatientID>/<file stem>_c<center>_w<width>
[_fx|_fy|_rot180].png (delete that tree after changing the rendering code); label maps are rewritten atomically on every
run under <raw>/_derived/masks/<entry id>/<PatientID>/.
Splits and groups: no official split (registry split.official none), so every patient is train/val; group = PatientID
(one CT per patient) and the holdout is core's group hash keyed by the download group, so both entries hold out the same
patients, or by adapter_args.holdout_namespace when set (for a future entry sharing these patients). Patients are
processed by a process pool (adapter_args.workers, capped at 6: the node is shared) and yielded in patient order.
"""
from __future__ import annotations

import csv
import itertools
import json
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

MODES = ("structures", "histology")
MAX_WORKERS = 6
PATIENT = re.compile(r"^LUNG1-\d{3}$")
CLOSED = "CLOSED_PLANAR"
AXIAL_MIN = 0.9                       # |row cosine x| and |column cosine y| of an axial slice
GTV = "GTV-1"
CUBE = np.ones((3, 3, 3), bool)
MIDLINE = ("Spinal-Cord", "Esophagus")   # midline reference of the Lungs-Total side check: the first one contoured


# ---- series and structure set -------------------------------------------------------------------------------------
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
    """RTSTRUCT file -> {"series" (referenced CT series UIDs), "rois" {number: ROIName}, "frames" {number: frame of
    reference UID}, "contours" {number: [{"type", "points" (N, 3) LPS mm, "sops" [referenced image UIDs]}]}}, or
    {"error": reason}."""
    import pydicom
    ds = pydicom.dcmread(path)
    if str(ds.get("Modality", "")) != "RTSTRUCT":
        return {"error": "not_rtstruct"}
    refs = [str(se.SeriesInstanceUID) for fr in ds.get("ReferencedFrameOfReferenceSequence", []) or []
            for st in fr.get("RTReferencedStudySequence", []) or [] for se in st.get("RTReferencedSeriesSequence", []) or []]
    rois, frames = {}, {}
    for r in ds.get("StructureSetROISequence", []) or []:
        rois[int(r.ROINumber)] = str(r.ROIName)
        frames[int(r.ROINumber)] = str(r.get("ReferencedFrameOfReferenceUID", ""))
    contours: dict[int, list[dict]] = {}
    for rc in ds.get("ROIContourSequence", []) or []:
        lst = contours.setdefault(int(rc.ReferencedROINumber), [])
        for cs in rc.get("ContourSequence", []) or []:
            pts = np.asarray([float(v) for v in cs.get("ContourData", []) or []], dtype=np.float64).reshape(-1, 3)
            sops = [str(x.ReferencedSOPInstanceUID) for x in cs.get("ContourImageSequence", []) or []]
            lst.append({"type": str(cs.get("ContourGeometricType", "")), "points": pts, "sops": sops})
    return {"series": refs, "rois": rois, "frames": frames, "contours": contours}


def same_pixels(a: Path, b: Path) -> bool:
    """True when two DICOM files hold byte-identical PixelData."""
    import pydicom
    return pydicom.dcmread(a).PixelData == pydicom.dcmread(b).PixelData


def merge_duplicates(slices: list[dict], identical) -> tuple[list[dict], dict[str, str], str | None]:
    """Slices sorted by position -> (slices with one per position, {dropped SOP UID: kept SOP UID}, error). Slices at
    the same position (within 1e-3 mm) are merged into the first by file name when identical(kept, other) holds and
    their ImagePositionPatient and rescale values agree (an exact duplicate under a second SOP UID, e.g. LUNG1-246);
    otherwise the series is ambiguous ('duplicate_slice_position')."""
    kept: list[dict] = []
    aliases: dict[str, str] = {}
    for s in slices:
        if kept and abs(s["pos"] - kept[-1]["pos"]) < 1e-3:
            k = kept[-1]
            if (s["ipp"], s["slope"], s["intercept"]) != (k["ipp"], k["slope"], k["intercept"]) or not identical(k, s):
                return slices, {}, "duplicate_slice_position"
            aliases[s["sop"]] = k["sop"]
            continue
        kept.append(s)
    return kept, aliases, None


def ct_index(series_dir: Path) -> dict:
    """Header-only read of a CT series -> {"slices" sorted along the slice normal [{"file", "sop", "ipp", "pos",
    "slope", "intercept"}], "aliases" {SOP UID of a merged exact duplicate: kept SOP UID}, "iop", "row_sp", "col_sp",
    "shape" (rows, columns), "frame", "spacing"} or {"error"}. Only exact duplicates (merge_duplicates) have their
    pixel data read here."""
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
    slices, aliases, err = merge_duplicates(
        slices, lambda a, b: same_pixels(series_dir / a["file"], series_dir / b["file"]))
    if err:
        return {"error": err}
    gaps = np.diff(np.array([s["pos"] for s in slices]))
    return {"slices": slices, "aliases": aliases, "iop": list(geo[0]), "row_sp": geo[1], "col_sp": geo[2],
            "shape": (geo[3], geo[4]), "frame": geo[5], "spacing": float(np.median(gaps)) if gaps.size else 1.0}


# ---- geometry -----------------------------------------------------------------------------------------------------
def slice_normal(iop) -> np.ndarray:
    v = np.asarray([float(x) for x in iop], float)
    return np.cross(v[:3], v[3:])


def place_contour(points: np.ndarray, normal: np.ndarray, positions: np.ndarray, sop_index: dict[str, int],
                  sops: list[str], tol: float) -> tuple[int | None, str]:
    """(slice index, how) of a planar contour: the slice its ContourImageSequence names when every point lies within
    tol mm of that slice's plane ('sop'); without a usable reference, the slice whose plane holds every point
    ('position'). (None, reason): 'not_planar'; 'off_named_slice' (the contour lies on another slice of the series than
    the one it names: an inconsistent reference); or 'no_slice' (no slice of the series lies on its plane, whatever it
    names: a slice missing from the series, e.g. LUNG1-194, whose contours at the missing plane name the neighbour)."""
    d = points @ normal
    if float(d.max() - d.min()) > tol:
        return None, "not_planar"
    mid = float(d.mean())
    k = int(np.argmin(np.abs(positions - mid)))
    on_plane = abs(positions[k] - mid) <= tol
    if sops and sops[0] in sop_index:
        named = sop_index[sops[0]]
        if abs(positions[named] - mid) <= tol:
            return named, "sop"
        return (None, "off_named_slice") if on_plane else (None, "no_slice")
    return (k, "position") if on_plane else (None, "no_slice")


def to_pixels(points: np.ndarray, ipp, iop, row_sp: float, col_sp: float) -> np.ndarray:
    """(N, 3) patient LPS mm on one slice -> (N, 2) continuous (column, row), pixel centres at integers. DICOM:
    PixelSpacing = (row spacing along the column cosine, column spacing along the row cosine)."""
    v = np.asarray([float(x) for x in iop], float)
    rel = points - np.asarray(ipp, float)
    return np.stack([rel @ v[:3] / col_sp, rel @ v[3:] / row_sp], axis=1)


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


def drop_specks(mask: np.ndarray, min_px: int) -> tuple[np.ndarray, int]:
    """Remove the 8-connected pieces of a mask smaller than min_px pixels; returns (mask, pieces removed)."""
    if min_px <= 1 or not mask.any():
        return mask, 0
    lab, _ = ndimage.label(mask, structure=EIGHT)
    sizes = np.bincount(lab.ravel())
    small = np.flatnonzero(sizes < min_px)
    small = small[small > 0]
    if not small.size:
        return mask, 0
    return mask & ~np.isin(lab, small), int(small.size)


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


def gtv_slices(area: np.ndarray, boxable: np.ndarray, n: int, frac: float, min_px: float, gap: float) -> list[int]:
    """Histology slices of one patient: GTV-1 cross-sections of >= max(min_px, frac x the largest one) with complete
    boxes (`boxable`), n of them spread evenly (even_picks), then thinned so no two are closer than `gap` slices."""
    if area.size == 0 or float(area.max()) <= 0:
        return []
    thr = max(float(min_px), frac * float(area.max()))
    out: list[int] = []
    for z in even_picks([int(z) for z in np.flatnonzero((area >= thr) & boxable)], n):
        if all(abs(z - c) >= gap for c in out):
            out.append(z)
    return out


def structure_box(mask: np.ndarray, min_area: int, max_outside: float) -> tuple[list[float] | None, str]:
    """One box per ROI and slice (an organ is one object): around its largest 8-connected piece when that piece holds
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


def instance_boxes(mask: np.ndarray, inst: np.ndarray, min_area: int,
                   max_outside: float) -> tuple[list[list[float]] | None, str]:
    """Boxes of one label on a slice, one per instance (inst: instance id per pixel, 0 = none). The 8-connected pieces
    of the mask are grouped by the instance most of their pixels belong to (a piece without instance pixels is its own
    instance); an instance is boxed around its largest piece when that piece holds >= 1 - max_outside of the
    instance's pixels and >= min_area px. Returns (boxes largest first, 'ok'), ([], 'absent') or (None, reason) when
    some instance cannot be boxed (then the slice has no box for the label)."""
    comp, k = ndimage.label(mask, structure=EIGHT)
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
        if size < (1.0 - max_outside) * sum(q[0] for q in parts):
            return None, "split_instance"
        if size < min_area:
            return None, "small_instance"
        boxes.append([float(xs.start), float(ys.start), float(xs.stop - xs.start), float(ys.stop - ys.start)])
    boxes.sort(key=lambda b: (-(b[2] * b[3]), b[1], b[0]))
    return boxes, "ok"


def label_instances(masks: dict[int, np.ndarray], shape: tuple[int, int]) -> tuple[dict[int, np.ndarray], int]:
    """26-connected 3D components over the slices of `masks` ({slice index: HxW bool}; slices without an entry are
    empty): ({slice index: HxW int32 instance ids}, number of instances)."""
    if not masks:
        return {}, 0
    k0, k1 = min(masks), max(masks)
    vol = np.zeros((k1 - k0 + 1,) + tuple(shape), bool)
    for k, m in masks.items():
        vol[k - k0] = m
    lab, n = ndimage.label(vol, structure=CUBE)
    return {k: lab[k - k0].astype(np.int32) for k in masks}, int(n)


def side_fraction(xs: np.ndarray, mid: float) -> float:
    """Smaller share of the pixels (patient x, LPS mm) on one side of the midline x (pixels on it count for neither)."""
    if not xs.size:
        return 0.0
    return float(min((xs > mid).mean(), (xs < mid).mean()))


def lateral_checks(cx: dict[str, float], side_frac: dict[str, float], min_side_frac: float) -> dict[str, str]:
    """ROIs to drop for the patient -> reason. cx: centroid x (LPS mm, + = patient left) per present ROI; side_frac:
    Lungs-Total's smaller share of pixels on one side of the midline (the centroid of the first present MIDLINE ROI;
    absent when there is none). Lung-Left must lie at a larger x than Lung-Right, and each on its own side of the cord
    when the cord is contoured (else both lateral lungs are dropped); Lungs-Total needs >= min_side_frac of its pixels
    on each side of the midline, and cannot be checked without a midline ROI."""
    drop: dict[str, str] = {}
    left, right, cord = cx.get("Lung-Left"), cx.get("Lung-Right"), cx.get("Spinal-Cord")
    bad = (left is not None and right is not None and not left > right) or \
          (cord is not None and ((left is not None and not left > cord) or (right is not None and not right < cord)))
    if bad:
        for n in ("Lung-Left", "Lung-Right"):
            if n in cx:
                drop[n] = "laterality"
    if "Lungs-Total" in cx:
        if "Lungs-Total" not in side_frac:
            drop["Lungs-Total"] = "no_midline_reference"
        elif side_frac["Lungs-Total"] < min_side_frac:
            drop["Lungs-Total"] = "one_sided"
    return drop


def window_for(seed_key: str, patient: str, sop: str, windows: list[list[float]]) -> tuple[float, float]:
    c, w = random.Random(f"{seed_key}::{patient}::{sop}").choice(windows)
    return float(c), float(w)


def _write_png(arr: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.{os.getpid()}.tmp.png")
    Image.fromarray(arr).save(tmp)
    os.replace(tmp, path)


# ---- clinical CSV -------------------------------------------------------------------------------------------------
def read_histology(path: Path, case_key: str, field: str, label_values: dict[str, str | None]) -> tuple[dict, Counter]:
    """{PatientID: native | None} from the clinical CSV and the raw value counts. An empty cell counts as 'NA'. Every
    raw value must be a key of label_values (null = skipped); an unlisted value, a missing column or a repeated or
    malformed PatientID stops the run (AdapterError), so a new value is never mapped by guess."""
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        header = [h.strip() for h in reader.fieldnames or []]
        if case_key not in header or field not in header:
            raise AdapterError(f"nsclc_radiomics: {path.name} lacks column {case_key!r} or {field!r} (has {header})")
        out, counts = {}, Counter()
        for row in reader:
            row = {(k or "").strip(): v for k, v in row.items()}
            pid = str(row.get(case_key) or "").strip()
            if not PATIENT.match(pid) or pid in out:
                raise AdapterError(f"nsclc_radiomics: bad or repeated {case_key} {pid!r} in {path.name}")
            raw = str(row.get(field) or "").strip() or "NA"
            if raw not in label_values:
                raise AdapterError(f"nsclc_radiomics: {field} value {raw!r} of {pid} is not in adapter_args.label_values")
            counts[raw] += 1
            out[pid] = label_values[raw]
    return out, counts


# ---- per-patient worker -------------------------------------------------------------------------------------------
def mask_x_mm(mask: np.ndarray, ipp, iop, row_sp: float, col_sp: float) -> np.ndarray:
    """Patient x (LPS mm, + = patient left) of every pixel of a stored-orientation mask."""
    rows, cols = np.nonzero(mask)
    v = np.asarray([float(x) for x in iop], float)
    return ipp[0] + cols * col_sp * v[0] + rows * row_sp * v[3]


def process_patient(job: dict) -> tuple[dict | None, dict]:
    """Contours, checks, sampled slices and their PNGs for one patient (runs in a worker process)."""
    import pydicom
    p, stats = job["params"], Counter()
    mode, names = p["mode"], p["names"]                   # names: native -> mask value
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
    flips = display_flips(ix["iop"])
    if flips is None:
        stats["skip:ct_not_axial"] += 1
        return None, dict(stats)
    if abs(ix["row_sp"] - ix["col_sp"]) > 1e-3:
        stats["skip:ct_pixels_not_square"] += 1
        return None, dict(stats)
    slices, normal, shape = ix["slices"], slice_normal(ix["iop"]), ix["shape"]
    positions = np.array([s["pos"] for s in slices])
    sop_index = {s["sop"]: k for k, s in enumerate(slices)}
    for dup, kept in ix["aliases"].items():               # a contour naming a merged duplicate goes to the kept slice
        sop_index[dup] = sop_index[kept]
        stats["ct_duplicate_slices_merged"] += 1
    tol = p["z_tol_frac"] * ix["spacing"]
    folded = {re.sub(r"[^a-z0-9]", "", n.lower()): n for n in p["all_natives"]}
    polys: dict[str, dict[int, list[np.ndarray]]] = {}
    for num, raw_name in sorted(rs["rois"].items()):
        name = raw_name
        if name not in names:
            if name not in p["all_natives"]:
                near = folded.get(re.sub(r"[^a-z0-9]", "", name.lower()))
                stats[f"roi_ignored{'_near_native' if near else ''}:{name}"] += 1
            continue
        if name in polys:
            stats["skip:duplicate_roi_name"] += 1
            return None, dict(stats)
        if rs["frames"].get(num) != ix["frame"]:
            stats["skip:frame_of_reference_differs"] += 1
            return None, dict(stats)
        per: dict[int, list[np.ndarray]] = {}
        for c in rs["contours"].get(num) or []:
            if c["type"] != CLOSED or len(c["points"]) < 3:
                stats[f"contours_ignored:{c['type'] or 'no_type'}"] += 1
                continue
            k, how = place_contour(c["points"], normal, positions, sop_index, c["sops"], tol)
            if how == "no_slice":
                stats[f"contours_dropped_no_slice:{name}"] += 1
                continue
            if k is None:
                stats[f"skip:contour_{how}"] += 1
                return None, dict(stats)
            stats[f"contours_placed_by:{how}"] += 1
            per.setdefault(k, []).append(to_pixels(c["points"], slices[k]["ipp"], ix["iop"], ix["row_sp"], ix["col_sp"]))
        if per:
            polys[name] = per
        else:
            stats[f"roi_without_contours:{name}"] += 1
    if mode == "histology" and GTV not in polys:
        stats["skip:no_gtv1_contours"] += 1
        return None, dict(stats)
    if not polys:
        stats["skip:no_native_contours"] += 1
        return None, dict(stats)
    # pass 1: every contoured slice of every ROI -> area, centroid x, Lungs-Total sides, pairwise overlap, GTV-1 masks
    areas = {n: np.zeros(len(slices), np.int64) for n in polys}
    xsum: Counter = Counter()
    gtv_masks: dict[int, np.ndarray] = {}
    lt_x: dict[int, np.ndarray] = {}                    # slice -> patient x of the Lungs-Total pixels
    for k in sorted({k for per in polys.values() for k in per}):
        masks = {}
        for name, per in polys.items():
            if k in per:
                m, removed = drop_specks(rasterize_even_odd(per[k], shape), p["speck_area"])
                stats["specks_removed"] += removed
                if m.any():
                    masks[name] = m
        s = slices[k]
        for name, m in masks.items():
            xs = mask_x_mm(m, s["ipp"], ix["iop"], ix["row_sp"], ix["col_sp"])
            areas[name][k] = int(xs.size)
            xsum[name] += float(xs.sum())
            stats[f"roi_px:{name}"] += int(xs.size)
            if name == "Lungs-Total":
                lt_x[k] = xs
        if GTV in masks:
            gtv_masks[k] = masks[GTV]
        if mode == "structures":
            for a_, b_ in itertools.combinations(sorted(masks), 2):
                ov = int((masks[a_] & masks[b_]).sum())
                if ov:
                    stats[f"overlap_px:{a_}&{b_}"] += ov
    present = {n for n in polys if areas[n].any()}
    cx = {n: xsum[n] / float(areas[n].sum()) for n in present}
    info = {"centroid_x_mm": {n: round(v, 1) for n, v in sorted(cx.items())}, "dropped": {}}
    if mode == "structures":
        side = {}
        ref = next((n for n in MIDLINE if n in cx), None)
        if lt_x and ref:
            side["Lungs-Total"] = side_fraction(np.concatenate(list(lt_x.values())), cx[ref])
            info.update(lungs_total_min_side_frac=round(side["Lungs-Total"], 3), midline_reference=ref)
            stats[f"lungs_total_midline:{ref}"] += 1
        info["dropped"] = lateral_checks(cx, side, p["lungs_total_min_side_frac"])
        for name, why in sorted(info["dropped"].items()):
            stats[f"roi_dropped_{why}:{name}"] += 1
        for name in sorted(set(names) - present):
            stats[f"patients_without:{name}"] += 1
    keep = sorted(present - set(info["dropped"]))
    for name in keep:
        stats[f"patients_with:{name}"] += 1
    if not keep:
        stats["skip:no_usable_roi"] += 1
        return None, dict(stats)
    one_sided: set[int] = set()                           # slices whose Lungs-Total piece shows one lung only
    lt_mid = None                                         # patient x (LPS mm) of the Lungs-Total midline
    if "Lungs-Total" in keep:                             # kept => a midline reference exists (lateral_checks)
        lt_mid = cx[info["midline_reference"]]
        one_sided = {k for k, xs in lt_x.items() if side_fraction(xs, lt_mid) < p["lungs_total_min_side_frac"]}
        areas["Lungs-Total"] = areas["Lungs-Total"].copy()
        areas["Lungs-Total"][sorted(one_sided)] = 0       # never a Lungs-Total candidate, never 'shows' it for the gap
        stats["lungs_total_slices_two_sided"] += len(lt_x) - len(one_sided)
        stats["lungs_total_slices_one_sided"] += len(one_sided)
    inst, n_inst = label_instances(gtv_masks, shape) if GTV in keep else ({}, 0)
    if GTV in keep:
        stats[f"gtv1_instances:{min(n_inst, 4)}{'+' if n_inst >= 4 else ''}"] += 1
        info["gtv1_instances"] = n_inst

    def gtv_boxes(k: int):
        m = gtv_masks.get(k)
        if m is None:
            return [], "absent"
        return instance_boxes(flip(m, *flips), flip(inst[k], *flips), p["box_min_area"], p["max_outside"])

    picks: list[tuple[int, dict]] = []
    if mode == "structures":
        plan = [(n, p["min_area"], p["slices_per_class"][n]) for n in p["class_priority"] if n in keep]
        chosen = select_slices({n: areas[n] for n in keep}, plan, p["min_gap_mm"] / ix["spacing"])
        for k in chosen:
            own = {}
            for name in keep:
                if k not in polys[name]:
                    continue
                if name == "Lungs-Total" and k in one_sided:
                    stats["labels_one_sided_slice:Lungs-Total"] += 1
                    continue
                m = gtv_masks.get(k) if name == GTV else \
                    drop_specks(rasterize_even_odd(polys[name][k], shape), p["speck_area"])[0]
                n_px = int(m.sum()) if m is not None else 0
                if n_px == 0:
                    continue
                if n_px < p["mask_min_px"]:
                    stats[f"labels_below_mask_min_px:{name}"] += 1
                    continue
                own[name] = flip(m, *flips)
            if not own:
                stats["skip:empty_slice"] += 1
                continue
            lm = np.zeros(shape, np.uint8)
            for name in p["paint_order"]:
                if name in own:
                    lm[own[name]] = names[name]
            present2d = {int(v) for v in np.unique(lm)} - {0}
            hidden = {n for n in own if names[n] not in present2d}
            for name in sorted(hidden):
                stats[f"label_hidden_by_paint_order:{name}"] += 1
            if "Lungs-Total" in own and "Lungs-Total" not in hidden:
                # 'both lungs' must still show both lungs once painted: a structure painted later (GTV-1) can cover
                # all of one lung's part of the slice (LUNG1-303's apex), leaving one lung under the label
                lt_val = names["Lungs-Total"]
                vis = flip(lm == lt_val, *flips)          # back to the stored orientation (flip is an involution)
                xs = mask_x_mm(vis, slices[k]["ipp"], ix["iop"], ix["row_sp"], ix["col_sp"])
                if side_fraction(xs, lt_mid) < p["lungs_total_min_side_frac"]:
                    lm[lm == lt_val] = 0
                    hidden.add("Lungs-Total")
                    stats["labels_one_sided_after_paint:Lungs-Total"] += 1
            labels = sorted(n for n in own if n not in hidden)
            boxes, box_labels = [], []
            for name in sorted(own, key=lambda n: names[n]):
                if name in hidden or name in p["mask_only"]:
                    continue
                if name == GTV:
                    bs, why = gtv_boxes(k)
                else:
                    b, why = structure_box(own[name], p["box_min_area"], p["max_outside"])
                    bs = [b] if b is not None else None
                if not bs:
                    stats[f"slices_without_box:{name}:{why}"] += 1
                    continue
                boxes += bs
                box_labels += [name] * len(bs)
            picks.append((k, {"lm": lm, "labels": labels, "mask_values": {str(names[n]): n for n in labels},
                              "boxes": boxes, "box_labels": box_labels}))
    else:
        a = areas[GTV]
        thr = max(p["min_area"], p["largest_frac"] * float(a.max()))
        boxable = np.zeros(a.shape, bool)
        found: dict[int, list[list[float]]] = {}
        for k in np.flatnonzero(a >= thr):
            bs, why = gtv_boxes(int(k))
            if bs:
                boxable[k] = True
                found[int(k)] = bs
            else:
                stats[f"candidate_slices_without_box:{why}"] += 1
        label = job["label"]
        for k in gtv_slices(a, boxable, p["max_slices"], p["largest_frac"], p["min_area"], p["min_gap_mm"] / ix["spacing"]):
            picks.append((k, {"labels": [label], "boxes": found[k], "box_labels": [label] * len(found[k]),
                              "gtv_area_px": int(a[k])}))
        if not picks:
            stats["skip:no_boxable_gtv1_slice"] += 1
            return None, dict(stats)
    tag = display_tag(*flips)
    stats[f"display:{tag.strip('_') or 'as_stored'}"] += 1
    out_dir, pid = Path(job["out_dir"]), job["patient"]
    out = []
    for k, f in picks:
        s = slices[k]
        win = window_for(p["seed_key"], pid, s["sop"], p["windows"])
        stem = Path(s["file"]).stem
        ipath = out_dir / pid / f"{stem}_c{win[0]:g}_w{win[1]:g}{tag}.png"
        if not ipath.exists():
            ds = pydicom.dcmread(Path(job["ct_dir"]) / s["file"])
            hu = ds.pixel_array.astype(np.float32) * s["slope"] + s["intercept"]
            if hu.shape != tuple(shape):
                stats["skip_slice:pixel_shape_mismatch"] += 1
                continue
            img = (np.clip((hu - (win[0] - win[1] / 2)) / win[1], 0, 1) * 255).round().astype(np.uint8)
            _write_png(flip(img, *flips), ipath)
            stats["slice_pngs_written"] += 1
        rec = {"image": str(ipath), "file": s["file"], "slice": int(k), "sop": s["sop"], "pos_mm": round(s["pos"], 3),
               "ct_window": list(win)}
        lm = f.pop("lm", None)
        if lm is not None:
            mpath = Path(job["mask_dir"]) / pid / f"{stem}.png"
            _write_png(lm, mpath)
            rec["mask"] = str(mpath)
        rec.update(f)
        out.append(rec)
        stats["slices"] += 1
    res = {"size": [shape[1], shape[0]], "slices": out, "display": tag.strip("_") or "as_stored",
           "pixel_mm": round(ix["row_sp"], 5), "slice_mm": round(ix["spacing"], 3), "info": info}
    return res, dict(stats)


def _run(jobs: list[dict], workers: int):
    """(job, process_patient(job)) in job order; at most 2 x workers patients in flight, the rest cancelled on exit."""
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


# ---- entry point --------------------------------------------------------------------------------------------------
def _holdout(ctx: Context, group: str) -> str:
    ns = ctx.args.get("holdout_namespace")
    return Context({"id": ns}, ctx.raw, ctx.work, ctx.args).assign(group) if ns else ctx.assign(group)


STRUCTURES = ("GTV-1", "Lung-Left", "Lung-Right", "Lungs-Total", "Heart", "Esophagus", "Spinal-Cord")


def _params(ctx: Context, mode: str) -> dict:
    a = ctx.args
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    names = {GTV: 1}                                   # histology: GTV-1 only, no label map is written
    if mode == "structures":
        values = ctx.mask_value_map()
        if set(values.values()) != set(STRUCTURES) or len(values) != len(STRUCTURES) or natives != set(STRUCTURES):
            raise AdapterError(f"nsclc_radiomics: mask_values and the natives must name each of {list(STRUCTURES)} "
                               f"once, got {values} / {sorted(natives)}")
        if max(values) > 255 or min(values) < 1:
            raise AdapterError("nsclc_radiomics: mask_values must be 1..255")
        names = {n: v for v, n in values.items()}
    p = {"mode": mode, "all_natives": set(STRUCTURES), "names": names,
         "z_tol_frac": float(a.get("z_tol_frac", 0.1)), "speck_area": int(a.get("speck_area", 9)),
         "mask_min_px": int(a.get("mask_min_px", 16)), "min_area": int(a.get("min_area", 30)),
         "box_min_area": int(a.get("box_min_area", 16)), "max_outside": float(a.get("max_outside_frac", 0.1)),
         "min_gap_mm": float(a.get("min_gap_mm", 6.0)),
         "windows": [[float(c), float(w)] for c, w in a.get("ct_windows") or [[-300, 1700], [40, 600]]],
         "seed_key": (ctx.entry.get("source") or {}).get("download_group") or ctx.entry["id"]}
    if not 0 < p["z_tol_frac"] < 0.5 or not 0 <= p["max_outside"] < 0.5 or not p["windows"]:
        raise AdapterError("nsclc_radiomics: need 0 < z_tol_frac < 0.5, 0 <= max_outside_frac < 0.5 and ct_windows")
    if mode == "structures":
        p.update(paint_order=list(a.get("paint_order") or []), class_priority=list(a.get("class_priority") or []),
                 slices_per_class={n: int(k) for n, k in (a.get("slices_per_class") or {}).items()},
                 mask_only=set(a.get("mask_only_classes") or []), single_box=set(a.get("single_box_classes") or []),
                 lungs_total_min_side_frac=float(a.get("lungs_total_min_side_frac", 0.1)))
        for key in ("paint_order", "class_priority", "slices_per_class"):
            if set(p[key]) != natives or len(p[key]) != len(natives):
                raise AdapterError(f"nsclc_radiomics: adapter_args.{key} must name each native once, got {sorted(p[key])}")
        if p["mask_only"] | p["single_box"] | {GTV} != natives or p["mask_only"] & (p["single_box"] | {GTV}) \
                or GTV in p["single_box"]:
            raise AdapterError("nsclc_radiomics: mask_only_classes + single_box_classes + GTV-1 must partition the natives")
    else:
        lv = a.get("label_values") or {}
        if not lv or not {v for v in lv.values() if v is not None} <= natives:
            raise AdapterError("nsclc_radiomics: histology mode needs label_values naming the entry's natives")
        p.update(max_slices=int(a.get("max_slices", 6)), largest_frac=float(a.get("largest_frac", 0.3)))
    return p


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    mode = a.get("mode")
    if mode not in MODES:
        raise AdapterError(f"nsclc_radiomics: adapter_args.mode must be one of {MODES}, not {mode!r}")
    assert_not_quarantined(ctx.raw)
    if not ctx.usable("train"):                    # no official split: every patient is train/val
        return
    params = _params(ctx, mode)
    root = ctx.raw / a.get("root", "_fetch/tcia")
    assert_not_quarantined(root)
    exclude = set(a.get("exclude_patients") or [])
    labels: dict[str, str | None] = {}
    if mode == "histology":
        csv_path = ctx.raw / a["labels_csv"]
        assert_not_quarantined(csv_path)
        lv = {str(k): v for k, v in (a.get("label_values") or {}).items()}
        labels, counts = read_histology(csv_path, a.get("case_key", "PatientID"), a.get("label_field", "Histology"), lv)
        for raw, n in sorted(counts.items()):
            ctx.stats[f"csv_values:{raw}"] += n
    jobs = []
    for pdir in sorted(root.glob(a.get("patient_glob", "LUNG1-[0-9][0-9][0-9]"))):
        if not pdir.is_dir():
            continue
        pid = pdir.name
        if not PATIENT.match(pid):
            ctx.stats["skip:unparsed_patient_dir"] += 1
            continue
        if pid in exclude:                         # before any file of the patient is read
            ctx.stats["skip:excluded_patient"] += 1
            continue
        if mode == "histology":
            if pid not in labels:
                ctx.stats["skip:no_clinical_row"] += 1
                continue
            if labels[pid] is None:                # 'nos' / 'NA': before any DICOM file is read
                ctx.stats["skip:histology_not_usable"] += 1
                continue
        series, unfinished = patient_series(pdir)
        if unfinished:
            ctx.stats["skip:series_download_incomplete"] += 1
            continue
        cts, rss = series.get("CT", []), series.get("RTSTRUCT", [])
        other = sorted(set(series) - {"CT", "RTSTRUCT"})
        if len(cts) != 1 or len(rss) != 1 or other:
            ctx.stats[f"skip:series_ct{len(cts)}_rtstruct{len(rss)}{'_other' if other else ''}"] += 1
            continue
        rs_files = sorted(rss[0].glob("*.dcm"))
        if len(rs_files) != 1:
            ctx.stats["skip:rtstruct_files_not_one"] += 1
            continue
        jobs.append({"patient": pid, "ct_dir": str(cts[0]), "ct_uid": cts[0].name, "rtstruct": str(rs_files[0]),
                     "label": labels.get(pid), "params": params, "out_dir": str(ctx.raw / "_derived" / "slices"),
                     "mask_dir": str(ctx.raw / "_derived" / "masks" / ctx.entry["id"])})
    ctx.stats["patients:jobs"] = len(jobs)
    workers = max(1, min(MAX_WORKERS, int(a.get("workers", MAX_WORKERS))))
    for job, (res, st) in _run(jobs, workers):
        ctx.stats.update(st)
        if res is None:
            continue
        pid = job["patient"]
        ctx.stats["patients:with_records"] += 1
        side = _holdout(ctx, pid)
        ctx.stats[f"patients_{side}"] += 1
        if mode == "histology":
            ctx.stats[f"patients_{side}:{job['label']}"] += 1
        rel = Path(job["ct_dir"]).relative_to(ctx.raw).as_posix()
        for sl in res["slices"]:
            fields = dict(labels=sl["labels"], boxes=sl["boxes"], box_labels=sl["box_labels"], count=None,
                          size=res["size"])
            if sl.get("mask"):
                fields.update(mask=sl["mask"], mask_values=sl["mask_values"], mask_labels=sl["labels"])
            rec = ctx.record(Path(sl["image"]), f"{rel}/{sl['file']}", "train", group_override=pid, **fields)
            rec.update(split=side, series_uid=job["ct_uid"], sop_uid=sl["sop"], slice_index=sl["slice"],
                       slice_pos_mm=sl["pos_mm"], ct_window=sl["ct_window"], display=res["display"],
                       pixel_mm=res["pixel_mm"], slice_mm=res["slice_mm"])
            if "gtv_area_px" in sl:
                rec["gtv_area_px"] = sl["gtv_area_px"]
            yield rec
