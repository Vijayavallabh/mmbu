"""Pediatric-CT-SEG adapter (registry entry pediatric_ct_seg; download_group pediatric_ct_seg).

Layout (TCIA Version 2, fetched through data_engine.download; fetch_config.yaml pediatric_ct_seg.tcia.collection files
each series under its PatientID) under <raw> = /home/prachh/work/mmbu/raw/pediatric_ct_seg, adapter_args.root
'_fetch/tcia':
  Pediatric-CT-SEG-<8 hex digits | 3 digits>/<SeriesInstanceUID>/   one CT series (NNNNNNNN.dcm, one file per axial
      slice; the names are the NBIA download order, so slices are ordered by ImagePositionPatient along the slice normal)
      and one RTSTRUCT series (one file) per patient, each with the fetcher's .done marker ({"PatientID",
      "SeriesDescription", "Modality", "ImageCount"}) and the NBIA LICENSE file. _manifests/ is never read.
Pairing: a patient is used only with exactly one finished CT and one finished RTSTRUCT series (one file), and only when
the structure set's ReferencedFrameOfReferenceSequence > RTReferencedStudySequence > RTReferencedSeriesSequence names
exactly that CT series and its ROIs name the CT's FrameOfReferenceUID (stats skip:... otherwise).

Labels: StructureSetROISequence ROIName (stripped) is the registry native verbatim; the label-map pixel value of a
native is 1 + its index in the registry labels list. ROI names are resolved per structure set (resolve_rois):
  native            used as is;
  roi_aliases       another spelling of a native in one structure set ('Lt Adrenal' / 'Rt Adrenal'), used for that
                    native (a rename of the same structure, never a merge);
  ignore_rois       reviewed non-natives (the BODY outline, the 'Horseshoe Kidney' of one patient): counted, never used;
  duplicate_rois    '<name>1', a second version of a native in the same set: never used. When both versions carry
                    contours, which one is final is undocumented, so the structure is dropped for the patient; when only
                    '<name>1' carries contours, the structure is absent;
  anything else     counted as unknown_label:<name>, which fails the adapter check until it is reviewed.
Two ROIs resolving to one native are used only when exactly one of them carries contours. An ROI without contours is
absent for that patient. exclude_structures {PatientID: [natives]} drops listed structures before rasterisation;
sex_rules {native: sex} drops a contoured structure whose CT header PatientSex differs (Prostate M, UteroCervix F).
Contours: only CLOSED_PLANAR contours define areas (other types are counted and ignored). A contour lies on the CT
slice its ContourImageSequence names when all its points are within z_tol_frac x the slice spacing of that slice's
plane (along the slice normal); without a usable reference it goes to the slice whose plane holds it. A contour that is
not planar, lies off its named slice or off every slice plane drops the whole patient (skip:contour_...).
Rasterisation: contour points (patient LPS mm) -> continuous pixel coordinates (pixel centres at integers) via
ImagePositionPatient, ImageOrientationPatient and PixelSpacing; all contours of one ROI on one slice are filled together
by the even-odd rule at pixel centres, so a contour nested in another is a hole (the 2-mm Skin shell, holes in the lungs
and bones). Then 8-connected pieces smaller than speck_area px are removed and enclosed holes smaller than speck_area px
are filled (the planning system leaves degenerate 4-point contours of about 0 mm2).
Per patient checks (on every contoured slice of the whole ROI, before sampling), in this order; a failing structure is
dropped for the whole patient (stats roi_dropped:<reason>:<native>:<patient>; the records carry rois_dropped). Each
rule is off unless its adapter_args are set; volumes are mL (label-map pixels x pixel area x slice spacing):
  promiscuous a structure covering >= promiscuous.frac of the volume of >= promiscuous.n other structures of >=
              promiscuous.min_ml each is not the organ it is named after (a filled body outline stored as the 2-mm Skin
              shell, a broken ROI smeared over the skeleton); pairs [inner, outer] in nested_ok (the femoral heads
              inside Bones) are not counted.
  leak        a threshold-grown structure in leak_labels (the lungs: patient-specific seed growing, paper Data
              Curation) sharing >= leak_min_ml in total with the gas-holding structures in leak_into grew into stomach
              or bowel gas.
  z_gap       a structure (not in z_gap_ok; Gonads is one ROI for two organs) whose slices holding >= speck_area px
              leave a gap of >= z_gap_mm (patient z) holds a stray piece, e.g. another organ stored under its name.
  region_order  against the order_reference structures (the lungs, unless dropped above): a pelvic structure
              (metadata.per_class_overrides region) must lie wholly below their lowest slice, and an abdominal
              structure's area-weighted centroid below their joint centroid (region_free_labels are not checked; stats
              region_order_not_checked without a reference).
  laterality  DICOM LPS: +x is the patient's left, so in each laterality_pairs [left, right] the left structure's
              centroid must have the larger x; otherwise both are dropped (stats laterality_not_checked when one side
              is absent).
  wrong_side  for each member of a laterality pair, the pixels of its 8-connected pieces whose centroid lies more than
              wrong_side_margin_mm beyond the per-slice midline reference on the other side (wrong_side_px; reference
              = the centroid x of the first midline_labels structure contoured on that slice: the spinal canal, else
              the body's skin shell) must be <= max_wrong_side_frac of its pixels on slices with a reference (stats
              wrong_side_px:<native>): both lungs, both adrenals or a horseshoe kidney stored under one side's name,
              whether or not the partner is contoured.
  midline     each member of a laterality pair must also lie on its own side of the body midline: its area-weighted
              mean offset from the per-slice midline reference must be > 0 for a left and < 0 for a right structure,
              else that structure is dropped (a mislabelled structure whose partner is absent; stats
              midline_not_checked when no contoured slice has a reference).
Unlabelled slices of a kept structure (no label, no label-map pixels, no box, never sampled there; the checks above still
see the whole ROI; records list them in rois_unlabelled {native: reason}, stats slices_<reason>:<native> on the chosen
slices):
  below_band  a structure in label_band_frac (the femoral heads, whose ROIs follow the planning convention: head, neck
              and trochanteric region down to the proximal shaft) is labelled only on the slices at most label_band_frac
              x its z extent below its superior extent (band_limit, label_band); the members of a label_band_groups
              group (the two femoral heads, which lie at one height) share the highest of their limits, so both sides
              are labelled down to the same slice and none below its own limit. Further down its pixels show the
              structure painted beneath (Bones). Stats band_slices_in / band_slices_out:<native> count its contoured
              slices.
  airway      for the airway_labels (the lungs, threshold-grown up the trachea into the neck), the contiguous slices
              from the structure's superior extent down on which every 8-connected piece's centroid lies within
              airway_midline_mm of the per-slice midline reference (midline_only, top_run) show the trachea above the
              lung apex, not lung. Stats airway_slices / patients_with_airway_slices:<native>. Below the apex a
              tracheal piece of the ROI, if any, stays in its mask.
Overlaps: pixels shared by each pair of structures are counted (stats overlap_px:<a>&<b>, with roi_px:<native>).
Label map: paint_first (Skin, Bones) first, then the other structures from the largest to the smallest volume of that
patient, so a smaller structure keeps the pixels it shares with a larger one (the femoral heads lie inside the Bones
contour, superficial structures inside the Skin shell). A structure with fewer than label_min_px visible pixels on a
slice is not labelled there: the map is repainted without it, so its pixels go to the structure painted beneath (whose
own contour covers them) or to background (paint_label_map; stats). A missing structure means 'not contoured' (out of
the scan range or not identifiable), so a slice's labels are the structures contoured on it.
Boxes come from each structure's own cleaned mask (before painting), never for mask_only_labels (Skin, Bones and the
bowel: a body-surface shell, the skeleton and bowel loops are not single objects): a structure is one object (two for
box_instances, e.g. Gonads = both testes or both ovaries), boxed around its k <= box_instances largest 8-connected
pieces when those hold >= 1 - max_outside_frac of its pixels on the slice and each is >= box_min_area px; otherwise the
structure has no box on that slice (mask only), so a label's boxes always cover the whole structure and detection never
holds two boxes for one organ. count is None.
Slices: axial only. The edge_slices_skip slices at each end of the series are never used (the 2.0-mm series were
reformatted by cubic-spline interpolation, which can corrupt the most superior and inferior slices). Candidates show
>= min_area px of the regional structures: those with a metadata.per_class_overrides region, except envelope_labels
(Skin and Bones span every slice) and region_free_labels (the spinal canal and the esophagus run from the neck down, so
a neck slice showing only them is not a candidate). max_slices base slices sit at the centres of equal parts of the
candidate list; then coverage slices are added greedily (up to max_extra), the candidate showing the most non-envelope
structures still seen with >= cover_area px on fewer than min_class_slices chosen slices (ties: most of their pixels,
then the lower index), so small structures (adrenals, gonads, prostate, uterus and cervix, thymus, gallbladder) appear
at least twice when the patient has them.
Body part (record field body_part): the region of metadata.per_class_overrides shared by the most labelled regional
structures on the slice (ties -> larger total area; region_free_labels never vote); labels[0] = the largest structure of
that region, so build.metadata reads that region's override; the other labels follow sorted. A slice without any
labelled regional structure is skipped.
Display: radiological convention from ImageOrientationPatient (anterior up, patient right on the viewer's left): rows
running toward the patient's right (row cosine x < 0) are flipped left-right, columns running toward anterior (column
cosine y < 0) up-down, whatever PatientPosition says; masks and boxes follow the image. Non-axial series and series with
non-square pixels are skipped. Window: HU = pixel x RescaleSlope + RescaleIntercept; a generator seeded by (download
group, patient, SOPInstanceUID) draws a region_windows[body_part] window (lung windows on chest slices) with probability
region_window_prob, otherwise one of ct_windows. Slice PNGs are written once by atomic rename to
<raw>/_derived/slices/<PatientID>/<file stem>_c<center>_w<width>[_fx|_fy|_rot180][_d<factor>].png (delete that tree after
changing the rendering code); label maps are rewritten atomically on every run under
<raw>/_derived/masks/<entry id>/<PatientID>/.
Splits and groups: no official split (registry split.official none), so every patient is train/val; group = PatientID
(one CT per patient, so patient = case) and the holdout is core's group hash keyed by the download group, or by
adapter_args.holdout_namespace when set; holdout_groups {PatientID: group of the other entry} mirrors a patient shared
with another entry (overlap check with totalsegmentator_ct). Patients in exclude_patients are skipped before any of their
files is read. Patients are processed by a process pool (adapter_args.workers, capped at 6: the node is shared) and
yielded in patient order.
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

MAX_WORKERS = 6                       # the node is shared: at most 6 worker processes per adapter run
PATIENT = re.compile(r"^Pediatric-CT-SEG-[0-9A-F]+$")
CLOSED = "CLOSED_PLANAR"
AXIAL_MIN = 0.9                       # |row cosine x| and |column cosine y| of an axial slice
FOUR = ndimage.generate_binary_structure(2, 1)
BAND_EPS_MM = 1e-3                    # a slice exactly at the label-band limit is inside the band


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
        if int(r.ROINumber) in rois:
            return {"error": "duplicate_roi_number"}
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
    "slope", "intercept"}], "iop", "row_sp", "col_sp", "shape" (rows, columns), "frame", "spacing", "sex"} or
    {"error"}."""
    import pydicom
    slices, geo, sexes = [], None, set()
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
        sexes.add(str(ds.get("PatientSex", "") or "").strip().upper())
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
            "frame": geo[5], "spacing": float(np.median(gaps)) if gaps.size else 1.0,
            "sex": next(iter(sexes)) if len(sexes) == 1 else ""}


# ---- ROI names ----------------------------------------------------------------------------------------------------
def resolve_rois(rois: dict[int, str], contoured: set[int], natives: set[str], aliases: dict[str, str],
                 ignore: set[str], duplicates: dict[str, str]) -> tuple[dict[str, int], list[str]]:
    """ROI number per native of one structure set, and the events to count. rois: {ROINumber: ROIName}; contoured: the
    ROI numbers that carry at least one contour. A native ROIName or an alias (another spelling of a native) is a
    candidate for its native; an ignored name is counted; a duplicate ('<name>1') is never used, and it removes its
    native when both versions carry contours (which one is final is undocumented); any other name is unknown. A native
    with several contoured candidates is dropped; one with only uncontoured candidates is absent."""
    cands: dict[str, list[int]] = {}
    dup_contoured: set[str] = set()
    events: list[str] = []
    for num, name in sorted(rois.items()):
        if name in natives:
            cands.setdefault(name, []).append(num)
            if name in aliases:
                raise AdapterError(f"roi_aliases maps the native {name!r}")
        elif name in aliases:
            cands.setdefault(aliases[name], []).append(num)
            events.append(f"roi_alias_used:{name}")
        elif name in ignore:
            events.append(f"roi_ignored:{name}")
        elif name in duplicates:
            events.append(f"roi_duplicate:{name}")
            if num in contoured:
                dup_contoured.add(duplicates[name])
        else:
            events.append(f"unknown_label:{name}")
    out: dict[str, int] = {}
    for nat, nums in sorted(cands.items()):
        live = [n for n in nums if n in contoured]
        if nat in dup_contoured:
            events.append(f"roi_dropped_duplicate_versions:{nat}" if live else f"roi_only_duplicate_contoured:{nat}")
            continue
        if len(live) > 1:
            events.append(f"roi_dropped_ambiguous:{nat}")
            continue
        if not live:
            events.append(f"roi_without_contours:{nat}")
            continue
        out[nat] = live[0]
    for nat in sorted(dup_contoured - set(cands)):
        events.append(f"roi_only_duplicate_contoured:{nat}")
    return out, events


def sex_allows(native: str, sex: str, rules: dict[str, str]) -> bool | None:
    """True / False when native has a sex rule and the header sex is M or F; None when the rule cannot be checked."""
    want = rules.get(native)
    if not want:
        return True
    if sex not in ("M", "F"):
        return None
    return sex == want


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


def _bbox(m: np.ndarray) -> tuple[int, int, int, int] | None:
    rows, cols = np.flatnonzero(m.any(axis=1)), np.flatnonzero(m.any(axis=0))
    if not rows.size:
        return None
    return int(rows[0]), int(rows[-1]) + 1, int(cols[0]), int(cols[-1]) + 1


def overlap_px(a: np.ndarray, ba, b: np.ndarray, bb) -> int:
    """Pixels shared by two masks, computed on the intersection of their bounding boxes (r0, r1, c0, c1)."""
    r0, r1, c0, c1 = max(ba[0], bb[0]), min(ba[1], bb[1]), max(ba[2], bb[2]), min(ba[3], bb[3])
    if r0 >= r1 or c0 >= c1:
        return 0
    return int((a[r0:r1, c0:c1] & b[r0:r1, c0:c1]).sum())


# ---- per-patient checks and choices ---------------------------------------------------------------------------------
def laterality_ok(x_left: float | None, x_right: float | None) -> bool | None:
    """LPS: +x is the patient's left, so the left structure must lie at a larger x than the right one. None when one
    is absent."""
    if x_left is None or x_right is None:
        return None
    return x_left > x_right


def midline_offset(cx: np.ndarray, area: np.ndarray, mid: np.ndarray) -> float | None:
    """Area-weighted mean of (structure centroid x - midline reference x) over the slices that hold both (per-slice
    arrays; NaN = no centroid / no reference); None when no slice holds both."""
    ok = (area > 0) & ~np.isnan(cx) & ~np.isnan(mid)
    if not ok.any():
        return None
    return float(np.sum((cx[ok] - mid[ok]) * area[ok]) / np.sum(area[ok]))


def piece_offsets(mask: np.ndarray, mid_x: float, ipp, iop, row_sp: float, col_sp: float, factor: int = 1,
                  origin: tuple[int, int] = (0, 0)) -> list[tuple[int, float]]:
    """(pixels, centroid x - mid_x in mm) of each 8-connected piece of one structure on one slice (patient LPS x, + =
    the patient's left). `mask` may be a crop whose top-left pixel is `origin` (row, column) of the output grid."""
    lab, n = ndimage.label(mask, structure=EIGHT)
    if not n:
        return []
    sizes = np.bincount(lab.ravel())[1:]
    return [(int(s), pixel_x_mm(c + origin[1], r + origin[0], ipp, iop, row_sp, col_sp, factor) - mid_x)
            for (r, c), s in zip(ndimage.center_of_mass(mask, lab, range(1, n + 1)), sizes)]


def wrong_side_px(pieces: list[tuple[int, float]], sign: float, margin: float) -> int:
    """Pixels of the pieces (piece_offsets) whose centroid lies more than margin mm on the wrong side of the midline
    (sign +1 for a left, -1 for a right structure). A piece is judged as a whole, so a lung crossing the anterior junction
    line stays on its own side, while the other lung, adrenal or kidney stored under the same name is a separate piece
    on the wrong side."""
    return sum(s for s, off in pieces if sign * off < -margin)


def midline_only(pieces: list[tuple[int, float]], mm: float) -> bool:
    """True when the structure has pieces on the slice and every piece's centroid lies within mm of the midline (the
    trachea, not a lung apex)."""
    return bool(pieces) and all(abs(off) < mm for _, off in pieces)


def top_run(flags: np.ndarray, area: np.ndarray, z: np.ndarray, min_px: int) -> np.ndarray:
    """Per slice: True on the contiguous run of slices, from a structure's superior extent down (patient z, + =
    superior), on which flags holds; only slices holding >= min_px of it decide the run, and every slice of it at or
    above the run's lowest slice belongs to the run."""
    ks = np.flatnonzero(area >= min_px)
    low = None
    for k in ks[np.argsort(-z[ks], kind="stable")]:
        if not flags[k]:
            break
        low = float(z[k])
    if low is None:
        return np.zeros(len(area), bool)
    return (area > 0) & (z >= low)


def band_limit(area: np.ndarray, z: np.ndarray, frac: float, min_px: int) -> float | None:
    """Lowest patient z (+ = superior) at which a structure may be labelled: frac x its z extent below its superior
    extent. The extent spans the slices holding >= min_px of it (any pixel when none does); None without any pixel."""
    ks = np.flatnonzero(area >= min_px)
    if not ks.size:
        ks = np.flatnonzero(area > 0)
    if not ks.size:
        return None
    top, bottom = float(z[ks].max()), float(z[ks].min())
    return top - frac * (top - bottom)


def label_band(area: np.ndarray, z: np.ndarray, frac: float, min_px: int, limit: float | None = None) -> np.ndarray:
    """Per slice: True where a structure may be labelled, i.e. at or above its band_limit (or the given shared limit)."""
    lim = band_limit(area, z, frac, min_px) if limit is None else limit
    if lim is None:
        return np.zeros(len(area), bool)
    return z >= lim - BAND_EPS_MM


def pair_key(a: str, b: str) -> tuple[str, str]:
    return (a, b) if a <= b else (b, a)


def promiscuous_structures(vol: dict[str, float], ov: dict[tuple[str, str], float], frac: float, n_min: int,
                           min_vol: float, nested_ok: set[tuple[str, str]]) -> list[str]:
    """Structures that cover >= frac of the volume of >= n_min other structures of >= min_vol each: a filled body
    outline or a threshold region stored under an organ's name (a real organ holds at most one other structure, e.g. the
    gallbladder in a liver outline). ov: pair_key -> shared volume; pairs (inner, outer) in nested_ok (the femoral heads
    inside Bones, superficial structures inside the 2-mm Skin shell) are not counted."""
    out = []
    for a in sorted(vol):
        covered = [b for b in vol if b != a and vol[b] >= min_vol and (b, a) not in nested_ok
                   and ov.get(pair_key(a, b), 0.0) >= frac * vol[b]]
        if len(covered) >= n_min:
            out.append(a)
    return out


def leaking(ov: dict[tuple[str, str], float], present: set[str], leak_labels: list[str], leak_into: list[str],
            min_vol: float) -> list[str]:
    """Threshold-grown structures (the lungs: patient-specific seed growing, paper Data Curation) sharing >= min_vol
    in total with the gas-holding structures in leak_into: the region grew into bowel or stomach gas."""
    return [n for n in leak_labels if n in present and
            sum(ov.get(pair_key(n, g), 0.0) for g in leak_into if g != n) >= min_vol]


def largest_z_gap(area: np.ndarray, z: np.ndarray, min_px: int) -> float:
    """Largest distance (mm, patient z) between two consecutive slices holding >= min_px of a structure that have at
    least one slice of the series without it between them (a gap of the CT series itself is not a gap); 0 when the
    structure is contiguous."""
    ks = np.flatnonzero(area >= min_px)
    if ks.size < 2:
        return 0.0
    sep = np.diff(ks) > 1
    if not sep.any():
        return 0.0
    return float(np.max(np.abs(z[ks[1:][sep]] - z[ks[:-1][sep]])))


def region_order_violations(zr: dict[str, tuple[float, float, float, float]], regions: dict[str, str | None],
                            reference: list[str]) -> list[str]:
    """zr: structure -> (lowest z, highest z, area-weighted centroid z, area) in patient mm (+ = superior); reference:
    the chest structures the order is checked against (the lungs, present from the apex or the bases down to the
    diaphragm). A pelvic structure must lie wholly below the reference's lowest slice; an abdominal structure's centroid
    must lie below the reference's joint centroid. Returns the violators (none without a reference structure)."""
    ref = [zr[n] for n in reference if n in zr]
    if not ref:
        return []
    low = min(r[0] for r in ref)
    cen = sum(r[2] * r[3] for r in ref) / max(sum(r[3] for r in ref), 1e-9)
    out = []
    for n, (z0, z1, zc, _) in sorted(zr.items()):
        if n in reference:
            continue
        if regions.get(n) == "pelvis" and z1 >= low:
            out.append(n)
        elif regions.get(n) == "abdomen" and zc >= cen:
            out.append(n)
    return out


def paint_sequence(volumes: dict[str, int], first: list[str]) -> list[str]:
    """Painting order of one patient's structures: `first` (in that order) when present, then the others from the
    largest to the smallest volume (ties by name), so a smaller structure keeps the pixels it shares with a larger one."""
    head = [n for n in first if n in volumes]
    rest = sorted((n for n in volumes if n not in head), key=lambda n: (-volumes[n], n))
    return head + rest


def paint_label_map(masks: dict[str, np.ndarray], order: list[str], values: dict[str, int], min_px: int,
                    shape: tuple[int, int]) -> tuple[np.ndarray, dict[str, int], list[str], list[str]]:
    """Label map of one slice: the masks painted in `order` (a later structure overwrites an earlier one). A structure
    left with 0 < visible pixels < min_px is removed and the map repainted without it, so its pixels go to the structure
    painted beneath (whose own contour covers them) or to background, never to a hole; this repeats until every painted
    structure keeps >= min_px visible pixels. Returns (uint8 label map, visible px per labelled structure, structures
    hidden entirely by later ones, structures removed below min_px)."""
    use = [n for n in order if n in masks]
    small: list[str] = []
    top = max([values[n] for n in use], default=0)
    while True:
        lm = np.zeros(shape, np.uint8)
        for n in use:
            lm[masks[n]] = values[n]
        counts = np.bincount(lm.ravel(), minlength=top + 1)
        low = [n for n in use if 0 < counts[values[n]] < min_px]
        if not low:
            hidden = [n for n in use if counts[values[n]] == 0]
            return lm, {n: int(counts[values[n]]) for n in use if counts[values[n]]}, hidden, small
        small += low
        use = [n for n in use if n not in low]


def even_picks(cands: list[int], n: int) -> list[int]:
    """n items at the centres of n equal parts of `cands` (all of them when there are at most n)."""
    m = len(cands)
    if n <= 0 or m == 0:
        return []
    if m <= n:
        return list(cands)
    return [cands[int((j + 0.5) * m / n)] for j in range(n)]


def choose_slices(cands: list[int], areas: dict[str, np.ndarray], max_slices: int, cover_area: int,
                  min_class_slices: int, max_extra: int) -> tuple[list[int], int]:
    """Slices of one patient: max_slices base slices at the centres of equal parts of the candidate list, then up to
    max_extra coverage slices. A structure is short while fewer than min(min_class_slices, its candidate slices with
    >= cover_area px) chosen slices show it with >= cover_area px; each coverage step adds the candidate that shows the
    most short structures with >= cover_area px (ties: most of their pixels, then the lower slice index).
    Returns (sorted slice indices, coverage slices added)."""
    chosen = set(even_picks(cands, max_slices))
    if not cands:
        return [], 0
    names = sorted(areas)
    seen = np.stack([areas[n][cands] >= cover_area for n in names]) if names else np.zeros((0, len(cands)), bool)
    px = np.stack([areas[n][cands] for n in names]) if names else np.zeros((0, len(cands)), np.int64)
    need = np.minimum(min_class_slices, seen.sum(axis=1))
    pos = {k: j for j, k in enumerate(cands)}
    added = 0
    for _ in range(max(0, max_extra)):
        have = seen[:, [pos[k] for k in sorted(chosen)]].sum(axis=1) if chosen else np.zeros(len(names), int)
        short = np.flatnonzero(have < need)
        if not short.size:
            break
        gain = seen[short].sum(axis=0)
        gain[[pos[k] for k in chosen]] = 0
        if int(gain.max(initial=0)) == 0:
            break
        pix = np.where(seen[short], px[short], 0).sum(axis=0)
        best = max(range(len(cands)), key=lambda j: (int(gain[j]), int(pix[j]), -cands[j]))
        chosen.add(cands[best])
        added += 1
    return sorted(chosen), added


def structure_boxes(mask: np.ndarray, max_pieces: int, min_area: int, max_outside: float) -> tuple[list[list[float]], str]:
    """Boxes of one structure on one slice: around its k <= max_pieces largest 8-connected pieces, with k the smallest
    count whose pieces hold >= 1 - max_outside of its pixels, when each of them is >= min_area px. Returns (boxes
    [[x, y, w, h], ...] largest piece first, 'ok') or ([], 'absent' | 'split' | 'small')."""
    lab, n = ndimage.label(mask, structure=EIGHT)
    if not n:
        return [], "absent"
    sizes = np.bincount(lab.ravel())[1:]
    order = sorted(range(n), key=lambda i: (-int(sizes[i]), i))
    total = float(sizes.sum())
    k = next((k for k in range(1, max(1, max_pieces) + 1)
              if float(sizes[order[:k]].sum()) >= (1.0 - max_outside) * total), None)
    if k is None:
        return [], "split"
    if any(int(sizes[i]) < min_area for i in order[:k]):
        return [], "small"
    objs = ndimage.find_objects(lab)
    out = []
    for i in order[:k]:
        ys, xs = objs[i]
        out.append([float(xs.start), float(ys.start), float(xs.stop - xs.start), float(ys.stop - ys.start)])
    return out, "ok"


def slice_region(px: dict[str, int], regions: dict[str, str | None]) -> tuple[str | None, str | None]:
    """(body part, lead structure) of a slice from the visible pixels per structure: the region shared by the most
    structures (ties: larger total area, then name), and the largest structure of that region; (None, None) when no
    visible structure has a region."""
    votes: dict[str, list[int]] = {}
    for n, a in px.items():
        if regions.get(n):
            votes.setdefault(regions[n], []).append(a)
    if not votes:
        return None, None
    body = max(votes, key=lambda r: (len(votes[r]), sum(votes[r]), r))
    lead = max((n for n in px if regions.get(n) == body), key=lambda n: (px[n], n))
    return body, lead


def window_for(seed_key: str, patient: str, sop: str, windows: list[list[float]], region: str | None,
               region_windows: dict[str, list[list[float]]], region_prob: float) -> tuple[float, float]:
    """[center, width] HU of one slice, drawn by a generator seeded by (download group, patient, SOPInstanceUID): a
    region_windows[region] window with probability region_prob, otherwise one of windows."""
    rng = random.Random(f"{seed_key}::{patient}::{sop}")
    pick = windows
    if region and region_windows.get(region) and rng.random() < region_prob:
        pick = region_windows[region]
    c, w = rng.choice(pick)
    return float(c), float(w)


def _write_png(arr: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.{os.getpid()}.tmp.png")
    Image.fromarray(arr).save(tmp)
    os.replace(tmp, path)


# ---- per-patient worker -------------------------------------------------------------------------------------------
def _contour_polygons(rs: dict, use: dict[str, int], ix: dict, p: dict, f: int, stats: Counter) -> dict | None:
    """Native -> {slice index: [polygons on the output grid]}; None when a contour cannot be placed."""
    slices, normal = ix["slices"], slice_normal(ix["iop"])
    positions = np.array([s["pos"] for s in slices])
    sop_index = {s["sop"]: k for k, s in enumerate(slices)}
    tol = p["z_tol_frac"] * ix["spacing"]
    polys: dict[str, dict[int, list[np.ndarray]]] = {}
    for name, num in sorted(use.items()):
        per: dict[int, list[np.ndarray]] = {}
        for c in rs["contours"].get(num) or []:
            if c["type"] != CLOSED:
                stats[f"contours_ignored:{c['type'] or 'no_type'}"] += 1
                continue
            k, how = place_contour(c["points"], normal, positions, sop_index, c["sops"], tol)
            if k is None:
                stats[f"skip:contour_{how}"] += 1
                stats[f"contour_{how}:{name}"] += 1
                return None
            stats[f"contours_placed_by:{how}"] += 1
            per.setdefault(k, []).append(to_pixels(c["points"], slices[k]["ipp"], ix["iop"], ix["row_sp"],
                                                   ix["col_sp"], f))
        if per:
            polys[name] = per
    return polys


def process_patient(job: dict) -> tuple[dict | None, dict]:
    """Checks, rasterised structures, sampled slices and their PNGs for one patient (runs in a worker process)."""
    import pydicom
    p, stats, pid = job["params"], Counter(), job["patient"]
    rs = read_structure_set(Path(job["rtstruct"]))
    if "error" in rs:
        stats[f"skip:rtstruct_{rs['error']}"] += 1
        return None, dict(stats)
    if rs["series"] != [job["ct_uid"]]:
        stats["skip:rtstruct_references_other_series"] += 1
        return None, dict(stats)
    contoured = {num for num, cs in rs["contours"].items() if cs}
    use, events = resolve_rois(rs["rois"], contoured, set(p["names"]), p["aliases"], p["ignore_rois"],
                               p["duplicates"])
    stats.update(events)
    for e in events:
        if e.startswith(("roi_dropped_", "roi_only_duplicate_contoured:")):
            stats[f"{e}:{pid}"] += 1
    ix = ct_index(Path(job["ct_dir"]))
    if "error" in ix:
        stats[f"skip:ct_{ix['error']}"] += 1
        return None, dict(stats)
    if {rs["frames"][num] for num in use.values()} - {ix["frame"]}:
        stats["skip:frame_of_reference_differs"] += 1
        return None, dict(stats)
    flips = display_flips(ix["iop"])
    if flips is None:
        stats["skip:ct_not_axial"] += 1
        return None, dict(stats)
    if abs(ix["row_sp"] - ix["col_sp"]) > 1e-3:
        stats["skip:ct_pixels_not_square"] += 1
        return None, dict(stats)
    dropped: dict[str, str] = {}
    for name in sorted(set(p["exclude_structures"].get(pid, [])) & set(use)):
        dropped[name] = "excluded"
        del use[name]
    for name in sorted(use):
        ok = sex_allows(name, ix["sex"], p["sex_rules"])
        if ok is None:
            stats[f"sex_not_checked:{name}"] += 1
        elif not ok:
            dropped[name] = f"sex_{ix['sex']}"
            del use[name]
    names, slices = p["names"], ix["slices"]
    f = reduce_factor(ix["shape"], p["max_side"])
    shape = (ix["shape"][0] // f, ix["shape"][1] // f)
    px_mm = ix["row_sp"] * f
    if f > 1:
        stats[f"ct_reduced_by:{f}"] += 1
    polys = _contour_polygons(rs, use, ix, p, f, stats)
    if polys is None:
        return None, dict(stats)
    if not polys:
        stats["skip:no_native_contours"] += 1
        return None, dict(stats)

    # pass 1: every contoured slice of every structure -> area, centroid x, pairwise overlap
    areas = {n: np.zeros(len(slices), np.int64) for n in polys}
    cxk = {n: np.full(len(slices), np.nan) for n in polys}       # per-slice centroid x (patient LPS mm)
    mid = np.full(len(slices), np.nan)                            # per-slice midline reference x
    pair_ov: Counter = Counter()                                  # pair_key -> shared pixels over all slices
    lateral = {n: s for left, right in p["laterality_pairs"] for n, s in ((left, 1.0), (right, -1.0))}
    side_px: Counter = Counter()                                  # lateral structure px on slices with a midline reference
    wrong_px: Counter = Counter()                                 # ... of them in pieces on the wrong side (wrong_side_px)
    on_midline = {n: np.zeros(len(slices), bool) for n in p["airway_labels"] if n in polys}   # midline_only per slice
    for k in sorted({k for per in polys.values() for k in per}):
        masks, boxes = {}, {}
        for name, per in polys.items():
            if k in per:
                m = rasterize_even_odd(per[k], shape)
                b = _bbox(m)
                if b is not None:
                    masks[name], boxes[name] = m, b
        for name, m in masks.items():
            n_px = int(m.sum())
            areas[name][k] = n_px
            stats[f"roi_px:{name}"] += n_px
            rows, cols = np.nonzero(m)
            cxk[name][k] = pixel_x_mm(float(cols.mean()), float(rows.mean()), slices[k]["ipp"], ix["iop"],
                                      ix["row_sp"], ix["col_sp"], f)
        ref = next((n for n in p["midline"] if n in masks), None)
        if ref is not None:
            mid[k] = cxk[ref][k]
            for name in sorted((set(lateral) | set(on_midline)) & set(masks)):
                r0, r1, c0, c1 = boxes[name]
                pieces = piece_offsets(masks[name][r0:r1, c0:c1], float(mid[k]), slices[k]["ipp"], ix["iop"],
                                       ix["row_sp"], ix["col_sp"], f, (r0, c0))
                if name in lateral:
                    side_px[name] += int(areas[name][k])
                    wrong_px[name] += wrong_side_px(pieces, lateral[name], p["wrong_side_margin_mm"])
                if name in on_midline:
                    on_midline[name][k] = midline_only(pieces, p["airway_midline_mm"])
        for a_, b_ in itertools.combinations(sorted(masks), 2):
            ov = overlap_px(masks[a_], boxes[a_], masks[b_], boxes[b_])
            if ov:
                stats[f"overlap_px:{a_}&{b_}"] += ov
                pair_ov[pair_key(a_, b_)] += ov
    present = {n for n in polys if areas[n].any()}
    # plausibility of each structure as a whole (before the side checks, so a broken structure cannot move a centroid)
    zpat = np.array([float(s["ipp"][2]) for s in slices])        # patient z of every slice (+ = superior)
    vox = px_mm * px_mm * ix["spacing"] / 1000.0                  # mL per label-map pixel of one slice
    vol = {n: float(areas[n].sum()) * vox for n in present}
    ovm = {k: v * vox for k, v in pair_ov.items()}
    if p["promiscuous"]:
        q = p["promiscuous"]
        for name in promiscuous_structures(vol, ovm, q["frac"], q["n"], q["min_ml"], p["nested_ok"]):
            dropped.setdefault(name, "promiscuous")
    for name in leaking(ovm, present, p["leak_labels"], p["leak_into"], p["leak_min_ml"]):
        dropped.setdefault(name, "leak")
    if p["z_gap_mm"] > 0:
        for name in sorted(present - p["z_gap_ok"]):
            if largest_z_gap(areas[name], zpat, p["speck_area"]) >= p["z_gap_mm"]:
                dropped.setdefault(name, "z_gap")
    if p["order_reference"]:
        zr = {}
        for name in sorted(present - set(dropped)):
            ks = np.flatnonzero(areas[name] >= p["speck_area"])
            if ks.size:
                w = areas[name][ks].astype(np.float64)
                zr[name] = (float(zpat[ks].min()), float(zpat[ks].max()), float(np.average(zpat[ks], weights=w)),
                            float(w.sum()))
        if any(n in zr for n in p["order_reference"]):
            for name in region_order_violations(zr, p["regions"], p["order_reference"]):
                dropped.setdefault(name, "region_order")
        else:
            stats["region_order_not_checked"] += 1
    live = present - set(dropped)
    centroid = {n: float(np.nansum(cxk[n] * areas[n]) / areas[n].sum()) for n in live}
    for left, right in p["laterality_pairs"]:
        lat = laterality_ok(centroid.get(left), centroid.get(right))
        if lat is False:
            for name in (left, right):
                dropped.setdefault(name, "laterality")
        elif lat is None and (left in live or right in live):
            stats[f"laterality_not_checked:{left}|{right}"] += 1
        for name, sign in ((left, 1.0), (right, -1.0)):
            if name not in live:
                continue
            if wrong_px[name]:
                stats[f"wrong_side_px:{name}"] += wrong_px[name]
            if p["max_wrong_side_frac"] is not None and side_px[name] and \
                    wrong_px[name] > p["max_wrong_side_frac"] * side_px[name]:
                dropped.setdefault(name, "wrong_side")
            off = midline_offset(cxk[name], areas[name], mid)
            if off is None:
                stats[f"midline_not_checked:{name}"] += 1
            elif sign * off <= 0:
                dropped.setdefault(name, "midline")
    for name, why in sorted(dropped.items()):
        stats[f"roi_dropped:{why}:{name}:{pid}"] += 1
    for name in sorted(set(names) - present):
        stats[f"patients_without:{name}"] += 1
    keep = sorted(present - set(dropped))
    if not keep:
        stats["skip:no_usable_structure"] += 1
        return None, dict(stats)
    skip_why: dict[str, dict[int, str]] = {}                      # native -> {slice: why it stays unlabelled there}
    limits = {n: band_limit(areas[n], zpat, p["label_band"][n], p["speck_area"])
              for n in sorted(set(p["label_band"]) & set(keep))}
    for group in p["label_band_groups"]:                          # members share the highest of their own limits
        shared = [limits[n] for n in group if limits.get(n) is not None]
        for n in group:
            if limits.get(n) is not None:
                limits[n] = max(shared)
    for name, lim in sorted(limits.items()):
        inside = label_band(areas[name], zpat, p["label_band"][name], p["speck_area"], lim)
        contoured = areas[name] > 0
        stats[f"band_slices_in:{name}"] += int((contoured & inside).sum())
        stats[f"band_slices_out:{name}"] += int((contoured & ~inside).sum())
        for k in np.flatnonzero(contoured & ~inside):
            skip_why.setdefault(name, {})[int(k)] = "below_band"
    for name in sorted(set(on_midline) & set(keep)):
        run = top_run(on_midline[name], areas[name], zpat, p["speck_area"])
        if run.any():
            stats[f"airway_slices:{name}"] += int(run.sum())
            stats[f"patients_with_airway_slices:{name}"] += 1
        for k in np.flatnonzero(run):
            skip_why.setdefault(name, {}).setdefault(int(k), "airway")
    lab_areas = {n: areas[n].copy() for n in keep}                # areas where a structure may be labelled
    for name, ks in skip_why.items():
        lab_areas[name][sorted(ks)] = 0
    order = paint_sequence({n: int(areas[n].sum()) for n in keep}, p["paint_first"])
    organ = [n for n in keep if n not in p["envelope"]]
    regional = [n for n in organ if p["regions"].get(n)]          # structures that decide a slice's body part
    reg_px = np.sum([lab_areas[n] for n in regional], axis=0) if regional else np.zeros(len(slices), np.int64)
    lo, hi = p["edge_skip"], len(slices) - p["edge_skip"]
    cands = [k for k in range(max(0, lo), max(0, hi)) if reg_px[k] >= p["min_area"]]
    chosen, extra = choose_slices(cands, {n: lab_areas[n] for n in organ}, p["max_slices"], p["cover_area"],
                                  p["min_class_slices"], p["max_extra"])
    stats["coverage_slices"] += extra
    if not chosen:
        stats["skip:no_candidate_slice"] += 1
        return None, dict(stats)
    tag = display_tag(*flips)
    stats[f"display:{tag.strip('_') or 'as_stored'}"] += 1
    out_dir, mask_dir = Path(job["out_dir"]), Path(job["mask_dir"])
    out = []
    for k in chosen:
        s = slices[k]
        own, unlabelled = {}, {}
        for name in keep:
            if k not in polys[name]:
                continue
            why = skip_why.get(name, {}).get(k)
            if why:                                                # contoured here, but below its band / airway
                unlabelled[name] = why
                stats[f"slices_{why}:{name}"] += 1
                continue
            m, removed, filled = clean_mask(rasterize_even_odd(polys[name][k], shape), p["speck_area"])
            stats["specks_removed"] += removed
            stats["holes_filled"] += filled
            if m.any():
                own[name] = flip(m, *flips)
        lm, px, hidden, small = paint_label_map(own, order, names, p["label_min_px"], shape)
        for name in hidden:
            stats[f"label_hidden_by_paint_order:{name}"] += 1
        for name in small:
            stats[f"label_below_min_px:{name}"] += 1
        body, lead = slice_region(px, p["regions"])
        if not px or body is None:
            stats["skip:slice_without_region_structure"] += 1
            continue
        labels = [lead] + sorted(n for n in px if n != lead)
        boxes, box_labels = [], []
        for name in sorted(px, key=lambda n: names[n]):
            if name in p["mask_only"]:
                continue
            bs, why = structure_boxes(own[name], p["box_instances"].get(name, 1), p["box_min_area"], p["max_outside"])
            if not bs:
                stats[f"slices_without_box:{name}:{why}"] += 1
                continue
            boxes += bs
            box_labels += [name] * len(bs)
        win = window_for(p["seed_key"], pid, s["sop"], p["windows"], body, p["region_windows"], p["region_prob"])
        stats[f"window:{win[0]:g}/{win[1]:g}"] += 1
        stem = f"{Path(s['file']).stem}_c{win[0]:g}_w{win[1]:g}{tag}" + (f"_d{f}" if f > 1 else "")
        ipath = out_dir / pid / f"{stem}.png"
        if not ipath.exists():
            a = pydicom.dcmread(Path(job["ct_dir"]) / s["file"]).pixel_array.astype(np.float32)
            hu = block_mean(a * s["slope"] + s["intercept"], f)
            img = (np.clip((hu - (win[0] - win[1] / 2)) / win[1], 0, 1) * 255).round().astype(np.uint8)
            _write_png(flip(img, *flips), ipath)
            stats["slice_pngs_written"] += 1
        mpath = mask_dir / pid / f"{Path(s['file']).stem}.png"
        _write_png(lm, mpath)
        stats[f"slices_body_part:{body}"] += 1
        out.append({"image": str(ipath), "mask": str(mpath), "file": s["file"], "slice": k,
                    "pos_mm": round(s["pos"], 3), "ct_window": list(win), "labels": labels, "body_part": body,
                    "mask_values": {str(names[n]): n for n in sorted(px, key=lambda n: names[n])},
                    "mask_labels": sorted(px), "boxes": boxes, "box_labels": box_labels, "unlabelled": unlabelled})
    if not out:
        stats["skip:no_usable_slice"] += 1
        return None, dict(stats)
    res = {"size": [shape[1], shape[0]], "slices": out, "display": tag.strip("_") or "as_stored", "factor": f,
           "pixel_mm": round(px_mm, 5), "slice_mm": round(ix["spacing"], 3), "dropped": dropped}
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
def holdout_side(ctx: Context, patient: str) -> str:
    """'train' | 'holdout': core's group hash of the patient (keyed by the download group, or by holdout_namespace when
    set); a patient listed in holdout_groups takes the hash of the other entry's group under holdout_namespace (the side
    that entry's own records take)."""
    ns = ctx.args.get("holdout_namespace")
    mapped = (ctx.args.get("holdout_groups") or {}).get(patient)
    if mapped:
        ctx.stats["holdout_mirrored_patients"] += 1
        return Context({"id": ns}, ctx.raw, ctx.work, ctx.args).assign(mapped)
    return Context({"id": ns}, ctx.raw, ctx.work, ctx.args).assign(patient) if ns else ctx.assign(patient)


def _params(ctx: Context) -> dict:
    a = ctx.args
    natives = [lab["native"] for lab in ctx.entry["labels"]]
    nat = set(natives)
    if len(natives) > 255:
        raise AdapterError("pediatric_ct_seg: more than 255 natives do not fit the uint8 label map")
    regions = {n: (o or {}).get("body_part") for n, o in
               ((ctx.entry.get("metadata") or {}).get("per_class_overrides") or {}).items()}
    region_free = set(a.get("region_free_labels") or [])
    pairs = [list(x) for x in a.get("laterality_pairs") or []]
    p = {"names": {n: i + 1 for i, n in enumerate(natives)},
         "regions": {n: r for n, r in regions.items() if n not in region_free},       # the structures that vote
         "aliases": {str(k): str(v) for k, v in (a.get("roi_aliases") or {}).items()},
         "ignore_rois": set(a.get("ignore_rois") or []),
         "duplicates": {str(k): str(v) for k, v in (a.get("duplicate_rois") or {}).items()},
         "exclude_structures": {str(k): list(v) for k, v in (a.get("exclude_structures") or {}).items()},
         "sex_rules": {str(k): str(v).upper() for k, v in (a.get("sex_rules") or {}).items()},
         "laterality_pairs": pairs, "paint_first": list(a.get("paint_first") or []),
         "envelope": set(a.get("envelope_labels") or []), "mask_only": set(a.get("mask_only_labels") or []),
         "midline": list(a.get("midline_labels") or []),
         "box_instances": {str(k): int(v) for k, v in (a.get("box_instances") or {}).items()},
         "z_tol_frac": float(a.get("z_tol_frac", 0.1)), "max_side": int(a.get("max_side", 512)),
         "speck_area": int(a.get("speck_area", 16)), "label_min_px": int(a.get("label_min_px", 16)),
         "edge_skip": int(a.get("edge_slices_skip", 2)), "min_area": int(a.get("min_area", 30)),
         "max_slices": int(a.get("max_slices", 16)), "cover_area": int(a.get("cover_area", 50)),
         "min_class_slices": int(a.get("min_class_slices", 2)), "max_extra": int(a.get("max_extra", 8)),
         "box_min_area": int(a.get("box_min_area", 16)), "max_outside": float(a.get("max_outside_frac", 0.1)),
         "windows": [[float(c), float(w)] for c, w in a.get("ct_windows") or [[40, 400], [50, 350], [60, 300]]],
         "region_windows": {str(r): [[float(c), float(w)] for c, w in ws]
                            for r, ws in (a.get("region_windows") or {}).items()},
         "region_prob": float(a.get("region_window_prob", 0.5)),
         "seed_key": (ctx.entry.get("source") or {}).get("download_group") or ctx.entry["id"],
         # plausibility rules (each off unless its adapter_args are set)
         "nested_ok": {tuple(str(n) for n in x) for x in a.get("nested_ok") or []},
         "promiscuous": None, "leak_labels": [str(n) for n in a.get("leak_labels") or []],
         "leak_into": [str(n) for n in a.get("leak_into") or []], "leak_min_ml": float(a.get("leak_min_ml", 1.0)),
         "z_gap_mm": float(a.get("z_gap_mm") or 0), "z_gap_ok": {str(n) for n in a.get("z_gap_ok") or []},
         "order_reference": [str(n) for n in a.get("order_reference") or []],
         "max_wrong_side_frac": (None if a.get("max_wrong_side_frac") is None else float(a["max_wrong_side_frac"])),
         "wrong_side_margin_mm": float(a.get("wrong_side_margin_mm", 5.0)),
         "label_band": {str(k): float(v) for k, v in (a.get("label_band_frac") or {}).items()},
         "label_band_groups": [[str(n) for n in g] for g in a.get("label_band_groups") or []],
         "airway_labels": [str(n) for n in a.get("airway_labels") or []],
         "airway_midline_mm": float(a.get("airway_midline_mm", 15.0))}
    if a.get("promiscuous"):
        q = a["promiscuous"]
        p["promiscuous"] = {"frac": float(q.get("frac", 0.5)), "n": int(q.get("n", 2)),
                            "min_ml": float(q.get("min_ml", 1.0))}
    if any(len(x) != 2 for x in p["nested_ok"]):
        raise AdapterError("pediatric_ct_seg: nested_ok entries are [inner, outer] pairs")
    if p["promiscuous"] and not (0 < p["promiscuous"]["frac"] <= 1 and p["promiscuous"]["n"] >= 1):
        raise AdapterError("pediatric_ct_seg: promiscuous needs 0 < frac <= 1 and n >= 1")
    if bool(p["leak_labels"]) != bool(p["leak_into"]) or p["leak_min_ml"] <= 0:
        raise AdapterError("pediatric_ct_seg: leak_labels and leak_into go together, with leak_min_ml > 0")
    if (p["max_wrong_side_frac"] is not None and not 0 <= p["max_wrong_side_frac"] < 1) or p["wrong_side_margin_mm"] < 0:
        raise AdapterError("pediatric_ct_seg: need 0 <= max_wrong_side_frac < 1 and wrong_side_margin_mm >= 0")
    if any(not 0 < v <= 1 for v in p["label_band"].values()):
        raise AdapterError("pediatric_ct_seg: label_band_frac values lie in (0, 1]")
    if any(not set(g) <= set(p["label_band"]) for g in p["label_band_groups"]):
        raise AdapterError("pediatric_ct_seg: label_band_groups members need a label_band_frac")
    if p["airway_labels"] and (p["airway_midline_mm"] <= 0 or not p["midline"]):
        raise AdapterError("pediatric_ct_seg: airway_labels need airway_midline_mm > 0 and midline_labels")
    bad = {k for k in ("ignore_rois", "duplicates", "aliases") if set(p[k]) & nat}
    if bad:
        raise AdapterError(f"pediatric_ct_seg: {sorted(bad)} may not list a native as a raw ROI name")
    for key in ("aliases", "duplicates"):
        if not set(p[key].values()) <= nat:
            raise AdapterError(f"pediatric_ct_seg: {key} must map to natives")
    named = set(p["sex_rules"]) | set(p["paint_first"]) | p["envelope"] | p["mask_only"] | set(p["box_instances"]) | \
        {n for pair in pairs for n in pair} | {n for v in p["exclude_structures"].values() for n in v} | region_free | \
        set(p["midline"]) | {n for x in p["nested_ok"] for n in x} | set(p["leak_labels"]) | set(p["leak_into"]) | \
        p["z_gap_ok"] | set(p["order_reference"]) | set(p["label_band"]) | set(p["airway_labels"])
    if not named <= nat:
        raise AdapterError(f"pediatric_ct_seg: adapter_args name unknown natives {sorted(named - nat)}")
    if any(len(pair) != 2 for pair in pairs) or not set(p["sex_rules"].values()) <= {"M", "F"}:
        raise AdapterError("pediatric_ct_seg: laterality_pairs are [left, right]; sex_rules values are M or F")
    if not set(regions) <= nat or not any(p["regions"].values()):
        raise AdapterError("pediatric_ct_seg: metadata.per_class_overrides must name natives with a body_part (besides "
                           "the region_free_labels)")
    if not 0 < p["z_tol_frac"] < 0.5 or not 0 <= p["max_outside"] < 0.5 or not p["windows"] or p["max_slices"] < 1:
        raise AdapterError("pediatric_ct_seg: need 0 < z_tol_frac < 0.5, 0 <= max_outside_frac < 0.5, ct_windows and "
                           "max_slices >= 1")
    if not set(p["region_windows"]) <= {r for r in regions.values() if r}:
        raise AdapterError("pediatric_ct_seg: region_windows must be keyed by per_class_overrides regions")
    return p


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    if not ctx.usable("train"):                    # no official split: every patient is train/val
        return
    if a.get("holdout_groups") and not a.get("holdout_namespace"):
        raise AdapterError("pediatric_ct_seg: holdout_groups needs holdout_namespace")
    params = _params(ctx)
    root = ctx.raw / a.get("root", "_fetch/tcia")
    assert_not_quarantined(root)
    exclude = set(a.get("exclude_patients") or [])
    jobs = []
    for pdir in sorted(root.glob(a.get("patient_glob", "Pediatric-CT-SEG-*"))):
        if not pdir.is_dir():
            continue
        pid = pdir.name
        if not PATIENT.match(pid):
            ctx.stats["skip:unparsed_patient_dir"] += 1
            continue
        if pid in exclude:                         # before any file of the patient is read
            ctx.stats["skip:excluded_patient"] += 1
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
                     "params": params, "out_dir": str(ctx.raw / "_derived" / "slices"),
                     "mask_dir": str(ctx.raw / "_derived" / "masks" / ctx.entry["id"])})
    ctx.stats["patients:jobs"] = len(jobs)
    workers = max(1, min(MAX_WORKERS, int(a.get("workers", MAX_WORKERS))))
    for job, (res, st) in _run(jobs, workers):
        ctx.stats.update(st)
        if res is None:
            continue
        pid = job["patient"]
        ctx.stats["patients:with_records"] += 1
        side = holdout_side(ctx, pid)
        rel = Path(job["ct_dir"]).relative_to(ctx.raw).as_posix()
        for sl in res["slices"]:
            rec = ctx.record(Path(sl["image"]), f"{rel}/{sl['file']}", "train", group_override=pid,
                             labels=sl["labels"], boxes=sl["boxes"], box_labels=sl["box_labels"], mask=sl["mask"],
                             mask_values=sl["mask_values"], mask_labels=sl["mask_labels"], count=None,
                             size=res["size"])
            rec.update(split=side, series_uid=job["ct_uid"], slice_index=sl["slice"], slice_pos_mm=sl["pos_mm"],
                       ct_window=sl["ct_window"], body_part=sl["body_part"], display=res["display"],
                       reduce_factor=res["factor"], pixel_mm=res["pixel_mm"], slice_mm=res["slice_mm"],
                       rois_dropped=res["dropped"], rois_unlabelled=sl["unlabelled"])
            yield rec
