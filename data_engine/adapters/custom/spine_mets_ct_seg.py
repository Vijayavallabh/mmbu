"""Spine-Mets-CT-SEG adapter (registry entries spine_mets_ct_vertebrae and spine_mets_ct_lesion_type; download_group
spine_mets_ct_seg). One module serves both entries: adapter_args.mode (vertebrae | lesion_type) selects the label space,
and each entry emits only its own labels. Both modes share the series checks, the SEG decoding, the clean-up of the
level label map, the CT geometry and the display transform.

Layout (TCIA Version 1 through data_engine.download; fetch_config.yaml spine_mets_ct_seg.tcia.collection files each series
under its PatientID; verified 2026-10-19) under <raw> = /home/prachh/work/mmbu/raw/spine_mets_ct_seg:
  _fetch/tcia/<PatientID>/<SeriesInstanceUID>/NNNNNNNN.dcm   55 patients (5-digit PatientIDs 10250-15094), each with
      exactly one axial CT series (221-2,124 files) and one SEG series ('Spine Segmentation', one multi-frame file),
      every series with the fetcher's .done marker; _fetch/tcia/_manifests/ is never read.
  _downloads/Spine-Mets-CT-SEG_Clinical.xlsx   sheets 'Data Dictionary' and 'Spine-Mets-CT-SEG' (55 rows, one per patient).
A patient is used only with exactly one finished CT series and one single-file SEG (Modality from each series' first
header); there is no official split, so every patient is train/val and no file has to be avoided.

CT: all 55 series are axial head-first supine (ImageOrientationPatient [1,0,0,0,1,0], 512 x 512, square pixels 0.66-0.94
mm, slices 0.5-3 mm, no gantry tilt). ct_index() sorts slices by ImagePositionPatient z and requires one geometry and even
spacing; 13653 stores every slice three times (2,124 files, 708 positions): the copy with the lowest InstanceNumber is
kept and three spread copies are checked pixel-identical. HU = stored value x RescaleSlope + RescaleIntercept.
SEG: BINARY 1-bit, Manufacturer QIICR (dcmqi), SegmentAlgorithmType SEMIAUTOMATIC 'SlicerEditor'. 5-17 segments per patient
named 'T1 vertebra' ... 'L5 vertebra' by SegmentLabel (identical to SegmentedPropertyType CodeMeaning), 782 segments in
all; a segment label outside adapter_args.segment_level skips the patient. Each frame is placed on the CT slice its
DerivationImageSequence > SourceImageSequence SOP Instance UID names, never by order: every SEG stores the shared
PlaneOrientationSequence [1,0,0,0,-1,0] over slices with [1,0,0,0,1,0], so frame rows run anterior and the frame's
ImagePositionPatient is the slice's last row; frame_mapping() derives that from both geometries and stops the patient on
any other relation (off-plane, sub-pixel offset, different spacing). Check on all 55 patients: median HU under the
masks 131-487, but 10-134 with the label map mirrored front to back; level centroids descend T1 -> L5 in every patient.

Clean-up of the level label map (load_patient), in this order (stats in parentheses):
  1. Fragments (fragments_dropped, fragment_voxels_dropped, fragment_dropped_large:<patient>:<level> for >= 100 mm3):
     per level, its largest 26-connected component is the vertebra; another component is kept only when its bounding
     box lies inside that component's bounding box grown by fragment_near_mm. The rest are stray pieces of other
     structures carrying the level's label (e.g. 1.1 cm3 of 'T7 vertebra' 22 cm below T7 in 10355, a 29-cm thread of
     'L4 vertebra' in 14655).
  2. Blanked slices (vertebra_cut_by_blanked_slices:<level>, blanked_slices): the release blanks the anatomy above the
     neck (preprint: 'no anatomy above the neck'); in 11 patients the top 8-39 slices of the loaded range (248 in
     all, never the bottom ones; run of 2026-10-19) are air only
     (<= blank_max_hu everywhere around the spine; the blank starts at a whole-slice boundary) although the scan range
     continues. They are treated as outside the scan: removed from the volume, and a vertebra with mask voxels on them
     (T1 of 10355, 12855, 14487 and 15027; the SEG was drawn before the blanking) is erased. Blank slices between
     non-blank ones would stop the patient.
  3. Scan edge (vertebra_at_scan_edge:<reason>:<level>): a vertebra whose body reaches the first or last visible slice
     is cut by the field of view and is erased (edge_truncation). The preprint says partially visible end vertebrae were
     not annotated, but in the run of 2026-10-19 46 end levels reach the edge: 30 erased (29 'body_cut', 1 'small'; e.g.
     10456 'T8 vertebra' keeps 5.7 of about 30 cm3) and 16 kept, where only processes reach it
     (vertebra_at_scan_edge_kept:<level>).
  Erased vertebrae stay visible but unlabelled, as the dataset's own unannotated end vertebrae; masks never overlap.
Level gaps: the levels of a patient's SEG should form one run. Four runs miss one mid-run level; the spacing of the
level centroids across the gap and the mid-sagittal plane (reviewed 2026-10-19) tell a dropped segment from a
mis-numbered run: 13641 (L1 -> L3 64.5 mm against 30-32 mm steps; an unmasked L2 body between them, and counted up from
the sacrum the labels fit) and 14659 (an unmasked vertebra between L1 and L3, cervical spine above T1) are dropped
segments and are listed in level_gaps_confirmed; in 14439 (T11 -> L1 32.2 mm) and 15094 (T7 -> T9 23.1 mm) the labels
skip a number between adjacent vertebrae, so some level names are wrong and both patients are skipped in both entries
(skip:level_gap_not_confirmed). Classes are joined by level name, so a mis-numbered run would also mislabel lesions.

Display: arrays (z, y, x) = inferior -> superior, anterior -> posterior, patient right -> left, from the direction
cosines (axial_flips). Axial images: anterior up, patient right on the viewer's left; sagittal: superior up, anterior
left; coronal: superior up, patient right on the viewer's left. Non-axial planes are resampled to square pixels at the
in-plane spacing (bilinear image, nearest label map). Window: one of ct_windows (bone windows [center, width]) per
image, drawn by a generator seeded by (download group, patient, image key). 2D clean-up on every rendered plane: 8-
connected pieces under speck_px pixels are erased per level, so masks, label sets and boxes agree. A level counts as
shown on a plane only with >= min_fraction of its largest cross-section in that view. PNGs (image and label map) are
rewritten atomically on every run under <raw>/_derived/<mode>/<PatientID>/<key>[_mask].png.

Mode vertebrae (label space: the 17 level natives). Level names must be countable from the image (anchor rule): a run
of levels is used only when it starts at a labelled T1 with >= anchor_view_mm of visible anatomy above it (C7, the
cervicothoracic junction) or ends at a labelled L5 with >= anchor_view_mm below it (the sacrum). Per contiguous run with
an anchor, choose_windows() keeps the whole run when its crop (with margins) is at most max_aspect times taller than
deep, else up to window_max levels from each usable anchor, plus the whole run unsplit when the anchored windows leave
levels uncovered and the run is at most max_column_aspect. Each window is rendered on sagittal planes through the median
left-right centroid of its levels (plus sagittal_offsets_mm) and on the coronal plane that cuts the vertebral bodies of
the longest anchored part of the window (body_ranges(): the most anterior component on the sagittal plane through each
vertebra; a plane counts as cutting a body inside its anterior-posterior extent shrunk by body_inset at both ends). On
each plane the shown levels are split into contiguous parts; only parts that still start (end) at the window's anchor and
hold >= min_part_levels levels give a record. Crop: the part's mask extents plus margin_mm, anchor_margin_mm beyond a
used anchor and gap_margin_mm next to a missing level; only the part's levels stay in the label map. Record: label map
(value 1 + level index; mask_values -> natives), labels = mask_labels = the levels shown, one box per level (sagittal:
its body, the most anterior 8-connected component holding >= body_min_frac of its largest component's pixels; coronal:
its largest component; >= box_min_area px), count None, plus plane, plane_index, levels and anchors.

Mode lesion_type (label space Not-involved / Lytic / Blastic / Mixed). Classes come from the workbook, sheet
labels_sheet: column case_column joins the PatientID; class_columns {header: native} hold level lists ('T2 T3', 'L3,L4',
'L5, L4'; parse_level_list) and text_column ('Vertebrae with Lesions') the experts' free text ('Mixed lesion; L3, Small
Blastic lesions: L5, L4', 'Hemangioma (noncancerous Tumor): T8', 'No lesions observed'; parse_lesion_text). join_classes()
per masked vertebra: listed in exactly one class column and with the same class in the text -> that class; listed in no
column and not in the text -> 'Not-involved'; in two columns, with another class in the text (12855: text 'Mixed
lesions: L3, T12, L4', column Lytic) or only in the text (10250 T8 hemangioma) -> skipped and counted; a listed level
without a mask (outside T1-L5 such as S1 of 14434, or not segmented) is counted; an unparsable cell or text stops the
patient. The column totals reproduce the preprint (58 blastic, 54 lytic plus S1, 71 mixed). Erased vertebrae (clean-up
steps 2-3) lose their class (stats vertebra_dropped:<reason>:<class>). Records per vertebra: axial slices through its
vertebral BODY (body_profile: its voxels inside the body's anterior-posterior extent from body_ranges), at
lesion_axial_fracs of the body's craniocaudal extent (Not-involved: normal_axial_fracs), restricted to the central
axial_central part of that extent and to slices with >= axial_min_fraction of the body's largest cross-section. The whole
vertebra's extent is not used: thoracic laminae and spinous processes hang over the next vertebra, so its slices could
show the target's arch alone beside the neighbour's body, or an endplate crescent (picks on that extent, 2026-10-19:
52 of 1,022 held < 50% of the body's largest cross-section, 21 of the 157 Blastic ones). Each pick gives (a) a grounded
record cropped to the vertebra's mask box plus grounded_margin_mm: mask = that vertebra (value 1), one box around all its
mask pixels on the slice (mask_box: the vertebra's cross-section), labels [] (grounded_box and grounded_mask only) and
(b) an ungrounded record cropped to the mask box plus crop_margin_mm, labels [class], used only when other vertebrae
cover <= crop_other_max_frac of the target's pixels in the crop. Plus one sagittal grounded record on the plane through
the vertebra's centroid (when it holds >= min_fraction of its largest sagittal cross-section), cropped to the levels shown
there within lesion_window_half levels of the target plus margin_mm: mask = the vertebra, box = its body (body_box).

Splits and groups: no official split (registry split.official none): every patient is train/val. Group = PatientID (one
CT per patient), and the train/holdout side is core's group hash under holdout_namespace (spine_mets_ct_seg, the download
group), so both entries hold out the same patients. Patients are processed by a process pool (adapter_args.workers,
capped at MAX_WORKERS = 6: the node is shared) and yielded in patient order.
"""
from __future__ import annotations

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
from data_engine.adapters.masks import EIGHT
from data_engine.guard import assert_not_quarantined

MODES = ("vertebrae", "lesion_type")
MAX_WORKERS = 6                                  # the node is shared: at most 6 worker processes per adapter run
LEVELS = tuple([f"T{i}" for i in range(1, 13)] + [f"L{i}" for i in range(1, 6)])   # SEG levels, cranial -> caudal
LEVEL_INDEX = {lv: i for i, lv in enumerate(LEVELS)}
T1, L5 = LEVEL_INDEX["T1"], LEVEL_INDEX["L5"]
REGION_SIZE = {"C": 7, "T": 12, "L": 5, "S": 5}
PATIENT = re.compile(r"^\d{5}$")
NOT_INVOLVED = "Not-involved"
TEXT_CLASS_WORDS = {"lytic": "Lytic", "blastic": "Blastic", "mixed": "Mixed"}
TEXT_OTHER_WORDS = ("hemangioma",)
TEXT_FILLER_WORDS = ("lesion", "lesions", "small", "and", "noncancerous", "tumor", "no", "observed")
TEXT_NONE = "no lesions observed"
VIEW_AXIS = {"axial": 0, "coronal": 1, "sagittal": 2}
S26 = np.ones((3, 3, 3), dtype=bool)


# ---- lesion table -------------------------------------------------------------------------------------------------
def level_token(tok: str) -> str | None:
    """'t11' -> 'T11': a valid vertebral level C1-C7, T1-T12, L1-L5 or S1-S5, else None."""
    m = re.fullmatch(r"([CTLS])(\d{1,2})", str(tok).strip().upper())
    if not m:
        return None
    n = int(m.group(2))
    return f"{m.group(1)}{n}" if 1 <= n <= REGION_SIZE[m.group(1)] else None


def parse_level_list(value) -> tuple[list[str], list[str]]:
    """Class-column cell -> (levels, unparsed tokens). Levels are separated by commas and/or whitespace ('T2 T3',
    'L3,L4', 'L5, L4'); spaces are never stripped first (that would fuse 'T2 T3'). A hyphenated range inside one region
    ('T9-T11') is expanded; an empty cell gives no level."""
    out: list[str] = []
    bad: list[str] = []
    for tok in re.split(r"[,\s]+", "" if value is None else str(value).strip()):
        if not tok:
            continue
        if "-" in tok:
            a, _, b = tok.partition("-")
            la, lb = level_token(a), level_token(b)
            if la and lb and la[0] == lb[0] and int(la[1:]) <= int(lb[1:]):
                out += [f"{la[0]}{i}" for i in range(int(la[1:]), int(lb[1:]) + 1)]
            else:
                bad.append(tok)
            continue
        lv = level_token(tok)
        if lv:
            out.append(lv)
        else:
            bad.append(tok)
    return out, bad


def parse_lesion_text(text, class_words: dict | None = None, other_words=TEXT_OTHER_WORDS,
                      filler_words=TEXT_FILLER_WORDS) -> dict:
    """Free text of the 'Vertebrae with Lesions' column -> {"none": bool, "levels": {level: class}, "bad": [...]}.
    Each level belongs to the class word that last precedes it ('Lytic lesions: L1, T11' -> Lytic; 'Mixed lesion; L3,
    Small Blastic lesions: L5, L4' -> L3 Mixed, L5 and L4 Blastic); a level after another finding word gets
    'other:<word>' ('Hemangioma (noncancerous Tumor): T8' -> 'other:hemangioma'). 'No lesions observed' -> none.
    Unknown words, a level before any class word and a level under two classes are reported in 'bad'."""
    class_words = {k.lower(): v for k, v in (class_words or TEXT_CLASS_WORDS).items()}
    other, filler = {w.lower() for w in other_words}, {w.lower() for w in filler_words}
    s = " ".join(str(text or "").split())
    out = {"none": s.lower().rstrip(".") == TEXT_NONE, "levels": {}, "bad": []}
    if out["none"] or not s:
        if not s:
            out["bad"].append("empty")
        return out
    current = None
    for tok in re.findall(r"[A-Za-z]+\d*", s):
        lv = level_token(tok) if re.fullmatch(r"[A-Za-z]\d{1,2}", tok) else None
        low = tok.lower()
        if lv:
            if current is None:
                out["bad"].append(f"level_before_class:{tok}")
            elif out["levels"].get(lv, current) != current:
                out["bad"].append(f"level_in_two_classes:{lv}")
            else:
                out["levels"][lv] = current
        elif low in class_words:
            current = class_words[low]
        elif low in other:
            current = f"other:{low}"
        elif low not in filler:
            out["bad"].append(f"unknown_word:{tok}")
    return out


def join_classes(masked: list[str], cells: dict[str, object], text, text_args: dict | None = None):
    """Lesion class per masked vertebra of one patient: (level -> native, stats, stop reason or None).

    cells: {registry native: class-column cell}. A masked level listed in exactly one class column whose free text
    names the same class gets that class; one listed nowhere (columns and text) is 'Not-involved'. Listed in two
    columns, listed with a different class in the text, or listed only in one of the two sources (e.g. a hemangioma
    named only in the text) -> the vertebra is skipped and counted. Listed levels without a mask are counted; an
    unparsable cell or text stops the patient."""
    stats: Counter = Counter()
    by_level: dict[str, list[str]] = {}
    for native, cell in cells.items():
        levels, bad = parse_level_list(cell)
        if bad:
            return {}, stats, f"unparsed_class_cell:{native}"
        for lv in levels:
            by_level.setdefault(lv, []).append(native)
    txt = parse_lesion_text(text, **(text_args or {}))
    if txt["bad"]:
        return {}, stats, "unparsed_text:" + txt["bad"][0]
    if txt["none"] and by_level:
        return {}, stats, "text_none_but_class_cells"
    out: dict[str, str] = {}
    for lv in masked:
        cols, said = by_level.get(lv, []), txt["levels"].get(lv)
        if len(cols) > 1:
            stats["skip_vertebra:several_class_columns"] += 1
        elif cols and said != cols[0]:
            stats[f"skip_vertebra:text_{'missing' if said is None else 'conflict'}:{cols[0]}->{said}"] += 1
        elif not cols and said is not None:
            stats[f"skip_vertebra:text_only:{said}"] += 1
        else:
            out[lv] = cols[0] if cols else NOT_INVOLVED
    for lv in sorted(set(by_level) | set(txt["levels"]), key=lambda x: (x not in LEVEL_INDEX, LEVEL_INDEX.get(x, 0), x)):
        if lv not in masked:
            where = "outside_seg_levels" if lv not in LEVEL_INDEX else "without_mask"
            stats[f"listed_level_{where}:{lv}"] += 1
    return out, stats, None


def read_lesion_table(path: Path, sheet: str, case_column: str, text_column: str,
                      class_columns: dict[str, str]) -> dict[str, dict]:
    """{patient: {"cells": {native: class-column cell}, "text": free text}} from the clinical workbook. Columns are
    found by their exact header in row 1; only the case id, the free text and the class columns are read."""
    from data_engine.adapters.custom.duke_breast_mri import read_cells
    cells = read_cells(path, sheet)
    header: dict[str, int] = {}
    for (r, c), v in sorted(cells.items()):
        if r == 1:
            if v in header:
                raise AdapterError(f"spine_mets_ct_seg: header {v!r} repeated in {path.name}/{sheet}")
            header[v] = c
    missing = [w for w in (case_column, text_column, *class_columns) if w not in header]
    if missing:
        raise AdapterError(f"spine_mets_ct_seg: {path.name}/{sheet} has no column(s) {missing} (has {sorted(header)})")
    out: dict[str, dict] = {}
    for r in sorted({r for r, _ in cells if r > 1}):
        pid = cells.get((r, header[case_column]), "").strip()
        if pid.endswith(".0") and pid[:-2].isdigit():
            pid = pid[:-2]
        if not PATIENT.match(pid) or pid in out:
            raise AdapterError(f"spine_mets_ct_seg: bad or repeated case id {pid!r} in {path.name} row {r}")
        out[pid] = {"cells": {native: cells.get((r, header[col])) for col, native in class_columns.items()},
                    "text": cells.get((r, header[text_column]))}
    return out


# ---- DICOM ----------------------------------------------------------------------------------------------------------
def axial_flips(iop, tol: float = 1e-3) -> tuple[bool, bool] | None:
    """(flip rows, flip columns) that bring a stored axial slice to rows anterior -> posterior and columns patient
    right -> left (radiological display), or None when the slice is not axial. DICOM rows run along the column
    direction cosine (iop[3:]) and columns along the row direction cosine (iop[:3])."""
    v = np.array([float(x) for x in iop])
    if v.shape != (6,):
        return None
    row_dir, col_dir = v[:3], v[3:]
    if abs(abs(row_dir[0]) - 1) > tol or abs(abs(col_dir[1]) - 1) > tol:
        return None
    return bool(col_dir[1] < 0), bool(row_dir[0] < 0)


def ct_index(series_dir: Path, tol_mm: float) -> dict:
    """Header-only read of a CT series: slices sorted by z (patient superior = +z), geometry, or {"error": reason}.
    Every slice must share orientation, pixel spacing, matrix and in-plane position, and z must be evenly spaced.
    Several slices at one position (13653 stores every slice three times, InstanceNumbers 1-708, 709-1416 and
    1417-2124) are reduced to the one with the lowest InstanceNumber; the others are returned in 'duplicates'
    ({SOP UID: (kept SOP UID, file, kept file)}) for load_patient to check."""
    import pydicom
    raw, geo, spacing = [], None, None
    for p in sorted(series_dir.glob("*.dcm")):
        ds = pydicom.dcmread(p, stop_before_pixels=True)
        if str(ds.get("Modality", "")) != "CT":
            return {"error": "non_ct_file"}
        ipp, iop, ps = ds.get("ImagePositionPatient"), ds.get("ImageOrientationPatient"), ds.get("PixelSpacing")
        if not (ipp and iop and ps):
            return {"error": "slice_without_geometry"}
        g = (tuple(round(float(x), 4) for x in iop), round(float(ps[0]), 5), round(float(ps[1]), 5),
             int(ds.Rows), int(ds.Columns))
        if geo is None:
            geo, spacing = g, (float(ps[0]), float(ps[1]))
        elif g != geo:
            return {"error": "mixed_geometry"}
        raw.append({"sop": str(ds.SOPInstanceUID), "ipp": [float(x) for x in ipp], "file": p.name,
                    "instance": int(ds.get("InstanceNumber") or 0)})
    if not raw:
        return {"error": "no_slices"}
    raw.sort(key=lambda s: (s["ipp"][2], s["instance"], s["file"]))
    xy = np.array([s["ipp"][:2] for s in raw])
    if np.abs(xy - xy[0]).max() > tol_mm:
        return {"error": "in_plane_shift"}
    slices, dups = [], {}
    for s in raw:
        if slices and s["ipp"][2] - slices[-1]["ipp"][2] <= tol_mm:
            dups[s["sop"]] = (slices[-1]["sop"], s["file"], slices[-1]["file"])
            continue
        slices.append(s)
    if len(slices) < 2:
        return {"error": "too_few_slices"}
    d = np.diff([s["ipp"][2] for s in slices])
    dz = float(np.median(d))
    if np.abs(d - dz).max() > max(tol_mm, 0.01 * dz):
        return {"error": "uneven_z_spacing"}
    return {"slices": slices, "duplicates": dups, "iop": geo[0], "spacing": (dz, spacing[0], spacing[1]),
            "shape": (geo[3], geo[4])}


def read_seg(path: Path, label_attr: str, segment_level: dict[str, str]) -> dict:
    """A DICOM SEG -> {"px": frames x rows x cols bool, "frames": [(level, referenced SOP UID, ImagePositionPatient,
    ImageOrientationPatient, frame index)], "table": {segment number: label}, "spacing", "shape"} or {"error": reason}.
    A segment whose label (attribute label_attr) is not in segment_level is an error: the patient is skipped."""
    import pydicom
    ds = pydicom.dcmread(path)
    if str(ds.get("Modality", "")) != "SEG":
        return {"error": "not_seg"}
    table = {int(s.SegmentNumber): str(s.get(label_attr, "")).strip() for s in ds.SegmentSequence}
    unknown = sorted({lab for lab in table.values() if lab not in segment_level})
    if unknown:
        return {"error": "unknown_segment", "unknown": unknown}
    px = ds.pixel_array
    if px.ndim == 2:
        px = px[None]
    if str(ds.get("SegmentationType", "BINARY")) == "FRACTIONAL":
        px = px >= (int(ds.MaximumFractionalValue) + 1) // 2
    else:
        px = px > 0

    def orient(group):
        if group is not None and group.get("PlaneOrientationSequence"):
            return tuple(float(x) for x in group.PlaneOrientationSequence[0].ImageOrientationPatient)
        return None
    shared = ds.SharedFunctionalGroupsSequence[0] if ds.get("SharedFunctionalGroupsSequence") else None
    spacing = None
    if shared is not None and shared.get("PixelMeasuresSequence"):
        ps = shared.PixelMeasuresSequence[0].get("PixelSpacing")
        spacing = (float(ps[0]), float(ps[1])) if ps else None
    frames = []
    for i, fr in enumerate(ds.PerFrameFunctionalGroupsSequence):
        sn = int(fr.SegmentIdentificationSequence[0].ReferencedSegmentNumber)
        try:
            src = str(fr.DerivationImageSequence[0].SourceImageSequence[0].ReferencedSOPInstanceUID)
        except (AttributeError, IndexError):
            src = None
        ipp = [float(v) for v in fr.PlanePositionSequence[0].ImagePositionPatient]
        frames.append((segment_level[table[sn]], src, ipp, orient(fr) or orient(shared), i))
    return {"px": px, "frames": frames, "table": table, "spacing": spacing, "shape": (int(ds.Rows), int(ds.Columns))}


def frame_mapping(frame_iop, frame_ipp, slice_iop, slice_ipp, spacing_rc, tol_mm: float):
    """How a SEG frame lies on its CT slice: (s_r, off_r, s_c, off_c) such that SEG pixel (i, j) is CT pixel
    (off_r + s_r i, off_c + s_c j), or None when the frame is not on the slice's plane and pixel grid. Both frames are
    axis-aligned; their row and column directions must be parallel (signs may differ: every Spine-Mets SEG stores
    ImageOrientationPatient [1,0,0,0,-1,0] over CT slices with [1,0,0,0,1,0], i.e. the frame rows run the other way and
    its ImagePositionPatient is the slice's last row), and the position offsets must be whole pixels within tol_mm."""
    if frame_iop is None:
        return None
    rs, cs = np.array(frame_iop[:3], float), np.array(frame_iop[3:], float)
    rc, cc = np.array(slice_iop[:3], float), np.array(slice_iop[3:], float)
    s_c, s_r = float(rs @ rc), float(cs @ cc)
    if abs(abs(s_c) - 1) > 1e-3 or abs(abs(s_r) - 1) > 1e-3:
        return None
    dr, dc = spacing_rc
    d = np.array(frame_ipp, float) - np.array(slice_ipp, float)
    if abs(d @ np.cross(rc, cc)) > tol_mm:
        return None
    off_r, off_c = (d @ cc) / dr, (d @ rc) / dc
    if abs(off_r - round(off_r)) * dr > tol_mm or abs(off_c - round(off_c)) * dc > tol_mm:
        return None
    return int(round(s_r)), int(round(off_r)), int(round(s_c)), int(round(off_c))


def _pixels(path: Path) -> np.ndarray:
    import pydicom
    return pydicom.dcmread(path).pixel_array


# ---- label-map clean-up ------------------------------------------------------------------------------------------------
def clean_fragments(lab: np.ndarray, spacing: tuple[float, float, float], near_mm: float) -> tuple[np.ndarray, list]:
    """Per level value: keep its largest 26-connected component and every other component whose bounding box lies
    inside that component's bounding box grown by near_mm on each side; erase the rest. Returns (cleaned copy,
    [(value, voxels, outside the grown box?)] of the erased components)."""
    out = lab.copy()
    dropped = []
    grow = [int(math.ceil(near_mm / s)) for s in spacing]
    boxes = ndimage.find_objects(lab)
    for v, box in enumerate(boxes, start=1):
        if box is None:
            continue
        sub = lab[box] == v
        cc, n = ndimage.label(sub, structure=S26)
        if n <= 1:
            continue
        sizes = np.bincount(cc.ravel())[1:]
        main = int(np.argmax(sizes)) + 1
        parts = ndimage.find_objects(cc)
        mb = parts[main - 1]
        lo = [mb[d].start - grow[d] for d in range(3)]
        hi = [mb[d].stop + grow[d] for d in range(3)]
        view = out[box]
        for i, pb in enumerate(parts, start=1):
            if i == main or pb is None:
                continue
            if all(pb[d].start >= lo[d] and pb[d].stop <= hi[d] for d in range(3)):
                continue
            view[cc == i] = 0
            dropped.append((v, int(sizes[i - 1])))
    return out, dropped


def blank_ends(slice_max: np.ndarray, max_hu: float) -> tuple[int, int] | None:
    """(blank slices at the low end, at the high end) of a z-ordered stack, a slice being blank when its maximum is
    <= max_hu; None when a blank slice lies between non-blank ones or every slice is blank."""
    blank = np.asarray(slice_max) <= max_hu
    keep = np.flatnonzero(~blank)
    if not len(keep):
        return None
    lo, hi = int(keep[0]), int(keep[-1])
    if blank[lo:hi + 1].any():
        return None
    return lo, int(len(blank) - 1 - hi)


def values_on(lab: np.ndarray, ks) -> set[int]:
    """Label values present on the given z slices."""
    return {int(u) for k in ks for u in np.unique(lab[k]) if u}


def edge_truncation(lab: np.ndarray, v: int, k: int, inner: int | None, min_area: int, body_frac: float,
                    min_volume_ratio: float) -> str | None:
    """Why level value v, which reaches the edge slice k of a (z, y, x) label map (y anterior -> posterior), is cut by
    the field of view, or None when only processes reach the edge. 'body_cut': the slice holds >= body_frac of the
    body's largest axial cross-section (body = the voxels inside the anterior-posterior extent of body_ranges());
    'no_body': no body is found; 'small': its volume is < min_volume_ratio of its inner neighbour's (value `inner`, the
    next level towards the middle of the run; vertebral volumes change by a few % per level), which catches a vertebra
    whose body lies almost entirely outside the scan."""
    prof = level_profiles(np.where(lab == v, lab, 0))
    body = body_ranges(lab, {v - 1: prof[v - 1]}, min_area)[v - 1]
    if body is None:
        return "no_body"
    per = body_profile(lab, v, body)
    if per.max() and per[k] >= body_frac * per.max():
        return "body_cut"
    if inner is not None and (lab == inner).any() and prof[v - 1]["n"] < min_volume_ratio * int((lab == inner).sum()):
        return "small"
    return None


def load_patient(ct_dir: Path, seg_path: Path, p: dict, stats: Counter, pid: str = "") -> dict | None:
    """CT volume (int16 HU) and level label map (uint8, value = 1 + LEVEL_INDEX) on one grid, cropped to the masks plus
    volume_margin_mm, as arrays (z, y, x): z ascending = inferior -> superior, y = anterior -> posterior, x = patient
    right -> left. Each SEG frame is placed on the CT slice its referenced SOP Instance UID names, through both frames'
    geometry (frame_mapping), never by array index or file order. Then the clean-up of the module docstring: stray
    fragments, blanked slices (removed from the volume; vertebrae on them erased) and vertebrae at the visible scan edge
    (erased). 'seg_levels' keeps every level of the SEG (for the gap check), 'erased' {level: reason} the erased ones,
    'view_z' the z range of the returned volume."""
    import pydicom
    idx = ct_index(ct_dir, p["position_tol"])
    if "error" in idx:
        stats[f"skip:ct_{idx['error']}"] += 1
        return None
    flips = axial_flips(idx["iop"])
    if flips is None:
        stats["skip:ct_not_axial"] += 1
        return None
    slices, dups = idx["slices"], idx["duplicates"]
    if dups:                                     # copies at one position: checked identical on evenly spread samples
        stats["ct_duplicate_position_slices"] += len(dups)
        items = sorted(dups.items(), key=lambda kv: kv[1][1])
        for _, (_, f_dup, f_kept) in [items[round(j * (len(items) - 1) / 2)] for j in range(min(3, len(items)))]:
            if not np.array_equal(_pixels(ct_dir / f_dup), _pixels(ct_dir / f_kept)):
                stats["skip:ct_duplicate_positions_differ"] += 1
                return None
    seg = read_seg(seg_path, p["label_attr"], p["segment_level"])
    if "error" in seg:
        stats[f"skip:seg_{seg['error']}"] += 1
        for u in seg.get("unknown", []):
            stats[f"unknown_segment:{u}"] += 1
        return None
    dz, dr, dc = idx["spacing"]
    h, w = idx["shape"]
    if seg["spacing"] and max(abs(seg["spacing"][0] - dr), abs(seg["spacing"][1] - dc)) > 1e-4:
        stats["skip:seg_spacing_differs_from_ct"] += 1
        return None
    sop_pos = {s["sop"]: k for k, s in enumerate(slices)}
    pts = []
    for level, src, ipp, fiop, i in seg["frames"]:
        fr = seg["px"][i]
        if not fr.any():
            stats["seg_empty_frames"] += 1
            continue
        k = sop_pos.get(src)
        if k is None:
            stats["skip:seg_frame_" + ("on_duplicate_ct_slice" if src in dups else "without_ct_slice")] += 1
            return None
        mp = frame_mapping(fiop, ipp, idx["iop"], slices[k]["ipp"], (dr, dc), p["position_tol"])
        if mp is None:
            stats["skip:seg_frame_off_slice_grid"] += 1
            return None
        s_r, off_r, s_c, off_c = mp
        ii, jj = np.nonzero(fr)
        rr, cc = off_r + s_r * ii, off_c + s_c * jj
        if rr.min() < 0 or rr.max() >= h or cc.min() < 0 or cc.max() >= w:
            stats["skip:seg_frame_outside_ct_slice"] += 1
            return None
        stats[f"seg_frames_mapped:rows_{'flipped' if s_r < 0 else 'kept'}_columns_{'flipped' if s_c < 0 else 'kept'}"] += 1
        pts.append((LEVEL_INDEX[level] + 1, k, rr, cc))
    del seg
    if not pts:
        stats["skip:seg_without_foreground"] += 1
        return None
    m = p["volume_margin_mm"]
    rmin, rmax = min(int(t[2].min()) for t in pts), max(int(t[2].max()) for t in pts)
    cmin, cmax = min(int(t[3].min()) for t in pts), max(int(t[3].max()) for t in pts)
    r0, r1 = max(0, rmin - math.ceil(m / dr)), min(h, rmax + 1 + math.ceil(m / dr))
    c0, c1 = max(0, cmin - math.ceil(m / dc)), min(w, cmax + 1 + math.ceil(m / dc))
    ks = [t[1] for t in pts]
    k0, k1 = max(0, min(ks) - math.ceil(m / dz)), min(len(slices) - 1, max(ks) + math.ceil(m / dz))
    lab = np.zeros((k1 - k0 + 1, r1 - r0, c1 - c0), np.uint8)
    for v, k, rr, cc in pts:
        cur = lab[k - k0, rr - r0, cc - c0]
        if ((cur != 0) & (cur != v)).any():
            stats["skip:overlapping_segments"] += 1
            return None
        lab[k - k0, rr - r0, cc - c0] = v
    hu = np.zeros(lab.shape, np.int16)
    for k in range(k0, k1 + 1):
        ds = pydicom.dcmread(ct_dir / slices[k]["file"])
        a = ds.pixel_array[r0:r1, c0:c1].astype(np.float32)
        a = a * float(ds.get("RescaleSlope", 1) or 1) + float(ds.get("RescaleIntercept", 0) or 0)
        hu[k - k0] = np.clip(np.round(a), -32768, 32767).astype(np.int16)
    if flips[0]:                                 # display orientation first: y anterior -> posterior, x right -> left
        lab, hu = lab[:, ::-1], hu[:, ::-1]
    if flips[1]:
        lab, hu = lab[:, :, ::-1], hu[:, :, ::-1]
    lab, hu = np.ascontiguousarray(lab), np.ascontiguousarray(hu)
    seg_levels = [LEVELS[int(u) - 1] for u in np.unique(lab) if u]          # cranial -> caudal
    erased: dict[str, str] = {}
    # 1. stray fragments
    lab, dropped = clean_fragments(lab, (dz, dr, dc), p["fragment_near_mm"])
    for v, n in dropped:
        stats["fragments_dropped"] += 1
        stats["fragment_voxels_dropped"] += n
        if n * dz * dr * dc >= p["fragment_large_mm3"]:
            stats[f"fragment_dropped_large:{pid}:{LEVELS[v - 1]}"] += 1
    # 2. blanked slices (air only around the spine) at the ends of the loaded range: outside the visible scan
    ends = blank_ends(hu.reshape(hu.shape[0], -1).max(axis=1), p["blank_max_hu"])
    if ends is None:
        stats["skip:ct_blank_slices_inside_scan"] += 1
        return None
    nb, nt = ends
    if nb or nt:
        stats["patients_with_blanked_slices"] += 1
        stats["blanked_slices"] += nb + nt
        blank_ks = list(range(nb)) + list(range(lab.shape[0] - nt, lab.shape[0]))
        for v in sorted(values_on(lab, blank_ks)):
            lab[lab == v] = 0
            erased[LEVELS[v - 1]] = "cut_by_blanked_slices"
            stats[f"vertebra_cut_by_blanked_slices:{LEVELS[v - 1]}"] += 1
        lab, hu = lab[nb:lab.shape[0] - nt], hu[nb:hu.shape[0] - nt]
        k0, k1 = k0 + nb, k1 - nt
    # 3. vertebrae cut by the first / last visible slice (inner neighbour: the next level towards the run's middle;
    #    z ascends inferior -> superior, so at the top edge that is the next caudal level)
    edges = ([(0, +1)] if (k0 == 0 or nb) else []) + ([(lab.shape[0] - 1, -1)] if (k1 == len(slices) - 1 or nt) else [])
    cut: dict[int, str] = {}
    for k, toward in edges:
        for v in sorted(values_on(lab, [k])):
            inner = v - toward if 1 <= v - toward <= len(LEVELS) else None   # bottom edge: cranial (v - 1); top: caudal (v + 1)
            why = edge_truncation(lab, v, k, inner, p["box_min_area"], p["edge_body_frac"], p["edge_min_volume_ratio"])
            if why is None:
                stats[f"vertebra_at_scan_edge_kept:{LEVELS[v - 1]}"] += 1
            else:
                cut[v] = why
    for v, why in sorted(cut.items()):
        lab[lab == v] = 0
        erased[LEVELS[v - 1]] = "at_scan_edge"
        stats[f"vertebra_at_scan_edge:{why}:{LEVELS[v - 1]}"] += 1
    if not lab.any():
        stats["skip:no_complete_vertebra"] += 1
        return None
    z = [s["ipp"][2] for s in slices]
    return {"hu": np.ascontiguousarray(hu), "lab": np.ascontiguousarray(lab), "spacing": (dz, dr, dc),
            "view_z": (z[k0], z[k1]), "z0": z[k0], "flips": flips, "crop": (k0, r0, r1, c0, c1),
            "seg_levels": seg_levels, "erased": erased}


def abs_index(P: dict, view: str, index: int) -> int:
    """Index of a plane of the cropped display volume in the stored series: axial -> z-sorted slice number, coronal ->
    stored row, sagittal -> stored column."""
    k0, r0, r1, c0, c1 = P["crop"]
    if view == "axial":
        return k0 + index
    if view == "coronal":
        return r0 + (r1 - r0 - 1 - index if P["flips"][0] else index)
    return c0 + (c1 - c0 - 1 - index if P["flips"][1] else index)


# ---- geometry helpers -----------------------------------------------------------------------------------------------
def level_profiles(lab: np.ndarray) -> dict[int, dict]:
    """Per level index: voxel count, cross-section areas along each view axis (voxels per slice / plane), centroid
    (z, y, x) and extents, from the label map (value = 1 + level index)."""
    zz, yy, xx = np.nonzero(lab)
    vv = lab[zz, yy, xx].astype(np.int64) - 1
    out = {}
    for v in np.unique(vv):
        sel = vv == v
        z, y, x = zz[sel], yy[sel], xx[sel]
        out[int(v)] = {"n": int(sel.sum()), "axial": np.bincount(z, minlength=lab.shape[0]),
                       "coronal": np.bincount(y, minlength=lab.shape[1]),
                       "sagittal": np.bincount(x, minlength=lab.shape[2]),
                       "centroid": (float(z.mean()), float(y.mean()), float(x.mean())),
                       "z_range": (int(z.min()), int(z.max())), "y_range": (int(y.min()), int(y.max())),
                       "x_range": (int(x.min()), int(x.max()))}
    return out


def body_ranges(lab: np.ndarray, prof: dict, min_area: int) -> dict[int, tuple[int, int] | None]:
    """Per level, the anterior-posterior (y) extent of its vertebral body: the most anterior 8-connected component (>=
    min_area px) of its mask on the sagittal plane through its centroid, where the spinal canal separates the body from
    the posterior elements; None when that plane shows no such component."""
    out: dict[int, tuple[int, int] | None] = {}
    for v, pr in prof.items():
        m = lab[:, :, int(round(pr["centroid"][2]))] == v + 1          # (z, y): columns run anterior -> posterior
        cc, _ = ndimage.label(m, structure=EIGHT)
        best = None
        for i, sl in enumerate(ndimage.find_objects(cc), start=1):
            if sl is None:
                continue
            cols = np.nonzero(cc[sl] == i)[1] + sl[1].start
            if len(cols) >= min_area and (best is None or cols.mean() < best[0]):
                best = (float(cols.mean()), int(cols.min()), int(cols.max()))
        out[v] = (best[1], best[2]) if best else None
    return out


def body_profile(lab: np.ndarray, val: int, body: tuple[int, int] | None) -> np.ndarray | None:
    """Voxels of label value `val` per axial slice (z) inside its body's anterior-posterior extent `body` (body_ranges):
    the vertebral body's cross-sections without the posterior elements, whose laminae and articular and (thoracic)
    spinous processes reach far below and above the body. None without a body extent."""
    if body is None:
        return None
    zz, yy, _ = np.nonzero(lab == val)
    inb = (yy >= body[0]) & (yy <= body[1])
    return np.bincount(zz[inb], minlength=lab.shape[0])


def cuts_body(body: tuple[int, int] | None, y: int, inset: float) -> bool:
    """Does the coronal plane y pass through the body (inside its y extent shrunk by `inset` of its depth at each end)?"""
    if body is None:
        return False
    d = (body[1] - body[0]) * inset
    return body[0] + d <= y <= body[1] - d


def anchored_run(levels: list[int], ok: set[int], first: int | None, last: int | None) -> list[int]:
    """The longest contiguous run of `levels` inside `ok` that starts at `first` or ends at `last` (anchors; None = not
    usable); [] when neither anchor is in `ok`."""
    best: list[int] = []
    for part in runs([v for v in levels if v in ok]):
        if (first is not None and part[0] == first) or (last is not None and part[-1] == last):
            best = max(best, part, key=len)
    return best


def level_gaps(levels: list[int]) -> list[int]:
    """Level indices missing between the first and last present level."""
    s = set(levels)
    return [i for i in range(min(levels), max(levels) + 1) if i not in s] if levels else []


def runs(levels: list[int]) -> list[list[int]]:
    """Sorted level indices -> contiguous runs: [0, 1, 2, 5, 6] -> [[0, 1, 2], [5, 6]]."""
    out: list[list[int]] = []
    for v in sorted(set(levels)):
        if out and v == out[-1][-1] + 1:
            out[-1].append(v)
        else:
            out.append([v])
    return out


def choose_windows(run: list[int], top_anchor: bool, bottom_anchor: bool, column_aspect: float, window_max: int,
                   max_aspect: float, max_column_aspect: float) -> list[tuple[int, int]]:
    """Level windows [(first, last)] for one contiguous run on a rendered plane. The whole run when its crop is at most
    max_aspect times taller than wide; otherwise up to window_max levels from each usable anchor (T1 at the top, L5 at
    the bottom), plus the whole run unsplit (when at most max_column_aspect) if the anchored windows leave levels
    uncovered. A run without a usable anchor gives no window: its levels cannot be counted from the image."""
    if not run or not (top_anchor or bottom_anchor):
        return []
    if column_aspect <= max_aspect:
        return [(run[0], run[-1])]
    wins = []
    if top_anchor:
        wins.append((run[0], run[min(len(run), window_max) - 1]))
    if bottom_anchor:
        wins.append((run[max(0, len(run) - window_max)], run[-1]))
    covered = {v for a, b in wins for v in run if a <= v <= b}
    if set(run) - covered and column_aspect <= max_column_aspect:
        wins.append((run[0], run[-1]))
    return sorted(set(wins))


def axial_picks(area: np.ndarray, fracs, central: float, min_fraction: float, clean=None) -> list[int]:
    """Axial slice indices from a cross-section profile (`area` per slice; render_lesion passes the vertebral body's,
    body_profile): for each fraction f of its craniocaudal extent [k0, k1] (slices with area > 0), the slice nearest to
    k0 + f (k1 - k0) among the slices inside the central `central` part of the extent whose area is >= min_fraction of
    the largest; duplicates dropped. With `clean` (bool per slice), only clean slices are candidates whenever any
    candidate is clean."""
    nz = np.flatnonzero(area)
    if not len(nz):
        return []
    k0, k1 = int(nz[0]), int(nz[-1])
    lo, hi = k0 + (1 - central) / 2 * (k1 - k0), k1 - (1 - central) / 2 * (k1 - k0)
    ok = [k for k in range(math.ceil(lo - 1e-9), math.floor(hi + 1e-9) + 1) if area[k] >= min_fraction * area.max()]
    if clean is not None and any(clean[k] for k in ok):
        ok = [k for k in ok if clean[k]]
    picks: list[int] = []
    for f in fracs:
        if not ok:
            break
        t = k0 + f * (k1 - k0)
        best = min(ok, key=lambda k: (abs(k - t), k))
        if best not in picks:
            picks.append(best)
    return sorted(picks)


def clean_slices(lab: np.ndarray, val: int, z_range: tuple[int, int], spacing: tuple[float, float], margin_mm: float,
                 other_max_frac: float) -> np.ndarray:
    """Bool per axial slice of a (z, y, x) label map: value `val` is on the slice and other vertebrae cover at most
    other_max_frac of its pixel count inside its bounding box grown by margin_mm (the ungrounded crop). On tilted
    (kyphotic) segments an axial slice through one vertebra's arch also cuts its neighbour's body; such slices are not
    clean."""
    out = np.zeros(lab.shape[0], bool)
    mr, mc = (int(round(margin_mm / s)) for s in spacing)
    for k in range(max(0, z_range[0]), min(lab.shape[0] - 1, z_range[1]) + 1):
        m = lab[k] == val
        n = int(m.sum())
        if not n:
            continue
        rr, cc = np.nonzero(m)
        r0, r1 = max(0, int(rr.min()) - mr), min(lab.shape[1], int(rr.max()) + 1 + mr)
        c0, c1 = max(0, int(cc.min()) - mc), min(lab.shape[2], int(cc.max()) + 1 + mc)
        sub = lab[k, r0:r1, c0:c1]
        out[k] = int(((sub != 0) & (sub != val)).sum()) <= other_max_frac * n
    return out


def erase_specks(lm: np.ndarray, min_px: int) -> np.ndarray:
    """Erase the 8-connected components smaller than min_px pixels, value by value."""
    out = lm.copy()
    for v in [int(u) for u in np.unique(lm) if u]:
        cc, n = ndimage.label(lm == v, structure=EIGHT)
        if n:
            sizes = np.bincount(cc.ravel())
            small = np.flatnonzero(sizes < min_px)
            small = small[small > 0]
            if len(small):
                out[np.isin(cc, small)] = 0
    return out


def plane(arr: np.ndarray, view: str, index: int) -> np.ndarray:
    """2D display plane of a (z, y, x) volume: axial rows anterior -> posterior and columns patient right -> left;
    sagittal rows superior -> inferior and columns anterior -> posterior; coronal rows superior -> inferior and columns
    patient right -> left."""
    if view == "axial":
        return arr[index]
    if view == "sagittal":
        return arr[::-1, :, index]
    if view == "coronal":
        return arr[::-1, index, :]
    raise AdapterError(f"unknown view {view!r}")


def plane_spacing(spacing: tuple[float, float, float], view: str) -> tuple[float, float]:
    dz, dy, dx = spacing
    return {"axial": (dy, dx), "sagittal": (dz, dy), "coronal": (dz, dx)}[view]


def extents(lm: np.ndarray) -> dict[int, tuple[int, int, int, int]]:
    """value -> (row min, row max + 1, column min, column max + 1) of its pixels."""
    out = {}
    for v in [int(u) for u in np.unique(lm) if u]:
        rr, cc = np.nonzero(lm == v)
        out[v] = (int(rr.min()), int(rr.max()) + 1, int(cc.min()), int(cc.max()) + 1)
    return out


def crop_box(ext: list[tuple[int, int, int, int]], spacing: tuple[float, float], shape: tuple[int, int],
             margins_mm: tuple[float, float, float, float]) -> tuple[int, int, int, int]:
    """Union of extents plus (top, bottom, left, right) margins in mm, clipped to the plane."""
    rs, cs = spacing
    r0, r1 = min(e[0] for e in ext), max(e[1] for e in ext)
    c0, c1 = min(e[2] for e in ext), max(e[3] for e in ext)
    top, bottom, left, right = margins_mm
    return (max(0, r0 - round(top / rs)), min(shape[0], r1 + round(bottom / rs)),
            max(0, c0 - round(left / cs)), min(shape[1], c1 + round(right / cs)))


def to_square(img: np.ndarray, lm: np.ndarray, spacing: tuple[float, float], min_long_side: int = 0):
    """Resample a plane (float HU image + label map) to square pixels at its column spacing (bilinear / nearest), then
    upscale so that the longer side is at least min_long_side px (0: never). Returns (image, labels, mm per pixel)."""
    rs, cs = spacing
    h, w = img.shape
    nh, nw = max(1, round(h * rs / cs)), w
    s = max(1.0, min_long_side / max(nh, nw)) if min_long_side else 1.0
    nh, nw = max(1, round(nh * s)), max(1, round(nw * s))
    if (nh, nw) != (h, w):
        img = np.asarray(Image.fromarray(np.ascontiguousarray(img, np.float32), mode="F").resize((nw, nh), Image.BILINEAR))
        lm = np.asarray(Image.fromarray(np.ascontiguousarray(lm, np.uint8)).resize((nw, nh), Image.NEAREST))
    return img, lm, cs / s


def window_u8(hu: np.ndarray, center: float, width: float) -> np.ndarray:
    return (np.clip((hu - (center - width / 2)) / width, 0, 1) * 255).round().astype(np.uint8)


def _posterior_limit(body: tuple[int, int] | None, c0: int, col_mm: float, out_mm: float, tol_mm: float) -> float | None:
    """Last allowed column of a body piece on a rendered sagittal crop: the body's posterior wall (volume y index
    body[1]) plus tol_mm, for a crop starting at volume column c0 with col_mm per volume column, resampled to out_mm per
    output pixel. None without a body extent."""
    if body is None:
        return None
    return ((body[1] + 1 - c0) * col_mm + tol_mm) / out_mm - 1


def mask_box(mask: np.ndarray, min_area: int) -> list[float] | None:
    """[x, y, w, h] around all pixels of a boolean mask, or None below min_area px in all."""
    if int(mask.sum()) < min_area:
        return None
    rr, cc = np.nonzero(mask)
    return [float(cc.min()), float(rr.min()), float(cc.max() + 1 - cc.min()), float(rr.max() + 1 - rr.min())]


def _pieces(mask: np.ndarray, min_area: int) -> tuple[list[tuple], np.ndarray]:
    """8-connected components of >= min_area px: ([(id, (row slice, column slice), mean column, last column)], sizes)."""
    lab, n = ndimage.label(mask, structure=EIGHT)
    if not n:
        return [], np.zeros(0, np.int64)
    sizes = np.bincount(lab.ravel())[1:]
    out = []
    for i, sl in enumerate(ndimage.find_objects(lab), start=1):
        if sl is None or sizes[i - 1] < min_area:
            continue
        cols = np.nonzero(lab[sl] == i)[1] + sl[1].start
        out.append((i, sl, float(cols.mean()), int(cols.max())))
    return out, sizes


def _union(pieces: list[tuple]) -> list[float]:
    r0, r1 = min(c[1][0].start for c in pieces), max(c[1][0].stop for c in pieces)
    c0, c1 = min(c[1][1].start for c in pieces), max(c[1][1].stop for c in pieces)
    return [float(c0), float(r0), float(c1 - c0), float(r1 - r0)]


def union_box(mask: np.ndarray, min_area: int, union_frac: float) -> list[float] | None:
    """[x, y, w, h] around the 8-connected components of >= min_area px that hold >= union_frac of the largest one's
    pixels (a vertebral body split by a lytic hole on the plane stays one box), or None."""
    pieces, sizes = _pieces(mask, min_area)
    if not pieces:
        return None
    big = max(sizes[c[0] - 1] for c in pieces)
    return _union([c for c in pieces if sizes[c[0] - 1] >= union_frac * big])


def body_box(mask: np.ndarray, min_area: int, body_min_frac: float, max_col: float | None = None,
             union_frac: float = 0.25) -> list[float] | None:
    """[x, y, w, h] of the vertebral body on a sagittal plane (columns run anterior -> posterior). Body pieces: with
    max_col (the body's posterior wall plus a tolerance), the components of >= min_area px that end at or before
    column max_col, else the most anterior component. The largest body piece must hold >= body_min_frac of the largest
    component's pixels; the box spans the body pieces holding >= union_frac of it (a body split by a lesion stays one
    box). A plane that cuts the body tangentially beside a large spinous process, or off the midline through a pedicle
    (body and arch then form one component reaching past the posterior wall), gives no box (mask only)."""
    pieces, sizes = _pieces(mask, min_area)
    if not pieces:
        return None
    body = [c for c in pieces if c[3] <= max_col] if max_col is not None else [min(pieces, key=lambda c: c[2])]
    if not body:
        return None
    main = max(sizes[c[0] - 1] for c in body)
    if main < body_min_frac * sizes.max():
        return None
    return _union([c for c in body if sizes[c[0] - 1] >= union_frac * main])


def vertebra_fields(lm: np.ndarray, values: dict[int, str], box_min_area: int, body_min_frac: float | None = None,
                    max_cols: dict[int, float] | None = None, union_frac: float = 0.25) -> dict:
    """Record fields of a level label map: at most one box per level present, so a level has at most one detection
    instance per image: its body (body_box, posterior limit max_cols[value] when given) when body_min_frac is given
    (sagittal planes), else the union of its components holding >= union_frac of the largest (union_box; coronal
    planes through the bodies)."""
    present = [v for v in sorted(values) if (lm == v).any()]
    boxes, box_labels = [], []
    for v in present:
        if body_min_frac is None:
            b = union_box(lm == v, box_min_area, union_frac)
        else:
            b = body_box(lm == v, box_min_area, body_min_frac, (max_cols or {}).get(v), union_frac)
        if b is not None:
            boxes.append(b)
            box_labels.append(values[v])
    mask_labels = sorted({values[v] for v in present})
    return {"mask_values": {str(v): values[v] for v in present}, "mask_labels": mask_labels, "labels": mask_labels,
            "boxes": boxes, "box_labels": box_labels, "count": None, "size": [int(lm.shape[1]), int(lm.shape[0])]}


def _write_png(arr: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.{os.getpid()}.tmp.png")
    Image.fromarray(np.ascontiguousarray(arr)).save(tmp)
    os.replace(tmp, path)


def _window(p: dict, pid: str, key: str) -> list[float]:
    """CT window [center, width] of one rendered image, seeded by download group, patient and image key."""
    return list(random.Random(f"{p['seed_key']}::{pid}::{key}").choice(p["ct_windows"]))


def _emit(p: dict, pid: str, key: str, img: np.ndarray, lm: np.ndarray | None, rel: str, fields: dict) -> dict:
    c, w = _window(p, pid, key)
    ipath = Path(p["out_dir"]) / pid / f"{key}.png"
    _write_png(window_u8(img, c, w), ipath)
    out = dict(fields, ct_window=[c, w])
    if lm is not None:
        mpath = ipath.with_name(f"{key}_mask.png")
        _write_png(lm.astype(np.uint8), mpath)
        out["mask"] = str(mpath)
    out.setdefault("size", [int(img.shape[1]), int(img.shape[0])])
    return {"image": str(ipath), "relpath": f"{rel}#{key}", "fields": out}


# ---- mode vertebrae ------------------------------------------------------------------------------------------------
def _margins(a: int, b: int, top_anchor: bool, bottom_anchor: bool, gaps: set, p: dict) -> tuple[float, ...]:
    """(top, bottom, left, right) crop margins in mm of a window of levels a..b: anchor_margin_mm beyond a used anchor
    (so C7 / the sacrum is in view), gap_margin_mm next to a mid-run gap (the unmasked vertebra stays out of view),
    margin_mm elsewhere."""
    top = p["anchor_margin_mm"] if top_anchor else p["gap_margin_mm"] if a - 1 in gaps else p["margin_mm"]
    bottom = p["anchor_margin_mm"] if bottom_anchor else p["gap_margin_mm"] if b + 1 in gaps else p["margin_mm"]
    return top, bottom, p["margin_mm"], p["margin_mm"]


def render_vertebrae(P: dict, pid: str, rel: str, p: dict, stats: Counter) -> list[dict]:
    """Level records of one patient. Windows are chosen per contiguous 3D run of levels (choose_windows, with the run's
    3D height-to-depth ratio); each window is rendered on sagittal planes through the median left-right centroid of its
    own levels (plus sagittal_offsets_mm) and on the coronal plane with the largest summed cross-section of its levels.
    On a plane, a level is present with >= min_fraction of its largest cross-section in that view, and a window keeps
    the contiguous part of its present levels that still starts (ends) at its anchor."""
    hu, lab, prof = P["hu"], P["lab"], P["profiles"]
    present = sorted(prof)
    gaps = set(level_gaps(present))
    dz, dy, dx = P["spacing"]
    top_ok = T1 in prof and P["beyond_mm"][T1][0] >= p["anchor_view_mm"]
    bot_ok = L5 in prof and P["beyond_mm"][L5][1] >= p["anchor_view_mm"]
    stats["patients_anchor:" + ("+".join(n for n, ok in (("T1", top_ok), ("L5", bot_ok)) if ok) or "none")] += 1
    if not (top_ok or bot_ok):
        stats["skip:patient_without_anchor_in_view"] += 1
        return []
    out, seen = [], set()
    for run3 in runs(present):
        top, bot = top_ok and run3[0] == T1, bot_ok and run3[-1] == L5
        if not (top or bot):
            stats["runs_without_anchor"] += 1
            continue
        mt, mb, ml, mr = _margins(run3[0], run3[-1], top, bot, gaps, p)
        height = (max(prof[v]["z_range"][1] for v in run3) - min(prof[v]["z_range"][0] for v in run3) + 1) * dz + mt + mb
        depth = (max(prof[v]["y_range"][1] for v in run3) - min(prof[v]["y_range"][0] for v in run3) + 1) * dy + ml + mr
        for a, b in choose_windows(run3, top, bot, height / depth, p["window_max"], p["max_aspect"], p["max_column_aspect"]):
            levels = [v for v in run3 if a <= v <= b]
            anchor_top, anchor_bot = top and a == T1, bot and b == L5
            x_mid = float(np.median([prof[v]["centroid"][2] for v in levels]))
            planes = [("sagittal", int(round(x_mid + off / dx))) for off in p["sagittal_offsets_mm"]]
            first, last = (a if anchor_top else None), (b if anchor_bot else None)
            area = np.sum([prof[v]["coronal"] for v in levels], axis=0)
            scored = [(len(anchored_run(levels, {v for v in levels if cuts_body(P["body_y"][v], y, p["body_inset"])},
                                        first, last)), int(area[y]), -y) for y in range(lab.shape[1])]
            best = max(scored)
            if best[0]:
                planes.append(("coronal", -best[2]))
            else:
                stats["coronal_skip:no_plane_through_anchor_body"] += 1
            for view, idx in planes:
                if not 0 <= idx < lab.shape[VIEW_AXIS[view]]:
                    continue
                lm_full = erase_specks(plane(lab, view, idx), p["speck_px"])
                ext = extents(lm_full)
                on = [v for v in levels if v + 1 in ext and prof[v][view][idx] >= p["min_fraction"] * prof[v][view].max()
                      and (view != "coronal" or cuts_body(P["body_y"][v], idx, p["body_inset"]))]
                for part in runs(on):
                    t_ok, b_ok = anchor_top and part[0] == a, anchor_bot and part[-1] == b
                    if not (t_ok or b_ok):
                        stats[f"{view}_parts_without_anchor"] += 1
                        continue
                    if len(part) < p["min_part_levels"]:
                        stats[f"{view}_parts_below_min_levels"] += 1
                        continue
                    rec = _vertebrae_record(P, pid, rel, p, stats, view, idx, part, t_ok, b_ok, gaps, lm_full, ext, seen)
                    if rec is not None:
                        out.append(rec)
    return out


def _vertebrae_record(P, pid, rel, p, stats, view, idx, part, t_ok, b_ok, gaps, lm_full, ext, seen) -> dict | None:
    key = f"{view[:3]}{abs_index(P, view, idx):04d}_{LEVELS[part[0]]}-{LEVELS[part[-1]]}"
    if key in seen:
        return None
    seen.add(key)
    sp = plane_spacing(P["spacing"], view)
    r0, r1, c0, c1 = crop_box([ext[v + 1] for v in part], sp, lm_full.shape,
                              _margins(part[0], part[-1], t_ok, b_ok, gaps, p))
    lm = lm_full[r0:r1, c0:c1]
    lm = np.where(np.isin(lm, [v + 1 for v in part]), lm, 0).astype(np.uint8)
    img, lm, mmpx = to_square(plane(P["hu"], view, idx)[r0:r1, c0:c1].astype(np.float32), lm, sp)
    lm = erase_specks(lm, p["speck_px"])
    values = {v + 1: p["level_native"][LEVELS[v]] for v in part}
    max_cols = None
    if view == "sagittal":
        max_cols = {v + 1: _posterior_limit(P["body_y"].get(v), c0, sp[1], mmpx, p["body_tol_mm"]) for v in part}
    fields = vertebra_fields(lm, values, p["box_min_area"], p["body_min_frac"] if view == "sagittal" else None, max_cols,
                             p["union_frac"])
    if len(fields["mask_labels"]) != len(part):
        stats["skip:window_level_lost_in_resampling"] += 1
        return None
    stats[f"records:{view}"] += 1
    stats["levels_without_box"] += len(part) - len(fields["boxes"])
    fields.update(plane=view, plane_index=abs_index(P, view, idx), levels=[LEVELS[v] for v in part],
                  anchors=[n for n, ok in (("T1", t_ok), ("L5", b_ok)) if ok])
    return _emit(p, pid, key, img, lm, rel, fields)


# ---- mode lesion_type ----------------------------------------------------------------------------------------------
def render_lesion(P: dict, pid: str, rel: str, classes: dict[str, str], p: dict, stats: Counter) -> list[dict]:
    """Records of one patient's classified vertebrae: axial grounded + ungrounded crops at the picked slices and one
    sagittal grounded record per vertebra (module docstring, mode lesion_type)."""
    hu, lab, prof = P["hu"], P["lab"], P["profiles"]
    out = []
    sp_ax = plane_spacing(P["spacing"], "axial")
    for level, cls in sorted(classes.items(), key=lambda kv: LEVEL_INDEX[kv[0]]):
        v = LEVEL_INDEX[level]
        val, pr = v + 1, prof[v]
        stats[f"vertebrae:{cls}"] += 1
        fracs = p["normal_axial_fracs"] if cls == NOT_INVOLVED else p["lesion_axial_fracs"]
        clean = clean_slices(lab, val, pr["z_range"], sp_ax, p["crop_margin_mm"], p["crop_other_max_frac"])
        body_area = body_profile(lab, val, P["body_y"].get(v))    # slices through the body, never the arch alone
        picks = [] if body_area is None else axial_picks(body_area, fracs, p["axial_central"], p["axial_min_fraction"],
                                                         clean)
        if body_area is None:
            stats["axial_skip:no_body"] += 1
        elif not picks:
            stats["axial_skip:no_slice"] += 1
        elif not all(clean[k] for k in picks):
            stats["axial_picks_not_clean"] += sum(1 for k in picks if not clean[k])
        for k in picks:
            tgt = erase_specks((lab[k] == val).astype(np.uint8), p["speck_px"])
            if not tgt.any():
                stats["axial_skip:only_specks"] += 1
                continue
            e = extents(tgt)[1]
            kabs = abs_index(P, "axial", k)
            r0, r1, c0, c1 = crop_box([e], sp_ax, tgt.shape, (p["grounded_margin_mm"],) * 4)
            img, lm, _ = to_square(hu[k, r0:r1, c0:c1].astype(np.float32), tgt[r0:r1, c0:c1], sp_ax,
                                   p["min_long_side_px"])
            box = mask_box(lm == 1, p["box_min_area"])          # the whole vertebra's cross-section (as its mask)
            if box is None:
                stats["axial_skip:box_below_min_area"] += 1
            else:
                fields = {"labels": [], "boxes": [box], "box_labels": [cls], "mask_values": {"1": cls},
                          "mask_labels": [cls], "count": None, "vertebra": level, "plane": "axial", "plane_index": kabs}
                out.append(_emit(p, pid, f"{level}_ax{kabs:04d}_box", img, lm, rel, fields))
                stats[f"records:axial_grounded:{cls}"] += 1
            r0, r1, c0, c1 = crop_box([e], sp_ax, tgt.shape, (p["crop_margin_mm"],) * 4)
            others = int(((lab[k, r0:r1, c0:c1] != 0) & (lab[k, r0:r1, c0:c1] != val)).sum())
            if others > p["crop_other_max_frac"] * int(tgt.sum()):
                stats["axial_crop_skip:other_vertebra_in_view"] += 1
                continue
            img, _, _ = to_square(hu[k, r0:r1, c0:c1].astype(np.float32), tgt[r0:r1, c0:c1], sp_ax, p["min_long_side_px"])
            fields = {"labels": [cls], "count": None, "vertebra": level, "plane": "axial", "plane_index": kabs}
            out.append(_emit(p, pid, f"{level}_ax{kabs:04d}_crop", img, None, rel, fields))
            stats[f"records:axial_crop:{cls}"] += 1
        i = int(round(pr["centroid"][2]))
        if pr["sagittal"][i] < p["min_fraction"] * pr["sagittal"].max():
            stats["sagittal_skip:centroid_plane_below_min_fraction"] += 1
            continue
        sp = plane_spacing(P["spacing"], "sagittal")
        lm_full = erase_specks(plane(lab, "sagittal", i), p["speck_px"])
        ext = extents(lm_full)
        if val not in ext:
            stats["sagittal_skip:only_specks"] += 1
            continue
        on = [u for u in sorted(prof) if u + 1 in ext and prof[u]["sagittal"][i] >= p["min_fraction"] * prof[u]["sagittal"].max()]
        near = [u for u in sorted(set(on) | {v}) if abs(u - v) <= p["lesion_window_half"]]
        r0, r1, c0, c1 = crop_box([ext[u + 1] for u in near], sp, lm_full.shape, (p["margin_mm"],) * 4)
        tgt = (lm_full[r0:r1, c0:c1] == val).astype(np.uint8)
        img, lm, mmpx = to_square(plane(hu, "sagittal", i)[r0:r1, c0:c1].astype(np.float32), tgt, sp,
                                  p["min_long_side_px"])
        lm = erase_specks(lm, p["speck_px"])
        box = body_box(lm == 1, p["box_min_area"], p["body_min_frac"],
                       _posterior_limit(P["body_y"].get(v), c0, sp[1], mmpx, p["body_tol_mm"]), p["union_frac"])
        if box is None:
            stats["sagittal_skip:no_body_box"] += 1
            continue
        xabs = abs_index(P, "sagittal", i)
        fields = {"labels": [], "boxes": [box], "box_labels": [cls], "mask_values": {"1": cls}, "mask_labels": [cls],
                  "count": None, "vertebra": level, "plane": "sagittal", "plane_index": xabs,
                  "levels_in_view": [LEVELS[u] for u in near]}
        out.append(_emit(p, pid, f"{level}_sag{xabs:04d}", img, lm, rel, fields))
        stats[f"records:sagittal_grounded:{cls}"] += 1
    return out


# ---- per patient ---------------------------------------------------------------------------------------------------
def process_patient(job: dict) -> tuple[list[dict], dict]:
    """Load, check and render one patient (runs in a worker process)."""
    p, stats, pid = job["params"], Counter(), job["patient"]
    P = load_patient(Path(job["ct_dir"]), Path(job["seg"]), p, stats, pid)
    if P is None:
        return [], dict(stats)
    seg_gaps = level_gaps([LEVEL_INDEX[lv] for lv in P["seg_levels"]])
    if seg_gaps:                                 # gaps of the SEG's own run, before any clean-up erased an end level
        stats["patients_with_level_gap"] += 1
        if p["gaps_confirmed"].get(pid) != sorted((LEVELS[g] for g in seg_gaps), key=LEVEL_INDEX.get):
            stats["skip:level_gap_not_confirmed"] += 1
            return [], dict(stats)
    prof = level_profiles(P["lab"])
    P["profiles"] = prof
    P["body_y"] = body_ranges(P["lab"], prof, p["box_min_area"])
    present = sorted(prof)
    dz = P["spacing"][0]
    P["beyond_mm"] = {v: (P["view_z"][1] - (P["z0"] + prof[v]["z_range"][1] * dz),
                          (P["z0"] + prof[v]["z_range"][0] * dz) - P["view_z"][0]) for v in present}
    stats["patients_loaded"] += 1
    stats["vertebra_masks"] += len(present)
    if p["mode"] == "vertebrae":
        return render_vertebrae(P, pid, job["seg_rel"], p, stats), dict(stats)
    masked = [LEVELS[v] for v in present]
    classes, jst, stop = join_classes(sorted(set(masked) | set(P["erased"]), key=LEVEL_INDEX.get), job["cells"],
                                      job["text"], p["text_args"])
    stats.update(jst)
    if stop:
        stats[f"skip:lesion_table_{stop.split(':')[0]}"] += 1
        return [], dict(stats)
    for lv, why in sorted(P["erased"].items(), key=lambda kv: LEVEL_INDEX[kv[0]]):
        if lv in classes:                        # a classified vertebra that the clean-up erased (not fully visible)
            stats[f"vertebra_dropped:{why}:{classes.pop(lv)}"] += 1
    return render_lesion(P, pid, job["seg_rel"], classes, p, stats), dict(stats)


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


def patient_series(pdir: Path, stats: Counter) -> tuple[Path, Path] | None:
    """(CT series dir, SEG file) of a patient folder; every series needs its .done marker, the Modality comes from the
    first file's header, and exactly one CT series and one single-file SEG are required."""
    import pydicom
    cts, segs = [], []
    for s in sorted(d for d in pdir.iterdir() if d.is_dir()):
        if not (s / ".done").exists():
            stats["skip:series_download_incomplete"] += 1
            return None
        files = sorted(s.glob("*.dcm"))
        if not files:
            continue
        mod = str(pydicom.dcmread(files[0], stop_before_pixels=True).get("Modality", ""))
        if mod == "CT":
            cts.append(s)
        elif mod == "SEG":
            segs += files
    if len(cts) != 1 or len(segs) != 1:
        stats["skip:series_layout"] += 1
        return None
    return cts[0], segs[0]


def _params(ctx: Context, natives: set[str]) -> dict:
    a = ctx.args
    seg_level = {str(k): str(v) for k, v in (a.get("segment_level") or {}).items()}
    if not seg_level or set(seg_level.values()) - set(LEVELS):
        raise AdapterError("spine_mets_ct_seg: adapter_args.segment_level must map SEG segment labels to levels T1-L5")
    p = {"mode": a["mode"], "label_attr": a.get("segment_label_attr", "SegmentLabel"), "segment_level": seg_level,
         "position_tol": float(a.get("position_tol_mm", 0.01)), "volume_margin_mm": float(a.get("volume_margin_mm", 40)),
         "fragment_near_mm": float(a.get("fragment_near_mm", 10)),
         "fragment_large_mm3": float(a.get("fragment_large_mm3", 100)),
         "blank_max_hu": float(a.get("blank_max_hu", -500)),
         "edge_body_frac": float(a.get("edge_body_frac", 0.2)),
         "edge_min_volume_ratio": float(a.get("edge_min_volume_ratio", 0.6)),
         "body_tol_mm": float(a.get("body_tol_mm", 5)), "union_frac": float(a.get("union_frac", 0.25)),
         "axial_min_fraction": float(a.get("axial_min_fraction", 0.5)),
         "min_fraction": float(a.get("min_fraction", 0.3)), "box_min_area": int(a.get("box_min_area", 64)),
         "speck_px": int(a.get("speck_px", 20)),
         "ct_windows": [[float(c), float(w)] for c, w in a.get("ct_windows", [[400, 1800]])],
         "margin_mm": float(a.get("margin_mm", 20)), "anchor_margin_mm": float(a.get("anchor_margin_mm", 30)),
         "anchor_view_mm": float(a.get("anchor_view_mm", 25)), "gap_margin_mm": float(a.get("gap_margin_mm", 3)),
         "window_max": int(a.get("window_max", 8)), "max_aspect": float(a.get("max_aspect", 2.5)),
         "body_min_frac": float(a.get("body_min_frac", 0.5)), "body_inset": float(a.get("body_inset", 0.2)),
         "min_part_levels": int(a.get("min_part_levels", 3)),
         "max_column_aspect": float(a.get("max_column_aspect", 4.0)),
         "sagittal_offsets_mm": [float(x) for x in a.get("sagittal_offsets_mm", [-5, 0, 5])],
         "gaps_confirmed": {str(k): sorted(v, key=LEVEL_INDEX.get) for k, v in (a.get("level_gaps_confirmed") or {}).items()},
         "lesion_axial_fracs": [float(x) for x in a.get("lesion_axial_fracs", [0.3, 0.5, 0.7])],
         "normal_axial_fracs": [float(x) for x in a.get("normal_axial_fracs", [0.5])],
         "axial_central": float(a.get("axial_central", 0.6)),
         "grounded_margin_mm": float(a.get("grounded_margin_mm", 30)), "crop_margin_mm": float(a.get("crop_margin_mm", 10)),
         "crop_other_max_frac": float(a.get("crop_other_max_frac", 0.25)),
         "lesion_window_half": int(a.get("lesion_window_half", 3)), "min_long_side_px": int(a.get("min_long_side_px", 0)),
         "text_args": {"class_words": a.get("text_class_words") or TEXT_CLASS_WORDS,
                       "other_words": a.get("text_other_words") or TEXT_OTHER_WORDS,
                       "filler_words": a.get("text_filler_words") or TEXT_FILLER_WORDS},
         "seed_key": (ctx.entry.get("source") or {}).get("download_group") or ctx.entry["id"],
         "out_dir": str(ctx.raw / "_derived" / a["mode"])}
    if p["volume_margin_mm"] < max(p["margin_mm"], p["anchor_margin_mm"], p["anchor_view_mm"], p["grounded_margin_mm"],
                                   p["crop_margin_mm"]):
        raise AdapterError("spine_mets_ct_seg: volume_margin_mm must cover every crop margin and anchor_view_mm")
    if set(p["gaps_confirmed"]) and any(set(v) - set(LEVELS) for v in p["gaps_confirmed"].values()):
        raise AdapterError("spine_mets_ct_seg: level_gaps_confirmed must list levels T1-L5")
    if p["mode"] == "vertebrae":
        smap = {str(k): str(v) for k, v in (a.get("segment_map") or {}).items()}
        if set(smap) != set(seg_level) or set(smap.values()) - natives:
            raise AdapterError("spine_mets_ct_seg: segment_map must cover segment_level and map to registry natives")
        p["level_native"] = {seg_level[s]: n for s, n in smap.items()}
    else:
        cls = {str(k): str(v) for k, v in (a.get("class_columns") or {}).items()}
        if not cls or (set(cls.values()) | {NOT_INVOLVED}) != natives:
            raise AdapterError(f"spine_mets_ct_seg: class_columns natives + {NOT_INVOLVED!r} must equal the registry labels")
        p["class_columns"] = cls
    return p


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    if a.get("mode") not in MODES:
        raise AdapterError(f"spine_mets_ct_seg: adapter_args.mode must be one of {MODES}, not {a.get('mode')!r}")
    assert_not_quarantined(ctx.raw)
    if not ctx.usable("train"):                  # no official split: every patient is train/val
        return
    p = _params(ctx, {lab["native"] for lab in ctx.entry["labels"]})
    root = ctx.raw / a.get("root", "_fetch/tcia")
    if not root.is_dir():
        raise AdapterError(f"spine_mets_ct_seg: missing {root}")
    table = None
    if p["mode"] == "lesion_type":
        table = read_lesion_table(ctx.raw / a["labels_xlsx"], a.get("labels_sheet", "Spine-Mets-CT-SEG"),
                                  a.get("case_column", "Case"), a.get("text_column", "Vertebrae with Lesions"),
                                  p["class_columns"])
    jobs = []
    for pdir in sorted(root.glob(a.get("patient_glob", "[0-9][0-9][0-9][0-9][0-9]"))):
        if not pdir.is_dir() or not PATIENT.match(pdir.name):
            continue
        found = patient_series(pdir, ctx.stats)
        if found is None:
            continue
        job = {"patient": pdir.name, "ct_dir": str(found[0]), "seg": str(found[1]),
               "seg_rel": found[1].relative_to(ctx.raw).as_posix(), "params": p}
        if table is not None:
            if pdir.name not in table:
                ctx.stats["skip:patient_not_in_lesion_table"] += 1
                continue
            job.update(cells=table[pdir.name]["cells"], text=table[pdir.name]["text"])
        jobs.append(job)
    if table is not None:
        ctx.stats["lesion_table_patients_without_images"] += len(set(table) - {j["patient"] for j in jobs})
    ns = a.get("holdout_namespace")
    workers = max(1, min(MAX_WORKERS, int(a.get("workers", MAX_WORKERS))))
    for job, (recs, st) in _run(jobs, workers):
        ctx.stats.update(st)
        for r in recs:
            rec = ctx.record(Path(r["image"]), r["relpath"], "train", group_override=job["patient"], **r["fields"])
            if ns:                               # hash under the shared namespace (same patients in both entries)
                rec["split"] = Context({"id": ns}, ctx.raw, ctx.work, a).assign(rec["group"])
            yield rec
