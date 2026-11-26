"""UCSF-PDGM adapter (registry entries ucsf_pdgm_tumor_subregion, ucsf_pdgm_diagnosis, ucsf_pdgm_who_grade and
ucsf_pdgm_mgmt; download_group ucsf_pdgm).

Layout (TCIA IBM Aspera Faspex public package 1065, the collection's only image row 'Images and Annotations', CC BY
4.0; browsed metadata-only and received on 2026-10-31 by data_engine.download -> fetchers.aspera_fetch, fetch_config.yaml
ucsf_pdgm.aspera.include). Under <raw> = /home/prachh/work/mmbu/raw/ucsf_pdgm, adapter_args.root is
'_fetch/aspera/UCSF-PDGM-v5':
  <scan>_nifti/<scan>_{FLAIR,T1,T1c,T2}.nii.gz   the four skull-stripped structural sequences without bias correction
  <scan>_nifti/<scan>_tumor_segmentation.nii.gz  the tumour label map (model pre-segmentation, manually corrected)
  <scan>_nifti/.aspera_done                      the fetcher's per-folder marker (never read)
  <scan> = UCSF-PDGM-<4-digit patient number>, or UCSF-PDGM-<patient>_FU<days>d for the six follow-up scans (TCIA:
  'some initial ID are followup imaging of others, therefore the true number of patients in this Collection is 495 not
  501'). 501 scan folders x 5 files = 2,505 files. The package's other 19 files per scan (bias-corrected copies, DWI,
  SWI, ASL, DTI, brain masks) are never fetched. Anything else below the root is an unknown layout: AdapterError (stop
  and review).
  _downloads/UCSF-PDGM-metadata_v5.csv (adapter_args.metadata, sha256-pinned by metadata_sha256): one row per scan (501;
  base IDs are written with 3 digits, 'UCSF-PDGM-004', follow-ups with 4, 'UCSF-PDGM-0433_FU007d'), columns ID, ...,
  WHO CNS Grade, Final pathologic diagnosis (WHO 2021), MGMT status, ..., BraTS21 ID, BraTS21 Segmentation Cohort,
  BraTS21 MGMT Cohort. The scan folders must be exactly the metadata's scans (and adapter_args.expected_scans of them).
Volumes (checked 2026-11-26): 240 x 240 x 155 at 1 mm, one affine for the five files of a scan (axis codes L, P, S:
diag(-1, -1, 1), origin (0, 239, 0)); images int16, skull-stripped with the background exactly 0; label maps uint8 with
values in {0, 1, 2, 4} only (no other value in any of the 501): 1 non-enhancing/necrotic tumour, 2 surrounding FLAIR
abnormality, 4 enhancing tumour (the BraTS 2021 protocol in which the segmentations were made). The v5 volumes are not
voxel-aligned with the BraTS 2021 copies of the same scans (voxel r about 0.2 even for UCSF-PDGM-0391 against its own
BraTS2021_00716, 2026-11-26), so BraTS links come from the tables, never from a voxel correlation. Volumes and label
maps are reoriented to RAS (nibabel io_orientation) and shown in radiological convention (anterior up, patient right on
the viewer's left), as brats2021, msd_task01_braintumour and upenn_gbm.

Modes (adapter_args.mode):
  subregion   ucsf_pdgm_tumor_subregion: per slice a cleaned label map with mask_values {voxel value: native}, its labels
              and one box per 8-connected component (grounded_mask, grounded_box, detection), for every scan.
  clinical    ucsf_pdgm_diagnosis / ucsf_pdgm_who_grade / ucsf_pdgm_mgmt: one image-level label per patient from the
              metadata column adapter_args.label_col of the PATIENT's row (a follow-up's own row must agree), verbatim or
              through label_values; values in skip_values are counted and skipped before any volume is read; any other
              value stops the run. The tumour label map only picks slices; the records carry no mask.
Slices: the axial slices with >= min_area voxels of select_values (all three compartments); more than max_slices are
thinned (slice_rule 'ends' = evenly spaced with the first and last kept, the generic nifti_seg rule; 'centres' = the
centre of each of max_slices equal parts). Every chosen slice is rendered for each sequence in adapter_args.sequences
(records carry 'sequence': FLAIR, T1, T1c or T2, plus 'scan', 'slice_index' and 'window').
Window: one per volume: percentiles lo ~ U(mri_percentiles.lo) and hi ~ U(mri_percentiles.hi) of the brain voxels
(non-zero), drawn with a generator seeded by (download group, scan, sequence), so all four entries render a slice
identically; the PNGs live under <raw>/_derived/slices/<render key>/<scan>/ and are shared.
Signal guard: a sequence's slice is kept only when >= min_signal_frac of the slice's tumour pixels are non-zero in that
sequence (stats skip:no_signal_under_mask:<sequence>).
Cleanup and boxes (subregion): every 8-connected component of a compartment smaller than speck_area px and every
enclosed 4-connected background pinhole smaller than speck_area px takes the most common value of its one-pixel ring; a
slice left without labels is skipped. Boxes are the 8-connected components of each label (>= box_min_area px;
detection_ok records whether every component is boxed). count is None.

Splits, groups and holdout: no official split (registry split.official none), so every record is official 'train'
unless its patient is listed by brats_eval_cohorts (below). The group is the patient, 'UCSF-PDGM-<patient>': a
follow-up scan takes its patient's group and side. The train/holdout side must agree with every other brain-tumour
entry that holds the patient (brats2021*, msd_task01_braintumour, upenn_gbm_*), so it comes from the pinned crosswalk
(adapter_args.crosswalk + crosswalk_sha256, read through brain_tumour_lists) for every patient one of whose scans is a
BraTS 2021 case (brats_links: the metadata's 'BraTS21 ID', plus documented adapter_args.followup_links); every other
patient takes core's group hash keyed by the download group (holdout_frac must be the crosswalk's). Every crosswalk
'UCSF-PDGM' row must be linked to a scan, or be listed with its evidence in adapter_args.crosswalk_rows_without_scan
(a BraTS 2021 case under a UCSF-PDGM number that no v5 scan carries; it keeps its own crosswalk side in the BraTS
entries), so that no BraTS case of a UCSF-PDGM patient can take another side there than the patient takes here.
BraTS 2021 cohorts: adapter_args.brats_eval_cohorts (e.g. ['Validation']; [] for none) makes every record of a patient
with a BraTS 2021 case in a listed cohort (either task) official 'val' (evaluation only).
"""
from __future__ import annotations

import csv
import hashlib
import itertools
import json
import multiprocessing
import os
import random
import re
import threading
from collections import Counter, defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image
from scipy import ndimage

from data_engine.adapters.core import DEFAULT_HOLDOUT_FRAC, AdapterError, Context
from data_engine.adapters.custom import brain_tumour_lists
from data_engine.adapters.masks import EIGHT, components
from data_engine.guard import assert_not_quarantined

MAX_WORKERS = 6                                  # shared node: at most 6 worker processes per adapter run
MODES = ("subregion", "clinical")
SEQUENCES = ("FLAIR", "T1", "T1c", "T2")         # package file suffixes, also the records' 'sequence'
SLICE_RULES = ("ends", "centres")
ROOT = "_fetch/aspera/UCSF-PDGM-v5"
METADATA = "_downloads/UCSF-PDGM-metadata_v5.csv"
ID_COL, BRATS_COL = "ID", "BraTS21 ID"
COHORT_COLS = {"task1_cohort": "BraTS21 Segmentation Cohort", "task2_cohort": "BraTS21 MGMT Cohort"}
COLLECTION = "UCSF-PDGM"                         # crosswalk 'Data Collection' of the rows with a UCSF-PDGM patient number
SCAN = re.compile(r"^UCSF-PDGM-\d{4}(?:_FU\d{3}d)?$")          # package scan ID; a follow-up carries its patient's number
CSV_ID = re.compile(r"^UCSF-PDGM-(\d{3,4})(_FU\d{3}d)?$")       # metadata ID: 3-digit base IDs, 4-digit follow-ups
BRATS_ID = re.compile(r"^BraTS2021_\d{5}$")
KINDS = SEQUENCES + ("tumor_segmentation",)
FILE = re.compile(r"^(UCSF-PDGM-\d{4}(?:_FU\d{3}d)?)_nifti/\1_(FLAIR|T1|T1c|T2|tumor_segmentation)\.nii\.gz$")
MARKER = ".aspera_done"                          # aspera_fetch's per-folder completion marker (never read)
FOUR = ndimage.generate_binary_structure(2, 1)
RENDER_VERSION = 1                               # bump when the slice rendering changes (new slice directory)


# ---- identifiers and metadata --------------------------------------------------------------------------------------
def scan_id(raw: str) -> str:
    """Metadata ID -> package scan ID: 'UCSF-PDGM-004' -> 'UCSF-PDGM-0004'; 'UCSF-PDGM-0433_FU007d' unchanged.
    AdapterError for anything else."""
    m = CSV_ID.match(str(raw).strip())
    if not m:
        raise AdapterError(f"ucsf_pdgm: not a UCSF-PDGM ID: {raw!r}")
    return f"UCSF-PDGM-{int(m.group(1)):04d}{m.group(2) or ''}"


def patient_of(scan: str) -> str:
    """The patient of a scan: 'UCSF-PDGM-0433_FU007d' -> 'UCSF-PDGM-0433' (a follow-up scan is named after the patient
    it follows up; TCIA: 'some initial ID are followup imaging of others')."""
    if not SCAN.match(scan):
        raise AdapterError(f"ucsf_pdgm: not a scan ID: {scan!r}")
    return scan.split("_", 1)[0]


def read_metadata(path: Path) -> dict[str, dict]:
    """Scan ID -> metadata row (all columns, stripped). Every row needs a well-formed, unique ID."""
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    need = {ID_COL, BRATS_COL, *COHORT_COLS.values()}
    if not rows or need - set(rows[0]):
        raise AdapterError(f"ucsf_pdgm: {path.name} has no rows or lacks the columns {sorted(need - set(rows[0] if rows else {}))}")
    out: dict[str, dict] = {}
    for row in rows:
        row = {k: (v or "").strip() for k, v in row.items()}
        sid = scan_id(row[ID_COL])
        if sid in out:
            raise AdapterError(f"ucsf_pdgm: {path.name}: {sid} occurs twice")
        out[sid] = row
    for sid in out:
        if patient_of(sid) not in out:
            raise AdapterError(f"ucsf_pdgm: {path.name}: follow-up {sid} has no row of its patient {patient_of(sid)}")
    return out


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---- layout --------------------------------------------------------------------------------------------------------
def discover(root: Path) -> dict[str, dict[str, Path]]:
    """{scan: {kind: path}} (kind in FLAIR | T1 | T1c | T2 | tumor_segmentation) for the files one folder below root.
    The fetcher's .aspera_done marker inside each scan folder is ignored; any other entry (a folder or file with
    another name, a partial transfer, a stray file) means an unknown layout: AdapterError (stop and review). Only names
    are read here."""
    scans: dict[str, dict[str, Path]] = {}
    for d in sorted(root.iterdir()):
        if not d.is_dir() or not d.name.endswith("_nifti") or not SCAN.match(d.name[:-len("_nifti")]):
            raise AdapterError(f"ucsf_pdgm: unexpected entry {d.name!r} in {root} (not the package layout; review)")
        scans[d.name[:-len("_nifti")]] = {}
    for path in sorted(root.glob("*/*")):
        rel = path.relative_to(root).as_posix()
        if path.name == MARKER and path.is_file():
            continue
        m = FILE.match(rel) if path.is_file() else None
        if m is None:
            raise AdapterError(f"ucsf_pdgm: unexpected entry {rel!r} below {root} (not the package layout; review)")
        scans[m.group(1)][m.group(2)] = path
    return scans


# ---- patients, follow-ups and the brain-tumour crosswalk -----------------------------------------------------------
def brats_links(meta: dict[str, dict], cw: brain_tumour_lists.Crosswalk, pinned: dict[str, str],
                without_scan: dict[str, str] | None = None) -> dict[str, str]:
    """scan -> BraTS2021 ID for every scan that is a BraTS 2021 case: the metadata column 'BraTS21 ID', plus the
    follow-up scans in `pinned` (adapter_args.followup_links: follow-ups whose 'BraTS21 ID' is blank, linked by
    evidence documented in the registry). Checked against the pinned crosswalk, so that a UCSF-PDGM patient can never
    be grouped or sided differently from its BraTS 2021 scans:
      - every linked ID is a crosswalk row of collection 'UCSF-PDGM' whose bare patient number ('ucsf_id') is the
        scan's own ID for a baseline scan, and a number with no scan of its own for a follow-up (the scan's ID before
        the follow-up was renamed);
      - the metadata's two BraTS21 cohort columns equal the crosswalk's cohorts;
      - each crosswalk 'UCSF-PDGM' row is linked to exactly one scan, or is listed in `without_scan`
        (adapter_args.crosswalk_rows_without_scan: BraTS2021 ID -> the evidence that no v5 scan is that case). A listed
        row must be a 'UCSF-PDGM' row that no scan carries, under a patient number that is no scan of the metadata;
        any other left-over row stops the run (a left-over BraTS case of a UCSF-PDGM patient could take another side
        in the BraTS entries than the patient takes here)."""
    without_scan = dict(without_scan or {})
    for b, why in sorted(without_scan.items()):
        rec = cw.patients.get(b)
        if rec is None or rec.get("collection") != COLLECTION or not rec.get("ucsf_id"):
            raise AdapterError(f"ucsf_pdgm: crosswalk_rows_without_scan {b!r} is not a '{COLLECTION}' row of the crosswalk")
        if not isinstance(why, str) or not why.strip():
            raise AdapterError(f"ucsf_pdgm: crosswalk_rows_without_scan {b}: give the evidence that no scan is that case")
        if rec["ucsf_id"] in meta:
            raise AdapterError(f"ucsf_pdgm: crosswalk_rows_without_scan {b}: its patient number {rec['ucsf_id']} is a scan "
                               "of the metadata (link that scan instead)")
    links: dict[str, str] = {}
    for sid, row in meta.items():
        if row[BRATS_COL]:
            if not BRATS_ID.match(row[BRATS_COL]):
                raise AdapterError(f"ucsf_pdgm: {sid}: malformed BraTS21 ID {row[BRATS_COL]!r}")
            links[sid] = row[BRATS_COL]
    for sid, b in sorted(pinned.items()):
        if sid not in meta or sid == patient_of(sid):
            raise AdapterError(f"ucsf_pdgm: followup_links key {sid!r} is not a follow-up scan of the metadata")
        if sid in links:
            raise AdapterError(f"ucsf_pdgm: followup_links {sid}: the metadata already links it to {links[sid]}")
        links[sid] = b
    used: dict[str, str] = {}
    for sid, b in sorted(links.items()):
        rec = cw.patients.get(b)
        if rec is None or rec.get("collection") != COLLECTION or not rec.get("ucsf_id"):
            raise AdapterError(f"ucsf_pdgm: {sid} -> {b} is not a '{COLLECTION}' row of the crosswalk")
        if b in used:
            raise AdapterError(f"ucsf_pdgm: {b} is linked to two scans ({used[b]}, {sid})")
        used[b] = sid
        if sid == patient_of(sid):
            if rec["ucsf_id"] != sid:
                raise AdapterError(f"ucsf_pdgm: {sid} -> {b}, but the crosswalk gives {b} to {rec['ucsf_id']}")
        elif rec["ucsf_id"] in meta:
            raise AdapterError(f"ucsf_pdgm: follow-up {sid} -> {b}, whose crosswalk patient number {rec['ucsf_id']} "
                               "is a scan of its own (a renamed follow-up keeps no scan under its old number)")
        if sid not in pinned:
            for key, col in COHORT_COLS.items():
                if meta[sid][col] != (rec.get(key) or ""):
                    raise AdapterError(f"ucsf_pdgm: {sid} -> {b}: metadata {col!r} {meta[sid][col]!r} != crosswalk "
                                       f"{key} {rec.get(key)!r}")
    listed_but_linked = sorted(set(without_scan) & set(used))
    if listed_but_linked:
        raise AdapterError(f"ucsf_pdgm: crosswalk_rows_without_scan lists rows that a scan carries: "
                           f"{[(b, used[b]) for b in listed_but_linked]}")
    left = sorted(b for b, r in cw.patients.items() if r.get("collection") == COLLECTION and r.get("ucsf_id")
                  and b not in used and b not in without_scan)
    if left:
        raise AdapterError(f"ucsf_pdgm: crosswalk '{COLLECTION}' rows linked to no scan: "
                           f"{[(b, cw.patients[b]['ucsf_id']) for b in left[:5]]} (add a documented followup_links "
                           "or crosswalk_rows_without_scan entry, or review the crosswalk)")
    return links


def patient_sides(ctx: Context, scans, links: dict[str, str], cw: brain_tumour_lists.Crosswalk) -> dict[str, dict]:
    """patient -> {'side', 'source', 'brats', 'keys'}: the crosswalk side of the patient's BraTS 2021 scans (all of its
    scans' BraTS2021 IDs must share one side; a conflict stops the run), else core's group hash of the patient keyed by
    the download group (holdout_frac), which every entry of the group shares."""
    by_patient: dict[str, list[str]] = defaultdict(list)
    for sid in scans:
        by_patient[patient_of(sid)].append(sid)
    out = {}
    for pt, sids in sorted(by_patient.items()):
        brats = sorted(links[s] for s in sids if s in links)
        sides = {cw.side(b) for b in brats}
        if len(sides) > 1:
            raise AdapterError(f"ucsf_pdgm: patient {pt}: its BraTS 2021 scans {brats} lie on different crosswalk sides "
                               f"{sorted(sides)}; the crosswalk must link them as one patient")
        out[pt] = {"side": sides.pop() if sides else ctx.assign(pt), "source": "crosswalk" if brats else "hash",
                   "brats": brats, "keys": sorted({cw.patient(b) for b in brats})}
    return out


def brats_eval_only(sides: dict[str, dict], cw: brain_tumour_lists.Crosswalk, cohorts: list[str]) -> set[str]:
    """Patients with a BraTS 2021 case in one of `cohorts` (adapter_args.brats_eval_cohorts, e.g. ['Validation']) of
    either task: their scans are BraTS 2021 official validation scans, so all of the patient's records carry
    official_split 'val' (evaluation only; build_shards trains on official 'train' only)."""
    want = set(cohorts)
    return {pt for pt, s in sides.items()
            if any({cw.record(b).get("task1_cohort"), cw.record(b).get("task2_cohort")} & want for b in s["brats"])}


# ---- volumes -------------------------------------------------------------------------------------------------------
def label_volume(arr: np.ndarray, values: list[int]) -> tuple[np.ndarray | None, str]:
    """Label-map array -> uint8 volume, or (None, reason) when it holds non-integral values or values other than 0 and
    `values`."""
    a = np.asarray(arr)
    if not np.issubdtype(a.dtype, np.integer):
        if not np.all(np.isfinite(a)) or not np.array_equal(a, np.round(a)):
            return None, "non_integral_mask"
    present = {int(v) for v in np.unique(a)}
    if present - {0} - set(values):
        return None, "unlisted_mask_values"
    return a.astype(np.uint8), "ok"


def canonical_zooms(zooms, ornt) -> list[float]:
    """Voxel sizes in the order of the RAS-reoriented array (ornt from nibabel io_orientation)."""
    out = [0.0, 0.0, 0.0]
    for src, (dst, _) in enumerate(ornt):
        out[int(dst)] = float(zooms[src])
    return out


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
    return np.asarray(Image.fromarray(arr.astype(np.float32)).resize(shape[::-1], Image.BILINEAR))


def volume_window(data: np.ndarray, rng: random.Random, lo_pct, hi_pct) -> tuple[float, float]:
    """One intensity window per volume over the brain (the non-zero voxels of the skull-stripped volume): lo at a
    percentile drawn from lo_pct, hi from hi_pct."""
    flat = np.asarray(data, np.float32).ravel()
    brain = flat[flat != 0] if (flat != 0).any() else flat
    lo = float(np.percentile(brain, rng.uniform(*lo_pct)))
    hi = float(np.percentile(brain, rng.uniform(*hi_pct)))
    return lo, (hi if hi > lo else lo + 1.0)


def to_uint8(img2d: np.ndarray, lo: float, hi: float) -> np.ndarray:
    x = np.asarray(img2d, np.float32)
    return (np.clip((x - lo) / (hi - lo), 0, 1) * 255).round().astype(np.uint8)


# ---- slices, cleanup and boxes -------------------------------------------------------------------------------------
def pick_slices(area: np.ndarray, min_area: int, k: int, rule: str = "ends") -> list[int]:
    """Slices with >= min_area labelled voxels; more than k are thinned to k. 'ends': evenly spaced, first and last kept
    (the generic nifti_seg rule); 'centres': the centre of each of k equal parts of the candidate list."""
    idx = [int(i) for i in np.flatnonzero(np.asarray(area) >= min_area)]
    if len(idx) <= k or k < 1:
        return idx if k >= 1 else []
    if rule == "centres":
        return [idx[int((j + 0.5) * len(idx) / k)] for j in range(k)]
    return [idx[round(j * (len(idx) - 1) / (k - 1))] for j in range(k)] if k > 1 else [idx[len(idx) // 2]]


def absorb_specks(lm: np.ndarray, values: list[int], speck_area: int, passes: int = 4) -> tuple[np.ndarray, int]:
    """Each 8-connected component of a value in `values` smaller than speck_area px, and each 4-connected background
    component smaller than speck_area px that does not touch the border (a pinhole), takes the most common value of
    its one-pixel ring (background when the ring is mostly background). Repeats while something changes (<= passes).
    Returns (label map, components absorbed); the input is not modified."""
    out, n = lm, 0
    h, w = lm.shape
    for _ in range(passes):
        changed = False
        for v in list(values) + [0]:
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
                vals = out[win][ring]
                new = int(np.bincount(vals).argmax()) if vals.size else 0
                if new == v:
                    continue
                if out is lm:
                    out = lm.copy()
                out[win][sp] = new
                n += 1
                changed = True
        if not changed:
            break
    return out, n


def mask_fields(lm: np.ndarray, names: dict[int, str], box_min_area: int) -> dict:
    """Record fields of a cleaned slice label map: the values present, their natives and one box per 8-connected
    component (largest first within a label, labels in value order). detection_ok is False when some component is
    smaller than box_min_area (left unboxed), so detection never sees an incomplete box set."""
    present = [v for v in sorted(names) if (lm == v).any()]
    boxes, box_labels, complete = [], [], True
    for v in present:
        got = components(lm, v, box_min_area)
        complete = complete and len(got) == len(components(lm, v, 1))
        for b in got:
            boxes.append([float(t) for t in b])
            box_labels.append(names[v])
    labels = sorted(names[v] for v in present)
    return {"mask_values": {str(v): names[v] for v in present}, "mask_labels": labels, "labels": labels,
            "boxes": boxes, "box_labels": box_labels, "detection_ok": complete}


def signal_frac(img2d: np.ndarray, region: np.ndarray) -> float:
    """Share of the region's pixels that hold signal (non-zero) in the slice; 0 for an empty region."""
    return float((img2d[region] != 0).mean()) if region.any() else 0.0


# ---- per-scan worker -----------------------------------------------------------------------------------------------
def _write_png(arr: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.{os.getpid()}.tmp.png")
    Image.fromarray(arr).save(tmp)
    os.replace(tmp, path)


def _process_scan(job: dict) -> tuple[list[dict], dict]:
    """Choose the axial slices of one scan from its tumour label map and render them for every sequence (runs in a
    worker process). Subregion mode also cleans, boxes and writes the slice label maps."""
    import nibabel as nib
    p, stats, scan = job["params"], Counter(), job["scan"]
    seg = nib.load(job["label"])
    if len(seg.shape) != 3:
        stats["skip:label_not_3d"] += 1
        return [], dict(stats)
    lab, why = label_volume(np.asanyarray(seg.dataobj), p["label_values"])
    if lab is None:
        stats[f"skip:{why}"] += 1
        return [], dict(stats)
    ornt = nib.orientations.io_orientation(seg.affine)
    lab = np.ascontiguousarray(nib.orientations.apply_orientation(lab, ornt))
    zooms = canonical_zooms(seg.header.get_zooms()[:3], ornt)
    chosen = pick_slices(np.isin(lab, p["select_values"]).sum(axis=(0, 1)), p["min_area"], p["max_slices"],
                         p["slice_rule"])
    if not chosen:
        stats["skip:no_slice_reaches_min_area"] += 1
        return [], dict(stats)
    row_sp, col_sp = zooms[1], zooms[0]                             # display rows run along y, columns along x
    shape = square_shape((lab.shape[1], lab.shape[0]), row_sp, col_sp)
    slices = {}
    for z in chosen:
        full = resize(np.ascontiguousarray(display(lab[:, :, z])).astype(np.int32), shape, nearest=True)
        s = {"z": z, "images": {}, "windows": {}, "region": np.isin(full, p["select_values"])}
        if job["mode"] == "subregion":
            keep = sorted(p["names"])
            lm = np.where(np.isin(full, keep), full, 0)
            before = {int(x) for x in np.unique(lm)} - {0}
            lm, n = absorb_specks(lm, keep, p["speck_area"])
            stats["specks_absorbed"] += n
            fields = mask_fields(lm, p["names"], p["box_min_area"])
            for v in sorted(before - {int(k) for k in fields["mask_values"]}):
                stats[f"label_dropped_as_speck:{p['names'][v]}"] += 1
            if not fields["detection_ok"]:
                stats["slices_with_unboxed_component"] += 1
            if not fields["mask_labels"]:
                stats["skip:empty_slice"] += 1
                continue
            mpath = Path(job["mask_dir"]) / scan / f"{scan}_axi{z:04d}.png"
            _write_png(np.ascontiguousarray(lm).astype(np.uint8), mpath)
            s.update(fields, mask=str(mpath), region=lm > 0)
        slices[z] = s
    if not slices:
        return [], dict(stats)
    for seq in p["sequences"]:
        path = job["images"].get(seq)
        if path is None:
            stats[f"skip:missing_sequence:{seq}"] += 1
            continue
        img = nib.load(path)
        if img.shape != seg.shape:
            stats[f"skip:image_label_shape_mismatch:{seq}"] += 1
            continue
        if not np.allclose(img.affine, seg.affine, atol=p["affine_atol"]):
            stats[f"skip:image_label_affine_mismatch:{seq}"] += 1
            continue
        data = np.asarray(nib.orientations.apply_orientation(np.asanyarray(img.dataobj), ornt), np.float32)
        rng = random.Random(f"{p['seed_key']}::{scan}::{seq}")
        lo, hi = volume_window(data, rng, p["lo_pct"], p["hi_pct"])
        for z, s in slices.items():
            src = resize(np.ascontiguousarray(display(data[:, :, z])), shape, nearest=False)
            if signal_frac(src, s["region"]) < p["min_signal_frac"]:
                stats[f"skip:no_signal_under_mask:{seq}"] += 1      # a cut-short or missing field of view
                continue
            ipath = Path(job["out_dir"]) / scan / f"{scan}_{seq}_axi{z:04d}.png"
            if not ipath.exists():                                  # written once per rendering key, shared by entries
                _write_png(np.ascontiguousarray(to_uint8(src, lo, hi)), ipath)
            s["images"][seq] = str(ipath)
            s["windows"][seq] = [round(lo, 4), round(hi, 4)]
    out = []
    for z in sorted(slices):
        s = slices.pop(z)
        s.pop("region")
        if not s["images"]:
            stats["skip:slice_without_sequences"] += 1
            continue
        s["size"] = [int(shape[1]), int(shape[0])]
        out.append(s)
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
def render_key(params: dict) -> str:
    """Slice directory name: the rendering inputs (window percentiles, seed key, code version). Every entry renders
    identical slices from identical inputs and therefore shares the files; different inputs never overwrite them."""
    key = {"v": RENDER_VERSION, "lo": params["lo_pct"], "hi": params["hi_pct"], "seed": params["seed_key"]}
    return "r" + hashlib.sha1(json.dumps(key, sort_keys=True).encode()).hexdigest()[:8]


def params_for(ctx: Context) -> dict:
    """Validated adapter_args of one entry (mode, labels, slice and rendering settings)."""
    a = ctx.args
    mode = a.get("mode")
    if mode not in MODES:
        raise AdapterError(f"ucsf_pdgm: adapter_args.mode must be one of {MODES}, got {mode!r}")
    if a.get("parts"):
        raise AdapterError("ucsf_pdgm: no 'parts' (every scan renders all its sequences in one pass)")
    for key in ("split_from", "group_from", "holdout_namespace"):
        if key in a:
            raise AdapterError(f"ucsf_pdgm: {key} is not used (no official split; the group is the patient; sides come "
                               "from the crosswalk or core's hash keyed by the download group); drop it")
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    seqs = list(a.get("sequences") or (SEQUENCES if mode == "subregion" else ("FLAIR", "T1c")))
    if not seqs or set(seqs) - set(SEQUENCES) or len(set(seqs)) != len(seqs):
        raise AdapterError(f"ucsf_pdgm: sequences must be distinct members of {SEQUENCES}, got {seqs}")
    p = {"mode": mode, "sequences": seqs, "min_area": int(a.get("min_area", 30)),
         "max_slices": int(a.get("max_slices", 12)), "box_min_area": int(a.get("box_min_area", 16)),
         "slice_rule": a.get("slice_rule", "ends"), "affine_atol": float(a.get("affine_atol", 1e-3)),
         "seed_key": (ctx.entry.get("source") or {}).get("download_group") or ctx.entry["id"]}
    if p["min_area"] < 1 or p["max_slices"] < 1:
        raise AdapterError("ucsf_pdgm: min_area and max_slices must be >= 1")
    if p["slice_rule"] not in SLICE_RULES:
        raise AdapterError(f"ucsf_pdgm: slice_rule must be one of {SLICE_RULES}, got {p['slice_rule']!r}")
    p["speck_area"] = int(a.get("speck_area", p["box_min_area"]))
    if p["speck_area"] < p["box_min_area"]:
        raise AdapterError("ucsf_pdgm: speck_area must be >= box_min_area, so that every component left is boxed")
    p["min_signal_frac"] = float(a.get("min_signal_frac", 0.5))
    if not 0.0 <= p["min_signal_frac"] <= 1.0:
        raise AdapterError(f"ucsf_pdgm: min_signal_frac must lie in [0, 1], got {p['min_signal_frac']}")
    pct = a.get("mri_percentiles") or {"lo": [0.0, 1.0], "hi": [99.0, 99.9]}
    p["lo_pct"], p["hi_pct"] = [float(x) for x in pct["lo"]], [float(x) for x in pct["hi"]]
    cohorts = a.get("brats_eval_cohorts")
    if cohorts is None or not isinstance(cohorts, list) or set(cohorts) - {"Training", "Validation"}:
        raise AdapterError("ucsf_pdgm: brats_eval_cohorts must be a list of BraTS 2021 cohorts ('Validation', 'Training') "
                           f"whose patients are evaluation-only ([] for none), got {cohorts!r}")
    p["brats_eval_cohorts"] = sorted(cohorts)
    p["label_values"] = sorted(int(v) for v in (a.get("label_map_values") or [1, 2, 4]))
    p["select_values"] = sorted(int(v) for v in (a.get("select_values") or p["label_values"]))
    if not p["select_values"] or set(p["select_values"]) - set(p["label_values"]) or min(p["label_values"]) < 1:
        raise AdapterError("ucsf_pdgm: select_values (label-map values that pick slices) must be label-map values >= 1")
    if mode == "subregion":
        names = ctx.mask_value_map()
        if set(names.values()) != natives or len(names) != len(natives) or set(names) != set(p["label_values"]):
            raise AdapterError(f"ucsf_pdgm: mask_values must map each label-map value {p['label_values']} to one "
                               f"native {sorted(natives)}, got {names}")
        if a.get("label_col") or a.get("label_values") or a.get("skip_values"):
            raise AdapterError("ucsf_pdgm: subregion mode takes its labels from the label map; drop label_col, "
                               "label_values and skip_values")
        p["names"] = names
    else:
        if a.get("mask_values"):
            raise AdapterError("ucsf_pdgm: clinical mode records carry no mask; drop mask_values")
        if not a.get("label_col"):
            raise AdapterError("ucsf_pdgm: clinical mode needs label_col (the metadata column holding the label)")
        values = {str(k): str(v) for k, v in (a.get("label_values") or {}).items()}
        if set(values.values()) - natives:
            raise AdapterError(f"ucsf_pdgm: label_values must map to natives {sorted(natives)}, got {values}")
        p["label_col"], p["label_map"] = a["label_col"], values
        p["skip_values"] = sorted({str(v) for v in a.get("skip_values") or []})
        if set(p["skip_values"]) & (natives | set(values)):
            raise AdapterError(f"ucsf_pdgm: skip_values {p['skip_values']} overlap the labels")
    return p


def _crosswalk(ctx: Context) -> brain_tumour_lists.Crosswalk:
    """The pinned brain-tumour crosswalk (sha256 checked); its holdout fraction must be this entry's."""
    cw = brain_tumour_lists.load(ctx.args)
    frac = float(ctx.args.get("holdout_frac", DEFAULT_HOLDOUT_FRAC))
    if abs(frac - cw.frac) > 1e-12:
        raise AdapterError(f"ucsf_pdgm: holdout_frac {frac} differs from the crosswalk's {cw.frac}")
    return cw


def label_of(meta: dict[str, dict], scan: str, p: dict, natives: set[str]) -> tuple[str | None, str]:
    """(native label, raw value) of a scan in clinical mode, from its PATIENT's row (a follow-up's own row must agree);
    (None, raw value) for a skip value. Any other value stops the run."""
    base, own = meta[patient_of(scan)][p["label_col"]], meta[scan][p["label_col"]]
    if own != base:
        raise AdapterError(f"ucsf_pdgm: follow-up {scan}: {p['label_col']!r} {own!r} differs from its patient's {base!r}")
    if base in p["skip_values"]:
        return None, base
    native = p["label_map"].get(base, base)
    if native not in natives:
        raise AdapterError(f"ucsf_pdgm: {patient_of(scan)}: {p['label_col']!r} value {base!r} is neither a native "
                           f"{sorted(natives)} nor a skip value {p['skip_values']}")
    return native, base


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    params = params_for(ctx)
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    root = ctx.raw / a.get("root", ROOT)
    meta_path = ctx.raw / a.get("metadata", METADATA)
    for path in (root, meta_path):
        assert_not_quarantined(path)
    if not root.is_dir():
        raise AdapterError(f"ucsf_pdgm: package root {root} not found")
    want = a.get("metadata_sha256")
    if not want or sha256_file(meta_path) != want:
        raise AdapterError(f"ucsf_pdgm: {meta_path.name} sha256 is not adapter_args.metadata_sha256 {want!r} (the "
                           "labels and BraTS links were reviewed on that file)")
    meta = read_metadata(meta_path)
    if params["mode"] == "clinical" and params["label_col"] not in next(iter(meta.values())):
        raise AdapterError(f"ucsf_pdgm: label_col {params['label_col']!r} is not a column of {meta_path.name}")
    cw = _crosswalk(ctx)
    scans = discover(root)
    expected = int(a.get("expected_scans", len(meta)))
    if set(scans) != set(meta) or len(scans) != expected:
        raise AdapterError(f"ucsf_pdgm: scan folders ({len(scans)}) are not the metadata's scans ({len(meta)}; "
                           f"expected_scans {expected}): e.g. missing {sorted(set(meta) - set(scans))[:3]}, unknown "
                           f"{sorted(set(scans) - set(meta))[:3]}")
    pinned = {str(k): str(v) for k, v in (a.get("followup_links") or {}).items()}
    without_scan = a.get("crosswalk_rows_without_scan") or {}
    if not isinstance(without_scan, dict):
        raise AdapterError("ucsf_pdgm: crosswalk_rows_without_scan must map BraTS2021 IDs to their evidence")
    links = brats_links(meta, cw, pinned, {str(k): v for k, v in without_scan.items()})
    ctx.stats["crosswalk_rows_without_scan"] += len(without_scan)
    sides = patient_sides(ctx, scans, links, cw)
    eval_only = brats_eval_only(sides, cw, params["brats_eval_cohorts"])
    for pt, s in sides.items():
        ctx.stats[f"patients_side:{s['side']}"] += 1
        ctx.stats[f"patients_side_source:{s['source']}"] += 1
        if len(s["keys"]) > 1:
            ctx.stats["patients_with_several_crosswalk_keys"] += 1
        if pt in eval_only:
            ctx.stats[f"patients_brats_eval_only:{s['side']}"] += 1
    rel_root = root.relative_to(ctx.raw).as_posix()
    out_dir = str(ctx.raw / "_derived" / "slices" / render_key(params))
    mask_dir = str(ctx.raw / "_derived" / "masks" / ctx.entry["id"])
    jobs = []
    for scan in sorted(scans):
        split = ctx.official_split(f"{rel_root}/{scan}_nifti")     # no official split: 'train'
        if patient_of(scan) in eval_only:
            split = "val"                                          # a BraTS 2021 validation case: evaluation only
        if not ctx.usable(split):
            continue
        label = None
        if params["mode"] == "clinical":
            label, raw_value = label_of(meta, scan, params, natives)
            if label is None:                                      # skipped before any of its files is read
                ctx.stats[f"skip:label_value:{raw_value}"] += 1
                continue
        files = scans[scan]
        if "tumor_segmentation" not in files:
            ctx.stats["skip:no_label_volume"] += 1
            continue
        images = {s: files[s] for s in params["sequences"] if s in files}
        for path in [files["tumor_segmentation"], *images.values()]:
            assert_not_quarantined(path)
        pt = patient_of(scan)
        jobs.append({"scan": scan, "patient": pt, "side": sides[pt]["side"], "mode": params["mode"], "split": split,
                     "label_native": label, "label": str(files["tumor_segmentation"]),
                     "images": {s: str(f) for s, f in images.items()},
                     "rels": {s: f.relative_to(ctx.raw).as_posix() for s, f in images.items()},
                     "params": params, "out_dir": out_dir, "mask_dir": mask_dir})
    workers = max(1, min(MAX_WORKERS, int(a.get("workers", MAX_WORKERS))))
    for job, (slices, st) in _run(jobs, workers):
        ctx.stats.update(st)
        ctx.stats["scans"] += 1
        ctx.stats[f"scans_side:{job['side']}"] += 1
        if not slices:
            ctx.stats["scans_without_records"] += 1
            continue
        for s in slices:
            for seq in params["sequences"]:
                if seq not in s["images"]:
                    continue
                if params["mode"] == "subregion":
                    fields = {k: s[k] for k in ("mask", "mask_values", "mask_labels", "labels", "boxes", "box_labels",
                                                "detection_ok")}
                else:
                    fields = {"labels": [job["label_native"]]}
                rec = ctx.record(Path(s["images"][seq]), f"{job['rels'][seq]}#axial{s['z']}", job["split"],
                                 group_override=job["patient"], count=None, size=s["size"], **fields)
                rec["split"] = job["side"]
                rec.update(sequence=seq, scan=job["scan"], slice_index=s["z"], window=s["windows"][seq])
                yield rec
