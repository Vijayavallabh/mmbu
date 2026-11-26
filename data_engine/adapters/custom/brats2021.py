"""BraTS 2021 adapter (registry entries brats2021 and brats2021_mgmt; download_group brats2021).

Layout (TCIA IBM Aspera Faspex public package 636 'Challenge data both tasks'; browsed metadata-only and received on
2026-10-25 by data_engine.download -> fetchers.aspera_fetch with fetch_config.yaml brats2021.aspera.receive_dirs
'/RSNA-ASNR-MICCAI-BraTS-2021/BraTS2021_TrainingSet/*'). Under <raw> = /home/prachh/work/mmbu/raw/brats2021:
  _fetch/aspera/RSNA-ASNR-MICCAI-BraTS-2021/BraTS2021_TrainingSet/<collection>/<BraTS2021_NNNNN>/
      <BraTS2021_NNNNN>_{flair,t1,t1ce,t2,seg}.nii.gz      (adapter_args.root; 8 collection folders, 1,251 case folders,
      6,255 files, 13,383,266,621 bytes, every size equal to the Faspex listing and every file passing gzip -t)
  <collection> is the package's grouping of the crosswalk 'Data Collection' values: ACRIN-FMISO-Brain (4 cases),
  CPTAC-GBM (33), IvyGAP (30), TCGA-GBM (102), TCGA-LGG (65), UCSF-PDGM (263), UPENN-GBM (403) and
  new-not-previously-in-TCIA (351 = Collection 1/3/4/5/7/9 and the UCSF-PDGM_Additional / UPENN-GBM_Additional rows).
  Every case folder is a crosswalk row with 'Segmentation (Task 1) Cohort' == 'Training', in the folder of its row's
  collection (checked on every run), and every Training row has a folder (adapter_args.expected_cases).
  Not received: BraTS2021_ValidationSet (219 Task 1 validation cases, images only: official validation, no public
  masks), the *_dcm folders (source DICOM) and the root .sums file.
  _downloads/BraTS2021_MappingToTCIA.xlsx (adapter_args.mapping): TCIA's ID crosswalk, sheet 'TCIA', 1,479 BraTS2021
  IDs (eight written without the 'BraTS2021_' prefix, normalised here) and 7 blank rows. Read with a stdlib reader.
Volumes (all 1,251 cases read 2026-10-25): 240 x 240 x 155 at 1 mm, one affine per case shared by its five files
(axis codes L, P, S: diag(-1, -1, 1), origin (0, 239, 0)); images int16 (1,059-1,062 per sequence) or float32 (189-192,
mostly new-not-previously-in-TCIA and IvyGAP), background exactly 0 (14 volumes also hold 1-1,409 slightly negative
interpolation voxels); label maps uint8 / uint16 / int16 with values {0, 1, 2, 4} (1 NCR, 2 ED, 4 ET; TCIA and the
paper): all three in 1,180 cases, {0, 2, 4} in 37, {0, 1, 2} in 27, {0, 2} in 6, {0, 1, 4} in 1. 11-105 axial slices per
case (median 64) have >= 30 labelled voxels.
Orientation: volumes and label maps are reoriented to RAS (nibabel io_orientation) and axial slices are shown in
radiological convention (anterior up, patient right on the viewer's left). Checked on the anatomy: in every case the
inferior 15% of the brain lies 8.8-38.1 voxels posterior to the brain centroid (cerebellum), and the 262 cases that are
the same scans as msd_task01_braintumour training cases match MSD's cached axial renders in this display orientation at
Pearson r >= 0.9998 per slice in all four sequences (no in-plane rotation or flip).

Splits: brats2021 (mode subregion) takes the official split from the case's crosswalk row (split_from
'col:Segmentation (Task 1) Cohort', Training -> train); only Training cases ship a label map, so every record is
official 'train'. brats2021_mgmt (mode mgmt) walks the crosswalk rows with an 'MGMT (Task 2) Cohort' (split_from
'col:MGMT (Task 2) Cohort': Training -> train, Validation -> val, official validation = evaluation only) and uses the
Task 1 volumes of the same BraTS2021 ID; rows without them (the Task 1 validation cohort and the Task 2-only cases)
are counted and skipped (stats skip:no_volumes:*), nothing else is fetched for them. The 570 testing cases were never
released. A row with a blank Task 2 cohort is not a Task 2 case (stats skip:not_a_task2_case).
Groups and holdout: the group is the patient key of the pinned brain-tumour crosswalk (adapter_args.crosswalk +
crosswalk_sha256; data_engine.adapters.custom.brain_tumour_lists), i.e. the BraTS2021 ID, except where several IDs are
scans of one patient (brain_tumour_same_patient.json + brain_tumour_same_patient_review.json: one pixel-identical pair,
two pairs documented by the UCSF-PDGM metadata and the reviewed shift-tolerant pairs, mostly UCSF-PDGM_Additional scans
of UCSF-PDGM patients; 200 IDs in 98 patients), which share the lowest ID as their key. The train/holdout side also
comes from the crosswalk: the cached msd_task01_braintumour side for the patients that are MSD Task01 training scans,
'train' for every other patient with several IDs (conservative same-patient rule, 2026-11-01), else core's group hash
of 'brats::<patient key>' (holdout_namespace brats, holdout_frac 0.08). ucsf_pdgm_* and upenn_gbm_* take the same sides
from the same file, so a patient shared by these entries is on one side everywhere, and both BraTS entries hold out the
same patients.

Labels: brats2021 maps label-map values through adapter_args.mask_values (1 NCR, 2 ED, 4 ET, the registry natives
verbatim; the composite regions TC and WT are not classes). brats2021_mgmt maps the crosswalk 'MGMT value' through
adapter_args.label_values ('1' methylated, '0' unmethylated); any other value stops the run. Natives are never merged
or split.
Slices: per case, the axial slices with >= min_area voxels of select_values (all three sub-regions); more than
max_slices are thinned. slice_rule 'ends' = the generic nifti_seg rule (evenly spaced, first and last kept; brats2021,
12 slices); 'centres' = the centres of max_slices equal parts of the candidate list (brats2021_mgmt, 4 slices away from
the tumour's thin top and bottom). The same slices are rendered in all four sequences (records carry 'sequence':
T2-FLAIR, T1, T1Gd, T2).
Window: one per volume: percentiles lo ~ U(mri_percentiles.lo) and hi ~ U(mri_percentiles.hi) of the brain voxels
(non-zero), drawn with a generator seeded by download group, case and sequence, so both entries and every run render a
slice identically; the PNGs live under <raw>/_derived/slices/<render key>/ and are shared by the two entries.
Signal guard: a sequence's slice is kept only when >= min_signal_frac of the slice's tumour pixels are non-zero in that
sequence (stats skip:no_signal_under_mask:<sequence>), so a cut-short field of view never shows black under a mask.
Cleanup and boxes (brats2021): on each slice, every 8-connected component of a sub-region smaller than speck_area px,
and every enclosed 4-connected background pinhole smaller than speck_area px, takes the most common value of its
one-pixel ring (a speck inside another sub-region merges into it rather than leaving a hole; an isolated one is erased).
A slice left without labels is skipped. Boxes are the 8-connected components of each label (>= box_min_area px; with
speck_area >= box_min_area every remaining component is boxed, detection_ok records that). count is None: a per-slice
component count is not an object count.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import multiprocessing
import os
import random
import re
import threading
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image
from scipy import ndimage

from data_engine.adapters.core import DEFAULT_HOLDOUT_FRAC, AdapterError, Context
import data_engine.adapters.custom.brain_tumour_lists as brain_tumour_lists   # full path: core.compact_code_hash hashes it
from data_engine.adapters.masks import EIGHT, components
from data_engine.guard import assert_not_quarantined

MAX_WORKERS = 6                                  # shared node: at most 6 worker processes per adapter run
MODES = ("subregion", "mgmt")
SEQUENCES = ("flair", "t1", "t1ce", "t2")        # package file suffixes
SEQUENCE_NAMES = {"flair": "T2-FLAIR", "t1": "T1", "t1ce": "T1Gd", "t2": "T2"}   # registry names (record 'sequence')
SLICE_RULES = ("ends", "centres")
ROOT = "_fetch/aspera/RSNA-ASNR-MICCAI-BraTS-2021/BraTS2021_TrainingSet"
MAPPING = "_downloads/BraTS2021_MappingToTCIA.xlsx"
SHEET = "TCIA"
NEW_FOLDER = "new-not-previously-in-TCIA"
# crosswalk 'Data Collection' value -> package folder; every other value sits under NEW_FOLDER
TCIA_FOLDERS = {"ACRIN-FMISO-Brain (ACRIN 6684)": "ACRIN-FMISO-Brain", "CPTAC-GBM": "CPTAC-GBM", "IvyGAP": "IvyGAP",
                "TCGA-GBM": "TCGA-GBM", "TCGA-LGG": "TCGA-LGG", "UCSF-PDGM": "UCSF-PDGM", "UPENN-GBM": "UPENN-GBM"}
COLS = {"collection": "Data Collection (as on TCIA+additional)", "site": "Site ID",
        "patient": "PatientID on TCIA Radiology Portal", "id": "BraTS2021 ID", "task1": "Segmentation (Task 1) Cohort",
        "task2": "MGMT (Task 2) Cohort", "mgmt": "MGMT value"}
BRATS_ID = re.compile(r"^BraTS2021_\d{5}$")
FILE = re.compile(r"^([^/]+)/(BraTS2021_\d{5})/\2_(flair|t1|t1ce|t2|seg)\.nii\.gz$")
FOUR = ndimage.generate_binary_structure(2, 1)
RENDER_VERSION = 1                               # bump when the slice rendering changes (new slice directory)
_M = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
_R = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
_PR = "http://schemas.openxmlformats.org/package/2006/relationships"


# ---- crosswalk spreadsheet -----------------------------------------------------------------------------------------
def _col(ref: str | None, fallback: int) -> int:
    if not ref:
        return fallback
    n = 0
    for ch in re.match(r"[A-Z]+", ref).group(0):
        n = n * 26 + ord(ch) - 64
    return n - 1


def read_xlsx(path: Path, sheet_name: str | None = None) -> list[dict[str, str]]:
    """Rows of one worksheet (default: the first) as {header: cell text}: shared/inline strings and numbers, stripped."""
    with zipfile.ZipFile(path) as z:
        sheets = ET.fromstring(z.read("xl/workbook.xml")).findall(f"{{{_M}}}sheets/{{{_M}}}sheet")
        sheet = next((s for s in sheets if sheet_name in (None, s.get("name"))), None)
        if sheet is None:
            raise AdapterError(f"{path.name}: no worksheet {sheet_name!r}")
        rels = ET.fromstring(z.read("xl/_rels/workbook.xml.rels")).findall(f"{{{_PR}}}Relationship")
        target = next(r.get("Target") for r in rels if r.get("Id") == sheet.get(f"{{{_R}}}id"))
        part = target.lstrip("/") if target.startswith("/") else f"xl/{target}"
        shared = []
        if "xl/sharedStrings.xml" in z.namelist():
            shared = ["".join(t.text or "" for t in si.iter(f"{{{_M}}}t"))
                      for si in ET.fromstring(z.read("xl/sharedStrings.xml")).findall(f"{{{_M}}}si")]
        rows = []
        for r in ET.fromstring(z.read(part)).iter(f"{{{_M}}}row"):
            cells: dict[int, str] = {}
            for c in r.findall(f"{{{_M}}}c"):
                t, v = c.get("t"), c.find(f"{{{_M}}}v")
                if t == "s":
                    val = shared[int(v.text)]
                elif t == "inlineStr":
                    val = "".join(x.text or "" for x in c.iter(f"{{{_M}}}t"))
                else:
                    val = v.text if v is not None else ""
                cells[_col(c.get("r"), max(cells, default=-1) + 1)] = (val or "").strip()
            if cells:
                rows.append([cells.get(i, "") for i in range(max(cells) + 1)])
    if not rows:
        return []
    header = rows[0]
    return [dict(zip(header, row + [""] * (len(header) - len(row)))) for row in rows[1:]]


def normalise_id(raw: str) -> str:
    """'BraTS2021_00169' or a bare '00169' / '169' -> 'BraTS2021_00169'; AdapterError for anything else."""
    s = str(raw).strip()
    if re.fullmatch(r"\d{1,5}", s):
        return f"BraTS2021_{int(s):05d}"
    if BRATS_ID.match(s):
        return s
    raise AdapterError(f"not a BraTS2021 ID: {raw!r}")


def read_mapping(path: Path) -> dict[str, dict]:
    """BraTS2021 ID -> crosswalk row (the xlsx columns, plus 'brats21_id' and 'folder', the package folder of its
    collection). A row without an ID must be blank; an ID may occur once."""
    rows = read_xlsx(path, SHEET)
    missing = sorted(set(COLS.values()) - set(rows[0] if rows else {}))
    if not rows or missing:
        raise AdapterError(f"{path.name}: sheet {SHEET!r} has no rows or lacks the columns {missing}")
    out: dict[str, dict] = {}
    for row in rows:
        if not row[COLS["id"]]:
            if any(row.values()):
                raise AdapterError(f"{path.name}: a row without a BraTS2021 ID holds data: {row}")
            continue
        bid = normalise_id(row[COLS["id"]])
        if bid in out:
            raise AdapterError(f"{path.name}: {bid} occurs twice")
        out[bid] = {**row, "brats21_id": bid, "folder": TCIA_FOLDERS.get(row[COLS["collection"]], NEW_FOLDER)}
    return out


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---- layout --------------------------------------------------------------------------------------------------------
def discover(root: Path) -> dict[str, dict]:
    """{case: {'folder': collection folder, <kind>: path}} for the files three levels below root (kind in flair | t1 |
    t1ce | t2 | seg). Any other entry at that depth, a case folder with another name, or a case in two collection
    folders means an unknown layout: AdapterError (stop and review). The fetcher's <collection>.aspera_done markers
    beside the collection folders are not at that depth."""
    cases: dict[str, dict] = {}
    for d in sorted(root.glob("*/*")):
        rel = d.relative_to(root).as_posix()
        if not d.is_dir() or not BRATS_ID.match(d.name):
            raise AdapterError(f"brats2021: unexpected entry {rel!r} below {root} (not the package layout; review)")
        if d.name in cases:
            raise AdapterError(f"brats2021: case {d.name} is in two collection folders")
        cases[d.name] = {"folder": d.parent.name}
    for path in sorted(root.glob("*/*/*")):
        rel = path.relative_to(root).as_posix()
        m = FILE.match(rel) if path.is_file() else None
        if m is None:
            raise AdapterError(f"brats2021: unexpected entry {rel!r} below {root} (not the package layout; review)")
        cases[m.group(2)][m.group(3)] = path
    return cases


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
    return np.asarray(Image.fromarray(arr).resize(shape[::-1], Image.BILINEAR))


def volume_window(data: np.ndarray, rng: random.Random, lo_pct, hi_pct) -> tuple[float, float]:
    """One intensity window per volume over the brain (the non-zero voxels; the background is exactly 0): lo at a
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


# ---- per-case worker -----------------------------------------------------------------------------------------------
def _write_png(arr: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.{os.getpid()}.tmp.png")
    Image.fromarray(arr).save(tmp)
    os.replace(tmp, path)


def _process_case(job: dict) -> tuple[list[dict], dict]:
    """Choose the axial slices of one case from its label map and render them for every sequence (runs in a worker
    process). Subregion mode also cleans, boxes and writes the slice label maps."""
    import nibabel as nib
    p, stats, case = job["params"], Counter(), job["case"]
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
    area = np.isin(lab, p["select_values"]).sum(axis=(0, 1))
    chosen = pick_slices(area, p["min_area"], p["max_slices"], p["slice_rule"])
    if not chosen:
        stats["skip:no_slice_reaches_min_area"] += 1
        return [], dict(stats)
    row_sp, col_sp = zooms[1], zooms[0]                             # display rows run along y, columns along x
    shape = square_shape((lab.shape[1], lab.shape[0]), row_sp, col_sp)
    slices = {}
    for z in chosen:
        lm = resize(np.ascontiguousarray(display(lab[:, :, z])).astype(np.int32), shape, nearest=True)
        s = {"z": z, "images": {}, "windows": {}, "tumour": np.isin(lm, p["select_values"])}
        if job["mode"] == "subregion":
            keep = sorted(p["names"])
            lm = np.where(np.isin(lm, keep), lm, 0)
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
            mpath = Path(job["mask_dir"]) / case / f"{case}_axi{z:04d}.png"
            _write_png(np.ascontiguousarray(lm).astype(np.uint8), mpath)
            s.update(fields, mask=str(mpath), tumour=lm > 0)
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
        rng = random.Random(f"{p['seed_key']}::{case}::{seq}")
        lo, hi = volume_window(data, rng, p["lo_pct"], p["hi_pct"])
        for z, s in slices.items():
            src = resize(np.ascontiguousarray(display(data[:, :, z])), shape, nearest=False)
            if float((src[s["tumour"]] != 0).mean()) < p["min_signal_frac"]:
                stats[f"skip:no_signal_under_mask:{seq}"] += 1
                continue
            ipath = Path(job["out_dir"]) / case / f"{case}_{seq}_axi{z:04d}.png"
            _write_png(np.ascontiguousarray(to_uint8(src, lo, hi)), ipath)
            s["images"][seq] = str(ipath)
            s["windows"][seq] = [round(lo, 4), round(hi, 4)]
    out = []
    for z in sorted(slices):
        s = slices.pop(z)
        s.pop("tumour")
        s["size"] = [int(shape[1]), int(shape[0])]
        out.append(s)
    return out, dict(stats)


def mp_context():
    """'fork' while this process runs a single Python thread; 'forkserver' when other threads run (compact feeds these
    records to its own process pool), because a child forked from a multi-threaded process can deadlock on a lock that
    another thread held at fork time."""
    return multiprocessing.get_context("fork" if threading.active_count() == 1 else "forkserver")


def _run(jobs: list[dict], workers: int):
    """(job, _process_case(job)) in job order; at most 2 x workers cases in flight, the rest cancelled on early exit."""
    if workers <= 1:
        for job in jobs:
            yield job, _process_case(job)
        return
    ex = ProcessPoolExecutor(max_workers=workers, mp_context=mp_context())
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
def render_key(params: dict) -> str:
    """Slice directory name: the rendering inputs (window percentiles, seed key, code version). Both entries render
    identical slices from identical inputs and therefore share the files; different inputs never overwrite them."""
    key = {"v": RENDER_VERSION, "lo": params["lo_pct"], "hi": params["hi_pct"], "seed": params["seed_key"]}
    return "r" + hashlib.sha1(json.dumps(key, sort_keys=True).encode()).hexdigest()[:8]


def params_for(ctx: Context) -> dict:
    """Validated adapter_args of one entry (mode, label maps, slice and rendering settings)."""
    a = ctx.args
    mode = a.get("mode")
    if mode not in MODES:
        raise AdapterError(f"brats2021: adapter_args.mode must be one of {MODES}, got {mode!r}")
    if a.get("parts"):
        raise AdapterError("brats2021: no 'parts' (every case renders all sequences in one pass; parts would repeat it)")
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    seqs = list(a.get("sequences") or SEQUENCES)
    if not seqs or set(seqs) - set(SEQUENCES) or len(set(seqs)) != len(seqs):
        raise AdapterError(f"brats2021: sequences must be distinct members of {SEQUENCES}, got {seqs}")
    p = {"mode": mode, "sequences": seqs, "min_area": int(a.get("min_area", 30)),
         "max_slices": int(a.get("max_slices", 12)), "box_min_area": int(a.get("box_min_area", 16)),
         "slice_rule": a.get("slice_rule", "ends"), "min_signal_frac": float(a.get("min_signal_frac", 0.5)),
         "affine_atol": float(a.get("affine_atol", 1e-3)),
         "seed_key": (ctx.entry.get("source") or {}).get("download_group") or ctx.entry["id"]}
    if p["slice_rule"] not in SLICE_RULES:
        raise AdapterError(f"brats2021: slice_rule must be one of {SLICE_RULES}, got {p['slice_rule']!r}")
    p["speck_area"] = int(a.get("speck_area", p["box_min_area"]))
    if p["speck_area"] < p["box_min_area"]:
        raise AdapterError("brats2021: speck_area must be >= box_min_area, so that every component left is boxed")
    pct = a.get("mri_percentiles") or {"lo": [0.0, 1.0], "hi": [99.0, 99.9]}
    p["lo_pct"], p["hi_pct"] = [float(x) for x in pct["lo"]], [float(x) for x in pct["hi"]]
    p["label_values"] = sorted(int(v) for v in (a.get("label_map_values") or [1, 2, 4]))
    p["select_values"] = sorted(int(v) for v in (a.get("select_values") or p["label_values"]))
    if not p["select_values"] or set(p["select_values"]) - set(p["label_values"]):
        raise AdapterError("brats2021: select_values (label-map values that pick slices) must be label-map values")
    if mode == "subregion":
        names = ctx.mask_value_map()
        if set(names.values()) != natives or len(names) != len(natives) or set(names) != set(p["label_values"]):
            raise AdapterError(f"brats2021: mask_values must map each label-map value {p['label_values']} to one native "
                               f"{sorted(natives)}, got {names}")
        p["names"] = names
    else:
        lv = {str(k): v for k, v in (a.get("label_values") or {}).items()}
        if set(lv) != {"0", "1"} or set(lv.values()) != natives:
            raise AdapterError(f"brats2021: label_values must map the 'MGMT value' codes '0' and '1' to the natives "
                               f"{sorted(natives)}, got {lv}")
        p["mgmt_labels"] = lv
    return p


def _crosswalk(ctx: Context, mapping_path: Path) -> brain_tumour_lists.Crosswalk:
    """The pinned crosswalk; its namespace and frac must be this entry's, and it must be built from this xlsx."""
    a = ctx.args
    cw = brain_tumour_lists.load(a)
    frac = float(a.get("holdout_frac", DEFAULT_HOLDOUT_FRAC))
    if a.get("holdout_namespace") != cw.namespace or abs(frac - cw.frac) > 1e-12:
        raise AdapterError(f"brats2021: holdout_namespace / holdout_frac ({a.get('holdout_namespace')!r}, {frac}) differ "
                           f"from the crosswalk's ({cw.namespace!r}, {cw.frac})")
    want = (json.loads((brain_tumour_lists.LIST_DIR / a["crosswalk"]).read_text())["sources"]
            .get("brats2021_mapping") or {}).get("sha256")
    if want != sha256_file(mapping_path):
        raise AdapterError(f"brats2021: {mapping_path.name} is not the file the crosswalk was built from (sha256)")
    return cw


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    params = params_for(ctx)
    root = ctx.raw / a.get("root", ROOT)
    mapping_path = ctx.raw / a.get("mapping", MAPPING)
    if not root.is_dir():
        raise AdapterError(f"brats2021: package root {root} not found")
    assert_not_quarantined(mapping_path)
    mapping = read_mapping(mapping_path)
    cw = _crosswalk(ctx, mapping_path)
    cases = discover(root)
    training = {b for b, row in mapping.items() if row[COLS["task1"]] == "Training"}
    if set(cases) != training or len(cases) != int(a.get("expected_cases", len(training))):
        raise AdapterError(f"brats2021: case folders ({len(cases)}) are not the crosswalk's Task 1 Training cases "
                           f"({len(training)}; expected_cases {a.get('expected_cases')}): e.g. missing "
                           f"{sorted(training - set(cases))[:3]}, unknown {sorted(set(cases) - training)[:3]}")
    for b, files in cases.items():
        if files["folder"] != mapping[b]["folder"]:
            raise AdapterError(f"brats2021: {b} is in folder {files['folder']!r}, its crosswalk collection "
                               f"{mapping[b][COLS['collection']]!r} belongs in {mapping[b]['folder']!r}")
    rel_root = root.relative_to(ctx.raw).as_posix()
    out_dir = str(ctx.raw / "_derived" / "slices" / render_key(params))
    mask_dir = str(ctx.raw / "_derived" / "masks" / ctx.entry["id"])
    jobs = []
    order = sorted(cases) if params["mode"] == "subregion" else sorted(mapping)
    for b in order:
        row = mapping[b]
        if params["mode"] == "mgmt" and not row[COLS["task2"]]:
            ctx.stats["skip:not_a_task2_case"] += 1
            continue
        split = ctx.official_split(f"{rel_root}/{row['folder']}/{b}", row)
        if not ctx.usable(split):
            continue
        if b not in cases:                                   # mgmt rows whose Task 1 volumes are not in the package part
            ctx.stats[f"skip:no_volumes:task1_{(row[COLS['task1']] or 'blank').lower()}"] += 1
            continue
        files = cases[b]
        if "seg" not in files:
            ctx.stats["skip:no_label_volume"] += 1
            continue
        label = None
        if params["mode"] == "mgmt":
            code = row[COLS["mgmt"]]
            if code not in params["mgmt_labels"]:
                raise AdapterError(f"brats2021: {b}: 'MGMT value' {code!r} is not one of {sorted(params['mgmt_labels'])}")
            label = params["mgmt_labels"][code]
        images = {s: files[s] for s in params["sequences"] if s in files}
        for path in [files["seg"], *images.values()]:
            assert_not_quarantined(path)
        jobs.append({"case": b, "patient": cw.patient(b), "mode": params["mode"], "split": split, "side": cw.side(b),
                     "label_native": label,
                     "label": str(files["seg"]), "images": {s: str(f) for s, f in images.items()},
                     "rels": {s: f.relative_to(ctx.raw).as_posix() for s, f in images.items()},
                     "params": params, "out_dir": out_dir, "mask_dir": mask_dir})
    workers = max(1, min(MAX_WORKERS, int(a.get("workers", MAX_WORKERS))))
    for job, (slices, st) in _run(jobs, workers):
        ctx.stats.update(st)
        ctx.stats["cases"] += 1
        ctx.stats[f"cases_side:{job['side']}"] += 1
        if not slices:
            ctx.stats["cases_without_records"] += 1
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
                rec.update(sequence=SEQUENCE_NAMES[seq], window=s["windows"][seq])
                yield rec
