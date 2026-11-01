"""UPENN-GBM adapter (registry entries upenn_gbm_tumor_subregion, upenn_gbm_idh1 and upenn_gbm_mgmt; download_group
upenn_gbm).

Layout (TCIA IBM Aspera Faspex public package 604, the CC BY 4.0 NIfTI row; browsed metadata-only and received on
2026-10-31 by data_engine.download -> fetchers.aspera_fetch, fetch_config.yaml upenn_gbm.aspera.receive_dirs). Under
<raw> = /home/prachh/work/mmbu/raw/upenn_gbm, adapter_args.root is '_fetch/aspera/UPENN-GBM/NIfTI-files':
  images_structural/<scan>/<scan>_{FLAIR,T1,T1GD,T2}.nii.gz   skull-stripped structural sequences of the 546 baseline
                                  scans some entry uses (fetch_config.yaml lists the 65 baseline scans no entry can use
                                  and never fetches the 60 follow-up _21 scans). <scan> = UPENN-GBM-<patient>_<11|21>.
  images_structural/<scan>/old/   superseded copies of the four sequences, only in the scans named in
                                  adapter_args.superseded (UPENN-GBM-00260_11, -00509_11); listed, never read
  images_segm/<scan>_segm.nii.gz  the expert-corrected label maps (147 files; the data availability CSV marks 232 scans
                                  'Corrected Tumor Segmentation' available, but the package holds these 147: the other 85
                                  are counted, stats corrected_listed_without_file)
  automated_segm/<scan>_automated_approx_segm.nii.gz   the automated (model-fused) label maps of all 611 baseline scans
  *.aspera_done                   the fetcher's markers beside the received folders (never read)
  Anything else at these places is an unknown layout: AdapterError (stop and review).
  _downloads/UPENN-GBM_clinical_info_v2.1.csv (adapter_args.clinical, sha256-pinned by clinical_sha256): one row per scan
  (671), columns ID, ..., IDH1, MGMT, ...; _downloads/UPENN-GBM_data_availability.csv (adapter_args.availability).
Volumes (checked 2026-10-31): 240 x 240 x 155 at 1 mm on the SRI24 grid, one affine for every file (axis codes L, P, S:
diag(-1, -1, 1), origin (0, 239, 0)), the BraTS 2021 grid; images int16 with the background exactly 0; label maps int16
(images_segm) or uint8 / int16 (automated_segm) with the values {0, 1, 2, 4} only: 1 NCR, 2 ED, 4 ET (the BraTS
protocol the paper follows). Volumes and label maps are reoriented to RAS (nibabel io_orientation) and shown in
radiological convention (anterior up, patient right on the viewer's left), as brats2021 and msd_task01_braintumour.

Modes (adapter_args.mode):
  subregion   upenn_gbm_tumor_subregion: the baseline scans with an expert-corrected label map (images_segm). Per slice a
              cleaned label map with mask_values {voxel value: native}, its labels and one box per 8-connected component
              (grounded_mask, grounded_box, detection). The automated maps are model-generated labels and are never used
              here (registry license.generator).
  label       upenn_gbm_idh1 / upenn_gbm_mgmt: one image-level label per patient from the clinical CSV column
              adapter_args.label_col of the baseline scan, verbatim (the registry natives); values in skip_values are
              counted and skipped before any volume is read; any other value stops the run. The slices come from the
              expert-corrected label map when the scan has one, else from the automated map (slice_source; the map only
              picks slices, the records carry no mask).
Slices: the axial slices with >= min_area voxels of select_values (all three sub-regions); more than max_slices are
thinned: slice_rule 'ends' = evenly spaced with the first and last kept (the generic nifti_seg rule; subregion, 12),
'centres' = the centre of each of max_slices equal parts of the candidate list (label, 4 slices away from the tumour's
thin top and bottom, as brats2021_mgmt). Every chosen slice is rendered for each sequence in adapter_args.sequences
(records carry 'sequence': FLAIR, T1, T1GD or T2).
Window: one per volume: percentiles lo ~ U(mri_percentiles.lo) and hi ~ U(mri_percentiles.hi) of the brain voxels
(non-zero), drawn with a generator seeded by (download group, scan, sequence), so all three entries render a slice
identically; the PNGs live under <raw>/_derived/slices/<render key>/<scan>/ and are shared.
Signal guard: a sequence's slice is kept only when >= min_signal_frac of the slice's tumour pixels are non-zero in that
sequence (stats skip:no_signal_under_mask:<sequence>).
Cleanup and boxes (subregion): as brats2021: every 8-connected component of a sub-region smaller than speck_area px and
every enclosed 4-connected background pinhole smaller than speck_area px takes the most common value of its one-pixel
ring; a slice left without labels is skipped. Boxes are the 8-connected components of each label (>= box_min_area px;
detection_ok records whether every component is boxed). count is None.

Splits, groups and holdout: no official split (registry split.official none), so every record is official 'train' and
only the baseline (_11) scan of a patient is used. The group is the patient, 'UPENN-GBM-<patient>'. The train/holdout
side must agree with every other brain-tumour entry that holds the patient (brats2021*, msd_task01_braintumour,
ucsf_pdgm_*), so it comes from the pinned crosswalk (adapter_args.crosswalk + crosswalk_sha256, read through
brain_tumour_lists): the record of the patient's BraTS2021 ID when TCIA's xlsx maps the scan (crosswalk upenn_id), or,
for a scan without an xlsx mapping, when the pinned pixel check (adapter_args.brats_match + brats_match_sha256:
data_engine/fetch_lists/upenn_gbm_brats_match.json) links it to a BraTS 2021 training case; that record's side is the
cached msd_task01_braintumour side or the 'brats::<BraTS patient key>' hash. Every other patient takes core's group hash
of '<crosswalk namespace>::UPENN-GBM-<patient>' with the crosswalk's holdout_frac (adapter_args.holdout_namespace and
holdout_frac must equal the crosswalk's). A scan the pixel check did not cover stops the run. Records carry brats21_id
(the linked BraTS2021 ID or None), brats21_task1_cohort and side_source (crosswalk-msd01 | crosswalk-hash | hash).
BraTS 2021 cohorts: UPENN-GBM has no official split, so its released labels are all usable (organizer clarification
2026-10-19), also for scans that BraTS 2021 used as Task 1 validation cases (BraTS withheld their masks; UPENN-GBM
released its own). adapter_args.exclude_brats21_task1_cohorts (default empty) skips the scans of the listed BraTS 2021
Task 1 cohorts ('Validation', 'Training') before any of their volumes is read, should that overlap be ruled out.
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
from collections import Counter, deque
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
MODES = ("subregion", "label")
SEQUENCES = ("FLAIR", "T1", "T1GD", "T2")        # package file suffixes = record 'sequence'
SLICE_RULES = ("ends", "centres")
ROOT = "_fetch/aspera/UPENN-GBM/NIfTI-files"
CLINICAL = "_downloads/UPENN-GBM_clinical_info_v2.1.csv"
AVAILABILITY = "_downloads/UPENN-GBM_data_availability.csv"
SCAN = re.compile(r"^(UPENN-GBM-\d{5})_(11|21)$")
STRUCT = re.compile(r"^(UPENN-GBM-\d{5}_(?:11|21))/(?:(old)/)?\1_(FLAIR|T1|T1GD|T2)\.nii\.gz$")
SEGM = re.compile(r"^(UPENN-GBM-\d{5}_(?:11|21))_segm\.nii\.gz$")
AUTO = re.compile(r"^(UPENN-GBM-\d{5}_(?:11|21))_automated_approx_segm\.nii\.gz$")
MARKER = ".aspera_done"
FOUR = ndimage.generate_binary_structure(2, 1)
RENDER_VERSION = 1                               # bump when the slice rendering changes (new slice directory)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---- tables --------------------------------------------------------------------------------------------------------
def read_table(path: Path, need: list[str]) -> dict[str, dict]:
    """Scan ID -> row of a UPENN-GBM CSV keyed by its 'ID' column. Every ID must be a scan ID and occur once, and the
    columns in `need` must exist."""
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    missing = sorted(set(["ID", *need]) - set(rows[0] if rows else {}))
    if not rows or missing:
        raise AdapterError(f"upenn_gbm: {path.name} has no rows or lacks the columns {missing}")
    out: dict[str, dict] = {}
    for r in rows:
        sid = (r["ID"] or "").strip()
        if not SCAN.match(sid):
            raise AdapterError(f"upenn_gbm: {path.name}: {sid!r} is not a scan ID (UPENN-GBM-NNNNN_11 or _21)")
        if sid in out:
            raise AdapterError(f"upenn_gbm: {path.name}: {sid} occurs twice")
        out[sid] = {k: (v or "").strip() for k, v in r.items()}
    return out


# ---- layout --------------------------------------------------------------------------------------------------------
def discover(root: Path, superseded: set[str] = frozenset()) -> dict:
    """{'images': {scan: {sequence: path}}, 'segm': {scan: path}, 'auto': {scan: path}, 'old': {scan: n files}} from
    file names only. A partial scan folder, an 'old' folder of a scan not in `superseded`, or any other entry is an
    unknown layout: AdapterError (stop and review)."""
    out = {"images": {}, "segm": {}, "auto": {}, "old": Counter()}
    for name in ("images_structural", "images_segm", "automated_segm"):
        if not (root / name).is_dir():
            raise AdapterError(f"upenn_gbm: {root / name} not found")
    allowed_top = {"images_structural", "images_segm", "automated_segm"}
    for p in sorted(root.iterdir()):
        stem = p.name[: -len(MARKER)] if p.name.endswith(MARKER) else p.name
        if stem not in allowed_top:
            raise AdapterError(f"upenn_gbm: unexpected entry {p.name!r} in {root} (not the package layout; review)")
    sdir = root / "images_structural"
    for d in sorted(sdir.iterdir()):
        if d.is_file() and d.name.endswith(MARKER) and SCAN.match(d.name[: -len(MARKER)]):
            continue
        if not d.is_dir() or not SCAN.match(d.name):
            raise AdapterError(f"upenn_gbm: unexpected entry images_structural/{d.name} (not the package layout)")
        for f in sorted(d.rglob("*")):
            if f.is_dir():
                if f.relative_to(d).as_posix() == "old" and d.name in superseded:
                    continue
                raise AdapterError(f"upenn_gbm: unexpected folder images_structural/{f.relative_to(sdir).as_posix()}")
            rel = f.relative_to(sdir).as_posix()
            m = STRUCT.match(rel)
            if m is None or m.group(1) != d.name:
                raise AdapterError(f"upenn_gbm: unexpected file images_structural/{rel} (not the package layout)")
            if m.group(2):
                out["old"][d.name] += 1                                  # superseded copy: listed, never read
                continue
            out["images"].setdefault(d.name, {})[m.group(3)] = f
        if set(out["images"].get(d.name, {})) != set(SEQUENCES):
            raise AdapterError(f"upenn_gbm: {d.name} lacks a structural sequence (incomplete download?)")
    for name, rx, key in (("images_segm", SEGM, "segm"), ("automated_segm", AUTO, "auto")):
        for f in sorted((root / name).iterdir()):
            m = rx.match(f.name) if f.is_file() else None
            if m is None:
                raise AdapterError(f"upenn_gbm: unexpected entry {name}/{f.name} (not the package layout)")
            out[key][m.group(1)] = f
    missing = sorted(set(superseded) - set(out["old"]))
    if missing:
        raise AdapterError(f"upenn_gbm: adapter_args.superseded names scans without an 'old' folder: {missing}")
    return out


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


# ---- per-scan worker -----------------------------------------------------------------------------------------------
def _write_png(arr: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.{os.getpid()}.tmp.png")
    Image.fromarray(arr).save(tmp)
    os.replace(tmp, path)


def _process_scan(job: dict) -> tuple[list[dict], dict]:
    """Choose the axial slices of one scan from its label map and render them for every sequence (runs in a worker
    process). Subregion mode also cleans, boxes and writes the slice label maps."""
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
            mpath = Path(job["mask_dir"]) / scan / f"{scan}_axi{z:04d}.png"
            _write_png(np.ascontiguousarray(lm).astype(np.uint8), mpath)
            s.update(fields, mask=str(mpath), tumour=lm > 0)
        slices[z] = s
    if not slices:
        return [], dict(stats)
    for seq in p["sequences"]:
        img = nib.load(job["images"][seq])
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
            if float((src[s["tumour"]] != 0).mean()) < p["min_signal_frac"]:
                stats[f"skip:no_signal_under_mask:{seq}"] += 1
                continue
            ipath = Path(job["out_dir"]) / scan / f"{scan}_{seq}_axi{z:04d}.png"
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


# ---- arguments, sides ----------------------------------------------------------------------------------------------
def render_key(params: dict) -> str:
    """Slice directory name: the rendering inputs (window percentiles, seed key, code version). The three entries render
    identical slices from identical inputs and therefore share the files; different inputs never overwrite them."""
    key = {"v": RENDER_VERSION, "lo": params["lo_pct"], "hi": params["hi_pct"], "seed": params["seed_key"]}
    return "r" + hashlib.sha1(json.dumps(key, sort_keys=True).encode()).hexdigest()[:8]


def params_for(ctx: Context) -> dict:
    """Validated adapter_args of one entry (mode, labels, slice and rendering settings)."""
    a = ctx.args
    mode = a.get("mode")
    if mode not in MODES:
        raise AdapterError(f"upenn_gbm: adapter_args.mode must be one of {MODES}, got {mode!r}")
    if a.get("parts") or a.get("split_from") or a.get("group_from"):
        raise AdapterError("upenn_gbm: no parts / split_from / group_from (no official split; the group is the patient)")
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    seqs = list(a.get("sequences") or SEQUENCES)
    if not seqs or set(seqs) - set(SEQUENCES) or len(set(seqs)) != len(seqs):
        raise AdapterError(f"upenn_gbm: sequences must be distinct members of {SEQUENCES}, got {seqs}")
    p = {"mode": mode, "sequences": seqs, "min_area": int(a.get("min_area", 30)),
         "max_slices": int(a.get("max_slices", 12)), "box_min_area": int(a.get("box_min_area", 16)),
         "slice_rule": a.get("slice_rule", "ends"), "min_signal_frac": float(a.get("min_signal_frac", 0.5)),
         "affine_atol": float(a.get("affine_atol", 1e-3)),
         "seed_key": (ctx.entry.get("source") or {}).get("download_group") or ctx.entry["id"]}
    if p["min_area"] < 1 or p["max_slices"] < 1:
        raise AdapterError("upenn_gbm: min_area and max_slices must be >= 1")
    if p["slice_rule"] not in SLICE_RULES:
        raise AdapterError(f"upenn_gbm: slice_rule must be one of {SLICE_RULES}, got {p['slice_rule']!r}")
    if not 0.0 <= p["min_signal_frac"] <= 1.0:
        raise AdapterError(f"upenn_gbm: min_signal_frac must lie in [0, 1], got {p['min_signal_frac']}")
    p["speck_area"] = int(a.get("speck_area", p["box_min_area"]))
    if p["speck_area"] < p["box_min_area"]:
        raise AdapterError("upenn_gbm: speck_area must be >= box_min_area, so that every component left is boxed")
    pct = a.get("mri_percentiles") or {"lo": [0.0, 1.0], "hi": [99.0, 99.9]}
    p["lo_pct"], p["hi_pct"] = [float(x) for x in pct["lo"]], [float(x) for x in pct["hi"]]
    p["label_values"] = sorted(int(v) for v in (a.get("label_map_values") or [1, 2, 4]))
    p["select_values"] = sorted(int(v) for v in (a.get("select_values") or p["label_values"]))
    if not p["select_values"] or set(p["select_values"]) - set(p["label_values"]):
        raise AdapterError("upenn_gbm: select_values (label-map values that pick slices) must be label-map values")
    if mode == "subregion":
        names = ctx.mask_value_map()
        if set(names.values()) != natives or len(names) != len(natives) or set(names) != set(p["label_values"]):
            raise AdapterError(f"upenn_gbm: mask_values must map each label-map value {p['label_values']} to one native "
                               f"{sorted(natives)}, got {names}")
        if a.get("label_col") or a.get("skip_values"):
            raise AdapterError("upenn_gbm: subregion mode takes its labels from the label maps; drop label_col / "
                               "skip_values")
        p["names"] = names
    else:
        col, skip = a.get("label_col"), [str(v) for v in a.get("skip_values") or []]
        if not col:
            raise AdapterError("upenn_gbm: label mode needs adapter_args.label_col (a clinical CSV column)")
        if set(skip) & natives:
            raise AdapterError(f"upenn_gbm: skip_values {skip} overlap the natives {sorted(natives)}")
        if a.get("mask_values"):
            raise AdapterError("upenn_gbm: label mode records carry no mask; drop mask_values")
        p["label_col"], p["skip_values"], p["natives"] = col, skip, sorted(natives)
    return p


def _crosswalk(ctx: Context) -> tuple[brain_tumour_lists.Crosswalk, dict]:
    """The pinned crosswalk and the pinned UPENN-GBM pixel check; namespace and frac must be the crosswalk's, and the
    pixel check must have been built against this crosswalk."""
    a = ctx.args
    cw = brain_tumour_lists.load(a)
    frac = float(a.get("holdout_frac", DEFAULT_HOLDOUT_FRAC))
    if a.get("holdout_namespace") != cw.namespace or abs(frac - cw.frac) > 1e-12:
        raise AdapterError(f"upenn_gbm: holdout_namespace / holdout_frac ({a.get('holdout_namespace')!r}, {frac}) differ "
                           f"from the crosswalk's ({cw.namespace!r}, {cw.frac})")
    name, want = a.get("brats_match"), a.get("brats_match_sha256")
    if not name or not want or Path(name).name != name:
        raise AdapterError("upenn_gbm: adapter_args.brats_match (a file name in data_engine/fetch_lists/) and "
                           "brats_match_sha256 are required")
    path = brain_tumour_lists.LIST_DIR / name
    if not path.is_file():
        raise AdapterError(f"upenn_gbm: {path} is missing (adapter_args.brats_match)")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != want:
        raise AdapterError(f"upenn_gbm: {name}: sha256 differs from adapter_args.brats_match_sha256; rebuild the caches "
                           "of every upenn_gbm entry after re-pinning")
    match = json.loads(raw)
    if match.get("sources", {}).get("crosswalk_sha256") != cw.sha256:
        raise AdapterError(f"upenn_gbm: {name} was built against another crosswalk; re-run "
                           "data_engine.fetch_lists.upenn_gbm_brats_match")
    rows = {r["scan"]: r for r in match.get("scans", [])}
    for scan, b in (match.get("links") or {}).items():
        if rows.get(scan, {}).get("status") != "pixel_link" or rows[scan].get("linked_brats21_id") != b:
            raise AdapterError(f"upenn_gbm: {name}: link {scan} -> {b} disagrees with its scan row")
        cw.record(b)                                               # the linked case must be a crosswalk record
    return cw, rows


def side_of(scan: str, cw: brain_tumour_lists.Crosswalk, rows: dict, by_upenn: dict) -> dict:
    """{'side', 'side_source', 'brats21_id', 'brats21_task1_cohort'} of one UPENN-GBM scan (see the module docstring)."""
    patient = SCAN.match(scan).group(1)
    row = rows.get(scan)
    if row is None:
        raise AdapterError(f"upenn_gbm: {scan} is not in the pinned pixel check (adapter_args.brats_match); re-run "
                           "data_engine.fetch_lists.upenn_gbm_brats_match before using this scan")
    rec = by_upenn.get(patient.split("-", 2)[2]) if scan.endswith("_11") else None
    if rec is not None and row.get("xlsx_brats21_id") != rec["brats21_id"]:
        raise AdapterError(f"upenn_gbm: {scan}: the pixel check records xlsx ID {row.get('xlsx_brats21_id')}, the "
                           f"crosswalk {rec['brats21_id']}")
    if rec is None and row.get("status") == "pixel_link":
        rec = cw.record(row["linked_brats21_id"])
    if rec is None:
        return {"side": brain_tumour_lists.hash_side(cw.namespace, patient, cw.frac), "side_source": "hash",
                "brats21_id": None, "brats21_task1_cohort": None}
    return {"side": cw.side(rec["brats21_id"]), "side_source": f"crosswalk-{rec['side_source']}",
            "brats21_id": rec["brats21_id"], "brats21_task1_cohort": rec.get("task1_cohort") or None}


# ---- entry point ---------------------------------------------------------------------------------------------------
def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    params = params_for(ctx)
    root = ctx.raw / a.get("root", ROOT)
    clinical_path = ctx.raw / a.get("clinical", CLINICAL)
    for path in (root, clinical_path):
        assert_not_quarantined(path)
    if not root.is_dir():
        raise AdapterError(f"upenn_gbm: package root {root} not found")
    if not a.get("clinical_sha256") or sha256_file(clinical_path) != a["clinical_sha256"]:
        raise AdapterError(f"upenn_gbm: {clinical_path.name} is missing or differs from adapter_args.clinical_sha256")
    clinical = read_table(clinical_path, [params["label_col"]] if params["mode"] == "label" else [])
    cw, match_rows = _crosswalk(ctx)
    by_upenn = cw.by_upenn()
    found = discover(root, set(a.get("superseded") or []))
    ctx.stats["superseded_files_not_read"] += sum(found["old"].values())
    unknown = sorted((set(found["images"]) | set(found["segm"]) | set(found["auto"])) - set(clinical))
    if unknown:
        raise AdapterError(f"upenn_gbm: scans on disk without a {clinical_path.name} row: {unknown[:5]}")
    if a.get("availability"):
        avail_path = ctx.raw / a["availability"]
        assert_not_quarantined(avail_path)
        avail = read_table(avail_path, ["Corrected Tumor Segmentation", "Automatic Tumor Segmentation"])
        for scan in found["segm"]:
            if avail.get(scan, {}).get("Corrected Tumor Segmentation") != "available":
                raise AdapterError(f"upenn_gbm: {scan} has an images_segm map but is not 'available' in "
                                   f"{avail_path.name}")
        listed = {s for s, r in avail.items() if r["Corrected Tumor Segmentation"] == "available"}
        ctx.stats["corrected_listed_without_file"] += len(listed - set(found["segm"]))
    # eligible scans, decided from the tables and the file names before any volume is read
    eligible = []
    for scan in sorted(clinical):
        if not scan.endswith("_11"):
            ctx.stats["skip:follow_up_scan"] += 1                  # baseline-only entries
            continue
        if params["mode"] == "subregion":
            if scan not in found["segm"]:
                ctx.stats["skip:no_corrected_label_map"] += 1
                continue
            label_path, source, native = found["segm"][scan], "corrected", None
        else:
            value = clinical[scan][params["label_col"]]
            if value in params["skip_values"]:
                ctx.stats[f"skip:label_value:{value}"] += 1
                continue
            if value not in params["natives"]:
                raise AdapterError(f"upenn_gbm: {scan}: {params['label_col']} value {value!r} is neither a native "
                                   f"{params['natives']} nor in skip_values {params['skip_values']}")
            native = value
            if scan in found["segm"]:
                label_path, source = found["segm"][scan], "corrected"
            elif scan in found["auto"]:
                label_path, source = found["auto"][scan], "automated"
            else:
                ctx.stats["skip:no_label_map"] += 1
                continue
        eligible.append((scan, label_path, source, native))
    expected = a.get("expected_scans")
    if expected is not None and len(eligible) != int(expected):
        raise AdapterError(f"upenn_gbm: {len(eligible)} eligible scans, adapter_args.expected_scans is {expected}")
    rel_root = root.relative_to(ctx.raw).as_posix()
    out_dir = str(ctx.raw / "_derived" / "slices" / render_key(params))
    mask_dir = str(ctx.raw / "_derived" / "masks" / ctx.entry["id"])
    drop_cohorts = {str(x) for x in a.get("exclude_brats21_task1_cohorts") or []}
    if drop_cohorts - {"Training", "Validation"}:
        raise AdapterError(f"upenn_gbm: exclude_brats21_task1_cohorts takes 'Training' / 'Validation', got "
                           f"{sorted(drop_cohorts)}")
    jobs = []
    for scan, label_path, source, native in eligible:
        split = ctx.official_split(f"{rel_root}/images_structural/{scan}")
        if not ctx.usable(split):                                 # no official split: every scan is 'train'
            continue
        if scan not in found["images"]:
            raise AdapterError(f"upenn_gbm: {scan} is eligible but its structural folder is missing (fetch_config "
                               "upenn_gbm.aspera.exclude or an incomplete download)")
        side = side_of(scan, cw, match_rows, by_upenn)
        if side["brats21_task1_cohort"] in drop_cohorts:          # e.g. BraTS 2021 validation-cohort scans: unread
            ctx.stats[f"skip:brats21_task1_cohort:{side['brats21_task1_cohort']}"] += 1
            continue
        images = {s: found["images"][scan][s] for s in params["sequences"]}
        for path in [label_path, *images.values()]:
            assert_not_quarantined(path)
        jobs.append({"scan": scan, "patient": SCAN.match(scan).group(1), "mode": params["mode"], "split": split,
                     "side": side, "label_native": native, "slice_source": source, "label": str(label_path),
                     "images": {s: str(f) for s, f in images.items()},
                     "rels": {s: f.relative_to(ctx.raw).as_posix() for s, f in images.items()},
                     "params": params, "out_dir": out_dir, "mask_dir": mask_dir})
    workers = max(1, min(MAX_WORKERS, int(a.get("workers", MAX_WORKERS))))
    for job, (slices, st) in _run(jobs, workers):
        ctx.stats.update(st)
        ctx.stats["scans"] += 1
        ctx.stats[f"scans_side:{job['side']['side']}"] += 1
        ctx.stats[f"scans_side_source:{job['side']['side_source']}"] += 1
        ctx.stats[f"scans_slice_source:{job['slice_source']}"] += 1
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
                rec["split"] = job["side"]["side"]
                rec.update(sequence=seq, window=s["windows"][seq], slice_source=job["slice_source"],
                           side_source=job["side"]["side_source"], brats21_id=job["side"]["brats21_id"],
                           brats21_task1_cohort=job["side"]["brats21_task1_cohort"])
                yield rec
