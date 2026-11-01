"""RHUH-GBM adapter (registry entries rhuh_gbm_tumor_subregion and rhuh_gbm_timepoint; download_group rhuh_gbm).

Layout (verified on disk 2026-10-25). TCIA Faspex public package 684 'RHUH-GBM-nii-v1' (the CC BY 4.0 NIfTI row) was
received by data_engine.download (fetch_config.yaml rhuh_gbm.aspera.receive_dirs "/RHUH-GBM_nii_v1/*"). Under
<raw> = /home/prachh/work/mmbu/raw/rhuh_gbm, adapter_args.root is '_fetch/aspera/RHUH-GBM_nii_v1':
  RHUH-0001/ .. RHUH-0040/      40 patients, no gaps
    0/ 1/ 2/                    one study per time point (authors' README: 0 preoperative, 1 early postoperative,
                                2 follow-up scan at recurrence)
      <patient>_<tp>_{flair,t1,t1ce,t2,adc,segmentations}.nii.gz
                                six files per study, 720 in all. The one exception is RHUH-0035/2/segmentation.nii.gz
                                (singular, no prefix), which is read as that study's label map.
  RHUH-NNNN.aspera_done         the fetcher's per-folder markers (never read)
The package root also holds RHUH-GBM-nii-v1.sums (md5 of the 720 files; 61,787 bytes, from the smoke test). All 720
files matched it (md5sum -c, 2026-10-25), and the files on disk are exactly the files it lists (3,098,204,081 bytes).
The *_adc.nii.gz maps are listed by discover() but never opened (kept on disk only for a hash-only decontamination
pass). Anything else two folders below the root, or a study with two label maps, is an unknown layout: AdapterError.

Volumes. The structural sequences are float32 and z-scored, with the background at one constant value, the volume
minimum (79-90% of the voxels of all 480). The label maps are uint16 with the values {0, 1, 2, 3} only (np.unique over all 120
maps): 1 necrosis, 2 peritumoral signal alteration, 3 enhancing tumor (descriptor section 3.2). The value 4 of the
authors' pipeline README never occurs. Per time point:
  - t0: 1, 2 and 3 in all 40 maps.
  - t1: 2 in all 40 and 3 in 13 (median 383 voxels); 1 in none, so the fresh resection cavity is left unlabelled.
  - t2: 1 in 35 maps (median 1,214 voxels, against 8,357 before surgery); 2 and 3 in all 40.
Grids. Within a study, all files share shape and affine.
  - 118 studies are on the SRI24 grid, 240 x 240 x 155 at 1 mm, with the CaPTk/BraTS header (axis codes LPS).
  - RHUH-0008/2 is on the same grid with an RAS header whose y axis is stored flipped. Its brain mask matches the
    patient's other studies only after the header reorientation (Dice 0.90, against 0.66 in raw array order).
  - RHUH-0028/0 was never resampled to the atlas: 230 x 230 x 138 at 1 mm, oblique (about 26 degrees about x), RAS.
    Its FLAIR, T1ce and T2 are z-scored differently (95% of brain voxels negative); percentile windowing absorbs that.
Every volume is reoriented by its own header (nibabel io_orientation to RAS), so these two studies display like the
others. Left-right was checked from the lesion side: the label-map centroid lies on the same side of the brain centroid
at all three time points in 38 patients. The two exceptions are RHUH-0007/2 (a distant recurrence in the other
hemisphere, seen on the slices) and RHUH-0012/2 (a recurrence 3.5 mm off the midline).

Modes (adapter_args.mode):
  subregion   rhuh_gbm_tumor_subregion: a cleaned per-slice label map with mask_values {voxel value: native}, the
              mask labels and one box per 8-connected component (grounded_mask, grounded_box and detection).
  timepoint   rhuh_gbm_timepoint: one image-level label per study from its time-point folder (label_values
              {"0"|"1"|"2": native}). The folder must equal the time-point field of the file name (FILE). The label
              map only picks slices; these records carry no mask.
Slices. Axial only, because many source series were thick 2D acquisitions. The candidate slices of a study have
>= min_area voxels of the time point's slice values: in subregion mode the mask values minus that time point's
drop_values, in timepoint mode select_values. At most max_slices are kept, evenly spaced with the first and last kept
(the generic nifti_seg rule). Each chosen slice is rendered for every sequence in adapter_args.sequences.
Signal guard. SynthStrip extracted the brain of each sequence separately, so the brain masks of a study's sequences
differ at the edges. A sequence's slice is kept only when >= min_signal_frac (default 0.5, the brats2021 and
msd_task01_braintumour rule) of the slice's label pixels lie inside that sequence's brain (voxel above the volume
minimum); otherwise stats skip:no_signal_under_mask:<sequence>, and a slice that keeps no sequence is dropped
(skip:slice_without_sequences). The label pixels are the cleaned label map in subregion mode and the select_values
pixels in timepoint mode. Measured 2026-10-31 on the chosen slices of both entries: 7 of the 11,260 (slice, sequence)
pairs fail, e.g. RHUH-0015/0 axial 138, whose FLAIR, T1 and T2 hold no brain under the 17 pixels of its cleaned label
map (the T1ce does), and RHUH-0027/0 axial 44 and 47, a T1 reslice whose brain mask misses part of the temporal lobe.
Display. RAS canonical, radiological: anterior up, patient right on the viewer's left. Pixels are square (1 mm here, so
no resampling). One intensity window per volume, over the brain (the voxels above the volume minimum): lo at a
percentile drawn from mri_percentiles.lo, hi from mri_percentiles.hi. A generator seeded by (download group, patient,
time point, sequence) draws it, so both entries render identical slice PNGs. Each PNG is written once per rendering key
(render_key: window percentiles, seed key, RENDER_VERSION) by atomic rename to
<raw>/_derived/slices/<render key>/<patient>/<patient>_<tp>_<seq>_axi<z>.png, and both entries share the files.
Subregion label maps are rewritten atomically on every run under <raw>/_derived/masks/<entry id>/<patient>/.
Cleanup (subregion mode):
  - drop_values {time point: [values]} sets those values to background on that time point and freezes them.
  - Then each 8-connected component of a kept value smaller than speck_area px, and each 4-connected background
    component smaller than speck_area px that touches neither the border nor a frozen pixel (a pinhole), takes the most
    common value of its one-pixel ring (background when the ring is mostly background).
  So every listed label is visible and boxed, and a dropped region stays unlabelled instead of being filled by the
  label around it. A slice left without labels is skipped (skip:empty_slice). Boxes are the 8-connected components of
  each label (>= box_min_area px); detection_ok is False when a component is smaller. count is None.
Review decisions (2026-10-25; registry adapter_args timepoint_checks and previously_treated):
  - Necrosis on postoperative studies (rhuh_gbm_tumor_subregion drop_values {"2": [1]}). Value 1 never occurs at t1.
    At t2 it lies inside the enhancing recurrent lesion, but it often covers the former resection cavity. In 9 of the
    35 t2 maps with value 1, >= 30% of its voxels fall in a crude early-postoperative cavity mask (unlabelled,
    T1ce-dark, T2-bright, within 15 mm of the t1 label map). In RHUH-0028/2 and RHUH-0037/2 it marks fluid-like cystic
    spaces at the cavity site. So value 1 is dropped on t2 only, and necrosis comes from the preoperative studies.
  - Previously treated patients (rhuh_gbm_timepoint exclude_patients). The preoperative study of RHUH-0024 already
    shows a CSF-like resection cavity (FLAIR-suppressed, T2-bright, T1-dark, reaching the lateral temporal cortex)
    with a nodular enhancing recurrence at its margin. The TCIA page says two patients had previous surgery; the other
    one could not be identified from the images.
Splits and groups. There is no official split (registry split.official none), so every study is train/val. The group
is the patient, never the study or time point: group_from must give the patient (AdapterError otherwise). The holdout
is core's group hash keyed by the download group, or by holdout_namespace when set, so both entries hold out the same
patients. Patients in exclude_patients and studies in exclude_studies ("RHUH-NNNN/<tp>") are skipped before any of
their files is read. A process pool renders the studies (adapter_args.workers, capped at 6: the node is shared), and
records are yielded in study order.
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
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image
from scipy import ndimage

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.masks import EIGHT, components
from data_engine.guard import assert_not_quarantined

MAX_WORKERS = 6                                  # shared node: at most 6 worker processes per adapter run
MODES = ("subregion", "timepoint")
SEQUENCES = ("flair", "t1", "t1ce", "t2")
TIMEPOINTS = ("0", "1", "2")                     # study folders: preoperative, early postoperative, follow-up
# <patient>/<time point>/<patient>_<time point>_<kind>.nii.gz, plus the one singular label-map name of the package
FILE = re.compile(r"^(RHUH-\d{4})/([012])/(?:\1_\2_(flair|t1|t1ce|t2|adc|segmentations)|(segmentation))\.nii\.gz$")
PATIENT = re.compile(r"^RHUH-\d{4}$")
STUDY = re.compile(r"^RHUH-\d{4}/[012]$")
FOUR = ndimage.generate_binary_structure(2, 1)
RENDER_VERSION = 1                               # bump when the slice rendering changes (new slice directory)


# ---- layout --------------------------------------------------------------------------------------------------------
def parse_file(rel: str) -> tuple[str, str, str] | None:
    """(patient, time point, kind) of a package file from its path below the root, kind in flair | t1 | t1ce | t2 |
    adc | label; None for anything else (including folder and file names that disagree)."""
    m = FILE.match(rel)
    if not m:
        return None
    return m.group(1), m.group(2), (m.group(3) or "label").replace("segmentations", "label")


def discover(root: Path) -> dict[tuple[str, str], dict[str, Path]]:
    """{(patient, time point): {kind: path}} for every file two folders below root. Any other entry at that depth, or
    a study with two label maps, means an unknown layout: AdapterError (stop and review). The fetcher's
    <patient>.aspera_done markers beside the patient folders are not at that depth. Only names are read here."""
    studies: dict[tuple[str, str], dict[str, Path]] = {}
    for path in sorted(root.glob("*/*/*")):
        rel = path.relative_to(root).as_posix()
        got = parse_file(rel) if path.is_file() else None
        if got is None:
            raise AdapterError(f"rhuh_gbm: unexpected entry {rel!r} below {root} (not the package layout; review)")
        patient, tp, kind = got
        study = studies.setdefault((patient, tp), {})
        if kind in study:
            raise AdapterError(f"rhuh_gbm: two {kind} files in study {patient}/{tp}")
        study[kind] = path
    return studies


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
    """One intensity window per volume over the brain: the voxels above the volume minimum (the z-scored volumes keep
    the background at one constant value, their minimum). lo at a percentile drawn from lo_pct, hi from hi_pct."""
    flat = np.asarray(data, np.float32).ravel()
    nz = flat[flat > flat.min()] if (flat > flat.min()).any() else flat
    lo = float(np.percentile(nz, rng.uniform(*lo_pct)))
    hi = float(np.percentile(nz, rng.uniform(*hi_pct)))
    return lo, (hi if hi > lo else lo + 1.0)


def to_uint8(img2d: np.ndarray, lo: float, hi: float) -> np.ndarray:
    x = np.asarray(img2d, np.float32)
    return (np.clip((x - lo) / (hi - lo), 0, 1) * 255).round().astype(np.uint8)


# ---- slices, cleanup and boxes -------------------------------------------------------------------------------------
def pick_slices(area: np.ndarray, min_area: int, k: int) -> list[int]:
    """Slices with >= min_area labelled voxels; more than k are thinned to k evenly spaced ones, first and last kept
    (the generic nifti_seg rule)."""
    idx = [int(i) for i in np.flatnonzero(np.asarray(area) >= min_area)]
    if len(idx) > k:
        idx = [idx[round(j * (len(idx) - 1) / (k - 1))] for j in range(k)] if k > 1 else [idx[len(idx) // 2]]
    return idx


def signal_frac(brain: np.ndarray, region: np.ndarray) -> float:
    """Fraction of the label pixels (`region`) that lie inside one sequence's brain on the slice (`brain`); 0 when the
    slice has no label pixels."""
    return float(brain[region].mean()) if region.any() else 0.0


def absorb_specks(lm: np.ndarray, values: list[int], speck_area: int, passes: int = 4,
                  frozen: np.ndarray | None = None) -> tuple[np.ndarray, int]:
    """Each 8-connected component of a value in `values` smaller than speck_area px, and each 4-connected background
    component smaller than speck_area px that touches neither the border nor a `frozen` pixel (a pinhole), takes the
    most common value of its one-pixel ring (background when the ring is mostly background). Frozen pixels are
    background pixels that must stay background (a value dropped at this time point). Repeats while something changes
    (<= passes). Returns (label map, components absorbed); the input is not modified."""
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
                if v == 0 and frozen is not None and frozen[win][sp].any():
                    continue                                    # a dropped region is not a hole to fill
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


# ---- per-study worker ----------------------------------------------------------------------------------------------
def _write_png(arr: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.{os.getpid()}.tmp.png")
    Image.fromarray(arr).save(tmp)
    os.replace(tmp, path)


def _process_study(job: dict) -> tuple[list[dict], dict]:
    """Choose the axial slices of one study from its label map and render them for every sequence (runs in a worker
    process). Subregion mode also drops, cleans, boxes and writes the slice label maps."""
    import nibabel as nib
    p, stats, tp = job["params"], Counter(), job["timepoint"]
    seg = nib.load(job["label"])
    if len(seg.shape) != 3:
        stats["skip:label_not_3d"] += 1
        return [], dict(stats)
    lab, why = label_volume(np.asanyarray(seg.dataobj), p["allowed_values"])
    if lab is None:
        stats[f"skip:{why}"] += 1
        return [], dict(stats)
    ornt = nib.orientations.io_orientation(seg.affine)
    lab = np.ascontiguousarray(nib.orientations.apply_orientation(lab, ornt))
    zooms = canonical_zooms(seg.header.get_zooms()[:3], ornt)
    select = p["select"][tp]
    chosen = pick_slices(np.isin(lab, select).sum(axis=(0, 1)), p["min_area"], p["max_slices"])
    if not chosen:
        stats["skip:no_slice_reaches_min_area"] += 1
        return [], dict(stats)
    row_sp, col_sp = zooms[1], zooms[0]                             # display rows run along y, columns along x
    shape = square_shape((lab.shape[1], lab.shape[0]), row_sp, col_sp)
    slices = {z: {"z": z, "images": {}, "windows": {}} for z in chosen}
    if job["mode"] == "timepoint":
        for z in chosen:                                            # the label pixels the signal guard checks
            full = resize(np.ascontiguousarray(display(lab[:, :, z])).astype(np.int32), shape, nearest=True)
            slices[z]["region"] = np.isin(full, select)
    if job["mode"] == "subregion":
        drop = p["drop_values"].get(tp, [])
        for z in chosen:
            full = resize(np.ascontiguousarray(display(lab[:, :, z])).astype(np.int32), shape, nearest=True)
            frozen = np.isin(full, drop)
            for v in sorted({int(x) for x in np.unique(full[frozen])}):
                stats[f"dropped_value_slices:{v}:t{tp}"] += 1
                stats[f"dropped_value_px:{v}:t{tp}"] += int((full == v).sum())
            lm = np.where(np.isin(full, select), full, 0)
            before = {int(x) for x in np.unique(lm)} - {0}
            lm, n = absorb_specks(lm, select, p["speck_area"], frozen=frozen if frozen.any() else None)
            stats["specks_absorbed"] += n
            fields = mask_fields(lm, p["names"], p["box_min_area"])
            for v in sorted(before - {int(k) for k in fields["mask_values"]}):
                stats[f"label_dropped_as_speck:{p['names'][v]}"] += 1
            if not fields["detection_ok"]:
                stats["slices_with_unboxed_component"] += 1
            if not fields["mask_labels"]:
                stats["skip:empty_slice"] += 1
                del slices[z]
                continue
            mpath = Path(job["mask_dir"]) / job["patient"] / f"{job['patient']}_{tp}_axi{z:04d}.png"
            _write_png(np.ascontiguousarray(lm).astype(np.uint8), mpath)
            slices[z].update(fields, mask=str(mpath), region=lm > 0)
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
        floor = float(data.min())                                   # background: one constant at the volume minimum
        rng = random.Random(f"{p['seed_key']}::{job['patient']}::{tp}::{seq}")
        lo, hi = volume_window(data, rng, p["lo_pct"], p["hi_pct"])
        for z, s in slices.items():
            brain = resize(np.ascontiguousarray(display(data[:, :, z]) > floor).astype(np.int32), shape, nearest=True) > 0
            if signal_frac(brain, s["region"]) < p["min_signal_frac"]:
                stats[f"skip:no_signal_under_mask:{seq}"] += 1      # the label lies outside this sequence's brain
                continue
            ipath = Path(job["out_dir"]) / job["patient"] / f"{job['patient']}_{tp}_{seq}_axi{z:04d}.png"
            if not ipath.exists():                                  # written once per rendering key
                img8 = resize(to_uint8(np.ascontiguousarray(display(data[:, :, z])), lo, hi), shape, nearest=False)
                _write_png(np.ascontiguousarray(img8), ipath)
            s["images"][seq] = str(ipath)
            s["windows"][seq] = [round(lo, 4), round(hi, 4)]
    out = []
    for z in sorted(slices):
        s = slices[z]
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
    """(job, _process_study(job)) in job order; at most 2 x workers studies in flight, the rest cancelled on early exit."""
    if workers <= 1:
        for job in jobs:
            yield job, _process_study(job)
        return
    ex = ProcessPoolExecutor(max_workers=workers, mp_context=mp_context())
    try:
        it = iter(jobs)
        pending = deque((job, ex.submit(_process_study, job)) for job in itertools.islice(it, 2 * workers))
        while pending:
            job, fut = pending.popleft()
            res = fut.result()
            nxt = next(it, None)
            if nxt is not None:
                pending.append((nxt, ex.submit(_process_study, nxt)))
            yield job, res
    finally:
        ex.shutdown(wait=True, cancel_futures=True)


# ---- entry point ---------------------------------------------------------------------------------------------------
def _holdout(ctx: Context, group: str) -> str:
    ns = ctx.args.get("holdout_namespace")
    return Context({"id": ns}, ctx.raw, ctx.work, ctx.args).assign(group) if ns else ctx.assign(group)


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
        raise AdapterError(f"rhuh_gbm: adapter_args.mode must be one of {MODES}, got {mode!r}")
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    seqs = list(a.get("sequences") or SEQUENCES)
    if not seqs or set(seqs) - set(SEQUENCES) or len(set(seqs)) != len(seqs):
        raise AdapterError(f"rhuh_gbm: sequences must be distinct members of {SEQUENCES}, got {seqs}")
    p = {"mode": mode, "sequences": seqs, "min_area": int(a.get("min_area", 30)),
         "max_slices": int(a.get("max_slices", 12)), "box_min_area": int(a.get("box_min_area", 16)),
         "affine_atol": float(a.get("affine_atol", 1e-3)),
         "seed_key": (ctx.entry.get("source") or {}).get("download_group") or ctx.entry["id"]}
    if p["min_area"] < 1 or p["max_slices"] < 1:
        raise AdapterError("rhuh_gbm: min_area and max_slices must be >= 1")
    p["speck_area"] = int(a.get("speck_area", p["box_min_area"]))
    if p["speck_area"] < p["box_min_area"]:
        raise AdapterError("rhuh_gbm: speck_area must be >= box_min_area, so that every component left is boxed")
    p["min_signal_frac"] = float(a.get("min_signal_frac", 0.5))
    if not 0.0 <= p["min_signal_frac"] <= 1.0:
        raise AdapterError(f"rhuh_gbm: min_signal_frac must lie in [0, 1], got {p['min_signal_frac']}")
    pct = a.get("mri_percentiles") or {"lo": [0.0, 1.0], "hi": [99.0, 99.9]}
    p["lo_pct"], p["hi_pct"] = [float(x) for x in pct["lo"]], [float(x) for x in pct["hi"]]
    if mode == "subregion":
        names = ctx.mask_value_map()
        if set(names.values()) != natives or len(names) != len(natives):
            raise AdapterError(f"rhuh_gbm: mask_values must map one voxel value to each native {sorted(natives)}, "
                               f"got {names}")
        if a.get("select_values"):
            raise AdapterError("rhuh_gbm: subregion mode picks slices by its mask values; drop select_values")
        drop = {str(k): sorted(int(v) for v in vs) for k, vs in (a.get("drop_values") or {}).items()}
        if set(drop) - set(TIMEPOINTS) or any(set(vs) - set(names) for vs in drop.values()):
            raise AdapterError(f"rhuh_gbm: drop_values must map time points {TIMEPOINTS} to mask values, got {drop}")
        p["names"], p["drop_values"], p["allowed_values"] = names, drop, sorted(names)
        p["select"] = {tp: sorted(set(names) - set(drop.get(tp, []))) for tp in TIMEPOINTS}
        if not all(p["select"].values()):
            raise AdapterError("rhuh_gbm: drop_values may not drop every mask value of a time point")
    else:
        if a.get("mask_values") or a.get("drop_values"):
            raise AdapterError("rhuh_gbm: timepoint mode records carry no mask; drop mask_values / drop_values")
        sel = sorted({int(v) for v in a.get("select_values") or []})
        if not sel or min(sel) < 1:
            raise AdapterError("rhuh_gbm: timepoint mode needs select_values (label-map values >= 1 that pick slices)")
        tps = {str(k): v for k, v in (a.get("label_values") or {}).items()}
        if set(tps) != set(TIMEPOINTS) or set(tps.values()) != natives or len(set(tps.values())) != len(tps):
            raise AdapterError(f"rhuh_gbm: label_values must map {TIMEPOINTS} one-to-one to the natives "
                               f"{sorted(natives)}, got {tps}")
        p["timepoint_labels"], p["allowed_values"] = tps, sel
        p["select"] = {tp: sel for tp in TIMEPOINTS}
    return p


def _exclusions(a: dict) -> tuple[set[str], set[str]]:
    patients = {str(x) for x in a.get("exclude_patients") or []}
    studies = {str(x) for x in a.get("exclude_studies") or []}
    bad = sorted(x for x in patients if not PATIENT.match(x)) + sorted(x for x in studies if not STUDY.match(x))
    if bad:
        raise AdapterError(f"rhuh_gbm: exclude_patients are RHUH-NNNN and exclude_studies RHUH-NNNN/<0|1|2>, got {bad}")
    return patients, studies


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    params = params_for(ctx)
    excluded_patients, excluded_studies = _exclusions(a)
    root = ctx.raw / a.get("root", "_fetch/aspera/RHUH-GBM_nii_v1")
    assert_not_quarantined(root)
    if not root.is_dir():
        raise AdapterError(f"rhuh_gbm: package root {root} not found")
    timepoint_names = {str(k): v for k, v in (a.get("timepoints") or params.get("timepoint_labels") or {}).items()}
    studies = discover(root)
    for x in sorted(excluded_patients - {pt for pt, _ in studies}):
        ctx.stats[f"exclude_patient_not_found:{x}"] += 1
    jobs = []
    for (patient, tp), files in sorted(studies.items()):
        rel_study = f"{root.relative_to(ctx.raw).as_posix()}/{patient}/{tp}"
        split = ctx.official_split(rel_study)
        if not ctx.usable(split):                              # no official split: every study is 'train'
            continue
        if patient in excluded_patients:                       # skipped before any of its files is read
            ctx.stats["skip:excluded_patient_studies"] += 1
            continue
        if f"{patient}/{tp}" in excluded_studies:
            ctx.stats["skip:excluded_study"] += 1
            continue
        group = ctx.group(f"{rel_study}/{patient}_{tp}_t1ce.nii.gz")
        if group != patient:
            raise AdapterError(f"rhuh_gbm: group_from gave {group!r} for {rel_study!r}; the group must be the patient")
        if "label" not in files:
            ctx.stats["skip:no_label_volume"] += 1
            continue
        images = {s: files[s] for s in params["sequences"] if s in files}
        for path in [files["label"], *images.values()]:
            assert_not_quarantined(path)
        jobs.append({"patient": patient, "timepoint": tp, "mode": params["mode"], "split": split,
                     "label": str(files["label"]), "images": {s: str(f) for s, f in images.items()},
                     "rels": {s: f.relative_to(ctx.raw).as_posix() for s, f in images.items()},
                     "params": params, "out_dir": str(ctx.raw / "_derived" / "slices" / render_key(params)),
                     "mask_dir": str(ctx.raw / "_derived" / "masks" / ctx.entry["id"])})
    workers = max(1, min(MAX_WORKERS, int(a.get("workers", MAX_WORKERS))))
    for job, (slices, st) in _run(jobs, workers):
        ctx.stats.update(st)
        ctx.stats[f"studies:t{job['timepoint']}"] += 1
        if not slices:
            ctx.stats["studies_without_records"] += 1
            continue
        side = _holdout(ctx, job["patient"])
        tp = job["timepoint"]
        for s in slices:
            for seq in params["sequences"]:
                if seq not in s["images"]:
                    continue
                if params["mode"] == "subregion":
                    fields = {k: s[k] for k in ("mask", "mask_values", "mask_labels", "labels", "boxes", "box_labels",
                                                "detection_ok")}
                else:
                    fields = {"labels": [params["timepoint_labels"][tp]]}
                rec = ctx.record(Path(s["images"][seq]), f"{job['rels'][seq]}#axial{s['z']}", job["split"],
                                 group_override=job["patient"], count=None, size=s["size"], **fields)
                rec["split"] = side
                rec.update(sequence=seq, timepoint=timepoint_names.get(tp, tp), slice_index=s["z"],
                           window=s["windows"][seq])
                yield rec
