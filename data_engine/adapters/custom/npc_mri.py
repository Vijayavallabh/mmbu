"""Primary nasopharyngeal carcinoma MRI adapter (registry entry npc_mri_gtv; download_group npc_mri).

Read in place: <raw>/<adapter_args.archive> = _downloads/primary_data.zip, the Zenodo file checked against the record's md5
(download_log). Unpacked it would be 24.8 GB (12.5 GB of uncompressed DICOM slices, 12.3 GB of uncompressed uint16 NIfTI
masks), more than the raw staging budget holds, so data_engine.download writes none of it (fetch_config npc_mri.extract)
and each worker reads one patient's members into memory. images.zip (the authors' 256 x 256 TIFF copies) and
inner_reliability.zip (the second rater's masks of 30 patients) are never opened.
Listing (check_listing, from the member NAMES before any member is opened; verified 2026-11-30): data/README.md,
data/info_diagnoses.csv and data/morphological_parameters.csv (clinical and shape tables, not read);
data/MRI-Segments/<NNN>/{T1WI,T2WI,CE-T1WI}/IMG-<series>-<instance>.dcm, one file per slice, for the 277 patients
001-277 (adapter_args.patients); data/MRI-Segments/<NNN>/ROI-{T1,T2,CE-T1}.nii, one mask per series (uint16 {0, 1}: the
radiologist's tumour outline on that series); macOS metadata (__MACOSX/, .DS_Store) and directory entries, never
opened. Any other member, or a member name with a split word (test, val, ...), raises before anything is read.
Geometry: a mask is stored on its series' grid as ITK writes a DICOM series: shape (columns, rows, slices), voxel
(i, j, k) = pixel (row j, column i) of the k-th slice in ascending order along the slice normal, affine = the series
geometry in RAS (DICOM LPS with x and y negated). The adapter rebuilds that affine from the DICOM headers
(ImagePositionPatient of the first slice, ImageOrientationPatient, PixelSpacing, the mean step along the normal) and
skips a mask whose shape differs (skip:mask_shape) or whose affine differs by more than affine_atol (skip:mask_geometry).
A series must be one SeriesInstanceUID of MR MONOCHROME2 slices with one orientation, spacing and size and distinct
positions (else skip:<reason>) with even slice steps (max_step_spread_mm, else skip:uneven_slices); a series that is not
axial is skipped (nsclc_radiomics.display_flips). Scan of all 831 series (2026-11-30): every series is axial, single,
uncompressed (implicit VR little endian) and has its mask; three are skipped: 159 T1WI (one slice missing: steps 5.5 and
11 mm), 188 T1WI (mask of 31 slices on a 38-slice series, 42 mm off) and 259 T2WI (mask of 18 slices on a 32-slice
series, 84 mm off).
Display: radiological convention from ImageOrientationPatient (display_flips: anterior up, patient right on the viewer's
left), square pixels as acquired. One intensity window per series from percentiles of the voxels above its minimum
(lo drawn from mri_percentiles.lo, hi from mri_percentiles.hi; generator seeded by download group, patient and
sequence). Slices are enlarged by an integer factor (image bicubic, labels by pixel repetition) until the longer side
reaches display_min_side (the 256 x 256 series are doubled).
Labels: mask value 1 = the registry native (the primary tumour). 3D: 26-connected components under instance_min_mm3,
except the largest, take the most common value of their ring (hntsmrg2024.absorb_small_3d). Slices: per series, the
candidates show >= class_min_mm2 of tumour; slices_per_series picks sit at the centres of equal parts of the candidates
(hntsmrg2024.even_picks); msv_ok marks the series' largest cross-section. 2D: label pieces and enclosed holes under
speck_mm2 take the most common value of their ring (hntsmrg2024.absorb_specks). Boxes: one per tumour instance (a 3D
component), around its largest 2D piece when that piece holds >= 1 - max_outside_frac of the instance's pixels on the
slice and covers >= box_min_mm2; otherwise the slice keeps no box (mask only), so a box never counts the tumour twice
(compliance section 7).
Splits: no official split; every listed patient is official 'train', any other folder 'unknown' and never opened. Group =
patient (the folder), so the three series of a patient share one side of core's group-hash holdout (download_group
npc_mri). Records carry sequence and context_override (adapter_args.sequence_contexts). Slice PNGs and label maps are
written atomically to <raw>/_derived/slices/<NNN>/. Patients run in a process pool (adapter_args.workers, at most 6).
"""
from __future__ import annotations

import io
import math
import random
import re
import zipfile
from collections import Counter
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image
from scipy import ndimage

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.custom.hntsmrg2024 import (absorb_small_3d, absorb_specks, even_picks, instance_boxes,
                                                     to_uint8, upscale_factor, volume_window)
from data_engine.adapters.custom.nsclc_radiomics import display_flips, flip, slice_normal
from data_engine.adapters.custom.organ_slices import _write_png, run_jobs
from data_engine.guard import assert_not_quarantined

PATIENT = re.compile(r"^\d{3}$")
SEQUENCES = {"T1WI": "ROI-T1.nii", "T2WI": "ROI-T2.nii", "CE-T1WI": "ROI-CE-T1.nii"}
MASK_SEQ = {v: k for k, v in SEQUENCES.items()}
DCM_MEMBER = re.compile(r"^data/MRI-Segments/(?P<p>\d{3})/(?P<s>T1WI|T2WI|CE-T1WI)/(?P<f>[^/]+\.dcm)$")
ROI_MEMBER = re.compile(r"^data/MRI-Segments/(?P<p>\d{3})/(?P<f>ROI-(?:T1|T2|CE-T1)\.nii)$")
TABLES = {"data/README.md", "data/info_diagnoses.csv", "data/morphological_parameters.csv"}
SPLIT_WORD = re.compile(r"(?i)(^|[^a-z])(test|testing|val|valid|validation|eval|holdout)([^a-z]|$)")
MAX_WORKERS = 6
CUBE = np.ones((3, 3, 3), bool)


def _ignored(name: str) -> bool:
    """Directory entries and macOS metadata: never opened."""
    return name.endswith("/") or name.startswith("__MACOSX/") or name.rsplit("/", 1)[-1] in (".DS_Store", "Thumbs.db")


def check_listing(names: list[str]) -> dict[str, dict]:
    """Member names -> {patient: {"dcm": {sequence: [member, ...]}, "roi": {sequence: member}}}. Raises on a member name
    with a split word or on any member outside the layout above (decided from the names only, nothing is opened)."""
    out: dict[str, dict] = {}
    for n in names:
        if _ignored(n):
            continue
        if SPLIT_WORD.search(n):
            raise AdapterError(f"npc_mri: member {n!r} names a split; the release is expected to hold none")
        m = DCM_MEMBER.match(n)
        if m:
            out.setdefault(m["p"], {"dcm": {}, "roi": {}})["dcm"].setdefault(m["s"], []).append(n)
            continue
        m = ROI_MEMBER.match(n)
        if m:
            out.setdefault(m["p"], {"dcm": {}, "roi": {}})["roi"][MASK_SEQ[m["f"]]] = n
            continue
        if n not in TABLES:
            raise AdapterError(f"npc_mri: unexpected member {n!r} in the archive")
    for v in out.values():
        for seq in v["dcm"]:
            v["dcm"][seq].sort()
    return out


def read_series(z: zipfile.ZipFile, members: list[str]) -> dict:
    """One DICOM series (its slice members) -> {"vol" (slices, rows, cols) float32 in ascending order along the normal,
    "iop", "row_sp", "col_sp", "ipp0", "step", "steps", "uid"} or {"error": reason}."""
    import pydicom
    if not members:
        return {"error": "no_slices"}
    slices, geo = [], None
    for n in members:
        ds = pydicom.dcmread(io.BytesIO(z.read(n)))
        if str(ds.get("Modality", "")) != "MR":
            return {"error": "non_mr_file"}
        ipp, iop, ps = ds.get("ImagePositionPatient"), ds.get("ImageOrientationPatient"), ds.get("PixelSpacing")
        if not (ipp and iop and ps and len(ipp) == 3 and len(iop) == 6 and len(ps) == 2):
            return {"error": "slice_without_geometry"}
        if int(ds.get("SamplesPerPixel", 1) or 1) != 1 or str(ds.get("PhotometricInterpretation", "")) != "MONOCHROME2":
            return {"error": "not_monochrome2"}
        g = (tuple(round(float(x), 4) for x in iop), round(float(ps[0]), 5), round(float(ps[1]), 5), int(ds.Rows),
             int(ds.Columns), str(ds.get("SeriesInstanceUID", "")))
        if geo is None:
            geo = g
        elif g != geo:
            return {"error": "mixed_geometry"}
        arr = ds.pixel_array.astype(np.float32) * float(ds.get("RescaleSlope", 1) or 1) + \
            float(ds.get("RescaleIntercept", 0) or 0)
        slices.append(([float(x) for x in ipp], arr))
    iop = [float(x) for x in geo[0]]
    normal = slice_normal(iop)
    slices.sort(key=lambda s: float(np.dot(s[0], normal)))
    pos = np.array([float(np.dot(s[0], normal)) for s in slices])
    steps = np.diff(pos)
    if len(pos) > 1 and float(steps.min()) < 1e-3:
        return {"error": "duplicate_slice_position"}
    return {"vol": np.stack([s[1] for s in slices]), "iop": iop, "row_sp": float(geo[1]), "col_sp": float(geo[2]),
            "ipp0": slices[0][0], "step": float(steps.mean()) if len(steps) else 0.0,
            "steps": [round(float(steps.min()), 3), round(float(steps.max()), 3)] if len(steps) else [0.0, 0.0],
            "uid": geo[5]}


def series_affine(s: dict) -> np.ndarray:
    """RAS affine of the series as ITK writes it: columns = row cosine x column spacing, column cosine x row spacing,
    normal x mean step; origin = the first slice (all in LPS, then x and y negated)."""
    r, c = np.array(s["iop"][:3]), np.array(s["iop"][3:6])
    n = slice_normal(s["iop"])
    lps = np.eye(4)
    lps[:3, 0], lps[:3, 1], lps[:3, 2], lps[:3, 3] = r * s["col_sp"], c * s["row_sp"], n * s["step"], s["ipp0"]
    return np.diag([-1.0, -1.0, 1.0, 1.0]) @ lps


def read_mask(z: zipfile.ZipFile, member: str, s: dict, atol: float) -> tuple[np.ndarray | None, str]:
    """Mask on the series grid as (slices, rows, cols) uint8 {0, 1}, or (None, reason)."""
    import nibabel as nib
    img = nib.Nifti1Image.from_bytes(z.read(member))
    n_sl, rows, cols = s["vol"].shape
    if tuple(img.shape) != (cols, rows, n_sl):
        return None, "mask_shape"
    if not np.allclose(img.affine, series_affine(s), atol=atol):
        return None, "mask_geometry"
    a = np.asanyarray(img.dataobj)
    vals = set(np.unique(a).tolist())
    if not vals <= {0, 1}:
        raise AdapterError(f"npc_mri: {member}: mask values {sorted(vals)} (expected 0 / 1)")
    if 1 not in vals:
        return None, "mask_empty"
    return np.ascontiguousarray(np.transpose(a, (2, 1, 0))).astype(np.uint8), "ok"


def process_patient(job: dict) -> tuple[list[dict], dict]:
    """Worker: one patient -> [record fields with image / mask paths], stats."""
    p = job["params"]
    stats: Counter = Counter()
    out = []
    out_dir = Path(job["out_dir"]) / job["patient"]
    with zipfile.ZipFile(job["archive"]) as z:
        for seq in SEQUENCES:
            dcm, roi = job["dcm"].get(seq) or [], job["roi"].get(seq)
            if not dcm or not roi:
                stats[f"skip:missing_{'series' if not dcm else 'mask'}:{seq}"] += 1
                continue
            s = read_series(z, dcm)
            if "error" in s:
                stats[f"skip:{s['error']}:{seq}"] += 1
                continue
            flips = display_flips(s["iop"])
            if flips is None:
                stats[f"skip:non_axial:{seq}"] += 1
                continue
            if s["steps"][1] - s["steps"][0] > float(p["max_step_spread_mm"]):
                stats[f"skip:uneven_slices:{seq}"] += 1
                continue
            mask, why = read_mask(z, roi, s, float(p["affine_atol"]))
            if mask is None:
                stats[f"skip:{why}:{seq}"] += 1
                continue
            out += slice_series(job, seq, s, mask, flips, out_dir, stats)
    return out, dict(stats)


def slice_series(job: dict, seq: str, s: dict, mask: np.ndarray, flips, out_dir: Path, stats: Counter) -> list[dict]:
    p = job["params"]
    px_mm2 = s["row_sp"] * s["col_sp"]
    vox_mm3 = px_mm2 * s["step"]
    mask, absorbed = absorb_small_3d(mask, {1: max(1, math.ceil(float(p["instance_min_mm3"]) / vox_mm3))})
    stats["components_absorbed_3d"] += int(absorbed.get(1, 0))
    inst, _ = ndimage.label(mask == 1, structure=CUBE)
    area = (mask == 1).reshape(mask.shape[0], -1).sum(axis=1)
    need = max(1, math.ceil(float(p["class_min_mm2"]) / px_mm2))
    cands = [int(z) for z in np.flatnonzero(area >= need)]
    if not cands:
        stats[f"skip:no_slice_over_min_area:{seq}"] += 1
        return []
    picks = even_picks(cands, int(p["slices_per_series"]))
    largest = max(cands, key=lambda z: (int(area[z]), -z))
    lo, hi = volume_window(np.transpose(s["vol"], (1, 2, 0)), random.Random(f"{job['seed']}::{seq}"),
                           p["mri_percentiles"]["lo"], p["mri_percentiles"]["hi"], int(p["window_stride"]))
    k = upscale_factor(s["vol"].shape[1], s["vol"].shape[2], int(p["display_min_side"]), int(p["display_max_side"]))
    speck_px = max(1, math.ceil(float(p["speck_mm2"]) / px_mm2)) * k * k
    box_min_px = float(p["box_min_mm2"]) / px_mm2 * k * k
    out = []
    for z in picks:
        img = flip(to_uint8(s["vol"][z], lo, hi), *flips)
        lab = flip(mask[z].astype(np.int32), *flips)
        ins = flip(inst[z].astype(np.int32), *flips)
        if k > 1:
            h, w = img.shape
            img = np.asarray(Image.fromarray(img).resize((w * k, h * k), Image.BICUBIC))
            lab = np.repeat(np.repeat(lab, k, axis=0), k, axis=1)
            ins = np.repeat(np.repeat(ins, k, axis=0), k, axis=1)
        lab, n_abs = absorb_specks(np.ascontiguousarray(lab), [1], speck_px)
        stats["specks_absorbed_2d"] += n_abs
        if not (lab == 1).any():
            stats["skip:empty_slice"] += 1
            continue
        boxes, why = instance_boxes(lab, 1, ins, box_min_px, float(p["max_outside_frac"]))
        if boxes is None:
            stats[f"mask_only:{why}"] += 1
            boxes = []
        stem = f"{job['patient']}_{seq}_{z:03d}"
        ipath, mpath = out_dir / f"{stem}.png", out_dir / f"{stem}_mask.png"
        _write_png(np.ascontiguousarray(img), ipath)
        _write_png(np.ascontiguousarray(lab).astype(np.uint8), mpath)
        out.append({"image": str(ipath), "mask": str(mpath), "sequence": seq, "z": int(z),
                    "mask_values": {"1": p["native"]}, "mask_labels": [p["native"]], "labels": [p["native"]],
                    "boxes": boxes, "box_labels": [p["native"]] * len(boxes), "count": None,
                    "size": [int(lab.shape[1]), int(lab.shape[0])],
                    "detection_ok": bool(boxes), "msv_ok": z == largest, "body_part": p["body_part"],
                    "context_override": p["sequence_contexts"].get(seq), "mri_window": [round(lo, 3), round(hi, 3)],
                    "pixel_mm": round(min(s["row_sp"], s["col_sp"]) / k, 5), "slice_mm": round(s["step"], 3),
                    "enlarge": int(k)})
        stats[f"slices:{seq}"] += 1
        stats["boxes"] += len(boxes)
    stats[f"series_used:{seq}"] += 1
    return out


def params(ctx: Context) -> dict:
    a = ctx.args
    natives = [lab["native"] for lab in ctx.entry["labels"]]
    if len(natives) != 1:
        raise AdapterError("npc_mri: the entry must have exactly one label (the tumour)")
    pct = a.get("mri_percentiles") or {"lo": [0.0, 1.0], "hi": [99.0, 99.9]}
    ctxs = dict(a.get("sequence_contexts") or {})
    if set(ctxs) - set(SEQUENCES):
        raise AdapterError(f"npc_mri: sequence_contexts names unknown sequences {sorted(set(ctxs) - set(SEQUENCES))}")
    return {"native": natives[0], "slices_per_series": int(a.get("slices_per_series", 4)),
            "class_min_mm2": float(a.get("class_min_mm2", 50)), "instance_min_mm3": float(a.get("instance_min_mm3", 20)),
            "speck_mm2": float(a.get("speck_mm2", 4)), "box_min_mm2": float(a.get("box_min_mm2", 16)),
            "max_outside_frac": float(a.get("max_outside_frac", 0.1)),
            "mri_percentiles": {"lo": [float(x) for x in pct["lo"]], "hi": [float(x) for x in pct["hi"]]},
            "window_stride": int(a.get("window_stride", 4)), "display_min_side": int(a.get("display_min_side", 512)),
            "display_max_side": int(a.get("display_max_side", 1024)), "affine_atol": float(a.get("affine_atol", 0.05)),
            "max_step_spread_mm": float(a.get("max_step_spread_mm", 0.5)), "sequence_contexts": ctxs,
            "body_part": ctx.entry["metadata"].get("body_part")}


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    archive = ctx.raw / a.get("archive", "_downloads/primary_data.zip")
    assert_not_quarantined(archive)
    if not archive.is_file():
        raise AdapterError(f"npc_mri: {archive} not found")
    p = params(ctx)
    listed = [str(x) for x in a.get("patients") or []]
    if len(listed) != int(a.get("expected_patients", 277)) or not all(PATIENT.match(x) for x in listed):
        raise AdapterError("npc_mri: adapter_args.patients must list the 277 patient folders")
    listed_set = set(listed)
    with zipfile.ZipFile(archive) as z:
        members = check_listing(z.namelist())
    group_key = (ctx.entry.get("source") or {}).get("download_group") or ctx.entry["id"]
    jobs = []
    for pid in sorted(members):
        split = "train" if pid in listed_set else "unknown"
        if not ctx.usable(split):                       # decided from the member names, before any member is read
            continue
        jobs.append({"archive": str(archive), "patient": pid, "dcm": members[pid]["dcm"], "roi": members[pid]["roi"],
                     "params": p, "out_dir": str(ctx.raw / "_derived" / "slices"), "seed": f"{group_key}::{pid}"})
    missing = sorted(listed_set - {j["patient"] for j in jobs})
    if missing:
        ctx.stats["patients_missing"] += len(missing)
    workers = max(1, min(int(a.get("workers", MAX_WORKERS)), MAX_WORKERS))
    for job, (slices, stats) in run_jobs(jobs, workers, fn=process_patient):
        ctx.stats.update(stats)
        ctx.stats["patients"] += 1
        if not slices:
            ctx.stats["patients_without_slices"] += 1
        for f in slices:
            f = dict(f)
            image = Path(f.pop("image"))
            rel = f"data/MRI-Segments/{job['patient']}/{f['sequence']}#axial{f['z']}"
            yield ctx.record(image, rel, "train", group_override=job["patient"], **f)
