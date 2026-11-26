"""FUMPE adapter (registry fumpe; download_group fumpe).

Layout (verified 2026-11-26; 36 figshare RARs through data_engine.download, each extracted into <raw>/<archive stem>/ by
fetch_config fumpe.extract.into_stem):
  PAT<NNN>/PAT<NNN>/D<kkkk>.dcm     one axial CT angiography series per patient (Patient01-35), 139-475 slices, 8,792 in
                                    all; file number kkkk = InstanceNumber = 1..n without gaps. 512 x 512, uint16 with
                                    RescaleSlope 1 / RescaleIntercept -1024 (HU), ImageOrientationPatient (1,0,0,0,1,0) on
                                    every slice (pixel rows run anterior -> posterior, columns patient right -> left: the
                                    stored array already is the radiological display), square pixels 0.57-0.67 mm, 1 mm
                                    slices (2 mm for PAT024 and PAT032).
  Ground Truth/label-edited/PAT<NNN>.mat   MATLAB 5.0 MAT file, variable 'Mask', uint8 (rows, cols, n), 1 = embolus.
Pairing (adapter_args.pairing): Mask[:, :, k] belongs to InstanceNumber k + 1, rows and columns as stored. Checked
2026-11-26 on every case: HU inside the masks under this mapping is clot-like (mean -135..150 HU per case) while the
z-reversed mapping lands on lung (mostly -100..-750 HU) and the transposed one on chest wall or heart; overlays of six
cases (PAT001, 002, 006, 012, 015, 031) show the masks as filling defects inside pulmonary arteries. The slice order of
the series is the InstanceNumber order whatever the table direction: ImagePositionPatient z increases with InstanceNumber
(caudocranial) in 33 cases and decreases (craniocaudal) in PAT012 and PAT031, as the paper's Table 1 says (its Methods
text names PAT013 instead; PAT013 is caudocranial). A case whose mask shape differs from (rows, cols, n), whose file
numbers are not 1..n, or whose orientation is not axial is skipped and counted (none is).
Spurious mask slices (adapter_args.spurious_mask_slices {case: [InstanceNumber, ...]}): in 9 cases one mask slice is a
copy of another slice's mask placed where there is no such anatomy (z-isolated: both neighbouring slices empty; IoU 0.48-
0.84 with the mask of a slice 16-91 slices away, e.g. PAT028 instance 11 marks liver at the level of the stomach, PAT021
instance 84 marks the left atrium below its right-PA clot). Their foreground is erased before slice choice. Any other
z-isolated mask slice of >= dup_min_px px whose IoU with a slice more than 5 away is >= dup_iou is an unreviewed copy and
raises (find_duplicate_slices).
Splits: no official split, so every case is official 'train' (nothing is test material). Group: PAT<NNN> (one series per
patient); holdout by core's group hash under download_group fumpe.
Slices: candidates are slices with >= min_area embolus pixels; up to max_slices evenly spaced over them (organ_slices
.even_picks); msv_ok = the middle pick. 8-connected embolus pieces under speck_area px are erased, so every outlined piece
is visible; one box per remaining piece (organ_slices.class_boxes 'components': separate clots are separate objects);
detection_ok when there are 1..max_boxes boxes. PAT024 and PAT032 have no embolus voxel (paper, Technical Validation) and
yield no record. Window: one of ct_windows per slice, from a generator seeded by (case, slice).
Slices are written once to <raw>/_derived/slices/<case>/ and shared by reruns; cases are sliced by a small process pool.
"""
from __future__ import annotations

import random
import re
from collections import Counter
from pathlib import Path
from typing import Iterator

import numpy as np

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.custom.organ_slices import _write_png, class_boxes, erase_small, even_picks, run_jobs
from data_engine.guard import assert_not_quarantined

CASE = re.compile(r"^PAT(?P<n>\d{3})$")
SLICE = re.compile(r"^D(?P<k>\d{4})\.dcm$")
AXIAL = np.array([1.0, 0.0, 0.0, 0.0, 1.0, 0.0])


def read_series(files: list[Path]) -> tuple[np.ndarray, dict]:
    """HU volume (rows, cols, n) in InstanceNumber order + geometry, from one patient's DICOM files."""
    import pydicom
    ds = [pydicom.dcmread(f) for f in files]
    inst = [int(d.InstanceNumber) for d in ds]
    if inst != list(range(1, len(ds) + 1)):
        raise AdapterError(f"InstanceNumbers are not 1..{len(ds)} in file order")
    for d in ds:
        if not np.allclose([float(x) for x in d.ImageOrientationPatient], AXIAL, atol=1e-3):
            raise AdapterError(f"not an axial slice: ImageOrientationPatient {list(d.ImageOrientationPatient)}")
    sp = [float(x) for x in ds[0].PixelSpacing]
    z = np.array([float(d.ImagePositionPatient[2]) for d in ds])
    dz = np.diff(z)
    if len(dz) and not (np.all(dz > 0) or np.all(dz < 0)):
        raise AdapterError("ImagePositionPatient z is not monotonic in InstanceNumber order")
    vol = np.stack([d.pixel_array.astype(np.float32) * float(getattr(d, "RescaleSlope", 1.0))
                    + float(getattr(d, "RescaleIntercept", 0.0)) for d in ds], axis=-1)
    geo = {"pixel_mm": sp, "slice_mm": float(np.median(np.abs(dz))) if len(dz) else float(ds[0].SliceThickness),
           "direction": "caudocranial" if len(dz) and dz[0] > 0 else "craniocaudal"}
    return vol, geo


def find_duplicate_slices(mask: np.ndarray, min_px: int, min_iou: float, min_gap: int = 6) -> list[tuple[int, int, float]]:
    """[(slice index, twin index, IoU)] of z-isolated mask slices (both neighbours empty) with >= min_px foreground whose
    best IoU with a slice at least min_gap away is >= min_iou: copies of another slice's mask (ties: the higher index)."""
    per = mask.sum(axis=(0, 1))
    fg = [int(z) for z in np.nonzero(per)[0]]
    n = mask.shape[2]
    out = []
    for z in fg:
        if per[z] < min_px or (z > 0 and per[z - 1]) or (z < n - 1 and per[z + 1]):
            continue
        a = mask[:, :, z]
        best = max(((float((a & mask[:, :, k]).sum()) / float((a | mask[:, :, k]).sum()), k) for k in fg
                    if abs(k - z) >= min_gap), default=(0.0, -1))
        if best[0] >= min_iou:
            out.append((z, best[1], round(best[0], 3)))
    return out


def slice_case(job: dict) -> tuple[list[dict], dict]:
    """Worker: one patient -> [record fields + image/mask paths], stats."""
    import scipy.io as sio
    p = job["params"]
    stats: Counter = Counter()
    files = [Path(f) for f in job["files"]]
    try:
        vol, geo = read_series(files)
    except AdapterError as e:
        stats["skip:series_check"] += 1
        stats[f"series_check:{job['case']}:{e}"] += 1
        return [], dict(stats)
    mat = sio.loadmat(job["mask"])
    if p["mat_var"] not in mat:
        raise AdapterError(f"{job['case']}: no variable {p['mat_var']!r} in {Path(job['mask']).name}")
    mask = np.asarray(mat[p["mat_var"]])
    if mask.shape != vol.shape:
        stats["skip:mask_shape_mismatch"] += 1
        return [], dict(stats)
    vals = set(np.unique(mask).tolist())
    if not vals <= {0, 1}:
        raise AdapterError(f"{job['case']}: mask values {sorted(vals)} outside {{0, 1}}")
    stats[f"direction:{geo['direction']}"] += 1
    mask = mask == 1
    for inst in job.get("spurious") or []:                  # reviewed copies of another slice's mask
        if not 1 <= int(inst) <= mask.shape[2] or not mask[:, :, int(inst) - 1].any():
            raise AdapterError(f"{job['case']}: spurious_mask_slices lists instance {inst}, which has no mask")
        mask[:, :, int(inst) - 1] = False
        stats["spurious_mask_slices_erased"] += 1
    dups = find_duplicate_slices(mask, p["dup_min_px"], p["dup_iou"])
    if dups:
        raise AdapterError(f"{job['case']}: unreviewed duplicated mask slices (index, twin, IoU) {dups}")
    area = mask.sum(axis=(0, 1))
    cands = [int(k) for k in np.nonzero(area >= p["min_area"])[0]]
    if not cands:
        stats["cases_without_embolus_slices"] += 1
        return [], dict(stats)
    picks = even_picks(cands, p["max_slices"])
    middle = picks[len(picks) // 2]
    native = p["native"]
    out_dir = Path(job["out_dir"]) / job["case"]
    out = []
    for k in picks:
        c, w = random.Random(f"{job['seed']}::{k}").choice(p["ct_windows"])
        img8 = (np.clip((vol[:, :, k] - (c - w / 2.0)) / w, 0, 1) * 255).round().astype(np.uint8)
        lab2d = erase_small(mask[:, :, k].astype(np.int32), {}, p["speck_area"])
        if not lab2d.any():
            stats["skip:empty_after_specks"] += 1
            continue
        boxes, status = class_boxes(lab2d == 1, "components", p["box_min_area"])
        if status == "small":
            stats["unboxed_small"] += 1
        stem = f"{job['case']}_axi{k + 1:04d}"
        ipath, mpath = out_dir / f"{stem}.png", out_dir / f"{stem}_mask.png"
        _write_png(np.ascontiguousarray(img8), ipath)
        _write_png(lab2d.astype(np.uint8), mpath)
        out.append({"image": str(ipath), "mask": str(mpath), "file": files[k].name, "instance": k + 1,
                    "mask_values": {"1": native}, "mask_labels": [native], "labels": [native],
                    "boxes": boxes, "box_labels": [native] * len(boxes), "count": None,
                    "size": [int(lab2d.shape[1]), int(lab2d.shape[0])],
                    "detection_ok": bool(status == "ok" and 1 <= len(boxes) <= p["max_boxes"]),
                    "msv_ok": k == middle, "ct_window": [float(c), float(w)],
                    "pixel_mm": round(min(geo["pixel_mm"]), 4), "slice_mm": round(geo["slice_mm"], 4)})
        stats[f"boxes_per_slice:{min(len(boxes), 11)}"] += 1
    stats["cases_sliced"] += 1
    return out, dict(stats)


def params(ctx: Context) -> dict:
    a = ctx.args
    values = ctx.mask_value_map()
    if set(values) != {1}:
        raise AdapterError(f"fumpe: mask_values must map exactly value 1, got {values}")
    return {"native": values[1], "mat_var": a.get("mat_var", "Mask"),
            "ct_windows": [list(map(float, w)) for w in a["ct_windows"]], "max_slices": int(a.get("max_slices", 16)),
            "min_area": int(a.get("min_area", 10)), "speck_area": int(a.get("speck_area", 6)),
            "box_min_area": int(a.get("box_min_area", 6)), "max_boxes": int(a.get("max_boxes", 10)),
            "dup_min_px": int(a.get("dup_min_px", 30)), "dup_iou": float(a.get("dup_iou", 0.4))}


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    mask_dir = ctx.raw / a.get("mask_dir", "Ground Truth/label-edited")
    p = params(ctx)
    jobs = []
    for d in sorted(ctx.raw.iterdir()):
        m = CASE.match(d.name)
        if not m or not d.is_dir():
            continue
        case = d.name
        split = ctx.official_split(case)                    # no official split: 'train' (split_default)
        if not ctx.usable(split):
            continue
        series = d / case
        files = []
        for f in sorted(series.iterdir()) if series.is_dir() else []:
            if SLICE.match(f.name):
                files.append(f)
            else:
                ctx.stats["skip:unparsed_file"] += 1
        mat = mask_dir / f"{case}.mat"
        if not files or not mat.exists():
            ctx.stats["skip:no_series_or_mask"] += 1
            continue
        if [int(SLICE.match(f.name)["k"]) for f in files] != list(range(1, len(files) + 1)):
            ctx.stats["skip:file_numbers_not_1_to_n"] += 1
            continue
        jobs.append({"case": case, "files": [str(f) for f in files], "mask": str(mat), "split": split,
                     "spurious": [int(i) for i in (a.get("spurious_mask_slices") or {}).get(case, [])],
                     "out_dir": str(ctx.raw / "_derived" / "slices"), "params": p, "seed": f"fumpe::{case}"})
    expected = a.get("expected_slices")
    if expected is not None and sum(len(j["files"]) for j in jobs) != int(expected) and len(jobs) == int(a.get("expected_cases", 35)):
        raise AdapterError(f"fumpe: {sum(len(j['files']) for j in jobs)} DICOM slices on disk, expected {expected}")
    for job, (slices, stats) in run_jobs(jobs, int(a.get("workers", 4)), slice_case):
        ctx.stats.update(stats)
        ctx.stats[f"cases:{job['split']}"] += 1
        for f in slices:
            f = dict(f)
            image = Path(f.pop("image"))
            rel = f"{job['case']}/{job['case']}/{f.pop('file')}"
            yield ctx.record(image, rel, job["split"], group_override=job["case"], **f)
