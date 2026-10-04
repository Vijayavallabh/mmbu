"""CHAOS adapter (registry entries chaos_ct and chaos_mri, download_group chaos).

Layout (verified 2026-10-04): CHAOS_Train_Sets.zip extracts to <raw>/Train_Sets/ with definitions.txt (the official
train set numbers, identical to the registry lists), NOTES_PLEASE_READ.txt, CT/<set>/{DICOM_anon/*.dcm, Ground/
liver_GT_NNN.png} (20 sets) and MR/<set>/{T1DUAL/DICOM_anon/{InPhase,OutPhase}/*.dcm, T1DUAL/Ground/*.png,
T2SPIR/DICOM_anon/*.dcm, T2SPIR/Ground/*.png} (20 sets). No test-set files are present.
Pairing: within a series, the i-th DICOM pairs with the i-th ground-truth PNG in file-name order (submission manual
section 4). Verified: equal counts in every series, file-name order = InstanceNumber order, InPhase and T2SPIR file
stems equal their Ground stems, and every OutPhase slice has the same ImagePositionPatient as the InPhase slice of
the same index (T1DUAL shares one ground truth). All series are axial with ImageOrientationPatient ~ [1,0,0,0,1,0]
and square pixels, so the stored pixel array is already in radiological display (patient right on the viewer's
left, anterior up); it is never flipped. Overlays confirm this: liver on the image left, spleen right, right kidney
left of left kidney.
Splits: every numbered set is one patient; adapter_args train_sets / test_sets give the official lists, and a set's
split is decided from its folder number BEFORE any of its files is read (sets on neither list are skipped).
Group = the set number (adapter_args group_from), so all series and slices of a patient share one group.
Labels: ground-truth pixel values are mapped by adapter_args label_ranges (inclusive [lo, hi] per native label;
CT: liver = any value > 0; MR: 55-70 liver, 110-135 right kidney, 175-200 left kidney, 240-255 spleen, per
NOTES_PLEASE_READ.txt). Components smaller than min_component_area pixels are removed (e.g. four isolated 1-px
'left kidney' specks next to a right kidney), and a class whose remaining area on a slice is below min_area is
dropped from that slice, so masks, label sets and boxes agree. Slices left without any label give no record.
Images: CT is converted to HU (RescaleSlope/Intercept) and windowed to 8 bit with an abdominal soft-tissue window
picked per slice from ct_windows (deterministic per patient and series); MR is windowed per slice between low and
high percentiles of its non-background values (generic nifti_seg rule). Images and label maps (index 1..K in
label_ranges order) are written once to <raw>/_derived/<CT|MR>/<set>/<series>/.
"""
from __future__ import annotations

import random
import re
from pathlib import Path
from typing import Iterator

import numpy as np
import pydicom
from PIL import Image
from scipy import ndimage

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.generic import CT_WINDOWS, _mask_record_fields, _square_pixels, _to_uint8

EIGHT = np.ones((3, 3), dtype=bool)
AXIAL = np.array([1.0, 0.0, 0.0, 0.0, 1.0, 0.0])


def _set_split(ctx: Context, set_no: int) -> str:
    train = {int(s) for s in ctx.args.get("train_sets") or []}
    test = {int(s) for s in ctx.args.get("test_sets") or []}
    if set_no in test:
        return "test"
    return "train" if set_no in train else "unknown"


def _label_map(gt: np.ndarray, ranges: list[tuple[int, int, int]], min_component: int, min_area: int) -> np.ndarray:
    """Ground-truth PNG -> cleaned label map (uint8, 1..K)."""
    lm = np.zeros(gt.shape, np.uint8)
    for idx, lo, hi in ranges:
        region = (gt >= lo) & (gt <= hi)
        if not region.any():
            continue
        lab, n = ndimage.label(region, structure=EIGHT)
        if n:
            sizes = np.bincount(lab.ravel())
            keep = np.nonzero(sizes >= min_component)[0]
            region = np.isin(lab, keep[keep > 0])
        if region.sum() >= min_area:
            lm[region] = idx
    return lm


def _hu(ds) -> np.ndarray:
    a = ds.pixel_array.astype(np.float32)
    return a * float(getattr(ds, "RescaleSlope", 1) or 1) + float(getattr(ds, "RescaleIntercept", 0) or 0)


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    kind = a["intensity"]                                      # ct | mri
    root = ctx.raw / a["root"]
    labels = list((a["label_ranges"] or {}).items())
    ranges = [(i + 1, int(lo), int(hi)) for i, (_, (lo, hi)) in enumerate(labels)]
    values = {i + 1: native for i, (native, _) in enumerate(labels)}
    min_component, min_area = int(a.get("min_component_area", 16)), int(a.get("min_area", 30))
    windows = [tuple(w) for w in a.get("ct_windows", CT_WINDOWS)]
    out_root = ctx.raw / "_derived" / root.name
    if not root.is_dir():
        raise AdapterError(f"missing {root}")
    for set_dir in sorted((p for p in root.iterdir() if p.is_dir()), key=lambda p: (len(p.name), p.name)):
        if not re.fullmatch(r"\d+", set_dir.name):
            ctx.stats["skip:non_set_folder"] += 1
            continue
        split = _set_split(ctx, int(set_dir.name))
        if not ctx.usable(split):                              # decided from the folder number, before any read
            continue
        for series in a["series"]:
            dcms = sorted((set_dir / series["dicom"]).glob("*.dcm"))
            gts = sorted((set_dir / series["ground"]).glob("*.png"))
            if not dcms or len(dcms) != len(gts):
                ctx.stats["skip:series_count_mismatch"] += 1
                continue
            out = out_root / set_dir.name / series["name"]
            out.mkdir(parents=True, exist_ok=True)
            rng = random.Random(f"{ctx.entry['id']}::{set_dir.name}::{series['name']}")
            for dcm, gt_path in zip(dcms, gts):
                rel = dcm.relative_to(ctx.raw).as_posix()
                window_draw = rng.random()                     # keeps per-slice windows stable when slices are skipped
                gt = np.asarray(Image.open(gt_path))
                gt = gt.astype(np.uint8) if gt.dtype == bool else gt
                lm = _label_map(gt, ranges, min_component, min_area)
                if not lm.any():
                    ctx.stats["skip:no_label_on_slice"] += 1
                    continue
                ds = pydicom.dcmread(dcm)
                if (int(ds.Rows), int(ds.Columns)) != gt.shape:
                    ctx.stats["skip:mask_size_mismatch"] += 1
                    continue
                iop = np.array([float(v) for v in ds.get("ImageOrientationPatient", [])] or [0.0] * 6)
                if np.abs(iop - AXIAL).max() > 0.1:
                    ctx.stats["skip:non_axial_orientation"] += 1
                    continue
                stem = dcm.stem.replace(",", "_")
                ipath, mpath = out / f"{stem}.png", out / f"{stem}_mask.png"
                if not (ipath.exists() and mpath.exists()):
                    img8 = _to_uint8(_hu(ds), kind, random.Random(window_draw), windows)
                    row_sp, col_sp = (float(v) for v in ds.PixelSpacing)
                    img8, lm2 = _square_pixels(np.ascontiguousarray(img8), lm.astype(np.int32), row_sp=row_sp, col_sp=col_sp)
                    lm = lm2.astype(np.uint8)
                    Image.fromarray(img8).save(ipath)
                    Image.fromarray(lm).save(mpath)
                else:
                    lm = np.asarray(Image.open(mpath)).astype(np.uint8)
                fields = _mask_record_fields(lm.astype(np.int32), values, min_component)
                if not fields["mask_labels"]:
                    ctx.stats["skip:no_label_on_slice"] += 1
                    continue
                fields["count"] = None                         # no counting task for CHAOS
                ctx.stats[f"series:{series['name']}"] += 1
                yield ctx.record(ipath, rel, split, mask=str(mpath), series=series["name"], **fields)
