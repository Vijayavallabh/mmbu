"""UMD adapter (registry umd_uterine_myoma; download_group umd_uterine_myoma).

Layout (verified 2026-11-26) under <raw>/UMD/UMD_221129_<NNN>/ for NNN 001-300, written by data_engine.download's range fetch
(fetch_lists/umd_members.json: the T2 volume and the label map of each case; the DICOM copies were never transferred):
  UMD_221129_<NNN>_t2.nii.gz   sagittal T2 volume: 512-800 px square slices, 0.31-0.75 mm pixels, 18-30 slices of 4.4-6.6 mm
                               (header P-I-R: the slice axis runs right-left); int16, uint16, float32 or float64.
  label map, values 0-4 (descriptor: 1 uterine wall, 2 uterine cavity, 3 myoma, 4 nabothian cyst; any other value raises),
  same shape as the T2 volume, named UMD_221129_<NNN>_seg.nii.gz (266 cases), UMD_221129_<NNN>_seq.nii.gz (33) or
  UMD_2221129_037_seg.nii.gz (case 037). The 33 '_seq' files and case 037's file are UNCOMPRESSED NIfTI despite the .gz
  suffix (read with Nifti1Image.from_bytes). The 33 '_seq' files carry a default header (identity affine, 1 mm voxels)
  instead of the T2's geometry; their arrays are index-aligned with the T2 (same shape; checked 2026-11-26: under the
  identity index mapping the label boundaries beat all 7 axis flips on T2 edge strength in 29 of 33 cases, as often as in
  the 267 cases whose label header equals the T2 header (208 of 267), and contact-sheet overlays sit on the uterus), so
  they are placed on the T2's affine. A label map whose shape differs, or whose header is neither the T2's nor the identity
  default, is skipped and counted (none is).
Splits: no official split, so every case is official 'train'. Group: the case folder UMD_221129_<NNN> (one series per
patient); holdout by core's group hash under download_group umd_uterine_myoma.
Slices: the acquired sagittal plane only (canonical RAS axis 0), displayed superior up and anterior left (generic._display),
at square pixels. Per class present (>= its mask_min_px on a slice): its largest sagittal section plus per_class_slices
more, capped at max_slices per case (rarest classes first: nabothian cysts, cavity); candidates need >= min_area labelled
px; pieces of a class under mask_min_px px are erased; one box per remaining piece (components); detection_ok with 1..10
boxes. count = number of myoma pieces on the slice (registry counting task, objects 'uterine myomas'), None without a
myoma. msv_ok = some class's largest section. MRI window: one percentile window per volume.
"""
from __future__ import annotations

import random
import re
from collections import Counter
from pathlib import Path
from typing import Iterator

import numpy as np

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.custom.organ_slices import _write_png, class_boxes, erase_small, per_class_picks, run_jobs
from data_engine.adapters.generic import _display, _square_pixels
from data_engine.guard import assert_not_quarantined

CASE = re.compile(r"^UMD_221129_(?P<n>\d{3})$")
LABEL = re.compile(r"^UMD_2?221129_(?P<n>\d{3})_se[gq]\.nii\.gz$")
GZIP = b"\x1f\x8b"


def load_nifti(path: Path):
    """A NIfTI image whether or not the file is really gzipped (some '.nii.gz' label maps are plain NIfTI-1)."""
    import nibabel as nib
    with open(path, "rb") as f:
        head = f.read(2)
    if head == GZIP:
        return nib.load(str(path))
    return nib.Nifti1Image.from_bytes(path.read_bytes())


def label_on_t2_grid(t2, lab_img, stats: Counter):
    """The label array on the T2's affine, or None: equal headers, or an identity default header with the same shape."""
    lab = np.asanyarray(lab_img.dataobj)
    if lab.shape != t2.shape:
        stats["skip:label_shape_mismatch"] += 1
        return None
    if np.allclose(lab_img.affine, t2.affine, atol=1e-3):
        return lab
    if np.allclose(lab_img.affine, np.eye(4), atol=1e-6):
        stats["label_default_header_on_t2_grid"] += 1
        return lab
    stats["skip:label_header_mismatch"] += 1
    return None


def slice_case(job: dict) -> tuple[list[dict], dict]:
    """Worker: one case -> sagittal slice records (image/mask paths + fields), stats."""
    import nibabel as nib
    p = job["params"]
    stats: Counter = Counter()
    t2 = nib.load(job["image"])
    lab = label_on_t2_grid(t2, load_nifti(Path(job["label"])), stats)
    if lab is None:
        return [], dict(stats)
    if lab.dtype.kind == "f" and not np.array_equal(lab, np.round(lab)):
        stats["skip:non_integer_labels"] += 1
        return [], dict(stats)
    values = {int(k): v for k, v in p["values"].items()}
    lab = lab.astype(np.int16)
    extra = set(np.unique(lab).tolist()) - set(values) - {0}
    if extra:
        raise AdapterError(f"{job['case']}: label values {sorted(extra)} not in mask_values")
    vol = nib.as_closest_canonical(nib.Nifti1Image(np.asanyarray(t2.dataobj), t2.affine))
    seg = nib.as_closest_canonical(nib.Nifti1Image(lab, t2.affine))
    data = np.asanyarray(vol.dataobj).astype(np.float32)
    lab = np.asanyarray(seg.dataobj).astype(np.int16)
    zooms = [float(z) for z in vol.header.get_zooms()[:3]]
    if int(np.argmax(zooms)) != 0:
        stats["skip:not_sagittal"] += 1                     # the thick (slice) axis must run right-left
        return [], dict(stats)
    nv = max(values) + 1
    counts = np.stack([np.bincount(lab[i].ravel(), minlength=nv)[:nv] for i in range(lab.shape[0])])   # [x, value]
    min_px = int(p["mask_min_px"])
    area = {v: np.where(counts[:, v] >= min_px, counts[:, v], 0) for v in values if counts[:, v].any()}
    cands = {i for i in range(lab.shape[0]) if counts[i, 1:].sum() >= p["min_area"]}
    picks, firsts = per_class_picks(area, cands, p["per_class_slices"], p["max_slices"])
    rng = random.Random(f"{job['seed']}::volume")
    sample = data[data > data.min()][::7]
    lo = float(np.percentile(sample, rng.uniform(*p["mri_percentiles"][0])))
    hi = float(np.percentile(sample, rng.uniform(*p["mri_percentiles"][1])))
    hi = hi if hi > lo else lo + 1.0
    myoma = p["count_value"]
    out = []
    out_dir = Path(job["out_dir"]) / job["case"]
    for i in picks:
        img2d = _display(data[i])
        lab2d = _display(lab[i]).astype(np.int32)
        img8 = (np.clip((img2d - lo) / (hi - lo), 0, 1) * 255).round().astype(np.uint8)
        img8, lab2d = _square_pixels(np.ascontiguousarray(img8), np.ascontiguousarray(lab2d), row_sp=zooms[2], col_sp=zooms[1])
        lab2d = erase_small(lab2d.astype(np.int32), {}, min_px)
        present = [int(v) for v in np.unique(lab2d) if v]
        if not present:
            stats["skip:empty_slice"] += 1
            continue
        boxes, box_labels, complete, n_myoma = [], [], True, 0
        for v in present:
            bs, status = class_boxes(lab2d == v, "components", p["box_min_area"])
            if status == "small":
                complete = False
                stats[f"unboxed_small:{values[v]}"] += 1
            boxes += bs
            box_labels += [values[v]] * len(bs)
            if v == myoma:
                n_myoma = len(bs)
        names = sorted(values[v] for v in present)
        stem = f"{job['case']}_sag{i:04d}"
        ipath, mpath = out_dir / f"{stem}.png", out_dir / f"{stem}_mask.png"
        _write_png(img8, ipath)
        _write_png(lab2d.astype(np.uint8), mpath)
        out.append({"image": str(ipath), "mask": str(mpath), "x": int(i),
                    "mask_values": {str(v): values[v] for v in present}, "mask_labels": names, "labels": names,
                    "boxes": boxes, "box_labels": box_labels,
                    "count": n_myoma if (myoma in present and n_myoma and complete) else None,
                    "size": [int(lab2d.shape[1]), int(lab2d.shape[0])],
                    "detection_ok": bool(complete and boxes and len(boxes) <= p["max_boxes"]),
                    "msv_ok": i in firsts, "mri_window": [round(lo, 3), round(hi, 3)],
                    "pixel_mm": round(min(zooms[1], zooms[2]), 4), "slice_mm": round(zooms[0], 4)})
    stats["cases_sliced"] += 1
    return out, dict(stats)


def params(ctx: Context) -> dict:
    a = ctx.args
    values = ctx.mask_value_map()
    inv = {v: k for k, v in values.items()}
    return {"values": {str(k): v for k, v in values.items()}, "per_class_slices": int(a.get("per_class_slices", 2)),
            "max_slices": int(a.get("max_slices", 10)), "min_area": int(a.get("min_area", 30)),
            "mask_min_px": int(a.get("mask_min_px", a.get("box_min_area", 16))),
            "box_min_area": int(a.get("box_min_area", 16)), "max_boxes": int(a.get("max_boxes", 10)),
            "count_value": inv[a.get("count_label", "myoma")],
            "mri_percentiles": [list(map(float, x)) for x in a.get("mri_percentiles", [[0.0, 1.0], [99.0, 99.9]])]}


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    root = ctx.raw / a.get("root", "UMD")
    p = params(ctx)
    jobs = []
    for d in sorted(root.iterdir()):
        m = CASE.match(d.name)
        if not (m and d.is_dir()):
            continue
        split = ctx.official_split(d.name)                 # no official split: 'train'
        if not ctx.usable(split):
            continue
        t2 = d / f"{d.name}_t2.nii.gz"
        labs = [f for f in d.iterdir() if (lm := LABEL.match(f.name)) and lm["n"] == m["n"]]
        if not t2.exists() or len(labs) != 1:
            ctx.stats["skip:no_t2_or_not_one_label_map"] += 1
            continue
        jobs.append({"image": str(t2), "label": str(labs[0]), "case": d.name, "split": split, "params": p,
                     "out_dir": str(ctx.raw / "_derived" / "slices"), "seed": f"umd::{d.name}"})
    for job, (slices, stats) in run_jobs(jobs, int(a.get("workers", 4)), slice_case):
        ctx.stats.update(stats)
        ctx.stats[f"cases:{job['split']}"] += 1
        rel_case = Path(job["image"]).relative_to(ctx.raw).as_posix()
        for f in slices:
            f = dict(f)
            image = Path(f.pop("image"))
            yield ctx.record(image, f"{rel_case}#sagittal{f['x']}", job["split"], group_override=job["case"], **f)
