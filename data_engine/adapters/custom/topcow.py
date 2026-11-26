"""TopCoW 2024 adapter (registry topcow_cta_vessels and topcow_mra_vessels; download_group topcow). One module serves both
entries: adapter_args.modality ('ct' | 'mr', the file-name token) selects the CTA or the TOF-MRA volumes.

Layout (verified 2026-11-26) under <raw>/TopCoW2024_Data_Release/, written by data_engine.download's range_members fetch
(fetch_lists/topcow_members.json: only the official TRAINING members): imagesTr/topcow_{ct|mr}_<id>_0000.nii.gz,
cow_seg_labelsTr/topcow_{ct|mr}_<id>.nii.gz and roi_loc_labelsTr/topcow_{ct|mr}_<id>.txt for pat_id 001-090 and 131-165,
README.txt, License.txt. imagesVal/ (unlabelled official validation) and antpos_edges_labelsTr/ were never transferred.
Volumes: LPS+ int16 (CTA with scl_slope/inter giving HU, MRA raw intensities); label maps uint8 on the same grid with
values {0, 1-12, 15} (README; any other value raises).
Splits: from the folder (split_map) and the pat_id in the name before any file is opened: imagesTr ids inside
train_ids are 'train'; imagesVal is 'val'; an id outside the ranges in imagesTr is 'unknown' (never opened).
Group: the pat_id ('001'), identical in both entries, so core's download-group hash holds out whole patients (a patient's
MRA never trains while its CTA is held out).
ROI crop (adapter_args.roi_crop): the CoW ROI box of roi_loc_labelsTr ('Size' and 'Location' = x/y/z extent and minimum,
0-indexed, in the stored LPS voxel grid) is mapped to the RAS voxel grid; only axial slices inside its z range are
candidates, and each is cropped to the ROI x/y extent plus roi_margin_mm on every side, then widened to a square in mm
(clipped to the volume). Slices (organ_slices, select 'even'): up to max_slices evenly spaced over the ROI slices with >=
min_area labelled px; a segment counts as present with >= mask_min_px px (smaller pieces erased); one box per segment
class over all its pixels (box_rule). Laterality: every R-/L- pair present in a case must lie on its own side (RAS x);
a case that fails is skipped and reported. CTA: one of ct_windows per slice; MRA: one percentile window per volume.
ica_floor (CTA): the ICAs are labelled only from the C7 segment on CTA (paper Supplementary S6), so below the lowest
labelled slice of either ICA an enhanced ICA lumen is visible but unlabelled; such slices are not rendered (the ROI floor
is raised to the higher of the two ICA starts). Measured before the rule: 217 of 1,500 CTA records in 99 of 125 cases.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Iterator

import numpy as np

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.custom.organ_slices import run_jobs
from data_engine.guard import assert_not_quarantined

NAME = re.compile(r"^topcow_(?P<mod>ct|mr)_(?P<id>\d{3})_0000\.nii\.gz$")


def in_ranges(i: int, ranges) -> bool:
    return any(int(lo) <= i <= int(hi) for lo, hi in ranges)


def case_split(folder: str, pid: int, args: dict) -> str:
    s = (args.get("split_map") or {}).get(folder, "unknown")
    if s == "train" and not in_ranges(pid, args["train_ids"]):
        return "unknown"
    return s


def parse_roi(text: str) -> tuple[list[int], list[int]]:
    """(size [x, y, z], location [x, y, z]) from a roi_loc_labelsTr text file."""
    def three(key: str) -> list[int]:
        m = re.search(key + r"[^\d\-]*(-?\d+)[^\d\-]+(-?\d+)[^\d\-]+(-?\d+)", text, re.I)
        if not m:
            raise AdapterError(f"topcow: no '{key}' triple in ROI file: {text[:120]!r}")
        return [int(m.group(k)) for k in (1, 2, 3)]
    return three("size"), three("location")


def roi_to_canonical(shape, affine, size, loc, zooms, margin_mm: float) -> dict:
    """ROI box (stored voxel grid) -> crop dict in the RAS-canonical grid (as_closest_canonical): x0:x1, y0:y1 widened by
    margin_mm and to a square in mm, z0..z1 the ROI slice range (inclusive). zooms are the stored voxel sizes."""
    import nibabel as nib
    ornt = nib.orientations.io_orientation(affine)
    zooms_ras = [0.0, 0.0, 0.0]
    for ax in range(3):
        zooms_ras[int(ornt[ax, 0])] = float(zooms[ax])
    lo_c, hi_c = [0, 0, 0], [0, 0, 0]
    for ax in range(3):
        out_ax, flip = int(ornt[ax, 0]), ornt[ax, 1] < 0
        a, b = loc[ax], loc[ax] + size[ax] - 1
        if flip:
            a, b = shape[ax] - 1 - b, shape[ax] - 1 - a
        lo_c[out_ax], hi_c[out_ax] = a, b
    cshape = [0, 0, 0]
    for ax in range(3):
        cshape[int(ornt[ax, 0])] = shape[ax]
    mx, my = margin_mm / zooms_ras[0], margin_mm / zooms_ras[1]
    x0, x1 = lo_c[0] - mx, hi_c[0] + 1 + mx
    y0, y1 = lo_c[1] - my, hi_c[1] + 1 + my
    wx, wy = (x1 - x0) * zooms_ras[0], (y1 - y0) * zooms_ras[1]
    side = max(wx, wy)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    hx, hy = side / zooms_ras[0] / 2, side / zooms_ras[1] / 2
    clip = lambda v, n: int(min(max(0, round(v)), n))           # noqa: E731
    return {"x0": clip(cx - hx, cshape[0]), "x1": clip(cx + hx, cshape[0]), "y0": clip(cy - hy, cshape[1]),
            "y1": clip(cy + hy, cshape[1]), "z0": int(lo_c[2]), "z1": int(hi_c[2])}


def params(ctx: Context) -> dict:
    a = ctx.args
    values = ctx.mask_value_map()
    inv = {v: k for k, v in values.items()}
    pairs = [[inv[n], inv["L-" + n[2:]]] for n in values.values() if n.startswith("R-") and "L-" + n[2:] in inv]
    kind = "ct" if a["intensity"] == "ct" else "mri"
    p = {"values": {str(k): v for k, v in values.items()}, "intensity": kind, "select": "even",
         "max_slices": int(a.get("max_slices", 12)), "min_area": int(a.get("min_area", 30)),
         "min_px_default": int(a.get("mask_min_px", 10)), "box_min_area": int(a.get("box_min_area", 16)),
         "box_rules": {}, "regions": {}, "default_region": None, "lateral_pairs": pairs}
    if kind == "ct":
        p["ct_windows"] = [list(w) for w in a["ct_windows"]]
    else:
        p["mri_percentiles"] = [list(x) for x in a["mri_percentiles"]]
    return p


def iter_records(ctx: Context) -> Iterator[dict]:
    import nibabel as nib
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    root = ctx.raw / a.get("root", "TopCoW2024_Data_Release")
    mod = a["modality"]
    if mod not in ("ct", "mr"):
        raise AdapterError(f"topcow: modality must be ct or mr, got {mod!r}")
    jobs = []
    p = params(ctx)
    for folder in sorted(a.get("split_map") or {}):
        d = root / folder
        if not d.is_dir():
            continue
        for img in sorted(d.iterdir()):
            m = NAME.match(img.name)
            if not m:
                ctx.stats["skip:unparsed_name"] += 1
                continue
            if m["mod"] != mod:
                continue                                    # the other entry's modality: decided from the name
            split = case_split(folder, int(m["id"]), a)
            if not ctx.usable(split):                       # decided from the folder and id, before any read
                continue
            stem = img.name[:-len("_0000.nii.gz")]
            lab = root / a["label_dir"] / f"{stem}.nii.gz"
            roi = root / a["roi_dir"] / f"{stem}.txt"
            if not lab.exists() or not roi.exists():
                ctx.stats["skip:no_label_or_roi"] += 1
                continue
            size, loc = parse_roi(roi.read_text())
            hdr = nib.load(str(img))                        # header only
            crop = roi_to_canonical(hdr.shape[:3], hdr.affine, size, loc,
                                    [float(z) for z in hdr.header.get_zooms()[:3]], float(a.get("roi_margin_mm", 15)))
            if a.get("ica_floor"):                          # CTA: no slice below the start of either labelled ICA
                inv = {v: k for k, v in ctx.mask_value_map().items()}
                lab_c = np.asanyarray(nib.as_closest_canonical(nib.load(str(lab))).dataobj)
                lows = [int(z.min()) for v in a["ica_floor"]
                        if len(z := np.nonzero((lab_c == inv[v]).any(axis=(0, 1)))[0])]
                if lows and max(lows) > crop["z0"]:
                    ctx.stats["ica_floor_raised"] += 1
                    crop["z0"] = max(lows)
            jobs.append({"image": str(img), "label": str(lab), "case": stem, "out_dir": str(ctx.raw / "_derived" / "slices"),
                         "params": p, "seed": f"topcow::{stem}", "crop": crop, "meta": (split, m["id"])})
    for job, (slices, stats) in run_jobs(jobs, int(a.get("workers", 6))):
        ctx.stats.update(stats)
        split, pid = job["meta"]
        ctx.stats[f"cases:{split}"] += 1
        rel_case = Path(job["image"]).relative_to(ctx.raw).as_posix()
        for f in slices:
            f = dict(f)
            image = Path(f.pop("image"))
            f.pop("body_part", None)
            win = f.pop("window")
            f["ct_window" if p["intensity"] == "ct" else "mri_window"] = win
            yield ctx.record(image, f"{rel_case}#axial{f['z']}", split, group_override=pid, roi_crop=job["crop"], **f)
