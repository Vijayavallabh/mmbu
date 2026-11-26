"""ImageTBAD adapter (registry imagetbad; download_group imagetbad).

Layout (verified 2026-11-26) under <raw>/_fetch/kaggle/imageTBAD/ (adapter_args.root), written by data_engine.download
(fetchers.kaggle_split_zip_members with split_zip.wrapped; fetch_lists/imagetbad_members.json): <N>_image.nii.gz +
<N>_label.nii.gz for the 100 case ids N of the release (2-192 with gaps; adapter_args.case_ids) and TBAD_ct_info.xlsx
(patient_index, xy_pixel_spacing, z_pixel_spacing; must list exactly case_ids). The release has no official split
(three-fold CV in the paper, no fold lists), so every listed case is official 'train'; an id outside case_ids is
'unknown' and never opened. One CT per patient (paper section 2), so group = TBAD_<N>; holdout by core's group hash
under download_group imagetbad.
Volumes: float64 512 x 512 x Z with an identity affine (no orientation, 1 mm voxels) although the arrays are stored as
adapter_args.stored_axes ('LPS': i -> patient left, j -> posterior, k -> superior; checked on the contact sheet and per
case, see the registry) with the spacing of TBAD_ct_info.xlsx. Each case is therefore rewritten once, uncompressed and
with the true affine (identity_affine.write_pair, RAM-backed temporary directory), before organ_slices.slice_case
reorients it to RAS: records show radiological convention and carry the true pixel_mm / slice_mm. Intensities are HU +
1024 (0 = air; patent lumen about 1,280 = 256 HU; 18 cases pad outside the field of view with -2000 = -3024 HU):
hu_offset -1024. Label maps float64 {0, 1, 2, 3} on the same grid = TL, FL, FLT (adapter_args.mask_values; the order of
the paper and the Kaggle description, checked on the volumes).
exclude_cases {TBAD_<N>: reason}: reviewed defective cases, skipped before any read.
Slices (organ_slices, select 'per_class'): per class present in the case, its largest axial cross-section plus
per_class_slices more evenly spaced over its slices, capped at max_slices per case (rarest class first, so FLT keeps its
slices); a class counts on a slice with >= min_area px (smaller 8-connected pieces are erased, never outlined). Boxes per
box_instances: up to k boxes per class (an axial slice can cut a lumen twice, e.g. the arch's two limbs or both iliac
arteries; smaller pieces join the nearest instance). No laterality classes.
lung_floor {min_lung}: only slices at or above the lowest slice on which the lungs cover >= min_lung of the body
cross-section are candidates (lung_slices), so every record lies in the chest (registry metadata body_part 'chest');
the scans continue into the abdomen, where about a quarter of the labelled slices lie.
"""
from __future__ import annotations

import re
import tempfile
from pathlib import Path
from typing import Iterator

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.custom.identity_affine import stored_affine, tmp_root, write_pair
from data_engine.adapters.custom.organ_slices import run_jobs, slice_case
from data_engine.guard import assert_not_quarantined

IMG = re.compile(r"^(?P<id>\d+)_image\.nii\.gz$")


def case_split(cid: int, args: dict) -> str:
    """No official split: a case of the release is 'train'; any other id is 'unknown' (never opened)."""
    return "train" if cid in set(int(i) for i in args["case_ids"]) else "unknown"


def spacing_table(path: Path) -> dict[int, tuple[float, float]]:
    """{patient_index: (xy mm, z mm)} from TBAD_ct_info.xlsx (stdlib reader of custom.bmcells49)."""
    from data_engine.adapters.custom.bmcells49 import read_xlsx
    rows = next(iter(read_xlsx(path).values()))
    return {int(float(r["patient_index"])): (float(r["xy_pixel_spacing"]), float(r["z_pixel_spacing"])) for r in rows}


def lung_slices(data, offset: float, min_lung: float, min_body_px: int = 2000):
    """Stored z indices on which the lungs cover >= min_lung of the body cross-section. Lungs = the largest 3D
    6-connected region of air (HU < -400) inside the body outline (HU > -300, holes filled per slice): the lungs and the
    airway tree joining them, never bowel gas, which the diaphragm separates from it (a per-slice air fraction alone
    would count a gas-filled colon as lung). Computed on every second pixel in-plane (min_body_px counts full-resolution
    pixels)."""
    import numpy as np
    from scipy import ndimage
    sub = data[::2, ::2, :]
    air = np.zeros(sub.shape, bool)
    body_px = np.zeros(sub.shape[2], np.int64)
    for z in range(sub.shape[2]):
        sl = np.asarray(sub[:, :, z], dtype=np.float32) + np.float32(offset)
        body = ndimage.binary_fill_holes(sl > -300)
        body_px[z] = 4 * int(body.sum())
        air[:, :, z] = (sl < -400) & body
    comp, n = ndimage.label(air)
    if n == 0:
        return np.zeros(0, np.int64)
    lungs = comp == int(np.argmax(np.bincount(comp.ravel())[1:])) + 1
    frac = 4 * lungs.sum(axis=(0, 1)) / np.maximum(body_px, 1)
    return np.nonzero((frac >= min_lung) & (body_px >= min_body_px))[0]


def slice_tbad(job: dict) -> tuple[list[dict], dict]:
    """Worker (module level, so it pickles): rewrite the case with its true affine, optional lung floor -> crop z0 (in
    the canonical grid that slice_case uses), then organ_slices.slice_case on the rewritten pair."""
    xy, dz = job["spacing"]
    axes = job["stored_axes"]
    aff = stored_affine(axes, xy, dz)
    with tempfile.TemporaryDirectory(prefix="imagetbad-", dir=tmp_root()) as td:
        try:
            img_p, lab_p, data, _ = write_pair(job["image"], job["label"], aff, Path(td))
        except ValueError as e:
            return [], {f"skip:unreadable_case:{type(e).__name__}": 1, f"unreadable:{job['case']}": 1}
        crop = None
        lf = job.get("lung_floor")
        if lf:
            zs = lung_slices(data, float(job["params"]["hu_offset"]), float(lf["min_lung"]))
            if not len(zs):
                return [], {"skip:no_lung_slice": 1}
            nz = data.shape[2]
            z0 = int(zs.min()) if axes[2] == "S" else nz - 1 - int(zs.max())   # canonical z grows superiorly
            crop = {"x0": 0, "x1": data.shape[0], "y0": 0, "y1": data.shape[1], "z0": z0, "z1": nz - 1}
        del data
        out, stats = slice_case({**job, "image": str(img_p), "label": str(lab_p), **({"crop": crop} if crop else {})})
    if crop:
        stats["lung_floor_cases"] = stats.get("lung_floor_cases", 0) + 1
    return out, stats


def params(ctx: Context) -> dict:
    a = ctx.args
    values = ctx.mask_value_map()
    inv = {v: k for k, v in values.items()}
    rules = {n: f"instances:{int(k)}" for n, k in (a.get("box_instances") or {}).items()}
    rules.update({n: "mask" for n in a.get("mask_only_labels") or []})
    return {"values": {str(k): v for k, v in values.items()}, "intensity": "ct", "hu_offset": float(a["hu_offset"]),
            "ct_windows": [list(w) for w in a["ct_windows"]], "select": "per_class",
            "per_class_slices": int(a.get("per_class_slices", 4)), "max_slices": int(a.get("max_slices", 16)),
            "min_area": int(a.get("min_area", 30)), "min_px_default": int(a.get("min_area", 30)),
            "min_px": {str(inv[n]): int(px) for n, px in (a.get("min_area_overrides") or {}).items()},
            "box_min_area": int(a.get("box_min_area", 16)), "box_rules": rules,
            "regions": {}, "default_region": None, "lateral_pairs": []}


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    root = ctx.raw / a["root"]
    spacing = spacing_table(root / a["spacing_table"])
    if set(spacing) != {int(i) for i in a["case_ids"]}:
        raise AdapterError(f"imagetbad: {a['spacing_table']} patient_index differs from adapter_args.case_ids")
    stored_affine(a["stored_axes"], 1.0, 1.0)            # validates the code before any case is opened
    cases = []
    for img in sorted(root.glob("*_image.nii.gz")):
        m = IMG.match(img.name)
        if not m:
            ctx.stats["skip:unparsed_name"] += 1
            continue
        cid = int(m["id"])
        split = case_split(cid, a)
        if not ctx.usable(split):                       # decided from the id, before any read
            continue
        if f"TBAD_{cid}" in (a.get("exclude_cases") or {}):
            ctx.stats["skip:excluded_case"] += 1        # reviewed defects (adapter_args.exclude_cases), never read
            continue
        lab = root / f"{cid}_label.nii.gz"
        if not lab.exists():
            ctx.stats["skip:no_label_volume"] += 1
            continue
        cases.append((cid, img, lab, split))
    out_dir = ctx.raw / "_derived" / "slices"
    p = params(ctx)
    jobs = [{"image": str(img), "label": str(lab), "case": f"TBAD_{cid}", "out_dir": str(out_dir), "params": p,
             "seed": f"imagetbad::TBAD_{cid}", "lung_floor": a.get("lung_floor"), "spacing": spacing[cid],
             "stored_axes": a["stored_axes"], "meta": (split, cid)} for cid, img, lab, split in sorted(cases)]
    for job, (slices, stats) in run_jobs(jobs, int(a.get("workers", 3)), fn=slice_tbad):
        ctx.stats.update(stats)
        split, cid = job["meta"]
        ctx.stats[f"cases:{split}"] += 1
        rel_case = Path(job["image"]).relative_to(ctx.raw).as_posix()
        for f in slices:
            f = dict(f)
            image = Path(f.pop("image"))
            f.pop("body_part", None)
            f["ct_window"] = f.pop("window")
            yield ctx.record(image, f"{rel_case}#axial{f['z']}", split, group_override=job["case"], **f)
