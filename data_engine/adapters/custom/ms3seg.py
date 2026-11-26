"""MS3SEG adapter (registry ms3seg_brain_wmh; download_group ms3seg).

Layout (verified 2026-11-26; two figshare RARs through data_engine.download, each extracted into <raw>/<archive stem>/ by
fetch_config ms3seg.extract.into_stem):
  MS_100_patient_registered/MS_100_patient_registered/<NNN>/<NNN>_FLAIR.nii.gz, <NNN>_T1WI_reg.nii.gz, <NNN>_T2WI_reg.nii.gz
      (plus <NNN>_FLAIR_brain.nii.gz and <NNN>_brain_mask.nii.gz, not used) for NNN 001-100: axial volumes 256 x 256 x 18-20,
      0.898 mm pixels, 6.0-8.1 mm slices, header L-A-S; T1 and T2 share the FLAIR grid (co-registered to it, descriptor
      Preprocessing step 3), checked on all 100.
  MS_100_patient_masks/MS_100_patient_masks/{Vent,nWMH,abWMH}_Masks/<NNN>/<NNN>_<kind>_Mask.nii.gz: three binary masks per
      patient on the FLAIR grid (int16 with scl_slope/inter: Vent 0/1, nWMH and abWMH 0/255). They are the descriptor's
      tri-mask (Table 4: 1 ventricles, 2 normal WMH, 3 abnormal WMH) as separate files; every patient has all three
      non-empty. adapter_args.mask_files maps each file kind to its Table 4 value.
Label map: built per patient on the FLAIR grid (value = the kind's Table 4 value); a voxel inside two masks is left
unlabelled (2026-11-26: 238 such voxels in 19 patients, of about 896,000 labelled voxels) and counted. The map is written
once to <raw>/_derived/labels/<NNN>_<sequence>.nii.gz with the classes that sequence shows (adapter_args.sequence_labels):
all three on FLAIR (where they were drawn) and T2; only Ventricles on T1, where white matter hyperintensities are not
visible (contact-sheet review 2026-11-26: the outlined lesions are iso- or barely hypointense on T1).
Splits: no official split, so every patient is official 'train'. Group: the patient number NNN; holdout by core's group
hash under download_group ms3seg (all sequences and slices of a patient stay together).
Slices (organ_slices, select 'even'): up to max_slices axial slices evenly spaced over the slices with >= min_area
labelled px; pieces of a class under mask_min_px px are erased; one box per remaining piece (components); detection_ok
with 1..10 boxes (abnormal WMH often has more: such slices stay mask- and box-grounded only). MRI window: one percentile
window per volume. Axial slices in radiological display.
"""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Iterator

import numpy as np

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.custom.organ_slices import run_jobs
from data_engine.guard import assert_not_quarantined

PID = re.compile(r"^\d{3}$")


def read_mask(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """(bool mask, affine) of one binary MS3SEG mask (two stored values: 0 and one positive value)."""
    import nibabel as nib
    im = nib.load(str(path))
    a = np.asanyarray(im.dataobj)
    u = np.unique(np.round(a, 4))
    if len(u) > 2 or u[0] != 0 or (len(u) == 2 and u[1] <= 0.5):
        raise AdapterError(f"ms3seg: {path.name} is not a binary mask (values {u[:6].tolist()})")
    return a > 0.5, im.affine


def build_label_map(masks: dict[int, np.ndarray]) -> tuple[np.ndarray, int]:
    """uint8 label map from {value: bool mask}; voxels in two or more masks stay 0. Returns (map, ambiguous voxels)."""
    shape = next(iter(masks.values())).shape
    count = np.zeros(shape, np.uint8)
    lab = np.zeros(shape, np.uint8)
    for v, mk in masks.items():
        count += mk
        lab[mk] = v
    amb = count > 1
    lab[amb] = 0
    return lab, int(amb.sum())


def _save(arr: np.ndarray, affine: np.ndarray, path: Path) -> None:
    import nibabel as nib
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp.nii.gz")
    nib.save(nib.Nifti1Image(arr, affine), str(tmp))
    os.replace(tmp, path)


def params(ctx: Context, values: dict[int, str]) -> dict:
    a = ctx.args
    return {"values": {str(k): v for k, v in values.items()}, "intensity": "mri", "select": "even",
            "max_slices": int(a.get("max_slices", 12)), "min_area": int(a.get("min_area", 10)),
            "min_px_default": int(a.get("mask_min_px", a.get("box_min_area", 9))),
            "box_min_area": int(a.get("box_min_area", 9)), "max_boxes": int(a.get("max_boxes", 10)),
            "box_rules": {v: "components" for v in values.values()}, "regions": {}, "default_region": None,
            "require_region": False, "lateral_pairs": [],
            "mri_percentiles": [list(map(float, x)) for x in a.get("mri_percentiles", [[0.0, 1.0], [99.0, 99.9]])]}


def iter_records(ctx: Context) -> Iterator[dict]:
    import nibabel as nib
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    images = ctx.raw / a["images_root"]
    masks_root = ctx.raw / a["masks_root"]
    values = ctx.mask_value_map()
    inv = {v: k for k, v in values.items()}
    kinds = {str(k): int(v) for k, v in a["mask_files"].items()}            # file kind -> label value
    if set(kinds.values()) != set(values):
        raise AdapterError("ms3seg: mask_files and mask_values cover different values")
    seq_files = a["sequences"]                                               # sequence -> file suffix
    seq_labels = {s: [inv[n] for n in names] for s, names in (a.get("sequence_labels") or {}).items()}
    derived = ctx.raw / "_derived" / "labels"
    jobs = []
    for d in sorted(images.iterdir()):
        if not (d.is_dir() and PID.match(d.name)):
            continue
        pid = d.name
        split = ctx.official_split(pid)                     # no official split: 'train'
        if not ctx.usable(split):
            continue
        flair = nib.load(str(d / f"{pid}_{seq_files['FLAIR']}"))
        masks = {}
        for kind, v in kinds.items():
            mk, aff = read_mask(masks_root / f"{kind}_Masks" / pid / f"{pid}_{kind}_Mask.nii.gz")
            if mk.shape != flair.shape or not np.allclose(aff, flair.affine, atol=1e-3):
                raise AdapterError(f"ms3seg: {pid} {kind} mask is not on the FLAIR grid")
            masks[v] = mk
        lab, amb = build_label_map(masks)
        ctx.stats["ambiguous_voxels_unlabelled"] += amb
        ctx.stats["patients_with_ambiguous_voxels"] += int(amb > 0)
        for seq, suffix in seq_files.items():
            img = d / f"{pid}_{suffix}"
            keep = seq_labels.get(seq, sorted(values))
            hdr = nib.load(str(img))
            if hdr.shape != flair.shape or not np.allclose(hdr.affine, flair.affine, atol=1e-3):
                raise AdapterError(f"ms3seg: {img.name} is not on the FLAIR grid")
            lab_seq = np.where(np.isin(lab, keep), lab, 0).astype(np.uint8)
            lab_path = derived / f"{pid}_{seq}.nii.gz"
            _save(lab_seq, flair.affine, lab_path)
            jobs.append({"image": str(img), "label": str(lab_path), "case": f"{pid}_{seq}", "pid": pid, "seq": seq,
                         "split": split, "out_dir": str(ctx.raw / "_derived" / "slices"),
                         "params": params(ctx, {k: values[k] for k in keep}), "seed": f"ms3seg::{pid}::{seq}"})
    for job, (slices, stats) in run_jobs(jobs, int(a.get("workers", 4))):
        ctx.stats.update(stats)
        ctx.stats[f"cases:{job['seq']}"] += 1
        rel_case = Path(job["image"]).relative_to(ctx.raw).as_posix()
        for f in slices:
            f = dict(f)
            image = Path(f.pop("image"))
            f.pop("body_part", None)
            f["mri_window"] = f.pop("window")
            yield ctx.record(image, f"{rel_case}#axial{f['z']}", job["split"], group_override=job["pid"],
                             sequence=job["seq"], **f)
