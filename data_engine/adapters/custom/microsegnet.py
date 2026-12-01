"""MicroSegNet micro-ultrasound prostate adapter (registry microsegnet_prostate; download_group microsegnet).

Layout (Zenodo 10475293 Micro_Ultrasound_Prostate_Segmentation_Dataset.zip, members reviewed 2026-12-01, fetch_config
microsegnet.extract): only the official training folder is on disk,
  <raw>/Micro_Ultrasound_Prostate_Segmentation_Dataset/train/micro_ultrasound_scans/microUS_train_NN.nii.gz
  <raw>/Micro_Ultrasound_Prostate_Segmentation_Dataset/train/expert_annotations/expert_annotation_train_NN.nii.gz
for NN = 01-55. test/ (20 patients and every annotator's masks) and train/non_expert_annotations were never extracted,
and this adapter globs only the scans folder above; a scan whose path does not say 'train' is skipped unread
(split_from dir).

Volumes (checked on all 55, 2026-12-01): a scan is a float64 array (1372, 962, Z), Z = 29-45 (2,152 frames in all),
integer values 0-254, header zooms (1, 1, 4): one pseudo-sagittal B-mode frame per index of the third axis (the paper's
sweeps have about 200-300 frames and its annotators contoured 'every four micro-US slices'). The expert mask has the
same shape and affine, uint8 values {0, 1} (1 = prostate). Any other shape, affine or mask value raises (AdapterError), as does a scan without
its mask or a patient count other than adapter_args.expected_patients.

Display: the authors' preprocessing (github.com/mirthAI/MicroSegNet data/preprocessing.py) reads the volumes with
SimpleITK, whose array is (z, y, x), and writes image_array[z] as the PNG; nibabel's array is (x, y, z), so frame k is
data[:, :, k].T: 962 rows x 1372 columns, the probe surface at the bottom and the gland above it, as the authors show it.
The header affine is not applied (its pixel spacing is a placeholder of 1). Grey levels follow the authors' scaling
255 * v / 254 (rounded, uint8).

Frames: per patient, the frames whose expert mask holds at least adapter_args.min_area prostate pixels, thinned to at
most adapter_args.max_frames evenly spaced ones (the promise12 / msd_task05_prostate rule: neighbouring frames of a
sweep are a few degrees apart). Each chosen frame and its 0/1 mask are written once to <raw>/_derived/frames/ and
<raw>/_derived/masks/ (atomic renames, so parallel runs are safe). Box: the gland is one organ, so one box per frame,
around its largest 8-connected mask component; a frame whose mask has further components of at least
adapter_args.box_min_area pixels keeps the box but is marked detection_ok false (counted as
multi_component_frames), so it stays box- and mask-grounded only.

Groups and holdout: one volume per patient; group 'patient_NN', so core's hash (keyed by the download group) keeps
every frame of a man on one side.
"""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Iterator

import nibabel as nib
import numpy as np
from PIL import Image

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.masks import components
from data_engine.guard import assert_not_quarantined

SCAN_RE = re.compile(r"^microUS_train_(\d\d)\.nii\.gz$")
DEFAULT_SCANS = "Micro_Ultrasound_Prostate_Segmentation_Dataset/train/micro_ultrasound_scans/microUS_train_*.nii.gz"
DEFAULT_MASKS = "Micro_Ultrasound_Prostate_Segmentation_Dataset/train/expert_annotations/expert_annotation_train_{nn}.nii.gz"


def _save_png(arr: np.ndarray, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.stem}.{os.getpid()}.tmp.png")
    Image.fromarray(arr).save(tmp)
    os.replace(tmp, dst)


def even_picks(idx: list[int], k: int) -> list[int]:
    """At most k of idx, evenly spaced, the first and last included (k == 1: the middle one)."""
    if len(idx) <= k:
        return list(idx)
    if k == 1:
        return [idx[len(idx) // 2]]
    return [idx[round(j * (len(idx) - 1) / (k - 1))] for j in range(k)]


def frame_u8(vol: np.ndarray, k: int) -> np.ndarray:
    """Frame k as the authors' PNG shows it: (rows, cols) = (y, x), grey 255 * v / 254."""
    return np.clip(np.rint(np.asarray(vol[:, :, k], dtype=np.float64).T * (255.0 / 254.0)), 0, 255).astype(np.uint8)


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    values = ctx.mask_value_map()
    if values != {1: "prostate"}:
        raise AdapterError(f"microsegnet: mask_values must be {{1: prostate}}, got {values}")
    min_area = int(a.get("min_area", 400))
    k_max = int(a.get("max_frames", 12))
    box_min_area = int(a.get("box_min_area", 400))
    scans = ctx.glob(a.get("scans", DEFAULT_SCANS))
    want = a.get("expected_patients")
    if want is not None and len(scans) != int(want):
        raise AdapterError(f"microsegnet: {len(scans)} training scans, expected {want}")
    out = ctx.raw / "_derived"
    for scan in scans:
        rel = scan.relative_to(ctx.raw).as_posix()
        m = SCAN_RE.match(scan.name)
        if not m:
            raise AdapterError(f"microsegnet: unexpected scan name {rel}")
        split = ctx.official_split(rel)                 # 'train' from the folder name, before the volume is opened
        if not ctx.usable(split):
            continue
        nn = m.group(1)
        mask_path = ctx.raw / a.get("masks", DEFAULT_MASKS).format(nn=nn)
        if not mask_path.is_file():
            raise AdapterError(f"microsegnet: no expert mask for {rel}")
        assert_not_quarantined(scan)
        img, msk = nib.load(str(scan)), nib.load(str(mask_path))
        if img.shape != msk.shape or len(img.shape) != 3 or not np.allclose(img.affine, msk.affine, atol=1e-4):
            raise AdapterError(f"microsegnet: {rel}: scan {img.shape} and mask {msk.shape} do not share one grid")
        lab = np.asanyarray(msk.dataobj)
        extra = sorted(set(np.unique(lab).tolist()) - {0, 1})
        if extra:
            raise AdapterError(f"microsegnet: mask of {rel} holds values {extra} outside {{0, 1}}")
        area = (lab > 0).sum(axis=(0, 1))
        idx = [k for k in range(lab.shape[2]) if area[k] >= min_area]
        ctx.stats["patients"] += 1
        ctx.stats["frames_in_volumes"] += int(lab.shape[2])
        ctx.stats["frames_with_prostate"] += len(idx)
        picks = even_picks(idx, k_max)
        vol = np.asanyarray(img.dataobj)
        stem = f"microUS_train_{nn}"
        for k in picks:
            img8 = frame_u8(vol, k)
            lm = np.ascontiguousarray(lab[:, :, k].T).astype(np.uint8)
            comps = components(lm, 1, 1)
            big = components(lm, 1, box_min_area)
            if not big:
                ctx.stats["skip:no_component_for_box"] += 1
                continue
            detection_ok = len(big) == 1
            if len(comps) > 1:
                ctx.stats["frames_with_extra_mask_pieces"] += 1
            if not detection_ok:
                ctx.stats["multi_component_frames"] += 1
            ipath = out / "frames" / f"{stem}_z{k:02d}.png"
            mpath = out / "masks" / f"{stem}_z{k:02d}_mask.png"
            if not ipath.exists():
                _save_png(img8, ipath)
            if not mpath.exists():
                _save_png(lm, mpath)
            h, w = lm.shape
            ctx.stats["frames_written_or_reused"] += 1
            yield ctx.record(ipath, f"{rel}#z{k:02d}", split, group_override=f"patient_{nn}",
                             labels=["prostate"], mask=str(mpath), mask_values={"1": "prostate"},
                             mask_labels=["prostate"], boxes=[[float(t) for t in big[0]]], box_labels=["prostate"],
                             detection_ok=detection_ok, count=None, size=[int(w), int(h)],
                             frame_index=int(k), frames_in_volume=int(lab.shape[2]))
