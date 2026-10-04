"""MSD Task04_Hippocampus adapter (registry entry msd_task04_hippocampus, download_group msd_task04_hippocampus).

Layout (verified 2026-10-04): Task04_Hippocampus/imagesTr/hippocampus_NNN.nii.gz holds 260 3D crops (1 mm isotropic,
identity affine, 31-43 x 40-59 x 24-47 voxels; 205 float32, 55 uint8) and labelsTr/ the matching label maps, with values
{0, 1 Anterior, 2 Posterior} in every case. imagesTs/ holds the 130 unlabelled official test volumes; the images*/ glob
lists them only so that split_map sends them to 'test' and they are skipped by path, never opened. macOS '._*' members
do not match hippocampus_*.
Orientation: the identity affine reads as RAS. In all 260 training cases the Anterior (head) centroid lies 13.6-22.7
voxels further along axis 1 than the Posterior (body + tail) centroid and 1-12 voxels lower along axis 2 (the tail
rises), so axes 1 and 2 really are anterior and superior and nifti_seg's display (superior up, sagittal anterior left)
holds.
The crops are tiny, so the generic nifti_seg writes native slices (24-59 px a side) to <raw>/_derived/native/, and each
slice and its label map are then upsampled by one integer factor (image bicubic; label map nearest, i.e. pixel
replication, so components and boxes scale exactly) to reach upsample_min_side px on the short side without passing
upsample_max_side px on the long side, and written to <raw>/_derived/slices/. The record's image, mask, boxes and size
refer to the upsampled frame; the group stays the case volume.
"""
from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Iterator

from PIL import Image

from data_engine.adapters.core import Context
from data_engine.adapters.generic import nifti_seg


def _factor(w: int, h: int, min_side: int, max_side: int) -> int:
    return max(1, min(math.ceil(min_side / min(w, h)), max_side // max(w, h)))


def _save(img: Image.Image, path: Path) -> None:
    tmp = path.with_name(f"{path.stem}.{os.getpid()}.tmp.png")
    img.save(tmp)
    tmp.replace(path)


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    min_side, max_side = int(a.get("upsample_min_side", 224)), int(a.get("upsample_max_side", 512))
    out = ctx.raw / "_derived" / "slices"
    out.mkdir(parents=True, exist_ok=True)
    native = Context(ctx.entry, ctx.raw, ctx.raw / "_derived" / "native", a, ctx.stats)
    for rec in nifti_seg(native):              # split decided from the path (imagesTs -> test) before any volume is read
        w, h = rec["size"]
        s = _factor(w, h, min_side, max_side)
        ipath, mpath = out / Path(rec["image"]).name, out / Path(rec["mask"]).name
        with Image.open(rec["image"]) as im:
            _save(im.resize((w * s, h * s), Image.BICUBIC), ipath)
        with Image.open(rec["mask"]) as m:
            _save(m.resize((w * s, h * s), Image.NEAREST), mpath)
        rec.update(image=str(ipath), mask=str(mpath), size=[w * s, h * s],
                   boxes=[[float(v * s) for v in b] for b in rec["boxes"]])
        ctx.stats[f"upsample_x{s}"] += 1
        yield rec
