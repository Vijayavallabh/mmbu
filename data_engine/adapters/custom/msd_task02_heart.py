"""MSD Task02_Heart adapter (registry entry msd_task02_heart, download_group msd_task02_heart).

Layout (verified 2026-10-04): Task02_Heart/imagesTr/la_NNN.nii.gz holds 20 3D float32 MRI volumes (320 x 320 x
90-130 voxels of 1.25 x 1.25 x 1.37 mm) and labelsTr/la_NNN.nii.gz their uint8 label maps (0 background, 1 left
atrium; dataset.json 'labels'). imagesTs/ holds the 10 unlabelled official test volumes. split_map sends them to
'test', so they are skipped by path and never opened. The la_* glob skips the macOS '._*' members.

Orientation: every header is a bare diagonal scaling (qform = sform = diag(1.25, 1.25, 1.37), zero offset), so
nibabel reads the voxel axes as R, A, S. The anatomy disagrees. Slices across the third axis are sagittal (head
up, spine posterior, aortic arch in plane). On reslices across the second axis the descending aorta lies left of
the spine and the cardiac apex points left at low third-axis index. So the voxel axes point anterior, superior and
right (adapter_args.voxel_axes 'ASR'; checked on all 20 training volumes, 2026-10-04). Each usable case is written
once to <raw>/_derived/reoriented/<source relpath> with unchanged voxels and an affine that encodes this mapping.
The generic nifti_seg then cuts true axial slices in radiological display (anterior up, patient right on the
viewer's left), as the registry question context says. The scan slab covers only 12-18 cm left-right, so axial
slices are tall and narrow.

Duplicate scan: imagesTr/la_005 and imagesTr/la_026 are byte-identical (sha256 b7788f02...), with different label
maps (Dice 0.93). Cases in adapter_args.exclude_cases (la_026) are skipped before any of their files is read. One
scan therefore never counts as two cases, which could otherwise fall on both sides of the train/holdout split.

Boxes: the left atrium is one structure, but on some slices near its roof the label splits into the atrial body
plus pulmonary-vein or appendage fragments. Each slice keeps one box, around its largest component. A slice whose
second-largest component (>= box_min_area) reaches box_max_second_ratio of the largest gets no box: it stays a
mask-only record, because the slice has no single atrium box. Records keep the source relpath
('Task02_Heart/imagesTr/la_NNN.nii.gz#axial<index>') and group by the source volume.
"""
from __future__ import annotations

import glob
import os
from typing import Iterator

import nibabel as nib
import numpy as np
from PIL import Image
from scipy import ndimage

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.generic import _pair_path, nifti_seg
from data_engine.adapters.masks import EIGHT

WORLD = {"R": (0, 1.0), "L": (0, -1.0), "A": (1, 1.0), "P": (1, -1.0), "S": (2, 1.0), "I": (2, -1.0)}


def corrected_affine(codes: str, zooms) -> np.ndarray:
    """Voxel-axis direction codes (one per voxel axis, e.g. 'ASR') + voxel sizes -> RAS+ affine, zero offset."""
    if len(codes) != 3 or sorted(WORLD[c][0] for c in codes) != [0, 1, 2]:
        raise AdapterError(f"voxel_axes {codes!r} must name each world axis exactly once")
    aff = np.eye(4)
    aff[:3, :3] = 0.0
    for v, c in enumerate(codes):
        w, sign = WORLD[c]
        aff[w, v] = sign * float(zooms[v])
    return aff


def _reoriented(ctx: Context, rel: str, codes: str) -> str:
    """Write <raw>/_derived/reoriented/<rel> (same voxels, corrected affine) once; return its relpath."""
    out_rel = f"_derived/reoriented/{rel}"
    dst = ctx.raw / out_rel
    if not dst.exists():
        src = nib.load(str(ctx.raw / rel))
        img = nib.Nifti1Image(np.asanyarray(src.dataobj), corrected_affine(codes, src.header.get_zooms()[:3]))
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(f".tmp{os.getpid()}_{dst.name}")
        nib.save(img, str(tmp))
        tmp.replace(dst)
    return out_rel


def _one_box(rec: dict, min_area: int, max_ratio: float) -> None:
    """Keep the largest component's box; drop all boxes when the slice has two comparable components."""
    if len(rec["boxes"]) > 1:
        lm = np.asarray(Image.open(rec["mask"])).astype(np.int64)
        values = [int(v) for v in rec["mask_values"]]
        lab, _ = ndimage.label(np.isin(lm, values), structure=EIGHT)
        areas = sorted((a for a in np.bincount(lab.ravel())[1:] if a >= min_area), reverse=True)
        keep = 1 if len(areas) < 2 or areas[1] < max_ratio * areas[0] else 0
        rec["boxes"], rec["box_labels"] = rec["boxes"][:keep], rec["box_labels"][:keep]
    rec["count"] = None                  # a per-slice component count is not an object count


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    codes = a["voxel_axes"]
    excluded = set(a.get("exclude_cases") or [])
    box_min_area = int(a.get("box_min_area", 16))
    max_ratio = float(a.get("box_max_second_ratio", 0.5))
    work = ctx.raw / "_derived"
    for img in ctx.glob(a["images"]):
        rel = img.relative_to(ctx.raw).as_posix()
        if not ctx.usable(ctx.official_split(rel)):                  # imagesTs -> test: skipped unread
            continue
        if img.name.split(".")[0] in excluded:
            ctx.stats["skip:excluded_case"] += 1
            continue
        lab_rel = _pair_path(rel, a.get("label_pair") or {})
        if not (ctx.raw / lab_rel).exists():
            ctx.stats["skip:no_label_volume"] += 1
            continue
        fixed = _reoriented(ctx, rel, codes)
        _reoriented(ctx, lab_rel, codes)
        group = ctx.group(rel)
        one = Context(ctx.entry, ctx.raw, work, {**a, "images": glob.escape(fixed)}, ctx.stats)
        for rec in nifti_seg(one):
            rec["relpath"] = rel + rec["relpath"][len(fixed):]        # '<source relpath>#axial<index>'
            rec["group"], rec["split"] = group, ctx.assign(group)
            _one_box(rec, box_min_area, max_ratio)
            if not rec["boxes"]:
                ctx.stats["slices_without_box:ambiguous_components"] += 1
            yield rec
