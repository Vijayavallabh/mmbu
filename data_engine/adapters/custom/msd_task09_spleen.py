"""MSD Task09_Spleen adapter (registry entry msd_task09_spleen, download_group msd_task09_spleen).

Layout (verified 2026-10-04): Task09_Spleen/imagesTr/spleen_N.nii.gz holds the 41 training volumes listed in
dataset.json 'training': 3D float32 portal venous CT in Hounsfield units, 512 x 512 x 31-168 voxels, in-plane
0.61-0.98 mm, slices 1.5-8 mm. labelsTr/ holds their uint8 label maps (0 background, 1 spleen, per dataset.json
'labels'). imagesTs/ holds the 20 unlabelled official test volumes. split_map sends that whole folder to 'test', so
those volumes are skipped by path and never opened. The spleen_* glob skips the macOS '._*' twin of every volume.
The headers are diagonal RAS, so the generic nifti_seg orientation (radiological display) holds.

The generic nifti_seg cuts the axial slices and writes them, with their label maps, to <raw>/_derived/slices/. It
then boxes every 8-connected spleen component of >= box_min_area px. The spleen is a single organ: it is one 3D
component in every training case (spleen_17 adds only a 3-voxel speck, on a slice that is never selected). Even so,
on 6 of the 485 selected slices its section breaks into 2-5 pieces 1-7 px apart: a lobule cut off by a cleft, or a
thin pole tip fragmented by partial volume. The registry asks for one spleen box per slice, and separate boxes would
count one organ as several objects. Each record therefore gets ONE box, the union of its component boxes, with
count 1. Mask, mask_values and mask_labels are unchanged. Records keep the generic relpath
('Task09_Spleen/imagesTr/spleen_N.nii.gz#axial<index>') and are grouped by their source case volume.
"""
from __future__ import annotations

from typing import Iterator

from data_engine.adapters.core import Context
from data_engine.adapters.generic import nifti_seg


def iter_records(ctx: Context) -> Iterator[dict]:
    one = Context(ctx.entry, ctx.raw, ctx.raw / "_derived", ctx.args, ctx.stats)
    for rec in nifti_seg(one):              # split decided from the path (imagesTs -> test) before any volume is read
        boxes = rec["boxes"]
        if len(boxes) > 1:
            x0, y0 = min(b[0] for b in boxes), min(b[1] for b in boxes)
            x1, y1 = max(b[0] + b[2] for b in boxes), max(b[1] + b[3] for b in boxes)
            rec["boxes"], rec["box_labels"] = [[x0, y0, x1 - x0, y1 - y0]], rec["box_labels"][:1]
            ctx.stats["boxes_merged:split_spleen_section"] += 1
        rec["count"] = len(rec["boxes"])
        yield rec
