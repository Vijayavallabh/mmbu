"""MSD Task10_Colon adapter (registry entry msd_task10_colon, download_group msd_task10_colon).

Layout (verified 2026-10-04, re-checked 2026-10-11): Task10_Colon/imagesTr/colon_NNN.nii.gz holds the 126 training
volumes listed in dataset.json 'training': 3D float32 portal venous CT in Hounsfield units, 512 x 512 x 37-729 voxels,
in-plane 0.54-0.98 mm (square pixels), slices 1.25-7.5 mm. labelsTr/ holds their label maps, stored as float32 but
holding exactly {0.0, 1.0} (0 background, 1 'colon cancer primaries', per dataset.json 'labels'), so the generic int
cast is lossless. imagesTs/ holds the 64 unlabelled official test volumes. split_map sends that whole folder to 'test',
so those volumes are skipped by path and never opened. The colon_* glob skips the macOS '._*' twin of every volume.
The headers are diagonal RAS, so the generic nifti_seg orientation (radiological display) holds.

The generic nifti_seg cuts the axial slices and writes them, with their label maps, to <raw>/_derived/slices/. It
then boxes every 8-connected tumour component of >= box_min_area px. The label is the primary tumour of a patient
undergoing resection of primary colon cancer (arXiv 1902.09063). It is one 3D lesion (26-connected) in 119 of the 126
training cases, and the other 7 add only a second component of 1-281 voxels. Yet on 141 of the 1,128 selected slices
the label falls into 2-3 pieces of >= 16 px, 2-62 px from the largest piece. On 140 of them every piece belongs to the
same 3D lesion: flecks beside the main mass, the bowel wall on both sides of the lumen of an annular tumour, or, on a
few slices, two limbs of one looping segment (colon_012, colon_027). The other one is colon_162 slice 28, where a
66-voxel second component lies 6 px from the tumour on its first slice and reads as the same tumour. So no selected
slice shows two distinct tumours. Separate boxes would count one tumour as 2-3 objects, against the detection rule
that boxes never exceed the true instance count (docs/compliance.md section 7). They would also put grounded boxes on
flecks as small as 22 px. Each record therefore gets ONE box, the union of its component boxes, with count 1. Mask,
mask_values and mask_labels are unchanged. Records keep the generic relpath
('Task10_Colon/imagesTr/colon_NNN.nii.gz#axial<index>') and are grouped by their source case volume.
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
            ctx.stats["boxes_merged:split_tumour_section"] += 1
        rec["count"] = len(rec["boxes"])
        yield rec
