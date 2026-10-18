"""FLARE22 adapter (registry entry flare22, download_group flare22): generic nifti_seg + the MSD Task07 holdout side.

Layout (verified 2026-10-04): FLARE22Train/images/FLARE22_Tr_0001-0050_0000.nii.gz (float32 HU) and
FLARE22Train/labels/FLARE22_Tr_NNNN.nii.gz (uint16, values 0-13), 50 pairs with identical affines; only the official
training cases are in the record. Slices, label maps, boxes and the case group come from the generic nifti_seg with this
entry's adapter_args (split_from accepts only the FLARE22_Tr_ naming); slices are written to <raw>/_derived/slices/.

Shared scans: every FLARE22 training image is voxel- and affine-identical to exactly one MSD Task07 imagesTr volume
(adapter_args holdout_from.cases; all 50 checked 2026-10-04, no imagesTs file opened). Both registry entries require a
shared case to sit on the same side in both datasets, but core keys the holdout hash by entry, so under each entry's own
key 8 of the 50 scans landed on opposite sides. Here each record keeps its FLARE22 case as group, and its train/holdout
side is the one the msd_task07_pancreas entry gives that scan: that entry's own group_from, download_group/id key and
holdout_frac, read from the registry at run time, so the two always agree. If the MSD volume is on disk its header
(shape, zooms, affine) is checked against the FLARE22 image as a cheap guard on the case map.

Boxes (drop_nested_boxes): nifti_seg gives one box per 8-connected component. The kidney label often leaves the renal
sinus unlabelled with a small island of parenchyma label inside it, which became a tiny box nested in the kidney's own
box (2026-10-04, 977 rendered slices: nested same-label boxes RK 19, LK 19, Liver 10, Pancreas 1). A box lying inside a
larger box of the same label is dropped (count follows); the label map is unchanged. A higher box_min_area would instead
have removed every box from 22 slices with small but real adrenal sections.
"""
from __future__ import annotations

from typing import Iterator

import nibabel as nib
import numpy as np

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.generic import nifti_seg
from data_engine.download import raw_dir
from data_engine.registry.ledger import load_entries


def _inside(b, outer) -> bool:
    return b[0] >= outer[0] and b[1] >= outer[1] and b[0] + b[2] <= outer[0] + outer[2] and b[1] + b[3] <= outer[1] + outer[3]


def drop_nested(rec: dict) -> int:
    """Drop every box lying inside a larger box of the same label (e.g. renal-sinus islands of kidney label inside the
    kidney's own box); masks and labels are unchanged. Returns the number of boxes dropped."""
    boxes, labels = rec["boxes"], rec["box_labels"]
    keep = [i for i, (b, lab) in enumerate(zip(boxes, labels))
            if not any(j != i and labels[j] == lab and boxes[j][2] * boxes[j][3] > b[2] * b[3] and _inside(b, boxes[j])
                       for j in range(len(boxes)))]
    dropped = len(boxes) - len(keep)
    if dropped:
        rec.update(boxes=[boxes[i] for i in keep], box_labels=[labels[i] for i in keep], count=len(keep))
    return dropped


def _same_header(a: str, b: str) -> bool:
    ha, hb = nib.load(a), nib.load(b)
    return (ha.shape[:3] == hb.shape[:3] and np.allclose(ha.header.get_zooms()[:3], hb.header.get_zooms()[:3], atol=1e-4)
            and np.allclose(ha.affine, hb.affine, atol=1e-3))


def iter_records(ctx: Context) -> Iterator[dict]:
    shared = ctx.args["holdout_from"]
    other = load_entries()[shared["entry"]]
    octx = Context(other, raw_dir(other), ctx.work, dict(other.get("adapter_args") or {}))   # only group() / assign()
    cases = shared["cases"]
    side: dict[str, str] = {}
    derived = Context(ctx.entry, ctx.raw, ctx.raw / "_derived", ctx.args, ctx.stats)    # slices -> <raw>/_derived/slices
    for rec in nifti_seg(derived):             # official split decided from the path before any volume is read
        case = rec["group"]
        if case not in cases:
            raise AdapterError(f"flare22: case {case} has no entry in holdout_from.cases")
        if case not in side:
            orel = shared["image"].format(case=cases[case])
            opath = octx.raw / orel
            if opath.exists():
                if not _same_header(str(ctx.raw / rec["relpath"].split("#")[0]), str(opath)):
                    raise AdapterError(f"flare22: {case} header differs from {shared['entry']} {orel}")
                ctx.stats["shared_case:header_ok"] += 1
            else:
                ctx.stats["shared_case:other_not_on_disk"] += 1
            side[case] = octx.assign(octx.group(orel))
            ctx.stats[f"shared_case:own_{ctx.assign(case)}->{side[case]}"] += 1
        rec["split"] = side[case]
        if ctx.args.get("drop_nested_boxes"):
            ctx.stats["dropped_nested_box"] += drop_nested(rec)
        yield rec
