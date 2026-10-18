"""MSD Task08_HepaticVessel adapter (registry entry msd_task08_hepaticvessel, download_group msd_task08_hepaticvessel).

Layout (verified 2026-10-04): Task08_HepaticVessel/imagesTr/hepaticvessel_NNN.nii.gz holds 303 3D float32 portal venous
CT volumes in Hounsfield units (512 x 512 x 24-181 voxels, in-plane 0.57-0.98 mm, slices 0.8-8 mm), and labelsTr/ holds
their uint8 label maps (0 background, 1 Vessel, 2 Tumour, per dataset.json 'labels'). Both classes occur in every case.
imagesTs/ holds the 140 unlabelled official test volumes: dataset.json lists 139, but numTest says 140. split_map sends
the whole folder to 'test', so those volumes are skipped by path and never opened. The hepaticvessel_* glob skips the
macOS '._*' members.

Orientation: the headers are diagonal RAS. Rendered axial slices show the liver on the viewer's left, the stomach and
spleen on the right and the spine at the bottom (radiological display), so the generic nifti_seg orientation holds.

The generic nifti_seg cuts the axial slices and writes them, with their label maps, to <raw>/_derived/slices/. Vessel
labels are thin tubular trees. On an axial slice they break into many small cross-sections, a median of 4 components
of >= 16 px per slice and more than 10 on 5% of slices, so their component boxes are not object boxes. The registry says
detection and box rows use the Tumour label and Vessel belongs in mask-grounded rows. Each record therefore keeps only
the boxes of the classes in adapter_args.box_classes (Tumour). The label map, mask_values and mask_labels keep both
classes. A slice without a Tumour component of >= box_min_area px becomes a mask-only record. count is cleared,
because a per-slice component count is not a tumour count. Records keep the generic relpath
('Task08_HepaticVessel/imagesTr/hepaticvessel_NNN.nii.gz#axial<index>') and are grouped by their source case volume.

Visible classes: nifti_seg counts a class as present when a single pixel of it lies on the slice, but a slice qualifies
on the vessel + tumour total (min_area). On 1.4% of the selected slices the Vessel label covers fewer than 16 px (1-15 px
of a vessel tip next to a tumour), which a mask overlay cannot show. A class therefore stays in mask_values, mask_labels
and labels only when it covers >= adapter_args.mask_min_px pixels of the slice's label map (the PNG itself is unchanged;
pixels of a dropped class are simply not referenced, as in nlm_malaria_thin_pf_smears). Its boxes go too. A slice left
without a visible class is skipped (stats: skip:no_visible_class).
"""
from __future__ import annotations

from typing import Iterator

import numpy as np
from PIL import Image

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.generic import nifti_seg


def _visible_values(rec: dict, min_px: int) -> dict[str, str]:
    """mask_values restricted to the classes that cover >= min_px pixels of the record's label map."""
    with Image.open(rec["mask"]) as m:
        counts = np.bincount(np.asarray(m).ravel())
    return {v: lab for v, lab in (rec["mask_values"] or {}).items() if int(v) < len(counts) and counts[int(v)] >= min_px}


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    keep = set(a.get("box_classes") or [])
    unknown = keep - set(ctx.mask_value_map().values())
    if not keep or unknown:
        raise AdapterError(f"box_classes must name mask_values classes; got {sorted(keep)} (unknown: {sorted(unknown)})")
    min_px = int(a.get("mask_min_px", 1))
    one = Context(ctx.entry, ctx.raw, ctx.raw / "_derived", a, ctx.stats)
    for rec in nifti_seg(one):              # split decided from the path (imagesTs -> test) before any volume is read
        visible = _visible_values(rec, min_px)
        for lab in sorted(set(rec["mask_values"].values()) - set(visible.values())):
            ctx.stats[f"class_dropped_below_mask_min_px:{lab}"] += 1
        if not visible:
            ctx.stats["skip:no_visible_class"] += 1
            continue
        labels = sorted(set(visible.values()))
        pairs = [(b, lab) for b, lab in zip(rec["boxes"], rec["box_labels"]) if lab in keep and lab in labels]
        ctx.stats["boxes_dropped:not_box_class"] += len(rec["boxes"]) - len(pairs)
        rec.update(mask_values=visible, mask_labels=labels, labels=labels,
                   boxes=[b for b, _ in pairs], box_labels=[lab for _, lab in pairs], count=None)
        if not rec["boxes"]:
            ctx.stats["mask_only_slices"] += 1
        yield rec
