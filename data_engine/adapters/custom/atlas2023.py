"""ATLAS 2023 adapter (registry entry atlas2023_liver_tumor, download_group atlas2023).

Layout (intake 2026-12-13, worktree w2u-atlas2023; fetch_config atlas2023 MEMBER REVIEW): the user's
atlas-train-dataset-1.0.1.zip extracts to atlas-train-dataset-1.0.1/train/imagesTr/im<N>.nii.gz, 60 T1-weighted liver
MRI volumes (N = 0-59, uint16 or int16, 44-136 axial slices), and labelsTr/lb<N>.nii.gz, their uint8 label maps on the
same grid: 0 background, 1 liver, 2 tumour (train/dataset.json 'labels'; np.unique gives {0, 1, 2} in all 60). One
volume per patient (patient_info_train.json keys '0'-'59'), so the volume is the group. The archive holds no test set;
split_map would still send an imagesTs volume to 'test' before it is opened.

Orientation: every header is LPS (qform_code 1, sform_code 0). nibabel's as_closest_canonical flips x and y to RAS, and
the generic nifti_seg display puts the patient's right on the viewer's left with anterior up. On the mid-liver axial
slice of every volume the liver centroid lies 5.5-87.4 mm toward the patient's right of the body centroid
(adapter_args.orientation_evidence).

Rules: those of data_engine/adapters/custom/msd_task03_liver.py, run unchanged on the generic nifti_seg slices (that
module's docstring): every 8-connected component under adapter_args.speck_area px takes the most common value of its
one-pixel ring, so a tumour speck inside liver becomes liver, a liver island inside a tumour becomes tumour (the release
counts necrosis inside a tumour as tumour) and an isolated speck is erased; at most one liver box per slice, around the
largest liver component and only when that box holds at least 1 - adapter_args.liver_max_outside_frac of the slice's
liver pixels (adapter_args.single_box_classes); every tumour component of >= box_min_area px keeps its box; count is
cleared. Slices and label maps are written to <raw>/_derived/slices/. ATLAS has no repeat scans, so subject_groups is
not used.
"""
from __future__ import annotations

from typing import Iterator

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.custom.msd_task03_liver import iter_records as _liver_slice_records


def iter_records(ctx: Context) -> Iterator[dict]:
    if ctx.args.get("subject_groups"):
        raise AdapterError("atlas2023: one volume per patient; subject_groups is not used")
    yield from _liver_slice_records(ctx)
