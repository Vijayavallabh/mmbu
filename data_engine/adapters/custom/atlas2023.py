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

Excluded volumes (data-quality filter, coordinator decision 2026-12-13): adapter_args.exclude_volumes {ids, reason,
evidence} lists volumes by id, the image file name without '.nii.gz' (e.g. 'im29'). A listed volume is skipped before
any of its files (image or label map) is opened, so it yields no record, and every skipped volume is counted in the
adapter stats as 'drop:excluded_volume'. Every id must name a volume of the release (a volume the `images` glob finds)
and reason and evidence must be stated; otherwise the adapter stops before it yields anything, so a typo or a missing
volume never passes as a silent no-op. This is not an evaluation-overlap list: those go to the registry's
training_exclude, which package/model_card.py describes as evaluation-overlap lists only. The holdout draw is per volume
(the group), so leaving volumes out changes no other volume's side of the split.
"""
from __future__ import annotations

import glob
from typing import Iterator

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.custom.msd_task03_liver import iter_records as _liver_slice_records

EXCLUDE_KEYS = ("ids", "reason", "evidence")


def volume_id(name: str) -> str:
    """'im29.nii.gz' (or a path ending in it) -> 'im29'."""
    return name.rsplit("/", 1)[-1].split(".", 1)[0]


def excluded_volumes(args: dict) -> set[str]:
    """adapter_args.exclude_volumes -> the set of listed volume ids (empty when the key is absent). Stops on a malformed
    block: unknown keys, no ids, a repeated or empty id, or no reason or evidence."""
    block = args.get("exclude_volumes")
    if block is None:
        return set()
    if not isinstance(block, dict) or set(block) != set(EXCLUDE_KEYS):
        raise AdapterError(f"atlas2023: exclude_volumes must be a mapping with exactly the keys {list(EXCLUDE_KEYS)}")
    ids = block["ids"]
    if not isinstance(ids, list) or not ids or not all(isinstance(i, str) and i.strip() == i and i for i in ids):
        raise AdapterError("atlas2023: exclude_volumes.ids must be a non-empty list of volume ids such as 'im29'")
    if len(set(ids)) != len(ids):
        raise AdapterError(f"atlas2023: exclude_volumes.ids repeats an id: {ids}")
    for k in ("reason", "evidence"):
        if not isinstance(block[k], str) or not block[k].strip():
            raise AdapterError(f"atlas2023: exclude_volumes.{k} must state why the volumes are left out")
    return set(ids)


def iter_records(ctx: Context) -> Iterator[dict]:
    if ctx.args.get("subject_groups"):
        raise AdapterError("atlas2023: one volume per patient; subject_groups is not used")
    excluded = excluded_volumes(ctx.args)
    if not excluded:
        yield from _liver_slice_records(ctx)
        return
    volumes = ctx.glob(ctx.args["images"])
    unknown = sorted(excluded - {volume_id(p.name) for p in volumes})
    if unknown:
        raise AdapterError(f"atlas2023: exclude_volumes ids name no volume of the release ({ctx.args['images']}): "
                           f"{unknown}")
    for p in volumes:                     # sorted, as the generic adapter's own glob: the records keep their order
        if volume_id(p.name) in excluded:
            ctx.stats["drop:excluded_volume"] += 1      # skipped before its image or label map is opened
            continue
        one = {**ctx.args, "images": glob.escape(p.relative_to(ctx.raw).as_posix())}   # this volume alone
        yield from _liver_slice_records(Context(ctx.entry, ctx.raw, ctx.work, one, ctx.stats))
