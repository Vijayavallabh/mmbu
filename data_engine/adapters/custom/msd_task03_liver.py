"""MSD Task03_Liver adapter (registry entry msd_task03_liver, download_group msd_task03_liver).

Layout (verified 2026-10-04): Task03_Liver/imagesTr/liver_N.nii.gz holds 131 3D float32 portal-venous CT volumes in
Hounsfield units, and labelsTr/liver_N.nii.gz holds their uint8 label maps: 0 background, 1 liver, 2 cancer
(dataset.json 'labels', the registry natives verbatim). imagesTs/ holds the 70 unlabelled official test volumes.
split_map sends them to 'test', so they are skipped by path and never opened. The liver_* glob skips the macOS '._*'
twin of every volume.

Orientation: headers are diagonal RAS with positive spacing. On the mid-liver axial slice of every training case, the
liver lies on the patient's right (+x) and the midline bone (spine) lies posterior to the body centroid (re-checked on
all 131 cases 2026-10-11; see adapter_args.orientation_evidence). So the generic nifti_seg display holds: axial
slices, liver on the viewer's left, spine down.

The generic nifti_seg cuts the axial slices and writes them, with their label maps, to <raw>/_derived/slices/.
Specks: every 8-connected component under adapter_args.speck_area px takes the most common value of its one-pixel ring
(background when the ring is mostly background), the label map file is rewritten, and mask, labels and boxes are
recomputed. So every listed label is visible and boxed (as in amos22, prostatex_seg_zones and chaos), and an embedded
speck merges into the region around it instead of leaving a hole that a contour overlay would draw as a ring. On the
1,572 selected slices (2026-10-11), 8 slices listed 'cancer' for only 4-13 px; of the sub-16 px components, 88 of 89
cancer specks lay inside liver, and 494 of 1,159 liver specks were islands inside tumour.
The registry boxes are 'tumour components or the liver'. A tumour cross-section is one lesion, so each cancer component
of >= box_min_area px keeps its box. The liver is one organ, so a slice keeps at most one liver box, around its largest
liver component, and only when that box holds at least 1 - adapter_args.liver_max_outside_frac of the slice's liver
pixels. Otherwise the slice has no single liver box and gets none: two lobes cut apart at the dome or the inferior tip,
a left lobe reaching across the midline, or parenchyma split by a large tumour. Such a slice stays mask-grounded for
the liver and keeps its cancer boxes. A union box was rejected: where two liver slivers flank a large exophytic tumour
(liver_39 axial 52) it would coincide with the cancer box. This coverage rule (2026-10-11) replaced a rule that
dropped the liver box only when the second-largest component reached half the largest. That rule let a box leave out
up to 41% of the slice's liver (67 slices over 10%, 21 over 20%; liver_70 axial 298 lost the whole left lobe, liver_104
axial 448 the left dome). The classes in adapter_args.single_box_classes get this one-box rule. count is cleared,
because a per-slice component count is not an object count. Records keep the generic relpath
('Task03_Liver/imagesTr/liver_N.nii.gz#axial<index>').

Groups (split.group_key case_id): LiTS mixes pre- and post-therapy scans, and several training volumes are repeat
scans of one patient (checked 2026-10-11: same bony anatomy after alignment, same body habitus and the same lesions at
the same sites; see adapter_args.subject_rule). adapter_args.subject_groups lists them. Every record of such a group
takes the volume relpath of the group's first case as its group key, so a patient's scans share one side of the
train/holdout split and a decontamination hit drops them all. Every other case is grouped by its own volume
(group_from: image).
"""
from __future__ import annotations

from typing import Iterator

import numpy as np
from PIL import Image
from scipy import ndimage

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.generic import _mask_record_fields, nifti_seg
from data_engine.adapters.masks import EIGHT


def _absorb_specks(lm: np.ndarray, values: list[int], speck_area: int, passes: int = 4) -> tuple[np.ndarray, int]:
    """Each 8-connected component smaller than speck_area px takes the most common value of its one-pixel ring
    (background when the ring is mostly background). An embedded speck thus merges into the region around it without
    leaving a hole, and an isolated one is erased. Repeats while specks remain (at most `passes` times).
    Returns (label map, specks absorbed)."""
    out, n = lm, 0
    for _ in range(passes):
        changed = False
        for v in values:
            comp, k = ndimage.label(out == v, structure=EIGHT)
            if not k:
                continue
            sizes = np.bincount(comp.ravel())
            for i, sl in enumerate(ndimage.find_objects(comp), start=1):
                if sl is None or sizes[i] >= speck_area:
                    continue
                win = tuple(slice(max(0, s.start - 1), s.stop + 1) for s in sl)
                sp = comp[win] == i
                ring = ndimage.binary_dilation(sp, EIGHT) & ~sp
                if out is lm:
                    out = lm.copy()
                vals = out[win][ring]
                out[win][sp] = int(np.bincount(vals).argmax()) if vals.size else 0
                n += 1
                changed = True
        if not changed:
            break
    return out, n


def _single_box(rec: dict, lm: np.ndarray, value: int, label: str, max_outside: float, stats) -> None:
    """At most one box for `label`: the box of its largest component (generic boxes come largest component first),
    kept only when it holds at least 1 - max_outside of the label's pixels on the slice; otherwise none."""
    idx = [i for i, lab in enumerate(rec["box_labels"]) if lab == label]
    if not idx:
        return
    x, y, w, h = (int(round(t)) for t in rec["boxes"][idx[0]])
    m = lm == value
    outside = 1.0 - float(m[y:y + h, x:x + w].sum()) / float(m.sum())
    if outside > max_outside:
        drop = set(idx)
        stats[f"slices_without_box:{label}:not_one_component"] += 1
    else:
        drop = set(idx[1:])
        if drop:
            stats[f"boxes_dropped:{label}:minor_components"] += len(drop)
    if drop:
        rec["boxes"] = [b for i, b in enumerate(rec["boxes"]) if i not in drop]
        rec["box_labels"] = [lab for i, lab in enumerate(rec["box_labels"]) if i not in drop]


def _subject_first(a: dict) -> dict[str, str]:
    """case (e.g. 'liver_7') -> first case of its subject group (adapter_args.subject_groups)."""
    first: dict[str, str] = {}
    for g in a.get("subject_groups") or []:
        members = g.split() if isinstance(g, str) else list(g)
        for c in members:
            if c in first:
                raise AdapterError(f"msd_task03_liver: {c} is in two subject_groups")
            first[c] = members[0]
    return first


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    subject = _subject_first(a)
    values = ctx.mask_value_map()
    by_label = {lab: v for v, lab in values.items()}
    single = list(a.get("single_box_classes") or [])
    unknown = [s for s in single if s not in by_label]
    if unknown:
        raise AdapterError(f"msd_task03_liver: single_box_classes not in mask_values: {unknown}")
    if "liver_max_second_ratio" in a:
        raise AdapterError("msd_task03_liver: liver_max_second_ratio was replaced by liver_max_outside_frac")
    min_area = int(a.get("box_min_area", 16))
    speck = int(a.get("speck_area", min_area))
    max_outside = float(a.get("liver_max_outside_frac", 0.1))
    one = Context(ctx.entry, ctx.raw, ctx.raw / "_derived", a, ctx.stats)
    seen: set[str] = set()
    for rec in nifti_seg(one):              # split decided from the path (imagesTs -> test) before any volume is read
        lm = np.asarray(Image.open(rec["mask"])).astype(np.int32)
        clean, absorbed = _absorb_specks(lm, sorted(values), speck)
        if absorbed:
            ctx.stats["specks_absorbed"] += absorbed
            fields = _mask_record_fields(clean, values, min_area)
            for lab in sorted(set(rec["mask_labels"]) - set(fields["mask_labels"])):
                ctx.stats[f"label_dropped_as_speck:{lab}"] += 1
            if not fields["mask_labels"]:
                ctx.stats["skip:only_specks"] += 1
                continue
            Image.fromarray(clean.astype(np.uint8)).save(rec["mask"])
            rec.update(fields)
            lm = clean
        for lab in single:
            _single_box(rec, lm, by_label[lab], lab, max_outside, ctx.stats)
        rec["count"] = None
        vol = rec["relpath"].split("#", 1)[0]                     # Task03_Liver/imagesTr/liver_N.nii.gz
        case = vol.rsplit("/", 1)[-1].split(".")[0]
        seen.add(case)
        if case in subject:                                         # repeat scans of one patient share a group key
            g = f"{vol.rsplit('/', 1)[0]}/{subject[case]}.nii.gz"
            rec["group"], rec["split"] = g, ctx.assign(g)
        if not rec["boxes"]:
            ctx.stats["mask_only_slices"] += 1
        yield rec
    missing = set(subject) - seen                                   # a typo in subject_groups would group nothing
    if missing:
        ctx.stats["subject_group_cases_without_records"] += len(missing)
