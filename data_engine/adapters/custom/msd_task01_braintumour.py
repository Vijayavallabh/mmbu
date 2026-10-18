"""MSD Task01_BrainTumour adapter (registry entry msd_task01_braintumour, download_group msd_task01_braintumour).

Layout (verified 2026-10-04): Task01_BrainTumour/imagesTr/BRATS_NNN.nii.gz holds 484 4D float32 volumes
(240 x 240 x 155 x 4, 1 mm isotropic, identity affine), whose channels are FLAIR, T1w, t1gd and T2w (dataset.json
'modality'). labelsTr/BRATS_NNN.nii.gz holds their uint8 label maps: 0 background, 1 edema, 2 non-enhancing tumor,
3 enhancing tumour (dataset.json 'labels', the registry natives verbatim). imagesTs/ holds the 266 unlabelled official
test volumes. split_map sends them to 'test', so they are skipped by path and never opened. The BRATS_* glob skips the
macOS '._*' members.

Orientation: the identity affine reads as RAS, and the anatomy agrees. In all 484 training cases, the inferior 15% of the
brain (cerebellum) lies 12-35 voxels posterior to the brain centroid. Every brain mask matches the across-case mean mask
far better than its 180-degree in-plane rotation (Dice margin >= 0.11). So no case kept the in-plane rotation that MSD
says it corrected, and the generic nifti_seg display holds: axial slices, anterior up, patient right on the viewer's
left. Left-right cannot be checked on these skull-stripped, atlas-registered, near-symmetric brains, so it rests on the
header.

Repeated scans and subjects (all 484 training volumes compared on 2026-10-04, re-verified on 2026-10-11):
* 116 scans occur twice. Each case in 275-484 that has a twin matches exactly one case in 001-274 at Pearson
  r > 0.9999 in all four channels on the voxels non-zero in both (only the intensity scale differs). Only 6 twin pairs
  share the same label map; the other 110 carry a second annotation (foreground Dice 0.65-1.00, median 0.93). The
  numbering fits the BraTS release history: 001-274 = the 274 BraTS 2015 training cases, including longitudinal series;
  275-484 = the 210 BraTS 2017 HGG cases, with 20 twins of 001-020 (BraTS 2013), 88 cases with no twin (new in 2017)
  and 96 twins among 383-484 (TCIA). The 2017 labels were expert-revised, so adapter_args.exclude_cases lists the 116
  twins in 001-274. They are skipped before any of their files is read, so a scan never counts twice with two
  different label maps. Two of them (BRATS_096 = BRATS_414, BRATS_114 = BRATS_423) were added on 2026-10-11: their
  2015 copies carry a cut-short T1w field of view, and the 2026-10-04 comparison missed them.
* Longitudinal series: several 001-274 cases (and their 2017 twin) share one skull-strip mask. In every such pair the
  full-resolution T1 brain masks have Dice >= 0.98; different subjects never exceed 0.965 in these data. A pair at
  >= 0.98 counts as one subject, and union-find over those pairs gives the subject groups. After the exclusions,
  adapter_args.subject_groups lists the 20 groups with more than one case (96 cases). Every record of such a group
  takes the group key of its first case's volume relpath. So a subject's time points share one side of the
  train/holdout split, and a decontamination hit on one of them drops them all. Every other case is grouped by its own
  volume (group_from: image).

Rendering: the adapter runs the generic nifti_seg once per channel part (adapter_args.parts: channel + sequence), one
volume at a time. nifti_seg names slice PNGs by case, axis and slice index only, so the four channel parts would
overwrite each other's files and share relpaths. Each part therefore writes to <raw>/_derived/<sequence>/ and tags its
relpaths 'Task01_BrainTumour/imagesTr/BRATS_NNN.nii.gz#<sequence>:axial<index>'. Records carry 'sequence'. The slice
choice depends only on the label volume, so all four channels show the same slices.
A series cut short over the labelled tumour shows zero signal under the mask (the T1w of BRATS_096 and BRATS_114, both
now excluded as duplicates). As a guard, a rendered slice is kept only when at least adapter_args.min_signal_frac of its
label pixels are non-zero in the rendered image (stats: skip:no_signal_under_mask). FLAIR is cut short in 9 cases, but
it always covers the labels.
Specks: every 8-connected component under adapter_args.speck_area px takes the most common value of its one-pixel ring
(background when the ring is mostly background), the label map file is rewritten, and mask, labels and boxes are
recomputed. So every listed label is visible and boxed (as in amos22, prostatex_seg_zones and chaos). On the 4,416
selected slices of the 368 kept cases (2026-10-11), the non-enhancing core was listed for under 16 px on 327 slices,
enhancing tumour on 253 and edema on 31, and 12 slices held no component of 16 px. A 1-15 px region is a dot on these
240 x 240 slices: a one-class mask question about it cannot be answered, and an all-class answer would name a
sub-region that cannot be seen. Most specks lie inside another sub-region (sampled: 95% of non-enhancing, 90% of
enhancing and 36% of edema specks), so they are merged into it rather than erased: erasing would leave holes that a
contour overlay draws as rings inside the tumour. A slice left without labels is skipped (stats skip:only_specks; the
stats add up over the four channel parts).
Boxes are the 8-connected components (>= box_min_area px) of each label on the slice, as the registry tasks say.
count is cleared, because a per-slice component count is not an object count.
"""
from __future__ import annotations

import glob
from typing import Iterator

import numpy as np
from PIL import Image
from scipy import ndimage

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.generic import _mask_record_fields, nifti_seg
from data_engine.adapters.masks import EIGHT


def _case(rel: str) -> str:
    return rel.rsplit("/", 1)[-1].split(".")[0]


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


def _subject_first(a: dict) -> dict[str, str]:
    """case -> first case of its subject group (adapter_args.subject_groups)."""
    first: dict[str, str] = {}
    for g in a.get("subject_groups") or []:
        members = g.split() if isinstance(g, str) else list(g)
        for c in members:
            if c in first:
                raise AdapterError(f"msd_task01_braintumour: {c} is in two subject_groups")
            first[c] = members[0]
    return first


def _signal_frac(image: str, fg: np.ndarray) -> float:
    """Share of the slice's label pixels (fg) that are non-zero in the rendered image."""
    img = np.asarray(Image.open(image).convert("L"))
    return float((img[fg] > 0).mean()) if fg.any() else 0.0


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    seq = a.get("sequence")
    if not seq or "channel" not in a:
        raise AdapterError("msd_task01_braintumour: every part needs 'channel' and 'sequence'")
    excluded = set(a.get("exclude_cases") or [])
    subject = _subject_first(a)
    overlap = excluded & set(subject)
    if overlap:
        raise AdapterError(f"msd_task01_braintumour: excluded cases in subject_groups: {sorted(overlap)[:5]}")
    min_frac = float(a.get("min_signal_frac", 0.5))
    values = ctx.mask_value_map()
    box_min = int(a.get("box_min_area", 16))
    speck = int(a.get("speck_area", box_min))
    work = ctx.raw / "_derived" / seq
    for img in ctx.glob(a["images"]):
        rel = img.relative_to(ctx.raw).as_posix()
        if not ctx.usable(ctx.official_split(rel)):                 # imagesTs -> test: skipped unread
            continue
        case = _case(rel)
        if case in excluded:                                        # skipped before any of its files is read
            ctx.stats["skip:excluded_case"] += 1
            continue
        # subject-group members share the volume relpath of the group's first case; others group by their own volume
        group = f"{rel.rsplit('/', 1)[0]}/{subject[case]}.nii.gz" if case in subject else ctx.group(rel)
        one = Context(ctx.entry, ctx.raw, work, {**a, "images": glob.escape(rel)}, ctx.stats)
        for rec in nifti_seg(one):
            lm = np.asarray(Image.open(rec["mask"])).astype(np.int32)
            clean, absorbed = _absorb_specks(lm, sorted(values), speck)
            if absorbed:
                ctx.stats["specks_absorbed"] += absorbed
                fields = _mask_record_fields(clean, values, box_min)
                for lab in sorted(set(rec["mask_labels"]) - set(fields["mask_labels"])):
                    ctx.stats[f"label_dropped_as_speck:{lab}"] += 1
                if not fields["mask_labels"]:
                    ctx.stats["skip:only_specks"] += 1
                    continue
                Image.fromarray(clean.astype(np.uint8)).save(rec["mask"])
                rec.update(fields)
            if _signal_frac(rec["image"], clean > 0) < min_frac:
                ctx.stats["skip:no_signal_under_mask"] += 1
                continue
            rec["relpath"] = rec["relpath"].replace("#", f"#{seq}:", 1)
            rec["group"], rec["split"] = group, ctx.assign(group)
            rec["sequence"] = seq
            rec["count"] = None
            yield rec
