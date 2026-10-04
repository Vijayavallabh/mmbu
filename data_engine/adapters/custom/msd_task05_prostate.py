"""MSD Task05_Prostate adapter (registry entry msd_task05_prostate, download_group msd_task05_prostate).

Layout (verified 2026-10-04): Task05_Prostate/imagesTr/prostate_NN.nii.gz holds 32 4D float volumes (x, y, z, 2),
RAS, whose channel 0 is T2 and channel 1 is ADC (dataset.json 'modality'). labelsTr/prostate_NN.nii.gz holds
0 background, 1 PZ and 2 TZ. imagesTs/ holds the 16 unlabelled official test volumes; split_map sends them to
'test', so they are skipped by path and never opened. The prostate_* glob skips macOS '._*' members.
The adapter runs the generic nifti_seg once per channel part, one volume at a time. nifti_seg names slice PNGs by
case + axis + slice index only, so the T2 and ADC parts would overwrite each other's files and share relpaths.
Each part therefore writes to <raw>/_derived/<sequence>/ and tags its relpaths '#<sequence>:<axis><index>'.
The group stays the case volume, so both channels and all slices of a case fall on the same side of the
train/holdout split. Cases in adapter_args.exclude_cases are skipped before any of their files is read.
Some ADC series do not cover the first or last labelled T2 slice: the ADC channel is all zero there (cases 24,
31, 35, 38 and 42), and the slice would show a zone mask on a black image. A rendered slice is kept only when at
least adapter_args.min_signal_frac of its zone-mask pixels carry signal (stats: skip:no_signal_under_mask).
"""
from __future__ import annotations

import glob
from typing import Iterator

import numpy as np
from PIL import Image

from data_engine.adapters.core import Context
from data_engine.adapters.generic import nifti_seg


def _signal_frac(rec: dict) -> float:
    """Share of the slice's zone-mask pixels that are non-zero in the rendered image."""
    img = np.asarray(Image.open(rec["image"]).convert("L"))
    fg = np.asarray(Image.open(rec["mask"])) > 0
    return float((img[fg] > 0).mean()) if fg.any() else 0.0


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    seq = a["sequence"]
    excluded = set(a.get("exclude_cases") or [])
    min_frac = float(a.get("min_signal_frac", 0.5))
    work = ctx.raw / "_derived" / seq
    for img in ctx.glob(a["images"]):
        rel = img.relative_to(ctx.raw).as_posix()
        if not ctx.usable(ctx.official_split(rel)):                 # imagesTs -> test: skipped unread
            continue
        if img.name.split(".")[0] in excluded:
            ctx.stats["skip:excluded_case"] += 1
            continue
        one = Context(ctx.entry, ctx.raw, work, {**a, "images": glob.escape(rel)}, ctx.stats)
        for rec in nifti_seg(one):
            if _signal_frac(rec) < min_frac:
                ctx.stats["skip:no_signal_under_mask"] += 1
                continue
            rec["relpath"] = rec["relpath"].replace("#", f"#{seq}:", 1)
            yield rec
