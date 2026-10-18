"""NuInsSeg adapter (registry entries nuinsseg_human and nuinsseg_mouse, download_group nuinsseg; nuinsseg_organ reads the
same 'tissue images' with the generic imagefolder adapter).

Layout (verified 2026-10-11): NuInsSeg.zip was extracted into the raw root, one folder per tissue (23 'human *', 8
'mouse *'; the authors' spellings). Per field of view: <folder>/tissue images/<stem>.png (512 x 512 RGB; only
human_liver_31.png is RGBA, alpha 255 everywhere), <folder>/label masks modify/<stem>.tif (16-bit instance ids, 0 =
background; 30,698 instances in 665 fields, matching paper Table 2) and <folder>/vague areas/mask binary/<stem>.png
(L, 0/255). Every field has all three. No other sub-folder is read (registry never_read).

No official split: every field is official 'train'. Group = tissue folder = one whole slide image (adapter_args
group_from), so the internal holdout takes whole slides.

Vague areas mark regions where 'accurate and reliable manual annotation is impossible' (paper). They are non-empty in
664 of 665 fields (5.8% of a field on average). Following the registry (ignore_masks), an instance with more than
vague_max_frac (0.5) of its pixels inside a vague area is uncertain: like the rest of the vague area it gets no box and
is not counted (4,078 instances), and instances under min_area px (4 specks) are treated the same way. Every other
instance gives one box (exact pixel extent; touching nuclei stay separate) and counts once (count = number of boxes).
The label map written once to <raw>/_derived/labels_vf<vague_max_frac>_ma<min_area>/<folder>__<stem>.png (the
directory is keyed by both rules, so changing them never reuses stale maps) stores 1 = nucleus (the boxed instances), 0 =
background and 255 = ignore (vague areas and the dropped instances). 255 is not in mask_values, so no consumer reads it
as a class or as background. Fields without any certain nucleus are skipped. Records also carry the tissue folder and
its body part (adapter_args.folders) as informational fields.
"""
from __future__ import annotations

import fnmatch
import os
import re
from typing import Iterator

import numpy as np
from PIL import Image
from scipy import ndimage

from data_engine.adapters.core import AdapterError, Context

IGNORE = 255


def _instances(inst: np.ndarray, vague: np.ndarray, min_area: int, vague_max_frac: float):
    """(boxes [[x, y, w, h]...] of the kept instances, kept ids, dropped ids, n dropped as uncertain, n dropped as specks)."""
    boxes, kept, dropped = [], [], []
    n_vague = n_small = 0
    for i, sl in enumerate(ndimage.find_objects(inst), start=1):
        if sl is None:
            continue
        region = inst[sl] == i
        area = int(region.sum())
        frac = float(vague[sl][region].sum()) / area
        if area < min_area or frac > vague_max_frac:
            dropped.append(i)
            n_small += area < min_area
            n_vague += area >= min_area
            continue
        ys, xs = sl
        boxes.append([float(xs.start), float(ys.start), float(xs.stop - xs.start), float(ys.stop - ys.start)])
        kept.append(i)
    return boxes, kept, dropped, n_vague, n_small


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    label = a.get("label", "nucleus")
    min_area = int(a.get("min_area", 16))
    vague_max_frac = float(a.get("vague_max_frac", 0.5))
    folders = a.get("folders") or {}
    out = ctx.raw / "_derived" / f"labels_vf{vague_max_frac:g}_ma{min_area}"   # keyed by the rules the label map encodes
    out.mkdir(parents=True, exist_ok=True)
    for img in ctx.glob(a["image_glob"]):
        rel = img.relative_to(ctx.raw).as_posix()
        if a.get("exclude_glob") and fnmatch.fnmatch(rel, a["exclude_glob"]):
            continue
        split = ctx.official_split(rel)                    # no official split: 'train' (split_default)
        if not ctx.usable(split):
            continue
        folder = rel.split("/")[0]
        if folders and folder not in folders:
            raise AdapterError(f"tissue folder {folder!r} is not listed in adapter_args.folders")
        ipath = ctx.raw / folder / "label masks modify" / f"{img.stem}.tif"
        vpath = ctx.raw / folder / "vague areas" / "mask binary" / f"{img.stem}.png"
        if not ipath.exists():
            ctx.stats["skip:no_instance_mask"] += 1
            continue
        with Image.open(img) as im:
            size = im.size
        with Image.open(ipath) as m:
            inst = np.asarray(m).astype(np.int32)
        if (inst.shape[1], inst.shape[0]) != size:
            ctx.stats["skip:mask_size_mismatch"] += 1
            continue
        if vpath.exists():
            with Image.open(vpath) as v:
                vague = np.asarray(v.convert("L")) > 0
            if vague.shape != inst.shape:
                ctx.stats["skip:vague_size_mismatch"] += 1
                continue
        else:
            vague = np.zeros(inst.shape, bool)
            ctx.stats["no_vague_mask"] += 1
        boxes, kept, dropped, n_vague, n_small = _instances(inst, vague, min_area, vague_max_frac)
        ctx.stats["instances_dropped_in_vague_area"] += n_vague
        ctx.stats["instances_dropped_below_min_area"] += n_small
        if not boxes:
            ctx.stats["skip:no_certain_nuclei"] += 1
            continue
        lpath = out / f"{re.sub(r'[^A-Za-z0-9_.-]+', '_', folder)}__{img.stem}.png"
        if not lpath.exists():
            lm = np.zeros(inst.shape, np.uint8)
            lm[vague] = IGNORE
            if dropped:
                lm[np.isin(inst, dropped)] = IGNORE
            lm[np.isin(inst, kept)] = 1
            tmp = lpath.with_name(f".{lpath.stem}.{os.getpid()}.tmp.png")
            Image.fromarray(lm).save(tmp)
            tmp.replace(lpath)
        info = folders.get(folder) or {}
        yield ctx.record(img, rel, split, labels=[label], boxes=boxes, box_labels=[label] * len(boxes), mask=str(lpath),
                         mask_values={"1": label}, mask_labels=[label], count=len(boxes), size=[size[0], size[1]],
                         tissue=folder, body_part=info.get("body_part"))
