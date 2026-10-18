"""ISLES 2022 adapter (registry entry isles2022, download_group isles2022).

Layout (verified 2026-10-11): <raw>/ISLES-2022/ is the BIDS tree of the Zenodo zip (no 'rawdata' level):
sub-strokecaseNNNN/ses-0001/dwi/sub-strokecaseNNNN_ses-0001_{dwi,adc}.nii.gz (JSON sidecars for 144 cases),
sub-strokecaseNNNN/ses-0001/anat/..._FLAIR.nii.gz (never read: FLAIR stays in its native space) and
derivatives/sub-strokecaseNNNN/ses-0001/sub-strokecaseNNNN_ses-0001_msk.nii.gz (+ _snp.png, never read) for the 250
training cases 0001-0250. The mask path differs from the image path in three places, so the adapter builds it from the
case id (the generic nifti_seg label_pair cannot). DWI, ADC and mask of a case share one grid (all LAS; 112 x 112 at
2 mm isotropic for most Center #1 cases, 128-192 px at 1.15-1.8 x 4.8 mm for Center #2). Masks are binary: {0, 1} in
200 cases (179 uint16 and 21 float64 files) and {0, 0.99999999977} in 47 (int16 stored with a scale slope); every
non-zero voxel is 'stroke lesion', as in the official evaluation, which casts masks to bool. The masks of cases 0150, 0151 and 0170 are empty (the paper's three no-infarct
cases). They are skipped, because these tasks have no negative answer (stat skip:empty_mask).
center_ids.xlsx was unpacked by the downloader into <raw>/xl/ (with [Content_Types].xml and _rels/). Its sheet1 rows
'case', 'center' give 198 cases of Center 1.0 and 52 of Center 2.0, read from xl/sharedStrings.xml and
xl/worksheets/sheet1.xml.

Splits: the zip holds only the official training set (the 150 test cases were never released), so every item is
official train (split_default). Group: the case number (group_from; one subject per case). Holdout is stratified by
center, as split.notes asks: within each center the cases are ordered by sha1('<download_group>::<case>'), and the first
max(1, round(holdout_frac * n)) go to holdout (16 + 4 cases at the default 0.08).

Rendering: adapter_args.parts runs DWI and ADC. The slices depend only on the mask, so both sequences show the same
slices: axial slices with >= min_area_mm2 of lesion, at most max_slices evenly spaced. Ten cases hold only punctate
lesions (5-64 voxels in all, at most 12-36 mm2 per slice): each contributes its largest lesion slice when that slice
reaches fallback_min_mm2 (stat cases_best_slice_only). Volume and mask are reoriented to
RAS with the volume's orientation transform and displayed radiologically (anterior up, patient right on the viewer's
left; generic._display), windowed by percentiles (generic._to_uint8, seeded by download group + volume + slice) and
upscaled by the integer factor that brings the longer side to display_min_side without passing display_max_side
(112 -> 448 px): image bicubic, mask nearest. Slice PNGs go to <raw>/_derived/slices/, masks to
<raw>/_derived/masks/<entry id>/ (atomic writes, rewritten on every run). Records carry 'sequence'.
Boxes and counts: half of all 2D lesion components cover fewer than 17 voxels, and many slices of embolic cases mix a
large lesion with punctate ones. A detection or counting answer must include every lesion on the slice. So a slice gets
boxes (one per 8-connected component) and count = the number of components only when every component covers
>= box_min_mm2. A slice with a smaller component keeps only its mask: it serves grounded_mask but not grounded_box,
detection or counting (stat slices_mask_only:small_component). The mask always keeps every lesion voxel.
"""
from __future__ import annotations

import hashlib
import math
import os
import random
import re
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path
from typing import Iterator

import nibabel as nib
import numpy as np
from PIL import Image
from scipy import ndimage

from data_engine.adapters.core import DEFAULT_HOLDOUT_FRAC, AdapterError, Context
from data_engine.adapters.generic import _display, _square_pixels, _to_uint8
from data_engine.adapters.masks import EIGHT

XLSX = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
CASE = re.compile(r"(sub-strokecase\d{4})_ses-0001_(dwi|adc)\.nii\.gz$")


def _safe(rel: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", rel)


def _write_png(arr: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.{os.getpid()}.tmp.png")
    Image.fromarray(arr).save(tmp)
    tmp.replace(path)


def _centers(ctx: Context) -> dict[str, str]:
    """case ('sub-strokecaseNNNN') -> center, from the unpacked center_ids.xlsx (shared strings + sheet1)."""
    a = ctx.args
    strings = [si.findtext("m:t", default="", namespaces=XLSX)
               for si in ET.parse(ctx.raw / a["centers_strings"]).getroot().findall("m:si", XLSX)]
    rows = []
    for row in ET.parse(ctx.raw / a["centers_sheet"]).getroot().find("m:sheetData", XLSX).findall("m:row", XLSX):
        cells = {}
        for c in row.findall("m:c", XLSX):
            v = c.find("m:v", XLSX)
            if v is not None:
                cells[re.match(r"[A-Z]+", c.get("r")).group(0)] = strings[int(v.text)] if c.get("t") == "s" else v.text
        if cells:
            rows.append(cells)
    if not rows or (rows[0].get("A"), rows[0].get("B")) != ("case", "center"):
        raise AdapterError(f"isles2022: unexpected center sheet header {rows[:1]}")
    return {r["A"]: r["B"] for r in rows[1:] if r.get("A") and r.get("B")}


def _holdout(key: str, strata: dict[str, str], frac: float) -> set[str]:
    """Center-stratified holdout: the first max(1, round(frac * n)) groups of each center in sha1 order."""
    by: dict[str, list[str]] = defaultdict(list)
    for g, s in strata.items():
        by[s].append(g)
    out: set[str] = set()
    for groups in by.values():
        groups.sort(key=lambda g: (hashlib.sha1(f"{key}::{g}".encode()).hexdigest(), g))
        out.update(groups[:max(1, round(frac * len(groups)))])
    return out


def _factor(h: int, w: int, a: dict) -> int:
    lo, hi = int(a.get("display_min_side", 0)), int(a.get("display_max_side", 512))
    f = max(1, math.ceil(lo / max(h, w))) if lo else 1
    while f > 1 and max(h, w) * f > hi:
        f -= 1
    return f


def _components(lm: np.ndarray) -> list[tuple[int, list[float]]]:
    lab, _ = ndimage.label(lm > 0, structure=EIGHT)
    out = []
    for i, sl in enumerate(ndimage.find_objects(lab), start=1):
        ys, xs = sl
        out.append((int((lab[sl] == i).sum()),
                    [float(xs.start), float(ys.start), float(xs.stop - xs.start), float(ys.stop - ys.start)]))
    out.sort(key=lambda t: (-t[0], t[1][1], t[1][0]))
    return out


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    seq = a["sequence"]
    label = a["label"]
    if label not in {lab["native"] for lab in ctx.entry["labels"]}:
        raise AdapterError(f"isles2022: label {label!r} is not a registry native")
    key = (ctx.entry.get("source") or {}).get("download_group") or ctx.entry["id"]
    centers = _centers(ctx)
    images = []
    for img_path in ctx.glob(a["images"]):
        rel = img_path.relative_to(ctx.raw).as_posix()
        m = CASE.search(rel)
        if not m or m.group(2) != seq.lower():
            raise AdapterError(f"isles2022: {rel!r} is not a {seq} volume")
        split = ctx.official_split(rel)
        if not ctx.usable(split):
            continue
        images.append((img_path, rel, split, m.group(1)))
    strata = {}
    for _, rel, _, case in images:
        strata[ctx.group(rel)] = centers.get(case, "unknown")
        if case not in centers:
            ctx.stats["case_without_center"] += 1
    held = _holdout(key, strata, float(a.get("holdout_frac", DEFAULT_HOLDOUT_FRAC)))
    k = int(a.get("max_slices", 12))
    for img_path, rel, split, case in images:
        mask_path = ctx.raw / a["masks"].format(case=case)
        if not mask_path.exists():
            ctx.stats["skip:no_mask"] += 1
            continue
        img, mimg = nib.load(str(img_path)), nib.load(str(mask_path))
        if img.shape[:3] != mimg.shape[:3] or not np.allclose(img.affine, mimg.affine, atol=1e-2):
            ctx.stats["skip:mask_grid_mismatch"] += 1
            continue
        ornt = nib.orientations.io_orientation(img.affine)
        data = nib.orientations.apply_orientation(np.asanyarray(img.dataobj), ornt).astype(np.float32)
        fg = nib.orientations.apply_orientation(np.asanyarray(mimg.dataobj), ornt) > 0
        if not fg.any():
            ctx.stats["skip:empty_mask"] += 1
            continue
        zooms = [0.0, 0.0, 0.0]
        for src, (dst, _) in enumerate(ornt):
            zooms[int(dst)] = float(img.header.get_zooms()[src])
        row_sp, col_sp = zooms[1], zooms[0]
        t = min(row_sp, col_sp)
        f = _factor(round(data.shape[1] * row_sp / t), round(data.shape[0] * col_sp / t), a)
        voxel_mm2 = t * t
        min_vox = math.ceil(float(a.get("min_area_mm2", 40)) / voxel_mm2)
        box_min_px = math.ceil(float(a.get("box_min_mm2", 12)) / voxel_mm2) * f * f
        area = fg.sum(axis=(0, 1))
        zs = [z for z in range(fg.shape[2]) if area[z] >= min_vox]
        if len(zs) > k:
            zs = [zs[round(j * (len(zs) - 1) / (k - 1))] for j in range(k)] if k > 1 else [zs[len(zs) // 2]]
        if not zs:                                  # punctate-only case: its largest lesion slice, if big enough
            best = int(np.argmax(area))
            if not a.get("fallback_min_mm2") or area[best] * voxel_mm2 < float(a["fallback_min_mm2"]):
                ctx.stats["skip:lesion_below_min_area"] += 1
                continue
            zs = [best]
            ctx.stats["cases_best_slice_only"] += 1
        group = ctx.group(rel)
        side = "holdout" if group in held else "train"
        for z in zs:
            rng = random.Random(f"{key}::{rel}::{z}")
            img8 = _to_uint8(np.ascontiguousarray(_display(data[:, :, z])), "mri", rng, [])
            lm = np.ascontiguousarray(_display(fg[:, :, z])).astype(np.int32)
            img8, lm = _square_pixels(np.ascontiguousarray(img8), lm, row_sp, col_sp)
            if f > 1:
                img8 = np.asarray(Image.fromarray(img8).resize((img8.shape[1] * f, img8.shape[0] * f), Image.BICUBIC))
                lm = np.repeat(np.repeat(lm, f, axis=0), f, axis=1)
            ipath = ctx.raw / "_derived" / "slices" / f"{_safe(rel)}_ax{z:03d}_x{f}.png"
            _write_png(np.ascontiguousarray(img8), ipath)
            mpath = ctx.raw / "_derived" / "masks" / ctx.entry["id"] / f"{case}_ax{z:03d}_x{f}.png"
            _write_png((lm > 0).astype(np.uint8), mpath)
            comps = _components(lm)
            if all(n >= box_min_px for n, _ in comps):
                boxes, count = [b for _, b in comps], len(comps)
            else:
                boxes, count = [], None
                ctx.stats["slices_mask_only:small_component"] += 1
            rec = ctx.record(ipath, f"{rel}#axial{z}", split, labels=[label], boxes=boxes,
                             box_labels=[label] * len(boxes), mask=str(mpath), mask_values={"1": label},
                             mask_labels=[label], count=count, size=[int(img8.shape[1]), int(img8.shape[0])])
            rec["split"], rec["sequence"] = side, seq
            yield rec
