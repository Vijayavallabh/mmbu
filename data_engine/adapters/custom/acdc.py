"""ACDC adapter (registry entries acdc_diagnosis and acdc_structures; download_group acdc). One module serves both, and
adapter_args.mode selects the label space: 'structures' (RV cavity / myocardium / LV cavity label maps) or 'diagnosis'
(the exam-level Info.cfg Group on mid-ventricular slices, for ungrounded classification).

Layout (verified 2026-10-11): <raw>/training/patientNNN/ (patient001-patient100) holds Info.cfg ('ED: 1', 'ES: 12',
'Group: DCM', 'Height', 'NbFrame', 'Weight'), patientNNN_4d.nii.gz (never read), MANDATORY_CITATION.md, and
patientNNN_frameXX.nii.gz + patientNNN_frameXX_gt.nii.gz for exactly the ED and ES frames of Info.cfg (all 100 patients).
Labels are uint8 0 background, 1 RV cavity, 2 myocardium, 3 LV cavity (the registry natives), each on its frame's grid.
Groups: 20 patients each of DCM, HCM, MINF, NOR and RV. Only training/ was downloaded. split_from 'dir' maps a
testing/ folder to 'test', so its files would be skipped unread.

Geometry: a frame is a short-axis stack (x, y, slice) of 6-18 slices, 5-10 mm apart, with square in-plane pixels of
1.37-1.88 mm. The sform is a bare diag(-1, -1, 1) without zooms and qform_code is 0, so the header carries no anatomical
orientation; pixel spacing comes from the header zooms. Slices are cut along the last array axis and displayed as
data[:, :, z].T, which is what the generic nifti_seg display gives for these headers. In that frame the RV cavity lies
left of the LV cavity on 1,508 of 1,511 slices that hold both, and a visual check of six patients shows the anterior
chest wall at the top and the abdomen below: the conventional short-axis view. Each slice is windowed by percentiles
(generic._to_uint8, seeded by download group + volume + slice, so both entries share one PNG per slice) and upscaled
by the integer factor that brings its longer side to display_min_side without passing display_max_side (216 x 256 ->
432 x 512): image bicubic, label map nearest. Areas in adapter_args are native pixels. Slice PNGs go to
<raw>/_derived/slices/, label maps to <raw>/_derived/masks/<entry id>/ (atomic writes, rewritten on every run).

structures: for each frame (ED, ES), the slices with >= min_area labelled pixels, at most max_slices evenly spaced.
    Components < box_min_area of a structure are removed (20 on the 1,200 rendered slices), so a structure is listed
    only where it is visible. Every remaining component gets a box (one per structure on almost every slice).
diagnosis: for each frame in adapter_args.frames, the mid-ventricular slices (RV cavity, myocardium and LV cavity each
    >= min_area pixels); the slices_per_frame slices closest to the middle of that run are kept. labels = [Group].

Groups and holdout: the group is the patient folder (one exam per patient). Holdout is class-stratified by Info.cfg
Group, as split.notes asks: within each Group the patients are ordered by sha1('<download_group>::<patient>'), and the
first max(1, round(holdout_frac * n)) go to holdout (2 of 20 per Group at the default 0.08). The assignment depends
only on the patient list, so both entries hold out the same 10 patients. count is None (no counting task). Records
carry 'frame' (ED or ES).
"""
from __future__ import annotations

import hashlib
import math
import os
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Iterator

import nibabel as nib
import numpy as np
from PIL import Image
from scipy import ndimage

from data_engine.adapters.core import DEFAULT_HOLDOUT_FRAC, AdapterError, Context
from data_engine.adapters.generic import _square_pixels, _to_uint8
from data_engine.adapters.masks import EIGHT


def _safe(rel: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", rel)


def _write_png(arr: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.{os.getpid()}.tmp.png")
    Image.fromarray(arr).save(tmp)
    tmp.replace(path)


def _info(path: Path) -> dict[str, str]:
    out = {}
    for line in path.read_text().splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            out[k.strip()] = v.strip()
    return out


def _factor(h: int, w: int, a: dict) -> int:
    lo, hi = int(a.get("display_min_side", 0)), int(a.get("display_max_side", 512))
    f = max(1, math.ceil(lo / max(h, w))) if lo else 1
    while f > 1 and max(h, w) * f > hi:
        f -= 1
    return f


def _holdout(key: str, groups: dict[str, str], frac: float) -> set[str]:
    """Class-stratified holdout: the first max(1, round(frac * n)) patients of each Group in sha1 order."""
    by_group: dict[str, list[str]] = defaultdict(list)
    for patient, g in groups.items():
        by_group[g].append(patient)
    out: set[str] = set()
    for patients in by_group.values():
        patients.sort(key=lambda p: (hashlib.sha1(f"{key}::{p}".encode()).hexdigest(), p))
        out.update(patients[:max(1, round(frac * len(patients)))])
    return out


def _boxes(lm: np.ndarray, v: int, min_px: int) -> list[list[float]]:
    lab, _ = ndimage.label(lm == v, structure=EIGHT)
    found = []
    for i, sl in enumerate(ndimage.find_objects(lab), start=1):
        area = int((lab[sl] == i).sum())
        if area >= min_px:
            ys, xs = sl
            found.append((area, [float(xs.start), float(ys.start), float(xs.stop - xs.start), float(ys.stop - ys.start)]))
    found.sort(key=lambda t: (-t[0], t[1][1], t[1][0]))
    return [b for _, b in found]


def _clean(lm: np.ndarray, values: list[int], min_px: int, stats) -> np.ndarray:
    """Remove components smaller than min_px of each value."""
    out = lm.copy()
    for v in values:
        lab, n = ndimage.label(lm == v, structure=EIGHT)
        if n:
            area = np.bincount(lab.ravel())
            small = np.nonzero(area[1:] < min_px)[0] + 1
            if len(small):
                out[np.isin(lab, small)] = 0
                stats["stray_components_removed"] += int(len(small))
    return out


def _evenly(idx: list[int], k: int) -> list[int]:
    if len(idx) > k:
        idx = [idx[round(j * (len(idx) - 1) / (k - 1))] for j in range(k)] if k > 1 else [idx[len(idx) // 2]]
    return idx


def _central(idx: list[int], k: int) -> list[int]:
    """The k slices closest to the middle of the (sorted) run, in slice order."""
    if len(idx) <= k:
        return idx
    mid = (idx[0] + idx[-1]) / 2
    return sorted(sorted(idx, key=lambda i: (abs(i - mid), i))[:k])


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    mode = a.get("mode")
    if mode not in ("structures", "diagnosis"):
        raise AdapterError(f"acdc: adapter_args.mode must be structures or diagnosis, not {mode!r}")
    values = {int(k): v for k, v in a["mask_values"].items()}
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    if mode == "structures" and not set(values.values()) <= natives:
        raise AdapterError(f"acdc: mask_values name labels outside the entry: {sorted(natives)}")
    min_area, box_min = int(a.get("min_area", 30)), int(a.get("box_min_area", 16))
    key = (ctx.entry.get("source") or {}).get("download_group") or ctx.entry["id"]
    usable: list[tuple[Path, str, str]] = []
    for info_path in ctx.glob(a["info"]):
        rel = info_path.relative_to(ctx.raw).as_posix()
        split = ctx.official_split(rel)
        if not ctx.usable(split):                     # decided from the folder before any file is read
            continue
        usable.append((info_path, rel, split))
    infos = {ctx.group(rel): _info(p) for p, rel, _ in usable}
    held = _holdout(key, {g: i["Group"] for g, i in infos.items()}, float(a.get("holdout_frac", DEFAULT_HOLDOUT_FRAC)))
    for info_path, rel, split in usable:
        patient = ctx.group(rel)
        info = infos[patient]
        label = ctx.map_value(info["Group"])
        frames = {name: int(info[name]) for name in a.get("frames", ["ED", "ES"])}
        for name, fr in frames.items():
            img_path = info_path.parent / f"{patient}_frame{fr:02d}.nii.gz"
            lab_path = info_path.parent / f"{patient}_frame{fr:02d}_gt.nii.gz"
            if not (img_path.exists() and lab_path.exists()):
                ctx.stats["skip:missing_frame"] += 1
                continue
            img, seg = nib.load(str(img_path)), nib.load(str(lab_path))
            if img.shape[:3] != seg.shape[:3]:
                ctx.stats["skip:shape_mismatch"] += 1
                continue
            data = np.asanyarray(img.dataobj).astype(np.float32)
            lab = np.asanyarray(seg.dataobj).astype(np.int32)
            lab = np.where(np.isin(lab, list(values)), lab, 0)
            zx, zy = (float(v) for v in img.header.get_zooms()[:2])
            t = min(zx, zy)
            h, w = round(data.shape[1] * zy / t), round(data.shape[0] * zx / t)
            f = _factor(h, w, a)
            vrel = img_path.relative_to(ctx.raw).as_posix()
            if mode == "structures":
                area = (lab > 0).sum(axis=(0, 1))
                zs = _evenly([z for z in range(lab.shape[2]) if area[z] >= min_area], int(a.get("max_slices", 6)))
            else:
                zs = _central([z for z in range(lab.shape[2])
                               if all((lab[:, :, z] == v).sum() >= min_area for v in values)],
                              int(a.get("slices_per_frame", 3)))
                if not zs:
                    ctx.stats["skip:frame_without_mid_ventricular_slice"] += 1
            for z in zs:
                rng = random.Random(f"{key}::{vrel}::{z}")
                img8 = _to_uint8(np.ascontiguousarray(data[:, :, z].T), "mri", rng, [])
                img8, lm = _square_pixels(np.ascontiguousarray(img8), np.ascontiguousarray(lab[:, :, z].T), zy, zx)
                if f > 1:
                    img8 = np.asarray(Image.fromarray(img8).resize((img8.shape[1] * f, img8.shape[0] * f), Image.BICUBIC))
                    lm = np.repeat(np.repeat(lm, f, axis=0), f, axis=1)
                ipath = ctx.raw / "_derived" / "slices" / f"{_safe(vrel)}_sax{z:02d}_x{f}.png"
                _write_png(np.ascontiguousarray(img8), ipath)
                size = [int(img8.shape[1]), int(img8.shape[0])]
                side = "holdout" if patient in held else "train"
                if mode == "diagnosis":
                    rec = ctx.record(ipath, f"{vrel}#sax{z}", split, labels=[label], size=size)
                else:
                    lm = _clean(lm, sorted(values), box_min * f * f, ctx.stats)
                    present = [v for v in sorted(values) if (lm == v).any()]
                    if not present:
                        ctx.stats["skip:slice_empty_after_cleaning"] += 1
                        continue
                    boxes, box_labels = [], []
                    for v in present:
                        bs = _boxes(lm, v, box_min * f * f)
                        boxes += bs
                        box_labels += [values[v]] * len(bs)
                    mpath = ctx.raw / "_derived" / "masks" / ctx.entry["id"] / f"{_safe(vrel)}_sax{z:02d}_x{f}.png"
                    _write_png(lm.astype(np.uint8), mpath)
                    labels = sorted({values[v] for v in present})
                    rec = ctx.record(ipath, f"{vrel}#sax{z}", split, labels=labels, boxes=boxes, box_labels=box_labels,
                                     mask=str(mpath), mask_values={str(v): values[v] for v in present},
                                     mask_labels=labels, count=None, size=size)
                rec["split"], rec["frame"] = side, name
                yield rec
