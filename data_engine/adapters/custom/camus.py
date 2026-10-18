"""CAMUS adapter (registry entries camus_structures, camus_view, camus_cardiac_phase, camus_image_quality;
download_group camus).

Layout (CREATIS Girder 'database_nifti.zip' + 'database_split.zip', verified 2026-10-11 on train/val patients only):
database_nifti/patientNNNN/ (500 folders) each hold Info_{2CH,4CH}.cfg ('key: value' lines ED, ES, NbFrame, Sex, Age,
ImageQuality, EF, FrameRate), patientNNNN_{2CH,4CH}_{ED,ES}.nii.gz (2D float32 B-mode frames with integer values
0-255), the matching *_gt.nii.gz label maps (0 background, 1 LV endocardium = cavity, 2 myocardium, 3 left atrium) and
*_half_sequence.nii.gz / *_half_sequence_gt.nii.gz (frames on the third axis between the ED and ES instants; the end
frames equal the ED / ES files, in either order: some cfgs say 'ED: <NbFrame>', 'ES: 1'). database_split/
subgroup_{training,validation,testing}.txt list patient folder names (400 / 50 / 50, disjoint, covering all 500).

Loading: np.squeeze(nibabel voxel array).T equals np.squeeze(sitk.GetArrayFromImage(img)) of the official notebook's
sitk_load (SimpleITK returns the voxel array with the axes reversed and applies no reorientation), so frames are (H, W)
and half sequences (N, H, W); the header affine (LPS, diag(-0.308, -0.308, 1)) is not applied. This orientation is the
standard apical display: probe apex at the top, LV on the screen right in 4CH, value 2 a ring around value 1 open at
the mitral plane, value 3 below it (checked visually; LV centroid above LA centroid on all 1,800 train/val frames).
Every train/val frame has 0.308 x 0.308 mm pixels; square-pixel resampling (to the smaller spacing, BILINEAR image /
NEAREST mask, as the notebook's resize_image_to_isotropic) is implemented but is a no-op on this release. Frames are
written once as 8-bit grey PNGs to <raw>/_derived/frames/ and label maps to <raw>/_derived/masks/; the four entries
share them (atomic writes, so parallel runs are safe).

Splits: split_from 'lists' on the patient folder name (core matches the basename of 'database_nifti/patientNNNN'
against split_lists), decided before any file of the patient is opened: patients in subgroup_testing.txt, or in no
list, are never read. group = patient folder (group_from re), so both views and both instants stay together.

adapter_args.label_space:
  structures  ED/ES frame + its _gt map (mask_name), mask_values; one box per structure (its largest 8-connected
              component >= min_area; every train/val frame has exactly one component >= 16 px per structure); no count
              (the entry has no counting task). Records carry 'image_quality' (Info_<view>.cfg) so that poor-quality
              frames can be filtered, as the entry notes suggest.
  view        label = the file name's view tag (2CH / 4CH)
  phase       label = the file name's instant tag (ED / ES)
  quality     label = the Info_<view>.cfg field label_field (ImageQuality), one grade per patient and view
extra_frames (view and quality only, at most 2): that many evenly spaced intermediate frames of
<patient>_<view>_half_sequence.nii.gz (the ED / ES end frames excluded) with the sequence's label; relpath
'<half-sequence relpath>#tNN' (0-based frame index). Half-sequence _gt maps are never read.
"""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Iterator

import nibabel as nib
import numpy as np
from PIL import Image

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.masks import components

SPACES = ("structures", "view", "phase", "quality")
FRAME_RE = re.compile(r"^(?P<patient>patient\d{4})_(?P<view>[24]CH)_(?P<phase>E[DS])\.nii\.gz$")
MAX_EXTRA = 2


def read_cfg(path: Path) -> dict[str, str]:
    """'key: value' lines of an Info_<view>.cfg ({} when the file is missing)."""
    out: dict[str, str] = {}
    if not path.exists():
        return out
    for line in path.read_text().splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            out[k.strip()] = v.strip()
    return out


def sitk_array(img) -> np.ndarray:
    """Voxel data in SimpleITK GetArrayFromImage order (all axes reversed), squeezed: (H, W) or (N, H, W)."""
    return np.squeeze(np.asanyarray(img.dataobj)).T


def _spacing(img) -> tuple[float, float]:
    """(row, column) pixel spacing of the (H, W) array: the header's y and x zooms."""
    z = img.header.get_zooms()
    return float(z[1]), float(z[0])


def _square(arr: np.ndarray, row_sp: float, col_sp: float, resample) -> np.ndarray:
    t = min(row_sp, col_sp)
    nh, nw = max(1, round(arr.shape[0] * row_sp / t)), max(1, round(arr.shape[1] * col_sp / t))
    if (nh, nw) == arr.shape:
        return arr
    return np.asarray(Image.fromarray(arr).resize((nw, nh), resample))


def _to_uint8(x: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(x.astype(np.float32)), 0, 255).astype(np.uint8)


def _save(arr: np.ndarray, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.stem}.{os.getpid()}.tmp.png")
    Image.fromarray(arr).save(tmp)
    tmp.replace(dst)


def _frame_png(src: Path, dst: Path) -> tuple[int, int]:
    """Write the 2-D frame `src` to dst once; return its (W, H)."""
    if not dst.exists():
        img = nib.load(str(src))
        arr = sitk_array(img)
        if arr.ndim != 2:
            raise AdapterError(f"camus: {src.name} is not a 2-D frame: {arr.shape}")
        _save(_square(_to_uint8(arr), *_spacing(img), Image.BILINEAR), dst)
    with Image.open(dst) as im:
        return im.size


def _sequence_pngs(src: Path, dsts: dict[int, Path]) -> dict[int, tuple[int, int]]:
    """Write frames {index: dst} of the half sequence `src` once (one decompression); return {index: (W, H)}."""
    missing = {t: d for t, d in dsts.items() if not d.exists()}
    if missing:
        img = nib.load(str(src))
        vol = sitk_array(img)
        if vol.ndim != 3:
            raise AdapterError(f"camus: {src.name} is not a (N, H, W) sequence: {vol.shape}")
        for t, d in missing.items():
            _save(_square(_to_uint8(vol[t]), *_spacing(img), Image.BILINEAR), d)
    sizes = {}
    for t, d in dsts.items():
        with Image.open(d) as im:
            sizes[t] = im.size
    return sizes


def _mask_png(ctx: Context, frame: Path, gt: Path, dst: Path, values: dict[int, str]) -> np.ndarray | None:
    if dst.exists():
        return np.asarray(Image.open(dst))
    fimg, gimg = nib.load(str(frame)), nib.load(str(gt))
    if fimg.shape != gimg.shape:
        ctx.stats["skip:mask_size_mismatch"] += 1
        return None
    lab = np.rint(sitk_array(gimg)).astype(np.int32)
    lab = np.where(np.isin(lab, list(values)), lab, 0).astype(np.uint8)
    lm = _square(lab, *_spacing(fimg), Image.NEAREST)
    _save(lm, dst)
    return lm


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    space = a.get("label_space")
    if space not in SPACES:
        raise AdapterError(f"camus: adapter_args.label_space must be one of {SPACES}, got {space!r}")
    n_extra = int(a.get("extra_frames", 0))
    if n_extra and space not in ("view", "quality"):
        raise AdapterError("camus: extra_frames only for label_space view / quality (other labels are per frame)")
    if n_extra > MAX_EXTRA:
        raise AdapterError(f"camus: at most {MAX_EXTRA} extra frames per sequence (registry optional_frames)")
    values = ctx.mask_value_map() if space == "structures" else {}
    if space == "structures" and not values:
        raise AdapterError("camus: label_space structures needs mask_values")
    min_area = int(a.get("min_area", 16))
    out = ctx.raw / "_derived"
    for img_path in ctx.glob(a["images"]):
        rel = img_path.relative_to(ctx.raw).as_posix()
        m = FRAME_RE.match(img_path.name)
        if not m or m["patient"] != img_path.parent.name:
            ctx.stats["skip:unexpected_name"] += 1
            continue
        split = ctx.official_split(Path(rel).parent.as_posix())      # patient folder vs split_lists
        if not ctx.usable(split):                                     # before any file of the patient is opened
            continue
        patient, view, phase = m["patient"], m["view"], m["phase"]
        stem = img_path.name[: -len(".nii.gz")]
        cfg = read_cfg(img_path.parent / f"Info_{view}.cfg") if space in ("structures", "quality") else {}
        fpath = out / "frames" / f"{stem}.png"
        w, h = _frame_png(img_path, fpath)
        if space == "structures":
            gt = img_path.with_name(a.get("mask_name", "{stem}_gt.nii.gz").format(stem=stem))
            if not gt.exists():
                ctx.stats["skip:no_mask"] += 1
                continue
            lm = _mask_png(ctx, img_path, gt, out / "masks" / f"{stem}.png", values)
            if lm is None:
                continue
            if lm.shape != (h, w):
                ctx.stats["skip:mask_size_mismatch"] += 1
                continue
            present = [v for v in sorted(values) if (lm == v).any()]
            boxes, box_labels = [], []
            for v in present:
                comps = components(lm, v, min_area)
                if len(comps) > 1:
                    ctx.stats["structure_split_kept_largest"] += 1
                if comps:
                    boxes.append([float(t) for t in comps[0]])
                    box_labels.append(values[v])
            mask_labels = sorted({values[v] for v in present})
            if not mask_labels:
                ctx.stats["skip:empty_mask"] += 1
                continue
            yield ctx.record(fpath, rel, split, labels=mask_labels, mask=str(out / "masks" / f"{stem}.png"),
                             mask_values={str(v): values[v] for v in present}, mask_labels=mask_labels,
                             boxes=boxes, box_labels=box_labels, size=[w, h],
                             image_quality=cfg.get(a.get("label_field", "ImageQuality")))
            continue
        if space == "view":
            label = ctx.map_value(view)
        elif space == "phase":
            label = ctx.map_value(phase)
        else:
            raw = cfg.get(a.get("label_field", "ImageQuality"))
            label = ctx.map_value(raw) if raw else None
        if not label:
            ctx.stats["skip:no_label"] += 1
            continue
        yield ctx.record(fpath, rel, split, labels=[label], size=[w, h])
        if n_extra and phase == "ED":                                  # once per sequence
            hs = img_path.with_name(f"{patient}_{view}_half_sequence.nii.gz")
            if not hs.exists():
                ctx.stats["skip:no_half_sequence"] += 1
                continue
            n = nib.load(str(hs)).shape[-1]                            # header only
            picks = sorted({round(k * (n - 1) / (n_extra + 1)) for k in range(1, n_extra + 1)} - {0, n - 1})
            dsts = {t: out / "frames" / f"{patient}_{view}_half_sequence_t{t:02d}.png" for t in picks}
            sizes = _sequence_pngs(hs, dsts)
            hs_rel = hs.relative_to(ctx.raw).as_posix()
            for t in picks:
                ctx.stats["extra_frames"] += 1
                yield ctx.record(dsts[t], f"{hs_rel}#t{t:02d}", split, labels=[label], size=list(sizes[t]))
