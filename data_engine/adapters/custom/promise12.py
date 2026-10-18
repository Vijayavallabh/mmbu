"""PROMISE12 adapter (registry entry promise12, download_group promise12).

Layout (Zenodo 8026660 training_data.zip, verified 2026-10-11): the raw dir holds 200 files at its root,
CaseNN.mhd/.raw and CaseNN_segmentation.mhd/.raw for NN = 00..49 (the 50 official training cases). Only this
archive was downloaded: the test and live-challenge zips reuse the same file names and are never fetched, so every
file here is official training data (split_from omitted -> 'train').

Format: MetaImage with an ASCII .mhd header and a detached, uncompressed little-endian .raw file. Images are
MET_SHORT, masks MET_CHAR with values {0, 1} only (1 = prostate, all 50 checked). nibabel cannot read MetaImage and
SimpleITK is not a project dependency, so read_mhd() parses the header and reads the voxels with numpy. Image and
mask headers agree for every case (DimSize, ElementSpacing, Offset; TransformMatrix up to 1e-18 in two cases);
a case whose headers disagree beyond `header_tol` is skipped (stats skip:header_mismatch).

Orientation: ITK convention, the TransformMatrix rows are the voxel axes' direction cosines in LPS. In all 50 cases
the voxel axes point to patient left, posterior and superior (AnatomicalOrientation RAI); 37 are oblique by up to
31 degrees (the acquisition plane follows the gland) and are shown in their acquired plane. to_lps() reorders and
flips the axes from the header in general; display: an LPS axial slice transposed has anterior at the top and the
patient's right on the viewer's left (radiological view, the same as generic nifti_seg).

Slices (generic nifti_seg recipe): per case, the axial slices with at least min_area (30) prostate voxels, thinned
to at most max_slices (12) evenly spaced ones; every labelled slice holds exactly one 8-connected prostate component
of at least 21 mm^2 (checked on all 778 labelled slices), so detection has one instance per slice. Each slice is
windowed per slice between low and high percentiles of its non-background values (deterministic per case), resampled
to square pixels of the finer in-plane spacing (labels nearest-neighbour), and written with its label map to
<raw>/_derived/slices/. Sagittal and coronal reformats are not rendered: slice thickness is 2.2-4.0 mm against
0.27-0.75 mm in plane.

Groups and holdout: the group is the case id (CaseNN, adapter_args group_from); every slice of a case shares it.
Each case is one scan of one patient (no patient ids are released).

Overlap with msd_task05_prostate (Radboud T2 + ADC; registry notes ask to hash-dedup the two). Cases 13-24 are the
RUNMC centre's training cases (320 x 320, 0.6-0.625 mm, 3.6-4.0 mm). On 2026-10-11 every T2 slice of the 30 MSD
training cases in the msd_task05_prostate compact cache was compared with every PROMISE12 slice of the same size
(normalised cross-correlation at 80 x 80 px). Seven cases are the same scans: same slice index, NCC 1.000 on every
cached slice, against at most 0.73 for any other pair. Mapping: Case13 = prostate_00, Case14 = 01, Case17 = 07,
Case20 = 13, Case21 = 14, Case23 = 16, Case24 = 17. These are official training cases in both datasets, and
adapter_args.holdout_groups maps them to MSD's group, so their train/holdout side is core's hash under
holdout_namespace (msd_task05_prostate), the side MSD's own records take (without it Case17 and Case24 would sit on
opposite sides). The other 5 RUNMC training cases (15, 16, 18, 19, 22) match no MSD training case: they may be MSD
imagesTs (official test) scans, which no adapter may open. The registry asks to drop such matches from training, so
they are listed in adapter_args.exclude_cases and skipped by file name, before any of their files is read, until a
human verifies them.
"""
from __future__ import annotations

import math
import os
import random
import re
import zlib
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.generic import _mask_record_fields, _pair_path, _square_pixels, _to_uint8

MET_TYPES = {"MET_UCHAR": "u1", "MET_CHAR": "i1", "MET_USHORT": "u2", "MET_SHORT": "i2", "MET_UINT": "u4",
             "MET_INT": "i4", "MET_FLOAT": "f4", "MET_DOUBLE": "f8"}


def read_mhd(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """MetaImage header (+ LOCAL or detached data file) -> (array indexed [x, y, z], 3x3 direction matrix whose columns
    are the voxel axes in ITK's LPS world, voxel spacing in mm, origin in mm)."""
    path = Path(path)
    buf = path.read_bytes()
    pos = buf.find(b"ElementDataFile")
    if pos < 0:
        raise AdapterError(f"{path}: no MetaImage header")
    end = buf.find(b"\n", pos)
    end = len(buf) if end < 0 else end + 1
    h = {}
    for line in buf[:end].decode("ascii").splitlines():
        k, _, v = line.partition("=")
        h[k.strip()] = v.strip()
    if h.get("NDims") != "3" or h.get("ElementType") not in MET_TYPES:
        raise AdapterError(f"{path}: unsupported MetaImage (NDims {h.get('NDims')}, type {h.get('ElementType')})")
    dims = [int(v) for v in h["DimSize"].split()]
    msb = (h.get("BinaryDataByteOrderMSB") or h.get("ElementByteOrderMSB")) == "True"
    dt = np.dtype(MET_TYPES[h["ElementType"]]).newbyteorder(">" if msb else "<")
    data = buf[end:] if h["ElementDataFile"] == "LOCAL" else (path.parent / h["ElementDataFile"]).read_bytes()
    if h.get("CompressedData") == "True":
        data = zlib.decompress(data)
    n = math.prod(dims)
    if len(data) < n * dt.itemsize:
        raise AdapterError(f"{path}: {len(data)} data bytes for {dims} x {dt.itemsize}")
    arr = np.frombuffer(data, dtype=dt, count=n).reshape(dims[::-1]).transpose(2, 1, 0)
    direction = np.array([float(v) for v in h.get("TransformMatrix", "1 0 0 0 1 0 0 0 1").split()]).reshape(3, 3).T
    spacing = np.array([float(v) for v in h["ElementSpacing"].split()])
    origin = np.array([float(v) for v in h.get("Offset", "0 0 0").split()])
    return arr, direction, spacing, origin


def to_lps(arr: np.ndarray, direction: np.ndarray, spacing: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Reorder and flip voxel axes so that axis 0 points to the patient's left, 1 posterior and 2 superior (each voxel
    axis is assigned to the world axis its direction cosine is closest to)."""
    world = [int(np.argmax(np.abs(direction[:, a]))) for a in range(3)]
    if sorted(world) != [0, 1, 2]:
        raise AdapterError(f"degenerate direction matrix {direction.tolist()}")
    perm = [world.index(w) for w in range(3)]
    out = arr.transpose(perm)
    for w, a in enumerate(perm):
        if direction[w, a] < 0:
            out = np.flip(out, axis=w)
    return out, spacing[perm]


def _save_png(arr: np.ndarray, path: Path) -> None:
    tmp = path.with_name(f".{os.getpid()}.{path.name}")
    Image.fromarray(arr).save(tmp, format="PNG")
    tmp.replace(path)


def holdout_side(ctx: Context, case: str) -> str:
    """'train' | 'holdout': core's hash of the case, or, for a case listed in holdout_groups, the hash of the other
    entry's group under holdout_namespace (the side that entry's own records take)."""
    mapped = (ctx.args.get("holdout_groups") or {}).get(case)
    ns = ctx.args.get("holdout_namespace")
    if mapped and ns:
        ctx.stats["holdout_mirrored_cases"] += 1
        return Context({"id": ns}, ctx.raw, ctx.work, ctx.args).assign(mapped)
    return ctx.assign(case)


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    values = ctx.mask_value_map()
    vals_arr = np.array(sorted(values), dtype=np.int32)
    tol = float(a.get("header_tol", 1e-4))
    min_area, k_max = int(a.get("min_area", 30)), int(a.get("max_slices", 12))
    box_min_area = int(a.get("box_min_area", 16))
    excluded = set(a.get("exclude_cases") or [])
    if (a.get("holdout_groups") and not a.get("holdout_namespace")):
        raise AdapterError("holdout_groups needs holdout_namespace")
    out = ctx.raw / "_derived" / "slices"
    out.mkdir(parents=True, exist_ok=True)
    for img_path in ctx.glob(a["images"]):
        rel = img_path.relative_to(ctx.raw).as_posix()
        split = ctx.official_split(rel)
        if not ctx.usable(split):                       # decided from the path before any file of the case is read
            continue
        case = ctx.group(rel)
        if case in excluded:                            # decided from the file name, before any file of the case is read
            ctx.stats["skip:excluded_case"] += 1
            continue
        lab_path = ctx.raw / _pair_path(rel, a.get("label_pair") or {})
        if not lab_path.exists():
            ctx.stats["skip:no_label_volume"] += 1
            continue
        vol, d_img, sp_img, org_img = read_mhd(img_path)
        lab, d_lab, sp_lab, org_lab = read_mhd(lab_path)
        if vol.shape != lab.shape or not (np.allclose(d_img, d_lab, atol=tol) and np.allclose(sp_img, sp_lab, atol=tol)
                                          and np.allclose(org_img, org_lab, atol=1e-2)):
            ctx.stats["skip:header_mismatch"] += 1
            continue
        vol, sp = to_lps(vol.astype(np.float32), d_img, sp_img)
        lab, _ = to_lps(lab.astype(np.int32), d_img, sp_img)
        lab = np.where(np.isin(lab, vals_arr), lab, 0)
        side = holdout_side(ctx, case)
        safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", case)
        rng = random.Random(f"{ctx.entry['id']}::{case}")
        area = (lab > 0).sum(axis=(0, 1))
        idx = [i for i in range(lab.shape[2]) if area[i] >= min_area]
        if len(idx) > k_max:
            idx = [idx[round(j * (len(idx) - 1) / (k_max - 1))] for j in range(k_max)] if k_max > 1 else [idx[len(idx) // 2]]
        ctx.stats["cases"] += 1
        for i in idx:
            img2d = np.ascontiguousarray(vol[:, :, i].T)        # rows anterior -> posterior, cols patient right -> left
            lab2d = np.ascontiguousarray(lab[:, :, i].T)
            img8 = _to_uint8(img2d, a.get("intensity", "mri"), rng, [])
            img8, lab2d = _square_pixels(img8, lab2d, row_sp=float(sp[1]), col_sp=float(sp[0]))
            lab2d = lab2d.astype(np.int32)
            fields = _mask_record_fields(lab2d, values, box_min_area)
            if not fields["mask_labels"]:
                continue
            stem = f"{safe}_ax{i:04d}"
            ipath, mpath = out / f"{stem}.png", out / f"{stem}_mask.png"
            _save_png(img8, ipath)
            _save_png(lab2d.astype(np.uint8), mpath)
            rec = ctx.record(ipath, f"{rel}#axial{i}", split, mask=str(mpath), **fields)
            rec["group"], rec["split"] = case, side
            yield rec
