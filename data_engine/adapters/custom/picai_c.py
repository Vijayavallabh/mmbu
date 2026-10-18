"""PI-CAI adapter (registry entries picai_case_cspca, picai_cspca_isup, picai_cspca_lesion; download_group picai_c).

Layout (verified 2026-10-11): the five image zips are extracted side by side: <raw>/<patient_id>/<patient_id>_<study_id>
_{t2w,adc,hbv,sag,cor}.mha (1,500 studies of 1,476 patients, every study has t2w, adc and hbv; sag/cor are not used),
plus the picai_labels archive at <raw>/picai_labels-<sha>/ (clinical_information/marksheet.csv, additional_resources/
ProstateX-mapping.json, csPCa_lesion_delineations/human_expert/{resampled,Pooch25}/, anatomical_delineations/
whole_gland/AI/Bosma22b/). Everything released is official PI-CAI training data (the tuning and testing cohorts were
never released), so every record is official 'train' (no split_from); the group is the 5-digit patient_id (group_from).

Readers: images are MetaImage .mha volumes (zlib-compressed, MET_USHORT or MET_FLOAT) read by the minimal reader below
(SimpleITK is not a project dependency); label maps are NIfTI (.nii.gz) read with nibabel. Both are put in LPS physical
space (MetaImage: Offset + TransformMatrix columns x ElementSpacing; NIfTI: the RAS affine with x and y negated). The
expert 'resampled' and Pooch25 maps and the Bosma22b gland maps share the t2w grid for 1,288 / 203 / 1,500 studies; 7
expert maps differ by <= 0.35 mm and 2 Pooch25 maps have another matrix, so every map is sampled onto the target image
grid by nearest neighbour in physical space (exact copy when the grids are equal). adc and hbv have their own grids.

Rendering: the target volume and its resampled map are reordered/flipped to the closest canonical LPS axes (all t2w
are already in that order), so slice k of axis 0 is an axial slice shown radiologically (anterior up, patient right
on the viewer's left). Each slice is windowed to 8 bit at random percentiles of its non-zero voxels (low 0-1 %,
high 99-99.9 %, seeded by study, sequence and slice, so every entry writes identical files), resampled to square pixels
if needed, and upsampled by one integer factor (image bicubic, label map nearest) so that the short side reaches
upsample_min_side without the long side passing upsample_max_side (adc/hbv slices are ~84-128 px). Slices are written
once to <raw>/_derived/slices/<sequence>/ and shared by the three entries; label slices keep the map's values
(expert 2-5, Pooch25 1). Volumes are decompressed only when a slice file is missing.

Exclusions: ProstateX test-cohort studies (ProstateX-mapping.json keys with ProstateX ID >= exclude_prostatex_from,
134 studies; user decision 2026-10-04) are dropped together with every other study of their patients (patient 10576
has one more study), decided from the mapping before any file of the study is opened.

Modes (adapter_args.mode):
  lesion: case_csPCa YES studies; map = Pooch25 if present, else the expert map. Axial slices with >= min_area lesion
    px (target grid), at most max_slices evenly spaced. One native for every value 1-5; boxes = 8-connected components of
    the whole lesion map with >= box_min_area px (native resolution).
  isup: case_csPCa YES studies with an expert map holding a value 2-5 (Pooch25 maps are binary). Slices with >= min_area
    px of values 2-5; a value counts on a slice with >= mask_min_px px (default min_area), smaller fragments are erased
    from the stored map. Boxes per value.
  case: every study, label from marksheet case_csPCa via value_map. Positive studies: slices with >= min_area px of the
    lesion map (as in lesion mode). Negative studies: slices with >= min_area px of the Bosma22b AI whole-gland map
    (slice choice only), or the central 50 % of slices when that map is missing or empty. At most max_slices.
"""
from __future__ import annotations

import csv
import json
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
from data_engine.adapters.masks import components

MET = {"MET_UCHAR": "u1", "MET_CHAR": "i1", "MET_USHORT": "u2", "MET_SHORT": "i2", "MET_UINT": "u4", "MET_INT": "i4",
       "MET_FLOAT": "f4", "MET_DOUBLE": "f8", "MET_ULONG_LONG": "u8", "MET_LONG_LONG": "i8"}
LPS = np.diag([-1.0, -1.0, 1.0, 1.0])           # RAS <-> LPS


# ---- readers ----------------------------------------------------------------------------------------------------
def mha_header(path: Path) -> tuple[dict, int]:
    """MetaImage header fields and the byte offset of the (LOCAL) data."""
    hdr = {}
    with open(path, "rb") as f:
        for _ in range(200):
            line = f.readline()
            if not line:
                break
            k, _, v = line.decode("latin-1").partition("=")
            hdr[k.strip()] = v.strip()
            if k.strip() == "ElementDataFile":
                if hdr["ElementDataFile"] != "LOCAL":
                    raise AdapterError(f"{path.name}: detached MetaImage data is not supported")
                return hdr, f.tell()
    raise AdapterError(f"{path.name}: no ElementDataFile in the MetaImage header")


def mha_geometry(hdr: dict) -> tuple[tuple[int, int, int], np.ndarray]:
    """((k, j, i) array shape, 4x4 affine voxel (i, j, k, 1) -> LPS mm). TransformMatrix lists the direction of axis
    0, then axis 1, then axis 2 (ITK MetaImageIO), i.e. the columns of the direction matrix."""
    if int(hdr.get("NDims", 3)) != 3:
        raise AdapterError(f"expected a 3-D MetaImage, NDims={hdr.get('NDims')}")
    dims = [int(x) for x in hdr["DimSize"].split()]
    sp = np.array([float(x) for x in hdr["ElementSpacing"].split()])
    org = np.array([float(x) for x in (hdr.get("Offset") or hdr.get("Position") or "0 0 0").split()])
    tm = np.array([float(x) for x in hdr.get("TransformMatrix", "1 0 0 0 1 0 0 0 1").split()]).reshape(3, 3)
    a = np.eye(4)
    a[:3, :3] = tm.T * sp[None, :]
    a[:3, 3] = org
    return (dims[2], dims[1], dims[0]), a


def mha_data(path: Path, hdr: dict, offset: int, shape: tuple[int, int, int]) -> np.ndarray:
    order = ">" if hdr.get("BinaryDataByteOrderMSB", hdr.get("ElementByteOrderMSB", "False")) == "True" else "<"
    dt = np.dtype(order + MET[hdr["ElementType"]])
    with open(path, "rb") as f:
        f.seek(offset)
        buf = f.read()
    if hdr.get("CompressedData", "False") == "True":
        buf = zlib.decompress(buf)
    n = shape[0] * shape[1] * shape[2]
    if int(hdr.get("ElementNumberOfChannels", 1)) != 1 or len(buf) < n * dt.itemsize:
        raise AdapterError(f"{path.name}: unexpected MetaImage data size")
    return np.frombuffer(buf, dtype=dt, count=n).reshape(shape).astype(np.float32)


def nifti(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """(k, j, i) int32 array and LPS affine of a NIfTI label map."""
    import nibabel as nib
    img = nib.load(str(path))
    data = np.asanyarray(img.dataobj)
    if data.ndim != 3:
        raise AdapterError(f"{path.name}: expected a 3-D label map, got shape {data.shape}")
    return np.ascontiguousarray(np.transpose(data, (2, 1, 0))).astype(np.int32), LPS @ img.affine


def resample_nn(lab: np.ndarray, a_lab: np.ndarray, shape: tuple[int, int, int], a_tgt: np.ndarray) -> np.ndarray:
    """Nearest-neighbour samples of a (k, j, i) label volume on the target (k, j, i) grid, both given by LPS affines."""
    if lab.shape == tuple(shape) and np.allclose(a_lab, a_tgt, atol=1e-4):
        return lab
    m = np.linalg.inv(a_lab) @ a_tgt                   # target voxel (i, j, k, 1) -> label voxel (i, j, k, 1)
    nk, nj, ni = shape
    jj, ii = np.meshgrid(np.arange(nj, dtype=np.float64), np.arange(ni, dtype=np.float64), indexing="ij")
    out = np.zeros(shape, np.int32)
    for k in range(nk):
        c = m[:3, 0, None, None] * ii + m[:3, 1, None, None] * jj + (m[:3, 2] * k + m[:3, 3])[:, None, None]
        li, lj, lk = np.rint(c).astype(np.int64)
        ok = (li >= 0) & (li < lab.shape[2]) & (lj >= 0) & (lj < lab.shape[1]) & (lk >= 0) & (lk < lab.shape[0])
        out[k][ok] = lab[lk[ok], lj[ok], li[ok]]
    return out


def canonical_plan(a: np.ndarray) -> tuple[list[int], list[int], tuple[float, float, float]]:
    """numpy transpose order and flipped axes that turn a (k, j, i) volume with affine `a` into canonical LPS order
    (axis 0 -> superior, axis 1 -> posterior, axis 2 -> patient left), plus the new (i, j, k) spacings."""
    d = a[:3, :3]
    sp = np.linalg.norm(d, axis=0)
    u = d / sp
    phys = [int(np.argmax(np.abs(u[:, ax]))) for ax in range(3)]
    if sorted(phys) != [0, 1, 2]:
        raise AdapterError(f"ambiguous volume orientation (direction columns {u.round(3).tolist()})")
    axis_of = {phys[ax]: ax for ax in range(3)}       # physical axis -> voxel axis
    order = [2 - axis_of[2], 2 - axis_of[1], 2 - axis_of[0]]
    flips = [2 - q for q in range(3) if u[q, axis_of[q]] < 0]
    return order, flips, (float(sp[axis_of[0]]), float(sp[axis_of[1]]), float(sp[axis_of[2]]))


def apply_plan(vol: np.ndarray, order: list[int], flips: list[int]) -> np.ndarray:
    out = np.transpose(vol, order)
    for ax in flips:
        out = np.flip(out, axis=ax)
    return np.ascontiguousarray(out)


# ---- slices -----------------------------------------------------------------------------------------------------
def evenly(idx: list[int], k: int) -> list[int]:
    if len(idx) <= k:
        return idx
    return [idx[round(j * (len(idx) - 1) / (k - 1))] for j in range(k)] if k > 1 else [idx[len(idx) // 2]]


def window8(img2d: np.ndarray, seed: str) -> np.ndarray:
    rng = random.Random(seed)
    x = img2d.astype(np.float32)
    nz = x[x > x.min()] if (x > x.min()).any() else x.ravel()
    lo = float(np.percentile(nz, rng.uniform(0.0, 1.0)))
    hi = float(np.percentile(nz, rng.uniform(99.0, 99.9)))
    hi = hi if hi > lo else lo + 1.0
    return (np.clip((x - lo) / (hi - lo), 0, 1) * 255).round().astype(np.uint8)


def square(img: np.ndarray | None, lab: np.ndarray | None, row_sp: float, col_sp: float):
    """Resample to square pixels (image bilinear, label nearest) when the in-plane spacings differ by > 1 %."""
    t = min(row_sp, col_sp)
    ref = img if img is not None else lab
    nh, nw = max(1, round(ref.shape[0] * row_sp / t)), max(1, round(ref.shape[1] * col_sp / t))
    if abs(row_sp - col_sp) <= 0.01 * t or (nh, nw) == ref.shape:
        return img, lab
    if img is not None:
        img = np.asarray(Image.fromarray(img).resize((nw, nh), Image.BILINEAR))
    if lab is not None:
        lab = np.asarray(Image.fromarray(lab.astype(np.int32)).resize((nw, nh), Image.NEAREST)).astype(np.int32)
    return img, lab


def factor(w: int, h: int, min_side: int, max_side: int) -> int:
    return max(1, min(math.ceil(min_side / min(w, h)), max_side // max(w, h)))


def _save(arr: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.{os.getpid()}.tmp.png")
    Image.fromarray(arr).save(tmp)
    tmp.replace(path)


# ---- adapter ----------------------------------------------------------------------------------------------------
def _excluded_patients(ctx: Context) -> tuple[set[str], set[str]]:
    a = ctx.args
    if not a.get("exclude_case_mapping"):
        return set(), set()
    mapping = json.loads((ctx.raw / a["exclude_case_mapping"]).read_text())
    first = int(a.get("exclude_prostatex_from", 204))
    studies = set()
    for key, case in mapping.items():
        m = re.match(r"ProstateX-(\d{4})", key)
        if not m:
            raise AdapterError(f"unexpected ProstateX mapping key {key!r}")
        if int(m.group(1)) >= first:
            studies.add(case)
    return {c.split("_")[0] for c in studies}, studies


def holdout(ctx: Context, group: str) -> str:
    ns = ctx.args.get("holdout_namespace")
    return Context({"id": ns}, ctx.raw, ctx.work, ctx.args).assign(group) if ns else ctx.assign(group)


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    mode, seq = a["mode"], a["sequence"]
    if mode not in ("lesion", "isup", "case"):
        raise AdapterError(f"{ctx.entry['id']}: unknown mode {mode!r}")
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    labels_root = ctx.raw / a["labels_root"]
    maps = {k: labels_root / v for k, v in a["label_maps"].items()}
    min_area, box_min = int(a.get("min_area", 30)), int(a.get("box_min_area", 16))
    mask_min, max_slices = int(a.get("mask_min_px", a.get("min_area", 30))), int(a.get("max_slices", 12))
    up_min, up_max = int(a.get("upsample_min_side", 224)), int(a.get("upsample_max_side", 512))
    value_map = {str(k): v for k, v in (a.get("value_map") or {}).items()}
    mask_values = {int(k): v for k, v in (a.get("mask_values") or {}).items()}
    bad = set(value_map.values() if mode == "case" else mask_values.values()) - natives
    if bad or (mode == "case" and not value_map) or (mode != "case" and not mask_values):
        raise AdapterError(f"{ctx.entry['id']}: label mapping {sorted(bad)} missing from the registry natives")
    grades = [v for v in sorted(mask_values) if v >= 2]
    excl_patients, excl_studies = _excluded_patients(ctx)
    out_dir = ctx.raw / "_derived" / "slices" / seq
    with open(labels_root / a["marksheet"], newline="") as f:
        rows = sorted(csv.DictReader(f), key=lambda r: (r["patient_id"], r["study_id"]))
    for r in rows:
        pid, case = r["patient_id"], f"{r['patient_id']}_{r['study_id']}"
        rel_file = f"{pid}/{case}_{seq}.mha"
        split = ctx.official_split(rel_file)               # official 'train': the test cohorts were never released
        if not ctx.usable(split):
            continue
        if pid in excl_patients:                           # decided from the mapping file before any study file is read
            ctx.stats["skip:prostatex_test_cohort_study" if case in excl_studies
                      else "skip:prostatex_test_cohort_patient_other_study"] += 1
            continue
        positive = r["case_csPCa"].strip().upper() == "YES"
        label = None
        if mode == "case":
            label = value_map.get(r["case_csPCa"].strip())
            if label is None:
                ctx.stats[f"skip:case_csPCa:{r['case_csPCa']}"] += 1
                continue
        elif not positive:
            continue
        if mode == "isup":
            src = "expert"
        elif positive:
            src = "pooch25" if (maps["pooch25"] / f"{case}.nii.gz").exists() else "expert"
        else:
            src = "gland"
        map_path = maps[src] / f"{case}.nii.gz"
        img_path = ctx.raw / rel_file
        if not img_path.exists():
            ctx.stats["skip:missing_image"] += 1
            continue
        if not map_path.exists() and src != "gland":
            ctx.stats[f"skip:no_{src}_map"] += 1
            continue
        hdr, offset = mha_header(img_path)
        shape, aff = mha_geometry(hdr)
        order, flips, (sx, sy, _) = canonical_plan(aff)
        cshape = tuple(shape[o] for o in order)            # canonical (k, j, i): axial slices along axis 0
        lab = None
        if map_path.exists():
            lab_raw, aff_lab = nifti(map_path)
            lab = apply_plan(resample_nn(lab_raw, aff_lab, shape, aff), order, flips)
        if mode == "isup":
            fg = np.isin(lab, grades)
            if not fg.any():
                ctx.stats["skip:expert_map_without_grade"] += 1
                continue
        else:
            fg = lab > 0 if lab is not None else np.zeros(cshape, bool)
        area = fg.reshape(cshape[0], -1).sum(1)
        idx = [k for k in range(cshape[0]) if area[k] >= min_area]
        if not idx and src == "gland":
            idx = list(range(cshape[0] // 4, max(cshape[0] // 4 + 1, (3 * cshape[0]) // 4)))
            ctx.stats["studies:central_slices_fallback"] += 1
        if not idx:
            ctx.stats[f"skip:no_slice_with_{min_area}px"] += 1
            continue
        idx = evenly(idx, max_slices)
        # stored slice geometry: square pixels (rows follow y, columns x), then one integer upsampling factor
        t = min(sx, sy)
        sq = (cshape[1], cshape[2]) if abs(sx - sy) <= 0.01 * t else \
            (max(1, round(cshape[1] * sy / t)), max(1, round(cshape[2] * sx / t)))
        s = factor(sq[1], sq[0], up_min, up_max)
        w, h = sq[1] * s, sq[0] * s
        vol = None
        ctx.stats[f"studies:{src}"] += 1
        for k in idx:
            img_file = out_dir / f"{case}_ax{k:03d}_x{s}.png"
            if not img_file.exists():
                if vol is None:
                    vol = apply_plan(mha_data(img_path, hdr, offset, shape), order, flips)
                img8, _ = square(window8(vol[k], f"picai::{case}::{seq}::{k}"), None, sy, sx)
                if s > 1:
                    img8 = np.asarray(Image.fromarray(img8).resize((img8.shape[1] * s, img8.shape[0] * s), Image.BICUBIC))
                if img8.shape != (h, w):
                    raise AdapterError(f"{rel_file}#axial{k}: stored slice {img8.shape[::-1]} != expected {(w, h)}")
                _save(np.ascontiguousarray(img8), img_file)
            rel = f"{rel_file}#axial{k}"
            if mode == "case":
                ctx.stats[f"slices:{label}"] += 1
                rec = ctx.record(img_file, rel, split, labels=[label], size=[w, h], sequence=seq)
                rec["split"] = holdout(ctx, rec["group"])
                yield rec
                continue
            _, lab_sq = square(None, lab[k], sy, sx)
            if mode == "isup":
                keep = [v for v in grades if int((lab_sq == v).sum()) >= mask_min]
            else:
                keep = [v for v in sorted(mask_values) if (lab_sq == v).any()]
            lab_sq = np.where(np.isin(lab_sq, keep), lab_sq, 0)
            if not keep:
                ctx.stats["skip:slice_without_label_px"] += 1
                continue
            boxes, box_labels = [], []
            if mode == "isup":
                for v in keep:
                    for b in components(lab_sq, v, box_min):
                        boxes.append([float(c * s) for c in b])
                        box_labels.append(mask_values[v])
            else:
                for b in components((lab_sq > 0).astype(np.int32), 1, box_min):
                    boxes.append([float(c * s) for c in b])
                    box_labels.append(mask_values[keep[0]])
            mask_file = out_dir / f"{case}_ax{k:03d}_x{s}_{src}{'_isup' if mode == 'isup' else ''}.png"
            if not mask_file.exists():
                m8 = lab_sq.astype(np.uint8)
                if s > 1:
                    m8 = np.repeat(np.repeat(m8, s, axis=0), s, axis=1)
                _save(np.ascontiguousarray(m8), mask_file)
            values = {str(v): mask_values[v] for v in keep}
            present = sorted(set(values.values()))
            for n in present:
                ctx.stats[f"slices:{n}"] += 1
            rec = ctx.record(img_file, rel, split, labels=present, mask=str(mask_file), mask_values=values,
                             mask_labels=present, boxes=boxes, box_labels=box_labels, count=len(boxes), size=[w, h],
                             sequence=seq)
            rec["split"] = holdout(ctx, rec["group"])
            yield rec
