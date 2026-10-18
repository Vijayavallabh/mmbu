"""PROSTATEx adapter: Cuocolo et al. masks on the PROSTATEx training cohort (registry entries prostatex_clinsig,
prostatex_gleason_grade_group, prostatex_prostate_gland and prostatex_zones; download_group prostatex). One module
serves the four entries. adapter_args.mode selects the label space, and each entry emits only its own labels:
'lesion' (one finding's ROI per record; the class comes from adapter_args.label_col), 'gland' or 'zones'.

Layout (verified 2026-10-11) under <raw>/PROSTATEx_masks-21b9dfde9da4f7b719c206fe1ca00ae31d6f5cf3/Files/:
  lesions/Images/{T2,ADC}/ProstateX-NNNN_<series>.nii[.gz]   one volume per patient and sequence (201 patients). T2 is
      384 x 384 x 19-25 at 0.5 x 0.5 x 3 mm (some 320 or 640 px); ADC is 84 x 128 x 19-23 at 2 x 2 x 3-4.5 mm. All are
      LAS. Several names deviate from Image_list.csv ('_7a', 'Diffusion_Coefficient_6', a doubled 0203 ADC name and an
      uncompressed 0128 T2), so a volume is paired by its 4-digit patient number alone.
  lesions/Masks/{T2,ADC}/ProstateX-NNNN-Finding<f>-<series>...nii.gz   299 + 299 binary uint16 ROIs, one finding
      each, on their patient's volume grid (same shape and affine for all 598). The name endings vary ('_ROI.nii.gz',
      '_ROi.nii.gz', '.ROI.nii.gz', '.bm_ROI.nii.gz', '_ROI.nii_ROI.nii.gz'), so ROIs match on '<ProxID>-Finding<f>-'.
      The 0201 Finding1 T2 ROI ('t2_tse_cor0') lies on the axial T2 grid: 99% of it is inside the gland mask, and its
      centroid is 5.3 mm from the finding's ADC ROI, so it is used. T2/ADC centroids agree within 14.3 mm for all findings.
  lesions/PROSTATEx_Classes.csv   "ID","Clinically Significant","Gleason Grade Group" for all 299 findings (IDs
      '<ProxID>_Finding<f>'; finding numbers as in the ROI names, Finding0 included).
  prostate/Images/ProstateX-NNNN_<series>.nii.gz   204 axial T2 volumes. For 20 patients (0077, 0095, 0097-0099, 0102,
      0125, 0128, 0141, 0147, 0149, 0153, 0160, 0165, 0166, 0168, 0173, 0179, 0181 and 0197) this is another T2 series
      or file than lesions/Images/T2, so gland and zone masks pair only with these volumes and ROIs only with theirs.
  prostate/mask_prostate/<ID>.nii.gz, mask_pz/<ID>_pz.nii.gz, mask_tz/<ID>_tz.nii.gz   204 each, on the prostate/Images
      grids. IDs with 3 digits (ProstateX-080) and 'VOLUME-0202'/'VOLUME-0203' are normalised by the patient number.
      Values are 0/1 (uint16 or float); one PZ voxel of ProstateX-086 holds 2.0. Every non-zero voxel is foreground. PZ
      and TZ never overlap. The whole-gland mask equals their union exactly in 146 exams; in the other 58 it has 1-39
      extra voxels (Dice >= 0.9997), so the gland and zone entries are effectively one annotation (checked 2026-10-11).
  Original_coordinate_markers/ (3 x 3 placement markers, not lesion extents) is never read.

Splits: every file belongs to the PROSTATEx training cohort (ProstateX-0000 to 0203). A patient number >=
adapter_args.test_from (204, the first test-cohort patient) would be official test. Such an item is skipped before any of
its files is read. None exists in this download.

Groups and holdout: split.group_key is the patient. 193 of the 204 patients are PI-CAI studies. picai_* entries group on
the 5-digit PI-CAI patient_id and hash under their download group 'picai_c'. So the group here is the PI-CAI
patient_id from picai_labels additional_resources/ProstateX-mapping.json when the patient is mapped, else the 4-digit
ProstateX number (group_from). The train/holdout side is core's hash keyed by holdout_namespace ('picai_c'), so a
patient lands on the same side in the four prostatex_* entries and in picai_*. The mapping rows of training-cohort
patients are persisted once to <raw>/_derived/prostatex_to_picai_patient.json, so the adapter keeps working after the
picai_c raw files are released.

Rendering: a mask must share its volume's stored grid (shape, and affine within 0.01: the gland/zone mask affines of
0000, 0092 and 0114 differ from their volume's by <= 0.003, which the reoriented affines would amplify to 0.2 mm). Volume
and masks are reoriented to RAS with the VOLUME's orientation transform (io_orientation), so their voxels stay aligned,
and cut into axial slices in radiological display (anterior up, patient right on the viewer's left; generic._display),
with percentile windowing per slice (generic._to_uint8, seeded by download group + volume + slice, so all entries render
a slice identically).
A slice is upscaled by the integer factor that brings its longer side to adapter_args.display_min_side without passing
display_max_side (ADC 84 x 128 -> 252 x 384; T2 stays native): image bicubic, label map nearest. Areas in adapter_args
(min_area, box_min_area) are native voxels. Slice PNGs go to <raw>/_derived/slices/, label maps to
<raw>/_derived/masks/<entry id>/ (atomic writes, rewritten on every run).
  lesion: one record per finding and axial slice whose ROI covers >= min_area voxels (at most max_slices, evenly
      spaced). The label map holds only that finding (value 1), so two findings on one slice never share a record.
      Boxes: the ROI's 8-connected components >= box_min_area (grounded_box only; these entries have no detection).
      Rows whose class value is in skip_values ('No biopsy information' for the grade group) are skipped.
  gland: slices with >= min_area gland voxels. Components < box_min_area (mask-cleaning leftovers: 12 on the 2,419
      rendered slices) are removed from the label map. The gland is one instance, so the slice gets one box around the
      remaining components.
  zones: PZ -> 1, TZ -> 2 (a voxel set in both would be dropped; none is). Slices with >= min_area zone voxels. Per zone,
      components < box_min_area are removed (61 on 2,419 slices), so a zone is listed only where it is visible, and
      every remaining component gets a box (PZ horns can be two).
count is None (no counting task; a per-slice component count is not an object count). Records carry 'sequence'.
"""
from __future__ import annotations

import csv
import glob
import hashlib
import json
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

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.generic import _display, _square_pixels, _to_uint8
from data_engine.adapters.masks import EIGHT

PATIENT = re.compile(r"^(?:ProstateX|VOLUME)-(\d{3,4})(?!\d)")
FINDING = re.compile(r"^(ProstateX-\d{4})-Finding(\d+)-")
MAP_KEY = re.compile(r"^ProstateX-(\d{4})_\d{2}-\d{2}-\d{4}$")
MAP_FILE = "prostatex_to_picai_patient.json"


def _pid(name: str) -> str:
    m = PATIENT.match(name)
    if not m:
        raise AdapterError(f"prostatex: no patient number in {name!r}")
    return f"{int(m.group(1)):04d}"


def _safe(rel: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", rel)


def _write_png(arr: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.{os.getpid()}.tmp.png")
    Image.fromarray(arr).save(tmp)
    tmp.replace(path)


def _official_split(ctx: Context, pid: str) -> str:
    return "test" if int(pid) >= int(ctx.args.get("test_from", 204)) else "train"


def _picai_map(ctx: Context) -> dict[str, str]:
    """4-digit ProstateX training-cohort number -> PI-CAI patient_id (persisted under <raw>/_derived/)."""
    dst = ctx.raw / "_derived" / MAP_FILE
    if dst.exists():
        return json.loads(dst.read_text())["map"]
    pattern = str(ctx.raw.parent / ctx.args["group_map_source"])
    src = sorted(glob.glob(pattern))
    if len(src) != 1:
        raise AdapterError(f"prostatex: need exactly one PI-CAI ProstateX-mapping.json for {pattern!r}, found {src}")
    test_from = int(ctx.args.get("test_from", 204))
    out: dict[str, str] = {}
    for key, value in json.loads(Path(src[0]).read_text()).items():
        m = MAP_KEY.match(key)
        if not m or not re.fullmatch(r"\d{5}_\d{7}", value):
            raise AdapterError(f"prostatex: unexpected mapping row {key!r}: {value!r}")
        if int(m.group(1)) >= test_from:            # test-cohort patients are never used here
            continue
        patient = value.split("_")[0]
        if out.setdefault(m.group(1), patient) != patient:
            raise AdapterError(f"prostatex: ProstateX-{m.group(1)} maps to two PI-CAI patients")
    payload = {"source": src[0], "sha256": hashlib.sha256(Path(src[0]).read_bytes()).hexdigest(),
               "note": "ProstateX training-cohort number -> PI-CAI patient_id (picai_labels ProstateX-mapping.json)",
               "map": dict(sorted(out.items()))}
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=1))
    tmp.replace(dst)
    return payload["map"]


def _group_split(ctx: Context, pid: str, rel: str, pmap: dict[str, str]) -> tuple[str, str]:
    group = pmap.get(pid) or ctx.group(rel)
    ns = ctx.args.get("holdout_namespace")
    side = Context({"id": ns}, ctx.raw, ctx.work, ctx.args).assign(group) if ns else ctx.assign(group)
    return group, side


def _by_patient(paths: list[Path]) -> dict[str, Path]:
    out: dict[str, Path] = {}
    for p in paths:
        pid = _pid(p.name)
        if pid in out:
            raise AdapterError(f"prostatex: two files for patient {pid}: {out[pid].name}, {p.name}")
        out[pid] = p
    return out


def _factor(h: int, w: int, a: dict) -> int:
    lo, hi = int(a.get("display_min_side", 0)), int(a.get("display_max_side", 512))
    f = max(1, math.ceil(lo / max(h, w))) if lo else 1
    while f > 1 and max(h, w) * f > hi:
        f -= 1
    return f


def _same_grid(a, b) -> bool:
    """Same voxel grid (compared on the stored affines: reorientation would amplify sub-micrometre differences)."""
    return a.shape[:3] == b.shape[:3] and np.allclose(a.affine, b.affine, atol=1e-2)


def _pick(area: np.ndarray, min_area: int, k: int) -> list[int]:
    idx = [i for i in range(len(area)) if area[i] >= min_area]
    if len(idx) > k:
        idx = [idx[round(j * (len(idx) - 1) / (k - 1))] for j in range(k)] if k > 1 else [idx[len(idx) // 2]]
    return idx


class Slicer:
    """Axial slices of one volume reoriented to RAS, in radiological display, upscaled by an integer factor. Masks on the
    same grid are reoriented with the volume's own orientation transform (canon), so voxels stay aligned."""

    def __init__(self, ctx: Context, img, rel: str):
        self.ctx, self.rel = ctx, rel
        self.ornt = nib.orientations.io_orientation(img.affine)
        self.data = self.canon(img).astype(np.float32)
        z = [0.0, 0.0, 0.0]
        for src, (dst, _) in enumerate(self.ornt):
            z[int(dst)] = float(img.header.get_zooms()[src])
        self.row_sp, self.col_sp = z[1], z[0]           # _display: rows follow voxel axis 1, columns axis 0
        t = min(self.row_sp, self.col_sp)
        h, w = round(self.data.shape[1] * self.row_sp / t), round(self.data.shape[0] * self.col_sp / t)
        self.f = _factor(h, w, ctx.args)

    def canon(self, img) -> np.ndarray:
        return nib.orientations.apply_orientation(np.asanyarray(img.dataobj), self.ornt)

    def label(self, lab3d: np.ndarray, z: int) -> np.ndarray:
        lab = np.ascontiguousarray(_display(lab3d[:, :, z])).astype(np.int32)
        _, lab = _square_pixels(np.zeros(lab.shape, np.uint8), lab, self.row_sp, self.col_sp)
        return np.repeat(np.repeat(lab, self.f, axis=0), self.f, axis=1) if self.f > 1 else lab

    def image(self, z: int) -> tuple[Path, list[int]]:
        """Write the slice PNG (deterministic per volume and slice); return its path and [w, h]."""
        key = (self.ctx.entry.get("source") or {}).get("download_group") or self.ctx.entry["id"]
        rng = random.Random(f"{key}::{self.rel}::{z}")
        img8 = _to_uint8(np.ascontiguousarray(_display(self.data[:, :, z])), "mri", rng, [])
        img8, _ = _square_pixels(np.ascontiguousarray(img8), np.zeros(img8.shape, np.int32), self.row_sp, self.col_sp)
        if self.f > 1:
            img8 = np.asarray(Image.fromarray(img8).resize((img8.shape[1] * self.f, img8.shape[0] * self.f),
                                                           Image.BICUBIC))
        path = self.ctx.raw / "_derived" / "slices" / f"{_safe(self.rel)}_ax{z:03d}_x{self.f}.png"
        _write_png(np.ascontiguousarray(img8), path)
        return path, [int(img8.shape[1]), int(img8.shape[0])]


def _clean(lm: np.ndarray, values: list[int], min_px: int, stats) -> np.ndarray:
    """Remove components smaller than min_px of each value (mask-cleaning leftovers)."""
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


def _boxes(lm: np.ndarray, v: int, min_px: int) -> list[list[float]]:
    lab, n = ndimage.label(lm == v, structure=EIGHT)
    found = []
    for i, sl in enumerate(ndimage.find_objects(lab), start=1):
        area = int((lab[sl] == i).sum())
        if area >= min_px:
            ys, xs = sl
            found.append((area, [float(xs.start), float(ys.start), float(xs.stop - xs.start), float(ys.stop - ys.start)]))
    found.sort(key=lambda t: (-t[0], t[1][1], t[1][0]))
    return [b for _, b in found]


def _union_box(lm: np.ndarray, v: int) -> list[float]:
    ys, xs = np.nonzero(lm == v)
    return [float(xs.min()), float(ys.min()), float(xs.max() - xs.min() + 1), float(ys.max() - ys.min() + 1)]


def _anatomy(ctx: Context, pmap: dict[str, str]) -> Iterator[dict]:
    """Modes gland and zones: label maps on the prostate/Images T2 volumes."""
    a = ctx.args
    mode = a["mode"]
    values = {int(k): v for k, v in a["mask_values"].items()}
    pattern = a["masks"] if isinstance(a["masks"], dict) else {next(iter(values)): a["masks"]}
    masks = {int(v): _by_patient(ctx.glob(g)) for v, g in pattern.items()}
    images = _by_patient(ctx.glob(a["images"]))
    min_area, box_min, k = int(a.get("min_area", 30)), int(a.get("box_min_area", 16)), int(a.get("max_slices", 12))
    for pid, img_path in sorted(images.items()):
        rel = img_path.relative_to(ctx.raw).as_posix()
        split = _official_split(ctx, pid)
        if not ctx.usable(split):                       # decided from the patient number, before any file is read
            continue
        if any(pid not in m for m in masks.values()):
            ctx.stats["skip:no_mask"] += 1
            continue
        img = nib.load(str(img_path))
        sl = Slicer(ctx, img, rel)
        lab = np.zeros(sl.data.shape[:3], np.int32)
        hit = np.zeros(sl.data.shape[:3], bool)
        for v, by_pid in sorted(masks.items()):
            mimg = nib.load(str(by_pid[pid]))
            if not _same_grid(mimg, img):
                ctx.stats["skip:mask_grid_mismatch"] += 1
                break
            fg = sl.canon(mimg) > 0
            both = fg & hit
            if both.any():
                ctx.stats["overlap_voxels_dropped"] += int(both.sum())
            lab[fg] = v
            lab[both] = 0
            hit |= fg
        else:
            group, side = _group_split(ctx, pid, rel, pmap)
            fpx = sl.f * sl.f
            for z in _pick((lab > 0).sum(axis=(0, 1)), min_area, k):
                lm = _clean(sl.label(lab, z), sorted(values), box_min * fpx, ctx.stats)
                present = [v for v in sorted(values) if (lm == v).any()]
                if not present:
                    ctx.stats["skip:slice_empty_after_cleaning"] += 1
                    continue
                if mode == "gland":
                    boxes = [_union_box(lm, present[0])]
                    box_labels = [values[present[0]]]
                else:
                    boxes, box_labels = [], []
                    for v in present:
                        bs = _boxes(lm, v, box_min * fpx)
                        boxes += bs
                        box_labels += [values[v]] * len(bs)
                ipath, size = sl.image(z)
                mpath = ctx.raw / "_derived" / "masks" / ctx.entry["id"] / f"{_safe(rel)}_ax{z:03d}_x{sl.f}.png"
                _write_png(lm.astype(np.uint8), mpath)
                labels = sorted({values[v] for v in present})
                rec = ctx.record(ipath, f"{rel}#axial{z}", split, group_override=group, labels=labels,
                                 boxes=boxes, box_labels=box_labels, mask=str(mpath),
                                 mask_values={str(v): values[v] for v in present}, mask_labels=labels,
                                 count=None, size=size)
                rec["split"], rec["sequence"] = side, "T2"
                yield rec


def _lesions(ctx: Context, pmap: dict[str, str]) -> Iterator[dict]:
    """Mode lesion: one record per finding and slice, the finding's ROI only (value 1 -> the finding's class)."""
    a = ctx.args
    seq = a["sequence"]
    tables = ctx.glob(a["labels_csv"])
    if len(tables) != 1:
        raise AdapterError(f"prostatex: need one class table for {a['labels_csv']!r}, found {tables}")
    with open(tables[0], newline="", encoding="utf-8-sig") as f:
        rows = {r[a["id_col"]].strip(): r for r in csv.DictReader(f)}
    skip = {str(v) for v in a.get("skip_values") or []}
    images = _by_patient(ctx.glob(a["images"]))
    rois: dict[str, Path] = {}
    for p in ctx.glob(a["masks"]):
        m = FINDING.match(p.name)
        if not m:
            raise AdapterError(f"prostatex: unparsed ROI name {p.name!r}")
        fid = f"{m.group(1)}_Finding{m.group(2)}"
        if fid in rois:
            raise AdapterError(f"prostatex: two {seq} ROIs for {fid}")
        rois[fid] = p
    if set(rois) != set(rows):
        ctx.stats["roi_table_mismatch"] += len(set(rois) ^ set(rows))
    by_patient: dict[str, list[str]] = defaultdict(list)
    for fid in sorted(rois):
        by_patient[fid[10:14]].append(fid)
    min_area, box_min, k = int(a.get("min_area", 20)), int(a.get("box_min_area", 9)), int(a.get("max_slices", 6))
    for pid, fids in sorted(by_patient.items()):
        split = _official_split(ctx, pid)
        if not ctx.usable(split):                       # decided from the patient number, before any file is read
            continue
        todo = []
        for fid in fids:
            row = rows.get(fid)
            if row is None:
                ctx.stats["skip:finding_not_in_table"] += 1
                continue
            raw_value = str(row[a["label_col"]]).strip()
            if raw_value in skip:
                ctx.stats[f"skip:value:{raw_value}"] += 1
                continue
            label = ctx.map_value(raw_value)
            if label is not None:
                todo.append((fid, label))
        if not todo:
            continue
        if pid not in images:
            ctx.stats["skip:no_volume"] += len(todo)
            continue
        img = nib.load(str(images[pid]))
        rel = images[pid].relative_to(ctx.raw).as_posix()
        group, side = _group_split(ctx, pid, rel, pmap)
        sl = Slicer(ctx, img, rel)
        fpx = sl.f * sl.f
        for fid, label in todo:
            mimg = nib.load(str(rois[fid]))
            if not _same_grid(mimg, img):
                ctx.stats["skip:roi_grid_mismatch"] += 1
                continue
            roi = (sl.canon(mimg) > 0).astype(np.int32)
            zs = _pick(roi.sum(axis=(0, 1)), min_area, k)
            if not zs:
                ctx.stats["skip:roi_below_min_area"] += 1
                continue
            ctx.stats["findings"] += 1
            for z in zs:
                lm = sl.label(roi, z)
                boxes = _boxes(lm, 1, box_min * fpx)
                if not boxes:
                    ctx.stats["slices_without_box"] += 1
                ipath, size = sl.image(z)
                tag = fid.split("_", 1)[1]
                mpath = ctx.raw / "_derived" / "masks" / ctx.entry["id"] / f"{_safe(rel)}_{tag}_ax{z:03d}_x{sl.f}.png"
                _write_png(lm.astype(np.uint8), mpath)
                rec = ctx.record(ipath, f"{rel}#{seq}:{tag}:axial{z}", split, group_override=group, labels=[label],
                                 boxes=boxes, box_labels=[label] * len(boxes), mask=str(mpath),
                                 mask_values={"1": label}, mask_labels=[label], count=None, size=size)
                rec["split"], rec["sequence"], rec["finding"] = side, seq, fid
                yield rec


def iter_records(ctx: Context) -> Iterator[dict]:
    mode = ctx.args.get("mode")
    if mode not in ("lesion", "gland", "zones"):
        raise AdapterError(f"prostatex: adapter_args.mode must be lesion, gland or zones, not {mode!r}")
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    if mode != "lesion" and not set(ctx.args["mask_values"].values()) <= natives:
        raise AdapterError(f"prostatex: mask_values name labels outside the entry: {sorted(natives)}")
    pmap = _picai_map(ctx)
    yield from (_lesions(ctx, pmap) if mode == "lesion" else _anatomy(ctx, pmap))
