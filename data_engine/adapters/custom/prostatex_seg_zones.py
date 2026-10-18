"""PROSTATEx-Seg-Zones adapter (registry entry prostatex_seg_zones, download_group prostatex_seg_zones).

Layout (TCIA NBIA download of both manifests, verified 2026-10-11): <raw>/_fetch/tcia/ProstateX-NNNN/<SeriesInstanceUID>/
holds 98 patient folders with two series each: one DICOM SEG (a single multi-frame file, Manufacturer QIICR / dcmqi)
and the axial T2 series it references (SeriesDescription t2_tse_tra, 19-25 slices; 384 x 384 at 0.5 mm in 65 of the
70 usable patients). <raw>/_fetch/tcia/_manifests/ holds the two .tcia manifests and is not read.

Patients: there is no official split. The 28 patients from the PROSTATEx test cohort (adapter_args.exclude_patients,
IDs 0204 upward) are skipped by folder name before any of their files is read, so 70 patients are used.

Segments: every usable SEG has the same table (SegmentationType BINARY, Explicit VR Little Endian, 1-bit frames):
  1 'Peripheral zone of prostate', 2 'Transition zone of prostate', 3 'Prostatic Urethra' (SegmentDescription
  'Distal prostatic urethra'), 4 'Anterior fibromuscular stroma of prostate'.
A segment's label is its SegmentLabel (the attribute named by adapter_args.segment_label_attr), mapped through
label_values when given; these strings are the registry natives. A patient with an unmapped segment that has
foreground is skipped whole (stats skip:unmapped_segment), so no class is silently missing from a slice.
Frames are matched to T2 slices by the referenced SOP Instance UID of each frame (DerivationImageSequence ->
SourceImageSequence), never by file order; the frame's ImagePositionPatient must equal the slice's (within
position_tol mm), and its size the slice's size, or the patient is skipped (stats skip:frame_slice_mismatch).
Segments never overlap (checked on all 70 SEGs), so one label map holds them: value i = the i-th registry label;
a slice with overlapping segments would be skipped (stats skip:overlapping_segments).

Cleaning: the masks carry 1-5 px specks (69 peripheral zone, 53 transition zone and 21 stroma components under
9 px; the urethra is always one component of at least 27 px). Components under min_component px are erased, so
masks, label sets and boxes agree. Boxes are the 8-connected components of each class (box_min_area px).

Slices: per patient, the slices with at least min_area labelled pixels after cleaning (14-24 per patient), ordered
along the slice normal and thinned to at most max_slices evenly spaced ones. Orientation: every T2 series is
oblique-axial with row direction ~ patient left and column direction ~ posterior (tilted by up to ~16 degrees about
the left-right axis), so the stored pixel array is already the radiological view (anterior up, patient right on
the viewer's left); a series whose direction cosines point the other way is flipped to it, and a non-axial series
is skipped. Each slice is windowed per slice between low and high percentiles of its non-background values (generic
nifti_seg rule, deterministic per patient), resampled to square pixels if needed, and written with its label map
to <raw>/_derived/slices/<patient>/.

Groups and holdout: the group is the 4-digit ProstateX ID (adapter_args group_from), the same group string the
prostatex_* entries use. Their holdout key is their download_group 'prostatex', so with holdout_namespace
'prostatex' each patient lands on the same side of the internal holdout in every ProstateX entry.
"""
from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Iterator

import numpy as np
import pydicom
from PIL import Image
from scipy import ndimage

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.generic import _mask_record_fields, _square_pixels, _to_uint8
from data_engine.adapters.masks import EIGHT


def _save_png(arr: np.ndarray, path: Path) -> None:
    tmp = path.with_name(f".{os.getpid()}.{path.name}")
    Image.fromarray(arr).save(tmp, format="PNG")
    tmp.replace(path)


def _series(patient_dir: Path) -> tuple[list[Path], list[Path]]:
    """(SEG files, MR files) of a patient folder, told apart by the Modality of each series' first file."""
    segs, mrs = [], []
    for s in sorted(p for p in patient_dir.iterdir() if p.is_dir()):
        files = sorted(s.glob("*.dcm"))
        if not files:
            continue
        mod = pydicom.dcmread(files[0], stop_before_pixels=True).Modality
        if mod == "SEG":
            segs += files
        elif mod == "MR":
            mrs.append(s)
    return segs, mrs


def _clean(lm: np.ndarray, min_component: int) -> np.ndarray:
    """Erase 8-connected components smaller than min_component pixels, class by class."""
    out = lm.copy()
    for v in [int(u) for u in np.unique(lm) if u]:
        cc, n = ndimage.label(lm == v, structure=EIGHT)
        if n:
            sizes = np.bincount(cc.ravel())
            small = np.nonzero(sizes < min_component)[0]
            small = small[small > 0]
            if len(small):
                out[np.isin(cc, small)] = 0
    return out


def _display_flips(iop: np.ndarray) -> tuple[bool, bool] | None:
    """(flip rows, flip columns) that bring an axial slice to the radiological view, or None if not axial.
    DICOM rows run along the column direction cosine (iop[3:]) and columns along the row direction cosine (iop[:3])."""
    row_dir, col_dir = iop[:3], iop[3:]
    if int(np.argmax(np.abs(row_dir))) != 0 or int(np.argmax(np.abs(col_dir))) != 1:
        return None
    return bool(col_dir[1] < 0), bool(row_dir[0] < 0)


def _segment_frames(ctx: Context, seg_path: Path, natives: dict[str, int]):
    """{referenced SOP Instance UID: [(label index, HxW bool, ImagePositionPatient)]} plus the frame size, or None
    (with a stats key) when a segment with foreground cannot be mapped to a registry label."""
    a = ctx.args
    ds = pydicom.dcmread(seg_path)
    if ds.Modality != "SEG":
        raise AdapterError(f"{seg_path}: not a SEG")
    attr = a.get("segment_label_attr", "SegmentLabel")
    seg_index: dict[int, int | None] = {}
    for s in ds.SegmentSequence:
        native = ctx.map_value(str(s.get(attr, "")))
        seg_index[int(s.SegmentNumber)] = natives.get(native) if native is not None else 0
    px = ds.pixel_array
    if px.ndim == 2:
        px = px[None]
    if ds.SegmentationType == "FRACTIONAL":
        px = px >= (int(ds.MaximumFractionalValue) + 1) // 2
    frames: dict[str, list] = {}
    for i, fr in enumerate(ds.PerFrameFunctionalGroupsSequence):
        sn = int(fr.SegmentIdentificationSequence[0].ReferencedSegmentNumber)
        m = px[i] > 0
        if not m.any():
            continue
        idx = seg_index.get(sn)
        if idx is None:
            ctx.stats["skip:unmapped_segment"] += 1
            return None, None
        if idx == 0:                                    # mapped to null via label_values: dropped on purpose
            continue
        src = fr.DerivationImageSequence[0].SourceImageSequence[0].ReferencedSOPInstanceUID
        ipp = np.array([float(v) for v in fr.PlanePositionSequence[0].ImagePositionPatient])
        frames.setdefault(str(src), []).append((idx, m, ipp))
    return frames, (int(ds.Rows), int(ds.Columns))


def _picai_map(ctx: Context) -> dict[str, str]:
    """ProstateX number -> PI-CAI patient_id, copied once from the prostatex entry's persisted map (sha256-checked
    there against picai_labels ProstateX-mapping.json) into this group's own _derived/, so it survives raw release."""
    import json
    import shutil
    dst = ctx.raw / "_derived" / "prostatex_to_picai_patient.json"
    if not dst.exists():
        src = ctx.raw.parent / ctx.args["group_map_source"] if ctx.args.get("group_map_source") else None
        if src is None or not src.exists():
            raise AdapterError(f"prostatex_seg_zones: PI-CAI patient map not found ({src}); run the prostatex adapter first")
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
    return json.loads(dst.read_text())["map"]


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    pmap = _picai_map(ctx) if a.get("group_map_source") else {}
    labels = [lab["native"] for lab in ctx.entry["labels"]]
    natives = {n: i + 1 for i, n in enumerate(labels)}
    values = {i + 1: n for i, n in enumerate(labels)}
    excluded = set(a.get("exclude_patients") or [])
    min_component, min_area = int(a.get("min_component", 9)), int(a.get("min_area", 10))
    box_min_area, k_max = int(a.get("box_min_area", 9)), int(a.get("max_slices", 12))
    tol = float(a.get("position_tol", 0.01))
    root = ctx.raw / a.get("root", "_fetch/tcia")
    if not root.is_dir():
        raise AdapterError(f"missing {root}")
    out_root = ctx.raw / "_derived" / "slices"
    for pdir in sorted(root.glob(a.get("patient_glob", "ProstateX-[0-9][0-9][0-9][0-9]"))):
        if not pdir.is_dir():
            continue
        rel_p = pdir.relative_to(ctx.raw).as_posix()
        split = ctx.official_split(rel_p)
        if not ctx.usable(split):
            continue
        if pdir.name in excluded:                       # decided from the folder name, before any file is read
            ctx.stats["skip:excluded_patient"] += 1
            continue
        segs, mrs = _series(pdir)
        if len(segs) != 1 or len(mrs) != 1:
            ctx.stats["skip:series_layout"] += 1
            continue
        frames, fsize = _segment_frames(ctx, segs[0], natives)
        if frames is None:
            continue
        slices = []
        for f in sorted(mrs[0].glob("*.dcm")):
            ds = pydicom.dcmread(f)
            slices.append((f, ds))
        by_uid = {str(ds.SOPInstanceUID): (f, ds) for f, ds in slices}
        if not set(frames) <= set(by_uid):
            ctx.stats["skip:frame_slice_mismatch"] += 1
            continue
        ok = True
        for uid, items in frames.items():
            ds = by_uid[uid][1]
            ipp = np.array([float(v) for v in ds.ImagePositionPatient])
            if (int(ds.Rows), int(ds.Columns)) != fsize or any(np.abs(p - ipp).max() > tol for _, _, p in items):
                ok = False
        if not ok:
            ctx.stats["skip:frame_slice_mismatch"] += 1
            continue
        iop = np.array([float(v) for v in slices[0][1].ImageOrientationPatient])
        normal = np.cross(iop[:3], iop[3:])
        flips = _display_flips(iop)
        if flips is None:
            ctx.stats["skip:non_axial_series"] += 1
            continue
        # label map per referenced slice, cleaned; slices ordered along the normal
        cand = []
        for uid, items in frames.items():
            lm = np.zeros(fsize, np.uint8)
            overlap = False
            for idx, m, _ in items:
                overlap |= bool((lm[m] > 0).any())
                lm[m] = idx
            if overlap:
                ctx.stats["skip:overlapping_segments"] += 1
                continue
            lm = _clean(lm, min_component)
            if int((lm > 0).sum()) < min_area:
                continue
            ds = by_uid[uid][1]
            pos = float(np.dot(normal, [float(v) for v in ds.ImagePositionPatient]))
            cand.append((pos, uid, lm))
        cand.sort(key=lambda t: t[0])
        if len(cand) > k_max:
            cand = [cand[round(j * (len(cand) - 1) / (k_max - 1))] for j in range(k_max)] if k_max > 1 else [cand[len(cand) // 2]]
        ctx.stats["patients"] += 1
        rng = random.Random(f"{ctx.entry['id']}::{pdir.name}")
        out = out_root / pdir.name
        out.mkdir(parents=True, exist_ok=True)
        for k, (pos, uid, lm) in enumerate(cand):
            f, ds = by_uid[uid]
            img = ds.pixel_array.astype(np.float32)
            if img.shape != lm.shape:
                ctx.stats["skip:mask_size_mismatch"] += 1
                continue
            if flips[0]:
                img, lm = img[::-1], lm[::-1]
            if flips[1]:
                img, lm = img[:, ::-1], lm[:, ::-1]
            img8 = _to_uint8(np.ascontiguousarray(img), a.get("intensity", "mri"), rng, [])
            row_sp, col_sp = (float(v) for v in ds.PixelSpacing)
            img8, lab2d = _square_pixels(img8, np.ascontiguousarray(lm).astype(np.int32), row_sp=row_sp, col_sp=col_sp)
            lab2d = lab2d.astype(np.int32)
            fields = _mask_record_fields(lab2d, values, box_min_area)
            if not fields["mask_labels"]:
                continue
            inst = int(getattr(ds, "InstanceNumber", 0) or 0)
            stem = f"{pdir.name}_i{inst:03d}"
            ipath, mpath = out / f"{stem}.png", out / f"{stem}_mask.png"
            _save_png(img8, ipath)
            _save_png(lab2d.astype(np.uint8), mpath)
            rel = f.relative_to(ctx.raw).as_posix()
            rec = ctx.record(ipath, rel, split, mask=str(mpath), **fields)
            ns = a.get("holdout_namespace")
            if pmap:        # same group string as prostatex_* / picai_*: the PI-CAI patient_id when mapped
                rec["group"] = pmap.get(rec["group"], rec["group"])
            if ns:          # hash under the shared key (picai_c), so shared patients land on the same side everywhere
                rec["split"] = Context({"id": ns}, ctx.raw, ctx.work, a).assign(rec["group"])
            yield rec
