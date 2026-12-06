"""Cardiac MRI label volumes cut along their stored slice axis, never resliced: registry entries mnms2_structures and
mnms2_pathology (download_group mnms2) and myops2020_cardiac (download_group myops2020), each naming this module in
adapter_args.module. Both releases are BLOCKED (tier C, no permission yet), so the module was written at registration
and runs only on synthetic releases until an approval and a stamp exist (tests/test_cmr_native_slices.py).

Why not the generic nifti_seg: it reorients every volume to RAS before cutting, and cardiac short- and long-axis stacks
are oblique, so its 'axial' cut would cross the stack (see the mnms_structures adapter notes). Here a slice is
data[:, :, z] of the file as stored, shown transposed (the ACDC / M&Ms display), with square pixels.

adapter_args:
  labels_glob        glob (relative to the raw folder) of the label volumes
  subject_re         regex with a group 'subject', searched in the label file's relative path
  training_subjects  the subject ids of the release's official TRAINING split. Required: while it is null the adapter
                     stops before any file is read, so no study is opened before the intake has fixed the partition
                     from the release itself. A subject outside the list is official 'test' (never opened).
  images             [{replace: [label suffix, image suffix], name: tag, remap: {value: value}}]: the image volume(s)
                     of a label volume (same grid required); remap merges label values for that image (e.g. pathology
                     values into the myocardium on a sequence that does not show them)
  mask_values        {voxel value: registry native}
  study_labels       optional {table, subject_col, label_col}: a csv of the release; each record then carries the
                     study's label (label_values maps the table's strings to natives) instead of masks (pathology
                     entries); a subject without a row is skipped
  max_slices (8), min_area (30), box_min_area (16)
Records: one per kept slice and image; group = subject (all its slices, views and sequences on one side of the holdout).
"""
from __future__ import annotations

import csv
import random
import re
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.generic import _mask_record_fields, _square_pixels, _to_uint8
from data_engine.guard import assert_not_quarantined


def pick(idx: list[int], k: int) -> list[int]:
    """Up to k indices evenly spread over idx, the first and last kept."""
    if len(idx) <= k:
        return idx
    if k == 1:
        return [idx[len(idx) // 2]]
    return [idx[round(j * (len(idx) - 1) / (k - 1))] for j in range(k)]


def image_path(label_rel: str, replace: list[str]) -> str:
    old, new = replace
    if not label_rel.endswith(old):
        raise AdapterError(f"cmr_native_slices: label {label_rel!r} does not end with {old!r}")
    return label_rel[: -len(old)] + new


def study_table(ctx: Context) -> dict[str, str] | None:
    spec = ctx.args.get("study_labels")
    if not spec:
        return None
    lv = ctx.args.get("label_values") or {}
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    if not lv or not {v for v in lv.values() if v is not None} <= natives:
        raise AdapterError("cmr_native_slices: study_labels needs label_values mapping the table's strings to registry "
                           "natives (set at intake)")
    with open(ctx.raw / spec["table"], newline="") as f:
        rows = list(csv.DictReader(f))
    out = {}
    for r in rows:
        native = ctx.map_value(r[spec["label_col"]])
        if native is not None:
            out[str(r[spec["subject_col"]]).strip()] = native
    return out


def iter_records(ctx: Context) -> Iterator[dict]:
    import nibabel as nib
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    if a.get("training_subjects") is None:
        raise AdapterError("cmr_native_slices: adapter_args.training_subjects is not set; it is fixed at intake from the "
                           "release's own partition, before any study is read")
    train = {str(s) for s in a["training_subjects"]}
    values = ctx.mask_value_map()
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    studies = study_table(ctx)
    if studies is None and not set(values.values()) <= natives:
        raise AdapterError(f"cmr_native_slices: mask_values name {sorted(set(values.values()) - natives)}")
    k, min_area, box_min = int(a.get("max_slices", 8)), int(a.get("min_area", 30)), int(a.get("box_min_area", 16))
    out_dir = ctx.work / "slices"
    out_dir.mkdir(parents=True, exist_ok=True)
    pattern = re.compile(a["subject_re"])
    for lab_path in ctx.glob(a["labels_glob"]):
        rel = lab_path.relative_to(ctx.raw).as_posix()
        m = pattern.search(rel)
        if not m:
            raise AdapterError(f"cmr_native_slices: subject_re finds no subject in {rel!r}")
        subject = m["subject"]
        split = "train" if subject in train else "test"
        if not ctx.usable(split):                       # decided from the name before the volume is opened
            continue
        study = None
        if studies is not None:
            study = studies.get(subject)
            if study is None:
                ctx.stats["skip:no_study_label"] += 1
                continue
        assert_not_quarantined(lab_path)
        seg = nib.load(str(lab_path))
        lab = np.asanyarray(seg.dataobj).astype(np.int32)
        if lab.ndim != 3:
            raise AdapterError(f"cmr_native_slices: {rel} has {lab.ndim} dimensions, expected 3")
        zooms = [float(z) for z in seg.header.get_zooms()[:3]]
        for spec in a["images"]:
            irel = image_path(rel, spec["replace"])
            ipath = ctx.raw / irel
            if not ipath.is_file():
                raise AdapterError(f"cmr_native_slices: image {irel} of label {rel} is missing")
            vol = np.asanyarray(nib.load(str(ipath)).dataobj).astype(np.float32)
            if vol.shape != lab.shape:
                raise AdapterError(f"cmr_native_slices: {irel} {vol.shape} and {rel} {lab.shape} differ")
            lm = lab.copy()
            for src, dst in (spec.get("remap") or {}).items():
                lm[lab == int(src)] = int(dst)
            fg = np.isin(lm, list(values))
            area = fg.sum(axis=(0, 1))
            idx = [z for z in range(lm.shape[2]) if area[z] >= min_area]
            rng = random.Random(f"{ctx.entry['id']}::{subject}::{spec.get('name', '')}")
            safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", irel)
            for z in pick(idx, k):
                img8 = _to_uint8(vol[:, :, z].T, "mri", rng, None)
                l2d = np.where(np.isin(lm[:, :, z].T, list(values)), lm[:, :, z].T, 0)
                img8, l2d = _square_pixels(np.ascontiguousarray(img8), np.ascontiguousarray(l2d),
                                           row_sp=zooms[1], col_sp=zooms[0])
                ifile = out_dir / f"{safe}_z{z:03d}.png"
                Image.fromarray(img8).save(ifile)
                tag = f"{irel}#z{z}"
                if study is not None:
                    yield ctx.record(ifile, tag, split, labels=[study], size=[int(img8.shape[1]), int(img8.shape[0])],
                                     group_override=subject)
                    continue
                fields = _mask_record_fields(l2d, values, box_min)
                if not fields["mask_labels"]:
                    continue
                mfile = out_dir / f"{safe}_z{z:03d}_mask.png"
                Image.fromarray(l2d.astype(np.uint16 if l2d.max() > 255 else np.uint8)).save(mfile)
                yield ctx.record(ifile, tag, split, mask=str(mfile), group_override=subject, **fields)
