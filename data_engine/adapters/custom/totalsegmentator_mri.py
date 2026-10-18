"""TotalSegmentator MRI v3.0.0 adapter (registry entry totalsegmentator_mri; download_group totalsegmentator_mri).

Layout (verified 2026-10-11): <raw>/Totalsegmentator_dataset_v300/ = meta.csv (';'-separated, UTF-8 BOM; 1,296 rows:
1,184 'train', 112 'test') + 1,296 folders sNNNN/, each with mri.nii.gz (3D int16) and segmentations/<class>.nii.gz:
50 binary masks named by the README total_mr class map (= the registry natives), sharing the image's shape and affine,
present even when the structure is absent.

Splits: meta.csv 'split' per image_id. adapter_args.exclude_ids (test in v1.0.0, train in v3.0.0) count as 'test'. The
split is decided from meta.csv before any file of a case is opened, so official test cases are never read.
Group (split.group_key case_id): the image_id, i.e. one MRI series. meta.csv has no patient id.

Label map per case:
  - every mask must have the image's shape, and the affine of a non-empty mask may differ from the image's only by
    float noise: the voxel grid may move by at most align_tol (default 0.25) x the smallest voxel spacing, else the
    case is skipped. In 5 train cases (s0104, s0209, s0283, s0285, s0298) the same 12 masks carry other affines: by
    0.02-0.07 mm in four, and by a shear term worth one voxel in s0104, where all 12 of those masks are empty.
  - nested_frac: a structure with >= this fraction of its voxels inside another structure's mask is dropped for the case.
    This removes label errors such as one clavicle mask lying inside the other, scapula_left/_right sharing 75%, a
    humerus inside the scapula, a heart or duodenum mask inside the liver. When the two are left/right counterparts,
    both are dropped, since one of them is mislabelled. Exception: adapter_args.nested_ok lists [smaller, larger] pairs
    whose containment is anatomy, not error (in a 160-case sample: intrahepatic portal vein 72-100% inside the liver
    mask, intrahepatic IVC, a gallbladder that the liver mask includes, iliac artery origins inside the aorta mask at
    the bifurcation); they stay, and painting puts the smaller structure on top.
  - laterality: if a left/right pair is present on both sides and the '_right' centroid is not on the patient's right
    (+x in the canonical RAS voxel grid), both are dropped for the case.
  - the remaining masks are painted largest first, so a smaller structure keeps its overlap with a larger one
    (boundary overlaps; vessels nested in organs). Pixel value = 1 + the class's index in the registry label list.
Slices: in the acquisition plane, i.e. along the canonical axis with the largest voxel spacing. A near-isotropic
volume (max/min spacing < iso_ratio; a 3D slab such as s0144, 312 x 112 x 384 voxels of ~1.1 mm, acquired coronally)
is sliced along the axis with the fewest voxels (ties: axial), so the slab is not cut across into thin strips.
Thick slices are never reformatted. Volumes are reoriented to RAS and displayed in
radiological convention by generic._display (axial: anterior up and patient right on the viewer's left; coronal:
superior up, patient right on the viewer's left; sagittal: superior up, anterior left); pixels are resampled to square.
Up to max_slices slices per case, evenly spaced over the slices with >= min_area labelled voxels. MRI intensity: one
percentile window per volume (lo/hi percentiles drawn once per case from mri_percentiles, over voxels above the minimum).
On each slice, components smaller than speck_area px are erased. On axial and coronal slices, small wrong-side
components of left/right pairs are erased (amos22._lateral_cleanup). On sagittal slices every left/right structure is
erased (sagittal_drop_lateral): one sagittal slice does not show which side of the body it comes from, so 'left femur'
vs 'right femur' could not be answered from the image. Components >= box_min_area px get a box.
Body part (the body_part_rule of the entry's first registry adapter_args): record field body_part = the region of metadata.per_class_overrides
shared by the most structures on the slice (ties -> larger total area; None when no present structure has an override).
build.metadata reads the override of labels[0], so labels[0] is set to the largest structure of that region, and the
other labels follow in sorted order (mask_labels stay sorted). Structures without an override (spine, aorta, back
muscles) never decide the region. meta.csv study_type is kept on the record (field study_type) but not used:
mapping it to the vocabulary is not defined in the registry.
Slices are written to <raw>/_derived/slices/. Cases are sliced by a process pool (adapter_args.workers) and yielded in
sorted order.
"""
from __future__ import annotations

import csv
import itertools
import os
import random
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.custom.amos22 import _erase_specks, _lateral_cleanup
from data_engine.adapters.generic import AXES, _display, _mask_record_fields, _square_pixels
from data_engine.guard import assert_not_quarantined


def grid_offset(a1: np.ndarray, a2: np.ndarray, shape: tuple[int, ...]) -> float:
    """Largest per-axis distance (mm) between the world positions of one voxel grid under two affines (an affine map
    attains it at a corner voxel)."""
    corners = np.array(list(itertools.product(*[(0, s - 1) for s in shape[:3]])), dtype=float)
    pts = np.c_[corners, np.ones(len(corners))]
    return float(np.abs(pts @ (np.asarray(a1, float) - np.asarray(a2, float)).T)[:, :3].max())


def lateral_pairs(names: list[str]) -> list[tuple[int, int]]:
    """[(index of '<x>_right', index of '<x>_left'), ...] over the class list."""
    pos = {n: i for i, n in enumerate(names)}
    return [(pos[n], pos[n[:-6] + "_left"]) for n in names if n.endswith("_right") and n[:-6] + "_left" in pos]


def _slice_case(job: dict) -> tuple[list[tuple[str, str, str, int, dict]], dict]:
    """Worker: build the case label map, slice it, write PNGs; returns [(image, mask, axis, index, fields)] + stats."""
    import nibabel as nib
    p = job["params"]
    names: list[str] = p["classes"]
    stats: Counter = Counter()
    vol = nib.as_closest_canonical(nib.load(job["image"]))
    data = np.ascontiguousarray(np.asanyarray(vol.dataobj))      # reorientation can leave a permuted/flipped view
    if data.ndim != 3:
        stats["skip:not_3d"] += 1
        return [], dict(stats)
    zooms = [float(z) for z in vol.header.get_zooms()[:3]]
    masks: dict[int, np.ndarray] = {}
    float_noise = False
    for k, name in enumerate(names):
        f = Path(job["seg_dir"]) / f"{name}.nii.gz"
        if not f.exists():
            stats["missing_mask_file"] += 1
            continue
        m = nib.as_closest_canonical(nib.load(str(f)))
        if m.shape != data.shape:
            stats["skip:mask_shape_mismatch"] += 1
            return [], dict(stats)
        a = np.ascontiguousarray(np.asanyarray(m.dataobj) > 0)
        if not a.any():                                         # an empty mask has no geometry to check
            continue
        off = grid_offset(m.affine, vol.affine, data.shape)
        if off > p["align_tol"] * min(zooms):                   # the mask grid is not the image grid
            stats["skip:mask_affine_mismatch"] += 1
            return [], dict(stats)
        float_noise |= off > 1e-3
        masks[k] = a
    if float_noise:
        stats["cases_mask_affine_float_noise"] += 1
    if not masks:
        stats["skip:no_labelled_voxels"] += 1
        return [], dict(stats)
    ks = sorted(masks)
    size = {k: int(masks[k].sum()) for k in ks}
    pairs = lateral_pairs(names)
    partner = {r: l for r, l in pairs} | {l: r for r, l in pairs}
    drop: set[int] = set()
    cnt = np.zeros(data.shape, np.uint8)                       # structures overlapping a voxel
    for k in ks:
        cnt += masks[k]
    idx = np.flatnonzero(cnt >= 2)
    del cnt
    if len(idx):
        mat = np.stack([masks[k].ravel()[idx] for k in ks], axis=1).astype(np.float32)
        ov = mat.T @ mat
        nested_ok = {tuple(x) for x in p["nested_ok"]}
        for i, j in itertools.combinations(range(len(ks)), 2):
            a, b = ks[i], ks[j]
            if ov[i, j] >= p["nested_frac"] * min(size[a], size[b]):
                small = a if (size[a], a) < (size[b], b) else b
                big = b if small == a else a
                if (names[small], names[big]) in nested_ok:            # anatomically expected containment
                    stats[f"kept_nested:{names[small]}"] += 1
                    continue
                hit = {a, b} if partner.get(a) == b else {small}
                drop |= hit
                for k in hit:
                    stats[f"dropped_nested:{names[k]}"] += 1
    for r, l in pairs:                                         # whole-case laterality: '_right' must lie at +x
        if r in masks and l in masks and r not in drop and l not in drop and min(size[r], size[l]) >= 50:
            xr = masks[r].sum(axis=(1, 2)) @ np.arange(data.shape[0]) / size[r]
            xl = masks[l].sum(axis=(1, 2)) @ np.arange(data.shape[0]) / size[l]
            if xr <= xl:
                drop |= {r, l}
                stats[f"dropped_lateral_swap:{names[r][:-6]}"] += 1
    lab = np.zeros(data.shape, np.uint8)
    for k in sorted((k for k in ks if k not in drop), key=lambda k: (-size[k], k)):
        lab[masks[k]] = k + 1
    del masks
    values = {k + 1: n for k, n in enumerate(names)}
    lat_vals = sorted({v + 1 for pr in pairs for v in pr})
    pairs_v = [(r + 1, l + 1) for r, l in pairs]
    if max(zooms) / min(zooms) >= p["iso_ratio"]:
        ax = int(np.argmax(zooms))                              # 2D acquisition: the thick-slice axis
    else:                                                       # near-isotropic 3D slab: its partition axis
        ax = min(range(3), key=lambda d: (data.shape[d], d != AXES["axial"], d))
    axis_name = {v: k for k, v in AXES.items()}[ax]
    stats[f"plane:{axis_name}"] += 1
    rng = random.Random(job["seed"])
    vmin = float(data.min())
    sample = data[data > vmin][::7].astype(np.float32)
    if sample.size == 0:
        stats["skip:constant_volume"] += 1
        return [], dict(stats)
    lo = float(np.percentile(sample, rng.uniform(*p["mri_percentiles"][0])))
    hi = float(np.percentile(sample, rng.uniform(*p["mri_percentiles"][1])))
    hi = hi if hi > lo else lo + 1.0
    area = (lab > 0).sum(axis=tuple(d for d in range(3) if d != ax))
    sl = [i for i in range(data.shape[ax]) if area[i] >= p["min_area"]]
    k = p["max_slices"]
    if len(sl) > k:
        sl = [sl[round(j * (len(sl) - 1) / (k - 1))] for j in range(k)] if k > 1 else [sl[len(sl) // 2]]
    rem = [d for d in range(3) if d != ax]
    regions = p["regions"]
    out_dir = Path(job["out_dir"])
    out = []
    for i in sl:
        img2d = _display(np.take(data, i, axis=ax)).astype(np.float32)
        lab2d = _display(np.take(lab, i, axis=ax)).astype(np.int32)
        img8 = (np.clip((img2d - lo) / (hi - lo), 0, 1) * 255).round().astype(np.uint8)
        img8, lab2d = _square_pixels(np.ascontiguousarray(img8), np.ascontiguousarray(lab2d),
                                     row_sp=zooms[rem[1]], col_sp=zooms[rem[0]])
        lab2d = _erase_specks(lab2d, sorted(values), p["speck_area"])
        if axis_name in ("axial", "coronal"):                   # columns run patient right -> left
            lab2d, n_erased = _lateral_cleanup(lab2d, pairs_v, p["lateral_speck_area"])
            if n_erased:
                stats["lateral_specks_erased"] += n_erased
        elif p["sagittal_drop_lateral"]:
            hit = np.isin(lab2d, lat_vals)
            if hit.any():
                stats["sagittal_lateral_labels_erased"] += len(np.unique(lab2d[hit]))
                lab2d = np.where(hit, 0, lab2d)
        fields = _mask_record_fields(lab2d, values, p["box_min_area"])
        if not fields["mask_labels"]:
            stats["skip:empty_slice"] += 1
            continue
        px = {values[v]: int(n) for v, n in zip(*np.unique(lab2d[lab2d > 0], return_counts=True))}
        votes: dict[str, list[int]] = {}
        for n, a in px.items():
            if regions.get(n):
                votes.setdefault(regions[n], []).append(a)
        body_part = max(votes, key=lambda r: (len(votes[r]), sum(votes[r]), r)) if votes else None
        lead = max((n for n in px if body_part and regions.get(n) == body_part), key=lambda n: (px[n], n), default=None)
        fields["labels"] = ([lead] if lead else []) + [n for n in fields["mask_labels"] if n != lead]
        fields["body_part"] = body_part
        stem = f"{job['case']}_{axis_name[:3]}{i:04d}"
        ipath, mpath = out_dir / f"{stem}.png", out_dir / f"{stem}_mask.png"
        Image.fromarray(img8).save(ipath)
        Image.fromarray(lab2d.astype(np.uint8)).save(mpath)
        out.append((str(ipath), str(mpath), axis_name, i, fields))
    return out, dict(stats)


def _run(jobs: list[dict], workers: int):
    """(job, result) in job order; at most 2 x workers cases in flight, pending ones cancelled on early exit."""
    if workers <= 1:
        for job in jobs:
            yield job, _slice_case(job)
        return
    ex = ProcessPoolExecutor(max_workers=workers)
    try:
        it = iter(jobs)
        pending = deque((job, ex.submit(_slice_case, job)) for job in itertools.islice(it, 2 * workers))
        while pending:
            job, fut = pending.popleft()
            res = fut.result()
            nxt = next(it, None)
            if nxt is not None:
                pending.append((nxt, ex.submit(_slice_case, nxt)))
            yield job, res
    finally:
        ex.shutdown(wait=True, cancel_futures=True)


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    root = ctx.raw / a.get("root", "Totalsegmentator_dataset_v300")
    exclude = set(a.get("exclude_ids") or [])
    names = [lab["native"] for lab in ctx.entry["labels"]]
    if len(names) > 255:
        raise AdapterError("totalsegmentator_mri: more than 255 classes do not fit the uint8 label map")
    with open(ctx.raw / a.get("meta_csv", f"{root.name}/meta.csv"), newline="", encoding="utf-8-sig") as f:
        meta = {r["image_id"].strip(): r for r in csv.DictReader(f, delimiter=a.get("meta_sep", ";"))}
    cases = []
    for cid in sorted(meta):
        row = meta[cid]
        split = "test" if cid in exclude else (ctx._alias(row.get("split", "")) or "unknown")
        if not ctx.usable(split):                                # decided from meta.csv, before any file is opened
            continue
        img = root / cid / "mri.nii.gz"
        if not img.exists():
            ctx.stats["skip:missing_volume"] += 1
            continue
        cases.append((cid, img, split, row.get("study_type", "").strip() or None))
    regions = {n: (o or {}).get("body_part") for n, o in
               ((ctx.entry.get("metadata") or {}).get("per_class_overrides") or {}).items()}
    out_dir = ctx.raw / "_derived" / "slices"
    out_dir.mkdir(parents=True, exist_ok=True)
    unknown = sorted({n for pair in a.get("nested_ok") or [] for n in pair} - set(names))
    if unknown:
        raise AdapterError(f"totalsegmentator_mri: nested_ok names unknown classes {unknown}")
    params = {"classes": names, "regions": regions, "nested_frac": float(a.get("nested_frac", 0.5)),
              "nested_ok": [list(x) for x in a.get("nested_ok") or []],
              "align_tol": float(a.get("align_tol", 0.25)),
              "iso_ratio": float(a.get("iso_ratio", 1.2)), "max_slices": int(a.get("max_slices", 12)),
              "min_area": int(a.get("min_area", 30)), "speck_area": int(a.get("speck_area", 20)),
              "box_min_area": int(a.get("box_min_area", 16)),
              "lateral_speck_area": int(a.get("lateral_speck_area", a.get("box_min_area", 16))),
              "sagittal_drop_lateral": bool(a.get("sagittal_drop_lateral", True)),
              "mri_percentiles": [tuple(x) for x in a.get("mri_percentiles", [[0.0, 1.0], [99.0, 99.9]])]}
    jobs = [{"image": str(img), "seg_dir": str(img.parent / "segmentations"), "case": cid, "out_dir": str(out_dir),
             "params": params, "seed": f"{ctx.entry['id']}::{cid}", "meta": (split, study)}
            for cid, img, split, study in cases]
    for job, (slices, stats) in _run(jobs, int(a.get("workers", 8))):
        ctx.stats.update(stats)
        split, study = job["meta"]
        ctx.stats[f"cases:{split}"] += 1
        if not slices:
            ctx.stats["cases_without_slices"] += 1
        rel_case = Path(job["image"]).relative_to(ctx.raw).as_posix()
        for ipath, mpath, axis_name, i, fields in slices:
            yield ctx.record(Path(ipath), f"{rel_case}#{axis_name}{i}", split, mask=mpath, group_override=job["case"],
                             study_type=study, **fields)
