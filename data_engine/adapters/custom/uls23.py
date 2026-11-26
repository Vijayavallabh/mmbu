"""ULS23 novel-data adapter (registry uls23_bone_lesion, uls23_pancreas_lesion, uls23_deeplesion3d_lesion; download_group
uls23). One module serves the three entries: adapter_args.mode (bone | pancreas | deeplesion3d) selects the subset.

Layout (verified 2026-11-26) under <raw> = /home/prachh/work/mmbu/raw/uls23, written by data_engine.download (spanned
range fetch of the stored inner zips + the GitHub archive with its member list, fetch_lists/uls23_members.json):
  ULS23/novel_data/<subset>/images/<stem>.nii.gz      one 256 x 256 x 128 CT volume of interest (VOI) per lesion, stored
      as float32 (256, 256, 128, 1) (vol3 drops the time axis); only the VOIs with a label at the pinned commit were
      transferred, and for DeepLesion3D only VOIs of DeepLesion official TRAINING key slices (the 250 VOIs of DeepLesion
      val/test patients were never requested).
  ULS23-<sha>/annotations/ULS23/novel_data/<subset>/labels/<stem>.nii.gz.zip   one zipped NIfTI mask per VOI (<stem>.nii.gz,
      float32 0/1 on the VOI's grid; compared on the raw affines and reoriented exactly as its VOI).
Intensity (adapter_args.hu_offset_rule 'min>=0', to_hu): the release mixes two storage conventions. A VOI whose minimum
is >= 0 stores HU + 1024 and is shifted by -1024 (stats hu_offset_1024); a VOI with a negative minimum is HU as stored
(stats hu_as_stored).
Splits: bone and pancreas are all official ULS23 training data. DeepLesion3D: a VOI is 'train' only when its key slice
(<patient>_<study>_<series>_<slice>) is on the member list's dl3d table (DeepLesion DL_info.csv Train_Val_Test == 1, as
applied by the deeplesion_lesion entry) and on fetch_lists/deeplesion_lesion_members.json; anything else is 'test' and is
never opened. A VOI without a label is skipped before any read (require_label).
Labels: every non-zero voxel of the VOI's mask is the one lesion (registry native per mode); records carry one label,
the mask (value 1) and one box over all lesion pixels of the rendered slice. Only the VOI's central lesion is annotated,
so detection_ok is false (no detection or counting task).
Groups: bone_NNNNN / diag_pancreas_NNNN / the 6-digit DeepLesion patient. Bone group_check: VOIs of different bone IDs
whose voxel grids align (same spacing and direction, offsets an integer number of voxels) and overlap are compared on the
overlap; identical voxels mean one scan, and the IDs are merged into the smallest one (stats group_check_merged). The
holdout is core's group hash keyed by the download group, or by holdout_namespace (deeplesion3d: 'deeplesion_lesion', so a
DeepLesion patient sits on the same side as in the deeplesion_lesion entry).
Slices: VOIs are reoriented to RAS (nibabel as_closest_canonical; the publisher already reoriented to RAS before cropping)
and axial slices shown in radiological convention with square pixels. Qualifying slices hold >= min_area lesion voxels;
the lesion's largest cross-section plus evenly spaced picks over the other qualifying slices, max_slices_per_lesion in
all. Window per slice: one of ct_windows ([center, width] HU) from a generator seeded by (download group, VOI, slice), or
for deeplesion3d the key slice's DICOM window from DL_info.csv ([min, max] HU, member list dl3d table). msv_ok = the
largest cross-section.
"""
from __future__ import annotations

import gzip
import io
import json
import os
import random
import re
import zipfile
from collections import Counter
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.custom.organ_slices import even_picks, run_jobs
from data_engine.adapters.generic import _display, _square_pixels
from data_engine.guard import assert_not_quarantined

SUBSET = {"bone": "ULS23_Radboudumc_Bone", "pancreas": "ULS23_Radboudumc_Pancreas", "deeplesion3d": "ULS23_DeepLesion3D"}
LISTS = Path(__file__).resolve().parents[2] / "fetch_lists"


def dl_key(stem: str) -> str:
    p = stem.split("_")
    return f"Images_png/{p[0]}_{p[1]}_{p[2]}/{p[3]}.png"


def load_label(path: Path, stem: str):
    """The NIfTI inside a label zip (<stem>.nii.gz, the only member expected)."""
    import nibabel as nib
    with zipfile.ZipFile(path) as z:
        names = [n for n in z.namelist() if not n.endswith("/")]
        if names != [f"{stem}.nii.gz"] and names != [f"{stem}.nii"]:
            raise AdapterError(f"uls23: unexpected members in {path.name}: {names[:3]}")
        data = z.read(names[0])
    if names[0].endswith(".gz"):
        data = gzip.decompress(data)
    return nib.Nifti1Image.from_bytes(data)


def _write_png(arr: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.{os.getpid()}.tmp.png")
    Image.fromarray(arr).save(tmp)
    os.replace(tmp, path)


def vol3(a: np.ndarray) -> np.ndarray | None:
    """(x, y, z) or (x, y, z, 1) -> (x, y, z): the released VOIs and masks are 4D with one time point."""
    if a.ndim == 4 and a.shape[3] == 1:
        return a[..., 0]
    return a if a.ndim == 3 else None


def to_hu(data: np.ndarray, rule: str | None, st: Counter) -> np.ndarray:
    """Stored values -> HU. rule 'min>=0': a VOI whose minimum is >= 0 stores HU + 1024 (unsigned CT values: air 0-50,
    fat ~900, soft tissue ~1050) and is shifted by -1024; a VOI with a negative minimum (air ~ -1000, padding <= -1016)
    is HU already. Measured 2026-11-26 on the bone VOIs: the two groups never overlap (minimum exactly 0 and no value
    below 0, against minima of -1016 to -8477)."""
    if rule not in (None, "min>=0"):
        raise AdapterError(f"uls23: unknown hu_offset_rule {rule!r}")
    if rule == "min>=0" and float(data.min()) >= 0:
        st["hu_offset_1024"] += 1
        return data - np.float32(1024.0)
    st["hu_as_stored"] += 1
    return data


def slice_voi(job: dict) -> tuple[list[dict], dict]:
    import nibabel as nib
    from nibabel.orientations import apply_orientation, io_orientation
    from scipy import ndimage
    st: Counter = Counter()
    raw_img = nib.load(job["image"])
    raw_seg = load_label(Path(job["label"]), job["stem"])
    # grids compared on the spatial axes: a few masks (9 bone, 2026-11-26) are (x, y, z) beside an (x, y, z, 1) VOI
    if raw_img.shape[:3] != raw_seg.shape[:3] or not np.allclose(raw_img.affine, raw_seg.affine, atol=1e-3):
        st["skip:shape_or_affine_mismatch"] += 1
        return [], dict(st)
    if raw_img.shape[3:] != raw_seg.shape[3:]:
        st["mask_without_time_axis"] += 1
    img = nib.as_closest_canonical(raw_img)
    data = vol3(np.asanyarray(img.dataobj).astype(np.float32))
    lab = vol3(apply_orientation(np.asanyarray(raw_seg.dataobj), io_orientation(raw_img.affine)))  # as the image
    if data is None or lab is None:
        st["skip:not_3d"] += 1
        return [], dict(st)
    data = to_hu(data, job.get("hu_offset_rule"), st)
    vals = set(np.unique(lab).tolist()) - {0}
    if not vals:
        st["skip:empty_label"] += 1
        return [], dict(st)
    if vals != {1}:
        st["label_values_other_than_1"] += 1
    fg = lab != 0
    n3d = ndimage.label(fg, structure=np.ones((3, 3, 3)))[1]
    st[f"lesion_components:{min(n3d, 3)}{'+' if n3d >= 3 else ''}"] += 1
    zooms = [float(z) for z in img.header.get_zooms()[:3]]
    area = fg.sum(axis=(0, 1))
    qual = [z for z in range(fg.shape[2]) if area[z] >= job["min_area"]]
    if not qual:
        st["skip:no_qualifying_slice"] += 1
        return [], dict(st)
    best = max(qual, key=lambda z: (int(area[z]), -z))
    picks = [best] + even_picks([z for z in qual if z != best], job["max_slices"] - 1)
    out = []
    for z in sorted(set(picks)):
        if job.get("window_minmax"):
            lo, hi = job["window_minmax"]
            win = [float(lo), float(hi)]
        else:
            c, w = random.Random(f"uls23::{job['stem']}::{z}").choice(job["ct_windows"])
            lo, hi = c - w / 2.0, c + w / 2.0
            win = [float(c), float(w)]
        img8 = (np.clip((_display(data[:, :, z]) - lo) / (hi - lo), 0, 1) * 255).round().astype(np.uint8)
        lab2d = _display(fg[:, :, z]).astype(np.int32)
        img8, lab2d = _square_pixels(np.ascontiguousarray(img8), np.ascontiguousarray(lab2d), row_sp=zooms[1], col_sp=zooms[0])
        lab2d = (lab2d > 0).astype(np.uint8)
        if int(lab2d.sum()) < job["min_area"]:
            st["skip:small_after_resample"] += 1
            continue
        ys, xs = np.nonzero(lab2d)
        box = [float(xs.min()), float(ys.min()), float(xs.max() - xs.min() + 1), float(ys.max() - ys.min() + 1)]
        base = Path(job["out_dir"]) / job["stem"] / f"{job['stem']}_axi{z:03d}"
        _write_png(img8, base.with_name(base.name + ".png"))
        _write_png(lab2d, base.with_name(base.name + "_mask.png"))
        out.append({"image": str(base.with_name(base.name + ".png")), "mask": str(base.with_name(base.name + "_mask.png")),
                    "z": int(z), "box": box, "size": [int(lab2d.shape[1]), int(lab2d.shape[0])], "ct_window": win,
                    "pixel_mm": round(min(zooms[0], zooms[1]), 4), "slice_mm": round(zooms[2], 4),
                    "largest_section": z == best})
    st["vois_sliced"] += 1
    return out, dict(st)


def _grid(path: Path):
    import nibabel as nib
    h = nib.load(str(path))
    return np.asarray(h.affine, float), tuple(int(s) for s in h.shape[:3])


def bone_same_scan_groups(paths: dict[str, Path], group_of: dict[str, str], stats: Counter) -> dict[str, str]:
    """group_check (see module docstring): {stem: merged group}. Header stage for every cross-ID pair; voxel stage only for
    aligned, overlapping pairs."""
    import nibabel as nib
    grids = {s: _grid(p) for s, p in paths.items()}
    parent = {g: g for g in set(group_of.values())}
    origins = Counter(tuple(np.round(A[:3, 3], 3)) for A, _ in grids.values())
    if origins and origins.most_common(1)[0][1] > max(2, len(grids) // 10):
        stats["group_check_skipped:no_world_coordinates"] += 1   # many VOIs share one origin: alignment says nothing
        return dict(group_of)

    def find(g):
        while parent[g] != g:
            parent[g] = parent[parent[g]]
            g = parent[g]
        return g
    stems = sorted(paths)
    cache: dict[str, np.ndarray] = {}

    def vol(s):
        if s not in cache:
            if len(cache) > 64:
                cache.clear()
            cache[s] = np.asanyarray(nib.load(str(paths[s])).dataobj)
        return cache[s]
    for i, a in enumerate(stems):
        A, sa = grids[a]
        Ainv = np.linalg.inv(A)
        for b in stems[i + 1:]:
            if group_of[a] == group_of[b] or find(group_of[a]) == find(group_of[b]):
                continue
            B, sb = grids[b]
            if not np.allclose(A[:3, :3], B[:3, :3], atol=1e-4):
                continue
            off = Ainv @ B[:, 3]
            d = off[:3]
            if not np.allclose(d, np.round(d), atol=1e-3):
                continue
            d = np.round(d).astype(int)
            lo = np.maximum(0, d)
            hi = np.minimum(np.array(sa), d + np.array(sb))
            if (hi - lo <= 0).any():
                continue
            stats["group_check_aligned_pairs"] += 1
            va = vol(a)[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
            vb = vol(b)[lo[0] - d[0]:hi[0] - d[0], lo[1] - d[1]:hi[1] - d[1], lo[2] - d[2]:hi[2] - d[2]]
            if va.size >= 1000 and float((va == vb).mean()) > 0.999:
                ga, gb = find(group_of[a]), find(group_of[b])
                keep, drop = sorted([ga, gb])
                parent[drop] = keep
                stats["group_check_merged"] += 1
    return {s: find(g) for s, g in group_of.items()}


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    mode = a["mode"]
    if mode not in SUBSET:
        raise AdapterError(f"uls23: unknown mode {mode!r}")
    sub = SUBSET[mode]
    native = ctx.entry["labels"][0]["native"]
    if len(ctx.entry["labels"]) != 1:
        raise AdapterError("uls23: one label per entry expected")
    img_dir = ctx.raw / a["images_dir"]
    lab_dir = ctx.raw / a["labels_dir"]
    members = json.loads((LISTS / "uls23_members.json").read_text())
    dl3d = members.get("dl3d") or {}
    dl_train = set(json.loads((LISTS / "deeplesion_lesion_members.json").read_text())["members"]) if mode == "deeplesion3d" else set()
    rx = re.compile(a["group_from"][3:])
    vois = []
    for img in sorted(img_dir.glob("*.nii.gz")):
        stem = img.name[:-7]
        m = rx.match(stem)
        if not m:
            raise AdapterError(f"uls23: unexpected VOI name {img.name}")
        split = "train"
        if mode == "deeplesion3d" and (stem not in dl3d or dl_key(stem) not in dl_train):
            split = "test"                                 # not a DeepLesion official-training key slice: never opened
        if not ctx.usable(split):
            continue
        lab = lab_dir / f"{stem}.nii.gz.zip"
        if not lab.exists():
            ctx.stats["skip:no_label"] += 1
            continue
        vois.append((stem, m.group("g"), img, lab))
    group_of = {s: g for s, g, _, _ in vois}
    if a.get("group_check") and mode == "bone":
        group_of = bone_same_scan_groups({s: p for s, _, p, _ in vois}, group_of, ctx.stats)
    ns = a.get("holdout_namespace")
    side_ctx = Context({"id": ns}, ctx.raw, ctx.work, a) if ns else ctx
    out_dir = ctx.raw / "_derived" / "slices" / sub
    jobs = []
    for stem, g, img, lab in vois:
        job = {"image": str(img), "label": str(lab), "stem": stem, "mode": mode, "out_dir": str(out_dir),
               "min_area": int(a.get("min_area", 20)), "max_slices": int(a.get("max_slices_per_lesion", 3)),
               "group": group_of[stem], "hu_offset_rule": a.get("hu_offset_rule")}
        if mode == "deeplesion3d":
            job["window_minmax"] = dl3d[stem]["window"]
        else:
            job["ct_windows"] = [list(w) for w in a["ct_windows"]]
        jobs.append(job)
    for job, (slices, st) in run_jobs(jobs, int(a.get("workers", 6)), fn=slice_voi):
        ctx.stats.update(st)
        rel = Path(job["image"]).relative_to(ctx.raw).as_posix()
        extra = {}
        if mode == "deeplesion3d":
            info = dl3d[job["stem"]]
            extra = {"deeplesion_key": dl_key(job["stem"]), "category": info.get("category")}
        for f in slices:
            rec = ctx.record(Path(f["image"]), f"{rel}#axial{f['z']}", "train", group_override=job["group"],
                             labels=[native], boxes=[f["box"]], box_labels=[native], mask=f["mask"],
                             mask_values={"1": native}, mask_labels=[native], count=None, size=f["size"],
                             detection_ok=False, msv_ok=f["largest_section"], z=f["z"], ct_window=f["ct_window"],
                             pixel_mm=f["pixel_mm"], slice_mm=f["slice_mm"], voi=job["stem"],
                             largest_section=f["largest_section"], **extra)
            rec["split"] = side_ctx.assign(job["group"])
            yield rec
