"""CTPelvic1K adapter (registry ctpelvic1k_pelvic_bones; download_group ctpelvic1k).

Layout (verified 2026-11-28 on the four manual files of Zenodo record 4588403, bytes and md5 checked by --local; member review
in fetch_config ctpelvic1k.extract), below <raw>/, each archive in its own folder (into_stem):
  CTPelvic1K_dataset6_data/CTPelvic1K_dataset6_data/dataset6_<CLINIC_NNNN>_data.nii.gz                       61 CT volumes
  CTPelvic1K_dataset6_Anonymized_mask/ipcai2021_dataset6_Anonymized/dataset6_<CLINIC_NNNN>_mask_4label.nii.gz  61 masks
  CTPelvic1K_dataset3_mask_mappingback/CTPelvic1K_dataset3_mask_mappingback/dataset3_<colon_NNN>_mask_4label.nii.gz  61
  CTPelvic1K_dataset4_mask_mappingback/CTPelvic1K_dataset4_mask_mappingback/dataset4_<case_NNNNN>_mask_4label.nii.gz  21
Only the official training cases were extracted (CTPelvic1K fold 0 = folds 6 / 3 / 4, intersected with the source's own
training split for datasets 3 and 4). Every file is checked before anything is read: a name outside these patterns, an
unexpected folder, a case id outside adapter_args.train_cases of its source, or a CLINIC image without its mask raises.
CLINIC volumes: int16 (50) or int32 (11) HU without scaling, LPS headers, 512 x 512 x 305-388 voxels of 0.64-0.98 mm in plane
and 0.8 mm slices; masks uint16 on the same grid (shape and affine equal), values 0-4 in every case.
Sources (adapter_args.sources): only 'clinic' is read. The dataset 3 / 4 masks are on disk but their image volumes are not
(raw/msd_task10_colon and raw/kits23 were released after compaction), so they give no record until those volumes are
re-fetched and checked against the mapped-back masks; any other source name raises.

Labels: voxel value -> adapter_args.mask_values (natives = the conversion script's label strings). LATERALITY: the script
names value 2 'right_hip' and value 3 'left_hip', but value 2 lies on the patient's LEFT in all 61 CLINIC training masks
under their headers (mean RAS x of value 2 < value 3), and also in all 61 dataset-3 and 21 dataset-4 masks under the
original MSD (RAS) and KiTS19 (IPL) headers. The CLINIC headers agree with the anatomy where it is unambiguous (a calcified
abdominal aorta left of the spine with the IVC to its right: CLINIC_0040, 0075, 0092). So the names follow the viewer's
side of a radiological display, and mask_values maps value 2 to the native 'left_hip' and value 3 to 'right_hip'. Per case
the adapter checks that the native 'right_hip' lies at larger RAS x (the patient's right) than 'left_hip' and that the
lumbar vertebrae lie above the sacrum; a case that fails is skipped whole (skip:laterality, skip:anatomy_order).

Slices: volumes are reoriented to RAS (nibabel as_closest_canonical) and shown in radiological convention (generic._display:
axial anterior up, coronal superior up, the patient's right on the viewer's LEFT, never mirrored); pixels are resampled to
square (bilinear image, nearest-neighbour labels). Axial: up to max_axial slices evenly spaced over the slices with >=
min_area_axial labelled voxels, none above the highest sacrum / hip voxel (above the pelvis the slice shows a lumbar vertebra
in the abdomen, against the registry's body part 'pelvis'). Coronal: up to max_coronal planes evenly spaced over the planes
with >= min_area_coronal labelled voxels. One bone window [center, width] per slice from ct_windows, drawn by a generator
seeded with (case, plane, index). On the slice, 8-connected pieces of a class under min_px px are erased; every remaining
class gets one box over all its pixels (a bone is one object even when its cross-section falls into pieces;
>= box_min_area px, else the class stays mask-grounded and detection_ok is False). Slices and label maps go to
<raw>/_derived/slices/<case>/ (atomic writes); cases are sliced by a small process pool (adapter_args.workers).
Group: the case (one CT per patient); the holdout is core's group hash under the download group 'ctpelvic1k'.
"""
from __future__ import annotations

import random
import re
from collections import Counter
from pathlib import Path
from typing import Iterator

import numpy as np

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.custom.organ_slices import _write_png, class_boxes, erase_small, even_picks, run_jobs
from data_engine.adapters.generic import _display, _square_pixels
from data_engine.guard import assert_not_quarantined

FOLDERS = {   # source -> (archive folder, inner folder, file pattern with the case id as group 'id', kind)
    "clinic_data": ("CTPelvic1K_dataset6_data", "CTPelvic1K_dataset6_data",
                    re.compile(r"^dataset6_(?P<id>CLINIC_\d{4})_data\.nii\.gz$"), "clinic"),
    "clinic_mask": ("CTPelvic1K_dataset6_Anonymized_mask", "ipcai2021_dataset6_Anonymized",
                    re.compile(r"^dataset6_(?P<id>CLINIC_\d{4})_mask_4label\.nii\.gz$"), "clinic"),
    "msd_mask": ("CTPelvic1K_dataset3_mask_mappingback", "CTPelvic1K_dataset3_mask_mappingback",
                 re.compile(r"^dataset3_(?P<id>colon_\d{3})_mask_4label\.nii\.gz$"), "msd_task10"),
    "kits_mask": ("CTPelvic1K_dataset4_mask_mappingback", "CTPelvic1K_dataset4_mask_mappingback",
                  re.compile(r"^dataset4_(?P<id>case_\d{5})_mask_4label\.nii\.gz$"), "kits19"),
}
BOOKKEEPING = {"_downloads", "_derived", "download_log.jsonl"}
AXES = {"axial": 2, "coronal": 1}
PELVIC = ("sacrum", "left_hip", "right_hip")


# ---- layout and split guard ---------------------------------------------------------------------------------------------
def scan_layout(raw: Path, train_cases: dict) -> dict[str, dict[str, Path]]:
    """{folder key: {case id: path}} of every file below the four archive folders. Raises on an unexpected entry, a file
    that matches no pattern, or a case id that is not an official training case of its source (never-open guard)."""
    wanted = {k: set(train_cases.get(src) or []) for k, (_, _, _, src) in FOLDERS.items()}
    expected_top = {f for f, _, _, _ in FOLDERS.values()}
    for p in raw.iterdir():
        if p.name not in expected_top | BOOKKEEPING:
            raise AdapterError(f"ctpelvic1k: unexpected entry {p.name!r} in {raw}")
    out: dict[str, dict[str, Path]] = {}
    for key, (top, inner, pat, src) in FOLDERS.items():
        out[key] = {}
        d = raw / top
        if not d.exists():
            continue
        if sorted(q.name for q in d.iterdir()) != [inner]:
            raise AdapterError(f"ctpelvic1k: {d} must hold exactly {inner}/")
        for f in sorted((d / inner).iterdir()):
            m = pat.match(f.name)
            if not (f.is_file() and m):
                raise AdapterError(f"ctpelvic1k: unexpected file {f.relative_to(raw)}")
            if m["id"] not in wanted[key]:
                raise AdapterError(f"ctpelvic1k: {f.relative_to(raw)} is not an official training case of {src} "
                                   "(adapter_args.train_cases); it must never be on disk")
            out[key][m["id"]] = f
    return out


# ---- worker ---------------------------------------------------------------------------------------------------------------
def _side_checks(lab: np.ndarray, inv: dict[str, int]) -> list[str]:
    """Anatomy checks in RAS voxel space: right_hip at larger x than left_hip; lumbar vertebrae above the sacrum."""
    bad = []
    xs = np.arange(lab.shape[0], dtype=np.float64)
    zs = np.arange(lab.shape[2], dtype=np.float64)

    def mean(v, axis_vals, keep):
        c = (lab == v).sum(axis=keep)
        return float((axis_vals * c).sum() / c.sum()) if c.sum() else None
    r, lft = mean(inv["right_hip"], xs, (1, 2)), mean(inv["left_hip"], xs, (1, 2))
    if r is not None and lft is not None and not r > lft:
        bad.append("laterality")
    lum, sac = mean(inv["lumbar_vertebra"], zs, (0, 1)), mean(inv["sacrum"], zs, (0, 1))
    if lum is not None and sac is not None and not lum > sac:
        bad.append("anatomy_order")
    return bad


def slice_case(job: dict) -> tuple[list[dict], dict]:
    """One case -> ([record fields with image / mask paths], stats)."""
    import nibabel as nib
    p = job["params"]
    stats: Counter = Counter()
    vi = nib.as_closest_canonical(nib.load(job["image"]))
    vm = nib.as_closest_canonical(nib.load(job["label"]))
    if len(vi.shape) != 3 or vi.shape != vm.shape or not np.allclose(vi.affine, vm.affine, atol=1e-3):
        stats["skip:shape_or_affine_mismatch"] += 1
        return [], dict(stats)
    data = np.asanyarray(vi.dataobj)
    lab = np.asanyarray(vm.dataobj)
    if lab.dtype.kind == "f" and not np.array_equal(lab, np.round(lab)):
        stats["skip:non_integer_labels"] += 1
        return [], dict(stats)
    lab = lab.astype(np.int16, copy=False)
    values = {int(k): v for k, v in p["values"].items()}
    lo, hi = int(lab.min()), int(lab.max())
    if lo < 0 or hi > 255:
        raise ValueError(f"{job['case']}: label values outside 0..255 ({lo}..{hi})")
    extra = sorted(v for v in range(1, hi + 1) if v not in values and (lab == v).any())
    if extra:
        raise ValueError(f"{job['case']}: label values {extra} not in mask_values")
    if float(data.min()) > -500:
        stats["skip:no_air_not_hu"] += 1
        return [], dict(stats)
    inv = {v: k for k, v in values.items()}
    bad = _side_checks(lab, inv)
    if bad:
        stats.update(f"skip:{b}" for b in bad)
        return [], dict(stats)
    zooms = [float(z) for z in vi.header.get_zooms()[:3]]
    vals = np.array(sorted(values), dtype=np.int16)
    fg = np.isin(lab, vals)
    pelvic_z = np.nonzero(np.isin(lab, [inv[n] for n in PELVIC]).any(axis=(0, 1)))[0]
    if not len(pelvic_z):
        stats["skip:no_pelvic_bone"] += 1
        return [], dict(stats)
    pelvic_top = int(pelvic_z.max())
    out_dir = Path(job["out_dir"]) / job["case"]
    min_px = int(p["min_px"])
    out = []
    for axis_name, k_max in (("axial", p["max_axial"]), ("coronal", p["max_coronal"])):
        ax = AXES[axis_name]
        area = fg.sum(axis=tuple(d for d in range(3) if d != ax))
        thr = p["min_area_axial"] if axis_name == "axial" else p["min_area_coronal"]
        cands = [i for i in range(lab.shape[ax]) if area[i] >= thr]
        if axis_name == "axial":
            stats["axial_above_pelvis_dropped"] += sum(1 for i in cands if i > pelvic_top)
            cands = [i for i in cands if i <= pelvic_top]
        rem = [d for d in range(3) if d != ax]
        for i in even_picks(cands, int(k_max)):
            img2d = _display(np.take(data, i, axis=ax)).astype(np.float32)
            lab2d = _display(np.take(lab, i, axis=ax)).astype(np.int32)
            c, w = random.Random(f"{job['seed']}::{axis_name}::{i}").choice(p["ct_windows"])
            img8 = (np.clip((img2d - (c - w / 2.0)) / w, 0, 1) * 255).round().astype(np.uint8)
            img8, lab2d = _square_pixels(np.ascontiguousarray(img8), np.ascontiguousarray(lab2d),
                                         row_sp=zooms[rem[1]], col_sp=zooms[rem[0]])
            lab2d = np.where(np.isin(lab2d, vals), lab2d, 0).astype(np.int32)
            lab2d = erase_small(lab2d, {}, min_px)
            present = [int(v) for v in np.unique(lab2d) if v]
            if not present:
                stats["skip:empty_slice"] += 1
                continue
            boxes, box_labels, complete = [], [], True
            for v in present:
                bs, status = class_boxes(lab2d == v, "union", int(p["box_min_area"]))
                if status != "ok":
                    complete = False
                    stats[f"unboxed_small:{values[v]}"] += 1
                boxes += bs
                box_labels += [values[v]] * len(bs)
            names = sorted(values[v] for v in present)
            stem = f"{job['case']}_{axis_name[:3]}{i:04d}"
            ipath, mpath = out_dir / f"{stem}.png", out_dir / f"{stem}_mask.png"
            _write_png(img8, ipath)
            _write_png(lab2d.astype(np.uint8), mpath)
            out.append({"image": str(ipath), "mask": str(mpath), "plane": axis_name, "index": int(i),
                        "mask_values": {str(v): values[v] for v in present}, "mask_labels": names, "labels": names,
                        "boxes": boxes, "box_labels": box_labels, "count": None,
                        "size": [int(lab2d.shape[1]), int(lab2d.shape[0])],
                        "detection_ok": bool(complete and boxes and len(boxes) <= 10), "ct_window": [float(c), float(w)],
                        "pixel_mm": round(min(zooms[rem[0]], zooms[rem[1]]), 4)})
            stats[f"slices:{axis_name}"] += 1
    stats["cases_sliced"] += 1
    return out, dict(stats)


# ---- records ------------------------------------------------------------------------------------------------------------
def params(ctx: Context) -> dict:
    a = ctx.args
    values = ctx.mask_value_map()
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    if set(values.values()) != natives or len(values) != len(natives):
        raise AdapterError(f"ctpelvic1k: mask_values {values} must map one value to each native {sorted(natives)}")
    if not {"sacrum", "left_hip", "right_hip", "lumbar_vertebra"} <= natives:
        raise AdapterError("ctpelvic1k: the anatomy checks need the natives sacrum, left_hip, right_hip, lumbar_vertebra")
    return {"values": {str(k): v for k, v in values.items()}, "ct_windows": [list(w) for w in a["ct_windows"]],
            "max_axial": int(a["max_axial"]), "max_coronal": int(a["max_coronal"]),
            "min_area_axial": int(a["min_area_axial"]), "min_area_coronal": int(a["min_area_coronal"]),
            "min_px": int(a["min_px"]), "box_min_area": int(a["box_min_area"])}


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    sources = list(a.get("sources") or [])
    if sources != ["clinic"]:
        raise AdapterError(f"ctpelvic1k: sources {sources} unsupported; only ['clinic'] is implemented (the MSD Task10 and "
                           "KiTS19 volumes for the dataset 3 / 4 masks are not on disk)")
    p = params(ctx)
    files = scan_layout(ctx.raw, a["train_cases"])
    images, masks = files["clinic_data"], files["clinic_mask"]
    if set(images) != set(masks):
        raise AdapterError(f"ctpelvic1k: CLINIC images and masks are not paired: {sorted(set(images) ^ set(masks))[:5]}")
    ctx.stats["unused_masks:msd_task10"] += len(files["msd_mask"])
    ctx.stats["unused_masks:kits19"] += len(files["kits_mask"])
    jobs = []
    for cid in sorted(images):
        if not ctx.usable("train"):                        # every listed case is official train (scan_layout)
            continue
        jobs.append({"image": str(images[cid]), "label": str(masks[cid]), "case": cid,
                     "out_dir": str(ctx.raw / "_derived" / "slices"), "params": p, "seed": f"ctpelvic1k::{cid}"})
    for job, (slices, stats) in run_jobs(jobs, int(a.get("workers", 6)), slice_case):
        ctx.stats.update(stats)
        ctx.stats["cases:train"] += 1
        rel_case = Path(job["image"]).relative_to(ctx.raw).as_posix()
        for f in slices:
            f = dict(f)
            image = Path(f.pop("image"))
            yield ctx.record(image, f"{rel_case}#{f['plane']}{f['index']}", "train", group_override=job["case"],
                             source="clinic", **f)
