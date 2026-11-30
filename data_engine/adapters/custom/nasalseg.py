"""NasalSeg adapter (registry nasalseg_ct; download_group nasalseg).

Layout (verified 2026-11-30 on the extracted release; member review in fetch_config nasalseg.extract) under <raw>/:
images/P<NNN>_img.nrrd and labels/P<NNN>_seg.nrrd for NNN = 001-130 (pynrrd, attached gzip data, 'int16', 3-D,
left-posterior-superior space with axis-aligned spacings). The released volumes are crops around the sinonasal region:
109-184 x 153-229 x 39-59 voxels of 0.586 x 0.586 x 1.5 mm (one case 1.51 mm); CT in HU (minimum -1024 in every case,
maximum 1,735-3,071). Label maps hold exactly the values 0-5 in every case (descriptor Table 2: 1 Maxillary Sinus (R),
2 Maxillary Sinus (L), 3 Nasal Cavity (R), 4 Nasal Cavity (L), 5 Nasal Pharynx).
Geometry: the IMAGE header is used for both volumes. In 12 cases the label header disagrees with its image while the sizes
agree: P025, P042, P074, P089, P100, P101, P108, P118 and P129 negate the z direction with the origin at the other end
(which puts the label outside the image in world space), and P039, P096 and P105 give a z spacing of 1 instead of 1.5. The
voxel grids pair by index in every case: the share of air (< -300 HU) under the airway labels is 0.835-0.99 for the index
pairing (0.93-0.99 in those 12) and lower for a label flipped along any axis (checked 2026-11-30 on all 130 cases). The
adapter requires equal sizes and an image header with axis-aligned spacings.
Duplicates (release error, checked 2026-11-30): the 130 cases hold 107 distinct scans. 19 clusters of cases have
byte-identical image and label voxel arrays (some with different header origins), e.g. P002 = P003, P047 = P048 = P049,
P076 = P077 = P078 = P079 (adapter_args.duplicate_clusters). The first case of a cluster is used and the copies are
skipped before any read (stats skip:duplicate_copy); every kept case's image voxel md5 is checked against the others and
an identical pair that the list does not name raises (AdapterError), so a new release cannot slip a copy across the split.
Splits: none (the descriptor's five folds are cross-validation folds over all 130 cases): every kept case is official train.
Group = the case id (P<NNN>; one scan per patient), so core's group hash under download_group nasalseg holds out whole scans.
Volumes are reoriented to RAS (hanseg.to_canonical: axis 0 grows toward the patient's right) and slices are shown in
radiological convention (generic._display: axial anterior up, coronal superior up, the patient's right on the viewer's
left). Laterality: in each lateral_pairs [right, left] the right structure's mean RAS x index must exceed the left's
(organ_slices.lateral_failures); a case that fails any pair is skipped whole (skip:laterality). P047 (= P048, P049) fails
the nasal-cavity pair (its maxillary sinuses pass): its two nasal-cavity labels are swapped, so it is not used.
Slices per axis (adapter_args.axes, axial and coronal; organ_slices.per_class_picks): a class counts on a slice with >=
min_mm2 (per class, default min_mm2_default) mm2; per class present, its largest cross-section plus up to per_class_slices
more, evenly spaced over its slices; the union is capped at max_slices[axis], every class's largest section first, rarest
class first. msv_ok = the slice is some class's largest section on that axis.
Rendering of a chosen slice: a CT window drawn by a generator seeded by (download group, case, axis, slice): a bone
window (bone_windows) with probability bone_window_prob, else a soft-tissue window (ct_windows). Pixels are resampled to
square (bilinear image, nearest labels), pieces of a class under its min_mm2 are erased (stats erased_px / erased_class),
and each class gets one box over all its pixels (organ_slices.class_boxes 'union': each class is one structure per side),
kept only when the box's shorter side is >= box_min_side_px at the renderer's storage size (box_storage_side); else the
class stays mask-grounded there (stats unboxed_small:<native>) and detection_ok is false. labels[0] is the largest class.
Slice PNGs are written by atomic rename to <raw>/_derived/slices/<case>/. Cases run in a process pool (adapter_args.workers,
at most organ_slices.MAX_WORKERS) and are yielded in case order.
"""
from __future__ import annotations

import hashlib
import math
import random
import re
from collections import Counter
from pathlib import Path
from typing import Iterator

import numpy as np

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.custom.hanseg import ras_affine, read_nrrd, to_canonical
from data_engine.adapters.custom.organ_slices import (_write_png, class_boxes, erase_small, lateral_failures,
                                                      per_class_picks, run_jobs, slice_counts)
from data_engine.adapters.generic import _display, _square_pixels
from data_engine.guard import assert_not_quarantined

IMAGE = re.compile(r"^(P\d{3})_img\.nrrd$")
AXES = {"axial": 2, "coronal": 1}


def load_case(job: dict) -> tuple[np.ndarray, np.ndarray, list[float], str]:
    """(CT int16, label map uint8, voxel sizes, image voxel md5) on the RAS canonical grid of the IMAGE header."""
    img, head = read_nrrd(Path(job["image"]))
    lab, lhead = read_nrrd(Path(job["label"]))
    if head["sizes"] != lhead["sizes"]:
        raise AdapterError(f"nasalseg: {job['case']} image sizes {head['sizes']} != label sizes {lhead['sizes']}")
    if not np.allclose(head["directions"], np.diag(np.diag(head["directions"])), atol=1e-6):
        raise AdapterError(f"nasalseg: {job['case']} image directions are not axis-aligned")
    lo, hi = int(img.min()), int(img.max())
    if lo < -32768 or hi > 32767:
        raise AdapterError(f"nasalseg: {job['case']} CT values {lo}..{hi} do not fit int16")
    vals = set(np.unique(lab).tolist())
    allowed = {0} | {int(v) for v in job["params"]["values"]}
    if not vals <= allowed:
        raise AdapterError(f"nasalseg: {job['case']} label values {sorted(vals - allowed)} not in mask_values")
    md5 = hashlib.md5(np.ascontiguousarray(img).tobytes()).hexdigest()
    (ct16, lab8), _, zooms = to_canonical([img.astype(np.int16), lab.astype(np.uint8)], ras_affine(head))
    return ct16, lab8, zooms, md5


def _slab(vol: np.ndarray, axis: int, i: int) -> np.ndarray:
    return np.take(vol, i, axis=axis)


def slice_case(job: dict) -> tuple[list[dict], dict]:
    """Worker: one case -> ([record fields with image / mask paths], stats)."""
    p = job["params"]
    stats: Counter = Counter()
    ct, lab, zooms, md5 = load_case(job)
    stats_meta = {"md5": md5}
    values = {int(k): v for k, v in p["values"].items()}
    if int(ct.min()) > -500:
        stats["skip:no_air_not_hu"] += 1
        return [], {**stats, **stats_meta}
    fails = lateral_failures(lab, [(int(r), int(l)) for r, l in p["lateral_pairs"]])
    if fails:
        stats["skip:laterality"] += 1
        stats.update(f"lateral_fail:{f}" for f in fails)
        return [], {**stats, **stats_meta}
    out_dir = Path(job["out_dir"]) / job["case"]
    out = []
    for axis_name in p["axes"]:
        ax = AXES[axis_name]
        rem = [d for d in range(3) if d != ax]
        px_mm2 = zooms[rem[0]] * zooms[rem[1]]
        mm2 = {v: float(p["min_mm2"].get(n, p["min_mm2_default"])) for v, n in values.items()}
        vox_px = {v: max(1, math.ceil(a / px_mm2)) for v, a in mm2.items()}
        moved = np.moveaxis(lab, ax, 2)                         # slices along the last axis for slice_counts
        counts = slice_counts(moved)
        area = {v: np.where(counts[:, v] >= vox_px[v], counts[:, v], 0) for v in values if v < counts.shape[1]}
        area = {v: a for v, a in area.items() if a.any()}
        picks, firsts = per_class_picks(area, set(range(lab.shape[ax])), int(p["per_class_slices"]),
                                        int(p["max_slices"][axis_name]))
        disp_mm = min(zooms[rem[0]], zooms[rem[1]])
        min_px = {v: max(1, math.ceil(a / disp_mm ** 2)) for v, a in mm2.items()}
        for i in picks:
            hu = _display(np.asarray(_slab(ct, ax, i), dtype=np.float32))
            lab0 = np.ascontiguousarray(_display(np.asarray(_slab(lab, ax, i), dtype=np.int32)))
            rng = random.Random(f"{job['seed']}::{axis_name}::{i}")
            pool = p["bone_windows"] if rng.random() < float(p["bone_window_prob"]) else p["ct_windows"]
            c, w = (float(v) for v in rng.choice(pool))
            img0 = np.ascontiguousarray((np.clip((hu - (c - w / 2.0)) / w, 0, 1) * 255).round().astype(np.uint8))
            img8, lab2d = _square_pixels(img0, lab0, row_sp=zooms[rem[1]], col_sp=zooms[rem[0]])
            lab2d = np.ascontiguousarray(lab2d)
            before = {int(v): int(n) for v, n in zip(*np.unique(lab2d[lab2d > 0], return_counts=True))}
            lab2d = erase_small(lab2d, min_px, 1)
            present = [int(v) for v in np.unique(lab2d) if v]
            px = {values[v]: int((lab2d == v).sum()) for v in present}
            for v, n in before.items():
                gone = n - px.get(values[v], 0)
                if gone:
                    stats[f"erased_px:{values[v]}"] += gone
                    if values[v] not in px:
                        stats[f"erased_class:{values[v]}"] += 1
            if not present:
                stats["skip:empty_slice"] += 1
                continue
            boxes, box_labels, complete = [], [], True
            scale = min(1.0, float(p["box_storage_side"]) / max(lab2d.shape))   # the renderer's storage downscale
            for v in present:
                bs, status = class_boxes(lab2d == v, "union", 1)
                if status != "ok" or any(min(b[2], b[3]) * scale < float(p["box_min_side_px"]) for b in bs):
                    stats[f"unboxed_small:{values[v]}"] += 1
                    complete = False
                    continue
                boxes += bs
                box_labels += [values[v]] * len(bs)
            lead = max(px, key=lambda n: (px[n], n))
            stem = f"{job['case']}_{axis_name[:3]}{i:04d}"
            ipath, mpath = out_dir / f"{stem}.png", out_dir / f"{stem}_mask.png"
            _write_png(np.ascontiguousarray(img8), ipath)
            _write_png(lab2d.astype(np.uint8), mpath)
            out.append({"image": str(ipath), "mask": str(mpath), "axis": axis_name, "index": int(i),
                        "mask_values": {str(v): values[v] for v in present}, "mask_labels": sorted(px),
                        "labels": [lead] + sorted(n for n in px if n != lead), "boxes": boxes, "box_labels": box_labels,
                        "count": None, "size": [int(lab2d.shape[1]), int(lab2d.shape[0])],
                        "detection_ok": bool(boxes) and complete and len(boxes) <= int(p["max_boxes"]),
                        "msv_ok": i in firsts, "ct_window": [c, w], "pixel_mm": round(disp_mm, 4)})
            stats[f"slices:{axis_name}"] += 1
    stats["cases_sliced"] += 1
    return out, {**stats, **stats_meta}


def params(ctx: Context) -> dict:
    a = ctx.args
    values = ctx.mask_value_map()
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    if set(values.values()) != natives or len(values) != len(natives):
        raise AdapterError("nasalseg: adapter_args.mask_values must map distinct values to every registry native")
    inv = {n: v for v, n in values.items()}
    named = list(a.get("min_mm2") or {}) + [n for pair in a.get("lateral_pairs") or [] for n in pair]
    unknown = sorted(set(named) - natives)
    if unknown:
        raise AdapterError(f"nasalseg: adapter_args name unknown classes {unknown}")
    axes = list(a.get("axes") or ["axial"])
    if not set(axes) <= set(AXES):
        raise AdapterError(f"nasalseg: axes {axes} not in {sorted(AXES)}")
    max_slices = a.get("max_slices") or {}
    return {"values": {str(v): n for v, n in values.items()}, "axes": axes,
            "ct_windows": [list(w) for w in a["ct_windows"]], "bone_windows": [list(w) for w in a["bone_windows"]],
            "bone_window_prob": float(a.get("bone_window_prob", 0.5)),
            "max_slices": {ax: int(max_slices.get(ax, 12)) for ax in axes},
            "per_class_slices": int(a.get("per_class_slices", 1)),
            "min_mm2_default": float(a.get("min_mm2_default", 20)), "min_mm2": dict(a.get("min_mm2") or {}),
            "max_boxes": int(a.get("max_boxes", 10)), "box_min_side_px": float(a.get("box_min_side_px", 4)),
            "box_storage_side": int(a.get("box_storage_side", 512)),
            "lateral_pairs": [[inv[r], inv[l]] for r, l in a.get("lateral_pairs") or []]}


def duplicate_map(clusters: list[list[str]]) -> dict[str, str]:
    """{case: kept case of its cluster} for every case named in adapter_args.duplicate_clusters (the first is kept)."""
    out: dict[str, str] = {}
    for cl in clusters:
        if len(cl) < 2 or len(set(cl)) != len(cl):
            raise AdapterError(f"nasalseg: malformed duplicate cluster {cl}")
        for c in cl:
            if c in out:
                raise AdapterError(f"nasalseg: case {c} in two duplicate clusters")
            out[c] = cl[0]
    return out


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    img_dir, lab_dir = ctx.raw / a.get("images", "images"), ctx.raw / a.get("labels", "labels")
    if not img_dir.is_dir() or not lab_dir.is_dir():
        raise AdapterError(f"nasalseg: {img_dir} or {lab_dir} not found")
    p = params(ctx)
    dup = duplicate_map(a.get("duplicate_clusters") or [])
    cases = []
    for f in sorted(img_dir.iterdir()):
        m = IMAGE.match(f.name)
        if not m:
            raise AdapterError(f"nasalseg: unexpected file images/{f.name}")
        case = m.group(1)
        split = ctx.official_split(f"images/{f.name}")          # no official split: split_default train
        if not ctx.usable(split):
            continue
        if dup.get(case, case) != case:
            ctx.stats["skip:duplicate_copy"] += 1
            continue
        label = lab_dir / f"{case}_seg.nrrd"
        if not label.is_file():
            raise AdapterError(f"nasalseg: {case} has no label map")
        cases.append((case, f, label, split))
    extra = sorted({g.name for g in lab_dir.iterdir()} - {f"{c}_seg.nrrd" for c, *_ in cases}
                   - {f"{c}_seg.nrrd" for c in dup})
    if extra:
        raise AdapterError(f"nasalseg: label files without an image: {extra[:5]}")
    out_dir = ctx.raw / "_derived" / "slices"
    group_key = (ctx.entry.get("source") or {}).get("download_group") or ctx.entry["id"]
    jobs = [{"image": str(img), "label": str(lab), "case": case, "out_dir": str(out_dir), "params": p,
             "seed": f"{group_key}::{case}", "meta": split} for case, img, lab, split in cases]
    seen_md5: dict[str, str] = {}
    for job, (slices, stats) in run_jobs(jobs, int(a.get("workers", 8)), fn=slice_case):
        stats = dict(stats)
        md5 = stats.pop("md5")
        if md5 in seen_md5:
            raise AdapterError(f"nasalseg: {job['case']} has the same image voxels as {seen_md5[md5]}; add the pair to "
                               "adapter_args.duplicate_clusters")
        seen_md5[md5] = job["case"]
        ctx.stats.update(stats)
        ctx.stats[f"cases:{job['meta']}"] += 1
        if not slices:
            ctx.stats["cases_without_slices"] += 1
        rel_case = Path(job["image"]).relative_to(ctx.raw).as_posix()
        for f in slices:
            f = dict(f)
            image = Path(f.pop("image"))
            yield ctx.record(image, f"{rel_case}#{f['axis']}{f['index']}", job["meta"], group_override=job["case"], **f)
