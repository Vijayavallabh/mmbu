"""Human bony labyrinth adapter (registry entry bony_labyrinth_ct; download_group bony_labyrinth).

Layout (verified 2026-11-30 on the extracted release; member review in fetch_config bony_labyrinth.extract) under <raw>/:
one folder per specimen (adapter_args.specimens: F01-F15, T01-T08) holding <ID>/<ID>_DESC.json (side, five landmarks and
the cochlear coordinate system), <ID>/CT/<ID>_CT_RAW.nii with its label map <ID>/CT/<ID>_CT_LABELS.nii (F08:
F08_CT_LABLES.nii [sic], adapter_args.label_files), the surface model <ID>/CT/<ID>_CT_SURF.ply, and the same three for the
micro-CT under <ID>/uCT/. Only the clinical CT and its label map are read; the micro-CT, the surface models and the
landmarks are never opened (registry notes).
CT volumes (all 23, read 2026-11-30): int16 HU (minimum -1024, maximum 2,944-3,071), 0.156 x 0.156 x 0.2 mm voxels
(T03: 0.162 x 0.162 x 0.2), 68-148 voxels a side, cropped by the authors around the bony labyrinth after the CT /
micro-CT co-registration. In 22 specimens the label map is uint8 {0, 1} on exactly the CT grid (the affines agree to
< 1e-6 mm); F12's label file is a copy of its image (skip_specimens). Label 1 is the labyrinth lumen the expert outlined
(cochlea, vestibule and semicircular canals as one 3D component, 144-267 mm3; median HU inside -648 to -815 in the 13
air-filled specimens F01-F10 and F13-F15, +66 in F11 and +182 to +241 in the fluid-filled T01-T08; +1,385 to
+1,649 in the 2-voxel shell of otic capsule bone around it). Stray label voxels: one in F01, two in T05.
Orientation: the specimens lay on the scanner table in arbitrary orientations (the cochlear coordinate axes of the
descriptor files point in every direction of the scanner frame), so the volume axes are scanner axes, not anatomical ones.
Slices are cut along each of the three volume axes (adapter_args.axes) after nibabel's closest canonical reorientation and
shown with generic._display; no plane, side or direction is claimed for any slice (record field scanner_axis only), and
no label depends on orientation.
Splits: no official split; every listed specimen is official 'train'. Any other folder is 'unknown' and never opened.
Group = specimen (one donor each, paper section 2.1). adapter_args.holdout_frac 0 (23 specimens: holdout policy).
Specimens without a usable CT label (adapter_args.skip_specimens, id -> reason) are skipped before any of their files is
read (stats skip:listed_specimen): F12, whose F12_CT_LABELS.nii is byte-identical to F12_CT_RAW.nii (an image, not a
label map; checked 2026-11-30). A label array equal to its image raises (label_is_image_copy).
Per specimen: 3D components of the label smaller than speck_vox voxels are cleared (one stray voxel in F01, two in T05);
per axis, the candidate slices show >= min_mm2 of label, and slices_per_axis picks sit at the centres of equal parts of
the candidate range (centre_picks: the thin first and last sections are not taken). Per chosen slice: a CT window drawn
from ct_windows by a
generator seeded by (download group, specimen, axis, slice); pixels made square (generic._square_pixels); 8-connected label
pieces under speck_px pixels erased (organ_slices.erase_small); then an integer enlargement (image bicubic, labels by
pixel repetition) so that the longer side reaches display_min_side (the crops are 75-142 px). One box per slice around
all label pixels (the bony labyrinth is one structure, which an oblique plane cuts into several pieces), so a box never
counts a structure twice. Slice PNGs and label maps are written atomically to <raw>/_derived/slices/<ID>/.
Guards (AdapterError): a specimen folder without its CT or label file; image and label shapes or affines that differ; a
label value other than 0 / 1; an empty label. A CT without air (no voxel below -500 HU) is skipped (skip:no_air_not_hu).
"""
from __future__ import annotations

import math
import random
import re
from collections import Counter
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.custom.organ_slices import _write_png, erase_small, run_jobs
from data_engine.adapters.generic import _display, _square_pixels
from data_engine.guard import assert_not_quarantined

SPECIMEN = re.compile(r"^[FT]\d{2}$")
AXIS_NAMES = {0: "x", 1: "y", 2: "z"}


def case_files(spec_dir: Path, label_files: dict) -> tuple[Path, Path]:
    s = spec_dir.name
    ct = spec_dir / "CT" / f"{s}_CT_RAW.nii"
    lab = spec_dir / "CT" / label_files.get(s, f"{s}_CT_LABELS.nii")
    for p in (ct, lab):
        if not p.is_file():
            raise AdapterError(f"bony_labyrinth: {s}: {p.relative_to(spec_dir.parent)} missing")
    return ct, lab


def load_case(ct_path: str, lab_path: str, atol: float) -> tuple[np.ndarray, np.ndarray, list[float]]:
    import nibabel as nib
    ct = nib.as_closest_canonical(nib.load(ct_path))
    lab = nib.as_closest_canonical(nib.load(lab_path))
    if ct.shape != lab.shape or len(ct.shape) != 3:
        raise AdapterError(f"bony_labyrinth: {ct_path}: image {ct.shape} and label {lab.shape} shapes differ")
    if not np.allclose(ct.affine, lab.affine, atol=atol):
        raise AdapterError(f"bony_labyrinth: {ct_path}: image and label affines differ")
    raw_hu = np.asanyarray(ct.dataobj)
    lb = np.asanyarray(lab.dataobj)
    if np.array_equal(raw_hu, lb):
        raise AdapterError(f"bony_labyrinth: {lab_path}: label_is_image_copy (the label file holds the CT image)")
    hu = raw_hu.astype(np.float32)
    vals = set(np.unique(lb).tolist())
    if not vals <= {0, 1}:
        raise AdapterError(f"bony_labyrinth: {lab_path}: label values {sorted(vals)} (expected 0 / 1)")
    if 1 not in vals:
        raise AdapterError(f"bony_labyrinth: {lab_path}: empty label")
    return hu, lb.astype(np.uint8), [float(z) for z in ct.header.get_zooms()[:3]]


def centre_picks(cands: list[int], n: int) -> list[int]:
    """n items at the centres of n equal parts of `cands` (all of them when there are at most n)."""
    m = len(cands)
    if n <= 0 or m == 0:
        return []
    if m <= n:
        return list(cands)
    return [cands[int((j + 0.5) * m / n)] for j in range(n)]


def clear_specks(lab: np.ndarray, min_vox: int) -> tuple[np.ndarray, int]:
    """Clear 3D components (26-connected) smaller than min_vox voxels; returns (label, voxels cleared)."""
    from scipy import ndimage
    cc, n = ndimage.label(lab > 0, structure=np.ones((3, 3, 3), dtype=bool))
    if n <= 1:
        return lab, 0
    sizes = np.bincount(cc.ravel())
    small = [i for i in range(1, n + 1) if sizes[i] < min_vox]
    if not small:
        return lab, 0
    out = lab.copy()
    out[np.isin(cc, small)] = 0
    return out, int(sizes[small].sum())


def enlarge(img8: np.ndarray, lab2d: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    if k <= 1:
        return img8, lab2d
    h, w = img8.shape
    im = np.asarray(Image.fromarray(img8).resize((w * k, h * k), Image.BICUBIC))
    lb = np.repeat(np.repeat(lab2d, k, axis=0), k, axis=1)
    return np.ascontiguousarray(im), np.ascontiguousarray(lb)


def union_box(mask: np.ndarray) -> list[float]:
    ys, xs = np.nonzero(mask)
    return [float(xs.min()), float(ys.min()), float(xs.max() - xs.min() + 1), float(ys.max() - ys.min() + 1)]


def slice_specimen(job: dict) -> tuple[list[dict], dict]:
    """Worker: one specimen -> [record fields with image / mask paths], stats."""
    p = job["params"]
    stats: Counter = Counter()
    hu, lab, zooms = load_case(job["ct"], job["label"], float(p["affine_atol"]))
    if float(hu.min()) > -500:
        stats["skip:no_air_not_hu"] += 1
        return [], dict(stats)
    lab, cleared = clear_specks(lab, int(p["speck_vox"]))
    if cleared:
        stats["speck_voxels_cleared"] += cleared
    out_dir = Path(job["out_dir"]) / job["specimen"]
    out = []
    for ax in p["axes"]:
        rem = [d for d in range(3) if d != ax]
        px_mm2 = zooms[rem[0]] * zooms[rem[1]]
        area = (lab > 0).sum(axis=tuple(rem))
        need = max(1, math.ceil(float(p["min_mm2"]) / px_mm2))
        cands = [i for i in range(lab.shape[ax]) if int(area[i]) >= need]
        picks = centre_picks(cands, int(p["slices_per_axis"]))
        stats[f"candidates_axis{ax}"] += len(cands)
        for i in picks:
            img2d = _display(np.take(hu, i, axis=ax))
            lab0 = np.ascontiguousarray(_display(np.take(lab, i, axis=ax)).astype(np.int32))
            c, w = random.Random(f"{job['seed']}::{ax}::{i}").choice(p["ct_windows"])
            img0 = np.ascontiguousarray((np.clip((img2d - (c - w / 2.0)) / w, 0, 1) * 255).round().astype(np.uint8))
            # _display transposes: rows follow rem[1], columns rem[0]
            img8, lab2d = _square_pixels(img0, lab0, row_sp=zooms[rem[1]], col_sp=zooms[rem[0]])
            lab2d = erase_small(np.ascontiguousarray(lab2d), {}, int(p["speck_px"]))
            if not (lab2d > 0).any():
                stats["skip:empty_slice"] += 1
                continue
            k = max(1, min(math.ceil(int(p["display_min_side"]) / max(lab2d.shape)),
                           int(p["display_max_side"]) // max(lab2d.shape)))
            img8, lab2d = enlarge(img8, lab2d.astype(np.uint8), k)
            box = union_box(lab2d > 0)
            stem = f"{job['specimen']}_ax{ax}_{i:04d}"
            ipath, mpath = out_dir / f"{stem}.png", out_dir / f"{stem}_mask.png"
            _write_png(img8, ipath)
            _write_png(lab2d.astype(np.uint8), mpath)
            out.append({"image": str(ipath), "mask": str(mpath), "axis": int(ax), "index": int(i),
                        "mask_values": {"1": p["native"]}, "mask_labels": [p["native"]], "labels": [p["native"]],
                        "boxes": [box], "box_labels": [p["native"]], "count": None,
                        "size": [int(lab2d.shape[1]), int(lab2d.shape[0])], "detection_ok": True, "msv_ok": False,
                        "body_part": p["body_part"], "ct_window": [float(c), float(w)],
                        "scanner_axis": AXIS_NAMES[ax], "pixel_mm": round(min(zooms[rem[0]], zooms[rem[1]]) / k, 5),
                        "enlarge": int(k), "side": job.get("side")})
            stats[f"slices_axis{ax}"] += 1
    stats["specimens_sliced"] += 1
    return out, dict(stats)


def params(ctx: Context) -> dict:
    a = ctx.args
    natives = [lab["native"] for lab in ctx.entry["labels"]]
    if len(natives) != 1:
        raise AdapterError("bony_labyrinth: the entry must have exactly one label (the bony labyrinth)")
    axes = [int(x) for x in a.get("axes", [0, 1, 2])]
    if not axes or any(x not in (0, 1, 2) for x in axes):
        raise AdapterError("bony_labyrinth: adapter_args.axes must list volume axes 0, 1, 2")
    return {"native": natives[0], "axes": axes, "ct_windows": [list(map(float, w)) for w in a["ct_windows"]],
            "slices_per_axis": int(a.get("slices_per_axis", 4)), "min_mm2": float(a.get("min_mm2", 2.0)),
            "speck_vox": int(a.get("speck_vox", 10)), "speck_px": int(a.get("speck_px", 4)),
            "display_min_side": int(a.get("display_min_side", 512)), "display_max_side": int(a.get("display_max_side", 1024)),
            "affine_atol": float(a.get("affine_atol", 1e-3)), "body_part": ctx.entry["metadata"].get("body_part")}


def specimen_side(spec_dir: Path) -> str | None:
    import json
    d = spec_dir / f"{spec_dir.name}_DESC.json"
    try:
        return str(json.loads(d.read_text()).get("SIDE")) if d.is_file() else None
    except (ValueError, OSError):
        return None


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    p = params(ctx)
    listed = list(a.get("specimens") or [])
    if len(listed) != int(a.get("expected_specimens", 23)) or not all(SPECIMEN.match(s) for s in listed):
        raise AdapterError("bony_labyrinth: adapter_args.specimens must list the 23 specimen ids")
    label_files = dict(a.get("label_files") or {})
    skip = dict(a.get("skip_specimens") or {})
    if set(skip) - set(listed) or not all(str(v).strip() for v in skip.values()):
        raise AdapterError("bony_labyrinth: adapter_args.skip_specimens must map listed specimen ids to a reason")
    jobs = []
    for d in sorted(x for x in ctx.raw.iterdir() if x.is_dir() and not x.name.startswith("_")):
        split = "train" if d.name in listed else "unknown"
        if not ctx.usable(split):                       # decided from the folder name, before any file in it is read
            continue
        if d.name in skip:                              # no usable label (reason in the registry): nothing is read
            ctx.stats["skip:listed_specimen"] += 1
            continue
        ct, lab = case_files(d, label_files)
        jobs.append({"ct": str(ct), "label": str(lab), "specimen": d.name, "params": p, "side": specimen_side(d),
                     "out_dir": str(ctx.raw / "_derived" / "slices"),
                     "seed": f"{(ctx.entry.get('source') or {}).get('download_group') or ctx.entry['id']}::{d.name}"})
    missing = sorted(set(listed) - set(skip) - {j["specimen"] for j in jobs})
    if missing:
        ctx.stats["specimens_missing"] += len(missing)
    for job, (slices, stats) in run_jobs(jobs, int(a.get("workers", 4)), fn=slice_specimen):
        ctx.stats.update(stats)
        rel = Path(job["ct"]).relative_to(ctx.raw).as_posix()
        for f in slices:
            f = dict(f)
            image = Path(f.pop("image"))
            yield ctx.record(image, f"{rel}#axis{f['axis']}:{f['index']}", "train", group_override=job["specimen"], **f)
