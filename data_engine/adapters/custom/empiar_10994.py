"""EMPIAR-10994 adapter (registry entries empiar_10994_organelle / _condition / _specimen, download_group empiar_10994).

Layout (verified 2026-10-11): the EMPIAR HTTPS mirror was crawled to <raw>/_downloads/empiar_world_availability_10994_
data_<image set>_<folder>/:
  160621_HeLa_Control: 02_processed_dataset/160621_HeLa_R01_001-578.tif (8-bit L, 1453 x 1477, ~15.3 nm/px from the
    TIFF resolution), 03_models/OrganelleModel_TIF/Labels_160621_HeLa_R01_combined3_001-578.tif (LZW label maps, values
    0-6 per readme.txt) and 03_models/CellOutlineModel_TIF/Labels_cell_outlines_001-578.tif ({0, 1}; whole-cell mask);
  161107_HeLa_REEP3-4_KD_LBR: 02_processed_dataset/161107_HeLa_REEP3-4_KD_LBR_001-471.tif (8-bit L, 1600 x 1586,
    ~14.8 nm/px) and 03_models/Model_TIF/Labels_161107_HeLa_REEP3-4_KD_LBR_001-471.tif (values 0-4 per readme.txt).
The MIB .model/.mask files are ignored. Slice counts and sizes of images, label maps and outlines are checked.
Each volume's material indices come from its own readme (index 2 is ER in the control model and Lipid Droplets in the
knockdown model), given per volume in adapter_args.volumes.<v>.material_index.

No official split: every view is official 'train'; the group is the cell volume (group_from) and holdout_frac is 0,
because holding out one of the two volumes would remove a class (split.notes).

Modelled region: both models cover the spindle and the inner cytoplasm only; organelles in the outer rim of the cell
(many mitochondria, ER sheets) are unlabelled. A slice's modelled region is the convex hull of its organelle labels,
intersected with the cell outline when the volume has one (the control cell: 99-100 % of the hull lies inside its
'segmented cell outline' mask, which is used for this only and never becomes a label). The same rule serves both cells,
so the condition classes do not differ in how views are placed.

Views (neighbouring sections are 30 nm apart, so slices are subsampled; z = the 1-based slice number):
  {kind: tile, size, step, slice_start, slice_step, round_robin}: a size x size grid evenly spanning the slice
    (1 + round((side - size) / step) positions per axis) on slices z = slice_start, +slice_step, ...; on the j-th of
    those slices only grid positions p (row-major index) with (p + j) % round_robin == 0 are cut, so one xy position
    recurs only every round_robin * slice_step sections. Kept if >= min_inside of the tile lies in the modelled region.
  {kind: region, slice_start, slice_step, margin}: the bounding box of the modelled region (+ margin px), kept if the
    region covers >= min_region_px.
  {kind: around, materials, size, slice_start, slice_step}: a size x size crop centred on the pixels of the listed
    materials (by native) on slices where they are present (for rare materials such as the centrioles).
  Optional per spec: min_inside, modes (the adapter modes that use the spec).
Crops are written once to <raw>/_derived/views/<volume>/ and shared by the three entries.

Modes (adapter_args.mode):
  organelle: grounded_mask records. The view's label map (material indices) is written to <raw>/_derived/masks/<volume>/;
    a material counts as present with >= max(mask_min_px, mask_min_frac * view area) px, smaller fragments are erased
    from the stored map so that the mask and mask_values agree. Views with no present material are dropped. The
    control model's three ER materials stay separate natives (never merged).
  condition: one label per volume (adapter_args.volumes.<v>.condition).
  specimen: the entry's single native for every view.
"""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import ConvexHull

from data_engine.adapters.core import AdapterError, Context

NUM = re.compile(r"_(?P<z>\d{3})\.tif$")


def positions(side: int, size: int, step: int) -> list[int]:
    """Evenly spaced crop offsets covering [0, side): 1 + round((side - size) / step) of them (centred when one)."""
    if size >= side:
        return [0]
    n = 1 + round((side - size) / step)
    if n == 1:
        return [(side - size) // 2]
    return [round(i * (side - size) / (n - 1)) for i in range(n)]


def _save(arr: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.{os.getpid()}.tmp.png")
    Image.fromarray(arr).save(tmp)
    tmp.replace(path)


def _read(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        if getattr(im, "n_frames", 1) != 1 or im.mode != "L":
            raise AdapterError(f"{path.name}: expected a single-page 8-bit L TIFF, got mode {im.mode}")
        return np.asarray(im)


def _by_z(ctx: Context, pattern: str | None) -> dict[int, Path]:
    if not pattern:
        return {}
    out = {}
    for f in ctx.glob(pattern):
        m = NUM.search(f.name)
        if not m:
            raise AdapterError(f"empiar_10994: unexpected slice name {f.name}")
        out[int(m["z"])] = f
    if not out:
        raise AdapterError(f"empiar_10994: nothing matches {pattern!r} under {ctx.raw}")
    return out


def hull_mask(labels: np.ndarray) -> np.ndarray:
    """Convex hull of the labelled pixels (sampled on a 4-px grid) as an HxW bool mask."""
    ys, xs = np.nonzero(labels[::4, ::4] > 0)
    if len(xs) < 3:
        return np.zeros(labels.shape, bool)
    pts = np.stack([xs * 4 + 2, ys * 4 + 2], 1).astype(float)
    try:
        hv = pts[ConvexHull(pts).vertices]
    except Exception:                                   # collinear points: no area
        return np.zeros(labels.shape, bool)
    im = Image.new("L", (labels.shape[1], labels.shape[0]), 0)
    ImageDraw.Draw(im).polygon([(float(x), float(y)) for x, y in hv], fill=1)
    return np.asarray(im).astype(bool)


def _chosen(spec: dict, zs: list[int]) -> list[int]:
    start, step = int(spec.get("slice_start", zs[0])), int(spec["slice_step"])
    return [z for z in zs if z >= start and (z - start) % step == 0]


def plan_tiles(specs: list[dict], zs: list[int], width: int, height: int) -> dict[int, list[tuple]]:
    """slice z -> [(tag, box (x, y, w, h), spec)] for the grid tiles."""
    plan: dict[int, list[tuple]] = {}
    for spec in specs:
        if spec["kind"] != "tile":
            continue
        size, tstep, rr = int(spec["size"]), int(spec["step"]), int(spec.get("round_robin", 1))
        grid = [(x, y) for y in positions(height, size, tstep) for x in positions(width, size, tstep)]
        for j, z in enumerate(_chosen(spec, zs)):
            for p, (x, y) in enumerate(grid):
                if (p + j) % rr == 0:
                    plan.setdefault(z, []).append((f"t{size}_x{x:04d}_y{y:04d}", (x, y, size, size), spec))
    return plan


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    mode = a["mode"]
    natives = [lab["native"] for lab in ctx.entry["labels"]]
    if mode == "specimen" and len(natives) != 1:
        raise AdapterError(f"{ctx.entry['id']}: expected one specimen native, got {natives}")
    min_inside, min_region = float(a.get("min_inside", 0.75)), int(a.get("min_region_px", 65536))
    min_px, min_frac = int(a.get("mask_min_px", 50)), float(a.get("mask_min_frac", 2e-4))
    specs = [s for s in a["views"] if mode in s.get("modes", [mode])]
    for s in specs:
        if s["kind"] not in ("tile", "region", "around"):
            raise AdapterError(f"empiar_10994: unknown view kind {s['kind']!r}")
    for vname, v in a["volumes"].items():
        images, labels = _by_z(ctx, v["images"]), _by_z(ctx, v["organelle_labels"])
        outlines = _by_z(ctx, v.get("cell_outline_labels"))
        if set(images) != set(labels) or (outlines and set(outlines) != set(images)):
            raise AdapterError(f"empiar_10994 {vname}: image / label / outline slice numbers differ "
                               f"({len(images)} / {len(labels)} / {len(outlines)})")
        if v.get("slices") and int(v["slices"]) != len(images):
            raise AdapterError(f"empiar_10994 {vname}: {len(images)} slices, expected {v['slices']}")
        width, height = (int(s) for s in v["slice_size"])
        index = {int(k): n for k, n in (v.get("material_index") or {}).items()}
        by_native = {n: i for i, n in index.items()}
        if mode == "organelle":
            for n in index.values():
                if n not in natives:
                    raise AdapterError(f"{ctx.entry['id']}: material {n!r} is not a registry native")
        label = {"condition": v.get("condition"), "specimen": natives[0]}.get(mode)
        if mode in ("condition", "specimen") and label not in natives:
            raise AdapterError(f"{ctx.entry['id']}: {mode} label {label!r} for {vname} is not a registry native")
        zs = sorted(images)
        tiles = plan_tiles(specs, zs, width, height)
        others = {}                                          # z -> [region / around specs]
        for s in specs:
            if s["kind"] in ("region", "around"):
                for z in _chosen(s, zs):
                    others.setdefault(z, []).append(s)
        vdir, mdir = ctx.raw / "_derived" / "views" / vname, ctx.raw / "_derived" / "masks" / vname
        for z in sorted(set(tiles) | set(others)):
            f = images[z]
            rel_file = f.relative_to(ctx.raw).as_posix()
            split = ctx.official_split(rel_file)
            if not ctx.usable(split):                       # no official split: always 'train'
                continue
            img = _read(f)
            lab = _read(labels[z])
            if img.shape != (height, width) or lab.shape != img.shape:
                raise AdapterError(f"{rel_file}: image {img.shape[::-1]} / label {lab.shape[::-1]} != {width}x{height}")
            region = hull_mask(lab)
            if outlines:
                cell = _read(outlines[z]) > 0
                if cell.shape != img.shape:
                    raise AdapterError(f"{rel_file}: outline size {cell.shape[::-1]} != {width}x{height}")
                region &= cell
            views = []
            for tag, (x, y, w, h), s in tiles.get(z, []):
                if region[y:y + h, x:x + w].mean() < float(s.get("min_inside", min_inside)):
                    ctx.stats["skip:tile_outside_modelled_region"] += 1
                    continue
                views.append((tag, (x, y, w, h)))
            for s in others.get(z, []):
                if s["kind"] == "region":
                    if region.sum() < min_region:
                        ctx.stats["skip:small_region"] += 1
                        continue
                    ys, xs = np.nonzero(region)
                    m = int(s.get("margin", 32))
                    x0, y0 = max(0, int(xs.min()) - m), max(0, int(ys.min()) - m)
                    x1, y1 = min(width, int(xs.max()) + 1 + m), min(height, int(ys.max()) + 1 + m)
                    views.append((f"r_x{x0:04d}_y{y0:04d}_w{x1 - x0}_h{y1 - y0}", (x0, y0, x1 - x0, y1 - y0)))
                else:
                    ids = [by_native[n] for n in s["materials"] if n in by_native]
                    sel = np.isin(lab, ids) if ids else np.zeros(lab.shape, bool)
                    if sel.sum() < max(min_px, min_frac * int(s["size"]) ** 2):
                        continue
                    ys, xs = np.nonzero(sel)
                    size = int(s["size"])
                    x0 = int(min(max(0, round(xs.mean() - size / 2)), width - size))
                    y0 = int(min(max(0, round(ys.mean() - size / 2)), height - size))
                    views.append((f"a{size}_x{x0:04d}_y{y0:04d}", (x0, y0, size, size)))
            for tag, (x, y, w, h) in views:
                fields = {}
                if mode == "organelle":
                    crop = lab[y:y + h, x:x + w].copy()
                    thr = max(min_px, min_frac * w * h)
                    counts = np.bincount(crop.ravel(), minlength=256)
                    present = [i for i in sorted(index) if counts[i] >= thr]
                    crop[~np.isin(crop, present)] = 0           # unmapped values and below-threshold fragments
                    if not present:
                        ctx.stats["skip:no_material"] += 1
                        continue
                    mpath = mdir / f"z{z:03d}_{tag}.png"
                    if not mpath.exists():
                        _save(crop.astype(np.uint8), mpath)
                    names = sorted({index[i] for i in present})
                    fields = {"labels": names, "mask": str(mpath), "mask_values": {str(i): index[i] for i in present},
                              "mask_labels": names}
                    for i in present:
                        ctx.stats[f"present:{index[i]}"] += 1
                else:
                    fields = {"labels": [label]}
                ipath = vdir / f"z{z:03d}_{tag}.png"
                if not ipath.exists():
                    _save(np.ascontiguousarray(img[y:y + h, x:x + w]), ipath)
                ctx.stats[f"view:{vname}:{tag.split('_')[0]}"] += 1
                yield ctx.record(ipath, f"{rel_file}#{tag}", split, size=[w, h], **fields)
