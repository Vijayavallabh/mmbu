"""CZII CryoET Object Identification adapter (registry entry czii_cryoet_particles, download_group czii_cryoet; CC0).

Layout (data_engine.download with fetch_config czii_cryoet.s3.include_keys; verified 2026-11-26):
  /home/prachh/work/mmbu/raw/czii_cryoet/_fetch/s3/
    dataset_metadata.json                                       DS-10440 metadata (sample, grid preparation)
    <run>/Reconstructions/VoxelSpacing10.012/
      Tomograms/100/<run>.mrc                                   the denoised tomogram: MRC2014, mode 2 (float32), map
                                                                order x, y, z (array [z][y][x]), 630 x 630 x 184 voxels of
                                                                10.012 A, no extended header; protein density is dark
      Tomograms/100/tomogram_metadata.json                      processing 'denoised', voxel_spacing, size
      Annotations/10[0-5]/<object>-2.0_point.ndjson             ground-truth particle centres, one JSON object per line
                                                                {"type": "point", "location": {x, y, z}} in voxels
      Annotations/10[0-5]/<object>-2.0.json                     annotation metadata: ground_truth_status, object_count,
                                                                annotation_object.name
Runs: the 7 official training runs of DS-10440 (adapter_args.runs). A run folder that is not listed raises (the dataset
holds no other run and no test run). Before any voxel is read: every tomogram's metadata must say 'denoised' with the
registered voxel spacing and size, its MRC header must agree (mode 2, map order 1 2 3, cell / size = voxel spacing), and
every annotation file must be ground truth (ground_truth_status true) whose object_count equals its lines and whose
object name is the one adapter_args.object_names expects; the per-object totals over the runs must equal
adapter_args.expected_points. Model annotations (Annotations/106-117) are never fetched or read.

Rendering: a slab = mean of the `slab` (odd) z-slices centred on z0, clipped to the volume, windowed to 8 bits by the
slab's own `window` percentiles over the whole 630 x 630 field (so crops of one slab share one contrast); native
contrast (dark protein on a grey background). A particle of radius r (adapter_args.radius_A / voxel spacing) whose centre
lies dz = |z - z0| from the slab centre is
  strong   dz <= strong_frac * r                 (its full cross-section is in the slab)
  visible  dz < r + slab // 2                     (some of it shows in the slab mean)
and its visible radius is r_vis = sqrt(r^2 - max(0, dz - slab // 2)^2). Its box is the square of side 2 r_vis around the
centre (pixel (col, row) = (x, y)), clipped to the crop.

Ground truth is incomplete by the authors' own account (Peck et al. 2024: 'our ground truth labels very likely missed some
true positives'; Peck et al. 2025: thousands of valid particles missing from the challenge ground truth; only score-1
ribosomes kept), so no record claims to box every particle: box records carry detection_ok false and serve
grounded_box only (registry tasks).

Records (per run; particles visited in a seeded order 'czii_cryoet::<run>::<kind>'):
  box             a crop of box_crop px around a not yet covered particle p (slab centred at round(p.z), crop origin
                  uniform such that p lies at least box_margin px inside): one box per strong particle in the crop
                  (a box clipped to under half its area at the crop border is left out). A box is dropped when a
                  visible particle of ANOTHER species covers more than overlap_max of it (the outline would hold two
                  species). Boxed particles count as covered. Kept when p's own box survives: boxes (largest first),
                  box_labels, detection_ok false.
  classification  a crop of cls_crop px centred on each particle (slab centred at round(z); the crop is shifted inside
                  the field at the edges), kept when no visible particle of another species has cls_clash_keep or more
                  of its box inside the crop and
                  no kept classification crop of the same run lies within cls_min_dist px in x and y and dedup_dz
                  slices in z (neighbouring slices are near-duplicates): labels [native].
Written once: <raw>/_derived/s<slab>_w<lo>-<hi>/<run>/<kind>_z<z0>_x<x0>_y<y0>.png (8-bit grey). Extra record fields:
run, kind, z0, slab, crop_xy (top-left in the tomogram), voxel_A, particle {object, index, xyz} of the anchor particle.

Groups and holdout: group = run (adapter_args.group_from must give the run); core's group hash keyed by the download
group, with adapter_args.holdout_frac chosen so that exactly one of the seven runs is held out for MSV-ID.
"""
from __future__ import annotations

import json
import math
import os
import random
import re
import struct
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image

from data_engine.adapters.core import AdapterError, Context
from data_engine.guard import assert_not_quarantined

TOMO = "Reconstructions/VoxelSpacing{vs}/Tomograms/100/{run}.mrc"
POINTS = re.compile(r"^Reconstructions/VoxelSpacing(?P<vs>[\d.]+)/Annotations/(?P<id>\d+)/(?P<obj>[a-z0-9_]+)-2\.0_point\.ndjson$")
RUN = re.compile(r"^TS_\d+_\d+$")


# ---- files --------------------------------------------------------------------------------------------------------------
def mrc_header(path: Path) -> dict:
    """The MRC2014 fields this adapter needs (little-endian files only)."""
    with open(path, "rb") as f:
        h = f.read(1024)
    if len(h) < 1024 or h[208:212] != b"MAP ":
        raise AdapterError(f"{path.name}: not an MRC2014 file")
    if h[212:214] != b"\x44\x44" and h[212:214] != b"\x44\x41":
        raise AdapterError(f"{path.name}: machine stamp {h[212:216].hex()} is not little-endian")
    nx, ny, nz, mode = struct.unpack("<4i", h[:16])
    return {"nx": nx, "ny": ny, "nz": nz, "mode": mode, "cella": struct.unpack("<3f", h[40:52]),
            "map": struct.unpack("<3i", h[64:76]), "nsymbt": struct.unpack("<i", h[92:96])[0]}


def open_volume(path: Path, voxel_A: float, size: tuple[int, int, int]) -> np.memmap:
    """[z][y][x] float32 memmap of a mode-2 MRC with map order x, y, z, checked against the expected size and voxel."""
    h = mrc_header(path)
    if h["mode"] != 2 or h["map"] != (1, 2, 3):
        raise AdapterError(f"{path.name}: mode {h['mode']} / map order {h['map']}, expected 2 / (1, 2, 3)")
    if (h["nx"], h["ny"], h["nz"]) != tuple(size):
        raise AdapterError(f"{path.name}: {h['nx']} x {h['ny']} x {h['nz']} voxels, expected {size}")
    if abs(h["cella"][0] / h["nx"] - voxel_A) > 1e-3 or abs(h["cella"][2] / h["nz"] - voxel_A) > 1e-3:
        raise AdapterError(f"{path.name}: voxel {h['cella'][0] / h['nx']:.4f} A, expected {voxel_A}")
    need = 1024 + h["nsymbt"] + 4 * h["nx"] * h["ny"] * h["nz"]
    if path.stat().st_size != need:
        raise AdapterError(f"{path.name}: {path.stat().st_size} bytes, header implies {need}")
    return np.memmap(path, dtype="<f4", mode="r", offset=1024 + h["nsymbt"], shape=(h["nz"], h["ny"], h["nx"]))


def read_points(path: Path) -> list[tuple[float, float, float]]:
    out = []
    for i, line in enumerate(path.read_text().splitlines()):
        if not line.strip():
            continue
        d = json.loads(line)
        if d.get("type") != "point" or set(d.get("location") or {}) != {"x", "y", "z"}:
            raise AdapterError(f"{path.name} line {i + 1}: not a point annotation")
        loc = d["location"]
        out.append((float(loc["x"]), float(loc["y"]), float(loc["z"])))
    return out


# ---- geometry -----------------------------------------------------------------------------------------------------------
def visibility(dz: float, r: float, half: int, strong_frac: float) -> tuple[bool, bool, float]:
    """(strong, visible, visible radius) of a particle of radius r whose centre lies dz slices from the slab centre."""
    dz = abs(dz)
    visible = dz < r + half
    r_vis = math.sqrt(max(0.0, r * r - max(0.0, dz - half) ** 2)) if visible else 0.0
    return dz <= strong_frac * r, visible, r_vis


def box_of(x: float, y: float, r_vis: float, x0: int, y0: int, size: int) -> tuple[list[float], float]:
    """([x, y, w, h] of the particle's square clipped to the crop, kept share of its area)."""
    bx0, by0, bx1, by1 = x - x0 - r_vis, y - y0 - r_vis, x - x0 + r_vis, y - y0 + r_vis
    cx0, cy0, cx1, cy1 = max(0.0, bx0), max(0.0, by0), min(float(size), bx1), min(float(size), by1)
    full = (bx1 - bx0) * (by1 - by0)
    if cx1 <= cx0 or cy1 <= cy0 or full <= 0:
        return [0.0, 0.0, 0.0, 0.0], 0.0
    return [cx0, cy0, cx1 - cx0, cy1 - cy0], (cx1 - cx0) * (cy1 - cy0) / full


def overlap_share(a: list[float], b: list[float]) -> float:
    """Share of box a ([x, y, w, h]) covered by box b."""
    ix = max(0.0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    return ix * iy / (a[2] * a[3]) if a[2] * a[3] > 0 else 0.0


class Slabs:
    """8-bit slab projections of one tomogram, computed once per slab centre."""

    def __init__(self, vol: np.memmap, slab: int, window: tuple[float, float]):
        if slab < 1 or slab % 2 == 0:
            raise AdapterError(f"slab must be an odd number of slices, got {slab}")
        self.vol, self.half, self.window, self._cache = vol, slab // 2, window, {}

    def get(self, z0: int) -> np.ndarray:
        if z0 not in self._cache:
            a = np.asarray(self.vol[max(0, z0 - self.half):min(self.vol.shape[0], z0 + self.half + 1)], dtype=np.float32)
            m = a.mean(axis=0)
            lo, hi = np.percentile(m, self.window)
            if not hi > lo:
                raise AdapterError(f"flat slab at z {z0}")
            self._cache[z0] = (np.clip((m - lo) / (hi - lo), 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
        return self._cache[z0]


def save_once(arr: np.ndarray, path: Path) -> bool:
    if path.exists():
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.{os.getpid()}.tmp.png")
    Image.fromarray(arr).save(tmp, format="PNG")
    os.replace(tmp, path)
    return True


# ---- adapter ------------------------------------------------------------------------------------------------------------
def _params(a: dict) -> dict:
    return {"slab": int(a.get("slab", 7)), "window": tuple(float(v) for v in a.get("window", [1, 99])),
            "strong_frac": float(a.get("strong_frac", 0.5)), "box_crop": int(a.get("box_crop", 256)),
            "box_margin": int(a.get("box_margin", 24)), "min_box_keep": float(a.get("min_box_keep", 0.5)),
            "overlap_max": float(a.get("overlap_max", 0.25)), "cls_crop": int(a.get("cls_crop", 96)),
            "cls_min_dist": float(a.get("cls_min_dist", 48)), "dedup_dz": int(a.get("dedup_dz", 7)),
            "cls_clash_keep": float(a.get("cls_clash_keep", 0.5))}


def load_run(ctx: Context, run_dir: Path, natives: dict[str, str]) -> tuple[dict, list[dict]]:
    """Tomogram metadata (checked) and the run's ground-truth particles [{object, native, index, x, y, z}]."""
    a = ctx.args
    vs = float(a["voxel_A"])
    rec_dir = run_dir / f"Reconstructions/VoxelSpacing{a['voxel_dir']}"
    meta = json.loads((rec_dir / "Tomograms/100/tomogram_metadata.json").read_text())
    size = tuple(int(meta["size"][k]) for k in ("x", "y", "z"))
    if meta.get("processing") != "denoised" or abs(float(meta.get("voxel_spacing", 0)) - vs) > 1e-6 \
            or list(size) != list(a["size_xyz"]):
        raise AdapterError(f"{run_dir.name}: tomogram 100 is {meta.get('processing')!r} at {meta.get('voxel_spacing')} A, "
                           f"size {size}; expected denoised at {vs} A, {a['size_xyz']}")
    particles = []
    want = {str(k): str(v) for k, v in (a.get("object_names") or {}).items()}
    for f in sorted(rec_dir.glob("Annotations/*/*_point.ndjson")):
        m = POINTS.match(f.relative_to(run_dir).as_posix())
        if not m:
            raise AdapterError(f"unexpected annotation file {f.relative_to(ctx.raw)}")
        obj = m["obj"]
        if obj not in natives:
            raise AdapterError(f"{f.name}: object {obj!r} not in adapter_args.label_values")
        am = json.loads(f.with_name(f.name.replace("_point.ndjson", ".json")).read_text())
        pts = read_points(f)
        if am.get("ground_truth_status") is not True:
            raise AdapterError(f"{f.relative_to(ctx.raw)}: not a ground-truth annotation")
        if int(am.get("object_count", -1)) != len(pts):
            raise AdapterError(f"{f.name}: object_count {am.get('object_count')} != {len(pts)} points")
        if want and (am.get("annotation_object") or {}).get("name") != want.get(obj):
            raise AdapterError(f"{f.name}: annotation object {(am.get('annotation_object') or {}).get('name')!r}, "
                               f"expected {want.get(obj)!r}")
        for i, (x, y, z) in enumerate(pts):
            if not (0 <= x < size[0] and 0 <= y < size[1] and 0 <= z < size[2]):
                ctx.stats["skip:point_outside_volume"] += 1
                continue
            particles.append({"object": obj, "native": natives[obj], "index": i, "x": x, "y": y, "z": z})
    return {"size": size, "voxel_A": vs, "tomogram": rec_dir / "Tomograms/100" / f"{run_dir.name}.mrc"}, particles


def iter_records(ctx: Context) -> Iterator[dict]:
    assert_not_quarantined(ctx.raw)
    a = ctx.args
    p = _params(a)
    natives = {str(k): v for k, v in (a.get("label_values") or {}).items()}
    reg = {lab["native"] for lab in ctx.entry["labels"]}
    if set(natives.values()) != reg:
        raise AdapterError("adapter_args.label_values must map onto exactly the registry natives")
    radius_A = {str(k): float(v) for k, v in (a.get("radius_A") or {}).items()}
    if set(radius_A) != set(natives):
        raise AdapterError("adapter_args.radius_A must give a radius for every object in label_values")
    root = ctx.raw / a.get("root", "_fetch/s3")
    runs = list(a["runs"])
    on_disk = sorted(d.name for d in root.iterdir() if d.is_dir())
    if on_disk != sorted(runs):
        raise AdapterError(f"run folders {on_disk} differ from adapter_args.runs {sorted(runs)}")
    key = (ctx.entry.get("source") or {}).get("download_group") or ctx.entry["id"]
    tag = f"s{p['slab']}_w{p['window'][0]:g}-{p['window'][1]:g}"
    loaded, totals = {}, {}
    for run in runs:                                            # every check before any voxel is read
        if not RUN.match(run):
            raise AdapterError(f"unexpected run name {run!r}")
        meta, parts = load_run(ctx, root / run, natives)
        loaded[run] = (meta, parts)
        for q in parts:
            totals[q["object"]] = totals.get(q["object"], 0) + 1
    want = {str(k): int(v) for k, v in (a.get("expected_points") or {}).items()}
    if want and totals != want:
        raise AdapterError(f"ground-truth points per object {totals} differ from adapter_args.expected_points {want}")
    for run in runs:
        meta, parts = loaded[run]
        rel_tomo = meta["tomogram"].relative_to(ctx.raw).as_posix()
        g = ctx.group(rel_tomo)
        if g != run:
            raise AdapterError(f"group_from gave {g!r} for {rel_tomo}, expected {run!r}")
        if not ctx.usable("train"):                              # DS-10440 is the official training set
            continue
        vol = open_volume(meta["tomogram"], meta["voxel_A"], meta["size"])
        slabs = Slabs(vol, p["slab"], p["window"])
        for q in parts:
            q["r"] = radius_A[q["object"]] / meta["voxel_A"]
        ctx.stats["runs"] += 1
        ctx.stats[f"particles:{run}"] += len(parts)
        out = ctx.raw / "_derived" / tag / run
        common = {"run": run, "slab": p["slab"], "voxel_A": meta["voxel_A"]}
        yield from _box_records(ctx, run, rel_tomo, parts, slabs, meta["size"], p, key, out, common)
        yield from _cls_records(ctx, run, rel_tomo, parts, slabs, meta["size"], p, key, out, common)


def _visible(parts: list[dict], z0: int, half: int, strong_frac: float) -> list[tuple[int, dict, bool, float]]:
    """(index, particle, strong, visible radius) of every particle visible in the slab centred on z0."""
    out = []
    for j, q in enumerate(parts):
        strong, vis, r_vis = visibility(q["z"] - z0, q["r"], half, strong_frac)
        if vis:
            out.append((j, q, strong, r_vis))
    return out


def _record(ctx: Context, run: str, rel_tomo: str, kind: str, img: np.ndarray, z0: int, x0: int, y0: int, out: Path,
            anchor: dict, common: dict, **fields) -> dict:
    name = f"{kind}_z{z0}_x{x0}_y{y0}"
    path = out / f"{name}.png"
    ctx.stats["crops_written"] += save_once(img, path)
    rec = ctx.record(path, f"{rel_tomo}#{name}", "train", group_override=run, size=[img.shape[1], img.shape[0]],
                     **fields)
    rec.update(common, kind=kind, z0=z0, crop_xy=[x0, y0],
               particle={"object": anchor["object"], "index": anchor["index"],
                         "xyz": [round(anchor["x"], 2), round(anchor["y"], 2), round(anchor["z"], 2)]})
    ctx.stats[f"records:{kind}"] += 1
    return rec


def _box_records(ctx, run, rel_tomo, parts, slabs, size, p, key, out, common) -> Iterator[dict]:
    S, half, nx, ny = p["box_crop"], p["slab"] // 2, size[0], size[1]
    rng = random.Random(f"{key}::{run}::box")
    order = list(range(len(parts)))
    rng.shuffle(order)
    covered = set()
    for i in order:
        if i in covered:
            continue
        q = parts[i]
        z0 = int(round(q["z"]))
        lo_x, hi_x = int(math.ceil(q["x"] + p["box_margin"] - S)), int(math.floor(q["x"] - p["box_margin"]))
        lo_y, hi_y = int(math.ceil(q["y"] + p["box_margin"] - S)), int(math.floor(q["y"] - p["box_margin"]))
        x0 = min(max(rng.randint(lo_x, max(lo_x, hi_x)), 0), nx - S)
        y0 = min(max(rng.randint(lo_y, max(lo_y, hi_y)), 0), ny - S)
        vis = _visible(parts, z0, half, p["strong_frac"])
        boxes = []                                              # (box, kept share, strong, index, particle)
        for j, o, strong, r_vis in vis:
            b, keep = box_of(o["x"], o["y"], r_vis, x0, y0, S)
            if keep > 0:
                boxes.append((b, keep, strong, j, o))
        kept, anchor_ok = [], False
        for b, keep, strong, j, o in boxes:
            if not strong:
                continue
            if keep < p["min_box_keep"]:
                ctx.stats["box_skipped:border"] += 1
                continue
            if any(o2["native"] != o["native"] and overlap_share(b, b2) > p["overlap_max"] for b2, _, _, _, o2 in boxes):
                ctx.stats["box_skipped:other_species_overlap"] += 1
                continue
            kept.append((b, j, o))
            anchor_ok |= j == i
        covered.add(i)
        if not anchor_ok:
            ctx.stats["box_rejected:anchor_box_dropped"] += 1
            continue
        covered.update(j for _, j, _ in kept)
        kept.sort(key=lambda t: (-(t[0][2] * t[0][3]), t[0][1], t[0][0]))
        img = slabs.get(z0)[y0:y0 + S, x0:x0 + S]
        ctx.stats["box_boxes"] += len(kept)
        yield _record(ctx, run, rel_tomo, "box", img, z0, x0, y0, out, q, common,
                      boxes=[[round(v, 2) for v in b] for b, _, _ in kept], box_labels=[o["native"] for _, _, o in kept],
                      detection_ok=False)


def _cls_records(ctx, run, rel_tomo, parts, slabs, size, p, key, out, common) -> Iterator[dict]:
    C, half, nx, ny = p["cls_crop"], p["slab"] // 2, size[0], size[1]
    rng = random.Random(f"{key}::{run}::classification")
    order = list(range(len(parts)))
    rng.shuffle(order)
    taken: list[tuple[float, float, int, str]] = []
    for i in order:
        q = parts[i]
        z0 = int(round(q["z"]))
        x0 = min(max(int(round(q["x"] - C / 2)), 0), nx - C)
        y0 = min(max(int(round(q["y"] - C / 2)), 0), ny - C)
        if any(n == q["native"] and abs(q["x"] - tx) < p["cls_min_dist"] and abs(q["y"] - ty) < p["cls_min_dist"]
               and abs(z0 - tz) < p["dedup_dz"] for tx, ty, tz, n in taken):
            ctx.stats["cls_skipped:near_duplicate"] += 1
            continue
        clash = False
        for _, o, strong, r_vis in _visible(parts, z0, half, p["strong_frac"]):
            if o["native"] != q["native"] and box_of(o["x"], o["y"], r_vis, x0, y0, C)[1] >= p["cls_clash_keep"]:
                clash = True
                break
        if clash:
            ctx.stats["cls_skipped:other_species_in_crop"] += 1
            continue
        taken.append((q["x"], q["y"], z0, q["native"]))
        img = slabs.get(z0)[y0:y0 + C, x0:x0 + C]
        yield _record(ctx, run, rel_tomo, "classification", img, z0, x0, y0, out, q, common, labels=[q["native"]])
