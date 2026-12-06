"""CryoET Data Portal segmentation-mask adapter (OME-Zarr tomograms and ground-truth segmentation masks; CC0); registry
entry cryoet_pombe_organelles (download_group cryoet_pombe; adapter_args.module names this module).

Layout (data_engine.download with fetch_config <group>.s3.include_keys; keys relative to s3://cryoet-data-portal-public/<ds>/):
  <raw>/_fetch/s3/<run>/Reconstructions/VoxelSpacing<vs>/Tomograms/100/<run>.zarr/.zattrs      OME-NGFF multiscales
  <raw>/_fetch/s3/<run>/Reconstructions/VoxelSpacing<vs>/Tomograms/100/<run>.zarr/<L>/.zarray  zarr v2, float32
  <raw>/_fetch/s3/<run>/Reconstructions/VoxelSpacing<vs>/Tomograms/100/<run>.zarr/<L>/<z>/<y>/<x>
  <raw>/_fetch/s3/<run>/Reconstructions/VoxelSpacing<vs>/Annotations/<id>/<file>-1.0_segmentationmask.zarr/<L>/...  int8 0/1
Chunks are blosc-compressed (numcodecs); '/' separated keys; a missing chunk is the fill value. Only level <L>
(adapter_args.level) and only the registered ground-truth annotation ids are fetched; model annotations are never fetched.

Records (grounded_mask, one label each): per run, for each slice z = int(fraction * depth) of adapter_args.slice_fracs at
level L, the mean of `slab` planes centred on z, windowed to 8 bits by its own `window` percentiles, is written once; for each
registered object of the run whose mask plane z holds at least min_px pixels, the binary mask is written once and a record
is yielded: labels [object name], mask, mask_values {"1": object}, mask_labels [object]. Group = run (one tomogram).
Checks before any record: the run folders on disk equal adapter_args.runs; each tomogram level's shape equals the registered
level-0 size halved L times (rounded up) and its scale equals voxel_A * 2^L; every registered mask exists at level L with
the tomogram's shape and an integer dtype; no unregistered annotation folder is on disk.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image

from data_engine.adapters.core import AdapterError, Context


def zmeta(arr: Path) -> dict:
    p = arr / ".zarray"
    if not p.is_file():
        raise AdapterError(f"cryoet: {p} is missing")
    meta = json.loads(p.read_text())
    if meta.get("zarr_format") != 2 or meta.get("order") != "C" or meta.get("filters") or \
            meta.get("dimension_separator", ".") != "/" or (meta.get("compressor") or {}).get("id") not in (None, "blosc"):
        raise AdapterError(f"cryoet: {p}: expected zarr v2, C order, '/' keys, blosc or no compressor; got {meta}")
    return meta


def level_scale(group: Path, level: str) -> float:
    p = group / ".zattrs"
    if not p.is_file():
        raise AdapterError(f"cryoet: {p} is missing")
    for ds in json.loads(p.read_text())["multiscales"][0]["datasets"]:
        if ds["path"] == level:
            return float(ds["coordinateTransformations"][0]["scale"][0])
    raise AdapterError(f"cryoet: {p} has no level {level}")


def read_plane(arr: Path, meta: dict, z: int) -> np.ndarray:
    """Plane z (all rows and columns) of a zarr v2 array."""
    import numcodecs
    cz, cy, cx = meta["chunks"]
    _, ny, nx = meta["shape"]
    dtype = np.dtype(meta["dtype"])
    codec = numcodecs.get_codec(meta["compressor"]) if meta.get("compressor") else None
    out = np.full((ny, nx), meta.get("fill_value") or 0, dtype)
    for by in range(math.ceil(ny / cy)):
        for bx in range(math.ceil(nx / cx)):
            f = arr / str(z // cz) / str(by) / str(bx)
            if not f.is_file():
                continue
            raw = f.read_bytes()
            buf = codec.decode(raw) if codec else raw
            chunk = np.frombuffer(buf, dtype).reshape(cz, cy, cx)[z % cz]
            ye, xe = min(ny, (by + 1) * cy), min(nx, (bx + 1) * cx)
            out[by * cy:ye, bx * cx:xe] = chunk[:ye - by * cy, :xe - bx * cx]
    return out


def save_once(arr: np.ndarray, path: Path) -> None:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp.png")
        Image.fromarray(arr).save(tmp)
        tmp.replace(path)


def check_run(ctx: Context, run: str, r: dict) -> tuple[Path, dict, dict[str, tuple[Path, dict]]]:
    a = ctx.args
    level, vs = str(a.get("level", "1")), str(a["voxel_dir"])
    rec = ctx.raw / str(a.get("root") or "_fetch/s3") / run / "Reconstructions" / f"VoxelSpacing{vs}"
    tomo_group = rec / "Tomograms" / "100" / f"{run}.zarr"
    tomo = tomo_group / level
    tmeta = zmeta(tomo)
    want = [int(s) for s in r["size_zyx"]]
    for _ in range(int(level)):
        want = [math.ceil(s / 2) for s in want]
    if list(tmeta["shape"]) != want:
        raise AdapterError(f"cryoet: {run} level {level} shape {tmeta['shape']}, registered {want}")
    if abs(level_scale(tomo_group, level) - float(a["voxel_A"]) * 2 ** int(level)) > 0.01:
        raise AdapterError(f"cryoet: {run} level {level} scale differs from voxel_A * 2^{level}")
    files = {str(k): str(v) for k, v in (a.get("object_files") or {}).items()}
    masks = {}
    for obj, aid in r["annotations"].items():
        arr = rec / "Annotations" / str(aid) / f"{files[obj]}-1.0_segmentationmask.zarr" / level
        meta = zmeta(arr)
        if list(meta["shape"]) != list(tmeta["shape"]) or np.dtype(meta["dtype"]).kind not in "iu":
            raise AdapterError(f"cryoet: {run}/{obj} mask {meta['shape']} {meta['dtype']} does not match the tomogram")
        masks[obj] = (arr, meta)
    on_disk = sorted(p.name for p in (rec / "Annotations").iterdir() if p.is_dir()) if (rec / "Annotations").is_dir() else []
    if on_disk != sorted(str(v) for v in r["annotations"].values()):
        raise AdapterError(f"cryoet: {run} annotation folders on disk {on_disk} differ from the registry")
    return tomo, tmeta, masks


def iter_records(ctx: Context) -> Iterator[dict]:
    split = "train"                                   # every registered run (no official split; holdout by tomogram)
    if not ctx.usable(split):                         # before any file is read
        return
    a = ctx.args
    runs = {str(k): v for k, v in (a.get("runs") or {}).items()}
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    used = {o for r in runs.values() for o in r["annotations"]}
    if not runs or used != natives or set(a.get("object_files") or {}) != natives:
        raise AdapterError(f"cryoet: the runs' objects {sorted(used)} and object_files must equal the natives {sorted(natives)}")
    root = ctx.raw / str(a.get("root") or "_fetch/s3")
    on_disk = sorted(p.name for p in root.iterdir() if p.is_dir()) if root.is_dir() else []
    if on_disk != sorted(runs):
        raise AdapterError(f"cryoet: run folders on disk {on_disk} differ from the registered runs {sorted(runs)}")
    checked = {run: check_run(ctx, run, r) for run, r in sorted(runs.items())}
    fracs = [float(f) for f in a.get("slice_fracs") or [0.25, 0.5, 0.75]]
    slab, min_px = int(a.get("slab", 3)), int(a.get("min_px", 200))
    lo_pct, hi_pct = (float(x) for x in a.get("window") or (1, 99))
    out = ctx.raw / "_derived" / f"L{a.get('level', '1')}_s{slab}_w{lo_pct:g}-{hi_pct:g}"
    for run, (tomo, tmeta, masks) in checked.items():
        depth, h, w = tmeta["shape"]
        for z in sorted({min(depth - 1, int(f * depth)) for f in fracs}):
            zs = range(max(0, z - slab // 2), min(depth, z + slab // 2 + 1))
            mean = np.mean([read_plane(tomo, tmeta, k).astype(np.float32) for k in zs], axis=0)
            lo, hi = np.percentile(mean, [lo_pct, hi_pct])
            img = np.clip((mean - lo) / max(hi - lo, 1e-6) * 255.0, 0, 255).astype(np.uint8)
            ipath = out / run / f"z{z:04d}.png"
            save_once(img, ipath)
            for obj, (arr, meta) in sorted(masks.items()):
                m = read_plane(arr, meta, z) > 0
                if int(m.sum()) < min_px:
                    ctx.stats["skip:small_or_absent"] += 1
                    continue
                mpath = out / run / f"z{z:04d}_{a['object_files'][obj]}.png"
                save_once(m.astype(np.uint8), mpath)
                ctx.stats[f"class:{obj}"] += 1
                yield ctx.record(ipath, f"{run}/z{z:04d}#{a['object_files'][obj]}", split, labels=[obj], mask=str(mpath),
                                 mask_values={"1": obj}, mask_labels=[obj], size=[int(w), int(h)],
                                 group_override=f"run_{run}")
