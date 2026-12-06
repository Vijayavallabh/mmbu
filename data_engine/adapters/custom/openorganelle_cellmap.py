"""OpenOrganelle / CellMap 2024 Segmentation Challenge training crops (Janelia COSEM / CellMap, CC BY 4.0); registry entries
openorganelle_cosem_human_cells and openorganelle_cosem_mouse_tissue, download_group openorganelle_cellmap.

Layout (central directory of csc-zipped-data/matched_res_no_pad.zip, read by HTTP range requests; only the members of
fetch_lists/openorganelle_cellmap_members.json are fetched, by range requests, and extracted into <raw>/):
  data_matched_res_no_pad/<ds>/<ds>.zarr/recon-1/em/fibsem-uint8/.zattrs                OME-NGFF multiscales (scale,
  data_matched_res_no_pad/<ds>/<ds>.zarr/recon-1/em/fibsem-uint8/<raw_scale>/.zarray     translation in nm), zarr v2
  data_matched_res_no_pad/<ds>/<ds>.zarr/recon-1/em/fibsem-uint8/<raw_scale>/<z>/<y>/<x> EM chunks over each crop only
  data_matched_res_no_pad/<ds>/<ds>.zarr/recon-1/labels/groundtruth/crop<n>/<class>/.zattrs
  data_matched_res_no_pad/<ds>/<ds>.zarr/recon-1/labels/groundtruth/crop<n>/<class>/<label_scale>/{.zarray,<z>/<y>/<x>}
Arrays are zarr v2, uint8, C order, zstd-compressed chunks ('compressor': {'id': 'zstd'}), '/' separated chunk keys; a
missing label chunk is the fill value (0, absent), while a missing EM chunk inside a slice raises (the release lacks the EM
chunks of crop 14's last plane, z-chunk 35 of jrc_hela-2, which the S3 array holds; the registered slices never reach it). Label encoding (each class .zattrs 'cellmap.annotation'): 0 absent, 255 unknown (not
annotated), 1-254 the class (instance ids). All crops of the release are official CellMap TRAINING crops (the challenge's
test crops are not in it); only the crops of adapter_args.crops are fetched.

Records (grounded_mask, one label each): for each registered crop and each slice z = int(fraction * depth) of
adapter_args.slice_fracs, the EM plane over the crop (label voxel (z, y, x) = EM voxel (z, y, x) + raw_start; the label and
EM scales must have equal voxel sizes and raw_start must equal (label translation - EM translation) / voxel size) is
written once as an 8-bit PNG; for each registered class of the crop whose label plane holds at least adapter_args.min_px
annotated pixels (1-254), the binary mask (1 = class) is written once and a record is yielded: labels [class], mask,
mask_values {"1": class}, mask_labels [class]. Unknown (255) pixels are never part of a mask. Group = dataset (one cell
or tissue volume), so all crops of a volume fall on one side of the holdout.
Checks before any record: the crop folders, dataset and classes on disk equal adapter_args.crops (a class array that is
listed but missing, or present but not listed, raises); every array is uint8, zstd, C order with the registered shape;
the geometry above.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image

from data_engine.adapters.core import AdapterError, Context

PREFIX = "data_matched_res_no_pad"
UNKNOWN = 255


def zarray(arr: Path) -> dict:
    p = arr / ".zarray"
    if not p.is_file():
        raise AdapterError(f"cellmap: {p} is missing")
    meta = json.loads(p.read_text())
    if meta.get("zarr_format") != 2 or meta.get("dtype") != "|u1" or meta.get("order") != "C" or meta.get("filters"):
        raise AdapterError(f"cellmap: {p}: expected zarr v2 uint8 C-order arrays without filters, got {meta}")
    if (meta.get("compressor") or {}).get("id") != "zstd" or meta.get("dimension_separator", ".") != "/":
        raise AdapterError(f"cellmap: {p}: expected zstd chunks with '/' keys, got {meta.get('compressor')}")
    return meta


def scale_of(group: Path, path: str) -> tuple[list[float], list[float]]:
    """(scale, translation) in nm of one multiscale level from an OME-NGFF .zattrs."""
    p = group / ".zattrs"
    if not p.is_file():
        raise AdapterError(f"cellmap: {p} is missing")
    for ds in json.loads(p.read_text())["multiscales"][0]["datasets"]:
        if ds["path"] == path:
            t = {c["type"]: c[list(set(c) - {"type"})[0]] for c in ds["coordinateTransformations"]}
            return [float(v) for v in t["scale"]], [float(v) for v in t.get("translation", [0, 0, 0])]
    raise AdapterError(f"cellmap: {p} has no level {path}")


def decode(data: bytes, nbytes: int) -> bytes:
    import pyarrow as pa
    return pa.Codec("zstd").decompress(data, decompressed_size=nbytes, asbytes=True)


def plane(arr: Path, meta: dict, z: int, y0: int, x0: int, h: int, w: int, require: bool = False) -> np.ndarray:
    """The uint8 plane z, rows y0:y0+h, columns x0:x0+w of a zarr v2 array (missing chunks = fill value; with require, a
    missing chunk raises: the EM is never blank inside a crop, so an absent chunk means an incomplete fetch)."""
    cz, cy, cx = meta["chunks"]
    out = np.full((h, w), meta.get("fill_value") or 0, np.uint8)
    n = cz * cy * cx
    for by in range(y0 // cy, (y0 + h - 1) // cy + 1):
        for bx in range(x0 // cx, (x0 + w - 1) // cx + 1):
            f = arr / str(z // cz) / str(by) / str(bx)
            if not f.is_file():
                if require:
                    raise AdapterError(f"cellmap: EM chunk {f} is missing (not in the release or not fetched)")
                continue
            chunk = np.frombuffer(decode(f.read_bytes(), n), np.uint8).reshape(cz, cy, cx)[z % cz]
            ys, xs = max(y0, by * cy), max(x0, bx * cx)
            ye, xe = min(y0 + h, (by + 1) * cy), min(x0 + w, (bx + 1) * cx)
            out[ys - y0:ye - y0, xs - x0:xe - x0] = chunk[ys - by * cy:ye - by * cy, xs - bx * cx:xe - bx * cx]
    return out


def save_once(arr: np.ndarray, path: Path) -> None:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp.png")
        Image.fromarray(arr).save(tmp)
        tmp.replace(path)


def check_crop(ctx: Context, crop: str, c: dict) -> tuple[Path, dict, Path]:
    """(EM array dir, EM .zarray, crop label dir) after the layout and geometry checks of one registered crop."""
    ds = str(c["dataset"])
    root = ctx.raw / PREFIX / ds / f"{ds}.zarr" / "recon-1"
    em_group = root / "em" / "fibsem-uint8"
    em = em_group / str(c["raw_scale"])
    em_meta = zarray(em)
    lab = root / "labels" / "groundtruth" / f"crop{crop}"
    if not lab.is_dir():
        raise AdapterError(f"cellmap: crop{crop} of {ds} is missing")
    on_disk = sorted(p.name for p in lab.iterdir() if p.is_dir())
    if on_disk != sorted(c["classes"]):
        raise AdapterError(f"cellmap: crop{crop} classes on disk {on_disk} differ from the registry {sorted(c['classes'])}")
    em_scale, em_t = scale_of(em_group, str(c["raw_scale"]))
    for cls in c["classes"]:
        meta = zarray(lab / cls / str(c["label_scale"]))
        if list(meta["shape"]) != list(c["shape"]):
            raise AdapterError(f"cellmap: crop{crop}/{cls} shape {meta['shape']} differs from the registry {c['shape']}")
        sc, t = scale_of(lab / cls, str(c["label_scale"]))
        if any(abs(a - b) > 1e-6 for a, b in zip(sc, em_scale)) or any(abs(a - b) > 1e-6 for a, b in zip(sc, c["voxel_nm"])):
            raise AdapterError(f"cellmap: crop{crop}/{cls} voxel {sc} differs from the EM level {em_scale} or the registry")
        start = [(a - b) / s for a, b, s in zip(t, em_t, sc)]
        if any(abs(v - round(v)) > 1e-3 for v in start) or [int(round(v)) for v in start] != list(c["raw_start"]):
            raise AdapterError(f"cellmap: crop{crop}/{cls} sits at EM voxel {start}, registered {c['raw_start']}")
    if any(a + b > s for a, b, s in zip(c["raw_start"], c["shape"], em_meta["shape"])):
        raise AdapterError(f"cellmap: crop{crop} extends beyond the EM array {em_meta['shape']}")
    return em, em_meta, lab


def iter_records(ctx: Context) -> Iterator[dict]:
    split = "train"                                   # official CellMap training crops only (registry split.official)
    if not ctx.usable(split):                         # before any file is read
        return
    a = ctx.args
    crops = {str(k): v for k, v in (a.get("crops") or {}).items()}
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    used = {cls for c in crops.values() for cls in c["classes"]}
    if not crops or used != natives:
        raise AdapterError(f"cellmap: the crops' classes {sorted(used)} must equal the registered natives {sorted(natives)}")
    fracs = [float(f) for f in a.get("slice_fracs") or [0.25, 0.5, 0.75]]
    min_px = int(a.get("min_px", 64))
    out = ctx.raw / "_derived" / "cellmap_slices"
    checked = {crop: check_crop(ctx, crop, c) for crop, c in sorted(crops.items(), key=lambda kv: int(kv[0]))}
    for crop, (em, em_meta, lab) in checked.items():
        c = crops[crop]
        depth, h, w = c["shape"]
        z0, y0, x0 = c["raw_start"]
        for z in sorted({min(depth - 1, int(f * depth)) for f in fracs}):
            img = plane(em, em_meta, z0 + z, y0, x0, h, w, require=True)
            ipath = out / f"crop{crop}" / f"z{z:04d}.png"
            save_once(img, ipath)
            for cls in c["classes"]:
                arr = lab / cls / str(c["label_scale"])
                lp = plane(arr, zarray(arr), z, 0, 0, h, w)
                mask = (lp > 0) & (lp != UNKNOWN)
                if int(mask.sum()) < min_px:
                    ctx.stats["skip:small_or_absent"] += 1
                    continue
                mpath = out / f"crop{crop}" / f"z{z:04d}_{cls}.png"
                save_once(mask.astype(np.uint8), mpath)
                ctx.stats[f"class:{cls}"] += 1
                yield ctx.record(ipath, f"crop{crop}/z{z:04d}#{cls}", split, labels=[cls], mask=str(mpath),
                                 mask_values={"1": cls}, mask_labels=[cls], size=[int(w), int(h)],
                                 group_override=f"volume_{c['dataset']}")
