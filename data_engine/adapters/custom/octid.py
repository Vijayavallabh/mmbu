"""OCTID adapter (registry entries octid_diagnosis and octid_layers, download_group octid).

Layout (data_engine.download of the six Borealis Dataverse zips of version 1.0, fetch_config octid.extract.into_stem;
every file checked against the Dataverse native JSON (name, size, md5) on 2026-11-30), below <raw>/:
  NORMAL/NORMAL<n>.jpeg (206)  MH/MH<n>.jpeg (102)  AMRD/AMRD<n>.jpeg (55)  CSR/CSR<n>.jpeg (102)  DR/DR<n>.jpeg (107)
  manual_segmentation/<name>.jpeg + <name>.jpeg_octSegmentation.mat (25 pairs; e.g. '06 OS - Copy.jpeg')
Every folder also holds Readme.txt, OCTID.pdf and the server's MANIFEST.TXT (EXTRA_FILES, never read). There is no
official split (one Dataverse dataset per class), so every record is official 'train'; holdout_frac 0 (registry).

Modes (adapter_args.mode):
- diagnosis: one ungrounded record per JPEG of the five class folders, label = the class (adapter_args.classes: native ->
  {folder, prefix, expected}). A folder may hold only '<prefix><n>.jpeg' for n = 1..expected plus EXTRA_FILES; any other
  name, a missing number or another count raises.
- layers: one grounded_mask record per delineated B-scan. Each MAT holds `imageLayer`, the struct array saved by the
  Caserel octSegmentationGUI (one struct per image of the grader's session); the struct whose imagePath ends in the JPEG's
  name is used (exactly one must match). Its retinalLayers are the seven boundaries adapter_args.boundaries (top to
  bottom: ilm, nflgcl, iplinl, inlopl, oplonl, isos, rpe), each a path (pathX = row, pathY = column, 1-based) in the GUI's
  display frame: image(yrange, xrange) resized by isResize(2) (bilinear) with one zero column padded on each side
  (octSegmentationGUI.updateDisplay). A display point (i, c) maps to the original 0-based pixel centre
      row = yrange(1) + (i - 0.5) / s - 1.5,   col = xrange(1) + (c - 1.5) / s - 1.5      (s = isResize(2))
  The record covers exactly the region the grader saw, image(yrange, xrange): the JPEG is cropped to it (PNG below
  <raw>/_derived/octid_layers_<settings tag>/), and each boundary gets one row per crop column (mean row of its path in
  each interior display column, linearly interpolated between display columns, edge values held at the ends). Where two
  boundaries cross (the foveal pit), the lower one is lifted to the upper one (running maximum, top to bottom), so a band
  there has zero thickness (stats reordered_columns:<boundary>). Band k of adapter_args.bands (value k + 1) covers the
  pixels whose centre lies on or below boundary k and above boundary k + 1; above the ILM and below the RPE boundary is
  0. A band with fewer than min_band_px pixels is left out of the record's labels. No boxes: the layers are bands across
  the whole scan.
Checks: every MAT has its JPEG and every JPEG its MAT, expected_images pairs, the seven boundary names, isResize, ranges
of consecutive integers inside the image, a display frame as wide as ceil(len(xrange) * s) + 2 and as tall as
ceil(len(yrange) * s); any difference raises.

Groups: the image (no patient id is released; split.notes).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
from pathlib import Path, PureWindowsPath
from typing import Iterator

import numpy as np
from PIL import Image

from data_engine.adapters.core import AdapterError, Context
from data_engine.guard import assert_not_quarantined

EXTRA_FILES = {"Readme.txt", "OCTID.pdf", "MANIFEST.TXT"}
MAT_SUFFIX = "_octSegmentation.mat"
MODES = ("diagnosis", "layers")


def _atomic_write(dst: Path, write) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.stem}.{os.getpid()}.tmp{dst.suffix}")
    write(tmp)
    os.replace(tmp, dst)


# ---- diagnosis -------------------------------------------------------------------------------------------------------
def scan_classes(raw: Path, classes: dict) -> list[tuple[str, Path, int]]:
    """[(native, path, n)] of the class JPEGs, after the folder checks in the module docstring."""
    out = []
    for native, spec in classes.items():
        folder = raw / str(spec["folder"])
        if not folder.is_dir():
            raise AdapterError(f"octid: {folder} is missing (download octid_diagnosis first)")
        pat = re.compile(rf"^{re.escape(str(spec['prefix']))}(?P<n>\d+)\.jpeg$")
        numbers = []
        for p in sorted(folder.iterdir()):
            if p.name in EXTRA_FILES:
                continue
            m = pat.match(p.name)
            if not m or not p.is_file():
                raise AdapterError(f"octid: unexpected entry {p.name!r} in {folder.name}/ (only "
                                   f"{spec['prefix']}<n>.jpeg and {sorted(EXTRA_FILES)})")
            numbers.append(int(m["n"]))
            out.append((native, p, int(m["n"])))
        expected = int(spec["expected"])
        if sorted(numbers) != list(range(1, expected + 1)):
            raise AdapterError(f"octid: {folder.name}/ holds {len(numbers)} images, expected "
                               f"{spec['prefix']}1..{expected}.jpeg once each")
    return out


# ---- layers ----------------------------------------------------------------------------------------------------------
def _consecutive(a, name: str, limit: int, where: str) -> np.ndarray:
    a = np.atleast_1d(np.asarray(a)).astype(int)
    if a.size == 0 or np.any(np.diff(a) != 1) or a[0] < 1 or a[-1] > limit:
        raise AdapterError(f"octid: {where}: params.{name} is not a run of consecutive 1-based indices inside the image")
    return a


def read_delineation(mat: Path, image_name: str, boundaries: list[str], size: tuple[int, int]) -> dict:
    """The grader's struct for image_name from one Caserel MAT: crop ranges, scale and the display-frame paths."""
    import scipy.io
    m = scipy.io.loadmat(mat, squeeze_me=True, struct_as_record=False)
    if "imageLayer" not in m:
        raise AdapterError(f"octid: {mat.name} has no imageLayer")
    structs = [s for s in np.atleast_1d(m["imageLayer"]) if PureWindowsPath(str(s.imagePath)).name == image_name]
    if len(structs) != 1:
        raise AdapterError(f"octid: {mat.name}: {len(structs)} imageLayer structs name {image_name!r} (need exactly 1)")
    s = structs[0]
    p = s.params
    resize = np.atleast_1d(p.isResize).astype(float)
    scale = float(resize[1]) if resize.size == 2 and resize[0] else 1.0
    w, h = size
    yr = _consecutive(p.yrange, "yrange", h, mat.name)
    xr = _consecutive(p.xrange, "xrange", w, mat.name)
    paths = {}
    for layer in np.atleast_1d(s.retinalLayers):
        paths[str(layer.name)] = (np.atleast_1d(layer.pathX).astype(float), np.atleast_1d(layer.pathY).astype(float))
    if sorted(paths) != sorted(boundaries):
        raise AdapterError(f"octid: {mat.name}: boundaries {sorted(paths)} differ from {sorted(boundaries)}")
    frame_w = int(max(py.max() for _, py in paths.values()))
    frame_h = int(max(px.max() for px, _ in paths.values()))
    if frame_w != math.ceil(len(xr) * scale) + 2 or frame_h > math.ceil(len(yr) * scale):
        raise AdapterError(f"octid: {mat.name}: display frame {frame_w} x {frame_h} does not fit xrange {len(xr)} / "
                           f"yrange {len(yr)} at scale {scale}")
    return {"scale": scale, "yrange": (int(yr[0]), len(yr)), "xrange": (int(xr[0]), len(xr)), "frame_w": frame_w,
            "paths": paths}


def boundary_rows(d: dict, boundaries: list[str], stats=None) -> np.ndarray:
    """[len(boundaries), crop width] boundary rows in crop coordinates (0-based pixel centres), crossings removed."""
    s, (y0, _), (x0, nx), fw = d["scale"], d["yrange"], d["xrange"], d["frame_w"]
    out = []
    for name in boundaries:
        px, py = d["paths"][name]
        interior = (py >= 2) & (py <= fw - 1)
        cols = np.unique(py[interior])
        if cols.size < 2:
            raise AdapterError(f"octid: boundary {name} has fewer than two interior display columns")
        mean_row = np.array([px[interior & (py == c)].mean() for c in cols])
        orig_col = x0 + (cols - 1.5) / s - 1.5                 # original 0-based column of each display column
        orig_row = y0 + (mean_row - 0.5) / s - 1.5              # original 0-based row
        crop_cols = np.arange(nx) + (x0 - 1)                    # original 0-based columns of the crop
        out.append(np.interp(crop_cols, orig_col, orig_row) - (y0 - 1))
        if stats is not None and cols.size < fw - 2:
            stats[f"missing_display_columns:{name}"] += int(fw - 2 - cols.size)
    b = np.vstack(out)
    lifted = np.maximum.accumulate(b, axis=0)
    if stats is not None:
        for k, name in enumerate(boundaries):
            n = int(np.sum(lifted[k] > b[k]))
            if n:
                stats[f"reordered_columns:{name}"] += n
    return lifted


def band_map(b: np.ndarray, height: int) -> np.ndarray:
    """uint8 label map: band k (value k + 1) = rows y with b[k] <= y < b[k + 1] in each column."""
    y = np.arange(height, dtype=float)[:, None]
    lm = np.zeros((height, b.shape[1]), np.uint8)
    for k in range(b.shape[0] - 1):
        lm[(y >= b[k][None, :]) & (y < b[k + 1][None, :])] = k + 1
    return lm


def _same_png(path: Path, arr: np.ndarray) -> bool:
    """Whether a derived PNG already holds exactly these pixels (derived files are rewritten only when they change)."""
    if not path.exists():
        return False
    with Image.open(path) as im:
        return np.array_equal(np.asarray(im), arr)


def _settings_tag(args: dict) -> str:
    key = {k: args.get(k) for k in ("boundaries", "bands", "min_band_px")}
    return hashlib.sha1(json.dumps(key, sort_keys=True).encode()).hexdigest()[:10]


def iter_layers(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    folder = ctx.raw / str(a.get("folder", "manual_segmentation"))
    boundaries = [str(x) for x in a["boundaries"]]
    bands = [str(x) for x in a["bands"]]
    if len(bands) != len(boundaries) - 1:
        raise AdapterError("octid: adapter_args.bands needs one band per pair of consecutive boundaries")
    min_px = int(a.get("min_band_px", 16))
    if not folder.is_dir():
        raise AdapterError(f"octid: {folder} is missing (download octid_layers first)")
    images = sorted(p.name for p in folder.iterdir() if p.suffix.lower() == ".jpeg")
    mats = sorted(p.name[: -len(MAT_SUFFIX)] for p in folder.iterdir() if p.name.endswith(MAT_SUFFIX))
    other = sorted(p.name for p in folder.iterdir() if p.suffix.lower() != ".jpeg" and not p.name.endswith(MAT_SUFFIX)
                   and p.name not in EXTRA_FILES)
    if other or images != mats:
        raise AdapterError(f"octid: {folder.name}/ needs one MAT per JPEG and nothing else (unexpected: {other}, "
                           f"unpaired: {sorted(set(images) ^ set(mats))})")
    if len(images) != int(a.get("expected_images", len(images))):
        raise AdapterError(f"octid: {len(images)} delineated images, expected {a.get('expected_images')}")
    split = "train"
    if not ctx.usable(split):
        return
    derived = ctx.raw / "_derived" / f"octid_layers_{_settings_tag(a)}"
    values = {str(k + 1): band for k, band in enumerate(bands)}
    for name in images:
        src = folder / name
        rel = src.relative_to(ctx.raw).as_posix()
        with Image.open(src) as im:
            im = im.convert("RGB")
            size = im.size
            d = read_delineation(folder / (name + MAT_SUFFIX), name, boundaries, size)
            (y0, ny), (x0, nx) = d["yrange"], d["xrange"]
            crop = im.crop((x0 - 1, y0 - 1, x0 - 1 + nx, y0 - 1 + ny))
        b = boundary_rows(d, boundaries, ctx.stats)
        lm = band_map(b, ny)
        stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", Path(name).stem)
        img_dst, mask_dst = derived / f"{stem}.png", derived / f"{stem}_mask.png"
        if not _same_png(img_dst, np.asarray(crop)):
            _atomic_write(img_dst, lambda p: crop.save(p, format="PNG"))
        if not _same_png(mask_dst, lm):
            _atomic_write(mask_dst, lambda p: Image.fromarray(lm).save(p, format="PNG"))
        present = sorted(band for v, band in values.items() if int((lm == int(v)).sum()) >= min_px)
        for band in bands:
            if band not in present:
                ctx.stats[f"small_band:{band}"] += 1
        if not present:
            ctx.stats["skip:no_band"] += 1
            continue
        for band in present:
            ctx.stats[f"class:{band}"] += 1
        yield ctx.record(img_dst, rel, split, labels=present, mask=str(mask_dst),
                         mask_values={v: band for v, band in values.items() if band in present}, mask_labels=present,
                         size=[nx, ny], image_id=Path(name).stem, crop_box=[x0 - 1, y0 - 1, nx, ny])


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    mode = a.get("mode")
    if mode not in MODES:
        raise AdapterError(f"octid: adapter_args.mode must be one of {MODES}, not {mode!r}")
    if mode == "layers":
        yield from iter_layers(ctx)
        return
    items = scan_classes(ctx.raw, a.get("classes") or {})
    split = "train"
    if not ctx.usable(split):
        return
    for native, path, _n in items:
        with Image.open(path) as im:
            size = list(im.size)
        ctx.stats[f"class:{native}"] += 1
        yield ctx.record(path, path.relative_to(ctx.raw).as_posix(), split, labels=[native], size=size,
                         image_id=path.stem)
