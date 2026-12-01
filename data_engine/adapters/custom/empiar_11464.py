"""EMPIAR-11464 adapter (registry entry empiar_11464; CC0; SBF-SEM of Leishmania haptomonad-like cells on plastic).

Layout (2026-11-30): the deposited file is one MRC2014 stack, 36,114,826,624 bytes: little-endian, mode 1 (signed 16-bit),
9980 x 7180 px x 252 sections, no extended header, 5 nm pixels and 100 nm sections (cell 499000 x 359000 x 252000 A).
It is never downloaded whole: data_engine/fetch_lists/empiar_11464_slices.py reads the 1024-byte header into
<raw>/slices/header.bin and exactly the sections of adapter_args.slices (0-based z) into <raw>/slices/<volume_stem>_
z<zzz>.i16 (raw int16, ny rows of nx samples, as stored) by HTTP range requests. The sections show Leishmania mexicana
promastigotes grown on scratched plastic, sectioned across the plastic surface: a band of cell bodies, flagella and
fine processes through the middle of the field, empty resin above and below, and a smooth darker band of plastic or
mounting material near the top; backscattered-electron contrast is as deposited (membranes and heavy-metal-dense
organelles dark on light resin) and the resin is noisy at full resolution.

No official split and one volume: every view is official 'train', the group is the stack (adapter_args group_from) and
holdout_frac is 0 (split.use is [train]; one stack is one group). Labels: the entry's single specimen native.

Views (sections 1.2 um apart are subsampled; neighbouring sections 100 nm apart are near-duplicates):
- each section is linearly windowed from int16 to 8 bit at its own window_percentiles (on a 4x subsample);
- cell content map (adapter_args.content): the section is average-pooled `pool` x `pool` (40 nm px), normalised to its
  own 0.5 / 99.5 percentiles and cut into `block` x `block` blocks (640 nm); a block is a CELL block when its mean is
  below the median block mean by more than k_mad median absolute deviations (darker than the resin) AND its standard
  deviation is above the median block standard deviation by more than k_mad deviations (textured: membranes,
  organelles). Cell bodies are both; the empty resin is neither; the smooth plastic band is dark but not textured;
- `overview` views: the whole section of each listed z, downscaled to max_side; kept when at least min_cell_frac of
  its blocks are cell blocks;
- `tile` views {size, step, min_cell_frac, offset}: a size x size grid evenly spanning the section (1 + round((side -
  size) / step) positions per axis), position k (row-major) cut from section zs[(k + offset) % len(zs)], so no xy
  position repeats through z; a tile is kept when at least min_cell_frac of its area lies on cell blocks ('crops that
  contain cells'), else skipped and counted. Tiles wider than max_side are downscaled once (LANCZOS; = compact
  MAX_SIDE, as compact would).
Views are PNG (8-bit L), written once to <raw>/_derived/views_w<lo>-<hi>/<stem>_z<zzz>_<tag>.png; the content map is
recomputed from the section on every run (it decides which views exist), so a rerun yields the same records.
"""
from __future__ import annotations

import os
import struct
from collections import defaultdict
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image

from data_engine.adapters.core import AdapterError, Context

HEADER_BYTES = 1024
MRC_MODE_INT16 = 1
SLICE_DIR = "slices"
HEADER_FILE = "header.bin"
MAX_SIDE = 1280                              # = data_engine.compact.MAX_SIDE


def parse_header(hdr: bytes) -> dict:
    """The MRC2014 main header fields this adapter uses (little-endian files only)."""
    if len(hdr) < HEADER_BYTES:
        raise ValueError(f"MRC header has {len(hdr)} bytes, expected {HEADER_BYTES}")
    if hdr[208:212] != b"MAP ":
        raise ValueError("not an MRC2014 file (no 'MAP ' tag at byte 208)")
    if hdr[212:214] not in (b"\x44\x44", b"\x44\x41"):
        raise ValueError(f"machine stamp {hdr[212:216].hex()}: only little-endian MRC files are read")
    nx, ny, nz, mode = struct.unpack("<4i", hdr[0:16])
    nlabl = struct.unpack("<i", hdr[220:224])[0]
    return {"nx": nx, "ny": ny, "nz": nz, "mode": mode, "nsymbt": struct.unpack("<i", hdr[92:96])[0],
            "cella_A": list(struct.unpack("<3f", hdr[40:52])), "mxyz": list(struct.unpack("<3i", hdr[28:40])),
            "dmin_dmax_dmean": list(struct.unpack("<3f", hdr[76:88])),
            "labels": [hdr[224 + 80 * i:304 + 80 * i].decode("latin-1").rstrip("\x00 ")
                       for i in range(max(0, min(nlabl, 10)))]}


def check_header(h: dict, args: dict, size: int | None = None) -> None:
    """The header agrees with adapter_args (volume_shape [nx, ny, nz], mode) and, when given, with the file size."""
    nx, ny, nz = (int(v) for v in args["volume_shape"])
    want = {"nx": nx, "ny": ny, "nz": nz, "mode": int(args.get("mode", MRC_MODE_INT16)), "nsymbt": 0}
    got = {k: h[k] for k in want}
    if got != want:
        raise ValueError(f"MRC header {got} != registry {want}")
    if want["mode"] != MRC_MODE_INT16:
        raise ValueError(f"MRC mode {want['mode']}: only mode 1 (int16) is read")
    if size is not None and size != HEADER_BYTES + nx * ny * nz * 2:
        raise ValueError(f"file size {size} != 1024 + {nx} x {ny} x {nz} x 2")


def selected_slices(args: dict, nz: int) -> list[int]:
    """0-based sections of adapter_args.slices ({start, step} or {z: [...]}), each inside 0..nz-1."""
    s = args["slices"]
    zs = sorted({int(z) for z in s["z"]}) if "z" in s else list(range(int(s["start"]), nz, int(s["step"])))
    if not zs or zs[0] < 0 or zs[-1] >= nz:
        raise ValueError(f"slices {s} outside 0..{nz - 1}")
    return zs


def volume_stem(args: dict) -> str:
    stem = str(args["volume_stem"])
    if not stem or "/" in stem or stem.startswith("."):
        raise ValueError(f"volume_stem {stem!r}")
    return stem


def slice_name(stem: str, z: int) -> str:
    return f"{stem}_z{z:03d}.i16"


def read_slice(path: Path, nx: int, ny: int) -> np.ndarray:
    """One stored section as int16 (ny, nx); its size must be exactly nx * ny * 2 bytes."""
    if path.stat().st_size != nx * ny * 2:
        raise AdapterError(f"{path.name}: {path.stat().st_size} bytes, expected {nx * ny * 2}")
    return np.fromfile(path, dtype="<i2").reshape(ny, nx)


def positions(side: int, size: int, step: int) -> list[int]:
    """Evenly spaced crop offsets covering [0, side): 1 + round((side - size) / step) of them (centred when one)."""
    if size >= side:
        return [0]
    n = 1 + round((side - size) / step)
    if n == 1:
        return [(side - size) // 2]
    return [round(i * (side - size) / (n - 1)) for i in range(n)]


def window_params(a: np.ndarray, lo_pct: float, hi_pct: float) -> tuple[float, float]:
    lo, hi = np.percentile(a[::4, ::4], [lo_pct, hi_pct])
    return float(lo), float(hi if hi > lo else lo + 1.0)


def to_u8(a: np.ndarray, lo: float, hi: float) -> np.ndarray:
    return (np.clip((a.astype(np.float32) - lo) / (hi - lo), 0, 1) * 255).round().astype(np.uint8)


def cell_blocks(a: np.ndarray, pool: int = 8, block: int = 16, k_mad: float = 6.0) -> np.ndarray:
    """bool [H, W]: CELL blocks of the section (module docstring), block (i, j) covering full-resolution pixels
    [i * pool * block, (i + 1) * pool * block) x [j * pool * block, ...)."""
    h, w = (a.shape[0] // pool) * pool, (a.shape[1] // pool) * pool
    p = a[:h, :w].astype(np.float32).reshape(h // pool, pool, w // pool, pool).mean(axis=(1, 3))
    lo, hi = np.percentile(p, [0.5, 99.5])
    p = np.clip((p - lo) / max(hi - lo, 1e-6), 0, 1)
    H, W = p.shape[0] // block, p.shape[1] // block
    b = p[:H * block, :W * block].reshape(H, block, W, block)
    m, s = b.mean(axis=(1, 3)), b.std(axis=(1, 3))
    mmed, smed = np.median(m), np.median(s)
    mmad, smad = np.median(np.abs(m - mmed)), np.median(np.abs(s - smed))
    return (m < mmed - k_mad * mmad) & (s > smed + k_mad * smad)


def cell_fraction(cells: np.ndarray, box: tuple[int, int, int, int] | None, unit: int) -> float:
    """Share of a box (x, y, w, h in full-resolution pixels; None = the whole map) lying on cell blocks of side `unit`
    px (pixels beyond the last whole block count as not cell)."""
    if box is None:
        return float(cells.mean()) if cells.size else 0.0
    x, y, w, h = box
    xs, ys = np.arange(cells.shape[1]) * unit, np.arange(cells.shape[0]) * unit
    ox = np.clip(np.minimum(xs + unit, x + w) - np.maximum(xs, x), 0, None)      # overlap of each block column
    oy = np.clip(np.minimum(ys + unit, y + h) - np.maximum(ys, y), 0, None)      # and row with the box
    return float((oy[:, None] * ox[None, :] * cells).sum() / (w * h))


def plan_views(args: dict, zs: list[int], nx: int, ny: int) -> dict[int, list[tuple]]:
    """{z: [(tag, box (x, y, w, h) or None for the whole section, min_cell_frac)]} (module docstring)."""
    plan: dict[int, list] = defaultdict(list)
    for spec in args["views"]:
        kind = spec["kind"]
        if kind == "overview":
            for z in spec["slices"]:
                if int(z) not in zs:
                    raise AdapterError(f"overview section {z} is not in adapter_args.slices")
                plan[int(z)].append(("overview", None, float(spec["min_cell_frac"])))
        elif kind == "tile":
            size, step, off = int(spec["size"]), int(spec["step"]), int(spec.get("offset", 0))
            k = 0
            for y in positions(ny, size, step):
                for x in positions(nx, size, step):
                    plan[zs[(k + off) % len(zs)]].append((f"t{size}_x{x:04d}_y{y:04d}", (x, y, size, size),
                                                          float(spec["min_cell_frac"])))
                    k += 1
        else:
            raise AdapterError(f"unknown view kind {kind!r}")
    return plan


def save(img: Image.Image, path: Path) -> None:
    tmp = path.with_name(f".{path.stem}.{os.getpid()}.tmp.png")
    img.save(tmp)
    tmp.replace(path)


def single_label(ctx: Context) -> str:
    natives = [lab["native"] for lab in ctx.entry["labels"]]
    if len(natives) != 1:
        raise AdapterError(f"{ctx.entry['id']}: expected one specimen label, got {natives}")
    return natives[0]


def iter_records(ctx: Context) -> Iterator[dict]:
    from data_engine.guard import assert_not_quarantined
    assert_not_quarantined(ctx.raw)
    a = ctx.args
    label = single_label(ctx)
    h = parse_header((ctx.raw / SLICE_DIR / HEADER_FILE).read_bytes())
    check_header(h, a)
    nx, ny = h["nx"], h["ny"]
    stem, zs = volume_stem(a), selected_slices(a, h["nz"])
    lo_pct, hi_pct = (float(v) for v in a.get("window_percentiles", [0.5, 99.5]))
    c = a.get("content") or {}
    pool, block, k_mad = int(c.get("pool", 8)), int(c.get("block", 16)), float(c.get("k_mad", 6.0))
    max_side = int(a.get("max_side", MAX_SIDE))
    out = ctx.raw / "_derived" / f"views_w{lo_pct:g}-{hi_pct:g}"
    out.mkdir(parents=True, exist_ok=True)
    plan = plan_views(a, zs, nx, ny)
    for z in sorted(plan):
        f = ctx.raw / SLICE_DIR / slice_name(stem, z)
        rel_file = f.relative_to(ctx.raw).as_posix()
        split = ctx.official_split(rel_file)
        if not ctx.usable(split):                               # no official split: always 'train'
            continue
        if not f.is_file():
            ctx.stats["skip:section_missing"] += 1
            continue
        arr = read_slice(f, nx, ny)
        cells = cell_blocks(arr, pool, block, k_mad)
        lo, hi = window_params(arr, lo_pct, hi_pct)
        ctx.stats["sections"] += 1
        for tag, box, min_frac in plan[z]:
            kind = tag.split("_")[0]
            if cell_fraction(cells, box, pool * block) < min_frac:
                ctx.stats[f"skip:few_cells:{kind}"] += 1
                continue
            path = out / f"{stem}_z{z:03d}_{tag}.png"
            x, y, w, hgt = box if box is not None else (0, 0, nx, ny)
            s = min(1.0, max_side / max(w, hgt))
            size = [max(1, round(w * s)), max(1, round(hgt * s))] if s < 1.0 else [w, hgt]
            if not path.exists():
                img = Image.fromarray(np.ascontiguousarray(to_u8(arr[y:y + hgt, x:x + w], lo, hi)))
                if s < 1.0:
                    img = img.resize(tuple(size), Image.LANCZOS)
                save(img, path)
            ctx.stats[f"view:{kind}"] += 1
            yield ctx.record(path, f"{rel_file}#{tag}", split, labels=[label], size=size)
