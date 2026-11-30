"""HCAT hair-cell adapter (registry hcat_hair_cells, download_group hcat).

Layout (verified 2026-11-30 on the extracted release; member review in fetch_config hcat.extract) under
<raw>/to_zip/hcat-data/<microscopy>/<laboratory>[/<subfolder>]/: per image <stem>.tif (or <stem>.png: Liberman Primate and
Rat), <stem>.xml (labelImg boxes, names 'OHC' / 'IHC' only) and <stem>.txt ('Key: value' lines: pixel size, 'Channel k:
<name>' in plane order, species, counts, ...). 645 annotation files, 636 with an image; the 9 without one (Landegger 004;
Stepanyan 014, 016, 022, 025, 026, 037, 038, 039) are skipped (skip:no_image). Any other file in the tree raises.

Images (decoded here, never by the renderer): the TIFFs come from many laboratories and tools, so they are read from
their own tags (data_engine.fetchers.tiff_ifds): uncompressed pages directly with numpy in the file's byte order (8- or
16-bit, 1 / 3 / 4 samples, chunky or planar), LZW and deflate pages through PIL (all are 8-bit RGB). Each page or sample is
one fluorescence channel. One TIFF is malformed (Stepanyan 031: its 1216 x 1920 x 2 array was saved as 1216 pages of 2 x
1920 px) and is skipped (skip:malformed_tiff); so is any file with a page narrower than 16 px.
Rendering (one 8-bit RGB composite per image, as ImageJ composite mode shows a multichannel image): every channel is
windowed to 8 bit and mapped through a colour table, and the coloured channels are added (clipped at 255).
  window: the ImageJ display range stored in the file (IJMetadata 'rang') when it is not the dtype's default full range;
          else 8-bit channels as stored and 16-bit channels from the 0.5th to the 99.9th percentile of the image. Such a
          channel is empty and stays black (stats channel_empty) when its percentiles lie less than 64 counts apart or
          its 99.9th percentile is under 5% of the image's brightest: the unused third sample of the 16-bit RGB files
          (Cunningham sample 0, median span 22 counts; Liberman Human sample 2, all zero), which a stretch would turn into
          coloured noise.
  colours, first that applies: the ImageJ LUTs stored in the file (IJMetadata 'luts', one per channel); red, green and
          blue for a 3-sample RGB image or an RGB PNG; the colour words of the txt channel names ('Phalloidin (Red)',
          'anti-MYO7A (Pink)', ...) when every channel has one; else ImageJ's default channel colours (red, green, blue,
          grey, cyan, magenta, yellow; grey for a single channel). Stats count the source per image. Palette pages (Manor
          spinning disk, Shrestha,
          Velez, some Richardson-Kros) hold intensities; their TIFF colour maps are not channel colours (ImageJ writes the
          current channel's LUT on every page: both Velez pages carry red, both Shrestha pages green while its IJMetadata
          LUTs are green and magenta), so they are never used.
Records: an image is one record (relpath '<image>#full') when it is stored at full resolution (longest side <=
adapter_args.max_stored_side, compact's 1280) or its median box side stays >= min_stored_box px at the stored size.
Larger images (whole cochleae: hair cells of about 25 px in 6,000-9,000 px projections; Stepanyan's 1920 x 1216 fields
with cells under 30 px) are cut into square windows of crop_cells x the median box side, each
centred on a box (the descriptor's Usage Notes: 'we recommend sampling equal sized regions of each image'; 'we recommend
centering the sampled region by an existing cell annotation'): boxes are visited in a hash order of the image path, a box
whose centre lies in no earlier window starts a new window (clamped inside the image), up to max_crops_per_image windows
('<image>#c<k>'). A box enters a record when at least min_box_inside of its area lies in the window, clipped to it;
boxes with w or h <= 0 are dropped (skip:box_degenerate), an exact repeat of a box (same name and corners) is dropped
once (box_duplicate). Every record keeps all its hair cells boxed (detection_ok); labels [] (the label space is the box
class). The composite is written by atomic rename to <raw>/_derived/hcat/<image path without suffix>__<full|c<k>>.png.
Splits: none (the record defines none): every image is official train. Group: the image (all windows of one projection
together). The file names do not identify the cochlea or animal (images of one laboratory can be turns of one cochlea),
so registry adapter_args.holdout_frac is 0 (holdout policy for overlap-prone sets): no holdout, nothing to hunt.
"""
from __future__ import annotations

import hashlib
import re
import struct
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.custom.organ_slices import _write_png, run_jobs
from data_engine.fetchers import tiff_bytes, tiff_ifds, tiff_ints
from data_engine.guard import assert_not_quarantined

ROOT = "to_zip/hcat-data"
NATIVES = ("OHC", "IHC")
CHANNEL = re.compile(r"^C(?:hannel|halnel)\s*(\d+)\s*:\s*(.*?)\s*$", re.I)     # 'Chalnel 1:' occurs (Cunningham)
COLOUR_WORDS = {"red": (1, 0, 0), "green": (0, 1, 0), "blue": (0, 0, 1), "pink": (1, 0, 1), "magenta": (1, 0, 1),
                "cyan": (0, 1, 1), "yellow": (1, 1, 0), "grey": (1, 1, 1), "gray": (1, 1, 1), "white": (1, 1, 1)}
IJ_DEFAULT = ((1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 1), (0, 1, 1), (1, 0, 1), (1, 1, 0))
IJ_MAGIC, IJ_RANGES, IJ_LUTS = 0x494A494A, 0x72616E67, 0x6C757473
EMPTY_SPAN = 64                          # 16-bit counts: a narrower 0.5-99.9 percentile span is an empty channel ...
EMPTY_REL = 0.05                         # ... and so is one whose 99.9th percentile is under 5% of the image's brightest


class Malformed(Exception):
    """A file this adapter skips (counted), not a layout error."""


def ramp(rgb) -> np.ndarray:
    """(256, 3) uint8 colour table of one colour."""
    return (np.arange(256, dtype=np.uint16)[:, None] * np.array(rgb, np.uint16)[None, :]).astype(np.uint8)


def parse_xml(path: Path) -> list[tuple[str, list[float]]]:
    out = []
    for o in ET.parse(path).getroot().iter("object"):
        name, bb = (o.findtext("name") or "").strip(), o.find("bndbox")
        if name not in NATIVES or bb is None:
            raise AdapterError(f"hcat: {path.name}: object {name!r} (names must be {NATIVES} with a bndbox)")
        out.append((name, [float(bb.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax")]))
    return out


def parse_txt(path: Path) -> tuple[dict, list[str]]:
    """('Key: value' dict, channel names in channel-number order)."""
    meta, chans = {}, {}
    for line in path.read_text(errors="replace").splitlines():
        m = CHANNEL.match(line.strip())
        if m:
            chans[int(m.group(1))] = m.group(2)
        elif ":" in line:
            k, v = line.split(":", 1)
            meta.setdefault(k.strip(), v.strip())
    return meta, [chans[k] for k in sorted(chans)]


def ij_metadata(f, bo: str, ifd: dict) -> dict:
    """ImageJ IJMetadata of page 0: {'ranges': [(lo, hi)], 'luts': [(256, 3) uint8]} (keys only when stored)."""
    if 50838 not in ifd or 50839 not in ifd:
        return {}
    counts = tiff_ints(f, bo, ifd[50838])
    data = tiff_bytes(f, ifd[50839])
    if len(data) < 4 or struct.unpack(bo + "I", data[:4])[0] != IJ_MAGIC:
        return {}
    ntypes = (counts[0] - 4) // 8
    types = [struct.unpack(bo + "II", data[4 + 8 * i:12 + 8 * i]) for i in range(ntypes)]
    out, pos, k = {}, counts[0], 1
    for typ, n in types:
        for _ in range(n):
            if k >= len(counts):
                return out
            block, pos, k = data[pos:pos + counts[k]], pos + counts[k], k + 1
            if typ == IJ_RANGES:
                vals = struct.unpack(f"{bo}{len(block) // 8}d", block)
                out["ranges"] = list(zip(vals[0::2], vals[1::2]))
            elif typ == IJ_LUTS and len(block) == 768:
                out.setdefault("luts", []).append(np.frombuffer(block, np.uint8).reshape(3, 256).T.copy())
    return out


def read_image(path: Path) -> dict:
    """{'planes': [(H, W) uint8 | uint16], 'kind': 'rgb' | 'stack' | 'samples',
    'ij': ImageJ metadata}; Malformed for a file to skip, AdapterError for anything unexpected."""
    if path.suffix == ".png":
        with Image.open(path) as im:
            if im.mode != "RGB":
                raise AdapterError(f"hcat: {path.name}: PNG mode {im.mode}")
            a = np.asarray(im)
        return {"planes": [np.ascontiguousarray(a[..., c]) for c in range(3)], "kind": "rgb", "ij": {}}
    with open(path, "rb") as f:
        bo, ifds = tiff_ifds(f)

        def ints(d, tag, default=None):
            return tiff_ints(f, bo, d[tag]) if tag in d else default
        pages = [(i, d) for i, d in enumerate(ifds) if not (ints(d, 254, [0])[0] & 1)]   # reduced-resolution copies dropped
        if len(ifds) >= 1024 or not pages:
            raise Malformed(f"{len(ifds)} pages")
        planes, kind = [], "stack"
        for i, d in pages:                                                   # i: the IFD index (PIL frame number)
            w, h = ints(d, 256)[0], ints(d, 257)[0]
            if min(w, h) < 16:
                raise Malformed(f"page {i} is {w} x {h} px")
            bits, spp = ints(d, 258, [1]), ints(d, 277, [1])[0]
            comp, photo, planar = ints(d, 259, [1])[0], ints(d, 262, [1])[0], ints(d, 284, [1])[0]
            fmt = ints(d, 339, [1])[0]
            if len(set(bits)) != 1 or bits[0] not in (8, 16) or fmt != 1 or 322 in d or photo not in (1, 2, 3):
                raise AdapterError(f"hcat: {path.name} page {i}: bits {bits}, sample format {fmt}, tiled {322 in d}, "
                                   f"photometric {photo} (1 grey, 2 RGB or 3 palette intensities expected)")
            if comp == 1:
                dt = np.dtype(bo + ("u1" if bits[0] == 8 else "u2"))
                buf = b"".join(_read(f, o, c) for o, c in zip(ints(d, 273), ints(d, 279)))
                need = w * h * spp * dt.itemsize
                if len(buf) < need:
                    raise AdapterError(f"hcat: {path.name} page {i}: {len(buf)} strip bytes, {need} needed")
                a = np.frombuffer(buf[:need], dt).astype(dt.newbyteorder("="))
                a = a.reshape(h, w) if spp == 1 else (a.reshape(h, w, spp) if planar == 1 else
                                                      a.reshape(spp, h, w).transpose(1, 2, 0))
            elif comp in (5, 8) and bits[0] == 8:
                with Image.open(path) as im:
                    im.seek(i)
                    im.load()
                    if im.size != (w, h) or im.mode not in ("L", "P", "RGB"):
                        raise AdapterError(f"hcat: {path.name} page {i}: PIL {im.mode} {im.size}")
                    a = np.asarray(im)
            else:
                raise AdapterError(f"hcat: {path.name} page {i}: compression {comp} with {bits[0]}-bit samples")
            if a.ndim == 3:
                if len(pages) > 1:
                    raise AdapterError(f"hcat: {path.name}: {len(pages)} pages of {a.shape[2]} samples")
                kind = "rgb" if (a.shape[2] == 3 and photo == 2) else "samples"
                planes += [np.ascontiguousarray(a[..., c]) for c in range(a.shape[2])]
            else:
                planes.append(np.ascontiguousarray(a))
        if len({p.shape for p in planes}) != 1:
            raise AdapterError(f"hcat: {path.name}: planes of different sizes {sorted({p.shape for p in planes})}")
        ij = ij_metadata(f, bo, ifds[0])
    return {"planes": planes, "kind": kind, "ij": ij}


def _read(f, offset: int, count: int) -> bytes:
    f.seek(offset)
    return f.read(count)


def colour_tables(img: dict, names: list[str]) -> tuple[list[np.ndarray], str]:
    n = len(img["planes"])
    luts = img["ij"].get("luts")
    if luts and len(luts) == n:
        return luts, "imagej_luts"
    if img["kind"] == "rgb" and n == 3:
        return [ramp(c) for c in IJ_DEFAULT[:3]], "rgb"
    words = [next((COLOUR_WORDS[w] for w in re.findall(r"[a-z]+", nm.lower()) if w in COLOUR_WORDS), None) for nm in names]
    if len(words) == n and all(words):
        return [ramp(c) for c in words], "txt_colours"
    if n > len(IJ_DEFAULT):
        raise AdapterError(f"hcat: {n} channels and no colour table")
    if n == 1:                                       # ImageJ shows a single channel in grey
        return [ramp((1, 1, 1))], "imagej_default"
    return [ramp(c) for c in IJ_DEFAULT[:n]], "imagej_default"


def windows(img: dict, stats: Counter) -> list[tuple[float, float] | None]:
    """Per channel (lo, hi) for the 8-bit window, or None for an empty channel."""
    ranges = img["ij"].get("ranges") or []
    out = []
    for c, p in enumerate(img["planes"]):
        full = 255.0 if p.dtype == np.uint8 else 65535.0
        if len(ranges) == len(img["planes"]):
            lo, hi = ranges[c]
            if hi > lo and not (lo == 0 and hi == full):
                out.append((float(lo), float(hi)))
                stats["window:imagej_range"] += 1
                continue
        if p.dtype == np.uint8:
            out.append((0.0, 255.0))
            stats["window:as_stored"] += 1
            continue
        step = max(1, int(np.sqrt(p.size / 4e6)))
        lo, hi = np.percentile(p[::step, ::step], [0.5, 99.9])
        out.append(("pct", float(lo), float(hi)))
    top = max((w[2] for w in out if w and w[0] == "pct"), default=0.0)
    for c, w in enumerate(out):
        if not (w and w[0] == "pct"):
            continue
        if w[2] - w[1] < EMPTY_SPAN or w[2] < EMPTY_REL * top:
            out[c] = None
            stats["channel_empty"] += 1
        else:
            out[c] = (w[1], w[2])
            stats["window:percentile"] += 1
    return out


def composite(img: dict, luts: list[np.ndarray], wins: list, box: tuple[int, int, int, int]) -> np.ndarray:
    """8-bit RGB composite of the window box = (x0, y0, w, h)."""
    x0, y0, w, h = box
    acc = np.zeros((h, w, 3), np.uint16)
    for p, lut, win in zip(img["planes"], luts, wins):
        if win is None:
            continue
        lo, hi = win
        v = p[y0:y0 + h, x0:x0 + w].astype(np.float32)
        v = np.clip((v - lo) * (255.0 / (hi - lo)), 0, 255).round().astype(np.uint8)
        acc += lut[v]
    return np.minimum(acc, 255).astype(np.uint8)


def clean_boxes(objs: list[tuple[str, list[float]]], stats: Counter) -> list[tuple[str, list[float]]]:
    seen, out = set(), []
    for name, (x0, y0, x1, y1) in objs:
        if x1 <= x0 or y1 <= y0:
            stats["skip:box_degenerate"] += 1
            continue
        key = (name, x0, y0, x1, y1)
        if key in seen:
            stats["box_duplicate"] += 1
            continue
        seen.add(key)
        out.append((name, [x0, y0, x1, y1]))
    return out


def plan(objs: list, W: int, H: int, p: dict, key: str) -> list[tuple[int, int, int, int]]:
    """Record windows (x0, y0, w, h): the whole image, or box-centred square crops (module docstring)."""
    sides = np.array([np.sqrt((b[2] - b[0]) * (b[3] - b[1])) for _, b in objs])
    m = float(np.median(sides))
    if max(W, H) <= p["max_stored_side"] or m * p["max_stored_side"] / max(W, H) >= p["min_stored_box"]:
        return [(0, 0, W, H)]                       # stored at full resolution, or its cells stay large enough
    s = max(int(round(p["crop_cells"] * m)), p["min_crop_px"])
    cw, ch = min(s, W), min(s, H)
    order = sorted(range(len(objs)), key=lambda i: hashlib.sha1(f"{key}#{i}".encode()).hexdigest())
    out = []
    for i in order:
        b = objs[i][1]
        cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        if any(x <= cx < x + w and y <= cy < y + h for x, y, w, h in out):
            continue
        x0 = int(min(max(round(cx - cw / 2), 0), W - cw))
        y0 = int(min(max(round(cy - ch / 2), 0), H - ch))
        out.append((x0, y0, cw, ch))
        if len(out) >= p["max_crops"]:
            break
    return out


def boxes_in(objs: list, win: tuple[int, int, int, int], min_inside: float) -> tuple[list[list[float]], list[str]]:
    """[x, y, w, h] boxes (window frame) of the boxes with >= min_inside of their area in the window, clipped."""
    x0, y0, w, h = win
    boxes, labels = [], []
    for name, (a0, b0, a1, b1) in objs:
        ix0, iy0, ix1, iy1 = max(a0, x0), max(b0, y0), min(a1, x0 + w), min(b1, y0 + h)
        if ix1 <= ix0 or iy1 <= iy0 or (ix1 - ix0) * (iy1 - iy0) < min_inside * (a1 - a0) * (b1 - b0):
            continue
        boxes.append([ix0 - x0, iy0 - y0, ix1 - ix0, iy1 - iy0])
        labels.append(name)
    return boxes, labels


def process(job: dict) -> tuple[list[dict], dict]:
    """Worker: one image -> ([record fields], stats)."""
    p, stats = job["params"], Counter()
    objs = clean_boxes(parse_xml(Path(job["xml"])), stats)
    meta, names = parse_txt(Path(job["txt"]))
    for nat, key in (("OHC", "Number of OHC"), ("IHC", "Number of IHC")):
        if key in meta and str(sum(1 for n, _ in objs if n == nat)) != meta[key].strip():
            stats[f"txt_count_differs:{nat}"] += 1
    if not objs:
        stats["skip:no_boxes"] += 1
        return [], dict(stats)
    try:
        img = read_image(Path(job["image"]))
    except Malformed as e:
        stats["skip:malformed_tiff"] += 1
        stats["skip:malformed_tiff_boxes"] += len(objs)
        return [{"malformed": str(e)}], dict(stats)
    H, W = img["planes"][0].shape
    luts, src = colour_tables(img, names)
    stats[f"colours:{src}"] += 1
    wins = windows(img, stats)
    out = []
    plans = plan(objs, W, H, p, job["rel"])
    whole = plans == [(0, 0, W, H)]
    stats["images:" + ("whole" if whole else "cropped")] += 1
    for k, win in enumerate(plans):
        boxes, labels = boxes_in(objs, win, p["min_box_inside"])
        if not boxes:
            stats["skip:window_without_box"] += 1
            continue
        tag = "full" if win == (0, 0, W, H) else f"c{k}"
        dst = Path(job["out_dir"]) / f"{Path(job['rel']).with_suffix('').as_posix()}__{tag}.png"
        _write_png(composite(img, luts, wins, win), dst)
        out.append({"image": str(dst), "tag": tag, "boxes": boxes, "box_labels": labels, "size": [win[2], win[3]],
                    "crop": list(win), "source_size": [W, H], "lab": job["lab"], "colours": src})
        stats["boxes"] += len(boxes)
    if whole:                                       # boxes mostly outside the image (none expected)
        stats["skip:box_outside_image"] += len(objs) - sum(len(r["boxes"]) for r in out)
    else:
        stats["boxes_not_in_any_window"] += sum(1 for _, b in objs if not any(
            x <= (b[0] + b[2]) / 2 < x + w and y <= (b[1] + b[3]) / 2 < y + h for x, y, w, h in plans))
    return out, dict(stats)


def scan(raw: Path) -> list[dict]:
    """One item per annotation file (xml + txt, image or None), in path order; anything unexpected raises."""
    root = raw / ROOT
    if not root.is_dir():
        raise AdapterError(f"hcat: {root} missing")
    by_stem: dict[Path, dict] = {}
    for f in sorted(p for p in root.rglob("*") if p.is_file()):
        if f.suffix not in (".tif", ".png", ".xml", ".txt"):
            raise AdapterError(f"hcat: unexpected file {f.relative_to(raw)}")
        by_stem.setdefault(f.with_suffix(""), {})[f.suffix] = f
    items = []
    for stem, fs in sorted(by_stem.items()):
        rel = stem.relative_to(root)
        if len(rel.parts) < 3 or rel.parts[0] not in ("Confocal", "Epifluorescence"):
            raise AdapterError(f"hcat: unexpected place {rel}")
        if ".xml" not in fs or ".txt" not in fs or (".tif" in fs and ".png" in fs):
            raise AdapterError(f"hcat: {rel}: files {sorted(fs)} (expected xml + txt + one image)")
        img = fs.get(".tif") or fs.get(".png")
        items.append({"xml": fs[".xml"], "txt": fs[".txt"], "image": img,
                      "rel": (img or fs[".xml"]).relative_to(raw).as_posix(), "lab": "/".join(rel.parts[:-1])})
    return items


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    if {lab["native"] for lab in ctx.entry["labels"]} != set(NATIVES):
        raise AdapterError(f"hcat: the registry natives must be {NATIVES}")
    params = {"min_stored_box": float(a.get("min_stored_box", 20)), "max_stored_side": int(a.get("max_stored_side", 1280)),
              "crop_cells": float(a.get("crop_cells", 20)), "min_crop_px": int(a.get("min_crop_px", 256)),
              "max_crops": int(a.get("max_crops_per_image", 12)), "min_box_inside": float(a.get("min_box_inside", 0.5))}
    jobs = []
    for it in scan(ctx.raw):
        if it["image"] is None:
            ctx.stats["skip:no_image"] += 1
            continue
        split = ctx.official_split(it["rel"])            # no official split: split_default train
        if not ctx.usable(split):
            continue
        jobs.append({"xml": str(it["xml"]), "txt": str(it["txt"]), "image": str(it["image"]), "rel": it["rel"],
                     "lab": it["lab"], "split": split, "params": params, "out_dir": str(ctx.raw / "_derived" / "hcat")})
    for job, (recs, stats) in run_jobs(jobs, int(a.get("workers", 8)), fn=process):
        ctx.stats.update(stats)
        for r in recs:
            if "malformed" in r:
                continue
            r = dict(r)
            image = Path(r.pop("image"))
            group = str(Path(job["rel"]).with_suffix(""))
            yield ctx.record(image, f"{job['rel']}#{r.pop('tag')}", job["split"], group_override=group,
                             detection_ok=True, **r)
