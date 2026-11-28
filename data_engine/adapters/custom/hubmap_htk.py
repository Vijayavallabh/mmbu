"""HuBMAP 'Hacking the Kidney' adapter (registry entry hubmap_htk_glomeruli, download_group hubmap_htk; CC BY 4.0).

Layout (verified 2026-11-28; data.zip of Zenodo record 7729610, 45 of 2,314 members extracted, fetch_config hubmap_htk):
  <raw>/data/hubmap/kidney/images/train/<id>.tiff                 the 15 official training WSIs (Kaggle ids,
                                                                  adapter_args.train_wsis)
  <raw>/data/hubmap/kidney/gt_masks/<id>.json                     glomerulus polygons: a GeoJSON Feature list, geometry
                                                                  Polygon in level-0 pixels, properties.classification.name
                                                                  'glomerulus' (3,785 polygons, as the paper's training set)
  <raw>/data/hubmap/kidney/gt_masks/<id>-anatomical-structure.json  rough cortex / medulla regions (not used: glomeruli are
                                                                  cortex by definition)
Guard, before anything is opened: every file under <raw> (outside _downloads/ and _derived/) must be one of those 45 names;
a path naming an official validation (public test) or private-test WSI id (adapter_args.never_open_wsis) raises, as does a
test folder or any other file. All 15 WSIs are official TRAINING data.

Reading (never a whole-image decode): WSI parses the TIFF header with data_engine.fetchers.tiff_ifds and reads rectangular
level-0 regions tile by tile (or row range by row range), in the four layouts of the release:
  - classic TIFF, RGB 512 px tiles, JPEG (YCbCr 2x2): each tile is a complete JPEG stream, decoded by PIL;
  - BigTIFF, three single-channel IFDs (OME channels red, green, blue), 512 px Deflate tiles: zlib per tile;
  - BigTIFF, RGB 256 px tiles, uncompressed: bytes per tile;
  - classic TIFF, planar (one uncompressed strip per channel): numpy memmap of each plane, sliced.
Pixel size: the OME-XML PhysicalSizeX/Y of the TIFF header (micrometres) when present (0.65 um/px for the 7 FFPE
pyramids, 0.5 um/px for 6 others), else the TIFF resolution tags, else adapter_args.wsi_mpp (paper: 0.5 um/px; the two
TIFFs without metadata have glomeruli of the 0.5 um/px size in pixels). Every tile is resampled to adapter_args.patch.mpp.

Tiles (records): patch.size px squares at patch.mpp um/px (1024 px at 1.0 um/px: 1 mm of cortex, glomeruli 106-206 um
in diameter span 106-206 px, about 53-103 px in the 512 px training render). Placement around the annotated glomeruli,
per WSI with a generator seeded by the WSI id: the glomeruli are visited in a random order; one that is not already wholly
inside an accepted tile gets up to placement.tries proposals, each a tile that holds the glomerulus's box at a uniformly
random position (placement.margin px from the edge), so a glomerulus lands anywhere in its tile and most of every tile is
non-glomerular cortex (tubules, vessels, interstitium) or medulla. A proposal is accepted when it overlaps every accepted
tile by at most placement.max_overlap of its area, its tissue fraction (saturation > 24 or grey < 170, not black) is at
least tissue_min_frac and its black padding at most pad_max_frac; at most max_per_wsi tiles per WSI. A tile with no
glomerulus is never a record (a record needs an annotation; detection needs a box). In each tile every polygon whose
clipped part covers at least min_area px is an instance: label map 0 / 1 (mask_values {'1': 'glomerulus'}), one box per
instance (from its rasterized pixels), detection_ok when there are at most max_detection_boxes; no count (sclerotic
glomeruli are not annotated, paper Limitations).

Groups and holdout: group = the HuBMAP donor when the TIFF's OME-XML image name or TiffData file name carries it
('VAN0005-RK-8-2-PAS_FFPE_pyr', 'VAN0005-RK-4-172-PAS.ome.tif' -> VAN0005: 8 of the 15 WSIs, 7 donors; VAN0005 has two),
else the WSI id (the release has no donor table); the train / holdout side is core's group hash keyed by the download
group. No WSI is split across the holdout.

Derived files (written once, reused while this module's source, the parameters and the source files are unchanged):
  <raw>/_derived/hubmap_htk/<param hash>/tiles/<id>__x<X>_y<Y>.jpg (JPEG q95 4:4:4, level-0 top-left X, Y) and .png maps
  <raw>/_derived/hubmap_htk/<param hash>/wsis/<id>.json (tile fields and stats)
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import random
import re
import struct
import zlib
from collections import Counter, OrderedDict
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image, ImageDraw

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.custom.tcga_common import atomic_save, atomic_write_text, run_pool, workers_arg
from data_engine.guard import assert_not_quarantined

CACHE_VERSION = 1
CODE_DIGEST = hashlib.sha1(Path(__file__).read_bytes()).hexdigest()   # any edit of this module invalidates the caches
IMG_DIR = "data/hubmap/kidney/images/train"
GT_DIR = "data/hubmap/kidney/gt_masks"
DONOR = re.compile(r"\b(VAN\d{4})-[LR]K-")
PARAM_DEFAULTS = {"patch": {"size": 1024, "mpp": 1.0}, "max_per_wsi": 300, "tissue_min_frac": 0.5, "min_area": 400,
                  "pad_max_frac": 0.005, "jpeg_quality": 95, "max_detection_boxes": 10,
                  "placement": {"tries": 8, "margin": 8, "max_overlap": 0.25}}


# ---- TIFF region reader -------------------------------------------------------------------------------------------------
class WSI:
    """Level-0 region reads of one TIFF (layouts in the module docstring); outside the image is white."""

    def __init__(self, path: Path, default_mpp: float | None = None, cache_tiles: int = 96):
        from data_engine.fetchers import tiff_bytes, tiff_ifds, tiff_ints
        self.path = Path(path)
        with open(self.path, "rb") as f:
            self.bo, ifds = tiff_ifds(f)
            t0 = ifds[0]

            def ints(t, tag, default=None):
                return tiff_ints(f, self.bo, t[tag]) if tag in t else default
            self.w, self.h = ints(t0, 256)[0], ints(t0, 257)[0]
            self.desc = tiff_bytes(f, t0[270]).decode("utf-8", "replace") if 270 in t0 else ""
            spp, planar = ints(t0, 277, [1])[0], ints(t0, 284, [1])[0]
            comp = ints(t0, 259, [1])[0]
            if any(b != 8 for b in ints(t0, 258, [8])):
                raise AdapterError(f"{self.path.name}: only 8-bit samples are read")
            self.comp = comp
            if 322 in t0:
                self.tw, self.th = ints(t0, 322)[0], ints(t0, 323)[0]
                if spp == 3 and planar == 1:
                    self.kind, planes = "tiled_rgb", [t0]
                elif spp == 1 and len(ifds) == 3 and all(
                        ints(t, 256)[0] == self.w and ints(t, 257)[0] == self.h and ints(t, 322)[0] == self.tw
                        and ints(t, 323)[0] == self.th and ints(t, 259, [1])[0] == comp and ints(t, 277, [1])[0] == 1
                        for t in ifds):
                    names = re.findall(r'<Channel [^>]*Name="([^"]*)"', self.desc)
                    if names and [n.lower() for n in names] != ["red", "green", "blue"]:
                        raise AdapterError(f"{self.path.name}: channel IFDs named {names}, expected red, green, blue")
                    self.kind, planes = "tiled_planes", ifds
                else:
                    raise AdapterError(f"{self.path.name}: unsupported tiled layout (spp {spp}, planar {planar}, "
                                       f"{len(ifds)} IFDs)")
                if comp not in (1, 7, 8, 32946):
                    raise AdapterError(f"{self.path.name}: unsupported compression {comp}")
                self.offs = [ints(t, 324) for t in planes]
                self.cnts = [ints(t, 325) for t in planes]
            else:
                rps = ints(t0, 278, [self.h])[0]
                if not (spp == 3 and planar == 2 and comp == 1 and rps >= self.h):
                    raise AdapterError(f"{self.path.name}: unsupported strip layout (spp {spp}, planar {planar}, "
                                       f"compression {comp}, rows per strip {rps})")
                self.kind = "planar_strips"
                offs, cnts = ints(t0, 273), ints(t0, 279)
                if len(offs) != 3 or any(c != self.w * self.h for c in cnts):
                    raise AdapterError(f"{self.path.name}: expected one {self.w} x {self.h} strip per channel")
                self.planes = [np.memmap(self.path, dtype=np.uint8, mode="r", offset=o, shape=(self.h, self.w))
                               for o in offs]
            res = (ints(t0, 296, [1])[0], t0.get(282))
            self._res = None
            if res[0] in (2, 3) and res[1] is not None and res[1][0] == 5:
                num, den = struct.unpack(self.bo + "II", tiff_bytes(f, res[1])[:8])
                if num and den:
                    self._res = (2.54e4 if res[0] == 2 else 1e4) / (num / den)
        self.mpp, self.mpp_source = self._pixel_size(default_mpp)
        self._tiles: OrderedDict = OrderedDict()
        self._cache = cache_tiles

    def _pixel_size(self, default: float | None) -> tuple[float, str]:
        sx = re.search(r'PhysicalSizeX="([0-9.eE+-]+)"', self.desc)
        sy = re.search(r'PhysicalSizeY="([0-9.eE+-]+)"', self.desc)
        ux = re.search(r'PhysicalSizeXUnit="([^"]*)"', self.desc)
        if sx and sy:
            x, y = float(sx.group(1)), float(sy.group(1))
            if ux and ux.group(1) not in ("µm", "μm", "um", "micron", "micrometer"):
                raise AdapterError(f"{self.path.name}: PhysicalSizeX unit {ux.group(1)!r}")
            if abs(x - y) > 1e-3 * x:
                raise AdapterError(f"{self.path.name}: anisotropic pixels {x} x {y}")
            return x, "ome"
        if self._res:
            return self._res, "tiff_tags"
        if default is None:
            raise AdapterError(f"{self.path.name}: no pixel size in the file and no default")
        return float(default), "default"

    def donor(self) -> str | None:
        """HuBMAP donor id from the OME image name or the OME TiffData file name ('VAN0005-RK-4-172-PAS.ome.tif')."""
        names = re.findall(r'<Image [^>]*Name="([^"]*)"', self.desc) + re.findall(r'<UUID [^>]*FileName="([^"]*)"', self.desc)
        found = {m.group(1) for n in names for m in [DONOR.search(n)] if m}
        if len(found) > 1:
            raise AdapterError(f"{self.path.name}: several donor ids in the OME-XML: {sorted(found)}")
        return found.pop() if found else None

    def _tile(self, plane: int, i: int) -> np.ndarray | None:
        key = (plane, i)
        if key in self._tiles:
            self._tiles.move_to_end(key)
            return self._tiles[key]
        cnt = self.cnts[plane][i]
        arr = None
        if cnt:
            with open(self.path, "rb") as f:
                f.seek(self.offs[plane][i])
                data = f.read(cnt)
            depth = 3 if self.kind == "tiled_rgb" else 1
            if self.comp == 7:
                with Image.open(io.BytesIO(data)) as im:
                    arr = np.asarray(im.convert("RGB" if depth == 3 else "L"))
            else:
                raw = zlib.decompress(data) if self.comp in (8, 32946) else data
                arr = np.frombuffer(raw, dtype=np.uint8)
                if arr.size != self.tw * self.th * depth:
                    raise AdapterError(f"{self.path.name}: tile {i} holds {arr.size} bytes, expected "
                                       f"{self.tw * self.th * depth}")
                arr = arr.reshape((self.th, self.tw, depth) if depth == 3 else (self.th, self.tw))
            if arr.shape[:2] != (self.th, self.tw):
                raise AdapterError(f"{self.path.name}: tile {i} decodes to {arr.shape}")
        self._tiles[key] = arr
        if len(self._tiles) > self._cache:
            self._tiles.popitem(last=False)
        return arr

    def read(self, x: int, y: int, w: int, h: int) -> np.ndarray:
        """h x w x 3 RGB uint8 of level 0 from (x, y); outside the image (and sparse tiles) white."""
        out = np.full((h, w, 3), 255, np.uint8)
        x0, y0, x1, y1 = max(0, x), max(0, y), min(self.w, x + w), min(self.h, y + h)
        if x1 <= x0 or y1 <= y0:
            return out
        if self.kind == "planar_strips":
            for c in range(3):
                out[y0 - y:y1 - y, x0 - x:x1 - x, c] = self.planes[c][y0:y1, x0:x1]
            return out
        nx = -(-self.w // self.tw)
        for ty in range(y0 // self.th, (y1 - 1) // self.th + 1):
            for tx in range(x0 // self.tw, (x1 - 1) // self.tw + 1):
                i = ty * nx + tx
                ax0, ay0 = max(x0, tx * self.tw), max(y0, ty * self.th)
                ax1, ay1 = min(x1, (tx + 1) * self.tw), min(y1, (ty + 1) * self.th)
                sy, sx = slice(ay0 - ty * self.th, ay1 - ty * self.th), slice(ax0 - tx * self.tw, ax1 - tx * self.tw)
                dst = (slice(ay0 - y, ay1 - y), slice(ax0 - x, ax1 - x))
                if self.kind == "tiled_rgb":
                    t = self._tile(0, i)
                    if t is not None:
                        out[dst] = t[sy, sx]
                else:
                    for c in range(3):
                        t = self._tile(c, i)
                        if t is not None:
                            out[dst + (c,)] = t[sy, sx]
        return out


# ---- polygons, guard ------------------------------------------------------------------------------------------------------
def load_polygons(path: Path, label_values: dict) -> tuple[list[np.ndarray], Counter]:
    """Exterior rings (level-0 float arrays) of the glomerulus file; every classification name must be in label_values
    and map to a native; holes and other geometry types raise."""
    names = Counter()
    rings = []
    for f in json.loads(path.read_text()):
        g = f.get("geometry") or {}
        name = ((f.get("properties") or {}).get("classification") or {}).get("name")
        names[name] += 1
        if name not in label_values or label_values[name] is None:
            raise AdapterError(f"{path.name}: classification {name!r} is not in label_values")
        if g.get("type") != "Polygon" or len(g.get("coordinates") or []) != 1:
            raise AdapterError(f"{path.name}: expected simple Polygons, got {g.get('type')} with "
                               f"{len(g.get('coordinates') or [])} rings")
        ring = np.asarray(g["coordinates"][0], dtype=np.float64)
        if ring.ndim != 2 or ring.shape[1] != 2 or len(ring) < 3:
            raise AdapterError(f"{path.name}: malformed ring")
        rings.append(ring)
    return rings, names


def guard_tree(raw: Path, a: dict) -> list[str]:
    """The training WSI ids on disk, after refusing anything else (names only, nothing opened)."""
    train = [str(w) for w in a.get("train_wsis") or []]
    never = [str(w) for w in a.get("never_open_wsis") or []]
    if len(set(train)) != int(a.get("expected_wsis", 15)) or set(train) & set(never):
        raise AdapterError(f"adapter_args.train_wsis must list the {a.get('expected_wsis', 15)} training WSIs, disjoint "
                           "from never_open_wsis")
    allowed = {f"{IMG_DIR}/{w}.tiff" for w in train} | {f"{GT_DIR}/{w}.json" for w in train} | \
        {f"{GT_DIR}/{w}-anatomical-structure.json" for w in train} | {"download_log.jsonl"}
    found = set()
    for dirpath, dirnames, filenames in os.walk(raw):
        rel_dir = Path(dirpath).relative_to(raw)
        if rel_dir.parts[:1] in (("_downloads",), ("_derived",)):
            dirnames[:] = []
            continue
        for name in list(dirnames) + filenames:
            rel = (rel_dir / name).as_posix()
            if any(w in rel for w in never):
                raise AdapterError(f"an official validation / test WSI is on disk: {rel!r}")
            if re.search(r"(?i)test", name):
                raise AdapterError(f"test-named material on disk: {rel!r}")
        for name in filenames:
            rel = (rel_dir / name).as_posix()
            if rel not in allowed:
                raise AdapterError(f"unexpected file {rel!r} (only the 15 training WSIs and their two JSONs)")
            found.add(rel)
    missing = sorted(allowed - found - {"download_log.jsonl"})
    if missing:
        raise AdapterError(f"training files missing: {missing[:4]}")
    return train


# ---- per-WSI tiling (worker processes) ----------------------------------------------------------------------------------
def _params(a: dict) -> dict:
    p = json.loads(json.dumps(PARAM_DEFAULTS))
    for k, v in a.items():
        if k in p:
            p[k] = {**p[k], **v} if isinstance(p[k], dict) else v
    return p


def _cache_key(job: dict) -> str:
    src = [(k, os.stat(job[k]).st_size, int(os.stat(job[k]).st_mtime)) for k in ("tiff", "polygons")]
    payload = {"v": CACHE_VERSION, "code": CODE_DIGEST, "p": job["params"], "mpp": job["default_mpp"], "src": src,
               "labels": job["label_values"]}
    return hashlib.sha1(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def tissue_fractions(a: np.ndarray) -> tuple[float, float]:
    """(tissue, black) fractions: tissue = saturation > 24 or grey < 170, not black; black = all channels below 12."""
    a = a.astype(np.int32)
    mx, mn = a.max(-1), a.min(-1)
    grey = (a[..., 0] * 299 + a[..., 1] * 587 + a[..., 2] * 114) // 1000
    black = mx < 12
    return float((((mx - mn > 24) | (grey < 170)) & ~black).mean()), float(black.mean())


def _overlap(a: tuple[int, int], b: tuple[int, int], e: int) -> int:
    dx = min(a[0], b[0]) + e - max(a[0], b[0])
    dy = min(a[1], b[1]) + e - max(a[1], b[1])
    return max(0, dx) * max(0, dy)


def instances(rings: list[np.ndarray], boxes0: np.ndarray, x0: int, y0: int, e: int, size: int, min_area: int):
    """(0/1 label map, boxes, polygons kept, polygons clipped away) of the polygons touching the level-0 square
    (x0, y0, e) rasterized at size px."""
    s = size / e
    lm = np.zeros((size, size), np.uint8)
    boxes, small = [], 0
    hit = np.nonzero((boxes0[:, 2] > x0) & (boxes0[:, 0] < x0 + e) & (boxes0[:, 3] > y0) & (boxes0[:, 1] < y0 + e))[0]
    for k in hit:
        pts = [((px - x0) * s, (py - y0) * s) for px, py in rings[k]]
        canvas = Image.new("L", (size, size), 0)
        ImageDraw.Draw(canvas).polygon(pts, fill=1)
        m = np.asarray(canvas, dtype=bool)
        area = int(m.sum())
        if area < min_area:
            small += 1
            continue
        ys, xs = np.nonzero(m)
        boxes.append([float(xs.min()), float(ys.min()), float(xs.max() + 1 - xs.min()), float(ys.max() + 1 - ys.min())])
        lm[m] = 1
    return lm, boxes, len(boxes), small


def process_wsi(job: dict) -> tuple[list[dict], dict]:
    """One WSI -> ([tile dict], stats). Pure function of the job (runs in a worker process)."""
    stats: Counter = Counter()
    key = _cache_key(job)
    cache = Path(job["cache"])
    if cache.exists():
        got = json.loads(cache.read_text())
        if got.get("key") == key and all(Path(t["image"]).exists() and Path(t["mask"]).exists() for t in got["tiles"]):
            stats["wsi_cache_hits"] += 1
            stats.update(got.get("stats") or {})
            return [dict(t, meta=got["meta"]) for t in got["tiles"]], dict(stats)
    p = job["params"]
    rings, names = load_polygons(Path(job["polygons"]), job["label_values"])
    wsi = WSI(Path(job["tiff"]), job["default_mpp"])
    size, mpp = int(p["patch"]["size"]), float(p["patch"]["mpp"])
    e = int(round(size * mpp / wsi.mpp))                    # level-0 extent of one tile
    margin = int(round(p["placement"]["margin"] * mpp / wsi.mpp))
    if e > min(wsi.w, wsi.h):
        raise AdapterError(f"{wsi.path.name}: tile extent {e} px exceeds the image {wsi.w} x {wsi.h}")
    boxes0 = np.asarray([[r[:, 0].min(), r[:, 1].min(), r[:, 0].max(), r[:, 1].max()] for r in rings], np.float64)
    if len(boxes0) and (boxes0[:, 0].min() < -1 or boxes0[:, 1].min() < -1 or boxes0[:, 2].max() > wsi.w + 1
                        or boxes0[:, 3].max() > wsi.h + 1):
        raise AdapterError(f"{wsi.path.name}: polygons outside the {wsi.w} x {wsi.h} image")
    rng = random.Random(f"hubmap_htk|{job['wsi']}")
    order = list(range(len(rings)))
    rng.shuffle(order)
    accepted: list[tuple[int, int]] = []
    tiles, tstats = [], Counter()
    tstats["glomeruli"] = len(rings)
    out_dir = Path(job["tiles_dir"])
    max_ov = float(p["placement"]["max_overlap"]) * e * e
    for k in order:
        if len(accepted) >= int(p["max_per_wsi"]):
            tstats["skip:glomerulus_after_max_per_wsi"] += 1
            continue
        bx0, by0, bx1, by1 = boxes0[k]
        if any(ax <= bx0 and ay <= by0 and bx1 <= ax + e and by1 <= ay + e for ax, ay in accepted):
            tstats["glomeruli_inside_an_earlier_tile"] += 1
            continue
        placed = False
        for _ in range(int(p["placement"]["tries"])):
            lo_x, hi_x = int(np.ceil(bx1)) + margin - e, int(np.floor(bx0)) - margin
            lo_y, hi_y = int(np.ceil(by1)) + margin - e, int(np.floor(by0)) - margin
            tx = rng.randint(lo_x, hi_x) if lo_x <= hi_x else int(round((bx0 + bx1 - e) / 2))
            ty = rng.randint(lo_y, hi_y) if lo_y <= hi_y else int(round((by0 + by1 - e) / 2))
            tx, ty = min(max(0, tx), wsi.w - e), min(max(0, ty), wsi.h - e)
            if any(_overlap((tx, ty), t, e) > max_ov for t in accepted):
                tstats["proposal_rejected:overlap"] += 1
                continue
            region = Image.fromarray(wsi.read(tx, ty, e, e))
            tile = region if e == size else region.resize((size, size), Image.LANCZOS)
            tissue, black = tissue_fractions(np.asarray(tile))
            if black > float(p["pad_max_frac"]):
                tstats["proposal_rejected:black_padding"] += 1
                continue
            if tissue < float(p["tissue_min_frac"]):
                tstats["proposal_rejected:tissue"] += 1
                continue
            lm, boxes, n, small = instances(rings, boxes0, tx, ty, e, size, int(p["min_area"]))
            tstats["clipped_polygon_parts_below_min_area"] += small
            if not n:                                        # the glomerulus itself is always >= min_area inside
                tstats["proposal_rejected:no_instance"] += 1
                continue
            stem = f"{job['wsi']}__x{tx}_y{ty}"
            ipath, mpath = out_dir / f"{stem}.jpg", out_dir / f"{stem}.png"
            atomic_save(tile, ipath, format="JPEG", quality=int(p["jpeg_quality"]), subsampling=0)
            atomic_save(Image.fromarray(lm), mpath, format="PNG")
            accepted.append((tx, ty))
            tiles.append({"x": tx, "y": ty, "e": e, "image": str(ipath), "mask": str(mpath), "boxes": boxes,
                          "n": n, "tissue": round(tissue, 4), "size": [size, size]})
            tstats["tiles"] += 1
            tstats["instances"] += n
            placed = True
            break
        if not placed:
            tstats["glomeruli_without_own_tile"] += 1
    tstats["wsis"] += 1
    tstats[f"mpp_source:{wsi.mpp_source}"] += 1
    meta = {"wsi": job["wsi"], "mpp0": wsi.mpp, "mpp_source": wsi.mpp_source, "donor": wsi.donor(), "layout": wsi.kind,
            "size0": [wsi.w, wsi.h], "polygons": len(rings), "names": dict(names)}
    atomic_write_text(json.dumps({"key": key, "meta": meta, "tiles": tiles, "stats": dict(tstats)}), cache)
    stats.update(tstats)
    return [dict(t, **{"meta": meta}) for t in tiles], dict(stats)


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    if not ctx.usable("train"):                     # the 15 WSIs are official training data; nothing else is read
        return
    assert_not_quarantined(ctx.raw)
    wsis = guard_tree(ctx.raw, a)
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    label_values = {str(k): v for k, v in (a.get("label_values") or {}).items()}
    if not label_values or not {v for v in label_values.values() if v is not None} <= natives:
        raise AdapterError(f"label_values must map the classification names to registry natives {sorted(natives)}")
    counts = Counter()
    for w in wsis:                                   # polygon count and names checked before any pixel is read
        rings, names = load_polygons(ctx.raw / GT_DIR / f"{w}.json", label_values)
        counts["polygons"] += len(rings)
    want = (a.get("expected_glomeruli") or {}).get("train")
    if want is not None and counts["polygons"] != int(want):
        raise AdapterError(f"{counts['polygons']} glomerulus polygons in the training files, expected {want}")
    p = _params(a)
    phash = hashlib.sha1(json.dumps({"p": p, "mpp": a.get("wsi_mpp")}, sort_keys=True).encode()).hexdigest()[:10]
    derived = ctx.raw / "_derived" / "hubmap_htk" / phash
    jobs = [{"wsi": w, "tiff": str(ctx.raw / IMG_DIR / f"{w}.tiff"), "polygons": str(ctx.raw / GT_DIR / f"{w}.json"),
             "params": p, "default_mpp": a.get("wsi_mpp"), "label_values": label_values,
             "tiles_dir": str(derived / "tiles"), "cache": str(derived / "wsis" / f"{w}.json")} for w in sorted(wsis)]
    for job, (tiles, st) in run_pool(process_wsi, jobs, workers_arg(a)):
        ctx.stats.update(st)
        for t in tiles:
            meta = t["meta"]
            group = meta["donor"] or job["wsi"]
            rel = f"{IMG_DIR}/{job['wsi']}.tiff#x{t['x']}_y{t['y']}"
            rec = ctx.record(Path(t["image"]), rel, "train", group_override=group, mask=t["mask"],
                             mask_values={"1": "glomerulus"}, mask_labels=["glomerulus"], boxes=t["boxes"],
                             box_labels=["glomerulus"] * len(t["boxes"]), count=None, size=t["size"],
                             detection_ok=t["n"] <= int(p["max_detection_boxes"]))
            rec.update(wsi=job["wsi"], donor=meta["donor"], mpp0=meta["mpp0"], mpp_source=meta["mpp_source"],
                       tile_box_level0=[t["x"], t["y"], t["e"], t["e"]], tissue=t["tissue"])
            yield rec
