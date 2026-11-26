"""CATCH adapters (Wilm et al., Sci Data 9, 588, 2022; TCIA CATCH Version 1, CC BY 4.0): one module for catch_tumor_subtype
(adapter_args.mode 'tumor_subtype') and catch_tissue (mode 'tissue'), download_group catch.

Raw layout (approved refs only; registry catch_*):
  _downloads/datasets.csv          the authors' official slide-level split ('Slide;Dataset;Scanner', train 245 / val 35 /
                                   test 70)
  CATCH.sqlite                     SlideRunner database (CATCH.sqlite.zip, the user's 2026-10-19 choice over CATCH.json):
                                   Slides(uid, filename, width, height), Annotations(uid, slide, type 3 = polygon,
                                   agreedClass, deleted), Annotations_coordinates(annoId, coordinateX, coordinateY,
                                   orderIdx; level-0 px), Classes(uid, name): the 13 classes of the paper
  _fetch/aspera/batch_<k>/<Subtype>/<Slide>.svs   official TRAINING slides received from TCIA's Faspex package 750 in
                                   batches (fetch-batch below); deleted again after extraction (extract --delete-slides)
  _derived/slides/<stem>.json      per-slide extraction manifest (patches of both modes, parameters, the slide's size and
                                   sha256, slide_deleted)
  _derived/tumor/<stem>/<stem>_x<X>_y<Y>_s<S>.jpg (+ _mask.png)   tumour patches (level-0 top-left X, Y; S level-0 px)
  _derived/tissue/<stem>/<stem>_x<X>_y<Y>_s<S>.jpg + _mask.png    tissue patches and label maps

Why staged: the package holds all 350 slides (565.8 GB listed 2026-11-26, the 70 official test slides included); the 245
official training slides alone are ~396 GB, more than the raw budget. Option (a) of the registry's license.needs_human
(approved route): receive a batch of training slides with file selection (test and validation slides are never
selected, so never received), cut every patch both entries use in one pass, then delete the slides. Extraction is
deterministic (seeded by download group and slide), and the adapter reads only the manifests and patches afterwards, as
multibypass140 reads frames after deleting its videos. The split is decided from datasets.csv before any slide or
polygon is touched: a slide on disk that is not official 'train' raises (it must never have been received); val slides
are evaluation-only (organizer clarification 2026-10-19) and are not fetched (split.use [train]).

Polygons: per slide the agreed class of every non-deleted polygon, in annotation uid order (the paper's hierarchy order:
an enclosed polygon comes after its enclosing one), drawn in that order so later polygons overwrite earlier ones
(PIL ImageDraw fill at the patch scale). Class names map through adapter_args.label_values (mode-specific; unknown names
raise). Every tumour polygon of a slide must carry the subtype of its file-name prefix (prefix_subtype), else AdapterError.

Mode tumor_subtype (adapter_args.patch {size 1024, downsample 2, min_class_frac 0.9}; sampling caps): level-0 regions
of size*downsample px, reduced 2x (about 0.5 um/px). Centres: an area-weighted tumour polygon, then a uniform point
inside it. A region whose label map is >= min_class_frac the slide's subtype is a classification patch (labels
[subtype], up to max_per_slide); one with boundary_frac[0]..[1] tumour is a mask patch (binary tumour mask, labels [],
up to max_boundary_per_slide; tumour minus later non-neoplastic polygons). Regions overlapping a kept region of the same
kind by more than max_overlap of their area are rejected. Mode tissue (patch {size 512, downsample 4}): regions of
size*downsample level-0 px read at the pyramid level with that downsample (SVS level 1 = 4x) when it exists. Centres:
uniform over the slide's tissue classes, then an area-weighted polygon and a uniform point inside it; additionally one
centre inside every Bone and Cartilage polygon. Label map: tissue classes -> mask_values, tumour / unannotated -> 0
(ignored). labels [class] when one tissue class covers >= min_class_frac of the patch; mask classes = tissue classes
covering >= min_mask_frac; up to per_class_per_slide patches per class.

CLI (python -m data_engine.adapters.custom.catch):
  fetch-batch --max-gb N   receive the next official-train slides (datasets.csv order, not yet extracted) up to N GB via
                           data_engine.fetchers.aspera_fetch (ledger gate, Faspex host check, raw budget check)
  extract [--delete-slides] [--workers W]   extraction manifests + patches for every training slide on disk
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import os
import random
import re
import sqlite3
import struct
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image, ImageDraw

from data_engine.adapters.core import AdapterError, Context
from data_engine.guard import assert_not_quarantined

MODES = ("tumor_subtype", "tissue")
ENTRY_OF_MODE = {"tumor_subtype": "catch_tumor_subtype", "tissue": "catch_tissue"}
EXTRACT_VERSION = 1
MAX_WORKERS = 6
APERIO_J2K = {33003: "YCbCr", 33005: "RGB"}     # Aperio's private TIFF compression codes for JPEG 2000 tiles


# ---- split table, polygons ------------------------------------------------------------------------------------------
def split_table(raw: Path, name: str = "datasets.csv") -> dict[str, str]:
    path = raw / "_downloads" / name
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f, delimiter=";"))
    out = {}
    for r in rows:
        sp = r["Dataset"].strip().lower()
        if sp not in ("train", "val", "test"):
            raise AdapterError(f"{path.name}: unknown Dataset {r['Dataset']!r} for {r['Slide']!r}")
        out[r["Slide"].strip()] = sp
    return out


def read_polygons(db: Path, slide: str) -> tuple[tuple[int, int], list[tuple[str, np.ndarray]]]:
    """((width, height), [(class name, Nx2 level-0 vertices)]) of one slide, polygons in annotation uid order. Only call
    for slides already known to be official train."""
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        row = con.execute("SELECT uid, width, height FROM Slides WHERE filename = ?", (slide,)).fetchone()
        if row is None:
            raise AdapterError(f"{slide}: not in {db.name}")
        uid, w, h = row
        annos = con.execute("SELECT a.uid, c.name, a.type FROM Annotations a JOIN Classes c ON a.agreedClass = c.uid "
                            "WHERE a.slide = ? AND a.deleted = 0 ORDER BY a.uid", (uid,)).fetchall()
        pts: dict[int, list] = {}
        for aid, x, y in con.execute("SELECT annoId, coordinateX, coordinateY FROM Annotations_coordinates "
                                     "WHERE slide = ? ORDER BY annoId, orderIdx", (uid,)):
            pts.setdefault(aid, []).append((x, y))
    finally:
        con.close()
    polys = []
    for aid, name, typ in annos:
        if typ != 3:
            raise AdapterError(f"{slide}: annotation {aid} has type {typ}, expected 3 (polygon)")
        p = np.asarray(pts.get(aid, []), dtype=np.float64).reshape(-1, 2)
        if len(p) >= 3:
            polys.append((name, p))
    return (int(w), int(h)), polys


def poly_area(p: np.ndarray) -> float:
    x, y = p[:, 0], p[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def inside(p: np.ndarray, x: float, y: float) -> bool:
    """Even-odd point-in-polygon test."""
    xa, ya, xb, yb = p[:, 0], p[:, 1], np.roll(p[:, 0], -1), np.roll(p[:, 1], -1)
    cross = (ya > y) != (yb > y)
    with np.errstate(divide="ignore", invalid="ignore"):
        xi = xa + (y - ya) * (xb - xa) / (yb - ya)
    return bool(np.count_nonzero(cross & (x < xi)) % 2)


def point_in(p: np.ndarray, rng: random.Random, tries: int = 200) -> tuple[float, float] | None:
    x0, y0 = p.min(axis=0)
    x1, y1 = p.max(axis=0)
    for _ in range(tries):
        x, y = rng.uniform(x0, x1), rng.uniform(y0, y1)
        if inside(p, x, y):
            return x, y
    return None


def label_map(polys, values: dict[str, int], x0: float, y0: float, scale: float, size: int) -> np.ndarray:
    """uint8 size x size map of the region whose level-0 top-left is (x0, y0) at 1/scale: polygons drawn in order
    (later overwrite earlier), each with values[name] (0 = not drawn into any class but still overwrites)."""
    img = Image.new("L", (size, size), 0)
    d = ImageDraw.Draw(img)
    x1, y1 = x0 + size * scale, y0 + size * scale
    for name, p in polys:
        if p[:, 0].max() < x0 or p[:, 0].min() > x1 or p[:, 1].max() < y0 or p[:, 1].min() > y1:
            continue
        q = (p - [x0, y0]) / scale
        d.polygon([tuple(v) for v in q.tolist()], fill=int(values.get(name, 0)))
    return np.asarray(img)


# ---- SVS / tiled TIFF region reader ---------------------------------------------------------------------------------
class TiledTiff:
    """Regions of the tiled pyramid levels of a local TIFF/SVS, decoded tile block by tile block: the block's original
    compressed tiles and tags are wrapped into a small in-memory TIFF (fetchers.tiff_subset_bytes) that Pillow/libtiff
    decodes (JPEG tables, YCbCr or RGB photometric handled by libtiff)."""

    def __init__(self, path: Path):
        from data_engine.fetchers import tiff_ifds, tiff_ints
        self.path, self.f = path, open(path, "rb")
        self.bo, self.ifds = tiff_ifds(self.f)
        t0 = self.ifds[0]
        self.w0, self.h0 = tiff_ints(self.f, self.bo, t0[256])[0], tiff_ints(self.f, self.bo, t0[257])[0]
        self.levels = []
        for i, t in enumerate(self.ifds):
            if not all(k in t for k in (256, 257, 322, 323, 324, 325)):
                continue
            w, h = tiff_ints(self.f, self.bo, t[256])[0], tiff_ints(self.f, self.bo, t[257])[0]
            if abs(self.w0 / w - self.h0 / h) <= 0.02 * self.w0 / w:
                self.levels.append({"ifd": i, "w": w, "h": h, "ds": self.w0 / w,
                                    "tw": tiff_ints(self.f, self.bo, t[322])[0], "th": tiff_ints(self.f, self.bo, t[323])[0]})
        if not self.levels or self.levels[0]["ifd"] != 0:
            raise AdapterError(f"{path.name}: first IFD is not a tiled level 0")
        self.mpp = None
        if 270 in t0:
            from data_engine.fetchers import tiff_bytes
            m = re.search(rb"MPP\s*=\s*([0-9.]+)", tiff_bytes(self.f, t0[270]))
            self.mpp = float(m.group(1)) if m else None
        self._tables: dict[int, tuple[list[int], list[int]]] = {}

    def close(self) -> None:
        self.f.close()

    def level_for(self, ds: float) -> int:
        """Index of the level whose downsample is within 2% of ds, else 0."""
        for k, lv in enumerate(self.levels):
            if abs(lv["ds"] - ds) <= 0.02 * ds:
                return k
        return 0

    def region(self, k: int, x: int, y: int, w: int, h: int) -> np.ndarray:
        """RGB uint8 h x w region of level k with top-left (x, y) in level-k px; outside the image is white."""
        from data_engine.fetchers import tiff_bytes, tiff_ints, tiff_subset_bytes, TIFF_DROP_TAGS
        lv = self.levels[k]
        t = self.ifds[lv["ifd"]]
        if k not in self._tables:
            self._tables[k] = (tiff_ints(self.f, self.bo, t[324]), tiff_ints(self.f, self.bo, t[325]))
        offs, cnts = self._tables[k]
        tw, th = lv["tw"], lv["th"]
        nx = -(-lv["w"] // tw)
        out = np.full((h, w, 3), 255, np.uint8)
        cx0, cy0 = max(0, x), max(0, y)
        cx1, cy1 = min(lv["w"], x + w), min(lv["h"], y + h)
        if cx0 >= cx1 or cy0 >= cy1:
            return out
        tx0, ty0, tx1, ty1 = cx0 // tw, cy0 // th, (cx1 - 1) // tw, (cy1 - 1) // th
        tiles = []
        for ty in range(ty0, ty1 + 1):
            for tx in range(tx0, tx1 + 1):
                i = ty * nx + tx
                if not cnts[i]:
                    raise AdapterError(f"{self.path.name}: sparse tile {i} at level {k}")
                self.f.seek(offs[i])
                tiles.append(self.f.read(cnts[i]))
        comp = tiff_ints(self.f, self.bo, t[259])[0] if 259 in t else 1
        if comp in APERIO_J2K:                                  # Aperio JPEG 2000 tiles: raw J2K codestreams
            block = np.empty(((ty1 - ty0 + 1) * th, (tx1 - tx0 + 1) * tw, 3), np.uint8)
            j = 0
            for ty in range(ty1 - ty0 + 1):
                for tx in range(tx1 - tx0 + 1):
                    with Image.open(io.BytesIO(tiles[j])) as im:
                        im.load()
                        if im.size != (tw, th):
                            raise AdapterError(f"{self.path.name}: J2K tile of size {im.size}, expected {(tw, th)}")
                        if APERIO_J2K[comp] == "YCbCr":
                            im = Image.merge("YCbCr", im.split()[:3])
                        block[ty * th:(ty + 1) * th, tx * tw:(tx + 1) * tw] = np.asarray(im.convert("RGB"))
                    j += 1
            bx0, by0 = tx0 * tw, ty0 * th
            out[cy0 - y:cy1 - y, cx0 - x:cx1 - x] = block[cy0 - by0:cy1 - by0, cx0 - bx0:cx1 - bx0]
            return out
        tags = {}
        for tag, e in t.items():
            if tag in TIFF_DROP_TAGS or e[0] in (13, 18) or tag in (324, 325):
                continue
            tiff_bytes(self.f, e)
            tags[tag] = e
        bw, bh = (tx1 - tx0 + 1) * tw, (ty1 - ty0 + 1) * th
        tags = dict(tags)
        tags[256] = [4, 1, struct.pack(self.bo + "I", bw), None]
        tags[257] = [4, 1, struct.pack(self.bo + "I", bh), None]
        tags.pop(270, None)                                     # the description (Aperio metadata) is not needed
        with Image.open(io.BytesIO(tiff_subset_bytes(self.bo, [(tags, tiles)]))) as im:
            block = np.asarray(im.convert("RGB"))
        bx0, by0 = tx0 * tw, ty0 * th
        out[cy0 - y:cy1 - y, cx0 - x:cx1 - x] = block[cy0 - by0:cy1 - by0, cx0 - bx0:cx1 - bx0]
        return out


# ---- extraction (both modes, one pass per slide) --------------------------------------------------------------------
def _params(entries: dict) -> dict:
    """Extraction parameters of both modes from the two registry entries (their hash is stored in each manifest)."""
    t, s = entries["catch_tumor_subtype"]["adapter_args"], entries["catch_tissue"]["adapter_args"]
    return {"version": EXTRACT_VERSION,
            "tumor": {"patch": t["patch"], "caps": t["caps"], "label_values": t["label_values"],
                      "prefix_subtype": t["prefix_subtype"]},
            "tissue": {"patch": s["patch"], "caps": s["caps"], "label_values": s["label_values"],
                       "mask_values": s["mask_values"]}}


def params_hash(p: dict) -> str:
    return hashlib.sha1(json.dumps(p, sort_keys=True).encode()).hexdigest()[:16]


def _overlap(a, b) -> float:
    """Intersection area / area of a (squares (x, y, s))."""
    iw = max(0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    ih = max(0, min(a[1] + a[2], b[1] + b[2]) - max(a[1], b[1]))
    return iw * ih / float(a[2] * a[2])


def _save(img: np.ndarray | Image.Image, path: Path, **kw) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.{os.getpid()}.tmp{path.suffix}")
    (img if isinstance(img, Image.Image) else Image.fromarray(img)).save(tmp, **kw)
    os.replace(tmp, path)


def extract_slide(svs: Path, raw: Path, params: dict, key: str = "catch") -> dict:
    """Cut both modes' patches of one official-train slide and write its manifest (module docstring)."""
    slide = svs.name
    stem = svs.stem
    sub = slide.split("_")[0]
    pt, ps = params["tumor"], params["tissue"]
    subtype = pt["prefix_subtype"].get(sub)
    if subtype is None:
        raise AdapterError(f"{slide}: unknown subtype prefix {sub!r}")
    (w0, h0), polys = read_polygons(raw / "CATCH.sqlite", slide)
    names = {n for n, _ in polys}
    known = set(pt["label_values"]) | set(ps["label_values"])
    if names - known:
        raise AdapterError(f"{slide}: unknown class names {sorted(names - known)}")
    tumor_names = {n for n, v in pt["label_values"].items() if v is not None}
    wrong = sorted(n for n in names & tumor_names if n != subtype)
    if wrong:
        raise AdapterError(f"{slide}: tumour polygons of {wrong}, but the file name says {subtype}")
    tif = TiledTiff(svs)
    stats: Counter = Counter()
    try:
        if (tif.w0, tif.h0) != (w0, h0):
            raise AdapterError(f"{slide}: level-0 size {(tif.w0, tif.h0)} != database {(w0, h0)}")
        mpp0 = tif.mpp or 0.25
        man = {"slide": slide, "stem": stem, "subtype": subtype, "level0": [w0, h0], "mpp0": mpp0,
               "bytes": svs.stat().st_size, "params_hash": params_hash(params), "tumor": [], "tissue": []}
        h = hashlib.sha256()
        with open(svs, "rb") as f:
            for block in iter(lambda: f.read(1 << 24), b""):
                h.update(block)
        man["sha256"] = h.hexdigest()
        # -- tumour patches
        tp, tc = pt["patch"], pt["caps"]
        size, ds = int(tp["size"]), int(tp["downsample"])
        ext = size * ds
        tvals = {subtype: 1}
        tpolys = [(n, p) for n, p in polys if n == subtype]
        rng = random.Random(f"{key}::{stem}::tumor")
        weights = [poly_area(p) for _, p in tpolys]
        kept_c, kept_b = [], []
        for _ in range(int(tc["attempts"])):
            if not tpolys or (len(kept_c) >= int(tc["max_per_slide"]) and len(kept_b) >= int(tc["max_boundary_per_slide"])):
                break
            _, p = rng.choices(tpolys, weights=weights)[0]
            pt_ = point_in(p, rng)
            if pt_ is None:
                continue
            x, y = int(min(max(0, pt_[0] - ext / 2), w0 - ext)), int(min(max(0, pt_[1] - ext / 2), h0 - ext))
            lm = label_map(polys, tvals, x, y, ds, size)
            frac = float((lm == 1).mean())
            box = (x, y, ext)
            if frac >= float(tp["min_class_frac"]):
                kind, kept = "class", kept_c
                if len(kept_c) >= int(tc["max_per_slide"]):
                    continue
            elif tp["boundary_frac"][0] <= frac <= tp["boundary_frac"][1]:
                kind, kept = "boundary", kept_b
                if len(kept_b) >= int(tc["max_boundary_per_slide"]):
                    continue
            else:
                stats["tumor_rejected:fraction"] += 1
                continue
            if any(_overlap(box, o) > float(tc["max_overlap"]) for o in kept):
                stats["tumor_rejected:overlap"] += 1
                continue
            kept.append(box)
            img = Image.fromarray(tif.region(0, x, y, ext, ext)).reduce(ds)
            rel = f"_derived/tumor/{stem}/{stem}_x{x}_y{y}_s{ext}"
            _save(img, raw / f"{rel}.jpg", format="JPEG", quality=95, subsampling=0)
            rec = {"kind": kind, "x": x, "y": y, "extent": ext, "image": f"{rel}.jpg", "tumor_frac": round(frac, 4),
                   "mpp": round(mpp0 * ds, 4)}
            if kind == "boundary":
                _save(lm, raw / f"{rel}_mask.png", format="PNG")
                rec["mask"] = f"{rel}_mask.png"
            man["tumor"].append(rec)
        # -- tissue patches
        sp, sc = ps["patch"], ps["caps"]
        size, ds = int(sp["size"]), int(sp["downsample"])
        ext = size * ds
        cls_val = {n: int(v) for v, n in ((int(k), n) for k, n in ps["mask_values"].items())}
        tissue = sorted({n for n, _ in polys if n in cls_val})
        rng = random.Random(f"{key}::{stem}::tissue")
        k_level = tif.level_for(ds)
        lds = tif.levels[k_level]["ds"]
        per_class: Counter = Counter()
        kept_t: list = []
        centres = []
        for n, p in polys:                                   # every Bone / Cartilage polygon once
            if n in sc["every_polygon_of"]:
                c = point_in(p, rng)
                if c:
                    centres.append((n, c))
        for _ in range(int(sc["attempts"])):
            if tissue:
                n = rng.choice(tissue)
                cand = [(m, p) for m, p in polys if m == n]
                _, p = rng.choices(cand, weights=[poly_area(q) for _, q in cand])[0]
                c = point_in(p, rng)
                if c:
                    centres.append((n, c))
        for n, (cx, cy) in centres:
            if per_class[n] >= int(sc["per_class_per_slide"]) and n not in sc["every_polygon_of"]:
                continue
            x, y = int(min(max(0, cx - ext / 2), w0 - ext)), int(min(max(0, cy - ext / 2), h0 - ext))
            box = (x, y, ext)
            if any(_overlap(box, o) > float(sc["max_overlap"]) for o in kept_t):
                stats["tissue_rejected:overlap"] += 1
                continue
            lm = label_map(polys, cls_val, x, y, ds, size)
            fr = {m: float((lm == v).mean()) for m, v in cls_val.items()}
            mask_cls = sorted(m for m, f_ in fr.items() if f_ >= float(sp["min_mask_frac"]))
            if not mask_cls:
                stats["tissue_rejected:no_class"] += 1
                continue
            top = max(fr, key=lambda m: (fr[m], m))
            label = top if fr[top] >= float(sp["min_class_frac"]) else None
            kept_t.append(box)
            per_class[n] += 1
            if abs(lds - ds) <= 0.02 * ds:
                img = Image.fromarray(tif.region(k_level, int(round(x / lds)), int(round(y / lds)), size, size))
            else:
                img = Image.fromarray(tif.region(0, x, y, ext, ext)).reduce(ds)
            rel = f"_derived/tissue/{stem}/{stem}_x{x}_y{y}_s{ext}"
            _save(img, raw / f"{rel}.jpg", format="JPEG", quality=95, subsampling=0)
            _save(lm, raw / f"{rel}_mask.png", format="PNG")
            man["tissue"].append({"x": x, "y": y, "extent": ext, "image": f"{rel}.jpg", "mask": f"{rel}_mask.png",
                                  "label": label, "mask_classes": mask_cls,
                                  "fractions": {m: round(f_, 4) for m, f_ in fr.items() if f_ > 0},
                                  "mpp": round(mpp0 * ds, 4)})
        man["stats"] = dict(stats)
        man["time"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    finally:
        tif.close()
    out = raw / "_derived" / "slides" / f"{stem}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f".{out.name}.tmp")
    tmp.write_text(json.dumps(man, indent=0))
    os.replace(tmp, out)
    return man


def slides_on_disk(raw: Path) -> dict[str, Path]:
    found = {}
    for p in sorted((raw / "_fetch").rglob("*.svs")) if (raw / "_fetch").exists() else []:
        if p.name in found:
            raise AdapterError(f"{p.name} is on disk twice")
        found[p.name] = p
    return found


def _extract_job(args) -> tuple[str, str | None]:
    svs, raw, params, delete = args
    try:
        man = extract_slide(Path(svs), Path(raw), params)
        if delete:
            Path(svs).unlink()
            p = Path(raw) / "_derived" / "slides" / f"{Path(svs).stem}.json"
            man["slide_deleted"] = time.strftime("%Y-%m-%dT%H:%M:%S")
            p.write_text(json.dumps(man, indent=0))
        return Path(svs).name, None
    except Exception as e:                                   # reported per slide; the slide stays on disk
        return Path(svs).name, f"{type(e).__name__}: {e}"


def extract_all(raw: Path, entries: dict, delete: bool = False, workers: int = 4) -> dict:
    assert_not_quarantined(raw)
    table = split_table(raw)
    params = _params(entries)
    jobs = []
    for name, path in slides_on_disk(raw).items():
        sp = table.get(name)
        if sp != "train":                                  # never fetched by fetch-batch; refuse to open anything else
            raise AdapterError(f"{name}: datasets.csv split {sp!r} is on disk; only official train slides may be")
        man = raw / "_derived" / "slides" / f"{Path(name).stem}.json"
        if man.exists() and json.loads(man.read_text()).get("params_hash") == params_hash(params):
            if delete:
                path.unlink()
                m = json.loads(man.read_text())
                m["slide_deleted"] = time.strftime("%Y-%m-%dT%H:%M:%S")
                man.write_text(json.dumps(m, indent=0))
            continue
        jobs.append((str(path), str(raw), params, delete))
    errors = {}
    done = 0
    with ProcessPoolExecutor(max(1, min(MAX_WORKERS, workers))) as ex:
        for name, err in ex.map(_extract_job, jobs):
            if err:
                errors[name] = err
            else:
                done += 1
    return {"extracted": done, "errors": errors}


# ---- staged fetch of official-train slides --------------------------------------------------------------------------
def fetch_batch(raw: Path, entries: dict, max_gb: float, listing: Path | None = None) -> dict:
    """Receive the next official-train slides (datasets.csv order; not yet extracted, not on disk) up to max_gb through
    data_engine.fetchers.aspera_fetch. The selection is exact file paths of training slides only."""
    from data_engine.download import check_budget
    from data_engine.fetchers import SERVICE_HOSTS, aspera_fetch, aspera_list
    from data_engine.registry.ledger import assert_dataset_approved, load_ledger
    from urllib.parse import urlparse
    ledger = load_ledger()
    for eid in ("catch_tumor_subtype", "catch_tissue"):
        assert_dataset_approved(eid, ledger, entries)
    link = [r["ref"] for r in entries["catch_tumor_subtype"]["source"]["download"] if r["method"] == "aspera"][0]
    if urlparse(link).netloc.lower() not in SERVICE_HOSTS["aspera"]:
        raise AdapterError("CATCH Faspex link is not on the aspera host allowlist")
    table = split_table(raw)
    listing = listing or raw / "_fetch" / "faspex750_listing.json"
    if not listing.exists():
        files = aspera_list(link, "/")
        listing.parent.mkdir(parents=True, exist_ok=True)
        listing.write_text(json.dumps([{"path": f["path"], "size": f.get("size")} for f in files], indent=0))
    sizes = {Path(f["path"]).name: (f["path"], int(f.get("size") or 0)) for f in json.loads(listing.read_text())}
    on_disk = slides_on_disk(raw)
    done = {p.stem for p in (raw / "_derived" / "slides").glob("*.json")} if (raw / "_derived" / "slides").exists() else set()
    sel, total = [], 0
    for slide, sp in table.items():
        if sp != "train" or Path(slide).stem in done or slide in on_disk:
            continue
        if slide not in sizes:
            raise AdapterError(f"{slide}: not in the package listing")
        path, size = sizes[slide]
        if not path.startswith(f"/{slide.split('_')[0]}/") or Path(path).name != slide:
            raise AdapterError(f"{slide}: unexpected package path {path}")
        if sel and total + size > max_gb * 1e9:
            break
        sel.append(path)
        total += size
    if not sel:
        return {"selected": 0}
    check_budget(total / 1e9)
    batches = sorted((raw / "_fetch" / "aspera").glob("batch_*")) if (raw / "_fetch" / "aspera").exists() else []
    dest = raw / "_fetch" / "aspera" / f"batch_{len(batches) + 1:03d}"
    t0 = time.time()
    got = aspera_fetch(link, dest, include=sel, roots=sorted({"/" + p.split("/")[1] for p in sel}),
                       max_bytes=total * 1.05 + 1e6)
    log = {"dataset_id": "catch_tumor_subtype", "group": "catch", "files": [{"ref": link, "method": "aspera",
           "batch": dest.name, "slides": [Path(p).name for p in sel], "bytes": total,
           "seconds": round(time.time() - t0)}], "human_actions": [], "skipped": [], "flags": [],
           "deferred": [] if _all_train_fetched(raw, table, extra={Path(p).stem for p in sel}) else
           [f"{link}: {sum(1 for s in table.values() if s == 'train') - len(done) - len(on_disk) - len(sel)} "
            "official-train slides left for later batches (catch fetch-batch)"]}
    with open(raw / "download_log.jsonl", "a") as f:
        f.write(json.dumps(log) + "\n")
    return {"selected": len(sel), "bytes": total, "received": len(got), "batch": dest.name}


def _all_train_fetched(raw: Path, table: dict, extra: set) -> bool:
    done = {p.stem for p in (raw / "_derived" / "slides").glob("*.json")} if (raw / "_derived" / "slides").exists() else set()
    have = done | {Path(n).stem for n in slides_on_disk(raw)} | extra
    return all(Path(s).stem in have for s, sp in table.items() if sp == "train")


# ---- adapter ---------------------------------------------------------------------------------------------------------
def iter_records(ctx: Context) -> Iterator[dict]:
    assert_not_quarantined(ctx.raw)
    a = ctx.args
    mode = a.get("mode")
    if mode not in MODES:
        raise AdapterError(f"unknown mode {mode!r} (one of {MODES})")
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    table = split_table(ctx.raw, a.get("split_table", "datasets.csv"))
    on_disk = slides_on_disk(ctx.raw)
    for name in on_disk:
        if table.get(name) != "train":
            raise AdapterError(f"{name}: datasets.csv split {table.get(name)!r} is on disk")
    from data_engine.registry.ledger import load_entries
    want_hash = None
    n_slides = 0
    for slide, sp in table.items():
        if not ctx.usable(sp):
            continue
        stem = Path(slide).stem
        man_path = ctx.raw / "_derived" / "slides" / f"{stem}.json"
        if not man_path.exists():
            ctx.stats["skip:slide_not_extracted"] += 1
            continue
        man = json.loads(man_path.read_text())
        if want_hash is None:
            want_hash = params_hash(_params(load_entries()))
        if man.get("params_hash") != want_hash:
            raise AdapterError(f"{man_path.name}: extracted with other parameters ({man.get('params_hash')} != {want_hash})")
        n_slides += 1
        rel_slide = f"{slide.split('_')[0]}/{slide}"
        g = ctx.group(rel_slide)
        if not re.fullmatch(r"(Histiocytoma|MCT|Melanoma|PNST|Plasmacytoma|SCC|Trichoblastoma)_\d{2}", g):
            raise AdapterError(f"group_from gave {g!r} for {slide}")
        if mode == "tumor_subtype":
            subtype = man["subtype"]
            if subtype not in natives:
                raise AdapterError(f"{slide}: subtype {subtype!r} not a registry native")
            for p in man["tumor"]:
                rel = f"{rel_slide}#x{p['x']}_y{p['y']}_s{p['extent']}"
                if p["kind"] == "class":
                    ctx.stats[f"records:class:{subtype}"] += 1
                    rec = ctx.record(ctx.raw / p["image"], rel, sp, group_override=g, labels=[subtype],
                                     size=[int(p["extent"]) // int(a["patch"]["downsample"])] * 2)
                else:
                    ctx.stats[f"records:mask:{subtype}"] += 1
                    rec = ctx.record(ctx.raw / p["image"], rel, sp, group_override=g, mask=str(ctx.raw / p["mask"]),
                                     mask_values={"1": subtype}, mask_labels=[subtype],
                                     size=[int(p["extent"]) // int(a["patch"]["downsample"])] * 2)
                rec.update(patch_kind=p["kind"], tumor_frac=p["tumor_frac"], mpp=p["mpp"], slide=slide)
                yield rec
        else:
            mv = {n: k for k, n in a["mask_values"].items()}
            for p in man["tissue"]:
                if p["label"] is not None and p["label"] not in natives:
                    raise AdapterError(f"{slide}: label {p['label']!r} not a registry native")
                rel = f"{rel_slide}#x{p['x']}_y{p['y']}_s{p['extent']}"
                labels = [p["label"]] if p["label"] else []
                ctx.stats[f"records:tissue:{p['label'] or 'mixed'}"] += 1
                rec = ctx.record(ctx.raw / p["image"], rel, sp, group_override=g, labels=labels,
                                 mask=str(ctx.raw / p["mask"]), mask_values={mv[m]: m for m in p["mask_classes"]},
                                 mask_labels=list(p["mask_classes"]),
                                 size=[int(p["extent"]) // int(a["patch"]["downsample"])] * 2)
                rec.update(mpp=p["mpp"], slide=slide, fractions=p["fractions"])
                yield rec
    ctx.stats["slides_used"] = n_slides
    if a.get("expected_slides") is not None and n_slides != int(a["expected_slides"]):
        raise AdapterError(f"{n_slides} extracted training slides, adapter_args.expected_slides is {a['expected_slides']}")


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="python -m data_engine.adapters.custom.catch")
    sub = ap.add_subparsers(dest="cmd", required=True)
    fb = sub.add_parser("fetch-batch")
    fb.add_argument("--max-gb", type=float, required=True)
    ex = sub.add_parser("extract")
    ex.add_argument("--delete-slides", action="store_true")
    ex.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(argv)
    from data_engine.download import raw_dir
    from data_engine.registry.ledger import load_entries
    entries = load_entries()
    raw = raw_dir(entries["catch_tumor_subtype"])
    if a.cmd == "fetch-batch":
        print(json.dumps(fetch_batch(raw, entries, a.max_gb)))
    else:
        print(json.dumps(extract_all(raw, entries, delete=a.delete_slides, workers=a.workers)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
