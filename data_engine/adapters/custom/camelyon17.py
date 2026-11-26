"""CAMELYON17 adapter (registry entry camelyon17_tumor, download_group camelyon17; CC0 1.0).

Layout (data_engine.download with fetch_config camelyon17.extract.tiff_levels; nothing of a slide is downloaded whole):
  /home/prachh/work/mmbu/raw/camelyon17/
    _downloads/patient_PPP_node_N.levels.tif   per training slide ref: the pyramid levels of the S3 object
               + .levels.json                  images/patient_PPP_node_N.tif downsampled at least 4x, received by HTTP range
                                               requests (fetchers.tiff_levels_fetch: original 512 px JPEG tiles and tags);
                                               frame k of the TIF = levels[k] of the JSON, which also keeps the level-0
                                               size, its resolution tags and (Philips files) level 0's XML description
    _downloads/stage_labels.csv                GigaDB training/stage_labels.csv: header 'patient,stage', CRLF; slide rows
                                               'patient_PPP_node_N.tif' (negative | itc | micro | macro) and patient rows
                                               'patient_PPP.zip' (pN stages, unused); 500 + 100 rows, patients 000-099
    _downloads/README.md, license.txt, checksums.md5   the bucket's README, CC0 licence and md5 list (not read here)
    _fetch/s3/patient_PPP_node_N.xml           50 ASAP XMLs (lesion annotations): PartOfGroup 'Tumor' polygons (649) and
                                               'Exclusion' polygons (1, patient_010_node_4), level-0 pixel coordinates
    _fetch/s3/patient_PPP_node_N_mask.tif      100 mask TIFFs (value 1 = automatically detected tissue, 2 = tumour)

Slides: the 100 level files. The artificial patient number PPP is parsed from the file name before anything is opened:
000-099 are official training slides; a file of a patient >= 100 (official test) on disk raises (none is a ref). The
roles come from file names and the stage table alone: annotated = a slide with an XML (stage must be itc, micro or
macro, else AdapterError); negative pool = a slide with a mask and no XML, whose stage must be 'negative' (another stage
is counted and the slide dropped). adapter_args.expected_slides {annotated, negative} is checked before any image is
read, so a partial raw copy raises. stage_labels.csv: any slide or patient row of a patient >= 100 raises (the file is
the training-only one); unknown row keys or stage values raise.

Geometry: level-0 pixel size mpp0 from the resolution tags (unit cm/inch) or, for Philips files (no resolution tags),
from the first DICOM_PIXEL_SPACING of level 0's XML (mm). A level's downsample is the nominal power of two 2^n when its
width lies between floor((level0 - tile) / 2^n) - 1 and the tile-padded ceil(level0 / 2^n / tile) * tile (Philips files
pad every level, level 0 included, to whole tiles, e.g. 3.962 by width for 4); otherwise the width ratio is used and counted
(frame_non_nominal_downsample). A patch of `size` px at `mpp` um/px is read from the coarsest kept level whose pixel size
is at most mpp (x 1.03): its level region of round(size * mpp / mpp_level) px is cut tile by tile (only the 512 px tiles
that intersect it are decoded, each wrapped into a one-tile TIFF for Pillow/libtiff, which handles JPEGTables and RGB or
YCbCr JPEG; sparse tiles of byte count 0 and the area outside the level are white) and resized to size px (Lanczos)
when the level is finer than mpp. Level-0 point (X, Y) maps to patch pixel ((X - X0) / s, (Y - Y0) / s) with
s = mpp / mpp0 level-0 px per patch px.

Tumour region = union of the 'Tumor' polygons minus the union of the 'Exclusion' polygons (pixel-centre even-odd fill
per polygon). Mask cross-check (every annotated slide; mask_agreement): our region against the mask TIFF's value 2 on
its finest page downsampled at least mask_check_downsample, inside the polygons' padded, merged bounding boxes (only
those mask tiles are decoded). The run stops (a coordinate or frame error) when the boundary-tolerant agreement (share
of each region within 1 px of the other) is below mask_check_min_agreement, or when the mask holds more than
mask_check_max_outside_px tumour pixels outside every polygon box (on its coarsest page >= mask_check_min_side px wide).
IoU is only counted in buckets: on small lesions it drops at coarse scales although the areas agree.

Records (per slide, seeded by '<download_group>::<slide>::<kind>'; within one kind, patch centres lie at least
min_center_dist patch px apart in x or y, so two patches of a kind overlap by at most half in each axis):
  tumor     annotated slides: up to sampling.tumor patches of patch.size px at patch.mpp, centres uniform over the
            tumour pixels of a slide map at map_downsample (area-weighted inside the region), kept when >= tumor_min_frac
            of the patch is tumour (measured at 1/4 resolution): labels [Tumor].
  mask      annotated slides: up to sampling.mask patches centred on random points of the Tumor outlines with
            mask_frac[0]..mask_frac[1] tumour: label map PNG (1 = Tumor), mask_values {'1': 'Tumor'}, and one box per
            8-connected component of >= min_area px (largest first, clipped to the patch); detection_ok false (components
            run past the border and isolated tumour cells are not annotated exhaustively); labels [].
  detection annotated slides of stage micro or macro: up to sampling.detection patches of detection_patch.size px at
            detection_patch.mpp centred on tumour components of the slide map (a random component whose map area
            reaches the ITC limit below, then a random pixel of it); the region is rasterized on the patch plus detection_margin px on each side, and the patch is
            kept only when every component reaching into it (a) has a part inside the patch of >= min_area px and of
            >= min_inside_fraction of its area within the context window (a sliver of a component crossing the border
            would be an ambiguous target) and (b) has an equivalent diameter of
            >= min_component_diameter_mm unless it reaches the context border (isolated-tumour-cell clusters are not
            annotated exhaustively), (c) has a box (clipped to the patch) of at most max_box_patch_fraction of the
            patch area (a patch inside one large lesion would be a single whole-patch box), and there are
            1..max_boxes components: boxes of every component, count, detection_ok true; labels [].
Every kind: a patch with more than black_max_frac near-black pixels (all channels <= 10; unscanned areas that converted
slides store as black tiles) is rejected after reading (counted as <kind>_rejected:black_area).
  negative  negative-pool slides: up to sampling.negative patches of patch.size px at patch.mpp, centres uniform over the
            tissue pixels (value >= 1) of the mask TIFF's coarsest page wider than mask_check_min_side px, kept when the
            patch is at least tissue_min_frac tissue by its own HSV-saturation threshold (tissue_min_saturation, 3 x 3
            opening, at 1/4 resolution); a negative slide whose mask holds value 2 raises: labels [negative].
Written once: <raw>/_derived/patches/<slide>/<slide>_x<X0>_y<Y0>_<mpp>.jpg (level-0 top-left corner; JPEG q95 4:4:4)
and, for mask records, <same stem>_mask.png. Extra fields: kind, slide, stage, centre (center_<PPP // 20>), mpp,
level_mpp, patch_box_level0, tumor_fraction / tissue_fraction.

Groups and holdout: group = artificial patient 'patient_PPP' (adapter_args.group_from on the level file's relpath must
give it, else AdapterError); core's group hash keyed by the download group (no official validation split).
"""
from __future__ import annotations

import csv
import io
import json
import math
import os
import random
import re
import struct
import xml.etree.ElementTree as ET
from collections import Counter, OrderedDict
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image
from scipy import ndimage

from data_engine.adapters.core import AdapterError, Context
from data_engine.guard import assert_not_quarantined

SLIDE = re.compile(r"^patient_(?P<p>\d{3})_node_(?P<n>\d)$")
SLIDE_ROW = re.compile(r"^patient_(?P<p>\d{3})_node_\d\.tif$")
PATIENT_ROW = re.compile(r"^patient_(?P<p>\d{3})\.zip$")
STAGES = {"negative", "itc", "micro", "macro"}
EIGHT = np.ones((3, 3), dtype=bool)
TEST_FROM = 100                      # artificial patients 100-199 are the official test set


# ---- tables and annotations -------------------------------------------------------------------------------------------
def patient_number(stem: str) -> int:
    m = SLIDE.match(stem)
    if not m:
        raise AdapterError(f"not a CAMELYON17 slide name: {stem!r}")
    return int(m["p"])


def read_stages(path: Path) -> dict[str, str]:
    """{slide stem: stage} of the training stage table; a row of a patient >= 100, an unknown row key or an unknown
    stage raises (the table must be the training-only file)."""
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    if not rows or [c.strip() for c in rows[0]] != ["patient", "stage"]:
        raise AdapterError(f"{path.name}: header {rows[0] if rows else None!r}, expected ['patient', 'stage']")
    out = {}
    for row in rows[1:]:
        if not row:
            continue
        key, stage = row[0].strip(), row[1].strip()
        m = SLIDE_ROW.match(key) or PATIENT_ROW.match(key)
        if not m:
            raise AdapterError(f"{path.name}: unexpected row key {key!r}")
        if int(m["p"]) >= TEST_FROM:
            raise AdapterError(f"{path.name}: row of official test patient {key!r}")
        if SLIDE_ROW.match(key):
            if stage not in STAGES:
                raise AdapterError(f"{path.name}: unknown stage {stage!r} for {key}")
            out[key.removesuffix(".tif")] = stage
    return out


def read_asap(path: Path) -> list[tuple[str, list[tuple[float, float]]]]:
    """[(PartOfGroup, [(x, y), ...] in Order)] of the annotations of an ASAP XML, in file order."""
    out = []
    for a in ET.parse(path).getroot().iter("Annotation"):
        coords = sorted(a.iter("Coordinate"), key=lambda c: int(c.get("Order", "0")))
        out.append((a.get("PartOfGroup"),
                    [(float(c.get("X").replace(",", ".")), float(c.get("Y").replace(",", "."))) for c in coords]))
    return out


def lesion_polygons(path: Path, xml_groups: dict) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """(tumour polygons, exclusion polygons) in level-0 px; adapter_args.xml_groups maps each PartOfGroup to 'tumor' or
    'exclusion'; any other group raises."""
    tumor, excl = [], []
    for group, pts in read_asap(path):
        role = xml_groups.get(group)
        if role not in ("tumor", "exclusion"):
            raise AdapterError(f"{path.name}: annotation group {group!r} not in adapter_args.xml_groups")
        if len(pts) >= 3:
            (tumor if role == "tumor" else excl).append(np.asarray(pts, dtype=np.float64))
    return tumor, excl


# ---- rasterization ------------------------------------------------------------------------------------------------------
def fill_polygon(pts: np.ndarray, w: int, h: int) -> np.ndarray:
    """Even-odd fill of one polygon (vertices in view pixel units) on a w x h view: pixel (r, c) is True when its centre
    (c + 0.5, r + 0.5) lies inside (rows crossed half-open, so a vertex counts once)."""
    out = np.zeros((h, w), dtype=bool)
    if len(pts) < 3 or w <= 0 or h <= 0:
        return out
    e = np.concatenate([pts, np.roll(pts, -1, axis=0)], axis=1)
    e = e[e[:, 1] != e[:, 3]]
    if not len(e):
        return out
    ymin, ymax = np.minimum(e[:, 1], e[:, 3]), np.maximum(e[:, 1], e[:, 3])
    r0 = np.clip(np.ceil(ymin - 0.5), 0, h).astype(np.int64)
    r1 = np.clip(np.ceil(ymax - 0.5), 0, h).astype(np.int64)
    n = np.maximum(r1 - r0, 0)
    if not n.sum():
        return out
    idx = np.repeat(np.arange(len(e)), n)
    rows = np.repeat(r0, n) + (np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n))
    xa, ya, xb, yb = e[idx, 0], e[idx, 1], e[idx, 2], e[idx, 3]
    x = xa + (rows + 0.5 - ya) * (xb - xa) / (yb - ya)
    cols = np.clip(np.ceil(x - 0.5), 0, w).astype(np.int64)
    toggles = np.bincount(rows * (w + 1) + cols, minlength=h * (w + 1)).reshape(h, w + 1)
    return (np.cumsum(toggles, axis=1)[:, :w] & 1).astype(bool)


def _union(polys: list[np.ndarray], scale: float, x0: float, y0: float, w: int, h: int) -> np.ndarray:
    """Union of the polygons' fills; each polygon is filled only inside its own bounding box (integer offsets, so the
    pixel-centre rule is unchanged)."""
    out = np.zeros((h, w), dtype=bool)
    for pts in polys:
        q = pts / scale - np.array([x0, y0])
        c0, r0 = max(0, int(math.floor(q[:, 0].min()))), max(0, int(math.floor(q[:, 1].min())))
        c1, r1 = min(w, int(math.ceil(q[:, 0].max())) + 1), min(h, int(math.ceil(q[:, 1].max())) + 1)
        if c1 <= c0 or r1 <= r0:
            continue
        out[r0:r1, c0:c1] |= fill_polygon(q - np.array([c0, r0]), c1 - c0, r1 - r0)
    return out


def tumor_region(tumor: list[np.ndarray], excl: list[np.ndarray], scale: float, x0: float, y0: float, w: int,
                 h: int) -> np.ndarray:
    """Tumour minus exclusion on a w x h view whose top-left pixel is (x0, y0) at 1/scale of level 0 (level-0 point
    (X, Y) -> view (X / scale - x0, Y / scale - y0))."""
    region = _union(tumor, scale, x0, y0, w, h)
    if excl and region.any():
        region &= ~_union(excl, scale, x0, y0, w, h)
    return region


def black_fraction(rgb: np.ndarray, level: int = 10) -> float:
    """Share of near-black pixels (every channel <= level): unscanned areas that some converted slides store as black
    tiles, never H&E tissue."""
    return float((rgb[::2, ::2].max(axis=2) <= level).mean())


def tissue_fraction(rgb: np.ndarray, min_saturation: float) -> float:
    """Share of tissue pixels: HSV saturation above min_saturation (H&E is saturated, glass grey-white), 3 x 3 opening."""
    a = rgb.astype(np.float32)
    mx, mn = a.max(axis=2), a.min(axis=2)
    sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1), 0)
    return float(ndimage.binary_opening(sat > min_saturation, structure=np.ones((3, 3), bool)).mean())


# ---- pyramid level files ------------------------------------------------------------------------------------------------
def nominal_downsample(w0: int, w: int, tile: int) -> float | None:
    """2^n when a level of width w is level 0 (width w0) reduced by 2^n, floored or padded up to whole tiles; else None.
    Philips files pad level 0 as well (its true width lies within one tile below w0), so a level may also be up to one
    tile narrower than w0 / 2^n (patient_089_node_3: level 0 152,064 px, level 3 18,944 px, 8x)."""
    if w <= 0:
        return None
    r = math.log2(w0 / w)
    for n in sorted({2 ** math.floor(r), 2 ** math.ceil(r)}, key=lambda v: abs(math.log2(v) - r)):
        if math.floor((w0 - tile) / n) - 1 <= w <= math.ceil(w0 / n / tile) * tile:
            return float(n)
    return None


def mpp_from_meta(meta: dict) -> float | None:
    """Level-0 um/px from the resolution tags (unit 3 = cm, 2 = inch) or a Philips XML's first DICOM_PIXEL_SPACING."""
    res = meta.get("level0_resolution") or {}
    per_unit = {2: 25400.0, 3: 10000.0}.get(res.get("resolution_unit"))
    if per_unit and res.get("x_resolution"):
        return per_unit / float(res["x_resolution"])
    m = re.search(r'Name="DICOM_PIXEL_SPACING"[^>]*>\s*"?([0-9.eE+-]+)"?', meta.get("level0_description") or "")
    return float(m.group(1)) * 1000.0 if m else None


class Pyramid:
    """The kept levels of one slide (.levels.tif + .levels.json) with tile-level random access."""

    def __init__(self, path: Path, cache_tiles: int = 256):
        from data_engine.fetchers import tiff_bytes, tiff_ifds, tiff_ints
        self.path = path
        self.meta = json.loads(path.with_name(path.name.removesuffix(".tif") + ".json").read_text())
        self.w0, self.h0 = self.meta["level0"]
        self.mpp0 = mpp_from_meta(self.meta)
        self.frames, self.non_nominal = [], 0
        with open(path, "rb") as f:
            self.bo, ifds = tiff_ifds(f)
            if len(ifds) != len(self.meta["levels"]):
                raise AdapterError(f"{path.name}: {len(ifds)} frames, the JSON lists {len(self.meta['levels'])} levels")
            for t, lv in zip(ifds, self.meta["levels"]):
                for tag, e in t.items():
                    if tag not in (324, 325):
                        tiff_bytes(f, e)
                w, h = tiff_ints(f, self.bo, t[256])[0], tiff_ints(f, self.bo, t[257])[0]
                tw, th = tiff_ints(f, self.bo, t[322])[0], tiff_ints(f, self.bo, t[323])[0]
                if [w, h] != list(lv["size"]):
                    raise AdapterError(f"{path.name}: frame size {w} x {h} differs from the JSON {lv['size']}")
                ds = nominal_downsample(self.w0, w, tw)
                if ds is None:
                    ds, self.non_nominal = self.w0 / w, self.non_nominal + 1
                self.frames.append({"tags": t, "w": w, "h": h, "tw": tw, "th": th, "ds": ds,
                                    "offs": tiff_ints(f, self.bo, t[324]), "cnts": tiff_ints(f, self.bo, t[325])})
        self._tiles: OrderedDict = OrderedDict()
        self._cache = cache_tiles

    def level_mpp(self, k: int) -> float:
        return self.mpp0 * self.frames[k]["ds"]

    def pick(self, mpp: float) -> int:
        """The coarsest kept level whose pixel size is at most mpp (3% tolerance)."""
        ok = [k for k in range(len(self.frames)) if self.level_mpp(k) <= mpp * 1.03]
        if not ok:
            raise AdapterError(f"{self.path.name}: no kept level at {mpp} um/px or finer (finest {self.level_mpp(0):.3f})")
        return max(ok, key=lambda k: self.frames[k]["ds"])

    def tile(self, k: int, i: int) -> np.ndarray | None:
        from data_engine.fetchers import tiff_subset_bytes
        key = (k, i)
        if key in self._tiles:
            self._tiles.move_to_end(key)
            return self._tiles[key]
        fr = self.frames[k]
        arr = None
        if fr["cnts"][i]:
            with open(self.path, "rb") as f:
                f.seek(fr["offs"][i])
                data = f.read(fr["cnts"][i])
            tags = dict(fr["tags"])
            tags[256] = [4, 1, struct.pack(self.bo + "I", fr["tw"]), None]
            tags[257] = [4, 1, struct.pack(self.bo + "I", fr["th"]), None]
            with Image.open(io.BytesIO(tiff_subset_bytes(self.bo, [(tags, [data])]))) as im:
                arr = np.asarray(im.convert("RGB"))
        self._tiles[key] = arr
        if len(self._tiles) > self._cache:
            self._tiles.popitem(last=False)
        return arr

    def region(self, k: int, x: int, y: int, w: int, h: int) -> np.ndarray:
        """w x h RGB pixels of level k from (x, y); outside the level and sparse tiles are white."""
        fr = self.frames[k]
        tw, th = fr["tw"], fr["th"]
        nx = -(-fr["w"] // tw)
        out = np.full((h, w, 3), 255, np.uint8)
        x0, y0, x1, y1 = max(0, x), max(0, y), min(fr["w"], x + w), min(fr["h"], y + h)
        for ty in range(y0 // th, (y1 - 1) // th + 1 if y1 > y0 else 0):
            for tx in range(x0 // tw, (x1 - 1) // tw + 1 if x1 > x0 else 0):
                t = self.tile(k, ty * nx + tx)
                if t is None:
                    continue
                ax0, ay0 = max(x0, tx * tw), max(y0, ty * th)
                ax1, ay1 = min(x1, (tx + 1) * tw), min(y1, (ty + 1) * th)
                out[ay0 - y:ay1 - y, ax0 - x:ax1 - x] = t[ay0 - ty * th:ay1 - ty * th, ax0 - tx * tw:ax1 - tx * tw]
        return out

    def read(self, x0: float, y0: float, size: int, mpp: float) -> tuple[np.ndarray, float]:
        """(size x size RGB patch at mpp um/px whose top-left is level-0 (x0, y0), pixel size of the level read)."""
        k = self.pick(mpp)
        lm, ds = self.level_mpp(k), self.frames[k]["ds"]
        n = max(1, int(round(size * mpp / lm)))
        arr = self.region(k, int(round(x0 / ds)), int(round(y0 / ds)), n, n)
        if n != size:
            arr = np.asarray(Image.fromarray(arr).resize((size, size), Image.LANCZOS))
        return arr, lm


# ---- mask TIFFs ---------------------------------------------------------------------------------------------------------
def _lzw_decode(data: bytes) -> bytes:
    """TIFF LZW (MSB-first codes, early change)."""
    out = bytearray()
    table = [bytes([i]) for i in range(256)] + [b"", b""]
    nbits, pos, prev, total = 9, 0, None, len(data) * 8
    while pos + nbits <= total:
        v = int.from_bytes(data[pos // 8:pos // 8 + 3].ljust(3, b"\0"), "big")
        code = (v >> (24 - nbits - pos % 8)) & ((1 << nbits) - 1)
        pos += nbits
        if code == 256:
            table, nbits, prev = table[:258], 9, None
            continue
        if code == 257:
            break
        if prev is None:
            entry = table[code]
        elif code < len(table):
            entry = table[code]
            table.append(prev + entry[:1])
        else:
            entry = prev + prev[:1]
            table.append(entry)
        out += entry
        prev = entry
        if len(table) + 1 >= (1 << nbits) and nbits < 12:
            nbits += 1
    return bytes(out)


def mask_pages(path: Path) -> list[tuple[int, int]]:
    from data_engine.fetchers import tiff_ifds, tiff_ints
    with open(path, "rb") as f:
        bo, ifds = tiff_ifds(f)
        return [(tiff_ints(f, bo, t[256])[0], tiff_ints(f, bo, t[257])[0]) for t in ifds]


def read_mask_page(path: Path, page: int, box: tuple[int, int, int, int] | None = None) -> np.ndarray:
    """One page of an 8-bit single-channel TIFF (tiled or stripped; uncompressed, LZW or Deflate, no predictor) as an
    H x W uint8 array, or only its box (x0, y0, x1, y1) when given (only the blocks that intersect it are decoded);
    sparse tiles (byte count 0) are 0."""
    import zlib
    from data_engine.fetchers import tiff_ifds, tiff_ints
    with open(path, "rb") as f:
        bo, ifds = tiff_ifds(f)
        t = ifds[page]

        def one(tag, default=None):
            return tiff_ints(f, bo, t[tag])[0] if tag in t else default
        w, h = one(256), one(257)
        comp, bits, spp, pred = one(259, 1), one(258, 8), one(277, 1), one(317, 1)
        if comp not in (1, 5, 8, 32946) or bits != 8 or spp != 1 or pred != 1:
            raise AdapterError(f"{path.name} page {page}: not an 8-bit single-channel raw/LZW/Deflate TIFF")
        tiled = 322 in t
        if tiled:
            bw, bh = one(322), one(323)
            offs, cnts = tiff_ints(f, bo, t[324]), tiff_ints(f, bo, t[325])
        else:
            bw, bh = w, one(278, h)
            offs, cnts = tiff_ints(f, bo, t[273]), tiff_ints(f, bo, t[279])
        nx = -(-w // bw)
        out = np.zeros((-(-h // bh) * bh, nx * bw), np.uint8)
        x0, y0, x1, y1 = box or (0, 0, w, h)
        for i, (o, c) in enumerate(zip(offs, cnts)):
            by, bx = divmod(i, nx) if tiled else (i, 0)
            if not c or (bx + 1) * bw <= x0 or bx * bw >= x1 or (by + 1) * bh <= y0 or by * bh >= y1:
                continue
            f.seek(o)
            raw = f.read(c)
            raw = _lzw_decode(raw) if comp == 5 else zlib.decompress(raw) if comp in (8, 32946) else raw
            out[by * bh:(by + 1) * bh, bx * bw:(bx + 1) * bw] = \
                np.frombuffer(raw[:bw * bh].ljust(bw * bh, b"\0"), np.uint8).reshape(bh, bw)
    return out[:h, :w] if box is None else out[y0:y1, x0:x1]


def coarse_mask(path: Path, w0: int, min_side: int) -> tuple[np.ndarray, float]:
    """(page, level-0 px per page px) of the mask TIFF's coarsest page at least min_side px wide (scale from widths)."""
    pages = mask_pages(path)
    ok = [i for i, (w, _) in enumerate(pages) if w >= min_side]
    if not ok:
        raise AdapterError(f"{path.name}: no mask page at least {min_side} px wide ({pages})")
    i = min(ok, key=lambda j: pages[j][0])
    return read_mask_page(path, i), w0 / pages[i][0]


def polygon_boxes(polys: list[np.ndarray], ds: float, pad: int, w: int, h: int) -> list[tuple[int, int, int, int]]:
    """Bounding boxes (x0, y0, x1, y1) of the polygons on a w x h page at downsample ds, padded by pad px, clipped, with
    overlapping boxes merged (so no pixel is counted twice)."""
    boxes = []
    for pts in polys:
        lo, hi = pts.min(axis=0) / ds, pts.max(axis=0) / ds
        boxes.append([max(0, int(lo[0]) - pad), max(0, int(lo[1]) - pad), min(w, int(math.ceil(hi[0])) + pad),
                      min(h, int(math.ceil(hi[1])) + pad)])
    merged = True
    while merged:
        merged, out = False, []
        for b in boxes:
            for o in out:
                if b[0] < o[2] and o[0] < b[2] and b[1] < o[3] and o[1] < b[3]:
                    o[:] = [min(o[0], b[0]), min(o[1], b[1]), max(o[2], b[2]), max(o[3], b[3])]
                    merged = True
                    break
            else:
                out.append(b)
        boxes = out
    return [tuple(b) for b in boxes if b[2] > b[0] and b[3] > b[1]]


def mask_agreement(path: Path, w0: int, tumor: list[np.ndarray], excl: list[np.ndarray], target_ds: float,
                   max_px: int, coarse_side: int, pad: int = 8) -> dict:
    """Our tumour region against the mask's value 2 on the finest mask page with downsample >= target_ds, inside the
    polygons' padded, merged bounding boxes (only those mask tiles are decoded; a box above max_px pixels raises): IoU,
    and the boundary-tolerant agreement min(share of ours within 1 px of theirs, share of theirs within 1 px of ours),
    which small lesions keep near 1 where IoU drops. 'outside' counts value-2 pixels of the coarsest page >= coarse_side
    px wide outside every padded polygon box: tumour in the mask without a polygon."""
    pages = mask_pages(path)
    fine = [i for i in range(len(pages)) if w0 / pages[i][0] >= 0.98 * target_ds]
    if not fine:
        raise AdapterError(f"{path.name}: no mask page at downsample >= {target_ds}")
    i = max(fine, key=lambda j: pages[j][0])
    ds = w0 / pages[i][0]
    n = {"inter": 0, "union": 0, "ours": 0, "theirs": 0, "a": 0, "b": 0}
    for x0, y0, x1, y1 in polygon_boxes(tumor, ds, pad, *pages[i]):
        if (x1 - x0) * (y1 - y0) > max_px:
            raise AdapterError(f"{path.name}: polygon box of {(x1 - x0) * (y1 - y0)} px above mask_check_max_px")
        theirs = read_mask_page(path, i, (x0, y0, x1, y1)) == 2
        ours = tumor_region(tumor, excl, ds, x0, y0, x1 - x0, y1 - y0)
        n["inter"] += int((ours & theirs).sum())
        n["union"] += int((ours | theirs).sum())
        n["ours"] += int(ours.sum())
        n["theirs"] += int(theirs.sum())
        n["a"] += int((ours & ndimage.binary_dilation(theirs)).sum())
        n["b"] += int((theirs & ndimage.binary_dilation(ours)).sum())
    page, cs = coarse_mask(path, w0, coarse_side)
    inside = np.zeros(page.shape, bool)
    for x0, y0, x1, y1 in polygon_boxes(tumor, cs, pad, page.shape[1], page.shape[0]):
        inside[y0:y1, x0:x1] = True
    agreement = min(n["a"] / max(1, n["ours"]), n["b"] / max(1, n["theirs"])) if n["ours"] or n["theirs"] else 1.0
    return {"page_downsample": ds, "iou": n["inter"] / n["union"] if n["union"] else 1.0, "agreement": agreement,
            "ours": n["ours"], "theirs": n["theirs"], "outside": int(((page == 2) & ~inside).sum())}


# ---- helpers ------------------------------------------------------------------------------------------------------------
def save_once(img: Image.Image, path: Path, **kw) -> bool:
    if path.exists():
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.{os.getpid()}.tmp{path.suffix}")
    img.save(tmp, **kw)
    os.replace(tmp, path)
    return True


def write_if_changed(arr: np.ndarray, path: Path) -> None:
    if path.exists():
        with Image.open(path) as im:
            if np.array_equal(np.asarray(im), arr):
                return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.{os.getpid()}.tmp.png")
    Image.fromarray(arr.astype(np.uint8)).save(tmp, format="PNG")
    os.replace(tmp, path)


def outline_points(polys: list[np.ndarray], rng: random.Random, n: int) -> list[tuple[float, float]]:
    """n points uniformly along the polygon outlines (level-0 px)."""
    segs = np.concatenate([np.concatenate([p, np.roll(p, -1, axis=0)], axis=1) for p in polys]) if polys else np.zeros((0, 4))
    if not len(segs):
        return []
    lengths = np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1])
    cum = np.cumsum(lengths)
    if cum[-1] <= 0:
        return []
    out = []
    for _ in range(n):
        r = rng.random() * cum[-1]
        i = min(int(np.searchsorted(cum, r)), len(segs) - 1)
        t = (r - (cum[i] - lengths[i])) / lengths[i] if lengths[i] else 0.0
        out.append((segs[i, 0] + t * (segs[i, 2] - segs[i, 0]), segs[i, 1] + t * (segs[i, 3] - segs[i, 1])))
    return out


def far_enough(c: tuple[float, float], taken: list[tuple[float, float]], d: float) -> bool:
    return all(abs(c[0] - o[0]) >= d or abs(c[1] - o[1]) >= d for o in taken)


def drop_specks(region: np.ndarray, min_area: int) -> np.ndarray:
    """The region without its 8-connected components smaller than min_area px."""
    lab, n = ndimage.label(region, structure=EIGHT)
    if not n:
        return region.copy()
    areas = np.bincount(lab.ravel())
    areas[0] = 0
    return (areas >= min_area)[lab] & (lab > 0)


def components_with_boxes(region: np.ndarray, min_area: int) -> list[list[float]]:
    """Boxes [x, y, w, h] of the 8-connected components of >= min_area px, largest first."""
    lab, n = ndimage.label(region, structure=EIGHT)
    if not n:
        return []
    areas = np.bincount(lab.ravel())
    areas[0] = 0
    out = []
    for i, sl in sorted(enumerate(ndimage.find_objects(lab), start=1), key=lambda t: (-areas[t[0]], t[0])):
        if areas[i] >= min_area:
            ys, xs = sl
            out.append([float(xs.start), float(ys.start), float(xs.stop - xs.start), float(ys.stop - ys.start)])
    return out


def detection_fields(ctx_region: np.ndarray, margin: int, size: int, mpp: float, p: dict) -> tuple[list, str | None]:
    """(boxes, None) of a detection patch, or ([], reason). ctx_region = tumour on the patch plus `margin` px each side."""
    lab, n = ndimage.label(ctx_region, structure=EIGHT)
    inner = lab[margin:margin + size, margin:margin + size]
    ids = np.unique(inner)
    ids = ids[ids > 0]
    if not len(ids):
        return [], "no_component"
    if len(ids) > p["max_boxes"]:
        return [], "too_many_components"
    areas = np.bincount(lab.ravel())
    slices = ndimage.find_objects(lab)
    inner_areas = np.bincount(inner.ravel(), minlength=len(areas))
    min_px = math.pi * (p["min_component_diameter_mm"] * 1000 / 2) ** 2 / mpp ** 2
    H, W = ctx_region.shape
    boxes = []
    for i in ids:
        ys, xs = slices[i - 1]
        at_border = ys.start == 0 or xs.start == 0 or ys.stop == H or xs.stop == W
        if not at_border and areas[i] < min_px:
            return [], "small_component"
        if inner_areas[i] < p["min_area"] or inner_areas[i] < p.get("min_inside_frac", 0.0) * areas[i]:
            return [], "border_sliver"            # (most of) the component lies outside the patch: an ambiguous target
        rows, cols = np.nonzero(inner == i)
        if (rows.max() - rows.min() + 1) * (cols.max() - cols.min() + 1) > p.get("max_box_frac", 1.0) * size * size:
            return [], "box_covers_patch"
        boxes.append((int(inner_areas[i]), [float(cols.min()), float(rows.min()), float(cols.max() - cols.min() + 1),
                                            float(rows.max() - rows.min() + 1)]))
    boxes.sort(key=lambda t: (-t[0], t[1]))
    return [b for _, b in boxes], None


def _params(a: dict) -> dict:
    s, pt, dp = a.get("sampling") or {}, a.get("patch") or {}, a.get("detection_patch") or {}
    return {"size": int(pt.get("size", 1024)), "mpp": float(pt.get("mpp", 1.0)),
            "det_size": int(dp.get("size", 1024)), "det_mpp": float(dp.get("mpp", 2.0)),
            "n_tumor": int(s.get("tumor", 40)), "n_mask": int(s.get("mask", 20)), "n_det": int(s.get("detection", 10)),
            "n_neg": int(s.get("negative", 40)), "attempts": int(s.get("attempts", 200)),
            "neg_attempts": int(s.get("negative_attempts", 120)),
            "tumor_min_frac": float(a.get("tumor_min_frac", 0.5)), "mask_frac": [float(x) for x in a.get("mask_frac", [0.05, 0.95])],
            "tissue_min_frac": float(a.get("tissue_min_frac", 0.5)),
            "min_saturation": float(a.get("tissue_min_saturation", 0.07)),
            "min_area": int(a.get("min_area", 400)), "min_component_diameter_mm": float(a.get("min_component_diameter_mm", 0.2)),
            "max_boxes": int(a.get("max_boxes", 10)), "margin": int(a.get("detection_margin", 256)),
            "min_center_dist": float(a.get("min_center_dist", 512)), "map_ds": float(a.get("map_downsample", 32)),
            "mask_min_side": int(a.get("mask_check_min_side", 2000)), "mask_ds": float(a.get("mask_check_downsample", 8)),
            "mask_max_px": int(a.get("mask_check_max_px", 40_000_000)),
            "mask_min_agreement": float(a.get("mask_check_min_agreement", 0.95)),
            "mask_max_outside": int(a.get("mask_check_max_outside_px", 0)),
            "black_max_frac": float(a.get("black_max_frac", 0.01)),
            "max_box_frac": float(a.get("max_box_patch_fraction", 0.5)),
            "min_inside_frac": float(a.get("min_inside_fraction", 0.5)),
            "jpeg_quality": int(a.get("jpeg_quality", 95))}


# ---- adapter ------------------------------------------------------------------------------------------------------------
def slide_table(ctx: Context) -> tuple[list[dict], dict[str, str]]:
    """The training slides with their role, decided from file names and the stage table before any image is read."""
    a = ctx.args
    raw = ctx.raw
    stages = read_stages(raw / a["stages_table"])
    xml_dir, mask_dir = raw / a["xml_root"], raw / a["masks_root"]
    slides = []
    for lpath in sorted((raw / a["slides_root"]).glob("*.levels.tif")):
        stem = lpath.name.removesuffix(".levels.tif")
        p = patient_number(stem)
        rel = lpath.relative_to(raw).as_posix()
        if p >= TEST_FROM:
            raise AdapterError(f"official test slide on disk: {rel}")
        split = "train"
        if not ctx.usable(split):
            continue
        xml, mask = xml_dir / f"{stem}.xml", mask_dir / f"{stem}_mask.tif"
        stage = stages.get(stem)
        if stage is None:
            raise AdapterError(f"{stem}: not in {a['stages_table']}")
        if xml.exists():
            if stage == "negative":
                raise AdapterError(f"{stem}: annotated slide with stage 'negative'")
            role = "annotated"
        elif mask.exists():
            if stage != "negative":
                ctx.stats[f"skip:negative_pool_stage:{stage}"] += 1
                continue
            role = "negative"
        else:
            ctx.stats["skip:slide_without_xml_or_mask"] += 1
            continue
        slides.append({"stem": stem, "path": lpath, "rel": rel, "split": split, "role": role, "stage": stage,
                       "xml": xml, "mask": mask, "patient": p})
    want = a.get("expected_slides") or {}
    for role in ("annotated", "negative"):
        got = sum(s["role"] == role for s in slides)
        if role in want and got != int(want[role]):
            raise AdapterError(f"{got} {role} slides on disk, adapter_args.expected_slides.{role} is {want[role]}: "
                               "partial or changed raw copy")
    return slides, stages


def iter_records(ctx: Context) -> Iterator[dict]:
    assert_not_quarantined(ctx.raw)
    a = ctx.args
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    lv = {str(k): v for k, v in (a.get("label_values") or {}).items()}
    if set(lv.values()) != natives or set(lv) != {"Tumor", "negative"}:
        raise AdapterError("label_values must map 'Tumor' and 'negative' to exactly the registry natives")
    tumor_native, negative_native = lv["Tumor"], lv["negative"]
    p = _params(a)
    key = (ctx.entry.get("source") or {}).get("download_group") or ctx.entry["id"]
    out_root = ctx.raw / "_derived" / "patches"
    slides, _ = slide_table(ctx)
    for s in slides:
        g = ctx.group(s["rel"])
        if g != f"patient_{s['patient']:03d}":
            raise AdapterError(f"group_from gave {g!r} for {s['rel']}, expected patient_{s['patient']:03d}")
        pyr = Pyramid(s["path"])
        if pyr.mpp0 is None or not 0.2 <= pyr.mpp0 <= 0.3:
            raise AdapterError(f"{s['stem']}: level-0 pixel size {pyr.mpp0} um outside 0.2-0.3")
        ctx.stats["frame_non_nominal_downsample"] += pyr.non_nominal
        ctx.stats[f"slides:{s['role']}"] += 1
        base = {"slide": s["stem"], "stage": s["stage"], "centre": f"center_{s['patient'] // 20}"}
        if s["role"] == "annotated":
            yield from _annotated(ctx, s, pyr, p, key, out_root, g, base, tumor_native)
        else:
            yield from _negative(ctx, s, pyr, p, key, out_root, g, base, negative_native)


def _patch_record(ctx: Context, s: dict, kind: str, x0: float, y0: float, size: int, mpp: float, arr: np.ndarray,
                  lm: float, mpp0: float, g: str, base: dict, out_root: Path, p: dict, extra: dict, **fields) -> dict:
    """Write the patch once and return its record (level-0 top-left (x0, y0); lm = pixel size of the level read)."""
    X, Y = int(round(x0)), int(round(y0))
    name = f"{s['stem']}_x{X}_y{Y}_{mpp:g}"
    ipath = out_root / s["stem"] / f"{name}.jpg"
    ctx.stats["patches_written"] += save_once(Image.fromarray(np.ascontiguousarray(arr)), ipath, format="JPEG",
                                              quality=p["jpeg_quality"], subsampling=0)
    s0 = size * mpp / mpp0
    rec = ctx.record(ipath, f"{s['rel']}#{kind}_x{X}_y{Y}", s["split"], group_override=g, size=[size, size], **fields)
    rec.update(base, kind=kind, mpp=mpp, level_mpp=round(lm, 4),
               patch_box_level0=[X, Y, int(round(x0 + s0)), int(round(y0 + s0))], **extra)
    ctx.stats[f"records:{kind}"] += 1
    return rec


def _annotated(ctx, s, pyr, p, key, out_root, g, base, native) -> Iterator[dict]:
    a = ctx.args
    tumor, excl = lesion_polygons(s["xml"], {str(k): v for k, v in (a.get("xml_groups") or {}).items()})
    if not tumor:
        ctx.stats["skip:annotated_without_tumor_polygon"] += 1
        return
    ctx.stats["polygons:tumor"] += len(tumor)
    ctx.stats["polygons:exclusion"] += len(excl)
    # mask cross-check: the publisher's rasterization (value 2) against ours (mask_agreement)
    if s["mask"].exists():
        ag = mask_agreement(s["mask"], pyr.w0, tumor, excl, p["mask_ds"], p["mask_max_px"], p["mask_min_side"])
        iou, agr = ag["iou"], ag["agreement"]
        ctx.stats[f"mask_iou:{'>=0.9' if iou >= 0.9 else '0.8-0.9' if iou >= 0.8 else '<0.8'}"] += 1
        ctx.stats[f"mask_agreement:{'>=0.99' if agr >= 0.99 else '0.95-0.99' if agr >= 0.95 else '<0.95'}"] += 1
        ctx.stats[f"mask_check_page_downsample:{int(round(ag['page_downsample']))}"] += 1
        ctx.stats["mask_tumor_px_outside_polygons"] += ag["outside"]
        if agr < p["mask_min_agreement"] or ag["outside"] > p["mask_max_outside"]:
            raise AdapterError(f"{s['stem']}: polygons and mask value 2 disagree ({ag})")
    else:
        ctx.stats["mask_check:no_mask"] += 1
    md = p["map_ds"]
    mw, mh = int(math.ceil(pyr.w0 / md)), int(math.ceil(pyr.h0 / md))
    tmap = tumor_region(tumor, excl, md, 0, 0, mw, mh)
    ys, xs = np.nonzero(tmap)
    if not len(ys):
        ctx.stats["skip:empty_tumor_map"] += 1
        return
    size, mpp = p["size"], p["mpp"]
    sc = mpp / pyr.mpp0
    s0 = size * sc
    dist0 = p["min_center_dist"] * sc
    q = 4                                                  # fraction checks at 1/4 resolution

    def inside(x0, y0, ext):
        return x0 >= 0 and y0 >= 0 and x0 + ext <= pyr.w0 and y0 + ext <= pyr.h0

    # tumour patches: centres uniform over the tumour pixels of the slide map
    rng = random.Random(f"{key}::{s['stem']}::tumor")
    taken: list = []
    for _ in range(p["attempts"]):
        if len(taken) >= p["n_tumor"]:
            break
        j = rng.randrange(len(ys))
        cx, cy = (xs[j] + rng.random()) * md, (ys[j] + rng.random()) * md
        x0, y0 = cx - s0 / 2, cy - s0 / 2
        if not inside(x0, y0, s0) or not far_enough((cx, cy), taken, dist0):
            continue
        frac = float(tumor_region(tumor, excl, sc * q, x0 / (sc * q), y0 / (sc * q), size // q, size // q).mean())
        if frac < p["tumor_min_frac"]:
            ctx.stats["tumor_rejected:low_fraction"] += 1
            continue
        arr, lm = pyr.read(x0, y0, size, mpp)
        if black_fraction(arr) > p["black_max_frac"]:
            ctx.stats["tumor_rejected:black_area"] += 1
            continue
        taken.append((cx, cy))
        yield _patch_record(ctx, s, "tumor", x0, y0, size, mpp, arr, lm, pyr.mpp0, g, base, out_root, p,
                            {"tumor_fraction": round(frac, 3)}, labels=[native])
    # mask (+ box) patches: centres on the tumour outlines
    rng = random.Random(f"{key}::{s['stem']}::mask")
    taken = []
    for cx, cy in outline_points(tumor, rng, p["attempts"]):
        if len(taken) >= p["n_mask"]:
            break
        x0, y0 = cx - s0 / 2, cy - s0 / 2
        if not inside(x0, y0, s0) or not far_enough((cx, cy), taken, dist0):
            continue
        region = tumor_region(tumor, excl, sc, x0 / sc, y0 / sc, size, size)
        frac = float(region.mean())
        if not p["mask_frac"][0] <= frac <= p["mask_frac"][1]:
            ctx.stats["mask_rejected:fraction"] += 1
            continue
        clean = drop_specks(region, p["min_area"])         # specks under min_area are no region (and no box)
        if not clean.any():
            ctx.stats["mask_rejected:only_specks"] += 1
            continue
        arr, lm = pyr.read(x0, y0, size, mpp)
        if black_fraction(arr) > p["black_max_frac"]:
            ctx.stats["mask_rejected:black_area"] += 1
            continue
        taken.append((cx, cy))
        rec = _patch_record(ctx, s, "mask", x0, y0, size, mpp, arr, lm, pyr.mpp0, g, base, out_root, p,
                            {"tumor_fraction": round(frac, 3)})
        kpath = Path(rec["image"]).with_name(Path(rec["image"]).stem + "_mask.png")
        write_if_changed(clean.astype(np.uint8), kpath)
        boxes = components_with_boxes(clean, p["min_area"])
        rec.update(mask=str(kpath), mask_values={"1": native}, mask_labels=[native], boxes=boxes,
                   box_labels=[native] * len(boxes), detection_ok=False, count=None)
        ctx.stats["mask_boxes"] += len(boxes)
        yield rec
    # detection patches: micro / macro slides, centred on tumour components of the slide map
    if s["stage"] not in ("micro", "macro"):
        return
    dsize, dmpp, m = p["det_size"], p["det_mpp"], p["margin"]
    dsc = dmpp / pyr.mpp0
    d0 = dsize * dsc
    ddist0 = p["min_center_dist"] * dsc
    lab, ncomp = ndimage.label(tmap, structure=EIGHT)
    comp_slices = ndimage.find_objects(lab)
    # centres only on map components big enough to be a detection target (equivalent diameter >= the ITC limit at the
    # map's scale); patches are still checked in full below, so this only spares hopeless attempts
    map_areas = np.bincount(lab.ravel())
    min_map_px = math.pi * (p["min_component_diameter_mm"] * 1000 / 2) ** 2 / (md * pyr.mpp0) ** 2
    comps = [i for i in range(ncomp) if map_areas[i + 1] >= min_map_px]
    ctx.stats["detection_centre_components"] += len(comps)
    rng = random.Random(f"{key}::{s['stem']}::detection")
    taken = []
    for _ in range(p["attempts"] if comps else 0):
        if len(taken) >= p["n_det"]:
            break
        i = comps[rng.randrange(len(comps))]                # a random component, then a random pixel of it
        sl = comp_slices[i]
        cy_, cx_ = np.nonzero(lab[sl] == i + 1)
        j = rng.randrange(len(cy_))
        cy = (sl[0].start + cy_[j] + rng.random()) * md
        cx = (sl[1].start + cx_[j] + rng.random()) * md
        x0, y0 = cx - d0 / 2, cy - d0 / 2
        if not inside(x0, y0, d0) or not far_enough((cx, cy), taken, ddist0):
            continue
        ctxr = tumor_region(tumor, excl, dsc, x0 / dsc - m, y0 / dsc - m, dsize + 2 * m, dsize + 2 * m)
        boxes, why = detection_fields(ctxr, m, dsize, dmpp, p)
        if why:
            ctx.stats[f"detection_rejected:{why}"] += 1
            continue
        arr, lm = pyr.read(x0, y0, dsize, dmpp)
        if black_fraction(arr) > p["black_max_frac"]:
            ctx.stats["detection_rejected:black_area"] += 1
            continue
        taken.append((cx, cy))
        frac = float(ctxr[m:m + dsize, m:m + dsize].mean())
        rec = _patch_record(ctx, s, "detection", x0, y0, dsize, dmpp, arr, lm, pyr.mpp0, g, base, out_root,
                            p, {"tumor_fraction": round(frac, 3)}, boxes=boxes, box_labels=[native] * len(boxes),
                            count=len(boxes), detection_ok=True)
        ctx.stats[f"detection_count:{len(boxes)}"] += 1
        yield rec


def _negative(ctx, s, pyr, p, key, out_root, g, base, native) -> Iterator[dict]:
    page, ms = coarse_mask(s["mask"], pyr.w0, p["mask_min_side"])
    vals = set(np.unique(page).tolist())
    if 2 in vals:
        raise AdapterError(f"{s['stem']}: negative slide whose mask holds tumour (value 2)")
    if vals - {0, 1}:
        raise AdapterError(f"{s['stem']}: mask values {sorted(vals)} outside 0-2")
    ys, xs = np.nonzero(page >= 1)
    if not len(ys):
        ctx.stats["skip:negative_without_tissue"] += 1
        return
    size, mpp = p["size"], p["mpp"]
    sc = mpp / pyr.mpp0
    s0, dist0 = size * sc, p["min_center_dist"] * sc
    rng = random.Random(f"{key}::{s['stem']}::negative")
    taken: list = []
    for _ in range(p["neg_attempts"]):
        if len(taken) >= p["n_neg"]:
            break
        j = rng.randrange(len(ys))
        cx, cy = (xs[j] + rng.random()) * ms, (ys[j] + rng.random()) * ms
        x0, y0 = cx - s0 / 2, cy - s0 / 2
        if x0 < 0 or y0 < 0 or x0 + s0 > pyr.w0 or y0 + s0 > pyr.h0 or not far_enough((cx, cy), taken, dist0):
            continue
        arr, lm = pyr.read(x0, y0, size, mpp)
        if black_fraction(arr) > p["black_max_frac"]:
            ctx.stats["negative_rejected:black_area"] += 1
            continue
        frac = tissue_fraction(arr[::4, ::4], p["min_saturation"])
        if frac < p["tissue_min_frac"]:
            ctx.stats["negative_rejected:little_tissue"] += 1
            continue
        taken.append((cx, cy))
        yield _patch_record(ctx, s, "negative", x0, y0, size, mpp, arr, lm, pyr.mpp0, g, base, out_root, p,
                            {"tissue_fraction": round(frac, 3)}, labels=[native])
