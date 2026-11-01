"""MoNuSAC 2020 adapter: registry entries monusac2020_breast, monusac2020_kidney, monusac2020_lung and
monusac2020_prostate (download_group monusac2020). One module; adapter_args.slides selects each entry's slide folders.

Layout (verified 2026-10-19 on the downloaded file): <raw>/_fetch/gdrive/MoNuSAC_images_and_annotations.zip
(545,564,883 bytes, Google Drive file 1lxMZaAPSpEHLSxGA9KKMt_r-4S8dwLhq, fetched by data_engine.download). The gdrive
fetcher does not extract archives, so members are read in place. The central directory has 674 entries: the top folder
MoNuSAC_images_and_annotations/, 46 slide folders 'TCGA-XX-XXXX-01Z-00-DXn/' (exactly the slides + exclude_slides of the
four entries) and 209 '<slide>/<slide><sep><n>.{svs,tif,xml}' triplets (sep '_' or '-'), nothing else. No member comes
from the official test release, which is a separate Drive file that is never fetched. check_listing() verifies all this
from the member NAMES before any member is opened (adapter_args.archive_check), and the adapter refuses any other archive.

Pixels: '.svs' = Aperio SVS (classic little-endian TIFF). IFD 0 holds the sub-image at level 0, tiled 128, 240 or 256 px
with compression 33005 (Aperio JPEG 2000, RGB components). Every tile is a raw J2K codestream that Pillow decodes with
OpenJPEG; tiles are placed row-major and the canvas is cropped to ImageWidth x ImageLength (decode_svs_level0). IFD 0's
ImageDescription gives the crop's position in the TCGA slide (e.g. '97843x62829 [75000,22000 1024x1024]') and MPP
0.1945-0.2527. IFDs 1-3 hold a thumbnail, the slide LABEL photograph and the macro overview; they are never decoded.
The '.tif' copies were checked against this decode on all 200 usable sub-images: identical pixels with R and B swapped
(BGRA written by cv2.imwrite), alpha 255 everywhere. They are never read. The XML vertices are in this level-0 pixel
grid (X = column, Y = row).

Annotations: '.xml' (Aperio ImageScope). Each <Annotation> (layer) has exactly one <Attributes>/<Attribute Name>, the
nucleus type. label_values maps it to the registry native (verbatim: Epithelial, Lymphocyte, Neutrophil, Macrophage); any
other name on a layer with regions raises AdapterError (unknown_label: error). 'Ambiguous', for one, exists only in the
test release. Layers without regions outline nothing and are skipped. One such layer is TCGA-D8-A1X5-01Z-00-DX2_4's
'Neutrophils' layer, whose only attribute is ImageScope's default 'Description' (stat empty_annotation_layer:Description).
Each <Region> is one nucleus (all Type 0, freehand; integer <Vertex X Y>). 25 regions carry NegativeROA="1" (e.g. all 18 neutrophils
of TCGA-G7-A8LD-01Z-00-DX1_9). None of them lies inside another region, so they are ordinary nucleus outlines (the
organisers' notebooks ignore the flag) and are kept (stat negative_roa_regions). Each polygon is rasterised with PIL
ImageDraw.polygon(fill=1, outline=1), the convention of masks.polygons_to_mask, on a canvas spanning its own vertex
extent. A nucleus drawn past the sub-image edge therefore keeps its full pixel area. The following are dropped before
use (stats polygon_dropped:*):
  - polygons with fewer than 3 vertices or below min_area pixels;
  - pen strokes: polygons whose mean width 2 * |area| / perimeter (shoelace area of the vertex path, = the XML Area
    attribute) is below min_width px. They outline no nucleus. The 145 sub-images read hold two (audit 2026-10-19): an
    'Epithelial' 31 x 3 px sliver inside a macrophage outline (TCGA-KK-A59X-01Z-00-DX1-2 Region 6, 0.40 px) and a
    'Lymphocyte' zig-zag between nuclei (TCGA-J4-A67Q-01Z-00-DX1-3 Region 313, 0.98 px). The thinnest real outline
    is 2.44 px (a small lymphocyte); self-intersecting outlines of real nuclei stay well above min_width;
  - polygons with no pixel inside the sub-image (4 regions lie wholly outside theirs);
  - double outlines: a polygon whose overlap with an earlier polygon of the SAME class covers >= dup_frac of the
    smaller one's pixels. Overlaps between different classes are kept, and the later polygon wins in label maps.

Records (official split 'train'). Window crops are written once as JPEG (jpeg_quality, 4:4:4) to
<raw>/_derived/crops_q<q>/<slide>/<stem>_<x>_<y>_<w>_<h>.jpg and shared by every record of that window.
  mask   One record per window of an even grid: per axis, ceil(side / mask_tile) windows with edges at
         floor(i * side / n). A sub-image with both sides <= mask_tile is a single window. The label map
         (<raw>/_derived/labelmaps_v<LABELMAP_VERSION>_ma<min_area>/...png, rewritten on every run so that it always
         follows the current adapter_args) paints every nucleus in XML order, so a
         later polygon overwrites an earlier one as in the organisers' n-ary notebook. Values come from mask_values
         (1 Epithelial, 2 Lymphocyte, 3 Neutrophil, 4 Macrophage, the organisers' label_map). A nucleus with fewer than
         min_area pixels inside the window is painted 255 (ignore: neither a class nor background), and so is a class
         left with fewer than min_area visible pixels once later polygons have overwritten it. mask_labels = the
         classes left in the map, each with a visible region. Eligible for grounded_mask only.
  count  For each class c: candidate windows of count_windows.sizes (clipped to the sub-image) on a `stride` grid. A
         window qualifies when every class-c nucleus is either >= in_frac inside it (counted; box = the extent of its
         pixels inside the window) or <= out_frac inside it (ignored), and 1 <= counted <= max_count (K = 10,
         docs/compliance.md section 7). Seeds are the class-c nuclei not yet counted in a kept window, in an order
         seeded by the sub-image path and the class. For each seed, the candidates that hold its whole polygon at least
         `margin` px from every window edge (less toward the sub-image border) are tried in random order. The first one that qualifies and has IoU <= max_iou
         with every kept window of that class is kept, up to max_per_image windows. Every window therefore has a target
         well inside it, not only nuclei cut at its edges. The record carries the class-c boxes only (box_labels all c),
         count = number of boxes and count_label = c. Eligible for detection, grounded_box and counting, never
         grounded_mask.
labels = the classes with >= min_area pixels inside the window (informational; count records list c first). Nuclei
of other types (fibroblasts, endothelial cells, ...) are visible but never annotated, so every question is
class-specific.

Splits and groups: the training zip is official train (official_split). Two kinds of slide are skipped by folder
name before any of their members is opened:
  - exclude_slides: slides whose other crops are in the official test release;
  - slides of patients on the shared TCGA test-patient list (adapter_args.test_patients). That list is
    data_engine/fetch_lists/tcga_test_patients.json, built by tcga_test_patients.py and only read here. It holds
    'patients' (every TCGA patient in an official test split of BCSS, NuCLS or TCGA-UT) and 'extra_patients' (the
    MoNuSAC 2020 test slides that have TCGA-UT patches); patients U extra_patients are skipped. Its 'universe' lists
    every release patient, train included, and is NOT an exclusion list.
    This is the contract of tcga_common.excluded_patients (bcss, nucls, tcga_ut), re-implemented here so that edits to
    that module do not invalidate these caches. The file's sha256 must equal adapter_args.test_patients_sha256, and
    the adapter refuses any other list. A new list therefore needs a YAML update, which changes the compact config
    hash, so no cache silently keeps a stale exclusion.
Group = TCGA patient barcode from the slide folder (group_from). The train/holdout side is core's group hash under
holdout_namespace 'tcga', which tcga_ut, bcss and nucls also use, so a patient shared with them lands on the same side
everywhere.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import random
import re
import struct
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Iterator

import numpy as np
from PIL import Image, ImageDraw

from data_engine.adapters.core import AdapterError, Context

LIST_DIR = Path(__file__).resolve().parents[2] / "fetch_lists"          # data_engine/fetch_lists
ARCHIVE = "_fetch/gdrive/MoNuSAC_images_and_annotations.zip"
ROOT = "MoNuSAC_images_and_annotations"
MASK_VALUES = {1: "Epithelial", 2: "Lymphocyte", 3: "Neutrophil", 4: "Macrophage"}   # organisers' label_map
IGNORE = 255
LABELMAP_VERSION = 2                     # names the label-map directory (2: pen strokes dropped, overwritten class remnants
                                         # < min_area -> IGNORE). Maps are rewritten on every run, since their content also
                                         # depends on adapter_args (dup_frac, min_width, ...) that the path does not encode
SLIDE_RE = re.compile(r"TCGA-[A-Z0-9]{2}-[A-Z0-9]{4}-\d{2}[A-Z]-\d{2}-DX\d+")
BARCODE_RE = re.compile(r"TCGA-[A-Z0-9]{2}-[A-Z0-9]{4}")
TEST_NAME_RE = re.compile(r"test|ambiguous", re.I)
J2K_RGB = 33005                          # Aperio JPEG 2000, RGB components
TIFF_TYPES = {1: ("B", 1), 2: ("s", 1), 3: ("H", 2), 4: ("I", 4), 7: ("B", 1)}
COUNT_DEFAULTS = {"sizes": [192, 256, 384, 512], "stride": 32, "in_frac": 0.7, "out_frac": 0.2, "max_count": 10,
                  "max_per_image": 8, "max_iou": 0.3, "margin": 8, "max_tries": 400}

Window = tuple[int, int, int, int]       # x, y, w, h in sub-image pixels


# ---- archive listing (names only) ----------------------------------------------------------------------------
def _natural(stem: str) -> tuple:
    m = re.search(r"(\d+)$", stem)
    return (int(m.group(1)) if m else -1, stem)


def check_listing(names: list[str], root: str = ROOT, expect: dict | None = None) -> dict[str, list[str]]:
    """slide folder -> its sub-image stems (natural order), from member names alone (no member is opened).
    Raises AdapterError unless the archive is the documented training release: every member under <root>/<TCGA slide>/,
    every file part of a complete <slide><sep><n>.{svs,tif,xml} triplet, no name mentioning test material, and the
    counts in `expect` (entries, slide_folders, triplets) matched exactly."""
    stems: dict[str, dict[str, set[str]]] = {}
    for name in names:
        parts = PurePosixPath(name).parts
        if TEST_NAME_RE.search(name):
            raise AdapterError(f"archive member {name!r} names test material; refusing to read the archive")
        if not parts or parts[0] != root:
            raise AdapterError(f"archive member {name!r} is outside {root}/")
        if name.endswith("/"):
            if len(parts) == 1:
                continue
            if len(parts) == 2 and SLIDE_RE.fullmatch(parts[1]):
                stems.setdefault(parts[1], {})
                continue
            raise AdapterError(f"unexpected folder {name!r} in the archive")
        stem, ext = PurePosixPath(name).stem, PurePosixPath(name).suffix.lower()
        if len(parts) != 3 or not SLIDE_RE.fullmatch(parts[1]) or ext not in (".svs", ".tif", ".xml") \
                or not re.fullmatch(re.escape(parts[1]) + r"[_-]\d+", stem):
            raise AdapterError(f"unexpected archive member {name!r}")
        stems.setdefault(parts[1], {}).setdefault(stem, set()).add(ext)
    broken = [f"{s}/{t}" for s, d in stems.items() for t, e in d.items() if e != {".svs", ".tif", ".xml"}]
    if broken:
        raise AdapterError(f"incomplete svs/tif/xml triplets in the archive: {broken[:5]}")
    counts = {"entries": len(names), "slide_folders": len(stems), "triplets": sum(len(d) for d in stems.values())}
    for key, want in (expect or {}).items():
        if counts.get(key) != want:
            raise AdapterError(f"archive {key} = {counts.get(key)}, expected {want}: not the documented training release")
    return {s: sorted(d, key=_natural) for s, d in stems.items()}


# ---- shared TCGA test-patient list ---------------------------------------------------------------------------
def load_test_patients(data: bytes) -> tuple[str, frozenset[str]]:
    """(sha256 of the file, patients U extra_patients) of the shared list's JSON bytes. Only those two keys are
    exclusions ('universe' lists every patient of each release, train included). Raises AdapterError unless both
    hold TCGA participant barcodes (TCGA-XX-XXXX) and 'patients' is non-empty."""
    try:
        doc = json.loads(data)
        pats = list(doc["patients"]) + list(doc.get("extra_patients") or [])
    except (ValueError, KeyError, TypeError) as e:
        raise AdapterError(f"not the shared TCGA test-patient list ({type(e).__name__}: {e})") from e
    bad = [p for p in pats if not (isinstance(p, str) and BARCODE_RE.fullmatch(p))]
    if bad or not doc["patients"]:
        raise AdapterError(f"TCGA test-patient list: expected participant barcodes, got e.g. {bad[:3]}")
    return hashlib.sha256(data).hexdigest(), frozenset(pats)


# ---- SVS level 0 ---------------------------------------------------------------------------------------------
def tiff_ifd0(data: bytes) -> dict[int, tuple | str]:
    """Tags of the first IFD of a classic TIFF (Aperio SVS): numeric tags as tuples, ASCII tags as str."""
    if data[:4] not in (b"II*\x00", b"MM\x00*"):
        raise AdapterError("not a classic TIFF (Aperio SVS expected)")
    bo = "<" if data[:2] == b"II" else ">"
    off = struct.unpack_from(bo + "I", data, 4)[0]
    n = struct.unpack_from(bo + "H", data, off)[0]
    tags: dict[int, tuple | str] = {}
    for i in range(n):
        entry = off + 2 + 12 * i
        tag, typ, cnt = struct.unpack_from(bo + "HHI", data, entry)
        if typ not in TIFF_TYPES:
            continue
        fmt, size = TIFF_TYPES[typ]
        pos = entry + 8 if size * cnt <= 4 else struct.unpack_from(bo + "I", data, entry + 8)[0]
        if typ == 2:
            tags[tag] = data[pos:pos + cnt].rstrip(b"\x00").decode("latin-1")
        else:
            tags[tag] = struct.unpack_from(f"{bo}{cnt}{fmt}", data, pos)
    return tags


def svs_size(tags: dict) -> tuple[int, int]:
    return int(tags[256][0]), int(tags[257][0])


def decode_svs_level0(data: bytes, tags: dict | None = None) -> np.ndarray:
    """H x W x 3 uint8 RGB of IFD 0, assembled from its JPEG 2000 tiles (compression 33005 only)."""
    t = tags or tiff_ifd0(data)
    width, height = svs_size(t)
    comp = t.get(259, (1,))[0]
    if comp != J2K_RGB:
        raise AdapterError(f"SVS level-0 compression {comp}; only {J2K_RGB} (Aperio JPEG 2000 RGB) was verified")
    if 322 not in t or 324 not in t:
        raise AdapterError("SVS level 0 is not tiled")
    tw, th = int(t[322][0]), int(t[323][0])
    offsets, counts = t[324], t[325]
    nx, ny = -(-width // tw), -(-height // th)
    if len(offsets) != nx * ny or len(counts) != len(offsets):
        raise AdapterError(f"SVS level 0: {len(offsets)} tiles for a {nx} x {ny} grid")
    out = np.zeros((ny * th, nx * tw, 3), np.uint8)
    for k, (o, c) in enumerate(zip(offsets, counts)):
        with Image.open(io.BytesIO(data[o:o + c])) as tile:
            if tile.format != "JPEG2000":
                raise AdapterError(f"SVS tile {k} is {tile.format}, not a JPEG 2000 codestream")
            a = np.asarray(tile.convert("RGB"))
        if a.shape != (th, tw, 3):
            raise AdapterError(f"SVS tile {k} decodes to {a.shape}, expected {(th, tw, 3)}")
        y, x = divmod(k, nx)
        out[y * th:(y + 1) * th, x * tw:(x + 1) * tw] = a
    return out[:height, :width]


# ---- annotations -----------------------------------------------------------------------------------------------
def parse_annotations(xml: bytes, label_values: dict[str, str | None], unknown: str = "error",
                      stats=None) -> list[tuple[str, np.ndarray, bool]]:
    """[(native label, vertices N x 2 (x, y), NegativeROA flag)] per <Region>, in file order."""
    root = ET.fromstring(xml)
    if root.tag != "Annotations":
        raise AdapterError(f"unexpected XML root <{root.tag}>")
    out = []
    for ann in root.findall("Annotation"):
        names = [a.get("Name") for a in ann.findall("Attributes/Attribute")]
        regions = ann.findall("Regions/Region")
        raw = (names[0] or "").strip() if len(names) == 1 else "|".join(str(n) for n in names)
        if not regions:                         # an empty layer outlines nothing, whatever its attribute says
            if raw not in label_values and stats is not None:
                stats[f"empty_annotation_layer:{raw}"] += 1
            continue
        if len(names) != 1:
            raise AdapterError(f"<Annotation Id={ann.get('Id')}> has {len(names)} attributes, expected one class name")
        if raw not in label_values:
            if unknown == "error":
                raise AdapterError(f"unknown_label:{raw} ({len(regions)} regions); not in adapter_args.label_values")
            if stats is not None:
                stats[f"unknown_label:{raw}"] += len(regions)
            continue
        native = label_values[raw]
        if native is None:                      # a null mapping drops the class
            if stats is not None:
                stats[f"dropped_label:{raw}"] += len(regions)
            continue
        for reg in regions:
            pts = np.array([(float(v.get("X")), float(v.get("Y"))) for v in reg.findall("Vertices/Vertex")],
                           float).reshape(-1, 2)
            out.append((native, pts, reg.get("NegativeROA") == "1"))
    return out


@dataclass
class Nucleus:
    label: str
    x0: int                  # canvas origin in sub-image pixels (may be negative)
    y0: int
    mask: np.ndarray         # bool, the whole polygon
    area: int                # pixels of the whole polygon
    frac_in_image: float
    negative: bool = False

    @property
    def x1(self) -> int:
        return self.x0 + self.mask.shape[1]

    @property
    def y1(self) -> int:
        return self.y0 + self.mask.shape[0]

    def part(self, win: Window) -> tuple[int, int, np.ndarray] | None:
        """(x, y, mask part) of the polygon inside the window; x, y = the part's origin in sub-image pixels."""
        x, y, w, h = win
        cx0, cy0, cx1, cy1 = max(self.x0, x), max(self.y0, y), min(self.x1, x + w), min(self.y1, y + h)
        if cx1 <= cx0 or cy1 <= cy0:
            return None
        return cx0, cy0, self.mask[cy0 - self.y0:cy1 - self.y0, cx0 - self.x0:cx1 - self.x0]

    def pixels_in(self, win: Window) -> int:
        p = self.part(win)
        return int(p[2].sum()) if p else 0


def mean_width(pts: np.ndarray) -> float:
    """2 * |shoelace area| / perimeter of the closed vertex path, in px: about the diameter for a round outline,
    about the stroke width for a pen stroke (a sliver or a zig-zag that encloses almost nothing)."""
    x, y = pts[:, 0], pts[:, 1]
    area = 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))
    perimeter = float(np.sqrt(((pts - np.roll(pts, -1, axis=0)) ** 2).sum(1)).sum())
    return 2.0 * area / perimeter if perimeter > 0 else 0.0


def rasterize(pts: np.ndarray) -> tuple[int, int, np.ndarray]:
    """(x0, y0, mask): the polygon filled together with its outline on a canvas spanning its vertex extent."""
    x0, y0 = int(np.floor(pts[:, 0].min())), int(np.floor(pts[:, 1].min()))
    x1, y1 = int(np.ceil(pts[:, 0].max())), int(np.ceil(pts[:, 1].max()))
    im = Image.new("L", (x1 - x0 + 1, y1 - y0 + 1), 0)
    ImageDraw.Draw(im).polygon([(float(x) - x0, float(y) - y0) for x, y in pts], fill=1, outline=1)
    return x0, y0, np.asarray(im, bool)


def _overlap(a: Nucleus, b: Nucleus) -> int:
    p = a.part((b.x0, b.y0, b.mask.shape[1], b.mask.shape[0]))
    if p is None:
        return 0
    x, y, m = p
    return int((m & b.mask[y - b.y0:y - b.y0 + m.shape[0], x - b.x0:x - b.x0 + m.shape[1]]).sum())


def prepare_nuclei(regions: list[tuple[str, np.ndarray, bool]], width: int, height: int, min_area: int,
                   dup_frac: float, stats, min_width: float = 0.0) -> list[Nucleus]:
    """Rasterised nuclei in file order, without degenerate (too few vertices, pen strokes thinner than min_width px,
    below min_area px), invisible and doubly outlined polygons."""
    kept: list[Nucleus] = []
    for label, pts, negative in regions:
        if len(pts) < 3:
            stats["polygon_dropped:few_vertices"] += 1
            continue
        x0, y0, m = rasterize(pts)
        area = int(m.sum())
        if area < min_area:
            stats["polygon_dropped:below_min_area"] += 1
            continue
        if min_width > 0 and mean_width(pts) < min_width:
            stats["polygon_dropped:stroke"] += 1
            continue
        n = Nucleus(label, x0, y0, m, area, 0.0, negative)
        visible = n.pixels_in((0, 0, width, height))
        if visible == 0:
            stats["polygon_dropped:outside_image"] += 1
            continue
        n.frac_in_image = visible / area
        if any(o.label == label and o.x0 < n.x1 and n.x0 < o.x1 and o.y0 < n.y1 and n.y0 < o.y1
               and _overlap(n, o) >= dup_frac * min(n.area, o.area) for o in kept):
            stats["polygon_dropped:duplicate"] += 1
            continue
        if negative:
            stats["negative_roa_regions"] += 1
        kept.append(n)
    return kept


# ---- windows ---------------------------------------------------------------------------------------------------
def grid_windows(width: int, height: int, tile: int) -> list[Window]:
    """Even grid: ceil(side / tile) windows per axis, edges at floor(i * side / n); row-major."""
    def edges(side: int) -> list[int]:
        n = max(1, -(-side // tile))
        return [i * side // n for i in range(n + 1)]
    xs, ys = edges(width), edges(height)
    return [(xs[i], ys[j], xs[i + 1] - xs[i], ys[j + 1] - ys[j]) for j in range(len(ys) - 1) for i in range(len(xs) - 1)]


def candidate_windows(width: int, height: int, sizes: list[int], stride: int) -> list[Window]:
    """Windows of each size (clipped to the sub-image) at multiples of `stride` plus the last position; sorted."""
    out = set()
    for s in sizes:
        w, h = min(int(s), width), min(int(s), height)
        xs = list(range(0, width - w + 1, stride))
        ys = list(range(0, height - h + 1, stride))
        if xs[-1] != width - w:
            xs.append(width - w)
        if ys[-1] != height - h:
            ys.append(height - h)
        out.update((x, y, w, h) for y in ys for x in xs)
    return sorted(out)


def window_iou(a: Window, b: Window) -> float:
    iw = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    ih = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    return inter / (a[2] * a[3] + b[2] * b[3] - inter)


def count_in_window(nuclei: list[Nucleus], win: Window, in_frac: float, out_frac: float,
                    bounds: np.ndarray | None = None) -> list[int] | None:
    """Indices of the nuclei >= in_frac inside the window, or None when one of them is cut ambiguously (inside by more
    than out_frac but less than in_frac). `bounds`: precomputed [[x0, y0, x1, y1], ...] of the nuclei."""
    b = bounds if bounds is not None else np.array([[n.x0, n.y0, n.x1, n.y1] for n in nuclei]).reshape(-1, 4)
    x, y, w, h = win
    hit = (b[:, 0] < x + w) & (b[:, 2] > x) & (b[:, 1] < y + h) & (b[:, 3] > y)
    full = hit & (b[:, 0] >= x) & (b[:, 1] >= y) & (b[:, 2] <= x + w) & (b[:, 3] <= y + h)
    counted = [int(i) for i in np.nonzero(full)[0]]
    for i in np.nonzero(hit & ~full)[0]:
        f = nuclei[i].pixels_in(win) / nuclei[i].area
        if f >= in_frac:
            counted.append(int(i))
        elif f > out_frac:
            return None
    return sorted(counted)


def select_windows(nuclei: list[Nucleus], candidates: list[Window], rng: random.Random, in_frac: float,
                   out_frac: float, max_count: int, max_windows: int, max_iou: float, margin: int = 8,
                   max_tries: int = 400) -> list[tuple[Window, list[int]]]:
    """Seeded choice of windows for ONE class: [(window, counted indices)]. Seeds are the class's nuclei that are not
    yet counted in a kept window, in random order. For a seed, the candidates that hold its whole polygon at least
    `margin` px from every window edge are tried in random order (at most max_tries). Toward the sub-image border the
    margin shrinks to the seed's distance from that border, since no window extends past it. The first candidate that
    qualifies is kept: no nucleus cut ambiguously, 1..max_count counted, IoU <= max_iou with every kept window. At most
    max_windows windows."""
    if not nuclei or max_windows <= 0 or not candidates:
        return []
    bounds = np.array([[n.x0, n.y0, n.x1, n.y1] for n in nuclei])
    cand = np.array(candidates, dtype=np.int64)
    width, height = int((cand[:, 0] + cand[:, 2]).max()), int((cand[:, 1] + cand[:, 3]).max())
    seeds = [i for i, n in enumerate(nuclei) if n.frac_in_image >= in_frac]
    rng.shuffle(seeds)
    chosen: list[tuple[Window, list[int]]] = []
    covered: set[int] = set()
    for s in seeds:
        if len(chosen) >= max_windows:
            break
        if s in covered:
            continue
        x0, y0, x1, y1 = (int(v) for v in bounds[s])
        ml, mt, mr, mb = min(margin, x0), min(margin, y0), min(margin, width - x1), min(margin, height - y1)
        fits = np.nonzero((cand[:, 0] <= x0 - ml) & (cand[:, 1] <= y0 - mt)
                          & (cand[:, 0] + cand[:, 2] >= x1 + mr) & (cand[:, 1] + cand[:, 3] >= y1 + mb))[0]
        order = [int(k) for k in fits]
        rng.shuffle(order)
        for k in order[:max_tries]:
            win = tuple(int(v) for v in cand[k])
            if any(window_iou(win, c) > max_iou for c, _ in chosen):
                continue
            x, y, w, h = win
            full = (bounds[:, 0] >= x) & (bounds[:, 1] >= y) & (bounds[:, 2] <= x + w) & (bounds[:, 3] <= y + h)
            if int(full.sum()) > max_count:
                continue
            counted = count_in_window(nuclei, win, in_frac, out_frac, bounds)
            if counted is None or not 1 <= len(counted) <= max_count:
                continue
            chosen.append((win, counted))
            covered.update(counted)
            break
    return chosen


def box_in_window(n: Nucleus, win: Window) -> list[float]:
    """[x, y, w, h] in window pixels: the inclusive pixel extent of the nucleus's pixels inside the window."""
    p = n.part(win)
    if p is None or not p[2].any():
        raise AdapterError("box requested for a nucleus with no pixel inside the window")
    px, py, m = p
    rows, cols = np.nonzero(m.any(1))[0], np.nonzero(m.any(0))[0]
    return [float(px + cols[0] - win[0]), float(py + rows[0] - win[1]),
            float(cols[-1] - cols[0] + 1), float(rows[-1] - rows[0] + 1)]


def label_map(nuclei: list[Nucleus], win: Window, values: dict[str, int], min_area: int) -> np.ndarray:
    """uint8 label map of the window: nuclei painted in order (later wins); < min_area pixels inside -> IGNORE, and
    a class left with < min_area visible pixels after the overwrites -> IGNORE (no near-invisible class in the labels)."""
    x, y, w, h = win
    lm = np.zeros((h, w), np.uint8)
    for n in nuclei:
        p = n.part(win)
        if p is None:
            continue
        px, py, m = p
        if not m.any():
            continue
        val = values[n.label] if int(m.sum()) >= min_area else IGNORE
        lm[py - y:py - y + m.shape[0], px - x:px - x + m.shape[1]][m] = val
    for val in values.values():
        left = lm == val
        if 0 < int(left.sum()) < min_area:
            lm[left] = IGNORE
    return lm


# ---- records ---------------------------------------------------------------------------------------------------
def _save_atomic(img: Image.Image, path: Path, **kw) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.{os.getpid()}.tmp{path.suffix}")
    img.save(tmp, **kw)
    os.replace(tmp, path)


def _holdout(ctx: Context, rec: dict) -> dict:
    ns = ctx.args.get("holdout_namespace")
    if ns:          # hash under the shared namespace so a patient shared with another TCGA entry takes the same side
        rec["split"] = Context({"id": ns}, ctx.raw, ctx.work, ctx.args).assign(rec["group"])
    return rec


def _test_patients(ctx: Context) -> frozenset[str]:
    """Patients U extra_patients of adapter_args.test_patients (data_engine/fetch_lists/), verified against
    test_patients_sha256. Without test_patients nothing is excluded (an entry outside the TCGA condition)."""
    name, want = ctx.args.get("test_patients"), ctx.args.get("test_patients_sha256")
    if not name:
        return frozenset()
    path = LIST_DIR / name
    if not want:
        raise AdapterError("adapter_args.test_patients_sha256 is required with test_patients")
    if not path.is_file():
        raise AdapterError(f"{path} is missing; the TCGA test-patient list is required by adapter_args.test_patients")
    digest, pats = load_test_patients(path.read_bytes())
    if digest != want:
        raise AdapterError(f"{path.name}: sha256 {digest} != adapter_args.test_patients_sha256 {want}; the list changed: "
                           "update test_patients_sha256 in monusac2020_*.yaml (all four) and rebuild their compact caches")
    return pats


def _check_args(ctx: Context) -> tuple[dict[str, int], dict[str, str | None]]:
    a = ctx.args
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    values = {str(lab): int(v) for v, lab in (a.get("mask_values") or MASK_VALUES).items()}
    if set(values) != natives or len(set(values.values())) != len(values) or IGNORE in values.values():
        raise AdapterError(f"mask_values {values} must give each registry native {sorted(natives)} its own value != {IGNORE}")
    label_values = {str(k): v for k, v in (a.get("label_values") or {n: n for n in natives}).items()}
    if not set(v for v in label_values.values() if v is not None) <= natives:
        raise AdapterError(f"label_values map to labels outside the registry natives: {label_values}")
    slides, exclude = list(a.get("slides") or []), set(a.get("exclude_slides") or [])
    if not slides or set(slides) & exclude or not all(SLIDE_RE.fullmatch(s) for s in slides):
        raise AdapterError("adapter_args.slides must list this entry's TCGA slide folders, disjoint from exclude_slides")
    return values, label_values


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    values, label_values = _check_args(ctx)
    root = a.get("root", ROOT)
    archive = ctx.raw / a.get("archive", ARCHIVE)
    if not archive.is_file():
        raise AdapterError(f"{archive} is missing; run `uv run python -m data_engine.download {ctx.entry['id']}`")
    test_patients = _test_patients(ctx)
    split = a.get("official_split", "train")
    with zipfile.ZipFile(archive) as z:
        items = check_listing(z.namelist(), root, a.get("archive_check"))
        exclude = sorted(set(a.get("exclude_slides") or []))
        missing = [s for s in list(a["slides"]) + exclude if s not in items]
        if missing:
            raise AdapterError(f"slide folders missing from the archive: {missing}")
        for s in exclude:                     # decided from the folder name; no member of these slides is opened
            ctx.stats["skip:exclude_slides"] += len(items[s])
        for slide in a["slides"]:
            barcode = BARCODE_RE.match(slide).group(0)
            if barcode in test_patients:      # also decided before any member of the slide is opened
                ctx.stats[f"skip:tcga_test_patient:{barcode}"] += len(items[slide])
                continue
            for stem in items[slide]:
                if not ctx.usable(split):
                    continue
                yield from _sub_image_records(ctx, z, f"{root}/{slide}/{stem}", slide, stem, split, values,
                                              label_values)


def _sub_image_records(ctx: Context, z: zipfile.ZipFile, base: str, slide: str, stem: str, split: str,
                       values: dict[str, int], label_values: dict[str, str | None]) -> Iterator[dict]:
    a = ctx.args
    min_area = int(a.get("min_area", 16))
    cw = {**COUNT_DEFAULTS, **(a.get("count_windows") or {})}
    quality = int(a.get("jpeg_quality", 95))
    svs = z.read(base + ".svs")
    tags = tiff_ifd0(svs)
    width, height = svs_size(tags)
    regions = parse_annotations(z.read(base + ".xml"), label_values, a.get("unknown_label", "error"), ctx.stats)
    nuclei = prepare_nuclei(regions, width, height, min_area, float(a.get("dup_frac", 0.5)), ctx.stats,
                            float(a.get("min_width", 1.5)))
    ctx.stats["sub_images"] += 1
    for n in nuclei:
        ctx.stats[f"nuclei:{n.label}"] += 1
    pixels: list[np.ndarray] = []

    def crop(win: Window) -> Path:
        x, y, w, h = win
        path = ctx.raw / "_derived" / f"crops_q{quality}" / slide / f"{stem}_{x}_{y}_{w}_{h}.jpg"
        if not path.exists():
            if not pixels:
                pixels.append(decode_svs_level0(svs, tags))
            _save_atomic(Image.fromarray(pixels[0][y:y + h, x:x + w]), path, quality=quality, subsampling=0)
        return path

    bounds = np.array([[n.x0, n.y0, n.x1, n.y1] for n in nuclei]).reshape(-1, 4)

    def present(win: Window) -> list[str]:
        x, y, w, h = win
        hit = np.nonzero((bounds[:, 0] < x + w) & (bounds[:, 2] > x) & (bounds[:, 1] < y + h) & (bounds[:, 3] > y))[0]
        return sorted({nuclei[i].label for i in hit if nuclei[i].pixels_in(win) >= min_area})

    common = {"source_image": base + ".svs", "organ": a.get("organ"), "sub_image_size": [width, height]}
    for win in grid_windows(width, height, int(a.get("mask_tile", 512))):
        lm = label_map(nuclei, win, values, min_area)
        labels = sorted(lab for lab, v in values.items() if (lm == v).any())
        if not labels:
            ctx.stats["skip:mask_window_without_nuclei"] += 1
            continue
        x, y, w, h = win
        mpath = ctx.raw / "_derived" / f"labelmaps_v{LABELMAP_VERSION}_ma{min_area}" / slide / f"{stem}_{x}_{y}_{w}_{h}.png"
        _save_atomic(Image.fromarray(lm), mpath)     # always rewritten: the map also depends on dup_frac, min_width, ...
        ctx.stats["records:mask"] += 1
        yield _holdout(ctx, ctx.record(crop(win), f"{base}.svs#mask@{x},{y},{w},{h}", split, labels=labels,
                                       mask=str(mpath), mask_values={str(values[lab]): lab for lab in labels},
                                       mask_labels=labels, size=[w, h], window=list(win), record_kind="mask",
                                       **common))
    cands = candidate_windows(width, height, [int(s) for s in cw["sizes"]], int(cw["stride"]))
    for label in sorted(values, key=values.get):
        same = [n for n in nuclei if n.label == label]
        rng = random.Random(f"{base}|{label}")
        for win, counted in select_windows(same, cands, rng, float(cw["in_frac"]), float(cw["out_frac"]),
                                           int(cw["max_count"]), int(cw["max_per_image"]), float(cw["max_iou"]),
                                           int(cw["margin"]), int(cw["max_tries"])):
            x, y, w, h = win
            boxes = [box_in_window(same[i], win) for i in counted]
            others = [lab for lab in present(win) if lab != label]
            ctx.stats[f"records:count:{label}"] += 1
            yield _holdout(ctx, ctx.record(crop(win), f"{base}.svs#{label}@{x},{y},{w},{h}", split,
                                           labels=[label] + others, boxes=boxes, box_labels=[label] * len(boxes),
                                           count=len(boxes), count_label=label, size=[w, h], window=list(win),
                                           record_kind="count", **common))
