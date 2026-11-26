"""BM-Cells49 adapter (registry entry bmcells49_cell_type; download_group bmcells49).

Layout (figshare 33238200 v2, BMCELLS49.zip: md5 de80190127b30fec6a7947decae088ca verified and the archive extracted at
the raw root by data_engine.download on 2026-11-01; the zip has no top folder). Under <raw> =
/home/prachh/work/mmbu/raw/bmcells49:
  five_fold_split.xlsx   the official five-fold table: ten sheets fold<k>train / fold<k>test (k = 1..5) with the header
                         'number' (patient code P####), 'disease' (patient diagnosis; never read here) and 'location'
                         (image path 'images/P####/P####_<n>.jpg'). Inline strings, no shared-string part. Rotation 1:
                         1,956 training images of 389 patients, 510 held-out images of 98 other patients; the five
                         held-out parts partition the 2,466 images.
  annotation.json        one COCO file for all 2,466 fields: images {id, file_name '<P####>_<n>.jpg', width, height},
                         annotations {id, image_id, category_id, bbox [x, y, w, h], area (= w * h), segmentation (one
                         polygon of integer pixel indices), iscrowd 0} and categories {id 1..49, name} = the 49 registry
                         natives (the authors' CELL_CLASSES order).
  images/P####/P####_<n>.jpg   2,466 RGB JPEGs in 487 patient folders: 1,373 fields of 2736 x 1824 px and 1,093 of
                         1824 x 1216 px. The smaller fields are 2/3-scale copies of the same optics (the median cell size
                         ratio is 0.67 in every common class), so both sizes show the same field of view.

Split (decided before any image or annotation of an item is used): adapter_args.split_sheets names the sheet of each
official split ({train: fold1train, val: fold1test} = rotation 1). The held-out part of rotation 1 is the authors'
validation fold (evaluation only; registry split.use [train]): its images are skipped unopened (skipped_split:val) and
its annotations are counted (annotations_not_used:val) but never interpreted. Checks (AdapterError):
every row's location matches adapter_args.image_pattern and names the row's patient; no image is listed twice or in two
splits; no patient is in two splits; the sheet sizes equal adapter_args.expected_split_images; the sheets together list
exactly the JPEGs on disk and the images of annotation.json.

Annotations of the usable images: the categories must be exactly the registry natives (unique ids and names; an
annotation's class is the name of its category id, never a position); every annotation has one polygon of >= 3
integer vertices whose extent + 1 px equals its integer bbox, lying inside the field; crowd annotations are skipped
(skip:crowd_annotation; none on disk). The per-class instance counts of the usable images must equal
adapter_args.expected_train_instances. Then, per field:
  * degenerate outlines: a polygon whose mask (PIL's polygon fill with outline, as data_engine.adapters.masks draws
    COCO polygons) covers < min_fill_frac of its bbox is an open trace along a cell edge, not a cell outline (on disk: 3;
    ann 6801 in P0288_4, ann 10360 in P0305_7, and ann 7901 in P0370_8, a second trace around the cell of ann 7897; the
    real cells cover >= 0.22 of their box): skipped (skip:degenerate_outline);
  * repeated annotations: of two kept instances whose boxes overlap with IoU >= dup_iou, the later (higher id) is
    skipped when the classes agree (skip:duplicate_instance) and both when they differ (skip:conflicting_instance).
    None on disk once the degenerate outlines are gone (the highest same-field box IoU left is 0.55).
  Polygons are kept as the source draws them: a few cells are outlined as two same-class pieces (nucleus and cytoplasm,
  e.g. anns 9324 / 9328 in P0399_3) or by a path whose even-odd fill leaves a lobe out; both pieces stay instances.
Fields left without an instance are skipped (skip:no_annotations; 4 training fields have none).

Records (all official 'train'; group = the patient code, checked against the table; train/holdout = core's group hash
keyed by the download group):
  * cell crops (ungrounded classification): per kept instance, a square crop of side
    max(min_crop_px, ceil(L * (1 + 2 * crop_margin))) (L = the longer bbox side) centred on the bbox and shifted inward
    at the field edge (never padded; a side longer than the field is clipped to it). relpath
    'images/<P>/<stem>.jpg#cell<ann id>', labels [class], no boxes; fields crop_box ([x0, y0, w, h] in the field),
    cell_box (the bbox in crop pixels), ann_id, field_size and at_field_edge (the bbox touches the field edge: the
    cell is cut by the field border).
  * context windows (box- and mask-grounded classification): per kept instance, a window of side
    max(round(context_frac * field height), ceil(L * (1 + 2 * context_margin))): 912 px in a 2736 x 1824 field and
    608 px in a 1824 x 1216 field (one sixth of the field), clipped to the field for the few giant cells. Its position
    is a deterministic pseudo-random one (sha1 of the stem and annotation id) among those that hold the cell with
    context_margin * L on every side, then moved inside the field, so the target is not always central. relpath
    'images/<P>/<stem>.jpg#context<ann id>', labels [] (a window shows other cells too), boxes [the bbox in window
    pixels], box_labels [class], segments [{label, the polygon in window pixels}], detection_ok False, count None;
    fields context_box, ann_id, field_size, at_field_edge.
  Crops and windows are written once as JPEG (jpeg_quality, 4:4:4) by atomic rename to
  <raw>/_derived/cells_q<q>/<P>/<stem>_x<x0>_y<y0>_<w>x<h>.jpg and <raw>/_derived/context_q<q>/... (named by their
  window, so a changed geometry never reuses a stale file). A field whose files all exist is not decoded (its JPEG
  header is still checked against annotation.json); otherwise it is decoded once and its missing files are written, in
  up to MAX_WORKERS processes.
No detection or counting records: the fields are not exhaustively annotated (whole-field contact sheets show nucleated
cells without an outline inside dense fields, e.g. P0324_1, P0380_6 and P0137_3), so a class's box set or count can
miss cells. Context records carry detection_ok False, every record count None, and crops have no boxes.
"""
from __future__ import annotations

import hashlib
import json
import math
import multiprocessing
import os
import re
import threading
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image, ImageDraw

from data_engine.adapters.core import AdapterError, Context
from data_engine.guard import assert_not_quarantined

MAX_WORKERS = 6                                  # shared node: at most 6 writer processes per adapter run
_M = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
_R = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
_PR = "http://schemas.openxmlformats.org/package/2006/relationships"


# ---- split table (stdlib xlsx reader: openpyxl is not a project dependency) -----------------------------------------
def _col(ref: str | None, fallback: int) -> int:
    if not ref:
        return fallback
    n = 0
    for ch in re.match(r"[A-Z]+", ref).group(0):
        n = n * 26 + ord(ch) - 64
    return n - 1


def read_xlsx(path: Path) -> dict[str, list[dict[str, str]]]:
    """{sheet name: rows as {header: cell text}} for every worksheet (inline and shared strings, numbers; stripped).
    Rows whose cells are all empty are dropped."""
    with zipfile.ZipFile(path) as z:
        shared: list[str] = []
        if "xl/sharedStrings.xml" in z.namelist():
            shared = ["".join(t.text or "" for t in si.iter(f"{{{_M}}}t"))
                      for si in ET.fromstring(z.read("xl/sharedStrings.xml")).findall(f"{{{_M}}}si")]
        rels = {r.get("Id"): r.get("Target")
                for r in ET.fromstring(z.read("xl/_rels/workbook.xml.rels")).findall(f"{{{_PR}}}Relationship")}
        book: dict[str, list[dict[str, str]]] = {}
        for sheet in ET.fromstring(z.read("xl/workbook.xml")).findall(f"{{{_M}}}sheets/{{{_M}}}sheet"):
            target = rels[sheet.get(f"{{{_R}}}id")]
            part = target.lstrip("/") if target.startswith("/") else f"xl/{target}"
            rows: list[list[str]] = []
            for r in ET.fromstring(z.read(part)).iter(f"{{{_M}}}row"):
                cells: dict[int, str] = {}
                for c in r.findall(f"{{{_M}}}c"):
                    t, v = c.get("t"), c.find(f"{{{_M}}}v")
                    if t == "s":
                        val = shared[int(v.text)]
                    elif t == "inlineStr":
                        val = "".join(x.text or "" for x in c.iter(f"{{{_M}}}t"))
                    else:
                        val = v.text if v is not None else ""
                    cells[_col(c.get("r"), max(cells, default=-1) + 1)] = (val or "").strip()
                if any(cells.values()):
                    rows.append([cells.get(i, "") for i in range(max(cells) + 1)])
            header = rows[0] if rows else []
            book[sheet.get("name")] = [dict(zip(header, row + [""] * (len(header) - len(row)))) for row in rows[1:]]
    return book


def read_split_table(path: Path, sheets: dict[str, str], image_col: str, patient_col: str, pattern: re.Pattern,
                     expected: dict | None = None) -> tuple[dict[str, str], dict[str, str]]:
    """({image relpath: official split}, {image relpath: patient code}) from the sheets named per official split.
    Raises when a location does not match `pattern` (whose group g is the patient code) or names another patient than
    its row, when an image is listed twice or under two splits, when a patient is under two splits, and when a sheet's
    size differs from `expected` {split: images}."""
    book = read_xlsx(path)
    split_of: dict[str, str] = {}
    patient_of: dict[str, str] = {}
    patients: dict[str, set[str]] = {}
    for split, name in sheets.items():
        if name not in book:
            raise AdapterError(f"bmcells49: {path.name} has no sheet {name!r} (sheets {sorted(book)})")
        rows = book[name]
        if not rows or image_col not in rows[0] or patient_col not in rows[0]:
            raise AdapterError(f"bmcells49: sheet {name!r} has no rows or lacks the columns {image_col!r} / {patient_col!r}")
        n = 0
        for row in rows:
            rel, pat = row[image_col].strip(), row[patient_col].strip()
            m = pattern.match(rel)
            if not m or m.group("g") != pat:
                raise AdapterError(f"bmcells49: sheet {name!r} row {row} does not name an image of patient {pat!r}")
            if rel in split_of:
                raise AdapterError(f"bmcells49: {rel} is listed twice (sheets of {split_of[rel]!r} and {split!r})")
            split_of[rel], patient_of[rel] = split, pat
            patients.setdefault(split, set()).add(pat)
            n += 1
        if expected and split in expected and n != int(expected[split]):
            raise AdapterError(f"bmcells49: sheet {name!r} lists {n} images, expected_split_images says {expected[split]}")
    names = sorted(patients)
    for i, s in enumerate(names):
        for t in names[i + 1:]:
            both = patients[s] & patients[t]
            if both:
                raise AdapterError(f"bmcells49: patients {sorted(both)[:5]} are in both {s!r} and {t!r}")
    return split_of, patient_of


def list_images(raw: Path, images_root: str, pattern: re.Pattern, stats: Counter) -> set[str]:
    """Relpaths (from the raw root) of the JPEGs below images_root that match `pattern`; names only, nothing is opened.
    Other files are counted (skip:unexpected_file)."""
    out: set[str] = set()
    for dirpath, dirnames, filenames in os.walk(raw / images_root):
        dirnames.sort()
        for fn in sorted(filenames):
            rel = Path(dirpath, fn).relative_to(raw).as_posix()
            if pattern.match(rel):
                out.add(rel)
            else:
                stats["skip:unexpected_file"] += 1
    return out


# ---- annotations --------------------------------------------------------------------------------------------------------
@dataclass
class Instance:
    ann_id: int
    label: str
    bbox: tuple[int, int, int, int]       # x, y, w, h in field pixels (x, y = first pixel; w, h = extent + 1)
    poly: np.ndarray                      # (n, 2) int64 vertices, field pixels
    area: int                             # pixels of the polygon's mask (pixel_area)


@dataclass
class Field:
    rel: str                              # 'images/P####/P####_<n>.jpg'
    patient: str
    width: int
    height: int
    instances: list[Instance] = field(default_factory=list)

    @property
    def stem(self) -> str:
        return Path(self.rel).stem


def pixel_area(poly: np.ndarray, bbox: tuple) -> int:
    """Pixels of the polygon's mask as data_engine.adapters.masks.polygons_to_mask draws it (PIL fill with outline),
    rasterized in the bbox window (the bbox is the polygon's extent + 1 px, so nothing is clipped)."""
    x, y, w, h = bbox
    im = Image.new("1", (int(w), int(h)), 0)
    ImageDraw.Draw(im).polygon((poly - np.array([x, y])).ravel().tolist(), fill=1, outline=1)
    return int(np.count_nonzero(np.asarray(im)))


def _ints(values, what: str) -> list[int]:
    out = []
    for v in values:
        if isinstance(v, bool) or not isinstance(v, (int, float)) or float(v) != int(v):
            raise AdapterError(f"bmcells49: {what} holds a non-integer value {v!r}")
        out.append(int(v))
    return out


def parse_instance(ann: dict, name_of: dict, width: int, height: int, stats: Counter) -> Instance | None:
    """One annotation of a usable field -> Instance, or None (counted) for a crowd annotation or a polygon with fewer
    than 3 vertices. Any other deviation from the documented format raises."""
    if ann.get("category_id") not in name_of:
        raise AdapterError(f"bmcells49: annotation {ann.get('id')} has an unknown category_id {ann.get('category_id')!r}")
    if ann.get("iscrowd"):
        stats["skip:crowd_annotation"] += 1
        return None
    seg = ann.get("segmentation")
    if not isinstance(seg, list) or len(seg) != 1 or not isinstance(seg[0], list) or len(seg[0]) % 2:
        raise AdapterError(f"bmcells49: annotation {ann.get('id')} does not hold exactly one polygon")
    if len(seg[0]) < 6:
        stats["skip:degenerate_outline"] += 1
        return None
    poly = np.asarray(_ints(seg[0], f"annotation {ann['id']} segmentation"), dtype=np.int64).reshape(-1, 2)
    bbox = ann.get("bbox")
    if not isinstance(bbox, list) or len(bbox) != 4:
        raise AdapterError(f"bmcells49: annotation {ann.get('id')} has no [x, y, w, h] bbox")
    x, y, w, h = _ints(bbox, f"annotation {ann['id']} bbox")
    lo, hi = poly.min(axis=0), poly.max(axis=0)
    if (int(lo[0]), int(lo[1]), int(hi[0] - lo[0] + 1), int(hi[1] - lo[1] + 1)) != (x, y, w, h):
        raise AdapterError(f"bmcells49: annotation {ann['id']}: bbox {[x, y, w, h]} is not the polygon extent + 1 px")
    if x < 0 or y < 0 or x + w > width or y + h > height:
        raise AdapterError(f"bmcells49: annotation {ann['id']}: bbox {[x, y, w, h]} leaves the {width} x {height} field")
    return Instance(int(ann["id"]), name_of[ann["category_id"]], (x, y, w, h), poly, pixel_area(poly, (x, y, w, h)))


def load_fields(path: Path, natives: list[str], split_of: dict[str, str], patient_of: dict[str, str],
                usable: set[str], images_root: str, stats: Counter) -> tuple[dict[str, Field], Counter]:
    """({relpath: Field} of the usable images with their instances in id order, raw per-class instance counts of the
    usable images). Annotations of other images are counted per split, never parsed."""
    data = json.loads(path.read_text())
    cats = data.get("categories") or []
    ids, names = [c.get("id") for c in cats], [c.get("name") for c in cats]
    if len(set(ids)) != len(ids) or len(set(names)) != len(names) or sorted(names) != sorted(natives):
        raise AdapterError(f"bmcells49: {path.name} categories {names} are not exactly the registry natives")
    name_of = dict(zip(ids, names))
    rel_of: dict = {}
    seen: set[str] = set()
    fields: dict[str, Field] = {}
    for im in data.get("images") or []:
        fn = str(im.get("file_name", ""))
        rel = f"{images_root}/{fn.split('_')[0]}/{fn}"
        if rel not in split_of:
            raise AdapterError(f"bmcells49: {path.name} image {fn!r} is not in the split table")
        if im.get("id") in rel_of or rel in seen:
            raise AdapterError(f"bmcells49: {path.name} lists image id {im.get('id')} / {fn!r} twice")
        rel_of[im.get("id")] = rel
        seen.add(rel)
        if split_of[rel] in usable:
            w, h = _ints([im.get("width"), im.get("height")], f"image {fn} size")
            fields[rel] = Field(rel, patient_of[rel], w, h)
    if len(rel_of) != len(split_of):
        raise AdapterError(f"bmcells49: {path.name} holds {len(rel_of)} images, the split table {len(split_of)}")
    counts: Counter = Counter()
    for ann in data.get("annotations") or []:
        rel = rel_of.get(ann.get("image_id"))
        if rel is None:
            raise AdapterError(f"bmcells49: annotation {ann.get('id')} refers to an unknown image {ann.get('image_id')!r}")
        if rel not in fields:
            stats[f"annotations_not_used:{split_of[rel]}"] += 1
            continue
        f = fields[rel]
        counts[name_of.get(ann.get("category_id"))] += 1
        inst = parse_instance(ann, name_of, f.width, f.height, stats)
        if inst is not None:
            f.instances.append(inst)
    for f in fields.values():
        f.instances.sort(key=lambda i: i.ann_id)
        if len({i.ann_id for i in f.instances}) != len(f.instances):
            raise AdapterError(f"bmcells49: {f.rel} repeats an annotation id")
    return fields, counts


def box_iou(a: tuple, b: tuple) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    iw, ih = min(ax + aw, bx + bw) - max(ax, bx), min(ay + ah, by + bh) - max(ay, by)
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    return inter / (aw * ah + bw * bh - inter)


def clean_instances(instances: list[Instance], min_fill_frac: float, dup_iou: float, stats: Counter) -> list[Instance]:
    """Drop degenerate outlines (pixel area < min_fill_frac of the bbox), then repeated annotations: of two instances
    with box IoU >= dup_iou the later one when the classes agree, both when they differ."""
    keep = []
    for inst in instances:
        x, y, w, h = inst.bbox
        if inst.area < min_fill_frac * w * h:
            stats["skip:degenerate_outline"] += 1
            continue
        keep.append(inst)
    drop: dict[int, str] = {}
    for i, a in enumerate(keep):
        for b in keep[i + 1:]:
            if box_iou(a.bbox, b.bbox) < dup_iou:
                continue
            if a.label == b.label:
                drop.setdefault(b.ann_id, "skip:duplicate_instance")
            else:
                drop[a.ann_id] = drop[b.ann_id] = "skip:conflicting_instance"
    stats.update(drop.values())
    return [i for i in keep if i.ann_id not in drop]


# ---- windows ----------------------------------------------------------------------------------------------------------
def _ceil(v: float) -> int:
    """Ceiling that ignores float noise (20 * 1.2 is 24, not 25)."""
    return math.ceil(round(v, 6))


def _fraction(key: str) -> float:
    return int(hashlib.sha1(key.encode()).hexdigest()[:8], 16) / 2 ** 32


def place(start: int, extent: int, side: int, limit: int, margin: int, u: float | None) -> int:
    """First pixel of a window of `side` px on an axis of `limit` px that holds [start, start + extent): centred when u
    is None, else at fraction u of the positions that keep `margin` px around it; always inside [0, limit] and holding
    the interval (side >= extent, side <= limit)."""
    if u is None:
        want = start + (extent - side) / 2
    else:
        lo, hi = start + extent + margin - side, start - margin
        want = lo + u * (hi - lo) if hi >= lo else start + (extent - side) / 2
    return int(min(max(math.floor(want + 0.5), max(0, start + extent - side)), min(limit - side, start)))


def crop_window(bbox: tuple, width: int, height: int, margin: float, min_side: int) -> tuple[int, int, int, int]:
    """(x0, y0, w, h) of the centred square cell crop (clipped to the field)."""
    x, y, w, h = bbox
    side = max(int(min_side), _ceil(max(w, h) * (1 + 2 * margin)))
    sw, sh = min(side, width), min(side, height)
    return place(x, w, sw, width, 0, None), place(y, h, sh, height, 0, None), sw, sh


def context_window(bbox: tuple, width: int, height: int, frac: float, margin: float, key: str) -> tuple[int, int, int, int]:
    """(x0, y0, w, h) of the context window: side max(round(frac * height), ceil(L * (1 + 2 * margin))), clipped to the
    field, at a pseudo-random position (keyed by `key`) that keeps margin * L px around the cell where possible."""
    x, y, w, h = bbox
    longer = max(w, h)
    side = max(int(round(frac * height)), _ceil(longer * (1 + 2 * margin)))
    sw, sh = min(side, width), min(side, height)
    m = _ceil(margin * longer)
    return (place(x, w, sw, width, m, _fraction(f"{key}:x")), place(y, h, sh, height, m, _fraction(f"{key}:y")),
            sw, sh)


def window_name(stem: str, win: tuple) -> str:
    x0, y0, w, h = win
    return f"{stem}_x{x0}_y{y0}_{w}x{h}.jpg"


def at_field_edge(bbox: tuple, width: int, height: int) -> bool:
    x, y, w, h = bbox
    return x == 0 or y == 0 or x + w == width or y + h == height


# ---- image files ------------------------------------------------------------------------------------------------------
def write_field_crops(job: tuple) -> int:
    """Decode one field once and write its windows: job = (field path, (width, height), [(out path, (x0, y0, w, h))],
    jpeg quality). JPEG 4:4:4 written to a temporary name and renamed into place."""
    src, size, items, quality = job
    with Image.open(src) as im:
        if im.size != tuple(size) or im.mode != "RGB":
            raise AdapterError(f"bmcells49: {src}: {im.mode} {im.size}, annotation.json says RGB {tuple(size)}")
        im.load()
        for out, (x0, y0, w, h) in items:
            out = Path(out)
            out.parent.mkdir(parents=True, exist_ok=True)
            tmp = out.with_name(f".{out.name}.{os.getpid()}.tmp")
            try:
                im.crop((x0, y0, x0 + w, y0 + h)).save(tmp, format="JPEG", quality=int(quality), subsampling=0)
                os.replace(tmp, out)
            finally:
                tmp.unlink(missing_ok=True)
    return len(items)


def mp_context():
    """'fork' while this process runs a single Python thread; 'forkserver' when other threads run (compact feeds these
    records to its own process pool), because a child forked from a multi-threaded process can deadlock."""
    return multiprocessing.get_context("fork" if threading.active_count() == 1 else "forkserver")


def run_writes(jobs: list[tuple], workers: int) -> int:
    if workers <= 1 or len(jobs) <= 1:
        return sum(write_field_crops(j) for j in jobs)
    with ProcessPoolExecutor(max_workers=min(workers, len(jobs)), mp_context=mp_context()) as ex:
        return sum(ex.map(write_field_crops, jobs, chunksize=4))


def check_header(path: Path, size: tuple[int, int]) -> None:
    """The field's JPEG header (no decode) must give RGB at the annotation.json size."""
    with Image.open(path) as im:
        if im.format != "JPEG" or im.mode != "RGB" or im.size != tuple(size):
            raise AdapterError(f"bmcells49: {path}: {im.format} {im.mode} {im.size}, annotation.json says RGB {tuple(size)}")


# ---- entry point --------------------------------------------------------------------------------------------------------
def params(ctx: Context) -> dict:
    a = ctx.args
    for k in ("split_table", "split_sheets", "split_image_col", "split_patient_col", "annotations", "images_root",
              "image_pattern", "group_from"):
        if not a.get(k):
            raise AdapterError(f"bmcells49: adapter_args.{k} is required")
    if not str(a["image_pattern"]).startswith("re:"):
        raise AdapterError("bmcells49: image_pattern must be 're:<regex with (?P<g>...) = the patient code>'")
    p = {"crop_margin": float(a.get("crop_margin", 0.25)), "min_crop_px": int(a.get("min_crop_px", 96)),
         "context_frac": float(a.get("context_frac", 0.5)), "context_margin": float(a.get("context_margin", 0.1)),
         "min_fill_frac": float(a.get("min_fill_frac", 0.15)), "dup_iou": float(a.get("dup_iou", 0.7)),
         "quality": int(a.get("jpeg_quality", 95)),
         "workers": max(1, min(MAX_WORKERS, int(a.get("workers", MAX_WORKERS)))),
         "pattern": re.compile(str(a["image_pattern"])[3:])}
    if not (0 <= p["crop_margin"] <= 2 and 0 <= p["context_margin"] <= 2 and 0 < p["context_frac"] <= 1
            and 0 <= p["min_fill_frac"] < 1 and 0 < p["dup_iou"] <= 1 and 1 <= p["quality"] <= 100 and p["min_crop_px"] > 0):
        raise AdapterError(f"bmcells49: adapter_args out of range: {p}")
    if "g" not in p["pattern"].groupindex:
        raise AdapterError("bmcells49: image_pattern needs a (?P<g>...) group (the patient code)")
    return p


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    p = params(ctx)
    raw = ctx.raw / a.get("root", ".")
    natives = [lab["native"] for lab in ctx.entry["labels"]]
    split_of, patient_of = read_split_table(raw / a["split_table"], {str(k): str(v) for k, v in a["split_sheets"].items()},
                                            a["split_image_col"], a["split_patient_col"], p["pattern"],
                                            a.get("expected_split_images"))
    on_disk = list_images(raw, a["images_root"], p["pattern"], ctx.stats)
    if on_disk != set(split_of):
        raise AdapterError(f"bmcells49: {len(on_disk - set(split_of))} JPEGs on disk are not in the split table and "
                           f"{len(set(split_of) - on_disk)} table images are not on disk")
    use = set(ctx.entry["split"].get("use", ["train", "val"]))
    usable = {s for s in set(split_of.values()) if s != "test" and s in use}       # mirrors Context.usable
    fields, counts = load_fields(raw / a["annotations"], natives, split_of, patient_of, usable, a["images_root"],
                                 ctx.stats)
    expected = {str(k): int(v) for k, v in (a.get("expected_train_instances") or {}).items()}
    if expected:
        if sorted(expected) != sorted(natives):
            raise AdapterError("bmcells49: expected_train_instances must name exactly the registry natives")
        wrong = {c: f"{counts.get(c, 0)} (expected {n})" for c, n in expected.items() if counts.get(c, 0) != n}
        if wrong:
            raise AdapterError(f"bmcells49: per-class instance counts differ from expected_train_instances: {wrong}")

    q = p["quality"]
    cells_dir, context_dir = raw / "_derived" / f"cells_q{q}", raw / "_derived" / f"context_q{q}"
    plan: list[tuple[Field, Instance, tuple, tuple, Path, Path]] = []
    jobs, checked = [], []
    for rel in sorted(split_of):
        split = split_of[rel]
        if not ctx.usable(split):                     # held-out (val) and test images: never opened
            continue
        f = fields[rel]
        kept = clean_instances(f.instances, p["min_fill_frac"], p["dup_iou"], ctx.stats)
        if not kept:
            ctx.stats["skip:no_annotations"] += 1
            continue
        ctx.stats["fields"] += 1
        missing: dict[str, tuple] = {}
        for inst in kept:
            cw = crop_window(inst.bbox, f.width, f.height, p["crop_margin"], p["min_crop_px"])
            kw = context_window(inst.bbox, f.width, f.height, p["context_frac"], p["context_margin"],
                                f"{f.stem}:{inst.ann_id}")
            cpath = cells_dir / f.patient / window_name(f.stem, cw)
            kpath = context_dir / f.patient / window_name(f.stem, kw)
            for path, win in ((cpath, cw), (kpath, kw)):
                if not path.is_file():
                    missing.setdefault(str(path), win)
            plan.append((f, inst, cw, kw, cpath, kpath))
        if missing:
            jobs.append((str(raw / rel), (f.width, f.height), sorted(missing.items()), q))
        else:
            checked.append(f)
    for f in checked:
        check_header(raw / f.rel, (f.width, f.height))
    ctx.stats["files_written"] += run_writes(jobs, p["workers"])

    for f, inst, cw, kw, cpath, kpath in plan:
        x, y, w, h = inst.bbox
        label = ctx.map_value(inst.label)
        if label is None:
            continue
        common = {"ann_id": inst.ann_id, "field_size": [f.width, f.height],
                  "at_field_edge": at_field_edge(inst.bbox, f.width, f.height)}
        ctx.stats["at_field_edge"] += common["at_field_edge"]
        ctx.stats["instances"] += 1
        cx0, cy0, cww, chh = cw
        rec = ctx.record(cpath, f"{f.rel}#cell{inst.ann_id}", "train", labels=[label], size=[cww, chh],
                         crop_box=list(cw), cell_box=[x - cx0, y - cy0, w, h], **common)
        yield _check_group(rec, f.patient)
        kx0, ky0, kww, khh = kw
        poly = (inst.poly - np.array([kx0, ky0])).ravel().tolist()
        rec = ctx.record(kpath, f"{f.rel}#context{inst.ann_id}", "train", boxes=[[float(x - kx0), float(y - ky0),
                         float(w), float(h)]], box_labels=[label], segments=[{"label": label, "segmentation": [poly]}],
                         count=None, detection_ok=False, size=[kww, khh], context_box=list(kw), **common)
        yield _check_group(rec, f.patient)


def _check_group(rec: dict, patient: str) -> dict:
    if rec["group"] != patient:
        raise AdapterError(f"bmcells49: group_from gave {rec['group']!r} for {rec['relpath']!r}, expected {patient!r}")
    return rec
